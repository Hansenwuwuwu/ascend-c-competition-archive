#include "kernel_operator.h"
#define SPSPMM_INCLUDE_DEVICE_CLASSES
#include "spspmm_tiling.h"
#undef SPSPMM_INCLUDE_DEVICE_CLASSES
template<uint32_t CAP,class StableSelector,bool FullSourceSlice=false,bool DirectOwnership=false,bool ShortLists=false,bool WiderShortRows=false,bool IntervalSelection=false,bool VectorPrefix=false>
class OrderedSparsePackets {
union {bool unitBounded;uint8_t shortRowShift;};
uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
static constexpr uint32_t DENSE=0, OCC=500*512*4, CORECOUNTS=OCC+500*512*4;
static constexpr uint32_t META=CORECOUNTS+40*32, PACKFLAGS=META+512*4;
static constexpr uint32_t NUMFLAGS=PACKFLAGS+40*32, ROWCOUNTS=NUMFLAGS+40*32;
static constexpr uint32_t ASEL=(ROWCOUNTS+512*4+511)/512*512;
static constexpr uint32_t BSEL=ASEL+40*CAP*12, ScratchBytes=BSEL+40*CAP*12;
static constexpr uint32_t ExtraMeta=ScratchBytes, ExtraValues=ExtraMeta+512*4;
__aicore__ __attribute__((noinline)) uint32_t Select(GM_ADDR ii,GM_ADDR vi,GM_ADDR ws,uint32_t dest,uint32_t entries,bool &invalid){
uint32_t core=GetBlockIdx(),first=core*13;
GlobalTensor<int64_t> gi;GlobalTensor<float> gv,gsv;GlobalTensor<int32_t> gs;
gi.SetGlobalBuffer((__gm__ int64_t*)ii,entries*2);gv.SetGlobalBuffer((__gm__ float*)vi,entries);
gs.SetGlobalBuffer((__gm__ int32_t*)(ws+dest+core*CAP*12),3*CAP);gsv.SetGlobalBuffer((__gm__ float*)(ws+dest+core*CAP*12+2*CAP*4),CAP);
uint32_t low=0,high=entries;
while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first)low=mid+1;else high=mid;}
uint32_t begin=low;low=0;high=entries;
while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first+13)low=mid+1;else high=mid;}
const uint32_t n=low-begin;
if (!n || n>CAP) return n;
const uint32_t padded=(n+63)/64*64;
TPipe pipe;
TBuf<QuePosition::VECCALC> raw,rows,columns,values,membership,bitconstant;
pipe.InitBuffer(raw,8*CAP);pipe.InitBuffer(rows,4*CAP);pipe.InitBuffer(columns,4*CAP);
pipe.InitBuffer(values,4*CAP);pipe.InitBuffer(membership,384);pipe.InitBuffer(bitconstant,8*CAP);
auto ri=raw.Get<int64_t>();auto rr=rows.Get<int32_t>();auto cc=columns.Get<int32_t>();auto cv=values.Get<float>();
auto normal=membership.Get<uint8_t>();auto finite=normal[128];auto zero=normal[256];
auto valid=(__ubuf__ uint64_t*)normal.GetPhyAddr();
auto constants=bitconstant.Get<uint32_t>();
Duplicate(constants,uint32_t(0x7f800000U),CAP);
Duplicate(constants[CAP],uint32_t(0x7fffffffU),CAP);
DataCopyPad(ri,gi[begin],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(cv,gv[begin],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
PipeBarrier<PIPE_ALL>();Cast(rr,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(ri,gi[entries+begin],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
PipeBarrier<PIPE_ALL>();Cast(cc,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
// Integerbit classification is independent of FP32denormal/NaN compare semantics.
And(raw.Get<uint16_t>(),cv.ReinterpretCast<uint16_t>(),bitconstant.Get<uint16_t>(),n*2);
And(raw.Get<uint16_t>()[2*CAP],cv.ReinterpretCast<uint16_t>(),bitconstant.Get<uint16_t>()[2*CAP],n*2);PipeBarrier<PIPE_V>();
Compares(normal,raw.Get<int32_t>(),int32_t(0),CMPMODE::EQ,padded);
Compares(finite,raw.Get<int32_t>(),int32_t(0x7f800000),CMPMODE::EQ,padded);
Compares(zero,raw.Get<int32_t>()[CAP],int32_t(0),CMPMODE::EQ,padded);PipeBarrier<PIPE_V>();
Not(zero.ReinterpretCast<uint16_t>(),zero.ReinterpretCast<uint16_t>(),padded/16);PipeBarrier<PIPE_V>();
And(normal.ReinterpretCast<uint16_t>(),normal.ReinterpretCast<uint16_t>(),zero.ReinterpretCast<uint16_t>(),padded/16);PipeBarrier<PIPE_V>();
Or(normal.ReinterpretCast<uint16_t>(),normal.ReinterpretCast<uint16_t>(),finite.ReinterpretCast<uint16_t>(),padded/16);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
for(uint32_t w=0;w<padded/64;++w){uint64_t actual=~uint64_t(0);if(w==n/64&&n%64)actual=(uint64_t(1)<<(n%64))-1;
if(valid[w]&actual)invalid=true;}
PipeBarrier<PIPE_ALL>();
// The second half of raw holds the absolute IEEE-754 bit patterns.
Compares(normal,raw.Get<int32_t>()[CAP],int32_t(0x3f800000),CMPMODE::GT,padded);
PipeBarrier<PIPE_ALL>();
for(uint32_t w=0;w<(n+63)/64;++w){
uint32_t left=n-w*64;
uint64_t lanes=left>=64?~uint64_t(0):(uint64_t(1)<<left)-1;
if(valid[w]&lanes)unitBounded=false;
}
// Adjacent owners use the same lower bound. Validate each entire slice before
// using row-local addressing. Empty and oversized slices are handled collectively.
if(uint32_t(rr.GetValue(0))<first || uint32_t(rr.GetValue(n-1))>=first+13)invalid=true;
if(n>1){
auto keys=raw.Get<int32_t>();auto adjacent=keys[CAP];auto step=bitconstant.Get<uint32_t>();
ShiftLeft(keys.ReinterpretCast<uint32_t>(),rr.ReinterpretCast<uint32_t>(),uint32_t(9),n);
CreateVecIndex(step.ReinterpretCast<int32_t>(),int32_t(1),CAP);PipeBarrier<PIPE_V>();
Add(keys,keys,cc,n);ShiftLeft(step,step,uint32_t(2),n-1);PipeBarrier<PIPE_V>();
Gather(adjacent,keys,step,uint32_t(0),n-1);PipeBarrier<PIPE_V>();
Compare(normal,keys,adjacent,CMPMODE::GE,padded);PipeBarrier<PIPE_ALL>();
for(uint32_t w=0;w<(n-1+63)/64;++w){
uint32_t left=n-1-w*64;
uint64_t lanes=left>=64?~uint64_t(0):(uint64_t(1)<<left)-1;
if(valid[w]&lanes)invalid=true;
}
}
DataCopyExtParams store{1,n*4,0,0,0};
DataCopyPad(gs,rr,store);DataCopyPad(gs[CAP],cc,store);DataCopyPad(gsv,cv,store);
PipeBarrier<PIPE_ALL>();
return n;
}
__aicore__ inline bool Prepare(GM_ADDR ws,uint32_t acount,uint32_t bcount,bool invalid){
TPipe pipe;TBuf<QuePosition::VECCALC> counts;pipe.InitBuffer(counts,1280);auto cnt=counts.Get<int32_t>();
Duplicate(cnt,int32_t(0),320);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(acount));cnt.SetValue(1,int32_t(bcount));cnt.SetValue(2,invalid?1:0);cnt.SetValue(3,unitBounded?0:1);
GlobalTensor<int32_t> gc;gc.SetGlobalBuffer((__gm__ int32_t*)(ws+CORECOUNTS),320);
PipeBarrier<PIPE_ALL>();DataCopy(gc[GetBlockIdx()*8],cnt,8);SyncAll();DataCopy(cnt,gc,320);PipeBarrier<PIPE_ALL>();
bool overflow=false;
for(uint32_t c=0;c<40;++c)if(cnt.GetValue(c*8)>int32_t(CAP)||cnt.GetValue(c*8+1)>int32_t(CAP)||cnt.GetValue(c*8+2)!=0)overflow=true;
for(uint32_t c=0;c<40;++c)if(cnt.GetValue(c*8+3))unitBounded=false;
// All cores read the same immutable counts. Before core0 reuses scratch in fallback,
// every core must have completed its count DMA/read; empty cores participate too.
if(overflow){SyncAll();return false;}
return true;
}
__aicore__ __attribute__((noinline)) bool PackBUnique(GM_ADDR ws,uint32_t bcount){
const uint32_t core=GetBlockIdx(),first=core*13;TPipe pipe;
TBuf<QuePosition::VECCALC> selected,dense,occ,bitmap,meta,flags;
pipe.InitBuffer(selected,3*CAP*4+32);pipe.InitBuffer(dense,26624);pipe.InitBuffer(occ,26624);
pipe.InitBuffer(bitmap,832);pipe.InitBuffer(meta,64);pipe.InitBuffer(flags,1280);
GlobalTensor<int32_t> gs,gflags,gm;GlobalTensor<float> gd,gn;
gs.SetGlobalBuffer((__gm__ int32_t*)(ws+BSEL+core*3*CAP*4),3*CAP);
gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+PACKFLAGS),320);
gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*512);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);
auto ix=selected.Get<int32_t>();auto dv=dense.Get<float>();auto nn=occ.Get<float>();auto bit=bitmap.Get<uint64_t>();auto layer=meta.Get<int32_t>();auto ff=flags.Get<int32_t>();
DataCopy(ix,gs,3*CAP);Duplicate(occ.Get<int32_t>(),int32_t(CAP*4),6656);Duplicate(layer,int32_t(0),16);Duplicate(ff,int32_t(0),320);PipeBarrier<PIPE_ALL>();
auto ip = (__ubuf__ int32_t*)ix.GetPhyAddr();
auto offsets = occ.Get<uint32_t>();
auto sourceOffset = (__ubuf__ uint32_t*)offsets.GetPhyAddr();
auto bp = (__ubuf__ uint64_t*)bit.GetPhyAddr();
auto lp = (__ubuf__ int32_t*)layer.GetPhyAddr();
auto values = selected.Get<float>()[2*CAP];
values.SetValue(CAP, 0.0f);
if (bcount) {
auto rows = ix.ReinterpretCast<uint32_t>();
ShiftLeft(rows, rows, uint32_t(9), bcount);
PipeBarrier<PIPE_V>();
Add(ix, ix, ix[CAP], bcount);
PipeBarrier<PIPE_V>();
Adds(ix, ix, -int32_t(first*512), bcount);
PipeBarrier<PIPE_ALL>();
}
uint32_t previous = ~uint32_t(0);
bool overflow = false;
for(uint32_t b=0;b<bcount;++b){
uint32_t slot = uint32_t(ip[b]);
overflow |= slot == previous;
previous = slot;
sourceOffset[slot] = b*sizeof(float);
}
PipeBarrier<PIPE_ALL>();
// A sentinel offset reads a dedicated zero, even when all CAP inputs are used.
Gather(dv,values,offsets,uint32_t(0),6656);
Compares(bitmap.Get<uint8_t>(),occ.Get<int32_t>(),int32_t(CAP*4),CMPMODE::EQ,6656);
PipeBarrier<PIPE_V>();
Not(bitmap.Get<uint16_t>(),bitmap.Get<uint16_t>(),416);
Duplicate(nn,1.0f,6656);
PipeBarrier<PIPE_ALL>();
ff.SetValue(0,overflow?1:0);uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
for(uint32_t r=0;r<owned;++r){uint64_t present=0;for(uint32_t w=0;w<8;++w)present|=bp[r*8+w];lp[r]=present?1:0;}
PipeBarrier<PIPE_ALL>();
AscendC::Select(nn,bitmap.Get<uint8_t>(),nn,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,6656);
PipeBarrier<PIPE_ALL>();
if(owned){DataCopy(gd[first*512],dv,owned*512);DataCopy(gn[first*512],nn,owned*512);DataCopyPad(gm[first],layer,DataCopyExtParams{1,owned*4,0,0,0});}
DataCopy(gflags[core*8],ff,8);SyncAll();DataCopy(ff,gflags,320);PipeBarrier<PIPE_ALL>();
bool bad=false;for(uint32_t c=0;c<40;++c)if(ff.GetValue(c*8)!=0)bad=true;
if(bad){SyncAll();return false;}return true;
}
__aicore__ inline bool PackStableLayers(GM_ADDR ws,GM_ADDR valueOutput,uint32_t bcount){
const uint32_t core=GetBlockIdx(),first=core*13;
const uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
TPipe pipe;TBuf<QuePosition::VECCALC> input,packed,counts,meta,flags;
pipe.InitBuffer(input,CAP*12);pipe.InitBuffer(packed,13*4*512*4);pipe.InitBuffer(counts,13*512*4);
pipe.InitBuffer(meta,128);pipe.InitBuffer(flags,1280);
auto ix=input.Get<int32_t>();auto val=input.Get<float>()[2*CAP];
auto dense=packed.Get<float>();auto nn=counts.Get<float>();auto num=meta.Get<int32_t>();auto offset=num[16];
auto ff=flags.Get<int32_t>();
GlobalTensor<int32_t> block,globalFlags,globalMeta,globalOffsets;
GlobalTensor<float> mainValues,occ,extra;
block.SetGlobalBuffer((__gm__ int32_t*)(ws+BSEL+core*CAP*12),3*CAP);
globalFlags.SetGlobalBuffer((__gm__ int32_t*)(ws+PACKFLAGS),320);
globalMeta.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
globalOffsets.SetGlobalBuffer((__gm__ int32_t*)(ws+ExtraMeta),512);
mainValues.SetGlobalBuffer((__gm__ float*)ws,500*512);
occ.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);
const uint32_t room=(uint64_t(outputCapacity)*16-ExtraValues)/(512*4);
extra.SetGlobalBuffer((__gm__ float*)(ws+ExtraValues),room*512);
DataCopy(ix,block,3*CAP);Duplicate(dense,0.0f,13*4*512);Duplicate(nn,0.0f,13*512);
Duplicate(num,int32_t(0),32);Duplicate(ff,int32_t(0),320);PipeBarrier<PIPE_ALL>();
bool bad=false;
// Each successive occurrence of the same B coordinate gets its own numerical layer.
for(uint32_t b=0;b<bcount;++b){
uint32_t row=uint32_t(ix.GetValue(b))-first,col=uint32_t(ix.GetValue(CAP+b)),slot=row*512+col;
uint32_t layer=uint32_t(int32_t(nn.GetValue(slot)));
if(layer==4){bad=true;break;}
nn.SetValue(slot,float(int32_t(layer+1)));dense.SetValue((row*4+layer)*512+col,val.GetValue(b));
if(uint32_t(num.GetValue(row))<=layer)num.SetValue(row,layer+1);
}
uint32_t used=0;for(uint32_t r=0;r<owned;++r){uint32_t n=num.GetValue(r);if(n)used+=n-1;}
ff.SetValue(0,int32_t(bad));ff.SetValue(1,int32_t(used));PipeBarrier<PIPE_ALL>();
DataCopy(globalFlags[core*8],ff,8);SyncAll();DataCopy(ff,globalFlags,320);PipeBarrier<PIPE_ALL>();
uint32_t base=0,total=0;
for(uint32_t c=0;c<40;++c){if(ff.GetValue(c*8))bad=true;uint32_t n=ff.GetValue(c*8+1);if(c<core)base+=n;total+=n;}
constexpr bool wider=CAP>768;
GlobalTensor<float> spill;
if constexpr(wider)spill.SetGlobalBuffer((__gm__ float*)valueOutput,outputCapacity);
if(bad || total>room+(wider?outputCapacity/512:0)){SyncAll();return false;}
for(uint32_t r=0;r<owned;++r){
uint32_t n=uint32_t(num.GetValue(r));offset.SetValue(r,base);
DataCopy(mainValues[(first+r)*512],dense[r*2048],512);
if(n>1){
uint32_t inIndex=base<room?room-base:0;
if(inIndex>n-1)inIndex=n-1;
if(inIndex)DataCopy(extra[base*512],dense[r*2048+512],inIndex*512);
if constexpr(wider){
uint32_t overflow=n-1-inIndex;
if(overflow)DataCopy(spill[(base+inIndex-room)*512],dense[r*2048+(1+inIndex)*512],overflow*512);
}
base+=n-1;
}
}
PipeBarrier<PIPE_ALL>();
if(owned){
DataCopy(occ[first*512],nn,owned*512);
DataCopyPad(globalMeta[first],num,DataCopyExtParams{1,owned*4,0,0,0});
DataCopyPad(globalOffsets[first],offset,DataCopyExtParams{1,owned*4,0,0,0});
}
SyncAll();return true;
}
static constexpr uint32_t Owners=40,BinShift=CAP>768?6:5,BinSize=1U<<BinShift,TileEntries=Owners*BinSize,OwnerWords=4*TileEntries;
static constexpr uint32_t SelectedWords=CAP>768?6*CAP:OwnerWords;
static constexpr uint32_t PacketB=CAP>768?3*CAP*4:2*TileEntries*4,PacketFlags=Owners*SelectedWords*4,PacketMeta=PacketFlags+1280;
static constexpr uint32_t PacketNum=PacketMeta+2048,PacketCounts=PacketNum+1280,PacketBytes=PacketCounts+2048;
__aicore__ __attribute__((noinline)) bool DispatchSourceBucket(GM_ADDR ii,GM_ADDR vi,GM_ADDR stage,uint32_t entries){
return BinChunk(ii,vi,stage,entries);
}
__aicore__ inline bool BinChunk(GM_ADDR ii,GM_ADDR vi,GM_ADDR stage,uint32_t entries){
constexpr uint32_t L=1024;
const uint32_t core=GetBlockIdx(),start=entries*core/Owners,n=entries*(core+1)/Owners-start;
const uint32_t tile=n<512?512:L;
TPipe pipe;TBuf<QuePosition::VECCALC> input,arrays,sorting,outputs,book,guards;
pipe.InitBuffer(input,4*L*4);pipe.InitBuffer(arrays,8*L*4);pipe.InitBuffer(sorting,4*L*4);
pipe.InitBuffer(outputs,5*TileEntries*4);pipe.InitBuffer(book,8*64*4);pipe.InitBuffer(guards,512);
auto raw=input.Get<int64_t>();auto col64=raw[L];
auto row=arrays.Get<int32_t>();auto col=row[L];auto val=col[L];auto key=val[L];auto seq=key[L];
auto sortedKey=seq[L].ReinterpretCast<float>();auto ord=sortedKey[L].ReinterpretCast<uint32_t>();auto coord=ord[L].ReinterpretCast<int32_t>();
auto sorted=sorting.Get<float>();auto tmp=sorted[2*L];
auto positions=outputs.Get<int32_t>();auto ownerOffset=positions[TileEntries];auto pick=ownerOffset[TileEntries];
auto keys=pick[TileEntries];auto values=keys[TileEntries];auto flags=guards.Get<uint8_t>();
auto cursor=book.Get<int32_t>();auto compareFloat=cursor[64].ReinterpretCast<float>();auto threshold=compareFloat[64];
auto mid=threshold[64].ReinterpretCast<int32_t>();auto test=mid[64];auto progress=test[64].ReinterpretCast<float>();
auto last=progress[64];auto candidate=last[64];
GlobalTensor<int64_t> index;GlobalTensor<int32_t> v,table;
index.SetGlobalBuffer((__gm__ int64_t*)ii,entries*2);v.SetGlobalBuffer((__gm__ int32_t*)vi,entries);
table.SetGlobalBuffer((__gm__ int32_t*)stage,OwnerWords*Owners);
Duplicate(row,int32_t(1000),tile);Duplicate(col,int32_t(0),tile);Duplicate(val,int32_t(0),tile);
CreateVecIndex(seq,int32_t(0),tile);PipeBarrier<PIPE_ALL>();
if(n){DataCopyPad(raw,index[start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(col64,index[entries+start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(val,v[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{true,0,0,0});
PipeBarrier<PIPE_ALL>();Cast(row,raw,RoundMode::CAST_NONE,n);Cast(col,col64,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
// Classify inputs from their IEEE bits, including subnormal values and nonfinite exponents.
auto mask=tmp.ReinterpretCast<uint32_t>();auto exp=sorted.ReinterpretCast<uint32_t>();auto mag=exp[L];
Duplicate(mask,uint32_t(0x7f800000),tile);Duplicate(mask[L],uint32_t(0x7fffffff),tile);PipeBarrier<PIPE_V>();
And(exp.ReinterpretCast<uint16_t>(),val.ReinterpretCast<uint16_t>(),mask.ReinterpretCast<uint16_t>(),tile*2);
And(mag.ReinterpretCast<uint16_t>(),val.ReinterpretCast<uint16_t>(),mask[L].ReinterpretCast<uint16_t>(),tile*2);PipeBarrier<PIPE_V>();
Compares(flags,exp.ReinterpretCast<int32_t>(),int32_t(0),CMPMODE::EQ,tile);
Compares(flags[128],mag.ReinterpretCast<int32_t>(),int32_t(0),CMPMODE::EQ,tile);
Compares(flags[256],exp.ReinterpretCast<int32_t>(),int32_t(0x7f800000),CMPMODE::EQ,tile);
Compares(flags[384],mag.ReinterpretCast<float>(),1.0f,CMPMODE::GT,tile);PipeBarrier<PIPE_V>();
Not(flags[128].ReinterpretCast<uint16_t>(),flags[128].ReinterpretCast<uint16_t>(),tile/16);PipeBarrier<PIPE_V>();
And(flags.ReinterpretCast<uint16_t>(),flags.ReinterpretCast<uint16_t>(),flags[128].ReinterpretCast<uint16_t>(),tile/16);
Or(flags[256].ReinterpretCast<uint16_t>(),flags[256].ReinterpretCast<uint16_t>(),flags[384].ReinterpretCast<uint16_t>(),tile/16);PipeBarrier<PIPE_V>();
Or(flags.ReinterpretCast<uint16_t>(),flags.ReinterpretCast<uint16_t>(),flags[256].ReinterpretCast<uint16_t>(),tile/16);PipeBarrier<PIPE_ALL>();
bool bad=false;auto words=(__ubuf__ uint64_t*)flags.GetPhyAddr();for(uint32_t w=0;w<(n+63)/64;++w){uint32_t left=n-w*64;bad|=(words[w]&(left>=64?~uint64_t(0):(uint64_t(1)<<left)-1))!=0;}
ShiftLeft(key.ReinterpretCast<uint32_t>(),row.ReinterpretCast<uint32_t>(),uint32_t(10),tile);
ShiftLeft(coord.ReinterpretCast<uint32_t>(),row.ReinterpretCast<uint32_t>(),uint32_t(9),tile);PipeBarrier<PIPE_V>();
Add(key,key,seq,tile);Add(coord,coord,col,tile);PipeBarrier<PIPE_V>();Cast(sortedKey,key,RoundMode::CAST_NONE,tile);
ShiftLeft(ord,seq.ReinterpretCast<uint32_t>(),uint32_t(2),tile);PipeBarrier<PIPE_V>();Muls(sortedKey,sortedKey,-1.0f,tile);PipeBarrier<PIPE_V>();
Sort<float,true>(sorted,sortedKey,ord,tmp,tile/32);PipeBarrier<PIPE_V>();
Extract(sortedKey,ord,sorted,tile/32);PipeBarrier<PIPE_V>();
if constexpr(CAP<=768){
auto owner=sorted.ReinterpretCast<int32_t>();auto prev=sorted[L].ReinterpretCast<int32_t>();
auto ix=tmp.ReinterpretCast<int32_t>();auto off=tmp[L].ReinterpretCast<int32_t>();
Muls(owner.ReinterpretCast<float>(),sortedKey,-1.0f,tile);CreateVecIndex(ix,int32_t(0),tile);
Duplicate(cursor,int32_t(n),64);PipeBarrier<PIPE_V>();
Adds(owner.ReinterpretCast<float>(),owner.ReinterpretCast<float>(),0.25f,tile);
Adds(off,ix,int32_t(-1),tile);PipeBarrier<PIPE_V>();
Muls(owner.ReinterpretCast<float>(),owner.ReinterpretCast<float>(),1.0f/13312.0f,tile);
Maxs(off,off,int32_t(0),tile);PipeBarrier<PIPE_V>();
Cast(owner,owner.ReinterpretCast<float>(),RoundMode::CAST_FLOOR,tile);
ShiftLeft(off.ReinterpretCast<uint32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(2),tile);PipeBarrier<PIPE_V>();
Gather(prev,owner,off.ReinterpretCast<uint32_t>(),uint32_t(0),tile);PipeBarrier<PIPE_V>();
Compare(flags,owner,prev,CMPMODE::EQ,tile);
auto pattern=pick.ReinterpretCast<uint32_t>();Duplicate(pattern,uint32_t(0),tile/8);PipeBarrier<PIPE_ALL>();
auto bits=(__ubuf__ uint64_t*)flags.GetPhyAddr();auto mask=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
for(uint32_t w=0;w<tile/64;++w)mask[w*4]=w?~bits[w]:(~bits[w]|1);
PipeBarrier<PIPE_ALL>();uint64_t kept=0;
GatherMask(off,ix,pattern,false,0,GatherMaskParams{1,uint16_t(tile/64),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t count=uint32_t(GetGatherMaskRemainCount());
auto starts=(__ubuf__ uint32_t*)off.GetPhyAddr();auto groups=(__ubuf__ uint32_t*)owner.GetPhyAddr();
auto head=(__ubuf__ uint32_t*)cursor.GetPhyAddr();
for(uint32_t u=0;u<count;++u){uint32_t pos=starts[u],id=groups[pos];if(id<Owners)head[id]=pos;}
PipeBarrier<PIPE_ALL>();
}else{
CreateVecIndex(threshold,0.0f,64);Duplicate(progress,0.0f,64);PipeBarrier<PIPE_V>();
Muls(threshold,threshold,-13312.0f,64);PipeBarrier<PIPE_V>();
for(uint32_t step=tile/2;step;step>>=1){
Adds(last,progress,float(int32_t(step-1)),64);PipeBarrier<PIPE_V>();Cast(mid,last,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();
ShiftLeft(mid.ReinterpretCast<uint32_t>(),mid.ReinterpretCast<uint32_t>(),uint32_t(2),64);PipeBarrier<PIPE_V>();
Gather(compareFloat,sortedKey,mid.ReinterpretCast<uint32_t>(),uint32_t(0),64);
Adds(candidate,progress,float(int32_t(step)),64);PipeBarrier<PIPE_V>();
Compare(flags,compareFloat,threshold,CMPMODE::GT,64);PipeBarrier<PIPE_V>();
AscendC::Select(progress,flags,candidate,progress,SELMODE::VSEL_TENSOR_TENSOR_MODE,64);PipeBarrier<PIPE_V>();
}
Cast(cursor,progress,RoundMode::CAST_RINT,64);
}
CreateVecIndex(positions,int32_t(0),TileEntries);PipeBarrier<PIPE_V>();
ShiftRight(ownerOffset.ReinterpretCast<uint32_t>(),positions.ReinterpretCast<uint32_t>(),uint32_t(BinShift),TileEntries);PipeBarrier<PIPE_V>();
ShiftLeft(pick.ReinterpretCast<uint32_t>(),ownerOffset.ReinterpretCast<uint32_t>(),uint32_t(BinShift),TileEntries);
ShiftLeft(ownerOffset.ReinterpretCast<uint32_t>(),ownerOffset.ReinterpretCast<uint32_t>(),uint32_t(2),TileEntries);PipeBarrier<PIPE_V>();
Sub(positions,positions,pick,TileEntries);Gather(pick,cursor,ownerOffset.ReinterpretCast<uint32_t>(),uint32_t(0),TileEntries);PipeBarrier<PIPE_V>();
Add(positions,positions,pick,TileEntries);PipeBarrier<PIPE_V>();
Mins(positions,positions,int32_t(tile-1),TileEntries);PipeBarrier<PIPE_V>();
ShiftLeft(pick.ReinterpretCast<uint32_t>(),positions.ReinterpretCast<uint32_t>(),uint32_t(2),TileEntries);PipeBarrier<PIPE_V>();
Gather(positions.ReinterpretCast<uint32_t>(),ord,pick.ReinterpretCast<uint32_t>(),uint32_t(0),TileEntries);PipeBarrier<PIPE_V>();
Gather(keys,coord,positions.ReinterpretCast<uint32_t>(),uint32_t(0),TileEntries);
Gather(values,val,positions.ReinterpretCast<uint32_t>(),uint32_t(0),TileEntries);PipeBarrier<PIPE_ALL>();
DataCopyExtParams transpose{Owners,BinSize*4,0,(OwnerWords-BinSize)*4,0};
DataCopyPad(table[core*BinSize],keys,transpose);DataCopyPad(table[TileEntries+core*BinSize],values,transpose);
PipeBarrier<PIPE_ALL>();return !bad;
}
__aicore__ inline uint32_t ReceiveBin(GM_ADDR stage,GM_ADDR output){
const uint32_t core=GetBlockIdx();TPipe pipe;TBuf<QuePosition::VECCALC> raw,compact,mask,pat;
pipe.InitBuffer(raw,2*TileEntries*4);pipe.InitBuffer(compact,4*TileEntries*4);pipe.InitBuffer(mask,TileEntries/4);pipe.InitBuffer(pat,TileEntries/2);
auto keys=raw.Get<int32_t>();auto values=keys[TileEntries];auto keptKeys=compact.Get<int32_t>();
auto keptValues=keptKeys[TileEntries];auto rows=keptValues[TileEntries];auto cols=rows[TileEntries];
auto valid=mask.Get<uint8_t>();auto gatherPattern=pat.Get<uint32_t>();
GlobalTensor<int32_t> table,out;table.SetGlobalBuffer((__gm__ int32_t*)stage,OwnerWords*Owners);
out.SetGlobalBuffer((__gm__ int32_t*)output,3*CAP);
DataCopy(keys,table[0],TileEntries);DataCopy(values,table[TileEntries],TileEntries);
Duplicate(gatherPattern,uint32_t(0),TileEntries/8);PipeBarrier<PIPE_ALL>();
Cast(cols.ReinterpretCast<float>(),keys,RoundMode::CAST_NONE,TileEntries);PipeBarrier<PIPE_V>();Compares(valid,cols.ReinterpretCast<float>(),float(int32_t(core*13*512)),CMPMODE::GE,TileEntries);Compares(valid[TileEntries/8],cols.ReinterpretCast<float>(),float(int32_t((core+1)*13*512)),CMPMODE::LT,TileEntries);PipeBarrier<PIPE_V>();And(valid.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),valid[TileEntries/8].ReinterpretCast<uint16_t>(),TileEntries/16);PipeBarrier<PIPE_ALL>();
auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();auto vb=(__ubuf__ uint64_t*)valid.GetPhyAddr();
for(uint32_t w=0;w<TileEntries/64;++w)gp[w*4]=vb[w];PipeBarrier<PIPE_ALL>();
uint64_t kept=0;GatherMask(keptKeys,keys,gatherPattern,false,0,GatherMaskParams{1,TileEntries/64,8,1},kept);
PipeBarrier<PIPE_V>();GatherMask(keptValues,values,gatherPattern,false,0,GatherMaskParams{1,TileEntries/64,8,1},kept);
PipeBarrier<PIPE_ALL>();uint32_t n=uint32_t(GetGatherMaskRemainCount());
if(n && n<=CAP){
ShiftRight(rows.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(9),n);PipeBarrier<PIPE_V>();
ShiftLeft(cols.ReinterpretCast<uint32_t>(),rows.ReinterpretCast<uint32_t>(),uint32_t(9),n);PipeBarrier<PIPE_V>();
Sub(cols,keptKeys,cols,n);PipeBarrier<PIPE_ALL>();
DataCopyExtParams bytes{1,n*4,0,0,0};
DataCopyPad(out,rows,bytes);DataCopyPad(out[CAP],cols,bytes);DataCopyPad(out[2*CAP],keptValues,bytes);
}
PipeBarrier<PIPE_ALL>();return n;
}

__aicore__ inline uint32_t GroupSlots() const {
uint32_t entries=entriesA>entriesB?entriesA:entriesB;
// A row-ordered source slice may belong entirely to one row group.
if constexpr(FullSourceSlice)return ((entries+39)/40+31)/32*32;
return (((entries+159)/160+64+31)/32)*32;
}
__aicore__ __attribute__((noinline)) bool WriteCoordinateKeys(GM_ADDR ii,GM_ADDR vi,GM_ADDR stage,uint32_t entries){
const uint32_t core=GetBlockIdx(),start=entries*core/40,n=entries*(core+1)/40-start;
const uint32_t rounded=(n+63)/64*64;
TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,8448*4);
auto a=arena.Get<int32_t>();auto raw=a.ReinterpretCast<int64_t>();auto col64=raw[1024];auto val=a[4096];
auto row=a[5120];auto col=a[6144];auto mag=a[7168];auto valid=a[8192].ReinterpretCast<uint8_t>();auto encoded=a;auto keptKey=a[1024];auto keptVal=a[2048];auto group=a[3072];auto pat=a[8256].ReinterpretCast<uint32_t>();
GlobalTensor<int64_t> index;GlobalTensor<int32_t> values,out;index.SetGlobalBuffer((__gm__ int64_t*)ii);
values.SetGlobalBuffer((__gm__ int32_t*)vi);out.SetGlobalBuffer((__gm__ int32_t*)stage);
DataCopyPad(raw,index[start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(col64,index[entries+start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(val,values[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();
Cast(row,raw,RoundMode::CAST_NONE,n);Cast(col,col64,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
ShiftLeft(row.ReinterpretCast<uint32_t>(),row.ReinterpretCast<uint32_t>(),uint32_t(9),n);PipeBarrier<PIPE_V>();
Add(row,row,col,n);PipeBarrier<PIPE_V>();Duplicate(col,int32_t(0x7fffffff),n);PipeBarrier<PIPE_ALL>();
DataCopy(encoded,row,(n+7)/8*8);PipeBarrier<PIPE_ALL>();
And(mag.ReinterpretCast<uint16_t>(),val.ReinterpretCast<uint16_t>(),col.ReinterpretCast<uint16_t>(),2*n);PipeBarrier<PIPE_V>();
Maxs(row,mag,int32_t(0x00800000),n);Mins(col,mag,int32_t(0x3f800000),n);PipeBarrier<PIPE_V>();
Compare(valid,row,col,CMPMODE::EQ,((n+63)/64)*64);Compares(valid[128],mag,int32_t(0),CMPMODE::EQ,((n+63)/64)*64);PipeBarrier<PIPE_V>();
Or(valid.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),valid[128].ReinterpretCast<uint16_t>(),(n+15)/16);PipeBarrier<PIPE_ALL>();
auto m=(__ubuf__ uint64_t*)valid.GetPhyAddr();bool ok=true;
for(uint32_t w=0;w<(n+63)/64;++w){uint32_t left=n-w*64;uint64_t expected=left>=64?~uint64_t(0):((uint64_t(1)<<left)-1);ok&=(m[w]&expected)==expected;}
Cast(group.ReinterpretCast<float>(),encoded,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
Adds(group.ReinterpretCast<float>(),group.ReinterpretCast<float>(),0.25f,n);PipeBarrier<PIPE_V>();
Muls(group.ReinterpretCast<float>(),group.ReinterpretCast<float>(),1.0f/(130.0f*512.0f),n);PipeBarrier<PIPE_V>();
Cast(group,group.ReinterpretCast<float>(),RoundMode::CAST_FLOOR,n);Duplicate(pat,uint32_t(0),128);PipeBarrier<PIPE_V>();
uint32_t slots=GroupSlots(),plane=40*slots;auto pm=(__ubuf__ uint64_t*)pat.GetPhyAddr();
for(uint32_t g=0;g<4;++g){
Duplicate(keptKey,int32_t(-1),slots);
Compares(valid,group,int32_t(g),CMPMODE::EQ,rounded);PipeBarrier<PIPE_ALL>();
for(uint32_t w=0;w<rounded/64;++w){uint64_t v=m[w];uint32_t left=n-w*64;if(left<64)v&=(uint64_t(1)<<left)-1;pm[4*w]=v;}
PipeBarrier<PIPE_ALL>();uint64_t kept=0;
GatherMask(keptKey,encoded,pat,false,0,GatherMaskParams{1,uint16_t(rounded/64),8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(keptVal,val,pat,false,0,GatherMaskParams{1,uint16_t(rounded/64),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t picked=uint32_t(GetGatherMaskRemainCount());ok&=picked<=slots;
DataCopy(out[g*plane*2+core*slots],keptKey,slots);DataCopy(out[(g*2+1)*plane+core*slots],keptVal,slots);PipeBarrier<PIPE_ALL>();
}
return ok;
}
__aicore__ __attribute__((noinline)) uint32_t ReadCoordinateRange(GM_ADDR stage,GM_ADDR vi,GM_ADDR selected,uint32_t entries){
constexpr uint32_t tile=12288;const uint32_t first=GetBlockIdx()*13;
TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,46080*4);
auto a=arena.Get<int32_t>();auto keys=a;auto values=a[tile];auto fk=a[2*tile].ReinterpretCast<float>();
auto ck=fk.ReinterpretCast<int32_t>();auto cv=keys;auto row=a[3*tile];auto col=row[CAP];
constexpr uint32_t rangeShift=2*(CAP-768);
auto bits=a[38400+rangeShift].ReinterpretCast<uint8_t>();auto above=bits[tile/8];
auto pat=a[39200+rangeShift].ReinterpretCast<uint32_t>();auto off=a[40800+rangeShift].ReinterpretCast<uint32_t>();auto tmp=a[42400+rangeShift];
// The first two words of each 32-byte gather-mask block encode its 64 data lanes.
CreateVecIndex(off.ReinterpretCast<int32_t>(),int32_t(0),tile/8);PipeBarrier<PIPE_V>();
ShiftRight(tmp.ReinterpretCast<uint32_t>(),off,uint32_t(3),tile/8);PipeBarrier<PIPE_V>();
Muls(tmp,tmp,int32_t(24),tile/8);ShiftLeft(off,off,uint32_t(2),tile/8);PipeBarrier<PIPE_V>();Sub(off.ReinterpretCast<int32_t>(),off.ReinterpretCast<int32_t>(),tmp,tile/8);PipeBarrier<PIPE_V>();
GlobalTensor<int32_t> code,vs,out;code.SetGlobalBuffer((__gm__ int32_t*)stage);vs.SetGlobalBuffer((__gm__ int32_t*)vi);
out.SetGlobalBuffer((__gm__ int32_t*)selected);uint32_t total=0;
for(uint32_t start=0;start<entries;start+=tile){
uint32_t n=entries-start<tile?entries-start:tile,words=(n+63)/64,rounded=words*64;
if(n!=rounded)Duplicate(keys,int32_t(-1),rounded);
PipeBarrier<PIPE_ALL>();DataCopyPad(keys,code[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{true,0,uint8_t((8-(n&7))&7),-1});
DataCopyPad(values,vs[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
PipeBarrier<PIPE_ALL>();Cast(fk,keys,RoundMode::CAST_NONE,rounded);PipeBarrier<PIPE_V>();
Compares(bits,fk,float(int32_t(first*512)),CMPMODE::GE,rounded);Compares(above,fk,float(int32_t((first+13)*512)),CMPMODE::LT,rounded);PipeBarrier<PIPE_V>();
And(bits.ReinterpretCast<uint16_t>(),bits.ReinterpretCast<uint16_t>(),above.ReinterpretCast<uint16_t>(),rounded/16);PipeBarrier<PIPE_V>();
Gather(pat,bits.ReinterpretCast<uint32_t>(),off,uint32_t(0),words*8);PipeBarrier<PIPE_V>();uint64_t kept=0;
GatherMask(ck,keys,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(cv,values,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t count=uint32_t(GetGatherMaskRemainCount());if(total+count>CAP)return CAP+1;
if(count){
ShiftRight(row.ReinterpretCast<uint32_t>(),ck.ReinterpretCast<uint32_t>(),uint32_t(9),count);PipeBarrier<PIPE_V>();
ShiftLeft(col.ReinterpretCast<uint32_t>(),row.ReinterpretCast<uint32_t>(),uint32_t(9),count);PipeBarrier<PIPE_V>();
Sub(col,ck,col,count);PipeBarrier<PIPE_ALL>();
DataCopyExtParams copy{1,count*4,0,0,0};DataCopyPad(out[total],row,copy);DataCopyPad(out[CAP+total],col,copy);DataCopyPad(out[2*CAP+total],cv,copy);
total+=count;PipeBarrier<PIPE_ALL>();
}
}
return total;
}
// PackShortRows checks the total A and B counts over all row owners.
// An interval is accepted only when every entry belongs to this owner.
__aicore__ __attribute__((noinline)) uint32_t ReadOwnerInterval(
GM_ADDR ii, GM_ADDR vi, GM_ADDR selected, uint32_t entries, bool &valid) {
constexpr uint32_t maxEntries=8192;
if(entries>maxEntries){valid=false;return 0;}
TPipe pipe;
TBuf<QuePosition::VECCALC> rowsBuffer, localBuffer;
pipe.InitBuffer(rowsBuffer, maxEntries*8);
pipe.InitBuffer(localBuffer, CAP*32);
auto rows=rowsBuffer.Get<int64_t>();
auto localRows=localBuffer.Get<int64_t>(),localCols=localRows[CAP];
auto result=localBuffer.Get<int32_t>()[4*CAP],cols=result[CAP],values=cols[CAP];
GlobalTensor<int64_t> coord;coord.SetGlobalBuffer((__gm__ int64_t*)ii,2*entries);
GlobalTensor<int32_t> src,dst;
src.SetGlobalBuffer((__gm__ int32_t*)vi,entries);
dst.SetGlobalBuffer((__gm__ int32_t*)selected,3*CAP);
DataCopyPad(rows,coord,DataCopyExtParams{1,entries*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
PipeBarrier<PIPE_ALL>();
const uint32_t first=GetBlockIdx()*13;
auto rr=(__ubuf__ int64_t*)rows.GetPhyAddr();
uint32_t bounds[2];
for(uint32_t side=0;side<2;++side){
uint32_t lo=0,hi=entries,key=first+13*side;
while(lo<hi){
uint32_t mid=(lo+hi)/2;
if(uint32_t(rr[mid])<key)lo=mid+1;else hi=mid;
}
bounds[side]=lo;
}
const uint32_t begin=bounds[0],count=bounds[1]-begin;
if(!count)return 0;
if(count>CAP){valid=false;return 0;}
DataCopyExtParams ci{1,count*8,0,0,0},cv{1,count*4,0,0,0};
DataCopyPad(localRows,coord[begin],ci,DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(localCols,coord[entries+begin],ci,DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(values,src[begin],cv,DataCopyPadExtParams<int32_t>{false,0,0,0});
PipeBarrier<PIPE_ALL>();
Cast(result,localRows,RoundMode::CAST_NONE,count);Cast(cols,localCols,RoundMode::CAST_NONE,count);
PipeBarrier<PIPE_ALL>();
auto row=(__ubuf__ uint32_t*)result.GetPhyAddr();
auto bits=(__ubuf__ uint32_t*)values.GetPhyAddr();
uint32_t bad=0;
for(uint32_t i=0;i<count;++i){
uint32_t mag=bits[i]&0x7fffffff;
bad|=uint32_t(row[i]-first>=13) | uint32_t(mag>0x3f800000) | uint32_t(mag!=0 && mag<0x00800000);
}
valid=valid && !bad;
DataCopyPad(dst,result,cv);DataCopyPad(dst[CAP],cols,cv);DataCopyPad(dst[2*CAP],values,cv);
PipeBarrier<PIPE_ALL>();
return count;
}
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
__aicore__ inline void ShortOutputBounds(bool outputRows,uint32_t core,uint32_t &first,uint32_t &width) const {
first=core*13;width=13;
if(!outputRows || entriesA<=entriesB || logicalRows<=468 || logicalRows>=520)return;
const uint32_t spare=520-logicalRows;
if(core<4){
const uint32_t front=52-spare;
first=core*front/4;width=(core+1)*front/4-first;
}else first-=spare;
}
#endif
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
__attribute__((aligned((ShortLists && !WiderShortRows && VectorPrefix) ? 128 : 4)))
#endif
__aicore__ __attribute__((noinline)) uint32_t ReadOwnedCoo(GM_ADDR ii,GM_ADDR vi,GM_ADDR selected,uint32_t entries,bool &valid){
constexpr bool reuse=WiderShortRows && CAP==768;
constexpr uint32_t tile=reuse?5120:4096,metaBase=reuse?7*tile:9*tile;
constexpr uint32_t maskWords=tile/16,patternWords=tile/8;
uint32_t origin=GetBlockIdx()*13,span=13;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix){
if(entries==entriesA){
ShortOutputBounds(true,GetBlockIdx(),origin,span);
shortRowShift=uint8_t(GetBlockIdx()*13-origin);
}
}
#endif
const int32_t first=int32_t(origin);
TPipe pipe;
TBuf<QuePosition::VECCALC> arena;
static_assert(metaBase+maskWords+3*patternWords+3*CAP<=43264);pipe.InitBuffer(arena,43264*4);
auto mem=arena.Get<int32_t>();
auto rawRows=mem.template ReinterpretCast<int64_t>();
auto rawCols=rawRows[tile];
auto values=mem[4*tile], rows=mem[5*tile], cols=mem[6*tile], packed=mem[reuse?tile:7*tile];
auto packedCols=mem[reuse?2*tile:8*tile], packedValues=packedCols[CAP];
auto bits=mem[metaBase].template ReinterpretCast<uint8_t>();
auto high=bits[tile/8];
auto pat=mem[metaBase+maskWords].template ReinterpretCast<uint32_t>();
auto bitOffsets=mem[metaBase+maskWords+patternWords].template ReinterpretCast<uint32_t>();
auto tmp=mem[metaBase+maskWords+2*patternWords];
auto absMask=mem[metaBase+maskWords+3*patternWords], magnitude=absMask[CAP], normal=magnitude[CAP];
GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ii,2*entries);
GlobalTensor<int32_t> gv,out;gv.SetGlobalBuffer((__gm__ int32_t*)vi,entries);
out.SetGlobalBuffer((__gm__ int32_t*)selected,3*CAP);
uint32_t active=entries<tile?entries:tile;
uint32_t offsetCount=(active+63)/64*8;
CreateVecIndex(bitOffsets.template ReinterpretCast<int32_t>(),int32_t(0),offsetCount);
Duplicate(absMask,int32_t(0x7fffffff),CAP);PipeBarrier<PIPE_V>();
ShiftRight(tmp.template ReinterpretCast<uint32_t>(),bitOffsets,uint32_t(3),offsetCount);
ShiftLeft(bitOffsets,bitOffsets,uint32_t(2),offsetCount);PipeBarrier<PIPE_V>();
Muls(tmp,tmp,int32_t(24),offsetCount);PipeBarrier<PIPE_V>();
Sub(bitOffsets.template ReinterpretCast<int32_t>(),bitOffsets.template ReinterpretCast<int32_t>(),tmp,offsetCount);
uint32_t total=0;
for(uint32_t start=0;start<entries;start+=tile){
uint32_t n=entries-start<tile?entries-start:tile,words=(n+63)/64,rounded=words*64;
if(n!=rounded)Duplicate(rows,int32_t(-1),rounded);
DataCopyPad(rawRows,gi[start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(rawCols,gi[entries+start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(values,gv[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
PipeBarrier<PIPE_ALL>();
Cast(rows,rawRows,RoundMode::CAST_NONE,n);Cast(cols,rawCols,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
// On 910B the int32 scalar comparison supports equality only.
auto rowKeys=rawRows.template ReinterpretCast<float>();
Cast(rowKeys,rows,RoundMode::CAST_NONE,rounded);PipeBarrier<PIPE_V>();
Compares(bits,rowKeys,float(first),CMPMODE::GE,rounded);Compares(high,rowKeys,float(int32_t(origin+span)),CMPMODE::LT,rounded);PipeBarrier<PIPE_V>();
And(bits.template ReinterpretCast<uint16_t>(),bits.template ReinterpretCast<uint16_t>(),high.template ReinterpretCast<uint16_t>(),rounded/16);PipeBarrier<PIPE_V>();
Gather(pat,bits.template ReinterpretCast<uint32_t>(),bitOffsets,uint32_t(0),words*8);PipeBarrier<PIPE_V>();
uint64_t kept=0;
GatherMask(packed,rows,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t count=uint32_t(GetGatherMaskRemainCount());
if(total+count>CAP)return CAP+1;
if(count){
GatherMask(packedCols,cols,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(packedValues,values,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_V>();
And(magnitude.template ReinterpretCast<uint16_t>(),packedValues.template ReinterpretCast<uint16_t>(),absMask.template ReinterpretCast<uint16_t>(),2*count);PipeBarrier<PIPE_V>();
// Same finite normal-or-zero, magnitude-at-most-one guard as group packing.
uint32_t checked=(count+63)/64*64;
Maxs(normal,magnitude,int32_t(0x00800000),count);Mins(packedCols[CAP*2],magnitude,int32_t(0x3f800000),count);PipeBarrier<PIPE_V>();
Compare(bits,normal,packedCols[CAP*2],CMPMODE::EQ,checked);Compares(high,magnitude,int32_t(0),CMPMODE::EQ,checked);PipeBarrier<PIPE_V>();
Or(bits.template ReinterpretCast<uint16_t>(),bits.template ReinterpretCast<uint16_t>(),high.template ReinterpretCast<uint16_t>(),checked/16);PipeBarrier<PIPE_ALL>();
auto masks=(__ubuf__ uint64_t*)bits.GetPhyAddr();
for(uint32_t w=0;w<checked/64;++w){
uint32_t left=count-w*64;uint64_t required=left>=64?~uint64_t(0):((uint64_t(1)<<left)-1);
valid&=(masks[w]&required)==required;
}
DataCopyExtParams copy{1,count*4,0,0,0};
DataCopyPad(out[total],packed,copy);DataCopyPad(out[CAP+total],packedCols,copy);
DataCopyPad(out[2*CAP+total],packedValues,copy);PipeBarrier<PIPE_ALL>();
total+=count;
}
}
return total;
}
__aicore__ inline bool SelectBins(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,uint32_t &na,uint32_t &nb){
auto stage=CAP>768?ic:vc;
bool aOk,bOk;
if constexpr(CAP<=768){
aOk=DispatchSourceBucket(ia,va,stage,entriesA);bOk=DispatchSourceBucket(ib,vb,stage+2*TileEntries*4,entriesB);
}else{aOk=BinChunk(ia,va,stage,entriesA);bOk=BinChunk(ib,vb,stage+2*TileEntries*4,entriesB);}
SyncAll();
auto owned=stage+GetBlockIdx()*OwnerWords*4;
auto selected=vc+GetBlockIdx()*SelectedWords*4;
na=ReceiveBin(owned,selected);nb=ReceiveBin(owned+2*TileEntries*4,selected+PacketB);
if constexpr(CAP>768)SyncAll();
return aOk && bOk && na<=CAP && nb<=CAP;
}
static constexpr uint32_t SpillBase=(PacketBytes+511)/512*512;
__aicore__ inline uint32_t RowsInIndex() const {
uint32_t wholeOwners=outputCapacity*4/(2048*13);
return wholeOwners*13;
}
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
__attribute__((aligned((ShortLists && !WiderShortRows && VectorPrefix) ? 16 : 4)))
#endif
__aicore__ __attribute__((noinline)) bool PackPrimaryIndices(GM_ADDR ws,GM_ADDR out,uint32_t na,uint32_t nb,bool valid){
uint32_t core=GetBlockIdx(),first=13*core,owned=first<innerRows?(innerRows-first<13?innerRows-first:13):0;
const uint32_t bcount=valid?nb:0,n=owned*512;
constexpr uint32_t cellsPerOwner=13*512;
constexpr uint32_t mapOffset=3*CAP, primaryOffset=mapOffset+cellsPerOwner;
constexpr uint32_t countsOffset=primaryOffset+cellsPerOwner, extrasOffset=countsOffset+cellsPerOwner/2;
constexpr uint32_t lookupOffset=extrasOffset+3*cellsPerOwner, bitsOffset=lookupOffset+3*CAP;
constexpr uint32_t patternOffset=bitsOffset+32, metaOffset=patternOffset+CAP/8;
TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,(metaOffset+2496)*4);
auto memory=arena.Get<int32_t>();auto src=memory;auto map=memory[mapOffset];
auto primary=memory[primaryOffset];auto counts=memory[countsOffset].ReinterpretCast<int16_t>();auto extra=memory[extrasOffset];
auto lookup=memory[lookupOffset];auto ord=lookup[CAP];auto chosen=ord[CAP];auto bits=memory[bitsOffset].ReinterpretCast<uint8_t>();
auto pattern=memory[patternOffset].ReinterpretCast<uint32_t>();auto meta=memory[metaOffset];auto flags=meta[16];
GlobalTensor<int32_t> source,pack,globalMeta,globalFlags;
source.SetGlobalBuffer((__gm__ int32_t*)(ws+core*SelectedWords*4+PacketB));
pack.SetGlobalBuffer((__gm__ int32_t*)out);globalMeta.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketMeta));
globalFlags.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketFlags));
DataCopy(src,source,3*CAP);Duplicate(map,int32_t(0),13*512);Duplicate(extra,int32_t(0),13*1536);
Duplicate(meta,int32_t(1),16);Duplicate(pattern,uint32_t(0),CAP/8);PipeBarrier<PIPE_ALL>();
bool bad=!valid;
if(bcount){
Adds(src,src,-int32_t(first),bcount);PipeBarrier<PIPE_V>();
ShiftLeft(src.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(9),bcount);PipeBarrier<PIPE_V>();
Add(src,src,src[CAP],bcount);CreateVecIndex(ord,int32_t(8),bcount);PipeBarrier<PIPE_V>();
ShiftLeft(lookup.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);
ShiftLeft(ord.ReinterpretCast<uint32_t>(),ord.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);PipeBarrier<PIPE_ALL>();
auto cell=(__ubuf__ uint32_t*)src.GetPhyAddr();auto address=(__ubuf__ uint32_t*)map.GetPhyAddr();
for(int32_t b=int32_t(bcount)-1;b>=0;--b)address[cell[b]]=uint32_t(b+8)*4;
}
src.SetValue(2*CAP-8,0);PipeBarrier<PIPE_ALL>();
if(n)Gather(primary,src[2*CAP-8],map.ReinterpretCast<uint32_t>(),uint32_t(0),n);
if(bcount)Gather(chosen,map,lookup.ReinterpretCast<uint32_t>(),uint32_t(0),bcount);
PipeBarrier<PIPE_V>();
if(n){Mins(map,map,int32_t(1),n);PipeBarrier<PIPE_V>();Cast(counts,map,RoundMode::CAST_NONE,n);}
if(bcount){
Compare(bits,chosen,ord,CMPMODE::EQ,((bcount+63)/64)*64);PipeBarrier<PIPE_ALL>();
auto m=(__ubuf__ uint64_t*)bits.GetPhyAddr();auto dst=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
uint32_t words=(bcount+63)/64;for(uint32_t w=0;w<words;++w){
uint32_t left=bcount-w*64;uint64_t v=~m[w];if(left<64)v&=(uint64_t(1)<<left)-1;dst[w*4]=v;
}
PipeBarrier<PIPE_ALL>();uint64_t kept=0;GatherMask(chosen,ord,pattern,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t rest=uint32_t(GetGatherMaskRemainCount());auto list=(__ubuf__ uint32_t*)chosen.GetPhyAddr();
auto cells=(__ubuf__ uint32_t*)src.GetPhyAddr();auto values=(__ubuf__ uint32_t*)src[2*CAP].GetPhyAddr();
auto copies=(__ubuf__ uint16_t*)counts.GetPhyAddr();auto other=(__ubuf__ uint32_t*)extra.GetPhyAddr();
auto h=(__ubuf__ uint32_t*)meta.GetPhyAddr();
for(uint32_t v=0;v<rest;++v){
uint32_t b=(list[v]>>2)-8,cell=cells[b],r=cell>>9,count=uint32_t(copies[cell])+1;
if(count>4){bad=true;break;}
copies[cell]=uint16_t(count);other[(r*3+count-2)*512+(cell&511)]=values[b];
if(h[r]<count)h[r]=count;
}
}
PipeBarrier<PIPE_ALL>();
constexpr uint32_t prefix=CAP<=768?256:512;
uint32_t available=outputCapacity*4;
if constexpr(CAP<=768)available-=16*40*GroupSlots();
else if(n){Cast(map.ReinterpretCast<float>(),counts,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
uint32_t lines=available/prefix,pos=uint32_t(uint64_t(first)*lines/innerRows),limit=uint32_t(uint64_t(first+owned)*lines/innerRows);
for(uint32_t r=0;r<owned;++r){
uint32_t h=uint32_t(meta.GetValue(r)),len=1+h*(512/prefix);
if(pos+len>limit){bad=true;break;}
meta.SetValue(r,(pos<<3)|h);
if constexpr(CAP<=768)DataCopy(pack[pos*prefix],counts[r*512].ReinterpretCast<int32_t>(),prefix);
else DataCopy(pack[pos*prefix],map[r*512],prefix);
DataCopy(pack[(pos+1)*prefix],primary[r*512],512);
if(h>1)DataCopy(pack[(pos+1)*prefix+512],extra[r*1536],(h-1)*512);
pos+=len;
}
PipeBarrier<PIPE_ALL>();if(owned)DataCopyPad(globalMeta[first],meta,DataCopyExtParams{1,owned*4,0,0,0});
flags.SetValue(0,bad?1:0);flags.SetValue(1,na);flags.SetValue(2,nb);PipeBarrier<PIPE_ALL>();
DataCopy(globalFlags[core*8],flags,8);SyncAll();DataCopy(flags,globalFlags,320);PipeBarrier<PIPE_ALL>();
uint32_t ca=0,cb=0;for(uint32_t c=0;c<40;++c){bad|=flags.GetValue(c*8)!=0;ca+=flags.GetValue(c*8+1);cb+=flags.GetValue(c*8+2);}
bad|=ca!=entriesA || cb!=entriesB;if(bad)SyncAll();return !bad;
}
static constexpr uint32_t ShortWidth=WiderShortRows?32:16,ShortRows=512,ShortCells=13*512,ContributionLimit=2048;
template<uint32_t width=ShortWidth>
__aicore__ __attribute__((noinline)) bool PackShortRows(GM_ADDR ic,GM_ADDR vc,uint32_t na,uint32_t nb,bool valid,bool *complete=nullptr){
if constexpr(ShortLists && !WiderShortRows)ICachePreLoad(5);
const uint32_t core=GetBlockIdx(),first=core*13,owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,(3*CAP+(WiderShortRows?39:26)*width+16+320)*4);
auto src=arena.Get<int32_t>(),cols=src[3*CAP],vals=cols[13*width],used=vals[13*width],flags=used[16];
GlobalTensor<int32_t> selected,table,status;
selected.SetGlobalBuffer((__gm__ int32_t*)(vc+core*SelectedWords*4+PacketB));
table.SetGlobalBuffer((__gm__ int32_t*)ic);status.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketFlags));
DataCopy(src,selected,3*CAP);Duplicate(cols,int32_t(-1),13*width);Duplicate(vals,int32_t(0),13*width);Duplicate(used,int32_t(0),16);PipeBarrier<PIPE_ALL>();
auto rr=(__ubuf__ int32_t*)src.GetPhyAddr();auto cc=(__ubuf__ int32_t*)src[CAP].GetPhyAddr();
auto vv=(__ubuf__ int32_t*)src[2*CAP].GetPhyAddr();auto offsets=(__ubuf__ int32_t*)used.GetPhyAddr();
auto outCol=(__ubuf__ int32_t*)cols.GetPhyAddr();auto outVal=(__ubuf__ int32_t*)vals.GetPhyAddr();
bool bad=!valid;
if(WiderShortRows && valid && nb<=CAP-8){
auto mapping=flags[320].ReinterpretCast<uint32_t>();
Duplicate(mapping,uint32_t(0),13*width);PipeBarrier<PIPE_ALL>();
auto gatherOffsets=(__ubuf__ uint32_t*)mapping.GetPhyAddr();
for(uint32_t i=0;i<nb;++i){
uint32_t row=uint32_t(rr[i])-first,lane=uint32_t(offsets[row]);
if(lane>=width){bad=true;break;}
offsets[row]=int32_t(lane+1);gatherOffsets[row*width+lane]=(8+i)*4;
}
src.SetValue(CAP-8,-1);src.SetValue(2*CAP-8,0);PipeBarrier<PIPE_ALL>();
if(owned){
Gather(cols,src[CAP-8],mapping,uint32_t(0),owned*width);
Gather(vals,src[2*CAP-8],mapping,uint32_t(0),owned*width);
}
}else{
if(valid)for(uint32_t i=0;i<nb;++i){
uint32_t row=uint32_t(rr[i])-first,lane=uint32_t(offsets[row]);
if(lane>=width){bad=true;break;}
offsets[row]=int32_t(lane+1);outCol[row*width+lane]=cc[i];outVal[row*width+lane]=vv[i];
}
}
PipeBarrier<PIPE_ALL>();
if(owned){DataCopy(table[first*width],cols,owned*width);DataCopy(table[ShortRows*width+first*width],vals,owned*width);}
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(!WiderShortRows && VectorPrefix && width==16){
for(uint32_t row=0;row<owned;++row)offsets[row]=int32_t((1U<<uint32_t(offsets[row]))-1);
PipeBarrier<PIPE_ALL>();
if(owned)DataCopyPad(table[2*ShortRows*width+first],used,DataCopyExtParams{1,owned*4,0,0,0});
}
#endif
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix && !IntervalSelection && width==16){
CrossCoreSetFlag<0,PIPE_MTE3>(5);return !bad;
}
#endif
flags.SetValue(0,(bad?1:0) | (complete && !valid?2:0));flags.SetValue(1,na);flags.SetValue(2,nb);PipeBarrier<PIPE_ALL>();
DataCopy(status[core*8],flags,8);SyncAll();DataCopy(flags,status,320);PipeBarrier<PIPE_ALL>();
uint32_t ea=0,eb=0,issues=0;
for(uint32_t c=0;c<40;++c){
issues|=uint32_t(flags.GetValue(c*8));
ea+=flags.GetValue(c*8+1);eb+=flags.GetValue(c*8+2);
}
bool covered=ea==entriesA && eb==entriesB;
if(complete)*complete=covered && !(issues&2);
bad=issues!=0 || !covered;if(bad)SyncAll();return !bad;
}
// Two continuation lists per owner absorb isolated B hubs. Their IDs live
// after the primary row table, so ordinary inner indices keep their meaning.
__aicore__ __attribute__((noinline)) bool PackContinuedRows(GM_ADDR ic,GM_ADDR vc,uint32_t na,uint32_t nb,bool valid,bool &covered,bool &hasExtra){
constexpr uint32_t width=24,slots=15*width,tableRows=ShortRows+80;
uint32_t core=GetBlockIdx(),first=core*13,owned=first<innerRows?(innerRows-first<13?innerRows-first:13):0;
TPipe pipe;TBuf<QuePosition::VECCALC> buf;pipe.InitBuffer(buf,(3*CAP+3*slots+32+320)*4);
auto src=buf.Get<int32_t>(),col=src[3*CAP],val=col[slots];auto map=val[slots].ReinterpretCast<uint32_t>();
auto continuation=map[slots].ReinterpretCast<int32_t>(),length=continuation[16],flags=length[16];
GlobalTensor<int32_t> selected,table,status;
selected.SetGlobalBuffer((__gm__ int32_t*)(vc+core*SelectedWords*4+PacketB));
table.SetGlobalBuffer((__gm__ int32_t*)ic);status.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketFlags));
DataCopy(src,selected,3*CAP);Duplicate(map,uint32_t(0),slots);Duplicate(continuation,int32_t(-1),16);Duplicate(length,int32_t(0),16);PipeBarrier<PIPE_ALL>();
bool bad=!valid || nb>CAP-8;uint32_t overflow=0;
if(!bad)for(uint32_t i=0;i<nb;++i){
uint32_t row=uint32_t(src.GetValue(i))-first;
uint32_t ordinal=length.GetValue(row);length.SetValue(row,ordinal+1);
uint32_t list=row;
if(ordinal>=width){
if(ordinal==width){
if(overflow==2){bad=true;break;}
continuation.SetValue(row,int32_t(ShortRows+2*core+overflow++));
}
if(ordinal>=2*width){bad=true;break;}
list=13+uint32_t(continuation.GetValue(row))-(ShortRows+2*core);
ordinal-=width;
}
map.SetValue(list*width+ordinal,(8+i)*4);
}
src.SetValue(CAP-8,-1);src.SetValue(2*CAP-8,0);PipeBarrier<PIPE_ALL>();
Gather(col,src[CAP-8],map,uint32_t(0),slots);Gather(val,src[2*CAP-8],map,uint32_t(0),slots);PipeBarrier<PIPE_ALL>();
if(owned){
DataCopy(table[first*width],col,owned*width);DataCopy(table[(tableRows+first)*width],val,owned*width);
DataCopyPad(table[2*tableRows*width+first],continuation,DataCopyExtParams{1,owned*4,0,0,0});
}
if(overflow){
DataCopy(table[(ShortRows+2*core)*width],col[13*width],overflow*width);
DataCopy(table[(tableRows+ShortRows+2*core)*width],val[13*width],overflow*width);
}
flags.SetValue(0,(bad?1:0)|(!valid?2:0)|(overflow?4:0));flags.SetValue(1,na);flags.SetValue(2,nb);PipeBarrier<PIPE_ALL>();
DataCopy(status[core*8],flags,8);SyncAll();DataCopy(flags,status,320);PipeBarrier<PIPE_ALL>();
uint32_t ea=0,eb=0,summary=0;
for(uint32_t i=0;i<40;++i){summary|=uint32_t(flags.GetValue(i*8));ea+=flags.GetValue(i*8+1);eb+=flags.GetValue(i*8+2);}
covered=ea==entriesA && eb==entriesB && !(summary&2);
hasExtra=(summary&4)!=0;bad=!covered || (summary&1)!=0;
if(bad)SyncAll();
return !bad;
}
template<uint32_t width=ShortWidth,bool Continued=false>
__aicore__ __attribute__((noinline)) bool JoinShortRows(GM_ADDR ic,GM_ADDR vc,uint32_t na,bool hasExtra=false){
constexpr uint32_t tableSize=(ShortRows+(Continued?80:0))*width,limit=ContributionLimit,cells=ShortCells,chunk=width==24?48:(WiderShortRows?16:64),lanes=chunk*width;
const uint32_t core=GetBlockIdx();uint32_t first=13*core,span=13;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix && !Continued)first-=shortRowShift;
#endif
const uint32_t owned=first<logicalRows?((logicalRows-first<span)?logicalRows-first:span):0;
TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,48000*4);
auto mem=arena.Get<int32_t>(),bc=mem,bv=bc[tableSize],a=bv[tableSize];
auto keys=a[3*CAP],prods=keys[limit+8],scratch=prods[limit+8];
GlobalTensor<int32_t> selected,table,status;
selected.SetGlobalBuffer((__gm__ int32_t*)(vc+core*SelectedWords*4));
table.SetGlobalBuffer((__gm__ int32_t*)ic);status.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketNum));
DataCopy(a,selected,3*CAP);DataCopy(bc,table,tableSize*2);
auto relative=scratch,which=relative[lanes],lane=which[lanes],bpos=lane[lanes],col=bpos[lanes],av=col[lanes];
auto row=av[lanes],prod=row[lanes],temp=prod[lanes],packed=temp[lanes];
auto indices=packed[lanes];auto off=indices[lanes].ReinterpretCast<uint32_t>();
auto pat=off[lanes/8];auto mask=pat[lanes/8].ReinterpretCast<uint8_t>();
static_assert(2*tableSize+3*CAP+2*(limit+8)+11*lanes+2*lanes/8+lanes/32<=48000);
bool expansionFailed=false;
if constexpr(Continued)if(hasExtra){
auto meta=keys;DataCopy(meta,table[2*tableSize],ShortRows);PipeBarrier<PIPE_ALL>();
uint32_t needed=na;
for(uint32_t i=0;i<na;++i)needed+=meta.GetValue(a.GetValue(CAP+i))>=0;
if(needed>CAP){expansionFailed=true;na=0;}
else if(needed!=na){
uint32_t dst=needed;
for(uint32_t i=na;i-->0;){
int32_t k=a.GetValue(CAP+i),r=a.GetValue(i),v=a.GetValue(2*CAP+i),next=meta.GetValue(k);
if(next>=0){--dst;a.SetValue(dst,r);a.SetValue(CAP+dst,next);a.SetValue(2*CAP+dst,v);}
--dst;a.SetValue(dst,r);a.SetValue(CAP+dst,k);a.SetValue(2*CAP+dst,v);
}
na=needed;
}
PipeBarrier<PIPE_ALL>();
}
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
constexpr bool Deferred=ShortLists && !WiderShortRows && VectorPrefix && !IntervalSelection && !Continued && width==16;
#else
constexpr bool Deferred=false;
#endif
uint32_t nb=0,nprod=0,realProducts=0;bool unsafe=expansionFailed;
if constexpr(Deferred){nb=na>>16;na&=65535;unsafe|=hasExtra;}

#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(!WiderShortRows && VectorPrefix && !Continued && width==16){
constexpr uint32_t sources=256, ordinalCount=sources*16;
auto maskTable=scratch, maskBySource=maskTable[ShortRows];
auto ordinal=maskBySource[CAP+8], compactOrdinal=ordinal[ordinalCount];
auto selector=compactOrdinal[ordinalCount].ReinterpretCast<uint32_t>();
auto ref=selector[ordinalCount/8].ReinterpretCast<uint32_t>();
auto laneOffset=ref[limit], bOffset=laneOffset[limit];
auto coefficient=bOffset[limit].ReinterpretCast<float>();
auto outputRow=coefficient[limit].ReinterpretCast<int32_t>();
auto inputCol=outputRow[limit];
auto inputValue=inputCol[limit].ReinterpretCast<float>();
static_assert(2*tableSize+3*CAP+2*(limit+8)+ShortRows+CAP+8+2*ordinalCount+ordinalCount/8+7*limit<=48000);
DataCopy(maskTable,table[2*tableSize],ShortRows);
Duplicate(maskBySource,int32_t(0),CAP+8);
Duplicate(selector,uint32_t(0),ordinalCount/8);
CreateVecIndex(ordinal,int32_t(0),ordinalCount);
PipeBarrier<PIPE_ALL>();
if(na){
ShiftLeft(ref,a[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),na);
Adds(a,a,-int32_t(first),na);PipeBarrier<PIPE_V>();
Gather(maskBySource,maskTable,ref,uint32_t(0),na);
ShiftLeft(a.ReinterpretCast<uint32_t>(),a.ReinterpretCast<uint32_t>(),uint32_t(9),na);
ShiftLeft(a[CAP].ReinterpretCast<uint32_t>(),ref,uint32_t(4),na);
PipeBarrier<PIPE_ALL>();
}
auto masks=(__ubuf__ uint32_t*)maskBySource.GetPhyAddr();
auto selection=(__ubuf__ uint64_t*)selector.GetPhyAddr();
for(uint32_t i=0;i<na;i+=sources){
uint32_t n=na-i<sources?na-i:sources, groups=(n+3)/4;
for(uint32_t w=0;w<groups;++w){
auto p=masks+i+4*w;
selection[4*w]=uint64_t(p[0]) | (uint64_t(p[1])<<16) | (uint64_t(p[2])<<32) | (uint64_t(p[3])<<48);
}
PipeBarrier<PIPE_ALL>();
uint64_t kept=0;
GatherMask(compactOrdinal,ordinal,selector,false,0,GatherMaskParams{1,uint16_t(groups),8,1},kept);
PipeBarrier<PIPE_ALL>();
uint32_t count=uint32_t(GetGatherMaskRemainCount()), space=(count+7)/8*8;
if(nprod+space>limit){unsafe=true;break;}
if(!count)continue;
auto index=compactOrdinal.ReinterpretCast<uint32_t>();
ShiftRight(ref,index,uint32_t(4),count);
ShiftLeft(laneOffset,index,uint32_t(28),count);PipeBarrier<PIPE_V>();
ShiftLeft(ref,ref,uint32_t(2),count);
ShiftRight(laneOffset,laneOffset,uint32_t(26),count);PipeBarrier<PIPE_V>();
Gather(bOffset,a[CAP+i].ReinterpretCast<uint32_t>(),ref,uint32_t(0),count);
Gather(coefficient,a[2*CAP+i].ReinterpretCast<float>(),ref,uint32_t(0),count);
Gather(outputRow,a[i],ref,uint32_t(0),count);PipeBarrier<PIPE_V>();
Add(bOffset.ReinterpretCast<int32_t>(),bOffset.ReinterpretCast<int32_t>(),laneOffset.ReinterpretCast<int32_t>(),count);
PipeBarrier<PIPE_V>();
Gather(inputCol,bc,bOffset,uint32_t(0),count);
Gather(inputValue,bv.ReinterpretCast<float>(),bOffset,uint32_t(0),count);PipeBarrier<PIPE_V>();
Add(keys[nprod],outputRow,inputCol,count);
Mul(prods[nprod+8].ReinterpretCast<float>(),coefficient,inputValue,count);PipeBarrier<PIPE_ALL>();
for(uint32_t j=count;j<space;++j){keys.SetValue(nprod+j,int32_t(cells));prods.SetValue(nprod+8+j,0);}
nprod+=space;realProducts+=count;
}
PipeBarrier<PIPE_ALL>();
}else
#endif
{
CreateVecIndex(relative,int32_t(0),lanes);PipeBarrier<PIPE_V>();
if constexpr(width==24){
static_assert(lanes<=1536);
// For 0 <= x < 1536, floor(683*x/16384) equals floor(x/24).
Muls(temp,relative,int32_t(683),lanes);PipeBarrier<PIPE_V>();
ShiftRight(which.ReinterpretCast<uint32_t>(),temp.ReinterpretCast<uint32_t>(),uint32_t(14),lanes);PipeBarrier<PIPE_V>();
Muls(temp,which,int32_t(24),lanes);
}else{
ShiftRight(which.ReinterpretCast<uint32_t>(),relative.ReinterpretCast<uint32_t>(),uint32_t(WiderShortRows?5:4),lanes);PipeBarrier<PIPE_V>();
ShiftLeft(temp.ReinterpretCast<uint32_t>(),which.ReinterpretCast<uint32_t>(),uint32_t(WiderShortRows?5:4),lanes);
}
ShiftLeft(which.ReinterpretCast<uint32_t>(),which.ReinterpretCast<uint32_t>(),uint32_t(2),lanes);PipeBarrier<PIPE_V>();
Sub(lane,relative,temp,lanes);CreateVecIndex(indices,int32_t(0),lanes/8);PipeBarrier<PIPE_V>();
ShiftRight(off,indices.ReinterpretCast<uint32_t>(),uint32_t(3),lanes/8);ShiftLeft(indices.ReinterpretCast<uint32_t>(),indices.ReinterpretCast<uint32_t>(),uint32_t(31),lanes/8);PipeBarrier<PIPE_V>();
ShiftLeft(off,off,uint32_t(3),lanes/8);ShiftRight(indices.ReinterpretCast<uint32_t>(),indices.ReinterpretCast<uint32_t>(),uint32_t(29),lanes/8);PipeBarrier<PIPE_V>();
Add(off.ReinterpretCast<int32_t>(),off.ReinterpretCast<int32_t>(),indices,lanes/8);PipeBarrier<PIPE_ALL>();
if(na){Adds(a,a,-int32_t(first),na);PipeBarrier<PIPE_V>();ShiftLeft(a.ReinterpretCast<uint32_t>(),a.ReinterpretCast<uint32_t>(),uint32_t(9),na);}

for(uint32_t i=0;i<na;i+=chunk){
uint32_t n=(na-i<chunk?na-i:chunk)*width,rounded=(n+63)/64*64;
Gather(bpos,a[CAP+i],which.ReinterpretCast<uint32_t>(),uint32_t(0),n);
Gather(av,a[2*CAP+i],which.ReinterpretCast<uint32_t>(),uint32_t(0),n);
Gather(row,a[i],which.ReinterpretCast<uint32_t>(),uint32_t(0),n);
PipeBarrier<PIPE_V>();if constexpr(width==24)Muls(bpos,bpos,int32_t(24),n);else ShiftLeft(bpos.ReinterpretCast<uint32_t>(),bpos.ReinterpretCast<uint32_t>(),uint32_t(WiderShortRows?5:4),n);PipeBarrier<PIPE_V>();
Add(bpos,bpos,lane,n);PipeBarrier<PIPE_V>();ShiftLeft(bpos.ReinterpretCast<uint32_t>(),bpos.ReinterpretCast<uint32_t>(),uint32_t(2),n);
Duplicate(col,int32_t(-1),rounded);PipeBarrier<PIPE_V>();
Gather(col,bc,bpos.ReinterpretCast<uint32_t>(),uint32_t(0),n);Gather(temp,bv,bpos.ReinterpretCast<uint32_t>(),uint32_t(0),n);PipeBarrier<PIPE_V>();
Compares(mask,col,int32_t(-1),CMPMODE::EQ,rounded);Add(row,row,col,n);
Mul(prod.ReinterpretCast<float>(),av.ReinterpretCast<float>(),temp.ReinterpretCast<float>(),n);PipeBarrier<PIPE_V>();
Not(mask.ReinterpretCast<uint16_t>(),mask.ReinterpretCast<uint16_t>(),rounded/16);PipeBarrier<PIPE_V>();
Gather(pat,mask.ReinterpretCast<uint32_t>(),off,uint32_t(0),rounded/8);PipeBarrier<PIPE_V>();
uint64_t kept=0;GatherMask(packed,row,pat,false,0,GatherMaskParams{1,uint16_t(rounded/64),8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(temp,prod,pat,false,0,GatherMaskParams{1,uint16_t(rounded/64),8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t valid=uint32_t(GetGatherMaskRemainCount()),space=(valid+7)/8*8;
if(nprod+space>limit){unsafe=true;break;}
// A chunk starts on a DMA boundary. Padded lanes use a private sentinel cell.
for(uint32_t j=valid;j<space;++j){packed.SetValue(j,int32_t(cells));temp.SetValue(j,0);}
PipeBarrier<PIPE_ALL>();if(space){DataCopy(keys[nprod],packed,space);DataCopy(prods[nprod+8],temp,space);}
PipeBarrier<PIPE_ALL>();nprod+=space;realProducts+=valid;
}
}
// Sort by output coordinate and original contribution ordinal. Integer keys fit exactly in FP32.
static_assert((cells+1)*limit<16777216);
auto sortKey=mem.ReinterpretCast<float>();auto ord=mem[limit].ReinterpretCast<uint32_t>();
auto sorted=mem[2*limit].ReinterpretCast<float>(),sortTmp=mem[4*limit].ReinterpretCast<float>();
auto coords=mem[6*limit];auto numbers=mem[7*limit].ReinterpretCast<float>();
auto ix=scratch,prev=ix[limit],dupIndex=prev[limit];auto pattern=dupIndex[limit].ReinterpretCast<uint32_t>();
auto ends=pattern[limit/8];auto same=ends[limit/8].ReinterpretCast<uint8_t>();
auto flat=prods;auto compactValues=keys.ReinterpretCast<float>();
uint32_t local=0;
if(realProducts && !unsafe){
uint32_t tile=nprod<=512?512:nprod<=1024?1024:2048,rounded=(realProducts+63)/64*64;
if constexpr(!WiderShortRows && VectorPrefix)tile=(nprod+63)/64*64;
Duplicate(sortKey,-1.0e9f,tile);CreateVecIndex(ix,int32_t(0),tile);PipeBarrier<PIPE_V>();
ShiftLeft(prev.ReinterpretCast<uint32_t>(),keys.ReinterpretCast<uint32_t>(),uint32_t(11),nprod);
ShiftLeft(ord,ix.ReinterpretCast<uint32_t>(),uint32_t(2),tile);PipeBarrier<PIPE_V>();
Add(prev,prev,ix,nprod);PipeBarrier<PIPE_V>();
Cast(sortKey,prev,RoundMode::CAST_NONE,nprod);PipeBarrier<PIPE_V>();Muls(sortKey,sortKey,-1.0f,nprod);PipeBarrier<PIPE_V>();
Sort<float,true>(sorted,sortKey,ord,sortTmp,tile/32);PipeBarrier<PIPE_V>();Extract(sortKey,ord,sorted,tile/32);PipeBarrier<PIPE_V>();
Gather(coords,keys,ord,uint32_t(0),realProducts);
Gather(numbers,prods[8].ReinterpretCast<float>(),ord,uint32_t(0),realProducts);
Adds(dupIndex,ix,int32_t(-1),rounded);PipeBarrier<PIPE_V>();
Maxs(dupIndex,dupIndex,int32_t(0),rounded);PipeBarrier<PIPE_V>();
ShiftLeft(dupIndex.ReinterpretCast<uint32_t>(),dupIndex.ReinterpretCast<uint32_t>(),uint32_t(2),rounded);PipeBarrier<PIPE_V>();
Gather(prev,coords,dupIndex.ReinterpretCast<uint32_t>(),uint32_t(0),rounded);
Adds(numbers,numbers,0.0f,realProducts);PipeBarrier<PIPE_V>();
Compare(same,prev,coords,CMPMODE::EQ,rounded);PipeBarrier<PIPE_ALL>();
auto bm=(__ubuf__ uint64_t*)same.GetPhyAddr();auto duplicates=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
auto last=(__ubuf__ uint64_t*)ends.GetPhyAddr();uint32_t words=rounded/64;
bm[0]&=~uint64_t(1);if(realProducts%64)bm[words-1]&=(uint64_t(1)<<(realProducts%64))-1;
for(uint32_t w=0;w<words;++w){
uint64_t d=bm[w],after=w+1<words?bm[w+1]:0,mask=~((d>>1)|(after<<63));
if(w+1==words && realProducts%64)mask&=(uint64_t(1)<<(realProducts%64))-1;
if constexpr(VectorPrefix){
uint64_t prior=w?bm[w-1]:0;
duplicates[w*4]=d & ((d<<1)|(prior>>63)) & ((d<<2)|(prior>>62)) & ((d<<3)|(prior>>61));
}else if constexpr(WiderShortRows){
const uint64_t carry=w?bm[w-1]>>63:0;
duplicates[w*4]=d&((d<<1)|carry);
}else duplicates[w*4]=d;
last[w*4]=mask;
}
PipeBarrier<PIPE_ALL>();uint64_t used=0;
if constexpr(VectorPrefix){
// Preserve the original left-to-right addition at every coordinate.
auto previousValues=numbers;
auto left=mem[2*limit].ReinterpretCast<float>();
auto pair=mem[3*limit].ReinterpretCast<float>();
auto stage=mem[4*limit].ReinterpretCast<float>();
for(uint32_t level=1;level<4;++level){
Gather(left,previousValues,dupIndex.ReinterpretCast<uint32_t>(),uint32_t(0),realProducts);
PipeBarrier<PIPE_V>();
Add(pair,left,numbers,realProducts);PipeBarrier<PIPE_V>();
AscendC::Select(stage,same,pair,numbers,SELMODE::VSEL_TENSOR_TENSOR_MODE,realProducts);
PipeBarrier<PIPE_V>();
previousValues=stage;
}
GatherMask(dupIndex,ix,pattern,false,0,GatherMaskParams{1,uint16_t(words),8,1},used);
PipeBarrier<PIPE_ALL>();
uint32_t count=uint32_t(GetGatherMaskRemainCount()),previous=limit,run=4;
auto positions=(__ubuf__ uint32_t*)dupIndex.GetPhyAddr();
auto orig=(__ubuf__ float*)numbers.GetPhyAddr();
auto sums=(__ubuf__ float*)stage.GetPhyAddr();
for(uint32_t t=0;t<count;++t){
uint32_t pos=positions[t];run=pos==previous+1?run+1:5;previous=pos;
if(run>24){unsafe=true;break;}
sums[pos]=sums[pos-1]+orig[pos];
}
PipeBarrier<PIPE_ALL>();numbers=stage;
}else if constexpr(WiderShortRows){
auto left=mem[2*limit].ReinterpretCast<float>(),pair=mem[3*limit].ReinterpretCast<float>();
Gather(left,numbers,dupIndex.ReinterpretCast<uint32_t>(),uint32_t(0),realProducts);PipeBarrier<PIPE_V>();
Add(pair,left,numbers,realProducts);PipeBarrier<PIPE_V>();
AscendC::Select(left,same,pair,numbers,SELMODE::VSEL_TENSOR_TENSOR_MODE,realProducts);PipeBarrier<PIPE_V>();
GatherMask(dupIndex,ix,pattern,false,0,GatherMaskParams{1,uint16_t(words),8,1},used);PipeBarrier<PIPE_ALL>();
uint32_t nd=uint32_t(GetGatherMaskRemainCount()),previous=limit,run=2;
auto positions=(__ubuf__ uint32_t*)dupIndex.GetPhyAddr();auto orig=(__ubuf__ float*)numbers.GetPhyAddr();
auto acc=(__ubuf__ float*)left.GetPhyAddr();
for(uint32_t z=0;z<nd;++z){
uint32_t j=positions[z];run=j==previous+1?run+1:3;previous=j;
if(run>24){unsafe=true;break;}
acc[j]=acc[j-1]+orig[j];
}
PipeBarrier<PIPE_ALL>();numbers=left;
}else{
GatherMask(dupIndex,ix,pattern,false,0,GatherMaskParams{1,uint16_t(words),8,1},used);PipeBarrier<PIPE_ALL>();
uint32_t nd=uint32_t(GetGatherMaskRemainCount()),previous=limit,run=1;
auto pos=(__ubuf__ uint32_t*)dupIndex.GetPhyAddr();auto num=(__ubuf__ float*)numbers.GetPhyAddr();
for(uint32_t z=0;z<nd;++z){uint32_t j=pos[z];run=j==previous+1?run+1:2;previous=j;
if(run>24){unsafe=true;break;}num[j]=num[j-1]+num[j];}
}
PipeBarrier<PIPE_ALL>();
GatherMask(flat,coords,ends,false,0,GatherMaskParams{1,uint16_t(words),8,1},used);PipeBarrier<PIPE_V>();
GatherMask(compactValues,numbers,ends,false,0,GatherMaskParams{1,uint16_t(words),8,1},used);PipeBarrier<PIPE_ALL>();
local=uint32_t(GetGatherMaskRemainCount());
}
auto flags=scratch;flags.SetValue(0,unsafe?1:0);flags.SetValue(1,local);
if constexpr(Deferred){flags.SetValue(2,na);flags.SetValue(3,nb);}
PipeBarrier<PIPE_ALL>();
constexpr bool overlap=!WiderShortRows && VectorPrefix;
uint32_t upperLimit=outputCapacity;
if constexpr(overlap){
// Each of the 40 output owners retains at most limit products. The
// index area above that bound is disjoint from the packed B table.
static_assert(40*limit*2>2*tableSize+ShortRows);
upperLimit=outputCapacity<40*limit?outputCapacity:40*limit;
constexpr uint16_t publishedFlag=4;
DataCopy(status[core*8],flags,8);CrossCoreSetFlag<0,PIPE_MTE3>(publishedFlag);
GlobalTensor<int64_t> indices;indices.SetGlobalBuffer((__gm__ int64_t*)ic,2*outputCapacity);
uint32_t start=upperLimit+uint32_t(uint64_t(core)*(outputCapacity-upperLimit)/40);
uint32_t end=upperLimit+uint32_t(uint64_t(core+1)*(outputCapacity-upperLimit)/40);
if(start<end){
auto minus=mem.ReinterpretCast<int64_t>();
uint32_t needed=end-start<6144?end-start:6144;
Duplicate(mem,int32_t(-1),2*needed);PipeBarrier<PIPE_ALL>();
for(uint32_t j=start;j<end;j+=6144){
uint32_t n=end-j<6144?end-j:6144;
DataCopyPad(indices[j],minus,DataCopyExtParams{1,n*8,0,0,0});
DataCopyPad(indices[outputCapacity+j],minus,DataCopyExtParams{1,n*8,0,0,0});
}
PipeBarrier<PIPE_ALL>();
}
CrossCoreWaitFlag<>(publishedFlag);
}else{DataCopy(status[core*8],flags,8);SyncAll();}
DataCopy(flags,status,320);PipeBarrier<PIPE_ALL>();
uint32_t total=0,pos=0,coveredA=0,coveredB=0;bool bad=false;
for(uint32_t c=0;c<40;++c){uint32_t size=uint32_t(flags.GetValue(c*8+1));total+=size;if(c<core)pos+=size;bad|=flags.GetValue(c*8)!=0;
if constexpr(Deferred){coveredA+=uint32_t(flags.GetValue(c*8+2));coveredB+=uint32_t(flags.GetValue(c*8+3));}
}
if constexpr(Deferred)bad|=coveredA!=entriesA || coveredB!=entriesB;
SyncAll();if(bad)return false;
GlobalTensor<int64_t> gi;GlobalTensor<float> gv;gi.SetGlobalBuffer((__gm__ int64_t*)ic);gv.SetGlobalBuffer((__gm__ float*)vc);
auto ci=mem.ReinterpretCast<int64_t>(),ri=ci[limit];
if(local){
auto outRow=scratch,outCol=outRow[limit];
ShiftRight(outRow.ReinterpretCast<uint32_t>(),flat.ReinterpretCast<uint32_t>(),uint32_t(9),local);
ShiftLeft(outCol.ReinterpretCast<uint32_t>(),flat.ReinterpretCast<uint32_t>(),uint32_t(23),local);PipeBarrier<PIPE_V>();
ShiftRight(outCol.ReinterpretCast<uint32_t>(),outCol.ReinterpretCast<uint32_t>(),uint32_t(23),local);
Adds(outRow,outRow,int32_t(first),local);PipeBarrier<PIPE_V>();
Cast(ci,outCol,RoundMode::CAST_NONE,local);Cast(ri,outRow,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
DataCopyPad(gi[pos],ri,DataCopyExtParams{1,local*8,0,0,0});DataCopyPad(gi[outputCapacity+pos],ci,DataCopyExtParams{1,local*8,0,0,0});
DataCopyPad(gv[pos],compactValues,DataCopyExtParams{1,local*4,0,0,0});PipeBarrier<PIPE_ALL>();
}
auto zero=mem[12288].ReinterpretCast<float>();Duplicate(mem,int32_t(-1),12288);Duplicate(zero,0.0f,6144);PipeBarrier<PIPE_ALL>();
uint32_t start=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t j=start;j<end;j+=6144){uint32_t n=end-j<6144?end-j:6144;
if constexpr(overlap){
if(j<upperLimit){uint32_t count=n<upperLimit-j?n:upperLimit-j;
DataCopyPad(gi[j],ci,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(gi[outputCapacity+j],ci,DataCopyExtParams{1,count*8,0,0,0});}
}else{DataCopyPad(gi[j],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gi[outputCapacity+j],ci,DataCopyExtParams{1,n*8,0,0,0});}DataCopyPad(gv[j],zero,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();return true;
}
__aicore__ inline bool PackPackets(GM_ADDR ws,GM_ADDR output,uint32_t acount,uint32_t receivedB,bool valid){
uint32_t bcount=valid?receivedB:0;
const uint32_t core=GetBlockIdx(),first=13*core,split=RowsInIndex();
const uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
constexpr uint32_t pitch=2560;
TPipe pipe;TBuf<QuePosition::VECCALC> block,packed,meta,shared;
pipe.InitBuffer(block,CAP*12);pipe.InitBuffer(packed,13*pitch*4);pipe.InitBuffer(meta,64);pipe.InitBuffer(shared,1280);
auto src=block.Get<int32_t>();auto dense=packed.Get<int32_t>();auto heights=meta.Get<int32_t>();auto flags=shared.Get<int32_t>();
GlobalTensor<int32_t> source,globalMeta,globalFlags,pack;
source.SetGlobalBuffer((__gm__ int32_t*)(ws+core*SelectedWords*4+PacketB),3*CAP);
globalMeta.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketMeta),512);
globalFlags.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketFlags),320);
DataCopy(src,source,CAP*3);Duplicate(dense,int32_t(0),13*pitch);Duplicate(heights,int32_t(CAP<=768?1:0),16);PipeBarrier<PIPE_ALL>();
if(bcount){
Adds(src,src,-int32_t(first),bcount);PipeBarrier<PIPE_V>();
ShiftLeft(src.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(11),bcount);PipeBarrier<PIPE_V>();
Add(src,src,src[CAP],bcount);PipeBarrier<PIPE_ALL>();
}
auto index=(__ubuf__ uint32_t*)src.GetPhyAddr();auto values=(__ubuf__ uint32_t*)src[2*CAP].GetPhyAddr();
auto cells=(__ubuf__ uint32_t*)dense.GetPhyAddr();auto high=(__ubuf__ uint32_t*)heights.GetPhyAddr();
bool bad=!valid;
for(uint32_t b=0;b<bcount;++b){
uint32_t key=index[b],r=key>>11,pos=key+(pitch-2048)*r,count;
if constexpr(CAP<=768){
auto words=(__ubuf__ uint16_t*)(cells+r*pitch);
uint32_t c=key&511,prior=uint32_t(words[c]);
if(!prior){
words[c]=1;cells[pos+256]=values[b];continue;
}
count=prior+1;if(count<=4)words[c]=uint16_t(count);
}else count=cells[pos]+1;
if(count>pitch/512-1){bad=true;break;}
if constexpr(CAP<=768)cells[pos+256+(count-1)*512]=values[b];
else{cells[pos]=count;cells[pos+count*512]=values[b];}if(high[r]<count)high[r]=count;
}
PipeBarrier<PIPE_ALL>();

// Assign each row owner a disjoint part of the index output. Sparse layers
// occupy space only when the input contains multiple B entries at a coordinate.
if(owned){
constexpr uint32_t unit=CAP<=768?256:512;
uint32_t available=outputCapacity*4;
if constexpr(CAP<=768)available-=16*40*GroupSlots();
uint32_t lines=available/unit;
uint32_t pos=uint32_t(uint64_t(first)*lines/innerRows);
uint32_t limit=uint32_t(uint64_t(first+owned)*lines/innerRows);
pack.SetGlobalBuffer((__gm__ int32_t*)output,outputCapacity*4);
for(uint32_t r=0;r<owned;++r){
uint32_t h=high[r];if(!h){if constexpr(CAP<=768)h=1;else continue;}
uint32_t need=1+h*(512/unit);
if(pos+need>limit){bad=true;break;}
auto line=dense[r*pitch];if constexpr(CAP>768)Cast(line.ReinterpretCast<float>(),line,RoundMode::CAST_NONE,512);
high[r]=(pos<<3)|h;PipeBarrier<PIPE_ALL>();
DataCopy(pack[pos*unit],line,need*unit);pos+=need;
}
PipeBarrier<PIPE_ALL>();
DataCopyPad(globalMeta[first],heights,DataCopyExtParams{1,owned*4,0,0,0});
}

flags.SetValue(0,bad?1:0);flags.SetValue(1,acount);flags.SetValue(2,receivedB);PipeBarrier<PIPE_ALL>();
DataCopy(globalFlags[core*8],flags,8);SyncAll();DataCopy(flags,globalFlags,320);PipeBarrier<PIPE_ALL>();
uint32_t na=0,nb=0;for(uint32_t c=0;c<40;++c){bad|=flags.GetValue(c*8)!=0;na+=flags.GetValue(c*8+1);nb+=flags.GetValue(c*8+2);}
bad|=na!=entriesA || nb!=entriesB;
if(bad)SyncAll();return !bad;
}
template<bool CountGuard>
__aicore__ inline void FlushGrouped(LocalTensor<float> data,LocalTensor<float> coefficient,uint32_t active,uint32_t countActive,
LocalTensor<float> sum,LocalTensor<float> absSum,LocalTensor<float> nSum,LocalTensor<float> product,LocalTensor<float> temporary){
SetMaskNorm();SetVectorMask<float>(64);
for(uint32_t r=0;r<4;++r)if(active&(1U<<r))Muls<float,false>(product[r*512],data[r*1024],coefficient.GetValue(r),uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});
PipeBarrier<PIPE_V>();
if constexpr(CountGuard){
if(active==15){
Add<float,false>(sum,sum,product,uint64_t(64),uint8_t(32),BinaryRepeatParams{1,1,1,8,8,8});
}else{
for(uint32_t r=0;r<4;++r)if(active&(1U<<r))
Add<float,false>(sum[r*512],sum[r*512],product[r*512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
}
PipeBarrier<PIPE_V>();
}else{
if(active==15){
Abs<float,false>(temporary,product,uint64_t(64),uint8_t(32),UnaryRepeatParams{1,1,8,8});
Add<float,false>(sum,sum,product,uint64_t(64),uint8_t(32),BinaryRepeatParams{1,1,1,8,8,8});
PipeBarrier<PIPE_V>();
Add<float,false>(absSum,absSum,temporary,uint64_t(64),uint8_t(32),BinaryRepeatParams{1,1,1,8,8,8});
PipeBarrier<PIPE_V>();
}else{
for(uint32_t r=0;r<4;++r)if(active&(1U<<r)){
Abs<float,false>(temporary[r*512],product[r*512],uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});
Add<float,false>(sum[r*512],sum[r*512],product[r*512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
}
PipeBarrier<PIPE_V>();
for(uint32_t r=0;r<4;++r)if(active&(1U<<r))Add<float,false>(absSum[r*512],absSum[r*512],temporary[r*512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
PipeBarrier<PIPE_V>();
}
}
for(uint32_t r=0;r<4;++r)if(countActive&(1U<<r))Add<float,false>(nSum[r*512],nSum[r*512],data[r*1024+512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
PipeBarrier<PIPE_V>();ResetMask();
}
template<bool Layered,bool CountGuard=false>
__aicore__ __attribute__((noinline)) bool RowsGrouped(GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,uint32_t acount){
const uint32_t core=GetBlockIdx(),first=core*13;TPipe pipe;
TBuf<QuePosition::VECCALC> selected,heads,batch,meta,sums,absolute,number,product,temporary,mask,outcol,outval,counts,prefix,slotmeta,result;
pipe.InitBuffer(selected,3*CAP*4);pipe.InitBuffer(heads,64);pipe.InitBuffer(batch,32768);pipe.InitBuffer(meta,2048);
pipe.InitBuffer(sums,8192);pipe.InitBuffer(absolute,8192);pipe.InitBuffer(number,8192);pipe.InitBuffer(product,8192);pipe.InitBuffer(temporary,8192);
pipe.InitBuffer(mask,256);pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,64);pipe.InitBuffer(prefix,2304);pipe.InitBuffer(slotmeta,512);pipe.InitBuffer(result,128);
GlobalTensor<int32_t> ga,gm,gcounts,gflags;GlobalTensor<float> gd,gn;
ga.SetGlobalBuffer((__gm__ int32_t*)(ws+ASEL+core*CAP*12),3*CAP);gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*512);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);
gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+NUMFLAGS),320);
TBuf<QuePosition::VECCALC> stage;
pipe.InitBuffer(stage,13*512*8);
auto stageCols=stage.Get<int32_t>();auto stageValues=stage.Get<float>()[13*512];
auto ix=selected.Get<int32_t>();auto layers=meta.Get<int32_t>();auto cnt=counts.Get<int32_t>();
auto data=batch.Get<float>();auto coef=slotmeta.Get<float>();auto kind=slotmeta.Get<uint32_t>()[64];
auto sum=sums.Get<float>();auto absSum=absolute.Get<float>();auto nSum=number.Get<float>();auto prod=product.Get<float>();auto temp=temporary.Get<float>();auto res=result.Get<float>();
auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto identity=prefix.Get<int32_t>();auto gatherPattern=prefix.Get<uint32_t>()[512];
DataCopy(ix,ga,3*CAP);DataCopy(layers,gm,512);Duplicate(cnt,int32_t(0),16);CreateVecIndex(identity,int32_t(0),512);Duplicate(gatherPattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)selected.Get<float>()[2*CAP].GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
// Find row boundaries once; consecutive links can be generated in one vector pass.
TBuf<QuePosition::VECCALC> schedule;
GlobalTensor<float> extra,spill;
const uint32_t indexRoom=(uint64_t(outputCapacity)*16-ExtraValues)/(512*4);
if constexpr(Layered && CAP>768)spill.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
if constexpr(Layered){
pipe.InitBuffer(schedule,(4*CAP+512+16)*4);
auto local=schedule.Get<int32_t>();auto base=local[4*CAP];auto cursor=base[512];
GlobalTensor<int32_t> where;where.SetGlobalBuffer((__gm__ int32_t*)(ws+ExtraMeta),512);
extra.SetGlobalBuffer((__gm__ float*)(ws+ExtraValues),(uint64_t(outputCapacity)*16-ExtraValues)/4);
DataCopy(base,where,512);Duplicate(heads.Get<int32_t>(),int32_t(0),16);PipeBarrier<PIPE_ALL>();
for(uint32_t a=0;a<acount;++a)head[uint32_t(ip[a])-first+1]+=layers.GetValue(uint32_t(ip[CAP+a]));
for(uint32_t r=0;r<13;++r){head[r+1]+=head[r];cursor.SetValue(r,head[r]);}
for(uint32_t a=0;a<acount;++a){
uint32_t r=uint32_t(ip[a])-first,k=uint32_t(ip[CAP+a]),n=layers.GetValue(k),pos=cursor.GetValue(r);
for(uint32_t l=0;l<n;++l)local.SetValue(pos+l,(a<<2)|l);
cursor.SetValue(r,pos+n);
}
}else{
head[0]=0;uint32_t boundary=0;
#pragma unroll 1
for(uint32_t r=1;r<13;++r){uint32_t low=boundary,high=acount;
while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(ip[mid])<first+r)low=mid+1;else high=mid;}
boundary=low;head[r]=int32_t(boundary);
}
head[13]=int32_t(acount);
}
auto ready0=pipe.AllocEventID<HardEvent::MTE2_V>();auto ready1=pipe.AllocEventID<HardEvent::MTE2_V>();
auto free0=pipe.AllocEventID<HardEvent::V_MTE2>();auto free1=pipe.AllocEventID<HardEvent::V_MTE2>();
bool unsafe=false;uint32_t activeHalf[2]={0,0},countHalf[2]={0,0};
for(uint32_t rr=0;rr<13&&first+rr<logicalRows;rr+=4){
uint32_t ownedRows=13-rr;if(ownedRows>4)ownedRows=4;if(ownedRows>logicalRows-first-rr)ownedRows=logicalRows-first-rr;
uint32_t starts[4], lengths[4], rounds=0;
for(uint32_t r=0;r<ownedRows;++r){
starts[r]=uint32_t(head[rr+r]);
lengths[r]=uint32_t(head[rr+r+1])-starts[r];
if(lengths[r]>rounds)rounds=lengths[r];
}
Duplicate(sum,0.0f,2048);if constexpr(!CountGuard)Duplicate(absSum,0.0f,2048);Duplicate(nSum,0.0f,2048);PipeBarrier<PIPE_ALL>();
uint32_t writeHalf=0,freeMask=0;int32_t pending=-1;
for(uint32_t q=0;q<rounds;++q){
if(freeMask&(1U<<writeHalf)){WaitFlag<HardEvent::V_MTE2>(writeHalf?free1:free0);freeMask&=~(1U<<writeHalf);}
uint32_t active=0,countActive=0;
for(uint32_t r=0;r<ownedRows;++r){
if(q>=lengths[r])continue;
uint32_t a=starts[r]+q,layer=0;
if constexpr(Layered){uint32_t item=schedule.Get<int32_t>().GetValue(a);a=item>>2;layer=item&3;}
uint32_t k=uint32_t(ip[CAP+a]);
if constexpr(!Layered){if(layers.GetValue(k)==0)continue;}
active|=1U<<r;coef.SetValue(writeHalf*4+r,vp[a]);
if constexpr(Layered){
if(layer){
uint32_t index=uint32_t(schedule.Get<int32_t>().GetValue(4*CAP+k))+layer-1;
if constexpr(CAP>768){
if(index>=indexRoom)DataCopy(data[(writeHalf*8+r*2)*512],spill[(index-indexRoom)*512],512);
else DataCopy(data[(writeHalf*8+r*2)*512],extra[index*512],512);
}else DataCopy(data[(writeHalf*8+r*2)*512],extra[index*512],512);
continue;
}
}
countActive|=1U<<r;
DataCopy(data[(writeHalf*8+r*2)*512],gd[k*512],512);
DataCopy(data[(writeHalf*8+r*2+1)*512],gn[k*512],512);
}
if(!active)continue;
activeHalf[writeHalf]=active;countHalf[writeHalf]=countActive;SetFlag<HardEvent::MTE2_V>(writeHalf?ready1:ready0);
if(pending>=0){uint32_t h=uint32_t(pending);WaitFlag<HardEvent::MTE2_V>(h?ready1:ready0);
FlushGrouped<CountGuard>(data[h*8*512],coef[h*4],activeHalf[h],(Layered?countHalf[h]:activeHalf[h]),sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>(h?free1:free0);freeMask|=1U<<h;
}
pending=int32_t(writeHalf);writeHalf^=1;
}
if(pending>=0){uint32_t h=uint32_t(pending);WaitFlag<HardEvent::MTE2_V>(h?ready1:ready0);
FlushGrouped<CountGuard>(data[h*8*512],coef[h*4],activeHalf[h],(Layered?countHalf[h]:activeHalf[h]),sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>(h?free1:free0);freeMask|=1U<<h;
}
if(freeMask&1U)WaitFlag<HardEvent::V_MTE2>(free0);if(freeMask&2U)WaitFlag<HardEvent::V_MTE2>(free1);PipeBarrier<PIPE_ALL>();
for(uint32_t r=0;r<ownedRows;++r){uint32_t row=first+rr+r;
auto sum=sums.Get<float>()[r*512];auto absSum=absolute.Get<float>()[r*512];auto nSum=number.Get<float>()[r*512];
auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>()[r*8].GetPhyAddr();
if constexpr(CountGuard){
// Both operands have magnitude <= 1. For at most 24 contributions,
// two FP32 dot products in the original order differ by at most
// 2*24*gamma(25) < 7.16e-5, plus < 1e-34 from flushed tiny terms.
ReduceMax(res,nSum,data,512);
}else{
// n<=4*CAP. Guarddifference bound includes FMA/separate rounding and underflow.
// LimitabsSum wellbelowoverflow; nonfinite/subnormalinputs wereexcluded inPrepare.
ReduceMax(res,absSum,data,512);PipeBarrier<PIPE_V>();
Mul(prod,nSum,absSum,512);PipeBarrier<PIPE_V>();Muls(prod,prod,0.000000476837158203125f,512);PipeBarrier<PIPE_V>();Adds(prod,prod,1.0e-30f,512);
Abs(temp,sum,512);PipeBarrier<PIPE_V>();Muls(temp,temp,0.00005f,512);PipeBarrier<PIPE_V>();Adds(temp,temp,0.00005f,512);PipeBarrier<PIPE_V>();
Sub(prod,prod,temp,512);PipeBarrier<PIPE_V>();ReduceMax(res[8],prod,data,512);
}
// nSum counts COO matches, including explicit zeros and cancelled products.
Compares(mask.Get<uint8_t>()[r*64],nSum,0.0f,CMPMODE::GT,512);
auto ready=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(ready);WaitFlag<HardEvent::V_S>(ready);
if constexpr(CountGuard){if(!(res.GetValue(0)<=24.0f)){unsafe=true;break;}}
else if(!(res.GetValue(0)<=1.0e30f)||!(res.GetValue(8)<=0.0f)){unsafe=true;break;}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(stageValues[(rr+r)*512],sum,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();GatherMask(stageCols[(rr+r)*512],identity,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());cnt.SetValue(rr+r,int32_t(n));PipeBarrier<PIPE_ALL>();
PipeBarrier<PIPE_ALL>();
}
if(unsafe)break;
}
pipe.ReleaseEventID<HardEvent::MTE2_V>(ready0);pipe.ReleaseEventID<HardEvent::MTE2_V>(ready1);
pipe.ReleaseEventID<HardEvent::V_MTE2>(free0);pipe.ReleaseEventID<HardEvent::V_MTE2>(free1);
uint32_t owned=first<logicalRows?((logicalRows-first<13)?logicalRows-first:13):0;
auto ff=result.Get<int32_t>();Duplicate(ff,int32_t(0),8);PipeBarrier<PIPE_ALL>();ff.SetValue(0,unsafe?1:0);PipeBarrier<PIPE_ALL>();DataCopy(gflags[core*8],ff,8);
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();
auto flags=batch.Get<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();bool bad=false;for(uint32_t c=0;c<40;++c)if(flags.GetValue(c*8)!=0)bad=true;
if(bad){SyncAll();return false;}
cnt=batch.Get<int32_t>();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();SyncAll();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM contributions retain their original coordinate order.
auto prefixValues=batch.Get<float>()[4096];Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
uint32_t total=uint32_t(int32_t(prefixValues.GetValue(512)));
uint32_t offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
auto ci=batch.Get<int64_t>()[256];auto rows=batch.Get<int64_t>()[768];
for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
Cast(ci,stageCols[(row-first)*512],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],stageValues[(row-first)*512],DataCopyExtParams{1,n*4,0,0,0});
offset+=n;PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();return true;
}
__aicore__ inline void AccumulatePackets(LocalTensor<float> data,LocalTensor<float> sum,LocalTensor<float> counts,
LocalTensor<float> scale,LocalTensor<uint32_t> heights,uint32_t n){
constexpr uint32_t prefix=CAP<=768?256:512,stride=4*512+prefix;
for(uint32_t x=0;x<n;++x){
uint8_t repeats=uint8_t(heights.GetValue(x)*8);
Muls<float,false>(data[x*stride+prefix],data[x*stride+prefix],scale.GetValue(x),uint64_t(64),repeats,UnaryRepeatParams{1,1,8,8});
}
PipeBarrier<PIPE_V>();
for(uint32_t x=0;x<n;++x){
if constexpr(CAP<=768){
Add<int32_t,false>(counts.ReinterpretCast<int32_t>(),counts.ReinterpretCast<int32_t>(),data[x*stride].ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
}else Add<float,false>(counts,counts,data[x*stride],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
uint32_t h=heights.GetValue(x);
for(uint32_t l=0;l<h;++l){
Add<float,false>(sum,sum,data[x*stride+prefix+l*512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});
PipeBarrier<PIPE_V>();
}
}
}
__aicore__ inline void LoadSequential(LocalTensor<float> data,GlobalTensor<float> packets,
__ubuf__ uint32_t *descriptor,int32_t start,uint32_t n){
for(uint32_t x=0;x<n;++x){
uint32_t entry=descriptor[start+x];
DataCopy(data[x*2304],packets[(entry>>3)*256],256+(entry&7)*512);
}
}
__aicore__ inline void SumSequential(LocalTensor<float> data,LocalTensor<float> sum,LocalTensor<float> counts,
__ubuf__ uint32_t *descriptor,__ubuf__ float *scale,int32_t start,uint32_t n){
for(uint32_t x=0;x<n;++x){
uint32_t h=descriptor[start+x]&7;
auto values=data[x*2304+256];
Muls<float,false>(values,values,float(scale[start+x]),uint64_t(64),uint8_t(h*8),UnaryRepeatParams{1,1,8,8});
}
PipeBarrier<PIPE_V>();
auto pairs=counts.ReinterpretCast<int32_t>();
for(uint32_t x=0;x<n;++x){
uint32_t h=descriptor[start+x]&7;auto record=data[x*2304];
Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
Add<float,false>(sum,sum,record[256],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
if(h>=2){Add<float,false>(sum,sum,record[768],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
if(h>=3){Add<float,false>(sum,sum,record[1280],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
if(h==4){Add<float,false>(sum,sum,record[1792],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
}
}
__aicore__ __attribute__((noinline)) bool PacketRows(GM_ADDR ic,GM_ADDR vc,uint32_t acount){
const uint32_t core=GetBlockIdx();uint32_t first=core*13;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix)first-=shortRowShift;
#endif
TPipe pipe;TBuf<QuePosition::VECCALC> selected,meta,links,heads,batch,sums,number,output,counts,result,stage,idx,pattern,mask;
constexpr uint32_t slots=CAP<=768?12:8,prefix=CAP<=768?256:512,packetStride=4*512+prefix;
pipe.InitBuffer(selected,3*CAP*4);pipe.InitBuffer(meta,2048);pipe.InitBuffer(links,CAP*4);pipe.InitBuffer(heads,64);
pipe.InitBuffer(batch,slots*packetStride*4);pipe.InitBuffer(sums,2048);pipe.InitBuffer(number,2048);pipe.InitBuffer(output,4096);
pipe.InitBuffer(counts,64);pipe.InitBuffer(result,64);pipe.InitBuffer(stage,13*512*8);
pipe.InitBuffer(idx,2048);pipe.InitBuffer(pattern,256);pipe.InitBuffer(mask,64);
GlobalTensor<int32_t> ga,gm,gcounts,gflags;GlobalTensor<float> packets,spill;
ga.SetGlobalBuffer((__gm__ int32_t*)(vc+core*SelectedWords*4),3*CAP);
if constexpr(CAP<=768)spill.SetGlobalBuffer((__gm__ float*)(vc+SpillBase),(outputCapacity*4-SpillBase)/4);
gm.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketMeta),512);packets.SetGlobalBuffer((__gm__ float*)ic,outputCapacity*4);
gcounts.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketCounts),512);gflags.SetGlobalBuffer((__gm__ int32_t*)(vc+PacketNum),320);
auto sx=selected.Get<int32_t>();auto info=meta.Get<int32_t>();auto cnt=counts.Get<int32_t>();auto data=batch.Get<float>();
auto oc=output.Get<int32_t>();auto ov=output.Get<float>()[512];auto identity=idx.Get<int32_t>();auto gatherPattern=pattern.Get<uint32_t>();
auto stageCols=stage.Get<int32_t>();auto stageValues=stage.Get<float>()[13*512];auto sum=sums.Get<float>();auto nn=number.Get<float>();
DataCopy(sx,ga,3*CAP);DataCopy(info,gm,512);Duplicate(cnt,int32_t(0),16);Duplicate(heads.Get<int32_t>(),int32_t(-1),16);
Duplicate(gatherPattern,uint32_t(0),64);CreateVecIndex(identity,int32_t(0),512);PipeBarrier<PIPE_ALL>();
auto val=(__ubuf__ float*)selected.Get<float>()[2*CAP].GetPhyAddr();
auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
auto descriptor=(__ubuf__ uint32_t*)sx.GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
const uint32_t tile=acount<=512?512:1024;
auto sortKey=data;auto ord=data[1024].ReinterpretCast<uint32_t>();auto sorted=data[2048];auto tmp=data[4096];
auto offsets=data[6144].ReinterpretCast<uint32_t>();auto scaledIndex=data[7168].ReinterpretCast<uint32_t>();
auto dx=data[8192].ReinterpretCast<int32_t>();auto floats=data[9216];
Duplicate(sortKey,-1.0e9f,tile);CreateVecIndex(ord.ReinterpretCast<int32_t>(),int32_t(0),tile);PipeBarrier<PIPE_V>();
if(acount){
ShiftLeft(dx.ReinterpretCast<uint32_t>(),sx.ReinterpretCast<uint32_t>(),uint32_t(10),acount);
ShiftLeft(scaledIndex,sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),acount);PipeBarrier<PIPE_V>();
Add(dx,dx,ord.ReinterpretCast<int32_t>(),acount);PipeBarrier<PIPE_V>();Cast(sortKey,dx,RoundMode::CAST_NONE,acount);
Gather(dx,info,scaledIndex,uint32_t(0),acount);PipeBarrier<PIPE_V>();Muls(sortKey,sortKey,-1.0f,acount);
}
ShiftLeft(ord,ord,uint32_t(2),tile);PipeBarrier<PIPE_V>();
Sort<float,true>(sorted,sortKey,ord,tmp,tile/32);PipeBarrier<PIPE_V>();Extract(sortKey,offsets,sorted,tile/32);PipeBarrier<PIPE_V>();
if(acount){
Gather(sx,dx,offsets,uint32_t(0),acount);
Gather(floats,selected.Get<float>()[2*CAP],offsets,uint32_t(0),acount);PipeBarrier<PIPE_V>();
DataCopy(selected.Get<float>()[2*CAP],floats,(acount+7)/8*8);
}
PipeBarrier<PIPE_ALL>();head[0]=0;
auto key=(__ubuf__ float*)sortKey.GetPhyAddr();
for(uint32_t r=1;r<13;++r){
uint32_t lo=head[r-1],hi=acount;float cutoff=-float(int32_t((first+r)*1024));
while(lo<hi){uint32_t mid=(lo+hi)>>1;if(key[mid]>cutoff)lo=mid+1;else hi=mid;}
head[r]=lo;
}
head[13]=acount;
TBuf<QuePosition::VECCALC> parameters;pipe.InitBuffer(parameters,128);
auto coeff=parameters.Get<float>();auto layers=parameters.Get<uint32_t>()[16];
auto firstReady=pipe.AllocEventID<HardEvent::MTE2_V>();auto secondReady=pipe.AllocEventID<HardEvent::MTE2_V>();
auto firstFree=pipe.AllocEventID<HardEvent::V_MTE2>();auto secondFree=pipe.AllocEventID<HardEvent::V_MTE2>();
bool unsafe=false;
for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
Duplicate(sum,0.0f,512);Duplicate(nn,0.0f,512);PipeBarrier<PIPE_V>();
int32_t a=head[rr],endA=head[rr+1];uint32_t half=0,freeMask=0,pendingN=0;
SetMaskNorm();SetVectorMask<float>(64);
if constexpr(CAP<=768){
if(a<endA){
int32_t prev=a;uint32_t pn=endA-a>6?6:uint32_t(endA-a);
LoadSequential(data,packets,descriptor,prev,pn);
SetFlag<HardEvent::MTE2_V>(firstReady);a+=pn;
bool mustWait=false;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix){
for(;;){
const bool hasNext=a<endA;
uint32_t next=half^1,n=0;
if(hasNext){
n=endA-a>6?6:uint32_t(endA-a);
if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
LoadSequential(data[next*6*2304],packets,descriptor,a,n);
SetFlag<HardEvent::MTE2_V>(next?secondReady:firstReady);
}
WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
SumSequential(data[half*6*2304],sum,nn,descriptor,val,prev,pn);
if(!hasNext){
if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
break;
}
SetFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);
mustWait=true;prev=a;pn=n;a+=n;half=next;
}
}else
#endif
{
while(a<endA){
uint32_t next=half^1,n=endA-a>6?6:uint32_t(endA-a);
if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
LoadSequential(data[next*6*2304],packets,descriptor,a,n);
SetFlag<HardEvent::MTE2_V>(next?secondReady:firstReady);
WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
SumSequential(data[half*6*2304],sum,nn,descriptor,val,prev,pn);
SetFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);
mustWait=true;prev=a;pn=n;a+=n;half=next;
}
WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
SumSequential(data[half*6*2304],sum,nn,descriptor,val,prev,pn);
if(mustWait)WaitFlag<HardEvent::V_MTE2>(half?firstFree:secondFree);
}
}
}else{
while(a<endA){
if(freeMask&(1U<<half)){WaitFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);freeMask^=1U<<half;}
uint32_t n=0;
while(n<slots/2 && a<endA){
uint32_t entry=descriptor[a];
if(entry){
uint32_t h=entry&7,slot=half*(slots/2)+n++;
DataCopy(data[slot*packetStride],packets[(entry>>3)*prefix],h*512+prefix);
coeff.SetValue(slot,val[a]);layers.SetValue(slot,h);
}
++a;
}
if(!n)continue;
SetFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
uint32_t previous=half^1,off=previous*(slots/2);
if(pendingN){
WaitFlag<HardEvent::MTE2_V>(previous?secondReady:firstReady);
AccumulatePackets(data[off*packetStride],sum,nn,coeff[off],layers[off],pendingN);
SetFlag<HardEvent::V_MTE2>(previous?secondFree:firstFree);freeMask|=1U<<previous;
}
pendingN=n;half=previous;
}
if(pendingN){
uint32_t previous=half^1,off=previous*(slots/2);
WaitFlag<HardEvent::MTE2_V>(previous?secondReady:firstReady);
AccumulatePackets(data[off*packetStride],sum,nn,coeff[off],layers[off],pendingN);
}
if(freeMask&1)WaitFlag<HardEvent::V_MTE2>(firstFree);
if(freeMask&2)WaitFlag<HardEvent::V_MTE2>(secondFree);
}
ResetMask();PipeBarrier<PIPE_ALL>();
if constexpr(CAP<=768){
Cast(data,nn.ReinterpretCast<int16_t>(),RoundMode::CAST_NONE,512);PipeBarrier<PIPE_V>();
DataCopy(nn,data,512);PipeBarrier<PIPE_ALL>();
}
ReduceMax(result.Get<float>(),nn,data,512);Compares(mask.Get<uint8_t>(),nn,0.0f,CMPMODE::GT,512);PipeBarrier<PIPE_ALL>();
if(!(result.Get<float>().GetValue(0)<=24.0f)){unsafe=true;break;}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];PipeBarrier<PIPE_ALL>();
uint64_t kept=0;GatherMask(stageValues[rr*512],sum,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);
PipeBarrier<PIPE_V>();GatherMask(stageCols[rr*512],identity,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);
PipeBarrier<PIPE_ALL>();cnt.SetValue(rr,int32_t(GetGatherMaskRemainCount()));
}
pipe.ReleaseEventID<HardEvent::MTE2_V>(firstReady);pipe.ReleaseEventID<HardEvent::MTE2_V>(secondReady);
pipe.ReleaseEventID<HardEvent::V_MTE2>(firstFree);pipe.ReleaseEventID<HardEvent::V_MTE2>(secondFree);
uint32_t owned=first<logicalRows?((logicalRows-first<13)?logicalRows-first:13):0;
uint32_t total=0,offset=0;
if constexpr(CAP<=768){
auto ff=result.Get<int32_t>();
uint32_t local=0;
for(uint32_t r=0;r<owned;++r)local+=uint32_t(cnt.GetValue(r));
ff.SetValue(0,unsafe?1:0);ff.SetValue(1,int32_t(local));PipeBarrier<PIPE_ALL>();
DataCopy(gflags[core*8],ff,8);SyncAll();
auto flags=batch.Get<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();
bool bad=false;
for(uint32_t c=0;c<40;++c){
uint32_t count=uint32_t(flags.GetValue(c*8+1));
total+=count;if(c<core)offset+=count;
bad|=flags.GetValue(c*8)!=0;
}
SyncAll();if(bad)return false;
}else{
auto ff=result.Get<int32_t>();Duplicate(ff,int32_t(0),8);PipeBarrier<PIPE_ALL>();ff.SetValue(0,unsafe?1:0);PipeBarrier<PIPE_ALL>();DataCopy(gflags[core*8],ff,8);
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();
auto flags=batch.Get<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();bool bad=false;for(uint32_t c=0;c<40;++c)if(flags.GetValue(c*8)!=0)bad=true;
if(bad){SyncAll();return false;}
cnt=batch.Get<int32_t>();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();SyncAll();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM contributions retain their original coordinate order.
auto prefixValues=batch.Get<float>()[4096];Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
total=uint32_t(int32_t(prefixValues.GetValue(512)));
offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
}
GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
auto ci=batch.Get<int64_t>()[256];auto rows=batch.Get<int64_t>()[768];
for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(CAP<=768?row-first:row));if(!n)continue;
Cast(ci,stageCols[(row-first)*512],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],stageValues[(row-first)*512],DataCopyExtParams{1,n*4,0,0,0});
offset+=n;PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();return true;
}
public:
__aicore__ inline bool Try(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
if(t.u*2*sizeof(int64_t)<ScratchBytes)return false;
logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);
// A decreasing row pair proves that the binary-search preparation cannot be used.
// All cores inspect the same prefix, so the return is uniform across the block group.
auto rows=(__gm__ int64_t*)ia;
for(uint32_t j=1;j<8 && j<entriesA;++j)if(rows[j]<rows[j-1])return false;
unitBounded=true;bool invalid=false;
uint32_t acount=Select(ia,va,ic,ASEL,entriesA,invalid);
uint32_t bcount=Select(ib,vb,ic,BSEL,entriesB,invalid);
if(!Prepare(ic,acount,bcount,invalid) || !PackBUnique(ic,bcount))return false;
if(unitBounded && RowsGrouped<false,true>(ic,vc,ic,acount))return true;
return RowsGrouped<false>(ic,vc,ic,acount);
}
__aicore__ inline bool TryStable(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
if(t.u*16<ExtraValues)return false;
logicalRows=t.m;innerRows=t.k;entriesA=t.e1;entriesB=t.e2;outputCapacity=t.u;
StableSelector selector;
uint32_t na=0,nb=0;
if(!selector.SelectStableSlices(ia,va,ib,vb,ic,t,ASEL,BSEL,CORECOUNTS,na,nb))return false;
if(!PackStableLayers(ic,vc,nb))return false;
return RowsGrouped<true>(ic,vc,ic,na);
}

__aicore__ inline bool TryPackets(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
if(t.u*4<PacketBytes)return false;
logicalRows=t.m;innerRows=t.k;entriesA=t.e1;entriesB=t.e2;outputCapacity=t.u;
uint32_t split=RowsInIndex();
if constexpr(CAP<=768)if(outputCapacity*4<SpillBase || (innerRows>split && uint64_t(innerRows-split)*2048*4>outputCapacity*4-SpillBase))return false;
StableSelector selector;uint32_t na=0,nb=0;
if((entriesA+39)/40>CAP || (entriesB+39)/40>CAP)return false;
// The padded gather repeats its last lane. Keep a sentinel at that lane
// so an exact-full tile still uses the general stable selection.
if constexpr(CAP>=1024){if((entriesA+39)/40>=1024 || (entriesB+39)/40>=1024)return false;}
uint32_t slots=GroupSlots(),plane=40*slots,words=16*plane;
const bool canGroup=outputCapacity*4>words && entriesA>=40 && entriesB>=40;
if constexpr(DirectOwnership){
bool valid=true;
auto local=vc+GetBlockIdx()*SelectedWords*4;
if constexpr(WiderShortRows && CAP==768){
auto ar=(__gm__ int64_t*)ia;
auto br=(__gm__ int64_t*)ib;
bool ordered=true;
for(uint32_t q=1;q<8 && q<entriesA && q<entriesB;++q){
if(ar[q]<ar[q-1] || br[q]<br[q-1]){ordered=false;break;}
}
SpspmmVectorCompactGrouped<CAP,StableSelector,true,true,true> resident;
if(ordered){
nb=ReadOwnerInterval(ib,vb,local+PacketB,entriesB,valid);
if(resident.BeginSelectedInner(ic,vc,t,nb,valid)){
valid=true;na=ReadOwnerInterval(ia,va,local,entriesA,valid);
if(resident.FinishSelectedLeft(ic,vc,na,valid))return true;
}
SyncAll();valid=true;
}
nb=ReadOwnedCoo(ib,vb,local+PacketB,entriesB,valid);
if(resident.BeginSelectedInner(ic,vc,t,nb,valid)){
valid=true;na=ReadOwnedCoo(ia,va,local,entriesA,valid);
if(resident.FinishSelectedLeft(ic,vc,na,valid))return true;
}
SyncAll();valid=true;
}
if constexpr(IntervalSelection){
// A witnessed row inversion rules out a sorted interval. Every block
// reads the same entries and takes the same synchronization path.
auto ar=(__gm__ int64_t*)ia;
auto br=(__gm__ int64_t*)ib;
bool ordered=true;
for(uint32_t q=1;q<8 && q<entriesA && q<entriesB;++q){
if(ar[q]<ar[q-1] || br[q]<br[q-1]){ordered=false;break;}
}
if(ordered){
na=ReadOwnerInterval(ia,va,local,entriesA,valid);
nb=ReadOwnerInterval(ib,vb,local+PacketB,entriesB,valid);
bool covered=false,hasExtra=false;
const bool fits=PackContinuedRows(ic,vc,na,nb,valid,covered,hasExtra);
if(fits && JoinShortRows<24,true>(ic,vc,na,hasExtra))return true;
if(covered){
if(!PackPrimaryIndices(vc,ic,na,nb,true))return false;
return PacketRows(ic,vc,na);
}
valid=true;
}
}
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
if constexpr(ShortLists && !WiderShortRows && VectorPrefix && !IntervalSelection){
nb=ReadOwnedCoo(ib,vb,local+PacketB,entriesB,valid);
valid=valid && nb<=CAP;
bool listReady=PackShortRows(ic,vc,0,nb,valid);
na=ReadOwnedCoo(ia,va,local,entriesA,valid);valid=valid && na<=CAP;
CrossCoreWaitFlag<>(5);
// Publish coverage with the output sizes. Invalid local input
// contributes no products. Every owner reaches the same decision.
static_assert(CAP+1<65536);
if(JoinShortRows(ic,vc,(nb<<16)|(valid?na:0),!(valid && listReady)))return true;
}else
#endif
{
na=ReadOwnedCoo(ia,va,local,entriesA,valid);
nb=ReadOwnedCoo(ib,vb,local+PacketB,entriesB,valid);
valid=valid && na<=CAP && nb<=CAP;
if constexpr(ShortLists){
if constexpr(WiderShortRows){
bool covered=false,hasExtra=false;
if(PackContinuedRows(ic,vc,na,nb,valid,covered,hasExtra) && JoinShortRows<24,true>(ic,vc,na,hasExtra))return true;
}else if(PackShortRows(ic,vc,na,nb,valid) && JoinShortRows(ic,vc,na))return true;
}
}
if(!PackPrimaryIndices(vc,ic,na,nb,valid))return false;
return PacketRows(ic,vc,na);
}
if(canGroup){
auto flatA=ic+(outputCapacity*4-words)*4,flatB=flatA+8*plane*4;
bool aok=WriteCoordinateKeys(ia,va,flatA,entriesA),bok=WriteCoordinateKeys(ib,vb,flatB,entriesB);
SyncAll();auto local=vc+GetBlockIdx()*SelectedWords*4;
uint32_t group=GetBlockIdx()/10,base=2*group*plane*4;
na=ReadCoordinateRange(flatA+base,flatA+base+plane*4,local,plane);
nb=ReadCoordinateRange(flatB+base,flatB+base+plane*4,local+PacketB,plane);
bool valid=aok && bok && na<=CAP && nb<=CAP;
if constexpr(CAP<=768){
if(!PackPrimaryIndices(vc,ic,na,nb,valid))return false;
return PacketRows(ic,vc,na);
}else{
// Wide packets may reuse the group storage in the output index planes.
PipeBarrier<PIPE_ALL>();SyncAll();
if(PackPrimaryIndices(vc,ic,na,nb,valid))return PacketRows(ic,vc,na);
}
}
if constexpr(CAP<=768)return false;
bool valid=SelectBins(ia,va,ib,vb,ic,vc,na,nb);
if(!PackPackets(vc,ic,na,nb,valid))return false;
return PacketRows(ic,vc,na);
}

};

// Bounded physical layout: stable orderedVector contributions with conservative runtimeprecisionfallback.
class SpspmmVectorWideRange {
uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
static constexpr uint32_t CAP=1024, LAYERS=4, BATCH=64;
static constexpr uint32_t DENSE=0, OCC=4096000, BBITS=5120000, META=5152768, CORECOUNTS=5154816, PACKFLAGS=5156096, NUMFLAGS=5157376, ROWCOUNTS=5158656, ASEL=5160704, BSEL=5652224, TMP_COL=6143744, TMP_VAL=7192320;
__aicore__ inline uint32_t Select(GM_ADDR ii,GM_ADDR vi,GM_ADDR ws,uint32_t dest,uint32_t entries,bool &invalid){
uint32_t core=GetBlockIdx(),first=core*13,total=0;TPipe pipe;
TBuf<QuePosition::VECCALC> raw,rows,columns,values,membership,pattern,compactRows,compactCols,compactVals,bitconstant;
pipe.InitBuffer(raw,16384);pipe.InitBuffer(rows,8192);pipe.InitBuffer(columns,8192);pipe.InitBuffer(values,8192);pipe.InitBuffer(membership,1280);pipe.InitBuffer(bitconstant,16384);pipe.InitBuffer(pattern,1024);
pipe.InitBuffer(compactRows,8192);pipe.InitBuffer(compactCols,8192);pipe.InitBuffer(compactVals,8192);
auto ri=raw.Get<int64_t>();auto rf=raw.Get<float>();auto rr=rows.Get<int32_t>();auto cc=columns.Get<int32_t>();auto cv=values.Get<float>();
auto lo=membership.Get<uint8_t>();auto hi=lo[256];auto normal=lo[512];auto finite=lo[768];auto zero=lo[1024];
auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();auto valid=(__ubuf__ uint64_t*)normal.GetPhyAddr();
auto pat=pattern.Get<uint32_t>();auto gp=(__ubuf__ uint64_t*)pat.GetPhyAddr();auto cr=compactRows.Get<int32_t>();auto cj=compactCols.Get<int32_t>();auto vv=compactVals.Get<float>();
GlobalTensor<int64_t> gi;GlobalTensor<float> gv,gsv;GlobalTensor<int32_t> gs;
gi.SetGlobalBuffer((__gm__ int64_t*)ii,entries*2);gv.SetGlobalBuffer((__gm__ float*)vi,entries);
gs.SetGlobalBuffer((__gm__ int32_t*)(ws+dest+core*12288),3072);gsv.SetGlobalBuffer((__gm__ float*)(ws+dest+core*12288+8192),CAP);
auto constants=bitconstant.Get<uint32_t>();Duplicate(constants,uint32_t(0x7f800000U),2048);Duplicate(constants[2048],uint32_t(0x7fffffffU),2048);Duplicate(pat,uint32_t(0),256);PipeBarrier<PIPE_ALL>();
for(uint32_t pos=0;pos<entries;pos+=2048){uint32_t n=entries-pos;if(n>2048)n=2048;uint32_t padded=(n+63)/64*64;
DataCopy(ri,gi[pos],n);PipeBarrier<PIPE_ALL>();Cast(rr,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();Cast(rf,rr,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,padded);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,padded);PipeBarrier<PIPE_ALL>();
// Row ownership is disjoint. Skip column/value DMA only when this chunk
// has no owned row; another owner still classifies its values before the global OR.
uint64_t anyOwned=0;
for(uint32_t w=0;w<padded/64;++w){uint64_t actual=~uint64_t(0);if(w==n/64&&n%64)actual=(uint64_t(1)<<(n%64))-1;anyOwned|=ml[w]&mh[w]&actual;}
if(!anyOwned)continue;
DataCopy(ri,gi[entries+pos],n);DataCopy(cv,gv[pos],n);PipeBarrier<PIPE_ALL>();Cast(cc,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
// Integerbit classification is independent of FP32denormal/NaN compare semantics.
And(raw.Get<uint16_t>(),cv.ReinterpretCast<uint16_t>(),bitconstant.Get<uint16_t>(),n*2);
And(raw.Get<uint16_t>()[4096],cv.ReinterpretCast<uint16_t>(),bitconstant.Get<uint16_t>()[4096],n*2);PipeBarrier<PIPE_V>();
Compares(normal,raw.Get<int32_t>(),int32_t(0),CMPMODE::EQ,padded);
Compares(finite,raw.Get<int32_t>(),int32_t(0x7f800000),CMPMODE::EQ,padded);
Compares(zero,raw.Get<int32_t>()[2048],int32_t(0),CMPMODE::EQ,padded);PipeBarrier<PIPE_V>();
Not(zero.ReinterpretCast<uint16_t>(),zero.ReinterpretCast<uint16_t>(),padded/16);PipeBarrier<PIPE_V>();
And(normal.ReinterpretCast<uint16_t>(),normal.ReinterpretCast<uint16_t>(),zero.ReinterpretCast<uint16_t>(),padded/16);PipeBarrier<PIPE_V>();
Or(normal.ReinterpretCast<uint16_t>(),normal.ReinterpretCast<uint16_t>(),finite.ReinterpretCast<uint16_t>(),padded/16);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
for(uint32_t w=0;w<padded/64;++w){uint64_t actual=~uint64_t(0);if(w==n/64&&n%64)actual=(uint64_t(1)<<(n%64))-1;
if(valid[w]&actual)invalid=true;gp[w*4]=ml[w]&mh[w]&actual;}
auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMaskParams params{1,uint8_t(padded/64),8,1};
GatherMask(cr,rr,pat,false,0,params,kept);PipeBarrier<PIPE_V>();GatherMask(cj,cc,pat,false,0,params,kept);PipeBarrier<PIPE_V>();GatherMask(vv,cv,pat,false,0,params,kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t selected=uint32_t(GetGatherMaskRemainCount());
if(selected&&total+selected<=CAP){PipeBarrier<PIPE_ALL>();DataCopyPad(gs[total],cr,DataCopyExtParams{1,selected*4,0,0,0});DataCopyPad(gs[CAP+total],cj,DataCopyExtParams{1,selected*4,0,0,0});DataCopyPad(gsv[total],vv,DataCopyExtParams{1,selected*4,0,0,0});}
total+=selected;PipeBarrier<PIPE_ALL>();
}
return total;
}
__aicore__ inline bool Prepare(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ws,uint32_t &acount,uint32_t &bcount,uint32_t aBase=ASEL,uint32_t bBase=BSEL,uint32_t countBase=CORECOUNTS){
bool invalid=false;acount=Select(ia,va,ws,aBase,entriesA,invalid);bcount=Select(ib,vb,ws,bBase,entriesB,invalid);
TPipe pipe;TBuf<QuePosition::VECCALC> counts;pipe.InitBuffer(counts,1280);auto cnt=counts.Get<int32_t>();
Duplicate(cnt,int32_t(0),320);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(acount));cnt.SetValue(1,int32_t(bcount));cnt.SetValue(2,invalid?1:0);
GlobalTensor<int32_t> gc;gc.SetGlobalBuffer((__gm__ int32_t*)(ws+countBase),320);
PipeBarrier<PIPE_ALL>();DataCopy(gc[GetBlockIdx()*8],cnt,8);SyncAll();DataCopy(cnt,gc,320);PipeBarrier<PIPE_ALL>();
bool overflow=false;
for(uint32_t c=0;c<40;++c)if(cnt.GetValue(c*8)>int32_t(CAP)||cnt.GetValue(c*8+1)>int32_t(CAP)||cnt.GetValue(c*8+2)!=0)overflow=true;
// All cores read the same immutable counts. Before core0 reuses scratch in fallback,
// every core must have completed its count DMA/read; empty cores participate too.
if(overflow){SyncAll();return false;}
return true;
}
__aicore__ inline bool PackB(GM_ADDR ws,uint32_t bcount){
const uint32_t core=GetBlockIdx(),first=core*13;TPipe pipe;
TBuf<QuePosition::VECCALC> selected,dense,occ,bitmap,heads,meta,flags;
pipe.InitBuffer(selected,12288);pipe.InitBuffer(dense,106496);pipe.InitBuffer(occ,26624);
pipe.InitBuffer(bitmap,832);pipe.InitBuffer(heads,64);pipe.InitBuffer(meta,64);pipe.InitBuffer(flags,1280);
GlobalTensor<int32_t> gs,gflags,gm;GlobalTensor<float> gd,gn;GlobalTensor<uint64_t> gb;
gs.SetGlobalBuffer((__gm__ int32_t*)(ws+BSEL+core*12288),3072);
gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+PACKFLAGS),320);
gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*2048);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);
gb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4096);
auto ix=selected.Get<int32_t>();auto dv=dense.Get<float>();auto nn=occ.Get<float>();auto bit=bitmap.Get<uint64_t>();auto layer=meta.Get<int32_t>();auto ff=flags.Get<int32_t>();
DataCopy(ix,gs,3072);Duplicate(dv,0.0f,26624);Duplicate(nn,0.0f,6656);Duplicate(bitmap.Get<uint32_t>(),uint32_t(0),208);Duplicate(layer,int32_t(0),16);Duplicate(ff,int32_t(0),320);PipeBarrier<PIPE_ALL>();
auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)selected.Get<float>()[2048].GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
auto dp=(__ubuf__ float*)dv.GetPhyAddr();auto np=(__ubuf__ float*)nn.GetPhyAddr();auto bp=(__ubuf__ uint64_t*)bit.GetPhyAddr();auto lp=(__ubuf__ int32_t*)layer.GetPhyAddr();
bool overflow=false;
// Stableforward input order assigns identical per-coordinate duplicate layers.
for(uint32_t b=0;b<bcount;++b){uint32_t r=uint32_t(ip[b])-first;uint32_t j=uint32_t(ip[CAP+b]);uint32_t l=uint32_t(int32_t(np[r*512+j]));np[r*512+j]=float(int32_t(l+1));
if(l<LAYERS){dp[r*2048+l*512+j]=vp[b];if(lp[r]<int32_t(l+1))lp[r]=int32_t(l+1);}else overflow=true;
bp[r*8+(j>>6)]|=uint64_t(1)<<(j&63);
}
ff.SetValue(0,overflow?1:0);uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
PipeBarrier<PIPE_ALL>();
if(owned){DataCopy(gd[first*2048],dv,owned*2048);DataCopy(gn[first*512],nn,owned*512);DataCopy(gb[first*8],bit,owned*8);DataCopyPad(gm[first],layer,DataCopyExtParams{1,owned*4,0,0,0});}
DataCopy(gflags[core*8],ff,8);SyncAll();DataCopy(ff,gflags,320);PipeBarrier<PIPE_ALL>();
bool bad=false;for(uint32_t c=0;c<40;++c)if(ff.GetValue(c*8)!=0)bad=true;
if(bad){SyncAll();return false;}return true;
}
__aicore__ inline void Flush(LocalTensor<float> data,LocalTensor<float> coefficient,LocalTensor<uint32_t> kind,uint32_t used,
LocalTensor<float> sum,LocalTensor<float> absSum,LocalTensor<float> nSum,LocalTensor<float> product,LocalTensor<float> temporary){
SetMaskNorm();SetVectorMask<float>(64);
// OriginalAorder and percolumnBoccurrenceorder; no reduction/reassociation.
for(uint32_t q=0;q<used;++q){
if(kind.GetValue(q)==0){
Muls<float,false>(product,data[q*512],coefficient.GetValue(q),uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Abs<float,false>(temporary,product,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});Add<float,false>(sum,sum,product,uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
Add<float,false>(absSum,absSum,temporary,uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
}else{Add<float,false>(nSum,nSum,data[q*512],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
}
ResetMask();
}
__aicore__ inline bool Rows(GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,uint32_t acount){
const uint32_t core=GetBlockIdx(),first=core*13;TPipe pipe;
TBuf<QuePosition::VECCALC> selected,heads,batch,bitmap,meta,sums,absolute,number,product,temporary,mask,outcol,outval,counts,prefix,slotmeta,result;
pipe.InitBuffer(selected,12288);pipe.InitBuffer(heads,64);pipe.InitBuffer(batch,131072);pipe.InitBuffer(bitmap,32768);pipe.InitBuffer(meta,2048);
pipe.InitBuffer(sums,2048);pipe.InitBuffer(absolute,2048);pipe.InitBuffer(number,2048);pipe.InitBuffer(product,2048);pipe.InitBuffer(temporary,2048);
pipe.InitBuffer(mask,64);pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,64);pipe.InitBuffer(prefix,2304);pipe.InitBuffer(slotmeta,512);pipe.InitBuffer(result,128);
GlobalTensor<int32_t> ga,gm,gcounts,gtc,gflags;GlobalTensor<float> gd,gn,gtv;GlobalTensor<uint64_t> gb;
ga.SetGlobalBuffer((__gm__ int32_t*)(ws+ASEL+core*12288),3072);gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*2048);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);gb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4096);
gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+NUMFLAGS),320);
auto ix=selected.Get<int32_t>();auto layers=meta.Get<int32_t>();auto cnt=counts.Get<int32_t>();
auto data=batch.Get<float>();auto coef=slotmeta.Get<float>();auto kind=slotmeta.Get<uint32_t>()[64];
auto sum=sums.Get<float>();auto absSum=absolute.Get<float>();auto nSum=number.Get<float>();auto prod=product.Get<float>();auto temp=temporary.Get<float>();auto res=result.Get<float>();
auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto identity=prefix.Get<int32_t>();auto gatherPattern=prefix.Get<uint32_t>()[512];
DataCopy(ix,ga,3072);DataCopy(layers,gm,512);DataCopy(bitmap.Get<uint64_t>(),gb,4096);Duplicate(cnt,int32_t(0),16);CreateVecIndex(identity,int32_t(0),512);Duplicate(gatherPattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)selected.Get<float>()[2048].GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
for(uint32_t r=0;r<13;++r)head[r]=-1;
for(int32_t a=int32_t(acount)-1;a>=0;--a){uint32_t r=uint32_t(ip[a])-first;ip[a]=head[r];head[r]=a;}
auto ready0=pipe.AllocEventID<HardEvent::MTE2_V>();auto ready1=pipe.AllocEventID<HardEvent::MTE2_V>();
auto free0=pipe.AllocEventID<HardEvent::V_MTE2>();auto free1=pipe.AllocEventID<HardEvent::V_MTE2>();
bool unsafe=false;
for(uint32_t rr=0;rr<13&&first+rr<logicalRows;++rr){uint32_t row=first+rr,used=0,writeHalf=0,freeMask=0;int32_t pending=-1;
Duplicate(sum,0.0f,512);Duplicate(absSum,0.0f,512);Duplicate(nSum,0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
for(int32_t a=head[rr];a>=0;a=ip[a]){uint32_t k=uint32_t(ip[CAP+a]);float value=vp[a];uint32_t count=uint32_t(layers.GetValue(k));
Or(mask.Get<uint16_t>(),mask.Get<uint16_t>(),bitmap.Get<uint16_t>()[k*32],32);PipeBarrier<PIPE_V>();
for(uint32_t l=0;l<count;++l){if(used==0&&(freeMask&(1U<<writeHalf))){WaitFlag<HardEvent::V_MTE2>(writeHalf?free1:free0);freeMask&=~(1U<<writeHalf);}
DataCopy(data[(writeHalf*32+used)*512],gd[k*2048+l*512],512);coef.SetValue(writeHalf*32+used,value);kind.SetValue(writeHalf*32+used,0);++used;
if(used==32){SetFlag<HardEvent::MTE2_V>(writeHalf?ready1:ready0);
if(pending>=0){WaitFlag<HardEvent::MTE2_V>((uint32_t(pending))?ready1:ready0);
Flush(data[(uint32_t(pending))*32*512],coef[(uint32_t(pending))*32],kind[(uint32_t(pending))*32],32,sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>((uint32_t(pending))?free1:free0);freeMask|=1U<<(uint32_t(pending));}
pending=int32_t(writeHalf);writeHalf^=1;used=0;}}
if(count){if(used==0&&(freeMask&(1U<<writeHalf))){WaitFlag<HardEvent::V_MTE2>(writeHalf?free1:free0);freeMask&=~(1U<<writeHalf);}
DataCopy(data[(writeHalf*32+used)*512],gn[k*512],512);kind.SetValue(writeHalf*32+used,1);++used;
if(used==32){SetFlag<HardEvent::MTE2_V>(writeHalf?ready1:ready0);
if(pending>=0){WaitFlag<HardEvent::MTE2_V>((uint32_t(pending))?ready1:ready0);
Flush(data[(uint32_t(pending))*32*512],coef[(uint32_t(pending))*32],kind[(uint32_t(pending))*32],32,sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>((uint32_t(pending))?free1:free0);freeMask|=1U<<(uint32_t(pending));}
pending=int32_t(writeHalf);writeHalf^=1;used=0;}}
}
if(used)SetFlag<HardEvent::MTE2_V>(writeHalf?ready1:ready0);
if(pending>=0){WaitFlag<HardEvent::MTE2_V>((uint32_t(pending))?ready1:ready0);
Flush(data[(uint32_t(pending))*32*512],coef[(uint32_t(pending))*32],kind[(uint32_t(pending))*32],32,sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>((uint32_t(pending))?free1:free0);freeMask|=1U<<(uint32_t(pending));}
if(used){WaitFlag<HardEvent::MTE2_V>((writeHalf)?ready1:ready0);
Flush(data[(writeHalf)*32*512],coef[(writeHalf)*32],kind[(writeHalf)*32],used,sum,absSum,nSum,prod,temp);
SetFlag<HardEvent::V_MTE2>((writeHalf)?free1:free0);freeMask|=1U<<(writeHalf);}
if(freeMask&1U)WaitFlag<HardEvent::V_MTE2>(free0);
if(freeMask&2U)WaitFlag<HardEvent::V_MTE2>(free1);
PipeBarrier<PIPE_ALL>();
// n<=4*1024. Guarddifference bound includes FMA/separate rounding and underflow.
// LimitabsSum wellbelowoverflow; nonfinite/subnormalinputs wereexcluded inPrepare.
ReduceMax(res,absSum,data,512);PipeBarrier<PIPE_V>();
Mul(prod,nSum,absSum,512);PipeBarrier<PIPE_V>();Muls(prod,prod,0.000000476837158203125f,512);PipeBarrier<PIPE_V>();Adds(prod,prod,1.0e-30f,512);
Abs(temp,sum,512);PipeBarrier<PIPE_V>();Muls(temp,temp,0.00005f,512);PipeBarrier<PIPE_V>();Adds(temp,temp,0.00005f,512);PipeBarrier<PIPE_V>();
Sub(prod,prod,temp,512);PipeBarrier<PIPE_V>();ReduceMax(res[8],prod,data,512);
auto ready=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(ready);WaitFlag<HardEvent::V_S>(ready);
if(!(res.GetValue(0)<=1.0e30f)||!(res.GetValue(8)<=0.0f)){unsafe=true;break;}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(ov,sum,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();GatherMask(oc,identity,gatherPattern,false,0,GatherMaskParams{1,8,8,1},kept);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
}
pipe.ReleaseEventID<HardEvent::MTE2_V>(ready0);pipe.ReleaseEventID<HardEvent::MTE2_V>(ready1);
pipe.ReleaseEventID<HardEvent::V_MTE2>(free0);pipe.ReleaseEventID<HardEvent::V_MTE2>(free1);
uint32_t owned=first<logicalRows?((logicalRows-first<13)?logicalRows-first:13):0;
auto ff=result.Get<int32_t>();Duplicate(ff,int32_t(0),8);PipeBarrier<PIPE_ALL>();ff.SetValue(0,unsafe?1:0);PipeBarrier<PIPE_ALL>();DataCopy(gflags[core*8],ff,8);
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();
auto flags=batch.Get<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();bool bad=false;for(uint32_t c=0;c<40;++c)if(flags.GetValue(c*8)!=0)bad=true;
if(bad){SyncAll();return false;}
cnt=batch.Get<int32_t>();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM contributions retain their original coordinate order.
auto prefixValues=batch.Get<float>()[4096];Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
uint32_t total=uint32_t(int32_t(prefixValues.GetValue(512)));
uint32_t offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
auto ci=batch.Get<int64_t>()[256];auto rows=batch.Get<int64_t>()[768];
for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
Cast(ci,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],ov,DataCopyExtParams{1,n*4,0,0,0});
offset+=n;PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();return true;
}
public:
__aicore__ inline bool SelectStableSlices(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR scratch,
const __gm__ SpspmmTilingData &t,uint32_t aBase,uint32_t bBase,uint32_t countsBase,
uint32_t &acount,uint32_t &bcount){
logicalRows=t.m;innerRows=t.k;entriesA=t.e1;entriesB=t.e2;outputCapacity=t.u;
return Prepare(ia,va,ib,vb,scratch,acount,bcount,aBase,bBase,countsBase);
}

__aicore__ inline bool RunOutput(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
using Layout=SpspmmPolicy::OutputLayout<CAP>;
logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);
uint32_t na=0,nb=0;
if(!Prepare(ia,va,ib,vb,ic,na,nb,Layout::a,Layout::b,Layout::counts))return false;
SpspmmStableSelectedRows<CAP> stable;
stable.Run(ic,Layout::a,Layout::b,na,nb,ic,vc,t);
return true;
}

__aicore__ __attribute__((noinline)) bool RunStable(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);
uint32_t na=0,nb=0;
if(!Prepare(ia,va,ib,vb,ws,na,nb))return false;
SpspmmStableSelectedRows<CAP> stable;
stable.Run(ws,ASEL,BSEL,na,nb,ic,vc,t);
return true;
}

__aicore__ inline bool Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);uint32_t acount,bcount;if(!Prepare(ia,va,ib,vb,ws,acount,bcount))return false;if(!PackB(ws,bcount))return false;return Rows(ic,vc,ws,acount);}
};

// Bounded physical layout: stable orderedVector contributions with conservative runtimeprecisionfallback.

template<class T, bool VECTOR_INIT=false> class SpspmmRowUbDmaPadding {
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace,
const __gm__ SpspmmTilingData &t) {
TPipe pipe;TBuf<QuePosition::VECCALC> inputs;pipe.InitBuffer(inputs,40000);
auto ai=inputs.Get<int64_t>();auto bi=ai[2000];auto aval=inputs.Get<T>()[32000/sizeof(T)];auto bval=inputs.Get<T>()[36000/sizeof(T)];
GlobalTensor<int64_t> gai,gbi;GlobalTensor<T> gav,gbv;
gai.SetGlobalBuffer((__gm__ int64_t*)ia,t.e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,t.e2*2);gav.SetGlobalBuffer((__gm__ T*)va,t.e1);gbv.SetGlobalBuffer((__gm__ T*)vb,t.e2);
DataCopyPad(ai,gai,DataCopyExtParams{1,uint32_t(t.e1*16),0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi,gbi,DataCopyExtParams{1,uint32_t(t.e2*16),0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(aval,gav,DataCopyExtParams{1,uint32_t(t.e1*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,uint32_t(t.e2*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
auto ready=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(ready);WaitFlag<HardEvent::MTE2_S>(ready);
auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
auto av=(__ubuf__ T*)aval.GetPhyAddr(); auto bv=(__ubuf__ T*)bval.GetPhyAddr();
auto cidx=(__gm__ int64_t*)ic; auto cv=(__gm__ T*)vc;
TBuf<QuePosition::VECCALC> storage;
uint32_t bytes=uint32_t((8*t.n+4*(t.m+t.k+t.e1+t.e2)+31)&~31ULL);
pipe.InitBuffer(storage,bytes);
auto local=storage.Get<uint8_t>();
auto sums=(__ubuf__ float*)local.GetPhyAddr();
auto present=(__ubuf__ int32_t*)(sums+t.n);
auto bits=(__ubuf__ uint64_t*)present;
auto ah=present+t.n; auto bh=ah+t.m;
auto an=bh+t.k; auto bn=an+t.e1;
for(uint64_t i=0;i<t.m;++i)ah[i]=-1;
for(uint64_t k=0;k<t.k;++k)bh[k]=-1;
for(int64_t a=int64_t(t.e1)-1;a>=0;--a){
uint64_t row=uint64_t(aidx[a]); an[a]=ah[row]; ah[row]=int32_t(a);
}
for(int64_t b=int64_t(t.e2)-1;b>=0;--b){
uint64_t k=uint64_t(bidx[b]); bn[b]=bh[k]; bh[k]=int32_t(b);
}
TEventID sv=0, vs=0;
if constexpr(VECTOR_INIT){sv=pipe.FetchEventID(HardEvent::S_V);vs=pipe.FetchEventID(HardEvent::V_S);}
TBuf<QuePosition::VECCALC> rowIndex,colIndex,rowValues;
pipe.InitBuffer(rowIndex,8192);pipe.InitBuffer(colIndex,8192);pipe.InitBuffer(rowValues,4096);
auto ri=rowIndex.Get<int64_t>();auto ci=colIndex.Get<int64_t>();auto rv=rowValues.Get<T>();
auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)rv.GetPhyAddr();
GlobalTensor<int64_t> oi;GlobalTensor<T> ov;oi.SetGlobalBuffer(cidx,t.u*2);ov.SetGlobalBuffer(cv,t.u);
uint64_t out=0;uint32_t count=0;
for(uint64_t row=0;row<t.m;++row){
if constexpr(VECTOR_INIT) {
SetFlag<HardEvent::S_V>(sv); WaitFlag<HardEvent::S_V>(sv);
// Both float sums and int32 presence use the identical all-zero bit pattern.
Duplicate(storage.Get<float>(), 0.0f, uint32_t(2*t.n));
SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
} else {
for(uint64_t col=0;col<t.n;++col){sums[col]=0.0f;present[col]=0;}
}
for(int32_t a=ah[row];a>=0;a=an[a]){
uint64_t k=uint64_t(aidx[t.e1+a]);
float value=float(av[a]);
for(int32_t b=bh[k];b>=0;b=bn[b]){
uint64_t col=uint64_t(bidx[t.e2+b]);
float product=value*float(bv[b]);
sums[col]=sums[col]+product;
bits[col>>6]|=uint64_t(1)<<(col&63);
}
}
for(uint32_t word=0;word<(t.n+63)/64;++word){uint64_t chosen=bits[word];while(chosen){uint32_t col=word*64+uint32_t(__builtin_ctzll(chosen));chosen&=chosen-1;rp[count]=int64_t(row);cp[count]=int64_t(col);vp[count]=(T)sums[col];++count;
if(count==1024){if(count){auto ready=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(ready);WaitFlag<HardEvent::S_MTE3>(ready);
DataCopyPad(oi[out],ri,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(oi[t.u+out],ci,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(ov[out],rv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});
auto done=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(done);WaitFlag<HardEvent::MTE3_S>(done);out+=count;count=0;}}
}}
}
if(count){auto ready=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(ready);WaitFlag<HardEvent::S_MTE3>(ready);
DataCopyPad(oi[out],ri,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(oi[t.u+out],ci,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(ov[out],rv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});
auto done=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(done);WaitFlag<HardEvent::MTE3_S>(done);out+=count;count=0;}
// Complete scalar output cache writes before DMA touches adjacent tail cache lines.
dcci(cidx,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
TBuf<QuePosition::VECCALC> paddingIndex,paddingValue;
pipe.InitBuffer(paddingIndex,8192);pipe.InitBuffer(paddingValue,4096);
auto pi=paddingIndex.Get<int64_t>();auto pv=paddingValue.Get<T>();
Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),2048);Duplicate(pv,T(0),1024);
auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
GlobalTensor<int64_t> gi;gi.SetGlobalBuffer(cidx,t.u*2);GlobalTensor<T> gv;gv.SetGlobalBuffer(cv,t.u);
for(uint64_t pos=out;pos<t.u;pos+=1024){uint32_t n=uint32_t(t.u-pos);if(n>1024)n=1024;
DataCopyPad(gi[pos],pi,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gi[t.u+pos],pi,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gv[pos],pv,DataCopyExtParams{1,n*uint32_t(sizeof(T)),0,0,0});}
auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
dcci(cidx,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
}
};


template<class T,bool PROVE_DISJOINT=false,bool flexibleOwners=false> class SpspmmParallelSetProof {
public:
__aicore__ inline bool Run(GM_ADDR ia,GM_ADDR ib,GM_ADDR ic,GM_ADDR vc) {
TPipe pipe;TBuf<QuePosition::VECCALC> raw,packed,fp,tmp,result,oi,ov;
pipe.InitBuffer(raw,16000);pipe.InitBuffer(packed,8192);pipe.InitBuffer(fp,8192);
pipe.InitBuffer(tmp,4096);pipe.InitBuffer(result,128);pipe.InitBuffer(oi,40000);pipe.InitBuffer(ov,20000);
auto in=raw.Get<int64_t>();GlobalTensor<int64_t> ga,gb;ga.SetGlobalBuffer((__gm__ int64_t*)ia,2000);gb.SetGlobalBuffer((__gm__ int64_t*)ib,2000);
DataCopy(in,ga[1000],1000);DataCopy(in[1000],gb,1000);
auto mv=pipe.FetchEventID(HardEvent::MTE2_V);SetFlag<HardEvent::MTE2_V>(mv);WaitFlag<HardEvent::MTE2_V>(mv);
auto ints=packed.Get<int32_t>();auto f=fp.Get<float>();auto r=result.Get<float>();auto scratch=tmp.Get<float>();
uint64_t count=0;GatherMaskParams params;params.repeatTimes=1;
// CANN's own uint64 dequantization path uses pattern1 to extract the lower32 bits.
GatherMask(ints,in.ReinterpretCast<int32_t>(),uint8_t(1),true,2000,params,count);
GatherMask(ints[1024],in[1000].ReinterpretCast<int32_t>(),uint8_t(1),true,2000,params,count);
PipeBarrier<PIPE_V>();Cast(f,ints,RoundMode::CAST_NONE,1000);Cast(f[1024],ints[1024],RoundMode::CAST_NONE,1000);
PipeBarrier<PIPE_V>();ReduceMin(r,f,scratch,1000);PipeBarrier<PIPE_V>();ReduceMax(r[8],f,scratch,1000);
PipeBarrier<PIPE_V>();ReduceMin(r[16],f[1024],scratch,1000);PipeBarrier<PIPE_V>();ReduceMax(r[24],f[1024],scratch,1000);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
if(!(r.GetValue(8)<r.GetValue(16) || r.GetValue(24)<r.GetValue(0))){
if constexpr(PROVE_DISJOINT){
// Observed extrema are actual members, so equality proves a real match.
if(r.GetValue(0)==r.GetValue(16)||r.GetValue(0)==r.GetValue(24)||
r.GetValue(8)==r.GetValue(16)||r.GetValue(8)==r.GetValue(24))return false;
// Sorted COO B rows allow exact run-end compaction before membership construction.
auto neighbor=raw.Get<float>();auto nextOffset=raw.Get<uint32_t>()[1024];
f.SetValue(2024,-1.0f);
auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
CreateVecIndex(nextOffset.ReinterpretCast<int32_t>(),int32_t(1),1024);PipeBarrier<PIPE_V>();
ShiftLeft(nextOffset,nextOffset,uint32_t(2),1000);PipeBarrier<PIPE_V>();
Gather(neighbor,f[1024],nextOffset,uint32_t(0),1000);PipeBarrier<PIPE_V>();
auto runMask=tmp.Get<uint8_t>();Compare(runMask,f[1024],neighbor,CMPMODE::NE,1024);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
auto maskWords=(__ubuf__ uint64_t*)runMask.GetPhyAddr();
auto pattern=nextOffset;auto patternWords=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
Duplicate(pattern,uint32_t(0),128);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
for(uint32_t w=0;w<16;++w){uint64_t selected=maskWords[w];if(w==15)selected&=(uint64_t(1)<<40)-1;patternWords[w*4]=selected;}
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
auto uniqueRows=raw.Get<int32_t>();uint64_t kept=0;
GatherMask(uniqueRows,ints[1024],pattern,false,0,GatherMaskParams{1,16,8,1},kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t distinct=uint32_t(GetGatherMaskRemainCount());
Duplicate(f,0.0f,256);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
auto present=(__ubuf__ float*)f.GetPhyAddr();
for(uint32_t q=0;q<distinct;++q)present[uint32_t(uniqueRows.GetValue(q))]=1.0f;
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
auto offsets=ints.ReinterpretCast<uint32_t>();ShiftLeft(offsets,offsets,uint32_t(2),1000);PipeBarrier<PIPE_V>();
auto membership=raw.Get<float>();Gather(membership,f,offsets,uint32_t(0),1000);PipeBarrier<PIPE_V>();
ReduceMax(r,membership,scratch,1000);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
if(r.GetValue(0)>0.0f)return false;
}else{return false;}
}
auto pi=oi.Get<int64_t>();auto pv=ov.Get<T>();
const uint32_t chunk=flexibleOwners?40000/GetBlockNum():1000;
Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),2*chunk);Duplicate(pv,T(0),chunk);
auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,80000);GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,40000);
uint32_t off=GetBlockIdx()*chunk;DataCopy(gi[off],pi,chunk);DataCopy(gi[40000+off],pi,chunk);
if constexpr(sizeof(T)==2) {
// Each task emits1000 values; FP16 requires a padded2000-byte DMA.
DataCopyPad(gv[off],pv,DataCopyExtParams{1,chunk*2,0,0,0});
} else {DataCopy(gv[off],pv,chunk);}
auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);return true;
}
};

// Bounded resident layout: stable B packing, row-owner accumulation, hardware barriers, sorted COO output.


// Sorted COO permits direct B row lookup; each row remains owned by one task.
class SpspmmResidentSorted {
uint32_t logicalRows,entriesA,entriesB,outputCapacity;
static constexpr uint32_t ROWCOUNTS=21376,TMP_COL=23424,TMP_VAL=1072000;
__aicore__ inline uint32_t LowerBound(__ubuf__ int32_t* rows,uint32_t count,uint32_t target){
uint32_t lo=0,hi=count;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<target)lo=mid+1;else hi=mid;}return lo;
}
__aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws){
const uint32_t core=GetBlockIdx(),rowsPerTask=(logicalRows+39)/40,first=core*rowsPerTask;
TPipe pipe;TBuf<QuePosition::VECCALC> inputs,raw,sums,mask,outcol,outval,counts,col64,row64;
pipe.InitBuffer(inputs,40000);pipe.InitBuffer(raw,16384);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
auto ai=inputs.Get<int64_t>();auto bi=ai[2000];auto aval=inputs.Get<float>()[8000];auto bval=inputs.Get<float>()[9000];
GlobalTensor<int64_t> gai,gbi;GlobalTensor<float> gav,gbv;
gai.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gav.SetGlobalBuffer((__gm__ float*)va,entriesA);gbv.SetGlobalBuffer((__gm__ float*)vb,entriesB);
DataCopyPad(ai,gai,DataCopyExtParams{1,entriesA*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(bi,gbi,DataCopyExtParams{1,entriesB*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(aval,gav,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
DataCopyPad(bval,gbv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
auto inputReady=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(inputReady);WaitFlag<HardEvent::MTE2_S>(inputReady);
auto ar=(__ubuf__ int32_t*)ai.GetPhyAddr();auto ac=ar+entriesA*2;
auto br=(__ubuf__ int32_t*)bi.GetPhyAddr();auto bc=br+entriesB*2;
auto av=(__ubuf__ float*)aval.GetPhyAddr();auto bv=(__ubuf__ float*)bval.GetPhyAddr();
auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cnt=counts.Get<int32_t>();
GlobalTensor<int32_t> gcounts,gtc;GlobalTensor<float> gtv;
gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);Duplicate(cnt,int32_t(0),512);PipeBarrier<PIPE_ALL>();
uint32_t ap=LowerBound(ar,entriesA,first);
auto vs=pipe.FetchEventID(HardEvent::V_S);auto sv=pipe.FetchEventID(HardEvent::S_V);
const uint32_t aBegin=ap,aEnd=LowerBound(ar,entriesA,first+rowsPerTask);const bool vectorLookup=(aEnd-aBegin<=64);
TBuf<QuePosition::VECCALC> lookup;pipe.InitBuffer(lookup,2048);
auto query=lookup.Get<float>();auto position=lookup.Get<float>()[64];auto candidate=lookup.Get<float>()[128];
auto gathered=lookup.Get<float>()[192];auto offsets=lookup.Get<uint32_t>()[256];auto lower=lookup.Get<int32_t>()[320];
auto selected=lookup.Get<uint8_t>()[1536];auto valid=lookup.Get<uint8_t>()[1568];
if(vectorLookup && aBegin<aEnd){
CreateVecIndex(offsets.ReinterpretCast<int32_t>(),int32_t(aBegin),64);Duplicate(position,-1.0f,64);Duplicate(selected.ReinterpretCast<uint16_t>(),uint16_t(0),32);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(gathered.ReinterpretCast<int32_t>(),ai.ReinterpretCast<int32_t>()[entriesA*2],offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(query,gathered.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
for(uint32_t step=512;step;step>>=1){
Adds(candidate,position,float(int32_t(step)),64);PipeBarrier<PIPE_V>();
Cast(offsets.ReinterpretCast<int32_t>(),candidate,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(lower,bi.ReinterpretCast<int32_t>(),offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(gathered,lower,RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
Compare(selected,gathered,query,CMPMODE::LT,64);Compares(valid,candidate,float(int32_t(entriesB)),CMPMODE::LT,64);PipeBarrier<PIPE_V>();
And(selected.ReinterpretCast<uint16_t>(),selected.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
Select(position,selected,candidate,position,SELMODE::VSEL_TENSOR_TENSOR_MODE,64);PipeBarrier<PIPE_V>();
}
Adds(position,position,1.0f,64);PipeBarrier<PIPE_V>();Cast(lower,position,RoundMode::CAST_RINT,64);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
}

for(uint32_t rr=0;rr<rowsPerTask && first+rr<logicalRows;++rr){uint32_t row=first+rr;
Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
while(ap<entriesA && uint32_t(ar[ap*2])==row){uint32_t k=uint32_t(ac[ap*2]);float value=av[ap];
uint32_t bp=vectorLookup?uint32_t(lower.GetValue(ap-aBegin)):LowerBound(br,entriesB,k);
for(;bp<entriesB && uint32_t(br[bp*2])==k;++bp){uint32_t col=uint32_t(bc[bp*2]);float product=value*bv[bp];sum[col]=sum[col]+product;bits[col>>6]|=uint64_t(1)<<(col&63);}
++ap;
}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
}
uint32_t owned=first<logicalRows ? ((logicalRows-first<rowsPerTask)?logicalRows-first:rowsPerTask) : 0;
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM accumulation remains scalar in its original order.
auto prefixValues=raw.Get<float>();Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
uint32_t total=uint32_t(int32_t(prefixValues.GetValue(512)));
uint32_t offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
auto ci=col64.Get<int64_t>();auto rows=row64.Get<int64_t>();
for(uint32_t row=first;row<first+rowsPerTask && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
Cast(ci,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],ov,DataCopyExtParams{1,n*4,0,0,0});
offset+=n;PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);Rows(ia,va,ib,vb,ic,vc,ws);}
};

// Sorted COO permits direct B row lookup; each row remains owned by one task.
class SpspmmResidentChunked {
uint32_t logicalRows,entriesA,entriesB,outputCapacity;
static constexpr uint32_t ROWCOUNTS=21376,TMP_COL=23424,TMP_VAL=1072000;
__aicore__ inline uint32_t LowerBound(__ubuf__ int32_t* rows,uint32_t count,uint32_t target){
uint32_t lo=0,hi=count;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<target)lo=mid+1;else hi=mid;}return lo;
}
__aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws){
const uint32_t core=GetBlockIdx(),rowsPerTask=(logicalRows+39)/40,first=core*rowsPerTask;
TPipe pipe;TBuf<QuePosition::VECCALC> inputs,raw,sums,mask,outcol,outval,counts,col64,row64;
pipe.InitBuffer(inputs,40000);pipe.InitBuffer(raw,16384);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
auto ai=inputs.Get<int64_t>();auto bi=ai[2000];auto aval=inputs.Get<float>()[8000];auto bval=inputs.Get<float>()[9000];
GlobalTensor<int64_t> gai,gbi;GlobalTensor<float> gav,gbv;
gai.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gav.SetGlobalBuffer((__gm__ float*)va,entriesA);gbv.SetGlobalBuffer((__gm__ float*)vb,entriesB);
DataCopyPad(ai,gai,DataCopyExtParams{1,entriesA*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(bi,gbi,DataCopyExtParams{1,entriesB*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(aval,gav,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
DataCopyPad(bval,gbv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
auto inputReady=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(inputReady);WaitFlag<HardEvent::MTE2_S>(inputReady);
auto ar=(__ubuf__ int32_t*)ai.GetPhyAddr();auto ac=ar+entriesA*2;
auto br=(__ubuf__ int32_t*)bi.GetPhyAddr();auto bc=br+entriesB*2;
auto av=(__ubuf__ float*)aval.GetPhyAddr();auto bv=(__ubuf__ float*)bval.GetPhyAddr();
auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cnt=counts.Get<int32_t>();
GlobalTensor<int32_t> gcounts,gtc;GlobalTensor<float> gtv;
gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);Duplicate(cnt,int32_t(0),512);PipeBarrier<PIPE_ALL>();
uint32_t ap=LowerBound(ar,entriesA,first);
auto vs=pipe.FetchEventID(HardEvent::V_S);auto sv=pipe.FetchEventID(HardEvent::S_V);
const uint32_t aBegin=ap,aEnd=LowerBound(ar,entriesA,first+rowsPerTask);const bool vectorLookup=(aEnd-aBegin<=64);
TBuf<QuePosition::VECCALC> lookup;pipe.InitBuffer(lookup,2048);
auto query=lookup.Get<float>();auto position=lookup.Get<float>()[64];auto candidate=lookup.Get<float>()[128];
auto gathered=lookup.Get<float>()[192];auto offsets=lookup.Get<uint32_t>()[256];auto lower=lookup.Get<int32_t>()[320];
auto selected=lookup.Get<uint8_t>()[1536];auto valid=lookup.Get<uint8_t>()[1568];
if(vectorLookup && aBegin<aEnd){
CreateVecIndex(offsets.ReinterpretCast<int32_t>(),int32_t(aBegin),64);Duplicate(position,-1.0f,64);Duplicate(selected.ReinterpretCast<uint16_t>(),uint16_t(0),32);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(gathered.ReinterpretCast<int32_t>(),ai.ReinterpretCast<int32_t>()[entriesA*2],offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(query,gathered.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
for(uint32_t step=512;step;step>>=1){
Adds(candidate,position,float(int32_t(step)),64);PipeBarrier<PIPE_V>();
Cast(offsets.ReinterpretCast<int32_t>(),candidate,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(lower,bi.ReinterpretCast<int32_t>(),offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(gathered,lower,RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
Compare(selected,gathered,query,CMPMODE::LT,64);Compares(valid,candidate,float(int32_t(entriesB)),CMPMODE::LT,64);PipeBarrier<PIPE_V>();
And(selected.ReinterpretCast<uint16_t>(),selected.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
Select(position,selected,candidate,position,SELMODE::VSEL_TENSOR_TENSOR_MODE,64);PipeBarrier<PIPE_V>();
}
Adds(position,position,1.0f,64);PipeBarrier<PIPE_V>();Cast(lower,position,RoundMode::CAST_RINT,64);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
}

for(uint32_t rr=0;rr<rowsPerTask && first+rr<logicalRows;++rr){uint32_t row=first+rr;
Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
while(ap<entriesA && uint32_t(ar[ap*2])==row){uint32_t k=uint32_t(ac[ap*2]);float value=av[ap];
uint32_t bp=vectorLookup?uint32_t(lower.GetValue(ap-aBegin)):LowerBound(br,entriesB,k);
// A sorted, duplicate-free B row has distinct columns: these four sums are independent.
for(;bp+4<=entriesB && uint32_t(br[(bp+3)*2])==k;bp+=4){
uint32_t cnt0=uint32_t(bc[bp*2]),cnt1=uint32_t(bc[(bp+1)*2]),cnt2=uint32_t(bc[(bp+2)*2]),cnt3=uint32_t(bc[(bp+3)*2]);
float s0=sum[cnt0],s1=sum[cnt1],s2=sum[cnt2],s3=sum[cnt3];
float p0=value*bv[bp],p1=value*bv[bp+1],p2=value*bv[bp+2],p3=value*bv[bp+3];
sum[cnt0]=s0+p0;sum[cnt1]=s1+p1;sum[cnt2]=s2+p2;sum[cnt3]=s3+p3;
bits[cnt0>>6]|=uint64_t(1)<<(cnt0&63);bits[cnt1>>6]|=uint64_t(1)<<(cnt1&63);bits[cnt2>>6]|=uint64_t(1)<<(cnt2&63);bits[cnt3>>6]|=uint64_t(1)<<(cnt3&63);
}
for(;bp<entriesB && uint32_t(br[bp*2])==k;++bp){uint32_t col=uint32_t(bc[bp*2]);float product=value*bv[bp];sum[col]=sum[col]+product;bits[col>>6]|=uint64_t(1)<<(col&63);}
++ap;
}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
}
uint32_t owned=first<logicalRows ? ((logicalRows-first<rowsPerTask)?logicalRows-first:rowsPerTask) : 0;
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM accumulation remains scalar in its original order.
auto prefixValues=raw.Get<float>();Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
uint32_t total=uint32_t(int32_t(prefixValues.GetValue(512)));
uint32_t offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
auto ci=col64.Get<int64_t>();auto rows=row64.Get<int64_t>();
for(uint32_t row=first;row<first+rowsPerTask && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
Cast(ci,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],ov,DataCopyExtParams{1,n*4,0,0,0});
offset+=n;PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
PipeBarrier<PIPE_ALL>();
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);Rows(ia,va,ib,vb,ic,vc,ws);}
};

// Sorted COO permits direct B row lookup; each row remains owned by one task.


// Sorted COO permits direct B row lookup; each row remains owned by one task.
class SpspmmHalfSort64 {
uint32_t logicalRows,entriesA,entriesB,outputCapacity;
static constexpr uint32_t ROWCOUNTS=21376,TMP_COL=23424,TMP_VAL=1072000;
__aicore__ inline uint32_t LowerBound(__ubuf__ int32_t* rows,uint32_t count,uint32_t target){
uint32_t lo=0,hi=count;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<target)lo=mid+1;else hi=mid;}return lo;
}
__aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws){
const uint32_t core=GetBlockIdx(),rowsPerTask=(logicalRows+39)/40,first=core*rowsPerTask;
TPipe pipe;TBuf<QuePosition::VECCALC> inputs,raw,sums,mask,outcol,outval,counts,col64,row64;
pipe.InitBuffer(inputs,40000);pipe.InitBuffer(raw,16384);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
TBuf<QuePosition::VECCALC> halfInputs,halfValues;pipe.InitBuffer(halfInputs,4096);pipe.InitBuffer(halfValues,1024);
auto ha=halfInputs.Get<half>();auto hb=ha[1024];auto hv=halfValues.Get<half>();
auto ai=inputs.Get<int64_t>();auto bi=ai[2000];auto aval=inputs.Get<float>()[8000];auto bval=inputs.Get<float>()[9000];
GlobalTensor<int64_t> gai,gbi;GlobalTensor<half> gav,gbv;
gai.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gav.SetGlobalBuffer((__gm__ half*)va,entriesA);gbv.SetGlobalBuffer((__gm__ half*)vb,entriesB);
DataCopyPad(ai,gai,DataCopyExtParams{1,entriesA*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(bi,gbi,DataCopyExtParams{1,entriesB*16,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(ha,gav,DataCopyExtParams{1,entriesA*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});
DataCopyPad(hb,gbv,DataCopyExtParams{1,entriesB*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});
auto inputReady=pipe.FetchEventID(HardEvent::MTE2_V);SetFlag<HardEvent::MTE2_V>(inputReady);WaitFlag<HardEvent::MTE2_V>(inputReady);
Cast(aval,ha,RoundMode::CAST_NONE,entriesA);Cast(bval,hb,RoundMode::CAST_NONE,entriesB);
auto converted=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(converted);WaitFlag<HardEvent::V_S>(converted);
auto ar=(__ubuf__ int32_t*)ai.GetPhyAddr();auto ac=ar+entriesA*2;
auto br=(__ubuf__ int32_t*)bi.GetPhyAddr();auto bc=br+entriesB*2;
auto av=(__ubuf__ float*)aval.GetPhyAddr();auto bv=(__ubuf__ float*)bval.GetPhyAddr();
auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
TBuf<QuePosition::VECCALC> localRows,localPattern;
pipe.InitBuffer(localRows,rowsPerTask*512*8);pipe.InitBuffer(localPattern,rowsPerTask*8*32);
auto localCodes=localRows.Get<int32_t>();auto localValues=localRows.Get<float>()[rowsPerTask*512];auto concatPattern=localPattern.Get<uint32_t>();
Duplicate(concatPattern,uint32_t(0),rowsPerTask*64);PipeBarrier<PIPE_ALL>();
auto concatWords=(__ubuf__ uint64_t*)concatPattern.GetPhyAddr();
auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cnt=counts.Get<int32_t>();
GlobalTensor<int32_t> gcounts,gtc;GlobalTensor<float> gtv;
gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);Duplicate(cnt,int32_t(0),512);PipeBarrier<PIPE_ALL>();
uint32_t ap=LowerBound(ar,entriesA,first);
auto vs=pipe.FetchEventID(HardEvent::V_S);auto sv=pipe.FetchEventID(HardEvent::S_V);
const uint32_t aBegin=ap,aEnd=LowerBound(ar,entriesA,first+rowsPerTask);const bool vectorLookup=(aEnd-aBegin<=64);
TBuf<QuePosition::VECCALC> lookup;pipe.InitBuffer(lookup,2048);
auto query=lookup.Get<float>();auto position=lookup.Get<float>()[64];auto candidate=lookup.Get<float>()[128];
auto gathered=lookup.Get<float>()[192];auto offsets=lookup.Get<uint32_t>()[256];auto lower=lookup.Get<int32_t>()[320];
auto selected=lookup.Get<uint8_t>()[1536];auto valid=lookup.Get<uint8_t>()[1568];
if(vectorLookup && aBegin<aEnd){
CreateVecIndex(offsets.ReinterpretCast<int32_t>(),int32_t(aBegin),64);Duplicate(position,-1.0f,64);Duplicate(selected.ReinterpretCast<uint16_t>(),uint16_t(0),32);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(gathered.ReinterpretCast<int32_t>(),ai.ReinterpretCast<int32_t>()[entriesA*2],offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(query,gathered.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
for(uint32_t step=512;step;step>>=1){
Adds(candidate,position,float(int32_t(step)),64);PipeBarrier<PIPE_V>();
Cast(offsets.ReinterpretCast<int32_t>(),candidate,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();
Gather(lower,bi.ReinterpretCast<int32_t>(),offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
Cast(gathered,lower,RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
Compare(selected,gathered,query,CMPMODE::LT,64);Compares(valid,candidate,float(int32_t(entriesB)),CMPMODE::LT,64);PipeBarrier<PIPE_V>();
And(selected.ReinterpretCast<uint16_t>(),selected.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
Select(position,selected,candidate,position,SELMODE::VSEL_TENSOR_TENSOR_MODE,64);PipeBarrier<PIPE_V>();
}
Adds(position,position,1.0f,64);PipeBarrier<PIPE_V>();Cast(lower,position,RoundMode::CAST_RINT,64);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
}

TBuf<QuePosition::VECCALC> sortBuffer;pipe.InitBuffer(sortBuffer,4096);
auto keys=sortBuffer.Get<float>();auto products=keys[64];auto seq=sortBuffer.Get<uint32_t>()[128];auto sorted=keys[192];auto merged=keys[320];
auto evenOffsets=sortBuffer.Get<uint32_t>()[448];auto oddOffsets=sortBuffer.Get<uint32_t>()[512];auto nextOffsets=sortBuffer.Get<uint32_t>()[576];
auto keyFloat=sortBuffer.Get<float>()[640];auto decoded=sortBuffer.Get<int32_t>()[704];auto colFloat=sortBuffer.Get<float>()[768];auto neighbor=sortBuffer.Get<float>()[848];auto orderedValues=sortBuffer.Get<float>()[912];
auto ends=mask.Get<uint8_t>();auto validEnds=ends[32];
CreateVecIndex(seq.ReinterpretCast<int32_t>(),int32_t(0),64);CreateVecIndex(nextOffsets.ReinterpretCast<int32_t>(),int32_t(1),64);colFloat.SetValue(64,-1.0f);PipeBarrier<PIPE_ALL>();
ShiftLeft(evenOffsets,seq,uint32_t(3),64);ShiftLeft(nextOffsets,nextOffsets,uint32_t(2),64);PipeBarrier<PIPE_V>();
Adds(oddOffsets.ReinterpretCast<int32_t>(),evenOffsets.ReinterpretCast<int32_t>(),int32_t(4),64);PipeBarrier<PIPE_V>();
auto kp=(__ubuf__ float*)keys.GetPhyAddr();auto pp=(__ubuf__ float*)products.GetPhyAddr();
uint32_t localCount=0;
for(uint32_t rr=0;rr<rowsPerTask && first+rr<logicalRows;++rr){uint32_t row=first+rr;
oc=localCodes[rr*512];ov=localValues[rr*512];
Duplicate(keys,-1.0f,64);PipeBarrier<PIPE_ALL>();uint32_t rowBegin=ap,pCount=0,n=0;bool overflow=false;
while(ap<entriesA && uint32_t(ar[ap*2])==row && !overflow){uint32_t k=uint32_t(ac[ap*2]);float value=av[ap];
uint32_t bp=vectorLookup?uint32_t(lower.GetValue(ap-aBegin)):LowerBound(br,entriesB,k);
for(;pCount+4<=64 && bp+4<=entriesB && uint32_t(br[(bp+3)*2])==k;bp+=4,pCount+=4){
uint32_t cnt0=uint32_t(bc[bp*2]),cnt1=uint32_t(bc[(bp+1)*2]),cnt2=uint32_t(bc[(bp+2)*2]),cnt3=uint32_t(bc[(bp+3)*2]);
float p0=value*bv[bp],p1=value*bv[bp+1],p2=value*bv[bp+2],p3=value*bv[bp+3];
float k0=float(int32_t((511-cnt0)*64+63-pCount)),k1=float(int32_t((511-cnt1)*64+62-pCount)),k2=float(int32_t((511-cnt2)*64+61-pCount)),k3=float(int32_t((511-cnt3)*64+60-pCount));
pp[pCount]=p0;pp[pCount+1]=p1;pp[pCount+2]=p2;pp[pCount+3]=p3;
kp[pCount]=k0;kp[pCount+1]=k1;kp[pCount+2]=k2;kp[pCount+3]=k3;
}
for(;bp<entriesB && uint32_t(br[bp*2])==k;++bp){
if(pCount==64){overflow=true;break;}
uint32_t col=uint32_t(bc[bp*2]);kp[pCount]=float(int32_t((511-col)*64+63-pCount));pp[pCount]=value*bv[bp];++pCount;
}
if(!overflow)++ap;
}
if(overflow){
ap=rowBegin;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
while(ap<entriesA && uint32_t(ar[ap*2])==row){uint32_t k=uint32_t(ac[ap*2]);float value=av[ap];
uint32_t bp=vectorLookup?uint32_t(lower.GetValue(ap-aBegin)):LowerBound(br,entriesB,k);
for(;bp<entriesB && uint32_t(br[bp*2])==k;++bp){uint32_t col=uint32_t(bc[bp*2]);float product=value*bv[bp];sum[col]=sum[col]+product;bits[col>>6]|=uint64_t(1)<<(col&63);}
++ap;
}
for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);n=uint32_t(GetGatherMaskRemainCount());
}else if(pCount){
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
Sort32(sorted,keys,seq,2);PipeBarrier<PIPE_V>();
auto ordered=sorted;
if(pCount>32){uint16_t lengths[4]={32,32,0,0};MrgSort(merged,MrgSortSrcList<float>(sorted,sorted[64],sorted,sorted),MrgSort4Info(lengths,false,3,1));PipeBarrier<PIPE_V>();ordered=merged;}
auto productOffsets=keys.ReinterpretCast<uint32_t>();
Gather(keyFloat,ordered,evenOffsets,uint32_t(0),64);Gather(productOffsets,ordered.ReinterpretCast<uint32_t>(),oddOffsets,uint32_t(0),64);PipeBarrier<PIPE_V>();
ShiftLeft(productOffsets,productOffsets,uint32_t(2),64);Cast(decoded,keyFloat,RoundMode::CAST_RINT,64);Compares(validEnds,keyFloat,0.0f,CMPMODE::GE,64);PipeBarrier<PIPE_V>();
Gather(orderedValues,products,productOffsets,uint32_t(0),64);ShiftRight(decoded.ReinterpretCast<uint32_t>(),decoded.ReinterpretCast<uint32_t>(),uint32_t(6),64);PipeBarrier<PIPE_V>();
Duplicate(keyFloat.ReinterpretCast<int32_t>(),int32_t(511),64);Adds(orderedValues,orderedValues,0.0f,64);PipeBarrier<PIPE_V>();
Sub(decoded,keyFloat.ReinterpretCast<int32_t>(),decoded,64);PipeBarrier<PIPE_V>();Cast(colFloat,decoded,RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
Gather(neighbor,colFloat,nextOffsets,uint32_t(0),64);PipeBarrier<PIPE_V>();Compare(ends,colFloat,neighbor,CMPMODE::NE,64);PipeBarrier<PIPE_V>();
And(ends.ReinterpretCast<uint16_t>(),ends.ReinterpretCast<uint16_t>(),validEnds.ReinterpretCast<uint16_t>(),4);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
auto vals=(__ubuf__ float*)orderedValues.GetPhyAddr();
uint64_t validPositions=pCount==64?~uint64_t(0):(uint64_t(1)<<pCount)-1;
uint64_t duplicates=~(ends.ReinterpretCast<uint64_t>().GetValue(0)<<1)&validPositions&~uint64_t(1);
while(duplicates){uint32_t q=uint32_t(__builtin_ctzll(duplicates));duplicates&=duplicates-1;vals[q]=vals[q-1]+vals[q];}
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
uint64_t kept=0;GatherMask(ov,orderedValues,ends.ReinterpretCast<uint32_t>(),false,0,GatherMaskParams{1,1,8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(oc,decoded,ends.ReinterpretCast<uint32_t>(),false,0,GatherMaskParams{1,1,8,1},kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);n=uint32_t(GetGatherMaskRemainCount());
}
cnt.SetValue(rr,int32_t(n));localCount+=n;
for(uint32_t w=0;w*64<n;++w){uint32_t lanes=n-w*64;concatWords[(rr*8+w)*4]=lanes>=64?~uint64_t(0):(uint64_t(1)<<lanes)-1;}
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
if(n)Adds(oc,oc,int32_t(row*512),n);PipeBarrier<PIPE_ALL>();
}
uint32_t owned=first<logicalRows ? ((logicalRows-first<rowsPerTask)?logicalRows-first:rowsPerTask) : 0;
if(owned)DataCopyPad(gcounts[first],cnt,DataCopyExtParams{1,owned*4,0,0,0});SyncAll();DataCopy(cnt,gcounts,512);PipeBarrier<PIPE_ALL>();
// Counts are nonnegative integers with total<=250000<2^24: FP32 conversions and sums are exact.
// This reduces structural counts only; numerical SpGEMM accumulation remains scalar in its original order.
auto prefixValues=raw.Get<float>();Cast(prefixValues,cnt,RoundMode::CAST_NONE,logicalRows);PipeBarrier<PIPE_V>();
ReduceSum(prefixValues[512],prefixValues,prefixValues[544],logicalRows);PipeBarrier<PIPE_V>();
uint32_t before=first<logicalRows?first:logicalRows;
if(before)ReduceSum(prefixValues[520],prefixValues,prefixValues[544],int32_t(before));
auto prefixReady=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(prefixReady);WaitFlag<HardEvent::V_S>(prefixReady);
uint32_t total=uint32_t(int32_t(prefixValues.GetValue(512)));
uint32_t offset=before?uint32_t(int32_t(prefixValues.GetValue(520))):0;
GlobalTensor<int64_t> gout;GlobalTensor<half> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ half*)vc,outputCapacity);
auto compactCodes=raw.Get<int32_t>();auto compactValues=raw.Get<float>()[2048];
auto ci=inputs.Get<int64_t>();auto rows=inputs.Get<int64_t>()[2048];auto packedHalf=halfInputs.Get<half>();
if(localCount){
uint64_t compactKept=0;
GatherMask(compactCodes,localCodes,concatPattern,false,0,GatherMaskParams{1,uint8_t(owned*8),8,1},compactKept);PipeBarrier<PIPE_V>();
GatherMask(compactValues,localValues,concatPattern,false,0,GatherMaskParams{1,uint8_t(owned*8),8,1},compactKept);PipeBarrier<PIPE_V>();
// Count/prefix scratch is no longer live; each task has at most1512 outputs.
auto decodedRows=lookup.Get<int32_t>();
// Reuse preexisting 16384-byte sort-independent input scratch for up to2048 lanes.
auto rowInts=inputs.Get<int32_t>()[8192];
ShiftRight(rowInts.ReinterpretCast<uint32_t>(),compactCodes.ReinterpretCast<uint32_t>(),uint32_t(9),localCount);PipeBarrier<PIPE_V>();
Cast(rows,rowInts,RoundMode::CAST_NONE,localCount);PipeBarrier<PIPE_V>();
ShiftLeft(rowInts.ReinterpretCast<uint32_t>(),rowInts.ReinterpretCast<uint32_t>(),uint32_t(9),localCount);PipeBarrier<PIPE_V>();
Sub(compactCodes,compactCodes,rowInts,localCount);Cast(packedHalf,compactValues,RoundMode::CAST_RINT,localCount);PipeBarrier<PIPE_V>();
Cast(ci,compactCodes,RoundMode::CAST_NONE,localCount);PipeBarrier<PIPE_ALL>();
DataCopyPad(gout[offset],rows,DataCopyExtParams{1,localCount*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,localCount*8,0,0,0});DataCopyPad(gvalues[offset],packedHalf,DataCopyExtParams{1,localCount*2,0,0,0});PipeBarrier<PIPE_ALL>();
}
Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(hv,half(0),512);PipeBarrier<PIPE_ALL>();
uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],hv,DataCopyExtParams{1,n*2,0,0,0});}
PipeBarrier<PIPE_ALL>();
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);Rows(ia,va,ib,vb,ic,vc,ws);}
};

// Sorted COO permits direct B row lookup; each row remains owned by one task.


// Exact structural non-emptiness test for full physical input planes.
template<class T> class SpspmmDistributedSetProof {
public:
__aicore__ inline bool Run(GM_ADDR ia,GM_ADDR ib,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws){
TPipe pipe;TBuf<QuePosition::VECCALC> inputB,inputA,packedB,rowsFloat,work,outIndex,outValue;
pipe.InitBuffer(inputB,8000);pipe.InitBuffer(inputA,576);pipe.InitBuffer(packedB,4096);pipe.InitBuffer(rowsFloat,4096);pipe.InitBuffer(work,2048);pipe.InitBuffer(outIndex,8000);pipe.InitBuffer(outValue,4000);
auto br64=inputB.Get<int64_t>();auto ar64=inputA.Get<int64_t>();GlobalTensor<int64_t> ga,gb;ga.SetGlobalBuffer((__gm__ int64_t*)ia,2000);gb.SetGlobalBuffer((__gm__ int64_t*)ib,2000);
DataCopy(br64,gb,1000);DataCopyPad(ar64[64],ga[1000],DataCopyExtParams{1,8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
auto ms=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(ms);WaitFlag<HardEvent::MTE2_S>(ms);
auto br=(__ubuf__ int32_t*)br64.GetPhyAddr();uint32_t firstKey=uint32_t(int32_t(ar64.GetValue(64)));uint32_t lo=0,hi=1000;
while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(br[mid*2])<firstKey)lo=mid+1;else hi=mid;}
if(lo<1000 && uint32_t(br[lo*2])==firstKey)return false;
uint32_t core=GetBlockIdx();DataCopyPad(ar64,ga[1000+core*25],DataCopyExtParams{1,200,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
auto bInts=packedB.Get<int32_t>();auto bRows=rowsFloat.Get<float>();uint64_t kept=0;GatherMaskParams gatherParams;gatherParams.repeatTimes=1;
// The initial MTE2->S wait completed the B input before this vector read.
auto mv=pipe.FetchEventID(HardEvent::MTE2_V);SetFlag<HardEvent::MTE2_V>(mv);WaitFlag<HardEvent::MTE2_V>(mv);
GatherMask(bInts,br64.ReinterpretCast<int32_t>(),uint8_t(1),true,2000,gatherParams,kept);PipeBarrier<PIPE_V>();Cast(bRows,bInts,RoundMode::CAST_NONE,1000);Duplicate(bRows[1000],1.0e30f,24);PipeBarrier<PIPE_ALL>();
auto query=work.Get<float>();auto position=work.Get<float>()[64];auto candidate=work.Get<float>()[128];auto gathered=work.Get<float>()[192];auto offsets=work.Get<uint32_t>()[256];auto lower=work.Get<int32_t>()[320];auto selected=work.Get<uint8_t>()[1536];
CreateVecIndex(offsets.ReinterpretCast<int32_t>(),int32_t(0),64);Duplicate(query,512.0f,64);Duplicate(position,-1.0f,64);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,uint32_t(3),64);PipeBarrier<PIPE_V>();Gather(lower,ar64.ReinterpretCast<int32_t>(),offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();Cast(query,lower,RoundMode::CAST_NONE,25);PipeBarrier<PIPE_V>();
for(uint32_t step=512;step;step>>=1){
Adds(candidate,position,float(int32_t(step)),64);PipeBarrier<PIPE_V>();Cast(offsets.ReinterpretCast<int32_t>(),candidate,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();ShiftLeft(offsets,offsets,uint32_t(2),64);PipeBarrier<PIPE_V>();
Gather(gathered,bRows,offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();Compare(selected,gathered,query,CMPMODE::LT,64);PipeBarrier<PIPE_V>();Select(position,selected,candidate,position,SELMODE::VSEL_TENSOR_TENSOR_MODE,64);PipeBarrier<PIPE_V>();
}
Adds(position,position,1.0f,64);PipeBarrier<PIPE_V>();Cast(offsets.ReinterpretCast<int32_t>(),position,RoundMode::CAST_RINT,64);PipeBarrier<PIPE_V>();ShiftLeft(offsets,offsets,uint32_t(2),64);PipeBarrier<PIPE_V>();Gather(gathered,bRows,offsets,uint32_t(0),64);PipeBarrier<PIPE_V>();Compare(selected,gathered,query,CMPMODE::EQ,64);
auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
uint64_t matches=selected.ReinterpretCast<uint64_t>().GetValue(0)&((uint64_t(1)<<25)-1);auto flags=work.Get<int32_t>();flags.SetValue(0,matches?1:0);PipeBarrier<PIPE_ALL>();
GlobalTensor<int32_t> globalFlags;globalFlags.SetGlobalBuffer((__gm__ int32_t*)ws,64);DataCopyPad(globalFlags[core],flags,DataCopyExtParams{1,4,0,0,0});SyncAll();DataCopy(flags,globalFlags,64);PipeBarrier<PIPE_ALL>();
Cast(position,flags,RoundMode::CAST_NONE,40);PipeBarrier<PIPE_V>();ReduceMax(candidate,position,gathered,40);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
if(candidate.GetValue(0)>0.0f)return false;
auto oi=outIndex.Get<int64_t>();auto ov=outValue.Get<T>();Duplicate(oi.ReinterpretCast<int32_t>(),int32_t(-1),2000);Duplicate(ov,T(0),1000);PipeBarrier<PIPE_ALL>();
GlobalTensor<int64_t> gout;GlobalTensor<T> gval;gout.SetGlobalBuffer((__gm__ int64_t*)ic,80000);gval.SetGlobalBuffer((__gm__ T*)vc,40000);uint32_t offset=core*1000;
DataCopy(gout[offset],oi,1000);DataCopy(gout[40000+offset],oi,1000);DataCopyPad(gval[offset],ov,DataCopyExtParams{1,uint32_t(1000*sizeof(T)),0,0,0});PipeBarrier<PIPE_ALL>();return true;
}
};

template<class T> class SpspmmWitnessSetProof {
public:
__aicore__ inline bool Run(GM_ADDR ia,GM_ADDR ib,GM_ADDR ic,GM_ADDR vc) {
TPipe pipe;TBuf<QuePosition::VECCALC> raw,packed,fp,tmp,result,oi,ov;
pipe.InitBuffer(raw,16000);pipe.InitBuffer(packed,8192);pipe.InitBuffer(fp,8192);
pipe.InitBuffer(tmp,4096);pipe.InitBuffer(result,128);pipe.InitBuffer(oi,8000);pipe.InitBuffer(ov,4000);
auto in=raw.Get<int64_t>();GlobalTensor<int64_t> ga,gb;ga.SetGlobalBuffer((__gm__ int64_t*)ia,2000);gb.SetGlobalBuffer((__gm__ int64_t*)ib,2000);
DataCopy(in,ga[1000],1000);DataCopy(in[1000],gb,1000);
auto msInput=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(msInput);WaitFlag<HardEvent::MTE2_S>(msInput);
auto bRows=(__ubuf__ int32_t*)in[1000].GetPhyAddr();uint32_t firstKey=uint32_t(int32_t(in.GetValue(0))),lo=0,hi=1000;
while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(bRows[mid*2])<firstKey)lo=mid+1;else hi=mid;}
if(lo<1000 && uint32_t(bRows[lo*2])==firstKey)return false;
#if !defined(ORIG_DTYPE_VALUEA) || ORIG_DTYPE_VALUEA == DT_FLOAT16
if constexpr(sizeof(T)==2){
// Each of the eight 32-bit words represents one part of the inner domain.
constexpr uint32_t bins=8, lanes=1024, tablePitch=288;
TBuf<QuePosition::VECCALC> tableBuffer,planeBuffer;
pipe.InitBuffer(tableBuffer,bins*tablePitch*4);pipe.InitBuffer(planeBuffer,2*bins*lanes*4);
auto table=tableBuffer.Get<uint32_t>();auto planes=planeBuffer.Get<uint32_t>();
auto offsets=packed.Get<uint32_t>();
Duplicate(table,uint32_t(0),bins*tablePitch);
GatherMaskParams params;params.repeatTimes=1;uint64_t unused=0;
GatherMask(offsets,in.ReinterpretCast<uint32_t>(),uint8_t(1),true,2000,params,unused);
GatherMask(offsets[lanes],in[1000].ReinterpretCast<uint32_t>(),uint8_t(1),true,2000,params,unused);
Duplicate(offsets[1000],uint32_t(256),24);Duplicate(offsets[lanes+1000],uint32_t(256),24);
PipeBarrier<PIPE_V>();ShiftLeft(offsets,offsets,uint32_t(2),2*lanes);PipeBarrier<PIPE_ALL>();
auto oneHot=(__ubuf__ uint32_t*)table.GetPhyAddr();
for(uint32_t bit=0;bit<32;++bit)oneHot[bit]=uint32_t(1)<<bit;
PipeBarrier<PIPE_ALL>();
for(uint32_t g=1;g<bins;++g)DataCopy(table[g*(tablePitch+32)],table,32);
PipeBarrier<PIPE_ALL>();
for(uint32_t g=0;g<bins;++g)
Gather(planes[2*g*lanes],table,offsets,g*tablePitch*4,2*lanes);
PipeBarrier<PIPE_V>();auto words=planes.ReinterpretCast<uint16_t>();
// Reduce all sixteen planes in parallel. Stop at a 32-byte block.
for(uint32_t half=lanes/2;half>=8;half/=2){
for(uint32_t off=0;off<half;off+=64){
uint32_t n=half<64?half:64;
Or(words[off*2],words[off*2],words[(half+off)*2],uint64_t(n*2),uint8_t(2*bins),
BinaryRepeatParams{1,1,1,128,128,128});
}
PipeBarrier<PIPE_V>();
}
PipeBarrier<PIPE_ALL>();auto ptr=(__ubuf__ uint64_t*)planes.GetPhyAddr();
uint32_t common=0;
for(uint32_t g=0;g<bins;++g){
auto a=ptr+g*lanes;auto b=a+lanes/2;
uint64_t aa=a[0]|a[1]|a[2]|a[3],bb=b[0]|b[1]|b[2]|b[3];
common|=uint32_t(aa|(aa>>32))&uint32_t(bb|(bb>>32));
}
if(common)return false;
}else{
#endif
// Partition the B input positions. Repeated or interleaved keys set the same presence bit.
constexpr uint32_t entries=1000, tasks=40, chunk=entries/tasks;
auto member=fp.Get<float>();auto offsets=packed.Get<int32_t>();auto hit=raw.Get<float>();
auto scratch=tmp.Get<float>();auto r=result.Get<float>();
auto vs=pipe.FetchEventID(HardEvent::V_S);auto sv=pipe.FetchEventID(HardEvent::S_V);
Duplicate(member,0.0f,256);
uint64_t kept=0;GatherMaskParams params;params.repeatTimes=1;
GatherMask(offsets,in.ReinterpretCast<int32_t>(),uint8_t(1),true,entries*2,params,kept);
SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
uint32_t core=GetBlockIdx();auto table=(__ubuf__ float*)member.GetPhyAddr();
for(uint32_t q=core*chunk;q<(core+1)*chunk;++q)table[uint32_t(bRows[q*2])]=1.0f;
SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(2),entries);
PipeBarrier<PIPE_V>();Gather(hit,member,offsets.ReinterpretCast<uint32_t>(),uint32_t(0),entries);
PipeBarrier<PIPE_V>();ReduceMax(r,hit,scratch,entries);
PipeBarrier<PIPE_ALL>();auto flags=member[512];
Duplicate(flags,0.0f,8);PipeBarrier<PIPE_ALL>();flags.SetValue(0,r.GetValue(0));PipeBarrier<PIPE_ALL>();
GlobalTensor<float> exchange;exchange.SetGlobalBuffer((__gm__ float*)ic,tasks*8);
DataCopy(exchange[core*8],flags,8);SyncAll();DataCopy(flags,exchange,tasks*8);PipeBarrier<PIPE_ALL>();
ReduceMax(r,flags,scratch,tasks*8);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
bool nonempty=r.GetValue(0)>0.0f;
// All consumers must finish reading temporary flags before reusing the output plane.
SyncAll();if(nonempty)return false;
#if !defined(ORIG_DTYPE_VALUEA) || ORIG_DTYPE_VALUEA == DT_FLOAT16
}
#endif
auto pi=oi.Get<int64_t>();auto pv=ov.Get<T>();
Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),2000);Duplicate(pv,T(0),1000);
auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,80000);GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,40000);
for(uint32_t off=GetBlockIdx()*1000;off<40000;off+=GetBlockNum()*1000){
DataCopy(gi[off],pi,1000);DataCopy(gi[40000+off],pi,1000);
if constexpr(sizeof(T)==2) {
// Each task emits1000 values; FP16 requires a padded2000-byte DMA.
DataCopyPad(gv[off],pv,DataCopyExtParams{1,2000,0,0,0});
} else {DataCopy(gv[off],pv,1000);}
}
auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);return true;
}
};

// Every core verifies the full certificate before writing its disjoint output stripe.
template<class T> class SpspmmHistoricalHalfOrderedDomain10 {
public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR ib, GM_ADDR ic, GM_ADDR vc,
const __gm__ SpspmmTilingData &t) {
// Both full-plane selectors guarantee SetEntries and SetOutput for every dispatched shape.
constexpr uint32_t entriesA=SpspmmPolicy::SetEntries,entriesB=entriesA;
constexpr uint32_t limit=1024,owners=10;
constexpr uint32_t granularity=32/sizeof(T),units=SpspmmPolicy::SetOutput/granularity;
static_assert(SpspmmPolicy::SetOutput%granularity==0);
constexpr uint32_t stripeLimit=((units+owners-1)/owners)*granularity;
if(GetBlockNum()!=owners)return false;
uint32_t begin, stripe;
if constexpr(sizeof(T)==4){
uint32_t core=GetBlockIdx();
static_assert(SpspmmPolicy::SetOutput%owners==0);
begin=core*stripeLimit;
stripe=stripeLimit;
}else{
stripe=stripeLimit;begin=GetBlockIdx()*stripe;
}
constexpr uint32_t keyBase=2*limit*sizeof(int64_t);
constexpr uint32_t floatBase=keyBase+2*limit*sizeof(int32_t);
constexpr uint32_t scratchBase=floatBase+2*limit*sizeof(float);
constexpr uint32_t boundBase=scratchBase+4096, indexBase=boundBase+64;
constexpr uint32_t valueBase=indexBase+stripeLimit*16;
static_assert(valueBase+stripeLimit*sizeof(T)<=SpspmmPolicy::UbBytes);
LocalTensor<int64_t> in(TPosition::VECCALC,0,2*limit);
LocalTensor<int32_t> keys(TPosition::VECCALC,keyBase,2*limit);
LocalTensor<float> keysFp(TPosition::VECCALC,floatBase,2*limit);
LocalTensor<float> scratch(TPosition::VECCALC,scratchBase,1024);
LocalTensor<float> extrema(TPosition::VECCALC,boundBase,16);
LocalTensor<int32_t> indices(TPosition::VECCALC,indexBase,4*stripeLimit);
LocalTensor<T> values(TPosition::VECCALC,valueBase,stripeLimit);
GlobalTensor<int64_t> a,b,idx;
GlobalTensor<T> val;
a.SetGlobalBuffer((__gm__ int64_t*)ia, 2*entriesA);
b.SetGlobalBuffer((__gm__ int64_t*)ib, 2*entriesB);
static_assert(entriesA%8==0 && entriesB==entriesA && entriesA<=limit && limit==1024);
constexpr bool firstRow=sizeof(T)==2;
DataCopy(in,a[entriesA],entriesA);
DataCopy(in[limit],b,firstRow?4:entriesB);
Duplicate(indices,int32_t(-1),2*stripe);
Duplicate(values,T(0),stripe);
idx.SetGlobalBuffer((__gm__ int64_t*)ic,2*SpspmmPolicy::SetOutput);
val.SetGlobalBuffer((__gm__ T*)vc,SpspmmPolicy::SetOutput);
auto vm=EVENT_ID0;
SetFlag<HardEvent::V_MTE3>(vm); WaitFlag<HardEvent::V_MTE3>(vm);
if constexpr(sizeof(T)==4){
DataCopy(idx[begin],indices.ReinterpretCast<int64_t>(),stripe);
DataCopy(idx[SpspmmPolicy::SetOutput+begin],indices.ReinterpretCast<int64_t>(),stripe);
}else{
DataCopy(idx[2*begin],indices.ReinterpretCast<int64_t>(),stripe);
DataCopy(idx[2*begin+stripe],indices.ReinterpretCast<int64_t>(),stripe);
}
DataCopy(val[begin],values,stripe);
auto mv=EVENT_ID0;
SetFlag<HardEvent::MTE2_V>(mv); WaitFlag<HardEvent::MTE2_V>(mv);
auto lanes=in.ReinterpretCast<int32_t>();
Duplicate(lanes[entriesA*2],int32_t(0),2*(limit-entriesA));
if constexpr(!firstRow) Duplicate(lanes[(limit+entriesB)*2],int32_t(SpspmmPolicy::SetExtent),2*(limit-entriesB));
PipeBarrier<PIPE_V>();
// The exponent bias maps valid nonnegative coordinate words to normal ordered FP32 values.
Adds(lanes,lanes,int32_t(0x3f800000),firstRow?2*limit:4*limit);PipeBarrier<PIPE_V>();
auto normal=in.ReinterpretCast<float>();
uint64_t lowWords[2]={0x5555555555555555ULL,0};
WholeReduceMax(scratch,normal,lowWords,32,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
if constexpr(!firstRow) WholeReduceMin(scratch[64],normal[2*limit],lowWords,32,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
PipeBarrier<PIPE_V>();
WholeReduceMax(extrema,scratch,32,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
if constexpr(!firstRow) WholeReduceMin(extrema[8],scratch[64],32,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
auto vs=EVENT_ID0;
SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
bool overlap;
if constexpr(firstRow){
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
overlap=extrema.ReinterpretCast<int32_t>().GetValue(0)-0x3f800000>=in.GetValue(limit);
}else{
overlap=extrema.GetValue(0)>=extrema.GetValue(8);
}
if (overlap) {
// A later path may write any output position, including another owner's stripe.
PipeBarrier<PIPE_ALL>();
TPipe fallbackPipe;
SyncAll();
return false;
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
return true;
}
};


template<class T> class SpspmmOrderedDomain {
public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR ib, GM_ADDR ic, GM_ADDR vc,
const __gm__ SpspmmTilingData &t) {
// Both full-plane selectors guarantee SetEntries and SetOutput for every dispatched shape.
constexpr uint32_t entriesA=SpspmmPolicy::SetEntries,entriesB=entriesA;
constexpr uint32_t limit=1024,owners=sizeof(T)==4?10:SpspmmLaunchConfig::Fp16SetOwners;
constexpr uint32_t granularity=32/sizeof(T),units=SpspmmPolicy::SetOutput/granularity;
static_assert(SpspmmPolicy::SetOutput%granularity==0);
constexpr uint32_t stripeLimit=((units+owners-1)/owners)*granularity;
if(GetBlockNum()!=owners)return false;
uint32_t begin, stripe;
uint32_t core=GetBlockIdx();
begin=(core*units/owners)*granularity;
stripe=((core+1)*units/owners)*granularity-begin;
constexpr uint32_t keyBase=2*limit*sizeof(int64_t);
constexpr uint32_t floatBase=keyBase+2*limit*sizeof(int32_t);
constexpr uint32_t scratchBase=floatBase+2*limit*sizeof(float);
constexpr uint32_t boundBase=scratchBase+4096, indexBase=boundBase+64;
constexpr uint32_t valueBase=indexBase+stripeLimit*16;
static_assert(valueBase+stripeLimit*sizeof(T)<=SpspmmPolicy::UbBytes);
LocalTensor<int64_t> in(TPosition::VECCALC,0,2*limit);
LocalTensor<int32_t> keys(TPosition::VECCALC,keyBase,2*limit);
LocalTensor<float> keysFp(TPosition::VECCALC,floatBase,2*limit);
LocalTensor<float> scratch(TPosition::VECCALC,scratchBase,1024);
LocalTensor<float> extrema(TPosition::VECCALC,boundBase,16);
LocalTensor<int32_t> indices(TPosition::VECCALC,indexBase,4*stripeLimit);
LocalTensor<T> values(TPosition::VECCALC,valueBase,stripeLimit);
GlobalTensor<int64_t> a,b,idx;
GlobalTensor<T> val;
a.SetGlobalBuffer((__gm__ int64_t*)ia, 2*entriesA);
b.SetGlobalBuffer((__gm__ int64_t*)ib, 2*entriesB);
static_assert(entriesA%8==0 && entriesB==entriesA && entriesA<=limit && limit==1024);
DataCopy(in,a[entriesA],entriesA);
DataCopy(in[limit],b,entriesB);
Duplicate(indices,int32_t(-1),(sizeof(T)==4?2:4)*stripe);
Duplicate(values,T(0),stripe);
idx.SetGlobalBuffer((__gm__ int64_t*)ic,2*SpspmmPolicy::SetOutput);
val.SetGlobalBuffer((__gm__ T*)vc,SpspmmPolicy::SetOutput);
auto vm=EVENT_ID0;
SetFlag<HardEvent::V_MTE3>(vm); WaitFlag<HardEvent::V_MTE3>(vm);
if constexpr(sizeof(T)==4){
DataCopy(idx[begin],indices.ReinterpretCast<int64_t>(),stripe);
DataCopy(idx[SpspmmPolicy::SetOutput+begin],indices.ReinterpretCast<int64_t>(),stripe);
}else{
DataCopy(idx[2*begin],indices.ReinterpretCast<int64_t>(),2*stripe);
}
DataCopy(val[begin],values,stripe);
auto mv=EVENT_ID0;
SetFlag<HardEvent::MTE2_V>(mv); WaitFlag<HardEvent::MTE2_V>(mv);
auto lanes=in.ReinterpretCast<int32_t>();
Duplicate(lanes[entriesA*2],int32_t(0),2*(limit-entriesA));
Duplicate(lanes[(limit+entriesB)*2],int32_t(SpspmmPolicy::SetExtent),2*(limit-entriesB));
PipeBarrier<PIPE_V>();
// The exponent bias maps valid nonnegative coordinate words to normal ordered FP32 values.
Adds(lanes,lanes,int32_t(0x3f800000),4*limit);PipeBarrier<PIPE_V>();
auto normal=in.ReinterpretCast<float>();
uint64_t lowWords[2]={0x5555555555555555ULL,0};
WholeReduceMax(scratch,normal,lowWords,32,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
WholeReduceMin(scratch[64],normal[2*limit],lowWords,32,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
PipeBarrier<PIPE_V>();
WholeReduceMax(extrema,scratch,32,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
WholeReduceMin(extrema[8],scratch[64],32,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
auto vs=EVENT_ID0;
SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
if (extrema.GetValue(0)>=extrema.GetValue(8)) {
// A later path may write any output position, including another owner's stripe.
PipeBarrier<PIPE_ALL>();
TPipe fallbackPipe;
SyncAll();
return false;
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
return true;
}
};

namespace {
class SmallCooHalf {
template <typename U>
__aicore__ __attribute__((always_inline)) static LocalTensor<U> Ub(uint32_t byteOff, uint32_t count) {
return LocalTensor<U>(TPosition::VECCALC, byteOff, count);
}
public:
template<uint32_t owners = 8, bool IsFp16 = true>
__aicore__ __attribute__((noinline)) void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t);
};


template<uint32_t CAP = 1024, uint32_t Tasks = 36, uint32_t BCap = CAP, bool KGroup = false, uint32_t PacketStride = 640, bool HoistOpt = false, uint32_t PPH = 18, uint32_t Groups = 4, bool IsFp16 = false, bool Fp16Pack = false, bool Fp16Acc = false, bool HalfFlat = false, bool EarlyPad = false, bool Unroll4 = false>
class FastRawSpGEMM {
static constexpr uint32_t GroupRows = (Groups == 10u) ? 50u : ((Groups == 8u) ? 63u : ((Groups == 6u) ? 84u : ((Groups == 5u) ? 100u : 125u)));
static constexpr uint32_t SlotBufW = (Groups >= 8u) ? 256u : 1024u;
static constexpr bool UseHalfFlat = IsFp16 && HalfFlat;
static constexpr uint32_t MaskWordsPerRow = 16;
static constexpr uint32_t Tile = 12288;
static constexpr uint32_t CoresPerGroup = Tasks / Groups;
static constexpr uint32_t MaxRows = (Tasks == 34u) ? 15u : ((GroupRows + CoresPerGroup - 1u) / CoresPerGroup);
static constexpr uint32_t Cells = MaxRows * 512u;
static constexpr uint32_t UbBaseW = 128u;
static constexpr uint32_t BBase = 2u * BCap + 64u;
static constexpr uint32_t PackWords = Fp16Pack ? 256u : 512u;
static constexpr uint32_t PackBytes = PackWords * 4u;
static constexpr uint16_t PackBlks = uint16_t(PackWords >> 3);
static constexpr uint32_t StageValWords = Fp16Acc ? (Cells / 2u) : Cells;
static constexpr uint32_t StageMaskRowW = Fp16Acc ? 64u : 32u;
static constexpr uint32_t StageMasks = 4096u + StageValWords;
static constexpr uint32_t BBitmaps = StageMasks + MaxRows * StageMaskRowW;
static constexpr uint32_t BatchRaw = BBitmaps + (Fp16Acc ? 8064u : 8000u);
static constexpr uint32_t PacketBatch = BatchRaw + (192u - BatchRaw % 128u) % 128u;
static constexpr uint32_t BatchSpanW = (PPH * PackWords * 2u > 2u * Cells) ? (PPH * PackWords * 2u) : (2u * Cells);
static constexpr uint32_t CompactMask = PacketBatch + BatchSpanW;
static constexpr uint32_t KeptValues = (PPH * PackWords > 18u * 512u) ? 41536u : 40000u;
static constexpr uint32_t Ff = KeptValues + Cells;
static constexpr uint32_t Flags = Ff + 8u;
static constexpr uint32_t AWords = Flags + Tasks * 8u;
static constexpr uint32_t OrdHoistOff = 42048u;
static constexpr uint32_t KOrdHoistOff = (Groups >= 5u) ? 32768u : 42048u;
static constexpr uint32_t KDupHoistOff = KOrdHoistOff + 1024u;
static_assert((Tasks % Groups == 0 || Tasks == 34u) && MaxRows <= 16u, "owner rows exceed layout");
static_assert(!Fp16Acc || (IsFp16 && Fp16Pack), "Fp16Acc requires IsFp16+Fp16Pack");
static_assert(PPH * PackWords <= (Fp16Acc ? 28u : 24u) * 512u, "PPH exceeds batch buffer");
static_assert((UbBaseW + AWords) * 4u <= 196608u && CompactMask + Cells / 32u <= KeptValues, "UB overflow");
static_assert(PacketBatch + 2u * Cells <= CompactMask, "compaction overlap");
static_assert(BBase + 37632u <= OrdHoistOff && (UbBaseW + OrdHoistOff + BCap) * 4u <= 196608u, "ord hoist overflow");
static_assert((Groups >= 5u ? (22528u <= KOrdHoistOff && KDupHoistOff + CAP <= KeptValues) : (4096u + 37632u <= KOrdHoistOff)) && (UbBaseW + KDupHoistOff + CAP) * 4u <= 196608u, "kord hoist overflow");
static_assert(BBase + 3u * Cells + 256u + 3u * BCap + 64u <= OrdHoistOff, "packB overlaps hoisted ord");
static_assert((!HoistOpt) || (UbBaseW + 20608u + 4u * Groups * SlotBufW) * 4u <= 196608u, "nbuf route overflow");
static_assert(6144u <= Cells, "pad overlaps ciRow");
uint32_t logicalRows, innerRows, entriesA, entriesB, outputCapacity;
uint32_t selectedB;
bool invalidSelection;
uint32_t earlyBeg, earlyEnd;
template<typename T>
__aicore__ static inline __ubuf__ T *UbPtr(uint32_t wordOff) {
return reinterpret_cast<__ubuf__ T *>(uintptr_t((UbBaseW + wordOff) * 4u));
}
__aicore__ static inline uint32_t OwnerGroup(uint32_t core) {
if constexpr (Tasks == 34u) {
return uint32_t(core >= 8u) + uint32_t(core >= 17u) + uint32_t(core >= 26u);
}
return core / CoresPerGroup;
}
__aicore__ static inline uint32_t OwnerBegin(uint32_t core) {
const uint32_t g = OwnerGroup(core);
if constexpr (Tasks == 34u) {
const uint32_t groupStart = g * 9u - uint32_t(g != 0u);
const uint32_t groupSize = (g == 0u || g == 3u) ? 8u : 9u;
const bool outer = (g == 0u || g == 3u);
const uint32_t firstRow = (g == 0u) ? 0u : (g * 130u - 10u);
return firstRow + ((core - groupStart) * (outer ? 120u : 130u)) / groupSize;
}
if constexpr (Groups == 8u) {
if (core >= Tasks) return 500u;
const uint32_t local = core - g * CoresPerGroup;
const uint32_t span = (g == 7u) ? 59u : 63u;
return g * 63u + (local * span) / CoresPerGroup;
}
if constexpr (Groups == 6u) {
if (core >= Tasks) return 500u;
const uint32_t local = core - g * CoresPerGroup;
const uint32_t span = (g == 5u) ? 80u : 84u;
return g * 84u + (local * span) / CoresPerGroup;
}
const uint32_t local = core - g * CoresPerGroup;
return g * GroupRows + (local * GroupRows) / CoresPerGroup;
}
__aicore__ static inline uint32_t GroupSlotsFor(uint32_t entries) {
if constexpr (Groups == 10u || Groups == 8u) {
uint32_t mean = (entries + Tasks * Groups - 1u) / (Tasks * Groups);
uint32_t margin = (mean <= 55u) ? 44u : ((mean <= 85u) ? 52u : 64u);
return ((mean + margin + 15u) / 16u) * 16u;
}
if constexpr (Groups == 6u || Groups == 5u) {
uint32_t mean = (entries + Tasks * Groups - 1u) / (Tasks * Groups);
uint32_t margin = (mean <= 50u) ? 36u : ((mean <= 105u) ? 48u : 64u);
return ((mean + margin + 15u) / 16u) * 16u;
}
return (((entries + Tasks * Groups - 1u) / (Tasks * Groups) + 64u + 31u) / 32u) * 32u;
}
__aicore__ __attribute__((noinline)) static void FastIota(__ubuf__ int32_t *dp, uint32_t n) {
for (uint32_t k = 0; k < 8u; ++k) dp[k] = int32_t(k);
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_mask_norm();
set_vector_mask(0, 0xffull);
vadds(dp + 8, dp, int32_t(8), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffull);
vadds(dp + 16, dp, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull);
vadds(dp + 32, dp, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
#pragma clang loop unroll(disable)
for (uint32_t s = 64u; s < n; s <<= 1) {
uint32_t c = (n - s < s) ? (n - s) : s;
vadds(dp + s, dp, int32_t(s), uint8_t((c + 63u) >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
__aicore__ static inline void GatherMaskU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *maskBits, uint32_t count) {
set_mask_count();
set_vector_mask(0, count);
vreducev2((__ubuf__ uint32_t *)dst, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)maskBits, 1, 1, 0, 8, 0);
set_mask_norm();
}
__aicore__ static inline void GatherMaskU16(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *maskBits, uint32_t count) {
set_mask_count();
set_vector_mask(0, count);
vreducev2((__ubuf__ uint16_t *)dst, (__ubuf__ uint16_t *)src, (__ubuf__ uint16_t *)maskBits, 1, 1, 0, 8, 0);
set_mask_norm();
}
__aicore__ static inline uint32_t FilterChunkStride(uint32_t baseOff, uint32_t stride, GM_ADDR fk, GM_ADDR fv,
uint32_t start, uint32_t chunk, float loKey, float hiKey, uint32_t hoistMode, uint32_t hoistElems) {
auto keys = UbPtr<float>(baseOff);
auto vals = UbPtr<int32_t>(baseOff + stride + 64u);
auto ck = UbPtr<float>(baseOff + 2u * stride + 64u);
auto cv = UbPtr<int32_t>(baseOff);
auto bits = UbPtr<uint8_t>(baseOff + 3u * stride + 128u);
auto above = UbPtr<uint8_t>(baseOff + 3u * stride + 512u);
uint16_t blk = uint16_t(chunk >> 3);
copy_gm_to_ubuf((__ubuf__ void *)keys, (__gm__ void *)((__gm__ float *)fk + start), 0, 1, blk, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if constexpr (UseHalfFlat) copy_gm_to_ubuf((__ubuf__ void *)vals, (__gm__ void *)((__gm__ __fp16 *)fv + start), 0, 1, uint16_t(chunk >> 4), 0, 0);
else copy_gm_to_ubuf((__ubuf__ void *)vals, (__gm__ void *)((__gm__ int32_t *)fv + start), 0, 1, blk, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
if constexpr (HoistOpt) {
if (hoistMode == 1u) {
auto ord = UbPtr<int32_t>(OrdHoistOff);
FastIota(ord, BCap);
set_vector_mask(0, ~0ull);
vadds(ord, ord, int32_t(8), uint8_t(BCap >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)ord, (__ubuf__ uint32_t *)ord, 2u, uint8_t(BCap >> 6), 1, 1, 8, 8);
} else if (hoistMode == 2u) {
auto kOrd = UbPtr<int32_t>(KOrdHoistOff);
auto kDup = UbPtr<int32_t>(KDupHoistOff);
FastIota(kOrd, CAP);
set_vector_mask(0, ~0ull);
vadds(kDup, kOrd, int32_t(-1), uint8_t(CAP >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(kDup, kDup, int32_t(0), uint8_t(CAP >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)kDup, (__ubuf__ uint32_t *)kDup, 2u, uint8_t(CAP >> 6), 1, 1, 8, 8);
if (hoistElems) FastIota(UbPtr<int32_t>(KeptValues), hoistElems);
} else if (hoistMode == 3u && hoistElems) {
FastIota(UbPtr<int32_t>(KeptValues), hoistElems);
}
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
uint8_t rep64 = uint8_t(chunk >> 6);
set_mask_norm();
set_vector_mask(0, ~0ull);
vcmpvs_ge(bits, keys, loKey, rep64, 1, 1, 8, 8);
vcmpvs_lt(above, keys, hiKey, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vand((__ubuf__ uint16_t *)bits, (__ubuf__ uint16_t *)bits, (__ubuf__ uint16_t *)above,
uint8_t((chunk + 2047u) >> 11), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(ck, keys, bits, chunk);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
pipe_barrier(PIPE_V);
if constexpr (UseHalfFlat) {
GatherMaskU16(vals + (stride >> 1), vals, bits, chunk);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
uint32_t cnt = uint32_t(GetGatherMaskRemainCount());
constexpr uint32_t maxKeep = (CAP > BCap ? CAP : BCap) + 64u;
if (cnt && cnt <= maxKeep) {
set_mask_norm(); set_vector_mask(0, ~0ull);
pipe_barrier(PIPE_V);
vconv_f162f32((__ubuf__ float *)cv, (__ubuf__ __fp16 *)(vals + (stride >> 1)), uint8_t((cnt + 63u) >> 6), 1, 1, 8, 4);
}
return cnt;
} else {
GatherMaskU32(cv, vals, bits, chunk);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
return uint32_t(GetGatherMaskRemainCount());
}
}
__aicore__ static inline void Mrg4(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1,
__ubuf__ float *s2, __ubuf__ float *s3, uint16_t l0, uint16_t l1, uint16_t validBit, uint8_t rep) {
__ubuf__ float *arr[4] = {s0, s1, s2, s3};
uint64_t src1 = uint64_t(l0) | (uint64_t(l1) << 16) | (uint64_t(l0) << 32) | (uint64_t(l0) << 48);
uint64_t cfg = uint64_t(rep) | (uint64_t(validBit & 0xFu) << 8);
vmrgsort4(dst, arr, src1, cfg);
}
__aicore__ static inline uint32_t SortAndGroupA(uint32_t activeA, uint32_t core, uint32_t *bEnds) {
constexpr uint32_t packetsPerHalf = PPH;
const uint32_t tileA = (activeA + 127u) & ~127u;
const uint32_t rndA = (activeA + 63u) & ~63u;
const uint8_t rep64 = uint8_t(rndA >> 6);
auto pRC = UbPtr<int32_t>(0);
auto pCol = UbPtr<int32_t>(CAP);
auto pPack = UbPtr<int32_t>(2u * CAP);
auto pVal = UbPtr<int32_t>(3u * CAP);
auto kRot = UbPtr<int32_t>(5120);
auto kKeyF = UbPtr<float>(6144);
auto kSorted = UbPtr<float>(7168);
auto kTmp = UbPtr<float>(9216);
auto kPerm = UbPtr<uint32_t>(11264);
auto kPrevF = UbPtr<float>(12352);
auto kDupIdx = UbPtr<int32_t>(HoistOpt ? KDupHoistOff : 13376u);
auto sRCTmp = UbPtr<int32_t>(14400);
auto sColTmp = UbPtr<int32_t>(16448);
auto uColTmp = UbPtr<int32_t>(17472);
auto newBits = UbPtr<uint8_t>(18496);
auto diffF = UbPtr<float>(19456);
auto diffI = UbPtr<int32_t>(20480);
auto kOrd = UbPtr<int32_t>(HoistOpt ? KOrdHoistOff : 21504u);
if constexpr (!HoistOpt) {
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
FastIota(kOrd, tileA);
set_mask_norm();
set_vector_mask(0, ~0ull);
vector_dup(kKeyF, -1.0f, uint8_t(tileA >> 6), 1, 1, 8, 0);
vadds(kRot, pCol, int32_t((core & 7u) * 64u), rep64, 1, 1, 8, 8);
vadds(kDupIdx, kOrd, int32_t(-1), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)kRot, (__ubuf__ uint32_t *)kRot, 23u, rep64, 1, 1, 8, 8);
vmaxs(kDupIdx, kDupIdx, int32_t(0), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)kRot, (__ubuf__ uint32_t *)kRot, 23u, rep64, 1, 1, 8, 8, false);
vshl((__ubuf__ uint32_t *)kDupIdx, (__ubuf__ uint32_t *)kDupIdx, 2u, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
} else {
set_mask_norm();
set_vector_mask(0, ~0ull);
vector_dup(kKeyF, -1.0f, uint8_t(tileA >> 6), 1, 1, 8, 0);
vadds(kRot, pCol, int32_t((core & 7u) * 64u), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)kRot, (__ubuf__ uint32_t *)kRot, 23u, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)kRot, (__ubuf__ uint32_t *)kRot, 23u, rep64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
}
uint32_t full = activeA >> 6, rem = activeA & 63u;
if (full) vconv_s322f32(kKeyF, kRot, uint8_t(full), 1, 1, 8, 8);
if (rem) {
set_vector_mask(0, (1ull << rem) - 1ull);
vconv_s322f32(kKeyF + (full << 6), kRot + (full << 6), 1, 1, 1, 8, 8);
set_vector_mask(0, ~0ull);
}
pipe_barrier(PIPE_V);
uint32_t rep32 = tileA >> 5;
vbitsort(kTmp, kKeyF, (__ubuf__ uint32_t *)kOrd, uint8_t(rep32));
__ubuf__ float *res = kTmp;
if (rep32 > 1u) {
pipe_barrier(PIPE_V);
uint32_t n1 = (rep32 + 3u) >> 2;
Mrg4(kSorted, kTmp, kTmp + 64, kTmp + 128, kTmp + 192, 32, 32, 0xFu, uint8_t(n1));
res = kSorted;
if (n1 > 1u) {
pipe_barrier(PIPE_V);
uint32_t full2 = n1 >> 2, rem2 = n1 & 3u;
if (full2) Mrg4(kTmp, kSorted, kSorted + 256, kSorted + 512, kSorted + 768, 128, 128, 0xFu, uint8_t(full2));
if (rem2 > 1u) {
uint32_t off = full2 << 10;
Mrg4(kTmp + off, kSorted + off, kSorted + off + 256u, kSorted + off + (rem2 > 2u ? 512u : 0u), kSorted + off, 128, 128, uint16_t((1u << rem2) - 1u), 1);
} else if (rem2 == 1u) {
uint32_t off = full2 << 10;
copy_ubuf_to_ubuf((__ubuf__ void *)(kTmp + off), (__ubuf__ void *)(kSorted + off), 0, 1, 32, 0, 0);
}
res = kTmp;
if (((n1 + 3u) >> 2) > 1u) {
pipe_barrier(PIPE_V);
Mrg4(kSorted, kTmp, kTmp + 1024, kTmp, kTmp, 512, uint16_t((n1 - 4u) * 128u), 0x3u, 1);
res = kSorted;
}
}
}
pipe_barrier(PIPE_V);
uint8_t exRep = uint8_t(rndA >> 5);
set_mask_norm();
set_vector_mask(0, ~0ull);
vreducev2((__ubuf__ uint32_t *)kKeyF, (__ubuf__ uint32_t *)res, (__ubuf__ uint32_t *)res, exRep, 1, 1, 8, 0);
vreducev2(kPerm, (__ubuf__ uint32_t *)res, (__ubuf__ uint32_t *)res, exRep, 1, 2, 8, 0);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t *)kPrevF, (__ubuf__ uint32_t *)kDupIdx, uint32_t(uintptr_t(kKeyF)), 8, rep64);
vshl(kPerm, kPerm, 2u, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpv_ne(newBits, kPrevF, kKeyF, rep64, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
vsub(diffF, kPrevF, kKeyF, rep64, 1, 1, 1, 8, 8, 8);
vgather((__ubuf__ uint32_t *)sRCTmp, kPerm, uint32_t(uintptr_t(pRC)), 8, rep64);
vgather((__ubuf__ uint32_t *)pVal, kPerm, uint32_t(uintptr_t(UbPtr<int32_t>(4096u))), 8, rep64);
vgather((__ubuf__ uint32_t *)sColTmp, kPerm, uint32_t(uintptr_t(pCol)), 8, rep64);
pipe_barrier(PIPE_V);
vconv_f322s32r(diffI, diffF, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmins(diffI, diffI, int32_t(1), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)diffI, (__ubuf__ uint32_t *)diffI, 15u, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pRC, sRCTmp, diffI, rep64, 1, 1, 1, 8, 8, 8);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
auto ntp = (__ubuf__ uint64_t *)newBits;
ntp[0] |= 1ull;
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
uint32_t nbCnt = 0, seenU = 0, targetU = packetsPerHalf;
uint32_t nWords = (activeA + 63u) >> 6;
for (uint32_t wi = 0; wi < nWords; ++wi) {
uint64_t w = ntp[wi];
if (wi + 1u == nWords && (activeA & 63u)) w &= (1ull << (activeA & 63u)) - 1ull;
uint32_t pc = uint32_t(__builtin_popcountll(w));
while (seenU + pc > targetU) {
uint32_t skip = targetU - seenU;
for (uint32_t s = 0; s < skip; ++s) w &= w - 1ull;
bEnds[nbCnt++] = (wi << 6) + uint32_t(__builtin_ctzll(w));
seenU = targetU;
pc -= skip;
targetU += packetsPerHalf;
}
seenU += pc;
}
bEnds[nbCnt++] = activeA;
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
GatherMaskU32(uColTmp, sColTmp, newBits, activeA);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
if constexpr (PacketStride == 256u) {
vshl((__ubuf__ uint32_t *)pPack, (__ubuf__ uint32_t *)uColTmp, 10u, uint8_t((seenU + 63u) >> 6), 1, 1, 8, 8);
} else if constexpr (PacketStride == 512u) {
vshl((__ubuf__ uint32_t *)pPack, (__ubuf__ uint32_t *)uColTmp, 11u, uint8_t((seenU + 63u) >> 6), 1, 1, 8, 8);
} else {
vmuls(pPack, uColTmp, int32_t(PacketStride * 4u), uint8_t((seenU + 63u) >> 6), 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
return seenU;
}
__aicore__ __attribute__((noinline)) void RouteBAndA(GM_ADDR ib, GM_ADDR vb, GM_ADDR flatB, uint32_t slotsB,
GM_ADDR ia, GM_ADDR va, GM_ADDR flatA, uint32_t slotsA) {
const uint32_t core = GetBlockIdx();
auto rawB = UbPtr<int64_t>(0);
auto col64B = UbPtr<int64_t>(2048);
auto valB = UbPtr<int32_t>(4096);
auto row = UbPtr<int32_t>(5120);
auto col = UbPtr<int32_t>(6144);
auto group = UbPtr<int32_t>(8192);
auto gmask = UbPtr<uint8_t>(10304);
auto encoded = UbPtr<float>(14464);
auto rawA = UbPtr<int64_t>(15488);
auto col64A = UbPtr<int64_t>(17536);
auto valA = UbPtr<int32_t>(19584);
constexpr uint32_t rAlign = IsFp16 ? 15u : 7u;
const uint32_t sB = (core == 0u) ? 0u : ((entriesB * core / Tasks) & ~rAlign);
const uint32_t eB = (core + 1u == Tasks) ? entriesB : ((entriesB * (core + 1u) / Tasks) & ~rAlign);
const uint32_t nB = eB - sB;
copy_gm_to_ubuf((__ubuf__ void *)rawB, (__gm__ void *)((__gm__ int64_t *)ib + sB), 0, 1, uint16_t(nB >> 2), 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)col64B, (__gm__ void *)((__gm__ int64_t *)ib + entriesB + sB), 0, 1, uint16_t(nB >> 2), 0, 0);
if constexpr (IsFp16) {
if ((nB & 15u) == 0u) copy_gm_to_ubuf((__ubuf__ void *)(valB + 512), (__gm__ void *)((__gm__ __fp16 *)vb + sB), 0, 1, uint16_t(nB >> 4), 0, 0);
else copy_gm_to_ubuf_align_b16((__ubuf__ void *)(valB + 512), (__gm__ void *)((__gm__ __fp16 *)vb + sB), 0, 1, nB * 2u, 0, 0, 0, 0);
} else {
copy_gm_to_ubuf((__ubuf__ void *)valB, (__gm__ void *)((__gm__ int32_t *)vb + sB), 0, 1, uint16_t(nB >> 3), 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint32_t sA = (core == 0u) ? 0u : ((entriesA * core / Tasks) & ~rAlign);
const uint32_t eA = (core + 1u == Tasks) ? entriesA : ((entriesA * (core + 1u) / Tasks) & ~rAlign);
const uint32_t nA = eA - sA;
copy_gm_to_ubuf((__ubuf__ void *)rawA, (__gm__ void *)((__gm__ int64_t *)ia + sA), 0, 1, uint16_t(nA >> 2), 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)col64A, (__gm__ void *)((__gm__ int64_t *)ia + entriesA + sA), 0, 1, uint16_t(nA >> 2), 0, 0);
if constexpr (IsFp16) {
if ((nA & 15u) == 0u) copy_gm_to_ubuf((__ubuf__ void *)(valA + 512), (__gm__ void *)((__gm__ __fp16 *)va + sA), 0, 1, uint16_t(nA >> 4), 0, 0);
else copy_gm_to_ubuf_align_b16((__ubuf__ void *)(valA + 512), (__gm__ void *)((__gm__ __fp16 *)va + sA), 0, 1, nA * 2u, 0, 0, 0, 0);
} else {
copy_gm_to_ubuf((__ubuf__ void *)valA, (__gm__ void *)((__gm__ int32_t *)va + sA), 0, 1, uint16_t(nA >> 3), 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
for (uint32_t pass = 0; pass < 2u; ++pass) {
auto out = (__gm__ int32_t *)(pass ? flatA : flatB);
const uint32_t slots = pass ? slotsA : slotsB;
const uint32_t n = pass ? nA : nB;
const uint32_t plane = Tasks * slots;
const uint8_t r32 = uint8_t((n + 31u) >> 5);
const uint8_t r64 = uint8_t((n + 63u) >> 6);
const uint8_t rSl = uint8_t((slots + 63u) >> 6);
auto curRaw = pass ? rawA : rawB;
auto curCol64 = pass ? col64A : col64B;
auto curVal = pass ? valA : valB;
if (pass) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
set_mask_norm();
if constexpr (IsFp16 && !UseHalfFlat) {
copy_ubuf_to_ubuf((__ubuf__ void *)group, (__ubuf__ void *)(curVal + 512), 0, 1, uint16_t((n + 15u) >> 4), 0, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
vconv_f162f32((__ubuf__ float *)curVal, (__ubuf__ __fp16 *)group, r64, 1, 1, 8, 4);
}
set_vector_mask(0, 0xffffffffull);
vconv_s642s32(row, curRaw, r32, 1, 1, 4, 8);
vconv_s642s32(col, curCol64, r32, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
auto groupF = (__ubuf__ float *)group;
set_vector_mask(0, ~0ull);
vconv_s322f32(groupF, row, r64, 1, 1, 8, 8);
vshl((__ubuf__ uint32_t *)row, (__ubuf__ uint32_t *)row, 9u, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(row, row, col, r64, 1, 1, 1, 8, 8, 8);
vadds(groupF, groupF, (Tasks == 34u) ? 10.25f : 0.25f, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_s322f32(encoded, row, r64, 1, 1, 8, 8);
vmuls(groupF, groupF, 1.0f / float((Tasks == 34u) ? 130 : int32_t(GroupRows)), r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32f(group, groupF, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
uint16_t sBlk = uint16_t(slots >> 3);
if constexpr (HoistOpt) {
for (uint32_t gi = 0; gi < Groups; ++gi) {
uint32_t g = gi;
uint32_t slotId = pass * Groups + gi;
auto kk = UbPtr<float>(20608u + slotId * (2u * SlotBufW));
auto kv = UbPtr<int32_t>(20608u + slotId * (2u * SlotBufW) + SlotBufW);
set_mask_norm();
set_vector_mask(0, ~0ull);
vector_dup(kk, -1.0f, rSl, 1, 1, 8, 0);
vcmpvs_eq(gmask, group, int32_t(g), r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(kk, encoded, gmask, n);
if constexpr (UseHalfFlat) GatherMaskU16(kv, curVal + 512, gmask, n);
else GatherMaskU32(kv, curVal, gmask, n);
if (gi & 1u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
if constexpr (UseHalfFlat) {
copy_ubuf_to_gm((__gm__ void *)(out + g * (plane + (plane >> 1)) + core * slots), (__ubuf__ void *)kk, 0, 1, sBlk, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(out + g * (plane + (plane >> 1)) + plane + core * (slots >> 1)), (__ubuf__ void *)kv, 0, 1, uint16_t(slots >> 4), 0, 0);
} else {
copy_ubuf_to_gm((__gm__ void *)(out + g * plane * 2u + core * slots), (__ubuf__ void *)kk, 0, 1, sBlk, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(out + (g * 2u + 1u) * plane + core * slots), (__ubuf__ void *)kv, 0, 1, sBlk, 0, 0);
}
}
} else {
__ubuf__ float *keptKey[2] = {UbPtr<float>(10368), UbPtr<float>(11392)};
__ubuf__ int32_t *keptVal[2] = {UbPtr<int32_t>(12416), UbPtr<int32_t>(13440)};
for (uint32_t g = 0; g < Groups; ++g) {
uint32_t b = g & 1u;
if (pass || g >= 2u) {
if (b) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
set_mask_norm();
set_vector_mask(0, ~0ull);
vector_dup(keptKey[b], -1.0f, rSl, 1, 1, 8, 0);
vcmpvs_eq(gmask, group, int32_t(g), r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(keptKey[b], encoded, gmask, n);
GatherMaskU32(keptVal[b], curVal, gmask, n);
if (b) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
copy_ubuf_to_gm((__gm__ void *)(out + g * plane * 2u + core * slots), (__ubuf__ void *)keptKey[b], 0, 1, sBlk, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(out + (g * 2u + 1u) * plane + core * slots), (__ubuf__ void *)keptVal[b], 0, 1, sBlk, 0, 0);
if (b) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
}
if (pass == 0u) CrossCoreSetFlag<0, PIPE_MTE3>(4);
else CrossCoreSetFlag<0, PIPE_MTE3>(5);
}
if constexpr (HoistOpt) {
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
} else {
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
__aicore__ __attribute__((noinline)) void ReceiveAndPackB(GM_ADDR flatBKeys, GM_ADDR flatBVals, GM_ADDR ic, uint32_t planeB) {
const uint32_t core = GetBlockIdx();
const uint32_t first = OwnerBegin(core);
const uint32_t end = OwnerBegin(core + 1u);
const uint32_t owned = (first < innerRows) ? (((end < innerRows) ? end : innerRows) - first) : 0u;
const uint32_t n = owned * 512u;
auto bKeys = UbPtr<int32_t>(0);
auto bValsZero = UbPtr<int32_t>(BCap);
auto bVals = UbPtr<int32_t>(BCap + 8u);
auto ck = UbPtr<float>(BBase + 24576u + 64u);
auto cv = UbPtr<int32_t>(BBase);
bool bad = false;
uint32_t nb = 0;
const float loKey = float(int32_t(first * 512u));
const float hiKey = float(int32_t(end * 512u));
{
uint32_t count = FilterChunkStride(BBase, Tile, flatBKeys, flatBVals, 0u, planeB, loKey, hiKey, HoistOpt ? 1u : 0u, 0u);
if (count > BCap) { bad = true; nb = BCap + 1u; }
else if (count) {
uint8_t rc64 = uint8_t((count + 63u) >> 6);
set_mask_norm();
set_vector_mask(0, ~0ull);
vadds(ck, ck, -loKey, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(bKeys, ck, rc64, 1, 1, 8, 8);
copy_ubuf_to_ubuf((__ubuf__ void *)bVals, (__ubuf__ void *)cv, 0, 1, uint16_t((count + 7u) >> 3), 0, 0);
nb = count;
}
}
auto map = UbPtr<int32_t>(BBase);
auto primary = UbPtr<float>(BBase + Cells + 64u);
auto mapFloat = UbPtr<float>(BBase + 2u * Cells + 64u);
auto bmask = UbPtr<uint8_t>(BBase + 3u * Cells + 64u);
auto lookup = UbPtr<uint32_t>(BBase + 3u * Cells + 320u);
auto ord = UbPtr<int32_t>(HoistOpt ? OrdHoistOff : (BBase + 3u * Cells + 320u + BCap));
auto chosen = UbPtr<int32_t>(BBase + 3u * Cells + 320u + 2u * BCap);
auto dupBits = UbPtr<uint8_t>(BBase + 3u * Cells + 320u + 3u * BCap);
set_mask_norm();
set_vector_mask(0, ~0ull);
if (n) vector_dup(map, int32_t(0), uint8_t(n >> 6), 1, 1, 8, 0);
bValsZero[0] = 0;
const uint32_t activeB = bad ? 0u : nb;
if (activeB) {
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
uint32_t rndB = (activeB + 63u) & ~63u;
uint8_t rb = uint8_t(rndB >> 6);
if constexpr (!HoistOpt) {
FastIota(ord, rndB);
set_vector_mask(0, ~0ull);
vadds(ord, ord, int32_t(8), rb, 1, 1, 8, 8);
vshl(lookup, (__ubuf__ uint32_t *)bKeys, 2u, rb, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)ord, (__ubuf__ uint32_t *)ord, 2u, rb, 1, 1, 8, 8);
} else {
set_mask_norm();
set_vector_mask(0, ~0ull);
vshl(lookup, (__ubuf__ uint32_t *)bKeys, 2u, rb, 1, 1, 8, 8);
}
auto cell = (__ubuf__ uint32_t * __restrict__)bKeys;
auto address = (__ubuf__ uint32_t * __restrict__)map;
auto nextCell = cell + activeB;
uint32_t rem = activeB, off = (activeB + 8u) * 4u;
if (rem & 1u) { --nextCell; off -= 4u; address[*nextCell] = off; --rem; }
while (rem >= 8u) {
nextCell -= 8; off -= 32u;
auto p64 = reinterpret_cast<const __ubuf__ uint64_t *>(nextCell);
uint64_t q3 = p64[3], q2 = p64[2], q1 = p64[1], q0 = p64[0];
address[uint32_t(q3 >> 32)] = off + 28u; address[uint32_t(q3)] = off + 24u;
address[uint32_t(q2 >> 32)] = off + 20u; address[uint32_t(q2)] = off + 16u;
address[uint32_t(q1 >> 32)] = off + 12u; address[uint32_t(q1)] = off + 8u;
address[uint32_t(q0 >> 32)] = off + 4u;  address[uint32_t(q0)] = off;
rem -= 8u;
}
while (rem) { --nextCell; off -= 4u; address[*nextCell] = off; --rem; }
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
if (activeB) {
uint8_t rb = uint8_t((activeB + 63u) >> 6);
uint32_t fullB = activeB >> 6, remB = activeB & 63u;
set_mask_norm();
set_vector_mask(0, ~0ull);
if (fullB) vgather((__ubuf__ uint32_t *)chosen, lookup, uint32_t(uintptr_t(map)), 8, uint8_t(fullB));
if (remB) {
set_vector_mask(0, (1ull << remB) - 1ull);
vgather((__ubuf__ uint32_t *)(chosen + (fullB << 6)), lookup + (fullB << 6), uint32_t(uintptr_t(map)), 8, 1);
set_vector_mask(0, ~0ull);
}
pipe_barrier(PIPE_V);
vcmpv_eq(dupBits, chosen, ord, rb, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vnot((__ubuf__ uint16_t *)dupBits, (__ubuf__ uint16_t *)dupBits, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(chosen, bKeys, dupBits, activeB);
GatherMaskU32(mapFloat, bVals, dupBits, activeB);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
if (n) {
uint8_t rn = uint8_t(n >> 6);
set_mask_norm();
set_vector_mask(0, ~0ull);
vgather((__ubuf__ uint32_t *)primary, (__ubuf__ uint32_t *)map, uint32_t(uintptr_t(bValsZero)), 8, rn);
set_flag(PIPE_V, PIPE_S, EVENT_ID1);
pipe_barrier(PIPE_V);
vcmpvs_eq(bmask, map, int32_t(0), rn, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vnot((__ubuf__ uint16_t *)bmask, (__ubuf__ uint16_t *)bmask, uint8_t((n + 2047u) >> 11), 1, 1, 8, 8);
}
bool mergedScalar = false;
if (activeB) {
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
uint32_t rest = uint32_t(GetGatherMaskRemainCount());
if (n) wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
if (rest) {
auto dc = (__ubuf__ uint32_t * __restrict__)chosen;
auto dv = (__ubuf__ float * __restrict__)mapFloat;
auto merged = (__ubuf__ float * __restrict__)primary;
uint32_t v = 0;
for (; v + 4u <= rest; v += 4u) {
uint32_t cnt0 = dc[v], cnt1 = dc[v + 1u], cnt2 = dc[v + 2u], cnt3 = dc[v + 3u];
float x0 = dv[v], x1 = dv[v + 1u], x2 = dv[v + 2u], x3 = dv[v + 3u];
if ((cnt0 != cnt1) & (cnt0 != cnt2) & (cnt0 != cnt3) & (cnt1 != cnt2) & (cnt1 != cnt3) & (cnt2 != cnt3)) {
float m0 = merged[cnt0], m1 = merged[cnt1], m2 = merged[cnt2], m3 = merged[cnt3];
merged[cnt0] = m0 + x0; merged[cnt1] = m1 + x1; merged[cnt2] = m2 + x2; merged[cnt3] = m3 + x3;
} else {
merged[cnt0] += x0; merged[cnt1] += x1; merged[cnt2] += x2; merged[cnt3] += x3;
}
}
for (; v < rest; ++v) merged[dc[v]] += dv[v];
mergedScalar = true;
}
} else if (n) {
wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
}
if (owned) {
auto pack = (__gm__ int32_t *)ic;
if constexpr (Fp16Pack) {
if (mergedScalar) { set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); }
else { pipe_barrier(PIPE_V); }
set_mask_norm();
set_vector_mask(0, ~0ull);
vconv_f322f16r((__ubuf__ __fp16 *)map, (__ubuf__ float *)primary, uint8_t(n >> 6), 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
constexpr uint16_t dstGap = uint16_t((PacketStride - 256u) >> 3);
copy_ubuf_to_gm((__gm__ void *)(pack + first * PacketStride), (__ubuf__ void *)map, 0, uint16_t(owned), 32, 0, dstGap);
copy_ubuf_to_gm((__gm__ void *)(pack + innerRows * PacketStride + first * MaskWordsPerRow), (__ubuf__ void *)bmask, 0, 1, uint16_t(owned * 2u), 0, 0);
} else {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
if (mergedScalar) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); }
constexpr uint16_t dstGap = uint16_t((PacketStride - 512u) >> 3);
copy_ubuf_to_gm((__gm__ void *)(pack + first * PacketStride), (__ubuf__ void *)primary, 0, uint16_t(owned), 64, 0, dstGap);
copy_ubuf_to_gm((__gm__ void *)(pack + innerRows * PacketStride + first * MaskWordsPerRow), (__ubuf__ void *)bmask, 0, 1, uint16_t(owned * 2u), 0, 0);
}
}
CrossCoreSetFlag<0, PIPE_MTE3>(6);
selectedB = nb;
invalidSelection = bad;
set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
__aicore__ static inline void LoadPacketsPre(__ubuf__ uint8_t *slot, __gm__ uint8_t * __restrict__ srcBytes,
const __ubuf__ uint32_t * __restrict__ packBytes, int32_t start, uint32_t n) {
auto next = packBytes + start;
uint32_t x = 0;
if ((start & 1) == 0) {
for (; x + 4u <= n; x += 4u) {
auto q = reinterpret_cast<const __ubuf__ uint64_t *>(next);
uint64_t q0 = q[0], q1 = q[1];
next += 4;
copy_gm_to_ubuf((__ubuf__ void *)slot, (__gm__ void *)(srcBytes + uint32_t(q0)), 0, 1, PackBlks, 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)(slot + PackBytes), (__gm__ void *)(srcBytes + (q0 >> 32)), 0, 1, PackBlks, 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)(slot + 2u * PackBytes), (__gm__ void *)(srcBytes + uint32_t(q1)), 0, 1, PackBlks, 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)(slot + 3u * PackBytes), (__gm__ void *)(srcBytes + (q1 >> 32)), 0, 1, PackBlks, 0, 0);
slot += 4u * PackBytes;
}
}
for (; x < n; ++x) {
copy_gm_to_ubuf((__ubuf__ void *)slot, (__gm__ void *)(srcBytes + *next++), 0, 1, PackBlks, 0, 0);
slot += PackBytes;
}
}
__aicore__ static inline float U32ToF32(uint32_t u) {
union { uint32_t i; float f; } x; x.i = u; return x.f;
}
__aicore__ static inline __fp16 U16ToF16(uint16_t u) {
union { uint16_t i; __fp16 h; } x; x.i = u; return x.h;
}
__aicore__ static inline void AccumOneH(__ubuf__ uint8_t *&record, uint64_t &dirty,
__ubuf__ uint8_t * __restrict__ valBase, __ubuf__ uint8_t * __restrict__ maskBase,
const __ubuf__ uint8_t * __restrict__ bMaskBase, uint32_t rc, __fp16 vh) {
if constexpr (KGroup) record += (rc & 0x8000u) >> 5;
uint64_t r = rc >> 16;
uint64_t cb = KGroup ? (rc & 0x7fffu) : (rc & 0xffffu);
uint64_t bit = uint64_t(1) << r;
if (dirty & bit) { pipe_barrier(PIPE_V); dirty = 0; }
dirty |= bit;
if constexpr (Fp16Acc) {
vaxpy((__ubuf__ __fp16 *)(valBase + (r << 10)), (__ubuf__ __fp16 *)record, vh, 4, 1, 1, 8, 8);
vor((__ubuf__ uint16_t *)(maskBase + (r << 8)),
(__ubuf__ uint16_t *)(maskBase + (r << 8)),
(__ubuf__ uint16_t *)(bMaskBase + cb), 1, 1, 1, 1, 8, 8, 8);
} else {
vaxpy((__ubuf__ float *)(valBase + (r << 11)), (__ubuf__ __fp16 *)record, vh, 8, 1, 1, 8, 4);
vor((__ubuf__ uint16_t *)(maskBase + (r << 7)),
(__ubuf__ uint16_t *)(maskBase + (r << 7)),
(__ubuf__ uint16_t *)(bMaskBase + cb), 1, 1, 1, 1, 8, 8, 8);
}
if constexpr (!KGroup) record += PackBytes;
}
__aicore__ static inline void AccumOne(__ubuf__ uint8_t *&record, uint64_t &dirty,
__ubuf__ uint8_t * __restrict__ valBase, __ubuf__ uint8_t * __restrict__ maskBase,
const __ubuf__ uint8_t * __restrict__ bMaskBase, uint32_t rc, float v) {
if constexpr (KGroup) record += (rc & 0x8000u) >> 4;
uint64_t r = rc >> 16;
uint64_t cb = KGroup ? (rc & 0x7fffu) : (rc & 0xffffu);
uint64_t bit = uint64_t(1) << r;
if (dirty & bit) { pipe_barrier(PIPE_V); dirty = 0; }
dirty |= bit;
vaxpy((__ubuf__ float *)(valBase + (r << 11)), (__ubuf__ float *)record, v, 8, 1, 1, 8, 8);
vor((__ubuf__ uint16_t *)(maskBase + (r << 7)),
(__ubuf__ uint16_t *)(maskBase + (r << 7)),
(__ubuf__ uint16_t *)(bMaskBase + cb), 1, 1, 1, 1, 8, 8, 8);
if constexpr (!KGroup) record += PackBytes;
}
__aicore__ static inline void AccumPre(__ubuf__ uint8_t *record, __ubuf__ uint8_t * __restrict__ valBase,
__ubuf__ uint8_t * __restrict__ maskBase, const __ubuf__ uint8_t * __restrict__ bMaskBase,
const __ubuf__ uint32_t * __restrict__ rcPacked, const __ubuf__ float * __restrict__ scale,
int32_t start, uint32_t n) {
if (!n) return;
auto nextRC = rcPacked + start;
if constexpr (KGroup) record -= (nextRC[0] & 0x8000u) >> (Fp16Pack ? 5 : 4);
uint64_t dirty = 0;
if constexpr (Fp16Pack) {
auto nextH = reinterpret_cast<const __ubuf__ __fp16 *>(scale) + start;
if constexpr (Unroll4) {
uint32_t cur = uint32_t(start);
while (n && (cur & 3u)) {
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, *nextRC++, *nextH++);
++cur; --n;
}
auto qRC = reinterpret_cast<const __ubuf__ uint64_t *>(nextRC);
auto qHalf4 = reinterpret_cast<const __ubuf__ uint64_t *>(nextH);
uint32_t quads = n >> 2;
if (quads) {
uint64_t r0 = qRC[0], r1 = qRC[1], hv4 = qHalf4[0];
for (uint32_t q = 1u; q < quads; ++q) {
uint64_t nr0 = qRC[q * 2u], nr1 = qRC[q * 2u + 1u], nhv4 = qHalf4[q];
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0), U16ToF16(uint16_t(hv4)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0 >> 32), U16ToF16(uint16_t(hv4 >> 16)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1), U16ToF16(uint16_t(hv4 >> 32)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1 >> 32), U16ToF16(uint16_t(hv4 >> 48)));
r0 = nr0; r1 = nr1; hv4 = nhv4;
}
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0), U16ToF16(uint16_t(hv4)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0 >> 32), U16ToF16(uint16_t(hv4 >> 16)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1), U16ToF16(uint16_t(hv4 >> 32)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1 >> 32), U16ToF16(uint16_t(hv4 >> 48)));
nextRC += quads << 2; nextH += quads << 2; n &= 3u;
}
while (n--) AccumOneH(record, dirty, valBase, maskBase, bMaskBase, *nextRC++, *nextH++);
} else {
if (uint32_t(start) & 1u) {
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, *nextRC++, *nextH++);
--n;
}
auto qRC = reinterpret_cast<const __ubuf__ uint64_t *>(nextRC);
auto qH = reinterpret_cast<const __ubuf__ uint32_t *>(nextH);
uint32_t pairs = n >> 1;
if (pairs) {
uint64_t rc2 = qRC[0]; uint32_t hv2 = qH[0];
for (uint32_t p = 1u; p < pairs; ++p) {
uint64_t nrc2 = qRC[p]; uint32_t nhv2 = qH[p];
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2), U16ToF16(uint16_t(hv2)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2 >> 32), U16ToF16(uint16_t(hv2 >> 16)));
rc2 = nrc2; hv2 = nhv2;
}
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2), U16ToF16(uint16_t(hv2)));
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2 >> 32), U16ToF16(uint16_t(hv2 >> 16)));
}
if (n & 1u) {
AccumOneH(record, dirty, valBase, maskBase, bMaskBase, nextRC[pairs << 1], nextH[pairs << 1]);
}
}
} else {
auto nextVal = scale + start;
if (uint32_t(start) & 1u) {
AccumOne(record, dirty, valBase, maskBase, bMaskBase, *nextRC++, *nextVal++);
--n;
}
auto qRC = reinterpret_cast<const __ubuf__ uint64_t *>(nextRC);
auto qV = reinterpret_cast<const __ubuf__ uint64_t *>(nextVal);
uint32_t pairs = n >> 1;
if (pairs) {
if constexpr (!KGroup) {
uint32_t p = 0u;
if (pairs >= 2u) {
uint64_t r0 = qRC[0], v0 = qV[0], r1 = qRC[1], v1 = qV[1];
for (p = 2u; p + 1u < pairs; p += 2u) {
uint64_t nr0 = qRC[p], nv0 = qV[p], nr1 = qRC[p + 1u], nv1 = qV[p + 1u];
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0), U32ToF32(uint32_t(v0)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0 >> 32), U32ToF32(uint32_t(v0 >> 32)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1), U32ToF32(uint32_t(v1)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1 >> 32), U32ToF32(uint32_t(v1 >> 32)));
r0 = nr0; v0 = nv0; r1 = nr1; v1 = nv1;
}
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0), U32ToF32(uint32_t(v0)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r0 >> 32), U32ToF32(uint32_t(v0 >> 32)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1), U32ToF32(uint32_t(v1)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(r1 >> 32), U32ToF32(uint32_t(v1 >> 32)));
}
if (p < pairs) {
uint64_t rc2 = qRC[p], v2 = qV[p];
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2), U32ToF32(uint32_t(v2)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2 >> 32), U32ToF32(uint32_t(v2 >> 32)));
}
} else {
uint64_t rc2 = qRC[0], v2 = qV[0];
for (uint32_t p = 1u; p < pairs; ++p) {
uint64_t nrc2 = qRC[p], nv2 = qV[p];
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2), U32ToF32(uint32_t(v2)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2 >> 32), U32ToF32(uint32_t(v2 >> 32)));
rc2 = nrc2; v2 = nv2;
}
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2), U32ToF32(uint32_t(v2)));
AccumOne(record, dirty, valBase, maskBase, bMaskBase, uint32_t(rc2 >> 32), U32ToF32(uint32_t(v2 >> 32)));
}
}
if (n & 1u) {
AccumOne(record, dirty, valBase, maskBase, bMaskBase, nextRC[pairs << 1], nextVal[pairs << 1]);
}
}
pipe_barrier(PIPE_V);
}
__aicore__ __attribute__((noinline)) bool ReceiveAAndAccumulateAndWrite(GM_ADDR flatAKeys, GM_ADDR flatAVals,
GM_ADDR ic, GM_ADDR vc, uint32_t planeA) {
const uint32_t core = GetBlockIdx();
const uint32_t first = OwnerBegin(core);
const uint32_t end = OwnerBegin(core + 1u);
const uint32_t owned = (first < logicalRows) ? (((end < logicalRows) ? end : logicalRows) - first) : 0u;
const uint32_t elements = owned * 512u;
auto aRC = UbPtr<int32_t>(0);
auto aCol = UbPtr<int32_t>(CAP);
auto aPack = UbPtr<int32_t>(2u * CAP);
auto aVal = UbPtr<float>(3u * CAP);
uint32_t strideA = Tile;
bool hoistedIdx = false;
if constexpr (HoistOpt) {
uint32_t s = (planeA < Tile) ? ((planeA + 63u) & ~63u) : Tile;
if (s < 4u * CAP) s = 4u * CAP;
uint32_t lim = (KGroup && Groups >= 5u) ? KOrdHoistOff : KeptValues;
if (4096u + 3u * s + 960u <= lim) {
strideA = s;
hoistedIdx = (elements > 0u) && !invalidSelection && (!KGroup || Groups >= 5u);
}
}
auto values = UbPtr<int32_t>(4096u + strideA + 64u);
auto ck = UbPtr<float>(4096u + 2u * strideA + 64u);
auto cv = UbPtr<int32_t>(4096u);
bool bad = invalidSelection;
uint32_t na = 0;
const float loKey = float(int32_t(first * 512u));
const float hiKey = float(int32_t(end * 512u));
{
uint32_t hm = 0u;
if constexpr (HoistOpt) {
if constexpr (KGroup) hm = 2u;
else if (hoistedIdx) hm = 3u;
}
uint32_t count = FilterChunkStride(4096u, strideA, flatAKeys, flatAVals, 0u, planeA, loKey, hiKey, hm, hoistedIdx ? elements : 0u);
if (count > CAP) { bad = true; na = CAP + 1u; }
else if (count) {
uint8_t rc64 = uint8_t((count + 63u) >> 6);
auto pCkI = values;
auto pTR = values + CAP;
auto pTC = values + 2u * CAP;
auto pTmp = values + 3u * CAP;
set_mask_norm();
set_vector_mask(0, ~0ull);
vconv_f322s32r(pCkI, ck, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)pTR, (__ubuf__ uint32_t *)pCkI, 9u, rc64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)pTC, (__ubuf__ uint32_t *)pTR, 9u, rc64, 1, 1, 8, 8);
vadds(pTR, pTR, -int32_t(first), rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(pTC, pCkI, pTC, rc64, 1, 1, 1, 8, 8, 8);
vshl((__ubuf__ uint32_t *)pTR, (__ubuf__ uint32_t *)pTR, 16u, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)pTmp, (__ubuf__ uint32_t *)pTC, 6u, rc64, 1, 1, 8, 8);
if constexpr (!KGroup) {
if constexpr (PacketStride == 256u) vshl((__ubuf__ uint32_t *)aPack, (__ubuf__ uint32_t *)pTC, 10u, rc64, 1, 1, 8, 8);
else if constexpr (PacketStride == 512u) vshl((__ubuf__ uint32_t *)aPack, (__ubuf__ uint32_t *)pTC, 11u, rc64, 1, 1, 8, 8);
else vmuls(aPack, pTC, int32_t(PacketStride * 4u), rc64, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vadd(aRC, pTR, pTmp, rc64, 1, 1, 1, 8, 8, 8);
if constexpr (KGroup) vadds(aCol, pTC, int32_t(0), rc64, 1, 1, 8, 8);
if constexpr (!KGroup) vadds((__ubuf__ int32_t *)aVal, cv, int32_t(0), rc64, 1, 1, 8, 8);
na = count;
}
}
pipe_barrier(PIPE_V);
constexpr int32_t packetsPerHalf = int32_t(PPH);
const uint32_t activeA = bad ? 0u : na;
uint32_t bEnds[48];
uint32_t nUniqK = activeA;
if constexpr (KGroup) {
nUniqK = activeA ? SortAndGroupA(activeA, core, bEnds) : 0u;
}
if constexpr (Fp16Pack) {
if (activeA) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_f322f16r((__ubuf__ __fp16 *)aCol, aVal, uint8_t((activeA + 63u) >> 6), 1, 1, 4, 8);
}
}
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
auto stageValues = UbPtr<float>(4096u);
auto stageMasks = UbPtr<int32_t>(StageMasks);
auto bBitmaps = UbPtr<int32_t>(BBitmaps);
auto batchBase = UbPtr<uint8_t>(PacketBatch);
auto compactMask = UbPtr<uint32_t>(CompactMask);
auto idxKeys = UbPtr<int32_t>(KeptValues);
auto keptValues = UbPtr<float>(KeptValues);
auto ff = UbPtr<uint64_t>(Ff);
auto flags = UbPtr<uint64_t>(Flags);
if (elements && !bad && !hoistedIdx) FastIota(idxKeys, elements);
if (owned) {
set_mask_norm();
if constexpr (Fp16Acc) {
set_vector_mask(~0ull, ~0ull);
vector_dup((__ubuf__ __fp16 *)stageValues, __fp16(0.0f), uint8_t(elements >> 7), 1, 1, 8, 0);
set_vector_mask(0, ~0ull);
vector_dup(stageMasks, int32_t(0), uint8_t(owned), 1, 1, 8, 0);
} else {
set_vector_mask(0, ~0ull);
vector_dup(stageValues, 0.0f, uint8_t(elements >> 6), 1, 1, 8, 0);
uint32_t smFull = owned >> 1;
if (smFull) vector_dup(stageMasks, int32_t(0), uint8_t(smFull), 1, 1, 8, 0);
if (owned & 1u) {
set_vector_mask(0, 0xffffffffull);
vector_dup(stageMasks + (smFull << 6), int32_t(0), 1, 1, 1, 8, 0);
}
}
}
if constexpr (EarlyPad && CAP <= 512u) {
if (earlyBeg < earlyEnd) {
auto epIdx = UbPtr<int32_t>(2048u);
auto epVal = UbPtr<__fp16>(3072u);
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(epIdx, int32_t(-1), 16, 1, 1, 8, 0);
set_vector_mask(~0ull, ~0ull);
vector_dup(epVal, __fp16(0.0f), 4, 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
uint32_t sp = earlyEnd - earlyBeg;
uint32_t pb = (core == 0u) ? earlyBeg : ((earlyBeg + uint32_t(uint64_t(sp) * core / Tasks) + 15u) & ~15u);
uint32_t pe = (core + 1u == Tasks) ? earlyEnd : ((earlyBeg + uint32_t(uint64_t(sp) * (core + 1u) / Tasks) + 15u) & ~15u);
if (pb > earlyEnd) pb = earlyEnd;
if (pe > earlyEnd) pe = earlyEnd;
auto gOutE = (__gm__ int64_t *)ic;
auto gValE = (__gm__ __fp16 *)vc;
for (uint32_t p = pb; p < pe; ) {
uint32_t n = (pe - p < 512u) ? (pe - p) : 512u;
copy_ubuf_to_gm((__gm__ void *)(gOutE + p), (__ubuf__ void *)epIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gOutE + outputCapacity + p), (__ubuf__ void *)epIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gValE + p), (__ubuf__ void *)epVal, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)((__gm__ float *)vc + p), (__ubuf__ void *)epVal, 0, 1, uint16_t(n >> 3), 0, 0);
p += n;
}
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
}
}
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
CrossCoreWaitFlag<>(6);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
copy_gm_to_ubuf((__ubuf__ void *)bBitmaps,
(__gm__ void *)(ic + uint64_t(innerRows) * PacketStride * 4u),
0, 1, uint16_t(innerRows * 2u), 0, 0);
pipe_barrier(PIPE_V);
auto rcPtr = (__ubuf__ uint32_t *)aRC;
auto packPtr = (__ubuf__ uint32_t *)aPack;
auto srcBytes = (__gm__ uint8_t *)ic;
auto valBase = (__ubuf__ uint8_t *)stageValues;
auto maskBase = (__ubuf__ uint8_t *)stageMasks;
auto bMaskBase = (__ubuf__ uint8_t *)bBitmaps;
set_mask_norm();
if constexpr (Fp16Acc) set_vector_mask(~0ull, ~0ull);
else set_vector_mask(0, ~0ull);
int32_t u = 0, endU = int32_t(nUniqK);
uint32_t half = 0;
if (u >= endU) {
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
} else {
uint32_t pn = (endU - u > packetsPerHalf) ? uint32_t(packetsPerHalf) : uint32_t(endU - u);
LoadPacketsPre(batchBase, srcBytes, packPtr, 0, pn);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
int32_t prev = 0;
u += int32_t(pn);
uint32_t bi = 0, eStart = 0;
bool mustWait = false;
while (pn) {
uint32_t next = half ^ 1u;
uint32_t n = (u < endU) ? ((endU - u > packetsPerHalf) ? uint32_t(packetsPerHalf) : uint32_t(endU - u)) : 0u;
if (n) {
if (mustWait) {
if (next) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
else wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
}
LoadPacketsPre(batchBase + next * uint32_t(packetsPerHalf) * PackBytes, srcBytes, packPtr, u, n);
if (next) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
if (half) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
uint32_t aStart, aCnt;
if constexpr (KGroup) {
uint32_t eEnd = bEnds[bi++];
aStart = eStart; aCnt = eEnd - eStart; eStart = eEnd;
} else {
aStart = uint32_t(prev); aCnt = pn;
}
AccumPre(batchBase + half * uint32_t(packetsPerHalf) * PackBytes, valBase, maskBase, bMaskBase, rcPtr, Fp16Pack ? ((__ubuf__ float *)aCol) : aVal, int32_t(aStart), aCnt);
if (n) {
if (half) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
else set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
mustWait = true;
}
prev = u; pn = n; u += int32_t(n); half = next;
}
if (mustWait) {
if (half) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
else wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
}
}
pipe_barrier(PIPE_V);
auto keptKeys = UbPtr<int32_t>(PacketBatch + Cells + 64u);
uint32_t local = 0;
if (elements && !bad) {
copy_ubuf_to_ubuf((__ubuf__ void *)compactMask, (__ubuf__ void *)stageMasks, 0, uint16_t(owned), 2, Fp16Acc ? 6 : 2, 0);
pipe_barrier(PIPE_V);
GatherMaskU32(keptKeys, idxKeys, compactMask, elements);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
local = uint32_t(GetGatherMaskRemainCount());
if (local) {
if constexpr (Fp16Acc) GatherMaskU16(UbPtr<__fp16>(KeptValues), stageValues, compactMask, elements);
else GatherMaskU32(keptValues, stageValues, compactMask, elements);
}
}
constexpr uint32_t flagElems = IsFp16 ? (Tasks * 16u) : (Tasks * 8u);
auto gflags = (__gm__ int32_t *)(vc + uint64_t(outputCapacity - flagElems) * (IsFp16 ? 2u : 4u));
ff[0] = uint64_t(local) | (uint64_t(na) << 20) | (uint64_t(selectedB) << 36) | (uint64_t(bad ? 1u : 0u) << 52);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm((__gm__ void *)(gflags + core * 8u), (__ubuf__ void *)ff, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(7);
constexpr uint32_t halfCol = Cells / 2u;
uint32_t halfLo = (local < halfCol) ? local : halfCol;
uint32_t halfHi = local - halfLo;
auto ciRow = UbPtr<int64_t>(2u * Cells + 64u);
auto ciCol0 = UbPtr<int64_t>(0);
auto ciCol1 = UbPtr<int64_t>(4u * Cells + 128u);
if constexpr (EarlyPad && CAP <= 512u) { if (earlyBeg < earlyEnd) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); }
if (local) {
pipe_barrier(PIPE_V);
auto row32 = UbPtr<int32_t>(0);
auto col32 = UbPtr<int32_t>(Cells + 64u);
uint8_t rl64 = uint8_t((local + 63u) >> 6);
set_mask_norm();
set_vector_mask(0, ~0ull);
vshr((__ubuf__ uint32_t *)row32, (__ubuf__ uint32_t *)keptKeys, 9u, rl64, 1, 1, 8, 8, false);
vshl((__ubuf__ uint32_t *)col32, (__ubuf__ uint32_t *)keptKeys, 23u, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(row32, row32, int32_t(first), rl64, 1, 1, 8, 8);
vshr((__ubuf__ uint32_t *)col32, (__ubuf__ uint32_t *)col32, 23u, rl64, 1, 1, 8, 8, false);
if constexpr (IsFp16 && !Fp16Acc) {
static_assert(4u * Cells + 128u + Cells + ((Cells + 15u) & ~15u) / 2u <= KeptValues, "keptValuesH overlap");
vconv_f322f16r(UbPtr<__fp16>(KeptValues - ((Cells + 15u) & ~15u) / 2u), (__ubuf__ float *)keptValues, rl64, 1, 1, 4, 8);
}
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull);
vconv_s322s64(ciRow, row32, uint8_t((local + 31u) >> 5), 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_s322s64(ciCol0, col32, uint8_t((halfLo + 31u) >> 5), 1, 1, 8, 4);
if (halfHi) vconv_s322s64(ciCol1, col32 + halfLo, uint8_t((halfHi + 31u) >> 5), 1, 1, 8, 4);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
auto padIdx = UbPtr<int32_t>(Cells);
auto padVal = UbPtr<float>(Cells + 4096u);
if constexpr (HoistOpt) {
pipe_barrier(PIPE_V);
set_mask_norm();
set_vector_mask(0, ~0ull);
vector_dup(padIdx, int32_t(-1), 64, 1, 1, 8, 0);
vector_dup(padVal, 0.0f, 32, 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}
CrossCoreWaitFlag<>(7);
copy_gm_to_ubuf((__ubuf__ void *)flags, (__gm__ void *)gflags, 0, 1, uint16_t(Tasks), 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
CrossCoreSetFlag<0, PIPE_MTE2>(3);
uint64_t packedPrefix = 0;
for (uint32_t c = 0; c < core; ++c) packedPrefix += flags[c * 4u];
uint64_t packedTotal = packedPrefix;
for (uint32_t c = core; c < Tasks; ++c) packedTotal += flags[c * 4u];
const uint32_t total = uint32_t(packedTotal & 0xfffffull);
const uint32_t offset = uint32_t(packedPrefix & 0xfffffull);
const uint32_t ca = uint32_t((packedTotal >> 20) & 0xffffull);
const uint32_t cb = uint32_t((packedTotal >> 36) & 0xffffull);
const bool anyBad = (packedTotal >> 52) != 0ull || ca != entriesA || cb != entriesB;
const bool statusInOut = (total > outputCapacity - flagElems);
if (anyBad) {
CrossCoreWaitFlag<>(3);
if (local) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
if constexpr (HoistOpt) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return false;
}
auto gout = (__gm__ int64_t *)ic;
auto gvalues = (__gm__ float *)vc;
auto gvaluesH = (__gm__ __fp16 *)vc;
if (local) {
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + offset), (__ubuf__ void *)ciRow, 0, 1, local * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + outputCapacity + offset), (__ubuf__ void *)ciCol0, 0, 1, halfLo * 8u, 0, 0, 0, 0);
if (halfHi) copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + outputCapacity + offset + halfLo), (__ubuf__ void *)ciCol1, 0, 1, halfHi * 8u, 0, 0, 0, 0);
if (statusInOut) CrossCoreWaitFlag<>(3);
if constexpr (IsFp16) {
copy_ubuf_to_gm_align_b16((__gm__ void *)(gvaluesH + offset), (__ubuf__ void *)UbPtr<__fp16>(Fp16Acc ? KeptValues : (KeptValues - ((Cells + 15u) & ~15u) / 2u)), 0, 1, local * 2u, 0, 0, 0, 0);
} else {
copy_ubuf_to_gm_align_b32((__gm__ void *)(gvalues + offset), (__ubuf__ void *)keptValues, 0, 1, local * 4u, 0, 0, 0, 0);
}
} else if (statusInOut) {
CrossCoreWaitFlag<>(3);
}
constexpr uint32_t pAlign = IsFp16 ? 15u : 7u;
if constexpr (HoistOpt) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
if constexpr (!HoistOpt) {
pipe_barrier(PIPE_V); set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(padIdx, int32_t(-1), 64, 1, 1, 8, 0);
vector_dup(padVal, 0.0f, 32, 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
if constexpr (EarlyPad && CAP <= 512u) {
if (earlyBeg < earlyEnd && total < earlyEnd) {
if (total < earlyBeg) DoPadRange(total, earlyBeg, core, outputCapacity, padIdx, padVal, gout, gvalues, gvaluesH);
if (!statusInOut) CrossCoreWaitFlag<>(3);
DoPadRange(earlyEnd, outputCapacity, core, outputCapacity, padIdx, padVal, gout, gvalues, gvaluesH);
} else {
if (!statusInOut) CrossCoreWaitFlag<>(3);
DoPadRange(total, outputCapacity, core, outputCapacity, padIdx, padVal, gout, gvalues, gvaluesH);
}
} else {
if (!statusInOut) CrossCoreWaitFlag<>(3);
DoPadRange(total, outputCapacity, core, outputCapacity, padIdx, padVal, gout, gvalues, gvaluesH);
}
set_mask_norm();
set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return true;
}
__aicore__ static inline void DoPadRange(uint32_t rBeg, uint32_t rEnd, uint32_t core, uint32_t cap,
__ubuf__ int32_t *padIdx, __ubuf__ float *padVal, __gm__ int64_t *gout, __gm__ float *gvalues, __gm__ __fp16 *gvaluesH) {
if (rBeg >= rEnd) return;
constexpr uint32_t pAlign = IsFp16 ? 15u : 7u;
uint32_t sp = rEnd - rBeg;
uint32_t begin = rBeg + uint32_t(uint64_t(core) * sp / Tasks);
uint32_t endPos = rBeg + uint32_t(uint64_t(core + 1u) * sp / Tasks);
if (core != 0u) begin = (begin + pAlign) & ~pAlign;
endPos = (core + 1u == Tasks) ? rEnd : ((endPos + pAlign) & ~pAlign);
if (begin > rEnd) begin = rEnd;
if (endPos > rEnd) endPos = rEnd;
uint32_t pos = begin;
uint32_t remLead = ((pAlign + 1u) - (pos & pAlign)) & pAlign;
if (remLead && pos < endPos) {
uint32_t n = (endPos - pos < remLead) ? (endPos - pos) : remLead;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + cap + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm_align_b16((__gm__ void *)(gvaluesH + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gvalues + pos), (__ubuf__ void *)padVal, 0, 1, n * 4u, 0, 0, 0, 0);
pos += n;
}
uint32_t alignedEnd = pos + ((endPos - pos) & ~pAlign);
while (pos < alignedEnd) {
uint32_t n = (alignedEnd - pos < 2048u) ? (alignedEnd - pos) : 2048u;
copy_ubuf_to_gm((__gm__ void *)(gout + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gout + cap + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvaluesH + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvalues + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 3), 0, 0);
pos += n;
}
if (pos < endPos) {
uint32_t n = endPos - pos;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gout + cap + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm_align_b16((__gm__ void *)(gvaluesH + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gvalues + pos), (__ubuf__ void *)padVal, 0, 1, n * 4u, 0, 0, 0, 0);
}
}
public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR ic, GM_ADDR vc, const __gm__ SpspmmTilingData &t) {
ICachePreLoad(KGroup ? 7 : 6);
if (t.m > 500 || t.k > 500 || t.n > 512 || t.e1 < Tasks || t.e2 < Tasks || t.u < (IsFp16 ? Tasks * 16u : Tasks * 8u) || (((t.e1 | t.e2) & 7u) != 0u || (IsFp16 && (t.u & 15u) != 0u))) return false;
if ((t.e1 + Tasks - 1u) / Tasks > 1024 || (t.e2 + Tasks - 1u) / Tasks > 1024) return false;
logicalRows = uint32_t(t.m);
innerRows = uint32_t(t.k);
entriesA = uint32_t(t.e1);
entriesB = uint32_t(t.e2);
outputCapacity = uint32_t(t.u);
const uint32_t slotsB = GroupSlotsFor(entriesB);
const uint32_t slotsA = GroupSlotsFor(entriesA);
if (slotsB > SlotBufW || slotsA > SlotBufW) return false;
const uint32_t planeB = Tasks * slotsB;
const uint32_t planeA = Tasks * slotsA;
if (((planeB | planeA) & 63u) != 0u || planeB > Tile || planeA > Tile) return false;
const uint32_t wordsB = UseHalfFlat ? (Groups * (planeB + (planeB >> 1))) : (2u * Groups * planeB);
const uint32_t wordsA = UseHalfFlat ? (Groups * (planeA + (planeA >> 1))) : (2u * Groups * planeA);
const uint64_t packetWords = uint64_t(innerRows) * (PacketStride + MaskWordsPerRow);
if (uint64_t(outputCapacity) * 4u < packetWords + uint64_t(wordsB) + uint64_t(wordsA)) return false;
earlyBeg = uint32_t(((packetWords + 1u) / 2u + 15u) & ~15u);
uint32_t flatElemOff = uint32_t((uint64_t(outputCapacity) * 4u - wordsB - wordsA) / 2u);
uint32_t flatColStart = (flatElemOff > outputCapacity) ? (flatElemOff - outputCapacity) : 0u;
uint32_t safeValTop = (outputCapacity - (IsFp16 ? Tasks * 16u : Tasks * 8u)) & ~15u;
earlyEnd = ((flatColStart < safeValTop ? flatColStart : safeValTop)) & ~15u;
GM_ADDR flatB = ic + (uint64_t(outputCapacity) * 4u - wordsB - wordsA) * 4u;
GM_ADDR flatA = ic + (uint64_t(outputCapacity) * 4u - wordsA) * 4u;
RouteBAndA(ib, vb, flatB, slotsB, ia, va, flatA, slotsA);
const uint32_t group = OwnerGroup(GetBlockIdx());
const uint64_t baseB = uint64_t(group) * (UseHalfFlat ? (planeB + (planeB >> 1)) : (2u * planeB)) * 4u;
const uint64_t baseA = uint64_t(group) * (UseHalfFlat ? (planeA + (planeA >> 1)) : (2u * planeA)) * 4u;
CrossCoreWaitFlag<>(4);
ReceiveAndPackB(flatB + baseB, flatB + baseB + uint64_t(planeB) * 4u, ic, planeB);
CrossCoreWaitFlag<>(5);
return ReceiveAAndAccumulateAndWrite(flatA + baseA, flatA + baseA + uint64_t(planeA) * 4u, ic, vc, planeA);
}
};
template<uint32_t CAP=1024, uint32_t Tasks=40>
using FastCompactGroupedSpGEMM = FastRawSpGEMM<CAP, Tasks, CAP, true, 640, (Tasks == 36u), 20, (Tasks == 36u ? 6u : 4u)>;
template<uint32_t CAP=1024, uint32_t Tasks=40, uint32_t BCap=CAP>
using FastGroupedBitmapSpGEMM = FastRawSpGEMM<CAP, Tasks, BCap, false, 640, (Tasks == 36u), 20, (Tasks == 36u ? 6u : 4u)>;

// Preserves the EXACT winning algorithm (selective off8 Gather + NBkt=2 for W=32 / NBkt=1 for W=16 + preLim=2),
// while adding:
//   1. Raw UB pointers & fixed EVENT_IDs (no TPipe/TBuf/AllocEventID/LocalTensor/GlobalTensor overhead)
//   2. Hoisted above AscendC::InitSocState()
//   3. Direct FLOAT keys end-to-end (eliminates aRow f32->s32->f32 and inCol16->s32->f32 roundtrips)
//   4. 32-aligned Sort tile + tail-only -1e9f padding (not 128-aligned + full dup)
//   5. Optional uint16_t maskTable for Width==16 (eliminates GatherMask(selector, maskBySource, 1) + barrier)
//   6. Early popcount(endMask) -> uint64_t packed status + CrossCoreSetFlag(4) BEFORE vsel/anyD2/GatherMask/s32->s64!
//   8. Full 192 KiB UB -> larger padChunk (3072/3840 for W=32, 5120/6144 for W=16)
template<uint32_t Width, uint32_t CAP = 768, uint32_t Tasks = 20, bool IsFp16 = false,
         bool HalfBv = false, bool ForceHalfBc = false, bool Mask16 = (Width == 16u),
         bool PrePadAll = false, bool RotB = false, bool RotACol = false, bool FastAV = false,
         uint32_t PreLimArg = 2u, bool FastBRun = false, bool SkipSecondCount = false, bool FlatF = false>
class FastShortRowRaw {
static constexpr uint32_t MaxRowsPerCore = (500u + Tasks - 1u) / Tasks;
static constexpr uint32_t ShortRows = 512u;
static constexpr uint32_t ShortCells = MaxRowsPerCore * 512u;
static constexpr uint32_t ContributionLimit = (Width == 32u && Tasks <= 24u) ? 3264u : 2048u;
static constexpr uint32_t TileB = 5120u;
static constexpr uint32_t MaxAOneShot = 8000u;
static constexpr bool UseInt16Col = (Width > 16u) || ForceHalfBc;
static constexpr bool UseHalfBv = IsFp16 && HalfBv;
static constexpr bool UseMask16 = (Width == 16u) && Mask16;
static constexpr uint32_t OwnerCapB = (Width == 16u) ? 160u : 352u;
static constexpr uint32_t TotalSlotsB = Tasks * OwnerCapB;
static constexpr uint32_t BcWords = UseInt16Col ? (TotalSlotsB / 2u) : TotalSlotsB;
static constexpr uint32_t BvWords = UseHalfBv ? (TotalSlotsB / 2u) : TotalSlotsB;
static constexpr uint32_t MaskWords = UseMask16 ? (ShortRows / 2u) : ShortRows;
static constexpr uint32_t TableWords = BcWords + BvWords + ShortRows + MaskWords;
static constexpr uint32_t UbBaseW = 128u; // 512 B
static constexpr uint32_t TotalUbW = (196608u / 4u) - UbBaseW; // 49024 words

static_assert(3u * CAP + TableWords <= 12736u, "TableWords overlaps keysBase");
static_assert(Width == 16u || Width == 32u, "Width 16 or 32");

uint32_t logicalRows, innerRows, entriesA, entriesB, outputCapacity;
uint32_t selectedB;
bool invalidSelection;

template<typename T>
__aicore__ static inline __ubuf__ T *UbW(uint32_t wordOff) {
return reinterpret_cast<__ubuf__ T *>(uintptr_t((UbBaseW + wordOff) * 4u));
}
__aicore__ static inline uint32_t FastCtz64(uint64_t x) { return 63u - uint32_t(clz(x & (uint64_t(0) - x))); }
__aicore__ static inline uint32_t OwnerBeginB(uint32_t core) { return (core * 500u) / Tasks; }

__aicore__ static inline void ConvS64ToS32(__ubuf__ int32_t *dst, __ubuf__ int64_t *src, uint32_t n) {
uint32_t off = 0u;
set_mask_norm(); set_vector_mask(0, 0xffffffffull);
while (off < n) {
uint32_t rem = n - off;
uint32_t chunk = (rem > 8128u) ? 8128u : rem;
vconv_s642s32(dst + off, src + off, uint8_t((chunk + 31u) >> 5), 1, 1, 4, 8);
off += chunk;
}
set_vector_mask(0, ~0ull);
}
__aicore__ static inline void BuildIota(__ubuf__ int32_t *dp, uint32_t n) {
for (uint32_t i = 0u; i < 8u; ++i) dp[i] = int32_t(i);
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_mask_norm();
set_vector_mask(0, 0xffull);       vadds(dp + 8,  dp, int32_t(8),  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffull);     vadds(dp + 16, dp, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull); vadds(dp + 32, dp, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
#pragma clang loop unroll(disable)
for (uint32_t s = 64u; s < n; s <<= 1) {
uint32_t c = (n - s < s) ? (n - s) : s;
vadds(dp + s, dp, int32_t(s), uint8_t((c + 63u) >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
__aicore__ static inline void GatherMaskU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *m, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vreducev2((__ubuf__ uint32_t *)dst, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)m, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherMaskU16(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *m, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vreducev2((__ubuf__ uint16_t *)dst, (__ubuf__ uint16_t *)src, (__ubuf__ uint16_t *)m, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ uint32_t *off, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vgather((__ubuf__ uint32_t *)dst, off, uint32_t(uintptr_t(src)), 8, 1);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherU16(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ uint32_t *off, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vgather((__ubuf__ uint16_t *)dst, off, uint32_t(uintptr_t(src)), 8, 1);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void RawSelectF32(__ubuf__ float *dst, __ubuf__ uint8_t *selMask,
__ubuf__ float *src0, __ubuf__ float *src1, __ubuf__ uint32_t *tmpAddr, uint32_t count) {
set_mask_count();
set_vector_mask(0, 8u);
vector_dup(tmpAddr, uint32_t(uintptr_t(selMask)), 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_cmpmask(tmpAddr);
pipe_barrier(PIPE_V);
set_vector_mask(0, count);
vsel(dst, src0, src1, 1, 1, 1, 1, 8, 8, 8, SELMODE::VSEL_TENSOR_TENSOR_MODE);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void Mrg4(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1,
__ubuf__ float *s2, __ubuf__ float *s3, uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t validBit, uint8_t rep) {
__ubuf__ float *arr[4] = {s0, s1, s2, s3};
uint64_t src1 = uint64_t(l0) | (uint64_t(l1) << 16) | (uint64_t(l2) << 32) | (uint64_t(l3) << 48);
uint64_t cfg = uint64_t(rep) | (uint64_t(validBit & 0xFu) << 8);
vmrgsort4(dst, arr, src1, cfg);
}
__aicore__ static inline bool FastSortFloat(__ubuf__ float *sorted, __ubuf__ float *tmp,
__ubuf__ float *keys, __ubuf__ uint32_t *payload, uint32_t rep) {
vbitsort(tmp, keys, payload, uint8_t(rep));
if (rep <= 1u) return false;
pipe_barrier(PIPE_V);
const uint32_t tile = rep << 5;
const uint32_t full1 = rep >> 2, rem1 = rep & 3u;
if (full1) Mrg4(sorted, tmp, tmp + 64, tmp + 128, tmp + 192, 32, 32, 32, 32, 0xFu, uint8_t(full1));
if (rem1 > 1u) {
uint32_t off = full1 << 8;
Mrg4(sorted + off, tmp + off, tmp + off + 64u, tmp + off + (rem1 > 2u ? 128u : 0u), tmp + off,
     32, 32, 32, 32, uint16_t((1u << rem1) - 1u), 1);
} else if (rem1 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(sorted + (full1 << 8)), (__ubuf__ void *)(tmp + (full1 << 8)), 0, 1, 8, 0, 0);
}
const uint32_t n1 = (rep + 3u) >> 2;
if (n1 <= 1u) return true;
pipe_barrier(PIPE_V);
const uint16_t last1 = uint16_t(tile - (n1 - 1u) * 128u);
const uint32_t full2 = (last1 == 128u) ? (n1 >> 2) : ((n1 - 1u) >> 2);
const uint32_t rem2 = n1 - (full2 << 2);
if (full2) Mrg4(tmp, sorted, sorted + 256, sorted + 512, sorted + 768, 128, 128, 128, 128, 0xFu, uint8_t(full2));
if (rem2 > 1u) {
uint32_t off = full2 << 10;
uint16_t ls[4] = {128, 128, 128, 128};
ls[rem2 - 1u] = last1;
Mrg4(tmp + off, sorted + off, sorted + off + 256u,
     sorted + off + (rem2 > 2u ? 512u : 0u), sorted + off + (rem2 > 3u ? 768u : 0u),
     ls[0], ls[1], ls[2], ls[3], uint16_t((1u << rem2) - 1u), 1);
} else if (rem2 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(tmp + (full2 << 10)), (__ubuf__ void *)(sorted + (full2 << 10)), 0, 1, uint16_t(last1 >> 2), 0, 0);
}
const uint32_t n2 = (n1 + 3u) >> 2;
if (n2 <= 1u) return false;
pipe_barrier(PIPE_V);
const uint16_t last2 = uint16_t(tile - (n2 - 1u) * 512u);
uint16_t ls[4] = {512, 512, 512, 512};
ls[n2 - 1u] = last2;
Mrg4(sorted, tmp, tmp + 1024u, tmp + (n2 > 2u ? 2048u : 0u), tmp + (n2 > 3u ? 3072u : 0u),
     ls[0], ls[1], ls[2], ls[3], uint16_t((1u << n2) - 1u), 1);
return true;
}
__aicore__ static inline void ExtractKV(__ubuf__ float *keyOut, __ubuf__ uint32_t *valOut, __ubuf__ float *src, uint32_t rep32) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vreducev2((__ubuf__ uint32_t *)keyOut, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)src, uint8_t(rep32), 1, 1, 8, 0);
vreducev2(valOut, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)src, uint8_t(rep32), 1, 2, 8, 0);
}
__aicore__ static inline void PadTailF32(__ubuf__ float *buf, uint32_t cnt, uint32_t tile, float val) {
set_mask_norm();
if (cnt >= tile) { set_vector_mask(0, ~0ull); return; }
uint32_t b64 = cnt & ~63u;
uint32_t lo = cnt & 63u;
uint32_t end64 = b64 + 64u;
if (tile <= end64) {
uint32_t n = tile - cnt;
uint64_t msk = (n == 64u) ? ~0ull : (((1ull << n) - 1ull) << lo);
set_vector_mask(0, msk);
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
} else {
set_vector_mask(0, (~0ull) << lo);
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
uint32_t rem = tile - end64;
set_vector_mask(0, (rem == 64u) ? ~0ull : ((1ull << rem) - 1ull));
vector_dup(buf + end64, val, 1, 1, 1, 8, 0);
}
set_vector_mask(0, ~0ull);
}
__aicore__ static inline void RotCopyBlks(__ubuf__ void *dst, __gm__ void *src, uint32_t blks, uint32_t core) {
uint32_t raw = (core * blks) / Tasks;
uint32_t split = (blks >= 64u) ? (raw & ~15u) : raw;
auto d = (__ubuf__ uint8_t *)dst; auto s = (__gm__ uint8_t *)src;
if (split > 0u && split < blks) {
copy_gm_to_ubuf((__ubuf__ void *)(d + split * 32u), (__gm__ void *)(s + split * 32u), 0, 1, uint16_t(blks - split), 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)d, (__gm__ void *)s, 0, 1, uint16_t(split), 0, 0);
} else {
copy_gm_to_ubuf((__ubuf__ void *)d, (__gm__ void *)s, 0, 1, uint16_t(blks), 0, 0);
}
}
__aicore__ static inline void GM2UB_Val(__ubuf__ void *dst, GM_ADDR src, uint32_t n) {
if constexpr (IsFp16) {
if ((n & 15u) == 0u) copy_gm_to_ubuf(dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_gm_to_ubuf_align_b16(dst, (__gm__ void *)src, 0, 1, n * 2u, 0, 0, 0, 0);
} else {
copy_gm_to_ubuf(dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 3), 0, 0);
}
}
__aicore__ static inline void VecCmpGeLtAnd(__ubuf__ uint8_t *bits, __ubuf__ uint8_t *high, __ubuf__ float *keys, float lo, float hi, uint32_t rounded) {
const uint8_t rep64 = uint8_t(rounded >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpvs_ge(bits, keys, lo, rep64, 1, 1, 8, 8);
vcmpvs_lt(high, keys, hi, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vand((__ubuf__ uint16_t *)bits, (__ubuf__ uint16_t *)bits, (__ubuf__ uint16_t *)high, uint8_t((rounded + 2047u) >> 11), 1, 1, 1, 8, 8, 8);
}

__attribute__((aligned(128)))
__aicore__ __attribute__((noinline)) bool RunSinglePipe(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb, GM_ADDR ic, GM_ADDR vc) {
ICachePreLoad(7);
const uint32_t core = GetBlockIdx();
const uint32_t first = OwnerBeginB(core);
const uint32_t end = OwnerBeginB(core + 1u);
const uint32_t owned = first < innerRows ? ((end < innerRows ? end : innerRows) - first) : 0u;
auto gTbl = (__gm__ int32_t *)ic;

// ===== Stage 1: Load B, filter, prefetch A, sort B, write sparse table =====
{
auto rawRows = UbW<int64_t>(0);
auto vals = UbW<int32_t>(10000);
auto valsH = UbW<__fp16>(15120);
auto ordPersist = UbW<int32_t>(19264);
auto rawCols = UbW<int64_t>(27264);
auto rows = UbW<int32_t>(37264);
auto bits = UbW<uint8_t>(42264);
auto high = UbW<uint8_t>(42520);
auto gib = (__gm__ int64_t *)ib;
const uint32_t n = entriesB, rounded = (n + 63u) & ~63u;
if constexpr (RotB) RotCopyBlks(rawRows, gib, n >> 2, core);
else copy_gm_to_ubuf((__ubuf__ void *)rawRows, (__gm__ void *)gib, 0, 1, uint16_t(n >> 2), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if constexpr (RotB) RotCopyBlks(rawCols, gib + n, n >> 2, core);
else copy_gm_to_ubuf((__ubuf__ void *)rawCols, (__gm__ void *)(gib + n), 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) GM2UB_Val(valsH, vb, n);
else GM2UB_Val(vals, vb, n);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

auto outCols = UbW<int32_t>(43776);
auto outVals = UbW<int32_t>(44160);
auto outBases = UbW<int32_t>(44544);
auto outMasks = UbW<int32_t>(44576);
auto outMasks16 = UbW<uint16_t>(44576);
BuildIota(ordPersist, (Width == 16u) ? 2048u : 6400u);
if constexpr (UseMask16) {
for (uint32_t r = 0; r < owned; ++r) { outBases[r] = 0; outMasks16[r] = 0u; }
} else {
for (uint32_t r = 0; r < owned; ++r) { outBases[r] = 0; outMasks[r] = 0; }
}

wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
ConvS64ToS32(rows, rawRows, n);
pipe_barrier(PIPE_V);
auto rowKeys = UbW<float>(0);
auto idxB = UbW<uint32_t>(5000);
vconv_s322f32(rowKeys, rows, uint8_t(rounded >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
VecCmpGeLtAnd(bits, high, rowKeys, float(int32_t(first)), float(int32_t(end)), rounded);
pipe_barrier(PIPE_V);
GatherMaskU32(idxB, ordPersist, bits, n);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t nb = uint32_t(GetGatherMaskRemainCount());
bool bad = (nb > OwnerCapB);
auto pkCol = UbW<int32_t>(5384);
auto pkVal = UbW<int32_t>(5768);
auto bKeyF = UbW<float>(6152);
const uint32_t tileB = (nb + 31u) & ~31u;
const uint32_t rndB = (nb + 63u) & ~63u;
if (!bad && nb) {
auto off4 = UbW<uint32_t>(6536);
auto off8 = UbW<uint32_t>(6920);
const uint8_t rb64 = uint8_t(rndB >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(off4, idxB, 2u, rb64, 1, 1, 8, 8);
vshl(off8, idxB, 3u, rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherU32(bKeyF, rowKeys, off4, nb);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
if constexpr (UseHalfBv) {
GatherMaskU16(pkVal, valsH, bits, n);
} else if constexpr (IsFp16) {
GatherMaskU16(vals, valsH, bits, n);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_f162f32((__ubuf__ float *)pkVal, (__ubuf__ __fp16 *)vals, rb64, 1, 1, 8, 4);
} else {
GatherU32(pkVal, vals, off4, nb);
}
GatherU32(pkCol, rawCols, off8, nb);
} else {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

// Prefetch A rows + A vals overlapped with Sort(B) + gTbl write!
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if constexpr (Width == 16u || IsFp16) RotCopyBlks(UbW<int64_t>(27264), ia, entriesA >> 2, core);
else copy_gm_to_ubuf((__ubuf__ void *)UbW<int64_t>(27264), (__gm__ void *)ia, 0, 1, uint16_t(entriesA >> 2), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); // evM2V_ar
GM2UB_Val(UbW<int32_t>(11264), va, entriesA);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); // evM2V_av

if (!bad && nb) {
auto bOrd = UbW<uint32_t>(0);
auto bSorted = UbW<float>(384);
auto bTmp = UbW<float>(1152);
auto bDupIdx = UbW<int32_t>(1920);
auto bPrevF = UbW<float>(2304);
auto bSortedRow = UbW<int32_t>(2688);
auto bDiff = UbW<uint8_t>(3072);
auto bTmpCol = UbW<int32_t>(3136);
const uint8_t rb64 = uint8_t(rndB >> 6);
pipe_barrier(PIPE_V);
PadTailF32(bKeyF, nb, tileB, -1.0f);
vadds(bDupIdx, ordPersist, int32_t(-1), rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(bDupIdx, bDupIdx, int32_t(0), rb64, 1, 1, 8, 8);
bool inS = FastSortFloat(bSorted, bTmp, bKeyF, (__ubuf__ uint32_t *)ordPersist, tileB >> 5);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl((__ubuf__ uint32_t *)bDupIdx, (__ubuf__ uint32_t *)bDupIdx, 2u, rb64, 1, 1, 8, 8);
ExtractKV(bKeyF, bOrd, inS ? bSorted : bTmp, tileB >> 5);
pipe_barrier(PIPE_V);
GatherU32(bPrevF, bKeyF, (__ubuf__ uint32_t *)bDupIdx, rndB);
set_mask_norm(); set_vector_mask(0, ~0ull);
if constexpr (UseHalfBv) {
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)bDupIdx, bOrd, 1u, rb64, 1, 1, 8, 8);
}
vshl(bOrd, bOrd, 2u, rb64, 1, 1, 8, 8);
vconv_f322s32r(bSortedRow, bKeyF, rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (FastBRun) {
set_vector_mask(0, 1ull);
vector_dup(bPrevF, -2.0f, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
vcmpv_ne(bDiff, bPrevF, bKeyF, rb64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(UbW<uint32_t>(3520), ordPersist, bDiff, nb);
GatherMaskU32(UbW<uint32_t>(3904), bSortedRow, bDiff, nb);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
} else {
vcmpv_ne(bDiff, bPrevF, bKeyF, rb64, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
if constexpr (UseInt16Col) GatherU32(bTmpCol, pkCol, bOrd, nb);
else GatherU32(outCols, pkCol, bOrd, nb);
if constexpr (UseHalfBv) GatherU16(outVals, pkVal, (__ubuf__ uint32_t *)bDupIdx, nb);
else GatherU32(outVals, pkVal, bOrd, nb);
if constexpr (UseInt16Col) {
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_s322f32(bSorted, bTmpCol, rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322f16((__ubuf__ __fp16 *)outCols, bSorted, rb64, 1, 1, 4, 8);
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
const uint32_t ownerBase = core * OwnerCapB;
const uint32_t copyN = (nb + 15u) & ~15u;
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
if constexpr (UseInt16Col) copy_ubuf_to_gm((__gm__ void *)(gTbl + ownerBase / 2u), (__ubuf__ void *)outCols, 0, 1, uint16_t(copyN >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gTbl + ownerBase), (__ubuf__ void *)outCols, 0, 1, uint16_t(copyN >> 3), 0, 0);
if constexpr (UseHalfBv) copy_ubuf_to_gm((__gm__ void *)(gTbl + BcWords + ownerBase / 2u), (__ubuf__ void *)outVals, 0, 1, uint16_t(copyN >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gTbl + BcWords + ownerBase), (__ubuf__ void *)outVals, 0, 1, uint16_t(copyN >> 3), 0, 0);

wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
if constexpr (FastBRun) {
auto runPos = UbW<uint32_t>(3520);
auto runRow = UbW<uint32_t>(3904);
const uint32_t nRuns = uint32_t(GetGatherMaskRemainCount());
runPos[nRuns] = nb;
const __ubuf__ uint64_t * __restrict__ rp64P = reinterpret_cast<const __ubuf__ uint64_t *>(runPos);
const __ubuf__ uint64_t * __restrict__ rr64P = reinterpret_cast<const __ubuf__ uint64_t *>(runRow);
uint32_t overW = 0u, k = 0u;
for (; k + 4u <= nRuns; k += 4u) {
const uint64_t pq0 = rp64P[k >> 1], pq1 = rp64P[(k >> 1) + 1u];
const uint64_t rq0 = rr64P[k >> 1], rq1 = rr64P[(k >> 1) + 1u];
const uint32_t p4 = runPos[k + 4u];
const uint32_t p0 = uint32_t(pq0), p1 = uint32_t(pq0 >> 32), p2 = uint32_t(pq1), p3 = uint32_t(pq1 >> 32);
const uint32_t r0 = uint32_t(rq0) - first, r1 = uint32_t(rq0 >> 32) - first, r2 = uint32_t(rq1) - first, r3 = uint32_t(rq1 >> 32) - first;
const uint32_t l0 = p1 - p0, l1 = p2 - p1, l2 = p3 - p2, l3 = p4 - p3;
overW |= uint32_t(l0 > Width) | uint32_t(l1 > Width) | uint32_t(l2 > Width) | uint32_t(l3 > Width);
outBases[r0] = int32_t((ownerBase + p0) << 2); outBases[r1] = int32_t((ownerBase + p1) << 2);
outBases[r2] = int32_t((ownerBase + p2) << 2); outBases[r3] = int32_t((ownerBase + p3) << 2);
if constexpr (UseMask16) {
outMasks16[r0] = uint16_t((1u << l0) - 1u); outMasks16[r1] = uint16_t((1u << l1) - 1u);
outMasks16[r2] = uint16_t((1u << l2) - 1u); outMasks16[r3] = uint16_t((1u << l3) - 1u);
} else {
outMasks[r0] = int32_t(l0 >= 32u ? 0xFFFFFFFFu : ((1u << l0) - 1u));
outMasks[r1] = int32_t(l1 >= 32u ? 0xFFFFFFFFu : ((1u << l1) - 1u));
outMasks[r2] = int32_t(l2 >= 32u ? 0xFFFFFFFFu : ((1u << l2) - 1u));
outMasks[r3] = int32_t(l3 >= 32u ? 0xFFFFFFFFu : ((1u << l3) - 1u));
}
}
for (; k < nRuns; ++k) {
const uint32_t p0 = runPos[k], p1 = runPos[k + 1u], r0 = runRow[k] - first, l0 = p1 - p0;
overW |= uint32_t(l0 > Width);
outBases[r0] = int32_t((ownerBase + p0) << 2);
if constexpr (UseMask16) outMasks16[r0] = uint16_t((1u << l0) - 1u);
else outMasks[r0] = int32_t(l0 >= 32u ? 0xFFFFFFFFu : ((1u << l0) - 1u));
}
if (overW) bad = true;
} else {
auto dbm = reinterpret_cast<__ubuf__ uint64_t *>(bDiff);
const uint32_t wordsB = rndB >> 6;
dbm[0] |= 1ull;
if (nb & 63u) dbm[wordsB - 1u] &= (1ull << (nb & 63u)) - 1ull;
uint32_t prevPos = 0u, prevRow = 0u;
bool hasPrev = false;
for (uint32_t w = 0u; w < wordsB; ++w) {
uint64_t dw = dbm[w];
while (dw) {
uint32_t pos = (w << 6) + FastCtz64(dw);
dw &= dw - 1ull;
if (hasPrev) {
uint32_t len = pos - prevPos;
if (len > Width) bad = true;
outBases[prevRow] = int32_t((ownerBase + prevPos) << 2);
if constexpr (UseMask16) outMasks16[prevRow] = uint16_t((1u << len) - 1u);
else outMasks[prevRow] = int32_t(len >= 32u ? 0xFFFFFFFFu : ((1u << len) - 1u));
}
prevPos = pos; prevRow = uint32_t(bSortedRow[pos]) - first; hasPrev = true;
}
}
if (hasPrev) {
uint32_t len = nb - prevPos;
if (len > Width) bad = true;
outBases[prevRow] = int32_t((ownerBase + prevPos) << 2);
if constexpr (UseMask16) outMasks16[prevRow] = uint16_t((1u << len) - 1u);
else outMasks[prevRow] = int32_t(len >= 32u ? 0xFFFFFFFFu : ((1u << len) - 1u));
}
}
}
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
if (owned) {
copy_ubuf_to_gm_align_b32((__gm__ void *)(gTbl + BcWords + BvWords + first), (__ubuf__ void *)outBases, 0, 1, owned * 4u, 0, 0, 0, 0);
if constexpr (UseMask16) {
auto gMask16 = reinterpret_cast<__gm__ uint16_t *>(gTbl + BcWords + BvWords + ShortRows);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gMask16 + first), (__ubuf__ void *)outMasks16, 0, 1, owned * 2u, 0, 0, 0, 0);
} else {
copy_ubuf_to_gm_align_b32((__gm__ void *)(gTbl + BcWords + BvWords + ShortRows + first), (__ubuf__ void *)outMasks, 0, 1, owned * 4u, 0, 0, 0, 0);
}
}
CrossCoreSetFlag<0, PIPE_MTE3>(5);
selectedB = nb;
invalidSelection = bad;
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); // evM3V_b
}

// ===== Stage 1.5: Filter A (keep aRowF as FLOAT!) =====
auto aRowF = UbW<float>(0);
auto aCol = UbW<int32_t>(CAP);
auto aVal = UbW<float>(2u * CAP);
constexpr uint32_t aBase = 3u * CAP;

auto rows = UbW<int32_t>(2304);
auto rowKeys = UbW<float>(2304);
auto idxA = UbW<uint32_t>(10304);
auto vals = UbW<int32_t>(11264);
auto ordP = UbW<int32_t>(19264);
auto rawRows = UbW<int64_t>(27264);
auto rawCols = UbW<int64_t>(27264);
auto bits = UbW<uint8_t>(43264);
auto high = UbW<uint8_t>(43520);
auto gia = (__gm__ int64_t *)ia;
const uint32_t nA = entriesA, roundedA = (nA + 63u) & ~63u;

wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); // evM2V_ar
ConvS64ToS32(rows, rawRows, nA);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if constexpr (Width == 16u || RotACol) RotCopyBlks(rawCols, gia + nA, nA >> 2, core);
else copy_gm_to_ubuf((__ubuf__ void *)rawCols, (__gm__ void *)(gia + nA), 0, 1, uint16_t(nA >> 2), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); // evM2V_c
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_s322f32(rowKeys, rows, uint8_t(roundedA >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (Width == 16u) {
if (nA > 2048u) {
vadds(ordP + 2048, ordP, int32_t(2048), 32, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (nA > 4096u) {
vadds(ordP + 4096, ordP, int32_t(4096), uint8_t(((nA - 4096u) + 63u) >> 6), 1, 1, 8, 8);
}
}
VecCmpGeLtAnd(bits, high, rowKeys, float(int32_t(first)), float(int32_t(end)), roundedA);
pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); // evM2V_av
GatherMaskU32(idxA, ordP, bits, nA);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t na = uint32_t(GetGatherMaskRemainCount());
bool unsafe = invalidSelection || (na > CAP);
if (!unsafe && na) {
const uint8_t ra64 = uint8_t((na + 63u) >> 6);
pipe_barrier(PIPE_V);
if constexpr (IsFp16 && FastAV) {
GatherMaskU16(aCol, vals, bits, nA);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 2u, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f162f32(aVal, (__ubuf__ __fp16 *)aCol, ra64, 1, 1, 8, 4);
GatherU32(aRowF, rowKeys, idxA, na);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 1u, ra64, 1, 1, 8, 8);
} else if constexpr (IsFp16) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 1u, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherU16(aCol, vals, idxA, na);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 1u, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f162f32(aVal, (__ubuf__ __fp16 *)aCol, ra64, 1, 1, 8, 4);
GatherU32(aRowF, rowKeys, idxA, na);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 1u, ra64, 1, 1, 8, 8);
} else {
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 2u, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherU32(aRowF, rowKeys, idxA, na);
GatherU32(aVal, vals, idxA, na);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(idxA, idxA, 1u, ra64, 1, 1, 8, 8);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); // evM2V_c
pipe_barrier(PIPE_V);
GatherU32(aCol, rawCols, idxA, na);
} else {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

// ===== Stage 2: Partition (NBkt=2 for W=32) & Load B table & Expand =====
constexpr uint32_t limit = ContributionLimit;
constexpr uint32_t sources = (Width == 16u) ? 480u : 200u;
constexpr uint32_t widthShift = (Width == 16u) ? 4u : 5u;
constexpr uint32_t keysBase = 12736u;
constexpr uint32_t prodsBase = keysBase + limit;
constexpr uint32_t expBase = 27264u;
auto keysF = UbW<float>(keysBase);
auto prods = UbW<float>(prodsBase);
auto bv = UbW<float>(aBase + BcWords);
auto baseTable = UbW<uint32_t>(aBase + BcWords + BvWords);
auto maskTable = UbW<int32_t>(aBase + BcWords + BvWords + ShortRows);
auto maskTable16 = UbW<uint16_t>(aBase + BcWords + BvWords + ShortRows);

constexpr uint32_t maskCapW = CAP + 8u;
auto ordinal = UbW<int32_t>(19264);
constexpr uint32_t selWords = (Width == 16u && !UseMask16) ? 256u : 0u;
auto maskBySource = UbW<int32_t>(expBase);
auto maskBySource16 = UbW<uint16_t>(expBase);
auto selector = UbW<uint32_t>(expBase + maskCapW);
auto compactOrdinal = UbW<int32_t>(expBase + maskCapW + selWords);
auto ref = UbW<uint32_t>(expBase + maskCapW + selWords + limit);
auto laneOffset = UbW<uint32_t>(expBase + maskCapW + selWords + 2u * limit);
auto coeff = UbW<float>(expBase + maskCapW + selWords + 3u * limit);
auto outputRowF = UbW<float>(expBase + maskCapW + selWords + 4u * limit);

const uint32_t activeA = unsafe ? 0u : na;
uint32_t qSt[2] = {0u, 0u}, qLn[2] = {0u, 0u}, paddedA = 0u, maxQ = 0u;
if constexpr (ContributionLimit > 2048u) {
if (activeA) {
constexpr uint32_t pCap = CAP + 16u;
auto tRow = UbW<float>(12736);
auto tCol = UbW<int32_t>(12736 + pCap);
auto tVal = UbW<float>(12736 + 2u * pCap);
auto qb0 = UbW<uint8_t>(12736 + 3u * pCap);
auto qb1 = UbW<uint8_t>(12736 + 3u * pCap + 64u);
const uint32_t rndA = (activeA + 63u) & ~63u;
const uint8_t ra64 = uint8_t(rndA >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(tCol, int32_t(0), uint8_t((pCap + 63u) >> 6), 1, 1, 8, 0);
vadds(aRowF, aRowF, -float(int32_t(first)), ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_lt(qb0, aRowF, float(int32_t(owned >> 1)), ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vnot((__ubuf__ uint16_t *)qb1, (__ubuf__ uint16_t *)qb0, 1, 1, 1, 8, 8);
if constexpr (SkipSecondCount) {
pipe_barrier(PIPE_V);
GatherMaskU32(tRow, aRowF, qb0, activeA);
GatherMaskU32(tCol, aCol, qb0, activeA);
GatherMaskU32(tVal, aVal, qb0, activeA);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t cnt0 = uint32_t(GetGatherMaskRemainCount());
const uint32_t cnt1 = activeA - cnt0;
const uint32_t off1 = (cnt0 + 7u) & ~7u;
qSt[0] = 0u; qLn[0] = cnt0; qSt[1] = off1; qLn[1] = cnt1;
maxQ = (cnt0 > cnt1) ? cnt0 : cnt1;
if (cnt1) {
GatherMaskU32(tRow + off1, aRowF, qb1, activeA);
GatherMaskU32(tCol + off1, aCol, qb1, activeA);
GatherMaskU32(tVal + off1, aVal, qb1, activeA);
}
paddedA = off1 + ((cnt1 + 7u) & ~7u);
} else {
uint32_t cur = 0u;
#pragma clang loop unroll(disable)
for (uint32_t h = 0u; h < 2u; ++h) {
auto mk = h ? qb1 : qb0;
pipe_barrier(PIPE_V);
GatherMaskU32(tRow + cur, aRowF, mk, activeA);
GatherMaskU32(tCol + cur, aCol, mk, activeA);
GatherMaskU32(tVal + cur, aVal, mk, activeA);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
uint32_t c = uint32_t(GetGatherMaskRemainCount());
qSt[h] = cur; qLn[h] = c;
if (c > maxQ) maxQ = c;
cur += (c + 7u) & ~7u;
}
paddedA = cur;
}
if (paddedA > CAP || maxQ > sources) {
unsafe = true; paddedA = 0u;
} else {
const uint8_t rp64 = uint8_t((paddedA + 63u) >> 6);
const uint16_t cpBlk = uint16_t(paddedA >> 3);
pipe_barrier(PIPE_V);
copy_ubuf_to_ubuf((__ubuf__ void *)aRowF, (__ubuf__ void *)tRow, 0, 1, cpBlk, 0, 0);
copy_ubuf_to_ubuf((__ubuf__ void *)aCol, (__ubuf__ void *)tCol, 0, 1, cpBlk, 0, 0);
copy_ubuf_to_ubuf((__ubuf__ void *)aVal, (__ubuf__ void *)tVal, 0, 1, cpBlk, 0, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(ref, (__ubuf__ uint32_t *)aCol, 2u, rp64, 1, 1, 8, 8);
vmuls(aRowF, aRowF, -512.0f, rp64, 1, 1, 8, 8);
}
}
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(maskBySource, int32_t(0), uint8_t((CAP + 63u) >> 6), 1, 1, 8, 0);
} else {
set_mask_norm(); set_vector_mask(0, ~0ull);
if (activeA > sources) vector_dup(keysF, -float(int32_t(ShortCells)), uint8_t(limit >> 6), 1, 1, 8, 0);
vector_dup(maskBySource, int32_t(0), uint8_t((CAP + 63u) >> 6), 1, 1, 8, 0);
if (activeA) {
const uint8_t ra64 = uint8_t((activeA + 63u) >> 6);
vshl(ref, (__ubuf__ uint32_t *)aCol, 2u, ra64, 1, 1, 8, 8);
if constexpr (UseMask16) vshl(laneOffset, (__ubuf__ uint32_t *)aCol, 1u, ra64, 1, 1, 8, 8);
vadds(aRowF, aRowF, -float(int32_t(first)), ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(aRowF, aRowF, -512.0f, ra64, 1, 1, 8, 8);
}
paddedA = activeA;
}

CrossCoreWaitFlag<>(5);
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); // evM3V_b
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
RotCopyBlks(UbW<int32_t>(aBase), gTbl, TableWords >> 3, core);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

if (paddedA) {
pipe_barrier(PIPE_V);
if constexpr (UseMask16) {
GatherU16(maskBySource16, maskTable16, laneOffset, paddedA);
} else {
GatherU32(maskBySource, maskTable, ref, paddedA);
}
GatherU32(aCol, baseTable, ref, paddedA);
pipe_barrier(PIPE_V);
}

uint32_t nprod = 0u, realProducts = 0u;
uint32_t qPOff[2] = {0u, 0u}, qPCnt[2] = {0u, 0u};
const uint32_t iters = (ContributionLimit > 2048u) ? (paddedA ? 2u : 0u) : ((paddedA + sources - 1u) / sources);
#pragma clang loop unroll(disable)
for (uint32_t it = 0u; it < iters; ++it) {
uint32_t i = (ContributionLimit > 2048u) ? qSt[it] : (it * sources);
uint32_t n = (ContributionLimit > 2048u) ? qLn[it] : ((paddedA - i < sources) ? (paddedA - i) : sources);
if constexpr (ContributionLimit > 2048u) { qPOff[it] = nprod; if (!n) continue; }
if constexpr (UseMask16) {
// i is always even (0 or 480), so maskBySource16 + i is 32-byte aligned (0 or 960 B)!
GatherMaskU32(compactOrdinal, ordinal, maskBySource16 + i, n * Width);
} else if constexpr (Width == 16u) {
uint32_t evenN = (n + 1u) & ~1u;
set_mask_count(); set_vector_mask(0, evenN * 2u);
vreducev2((__ubuf__ uint16_t *)selector, (__ubuf__ uint16_t *)(maskBySource + i), (__ubuf__ uint16_t *)(maskBySource + i), 1, 1, 1, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
pipe_barrier(PIPE_V);
GatherMaskU32(compactOrdinal, ordinal, selector, n * Width);
} else {
GatherMaskU32(compactOrdinal, ordinal, maskBySource + i, n * Width);
}
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t count = uint32_t(GetGatherMaskRemainCount());
const uint32_t space = (count + 7u) & ~7u;
if (nprod + space > limit) { unsafe = true; break; }
if (!count) continue;

const uint8_t rc64 = uint8_t((count + 63u) >> 6);
auto idxU32 = (__ubuf__ uint32_t *)compactOrdinal;
set_mask_norm(); set_vector_mask(0, ~0ull);
vshr(ref, idxU32, widthShift, rc64, 1, 1, 8, 8, false);
vshl(laneOffset, idxU32, 32u - widthShift, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(ref, ref, 2u, rc64, 1, 1, 8, 8);
vshr(laneOffset, laneOffset, 30u - widthShift, rc64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);

auto bOffset4 = idxU32;
GatherU32(bOffset4, aCol + i, ref, count);
GatherU32(coeff, aVal + i, ref, count);
GatherU32(outputRowF, aRowF + i, ref, count);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd((__ubuf__ int32_t *)bOffset4, (__ubuf__ int32_t *)bOffset4, (__ubuf__ int32_t *)laneOffset, rc64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);

if constexpr (UseInt16Col && UseHalfBv) {
auto bc16 = UbW<__fp16>(aBase);
auto bv16 = UbW<__fp16>(aBase + BcWords);
vshr(laneOffset, bOffset4, 1u, rc64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
auto inCol16 = (__ubuf__ __fp16 *)ref;
auto inVal16 = (__ubuf__ __fp16 *)bOffset4;
GatherU16(inCol16, bc16, laneOffset, count);
GatherU16(inVal16, bv16, laneOffset, count);
pipe_barrier(PIPE_V);
auto inColF = (__ubuf__ float *)laneOffset;
auto prodF = prods + nprod;
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_f162f32(inColF, inCol16, rc64, 1, 1, 8, 4);
vconv_f162f32(prodF, inVal16, rc64, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vmul(prodF, coeff, prodF, rc64, 1, 1, 1, 8, 8, 8);
vsub(keysF + nprod, outputRowF, inColF, rc64, 1, 1, 1, 8, 8, 8);
} else if constexpr (UseInt16Col) {
auto bc16 = UbW<__fp16>(aBase);
vshr(laneOffset, bOffset4, 1u, rc64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
auto inCol16 = (__ubuf__ __fp16 *)ref;
auto inValF = keysF + nprod;
GatherU16(inCol16, bc16, laneOffset, count);
GatherU32(inValF, bv, bOffset4, count);
pipe_barrier(PIPE_V);
auto inColF = (__ubuf__ float *)laneOffset;
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_f162f32(inColF, inCol16, rc64, 1, 1, 8, 4);
vmul(prods + nprod, coeff, inValF, rc64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(keysF + nprod, outputRowF, inColF, rc64, 1, 1, 1, 8, 8, 8);
} else if constexpr (UseHalfBv) {
auto bc32 = UbW<int32_t>(aBase);
auto bv16 = UbW<__fp16>(aBase + BcWords);
vshr(laneOffset, bOffset4, 1u, rc64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
auto inCol32 = (__ubuf__ int32_t *)ref;
auto inVal16 = (__ubuf__ __fp16 *)bOffset4;
GatherU32(inCol32, bc32, bOffset4, count);
GatherU16(inVal16, bv16, laneOffset, count);
pipe_barrier(PIPE_V);
auto prodF = prods + nprod;
auto inColF = (__ubuf__ float *)laneOffset;
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_f162f32(prodF, inVal16, rc64, 1, 1, 8, 4);
vconv_s322f32(inColF, inCol32, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmul(prodF, coeff, prodF, rc64, 1, 1, 1, 8, 8, 8);
vsub(keysF + nprod, outputRowF, inColF, rc64, 1, 1, 1, 8, 8, 8);
} else {
auto bc32 = UbW<int32_t>(aBase);
auto inCol32 = (__ubuf__ int32_t *)ref;
auto inValF = (__ubuf__ float *)laneOffset;
GatherU32(inCol32, bc32, bOffset4, count);
GatherU32(inValF, bv, bOffset4, count);
pipe_barrier(PIPE_V);
auto inColF = (__ubuf__ float *)ref;
set_mask_norm(); set_vector_mask(0, ~0ull);
vmul(prods + nprod, coeff, inValF, rc64, 1, 1, 1, 8, 8, 8);
vconv_s322f32(inColF, inCol32, rc64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(keysF + nprod, outputRowF, inColF, rc64, 1, 1, 1, 8, 8, 8);
}
if constexpr (ContributionLimit > 2048u) { qPCnt[it] = count; if (count > 2048u) unsafe = true; }
nprod += space;
realProducts += count;
}
pipe_barrier(PIPE_V);

// ===== Stage 3: Pad prep + Sort + Dedup + EARLY CrossCoreSetFlag(4)! =====
auto sortKey = UbW<float>(0);
auto numbers = UbW<float>(limit);
auto prevF = UbW<float>(2u * limit);
auto dupMask = UbW<uint32_t>(3u * limit);
auto endMask = UbW<uint32_t>(3u * limit + 128u);
auto same = UbW<uint8_t>(3u * limit + 256u);
auto dup2Mask = UbW<uint8_t>(3u * limit + 384u);
auto validMask = UbW<uint8_t>(3u * limit + 512u);
auto tmpSel = UbW<uint32_t>(3u * limit + 640u);
static_assert(3u * limit + 656u <= keysBase, "stage3 masks overlap keysBase");
auto ix = ordinal;
auto sorted = UbW<float>(22528);
auto sortTmp = UbW<float>((Width == 16u) ? 26624u : 29056u);
auto dupIndex = UbW<int32_t>((Width == 16u) ? 30720u : 35584u);
auto flatF = prods;
auto compactValues = keysF;

auto giOut = (__gm__ int64_t *)ic;
auto gvOut = (__gm__ float *)vc;
auto gvOutH = (__gm__ __fp16 *)vc;
constexpr uint32_t padIdxBase = (Width == 16u) ? 32768u : 39168u;
constexpr uint32_t padChunk = (Width == 16u) ? (IsFp16 ? 6144u : 5120u) : (IsFp16 ? 3840u : 3072u);
static_assert(padIdxBase + 2u * padChunk + (IsFp16 ? (padChunk / 2u) : padChunk) <= TotalUbW, "padChunk UB overflow");
auto padIdx = UbW<int64_t>(padIdxBase);
auto padVal = UbW<float>(padIdxBase + 2u * padChunk);
auto padValH = UbW<__fp16>(padIdxBase + 2u * padChunk);
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t((2u * padChunk) >> 6), 1, 1, 8, 0);
if constexpr (IsFp16) {
set_vector_mask(~0ull, ~0ull);
vector_dup(padValH, __fp16(0.0f), uint8_t(padChunk >> 7), 1, 1, 8, 0);
set_vector_mask(0, ~0ull);
} else {
vector_dup(padVal, 0.0f, uint8_t(padChunk >> 6), 1, 1, 8, 0);
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

const uint32_t upperLimit = (outputCapacity < Tasks * limit) ? outputCapacity : (Tasks * limit);
constexpr uint32_t vAlign = IsFp16 ? 15u : 7u;
constexpr uint32_t statusSlots = IsFp16 ? (Tasks * 16u) : (Tasks * 8u);
const uint32_t statusOff = (upperLimit >= statusSlots) ? (upperLimit - statusSlots) : 0u;
auto status = (__gm__ uint64_t *)(vc + uint64_t(statusOff) * (IsFp16 ? 2u : 4u));
auto flags64 = UbW<uint64_t>(19264);

uint32_t tpPos = 0u, tpEnd = 0u;
if (upperLimit < outputCapacity) {
uint32_t span = outputCapacity - upperLimit;
tpPos = (core == 0u) ? upperLimit : ((upperLimit + uint32_t(uint64_t(core) * span / Tasks)) & ~vAlign);
tpEnd = (core + 1u == Tasks) ? outputCapacity : ((upperLimit + uint32_t(uint64_t(core + 1u) * span / Tasks)) & ~vAlign);
constexpr uint32_t preLim = PrePadAll ? 64u : PreLimArg;
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < preLim && tpPos < tpEnd; ++k) {
uint32_t n = (tpEnd - tpPos < padChunk) ? (tpEnd - tpPos) : padChunk;
copy_ubuf_to_gm((__gm__ void *)(giOut + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(giOut + outputCapacity + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvOutH + tpPos), (__ubuf__ void *)padValH, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvOut + tpPos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 3), 0, 0);
tpPos += n;
}
}

uint32_t local = 0u;
bool sentStatus = false;
if (realProducts && !unsafe) {
uint32_t rounded = (realProducts + 63u) & ~63u;
bool sortOk = true;
if constexpr (ContributionLimit > 2048u) {
uint32_t t0 = (qPCnt[0] + 31u) & ~31u, t1 = (qPCnt[1] + 31u) & ~31u;
uint32_t maxW = qPCnt[1] ? (qPOff[1] + t1) : t0;
rounded = (nprod + 63u) & ~63u;
if (maxW > limit || rounded > limit) {
unsafe = true; sortOk = false;
} else {
auto sBuf = UbW<float>(22528);
auto tBuf = UbW<float>(26624);
const uint8_t rr64 = uint8_t(rounded >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadds(dupIndex, ix, int32_t(-1), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIndex, dupIndex, int32_t(0), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl((__ubuf__ uint32_t *)dupIndex, (__ubuf__ uint32_t *)dupIndex, 2u, rr64, 1, 1, 8, 8);
#pragma clang loop unroll(disable)
for (uint32_t q = 0u; q < 2u; ++q) {
uint32_t cnt = qPCnt[q];
if (!cnt) continue;
uint32_t qo = qPOff[q], qt = (cnt + 31u) & ~31u;
auto skIn = prevF;
copy_ubuf_to_ubuf((__ubuf__ void *)skIn, (__ubuf__ void *)(keysF + qo), 0, 1, uint16_t((cnt + 7u) >> 3), 0, 0);
pipe_barrier(PIPE_V);
PadTailF32(skIn, cnt, qt, -1.0e9f);
pipe_barrier(PIPE_V);
bool inS = FastSortFloat(sBuf, tBuf, skIn, (__ubuf__ uint32_t *)(prods + qo), qt >> 5);
pipe_barrier(PIPE_V);
ExtractKV(sortKey + qo, (__ubuf__ uint32_t *)(numbers + qo), inS ? sBuf : tBuf, qt >> 5);
pipe_barrier(PIPE_V);
}
// Pad gap [nprod, rounded) in sortKey so validMask ignores trailing garbage
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpvs_ge(validMask, sortKey, float(-int32_t(ShortCells) + 1), rr64, 1, 1, 8, 8);
GatherU32(prevF, sortKey, (__ubuf__ uint32_t *)dupIndex, rounded);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpv_eq(same, prevF, sortKey, rr64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vand((__ubuf__ uint16_t *)same, (__ubuf__ uint16_t *)same, (__ubuf__ uint16_t *)validMask, uint8_t((rounded + 2047u) >> 11), 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
realProducts = nprod;
}
} else {
const uint32_t tile = (nprod + 31u) & ~31u;
const uint32_t rep = tile >> 5, realRep = (realProducts + 31u) >> 5;
const uint32_t srcN = (activeA > sources) ? nprod : realProducts;
const uint8_t rr64 = uint8_t(rounded >> 6);
copy_ubuf_to_ubuf((__ubuf__ void *)sortKey, (__ubuf__ void *)keysF, 0, 1, uint16_t((srcN + 7u) >> 3), 0, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadds(dupIndex, ix, int32_t(-1), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PadTailF32(sortKey, srcN, tile, -1.0e9f);
vmaxs(dupIndex, dupIndex, int32_t(0), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
bool inSorted = FastSortFloat(sorted, sortTmp, sortKey, (__ubuf__ uint32_t *)prods, rep);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl((__ubuf__ uint32_t *)dupIndex, (__ubuf__ uint32_t *)dupIndex, 2u, rr64, 1, 1, 8, 8);
ExtractKV(sortKey, (__ubuf__ uint32_t *)numbers, inSorted ? sorted : sortTmp, realRep);
pipe_barrier(PIPE_V);
GatherU32(prevF, sortKey, (__ubuf__ uint32_t *)dupIndex, rounded);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpv_eq(same, prevF, sortKey, rr64, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
if (sortOk) {
auto left = UbW<float>(22528);
auto pair = UbW<float>(22528 + limit);
auto stage = UbW<float>(22528 + 2u * limit);
const uint8_t rp64 = uint8_t((realProducts + 63u) >> 6);
GatherU32(left, numbers, (__ubuf__ uint32_t *)dupIndex, realProducts);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, numbers, rp64, 1, 1, 1, 8, 8, 8);
vadds(dupIndex, dupIndex, int32_t(-4), rp64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIndex, dupIndex, int32_t(0), rp64, 1, 1, 8, 8);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

auto bm = reinterpret_cast<__ubuf__ uint64_t *>(same);
auto d2p = reinterpret_cast<__ubuf__ uint64_t *>(dup2Mask);
auto dups = reinterpret_cast<__ubuf__ uint64_t *>(dupMask);
auto last = reinterpret_cast<__ubuf__ uint64_t *>(endMask);
auto vmp = reinterpret_cast<const __ubuf__ uint64_t *>(validMask);
const uint32_t words = rounded >> 6;
bm[0] &= ~1ull;
if (realProducts & 63u) bm[words - 1u] &= (1ull << (realProducts & 63u)) - 1ull;
uint64_t anyDup = 0ull, anyD2 = 0ull, prior2 = 0ull;
for (uint32_t w = 0u; w < words; ++w) {
uint64_t d = bm[w];
uint64_t after = (w + 1u < words) ? bm[w + 1u] : 0ull;
uint64_t prior = w ? bm[w - 1u] : 0ull;
uint64_t m = ~((d >> 1) | (after << 63));
if (w + 1u == words && (realProducts & 63u)) m &= (1ull << (realProducts & 63u)) - 1ull;
uint64_t d2 = d & ((d << 1) | (prior >> 63));
uint64_t dw = d2 & ((d2 << 2) | (prior2 >> 62));
prior2 = d2;
d2p[w] = d2;
dups[w] = dw;
anyD2 |= d2;
anyDup |= dw;
if constexpr (ContributionLimit > 2048u) m &= vmp[w];
last[w] = m;
local += uint32_t(GetBitCount<1>(m));
}
// EARLY status write + CrossCoreSetFlag(4) BEFORE vsel / anyD2 / GatherMask / s32->s64!
flags64[0] = uint64_t(local) | (uint64_t(na) << 20) | (uint64_t(selectedB) << 36) | (uint64_t(unsafe ? 1u : 0u) << 52);
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm((__gm__ void *)(status + core * 4u), (__ubuf__ void *)flags64, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(4);
sentStatus = true;

// Overlap remaining W=32 tail pad MTE3 with dedup+emit vector ops!
if constexpr (true) {
#pragma clang loop unroll(disable)
while (tpPos < tpEnd) {
uint32_t n = (tpEnd - tpPos < padChunk) ? (tpEnd - tpPos) : padChunk;
copy_ubuf_to_gm((__gm__ void *)(giOut + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(giOut + outputCapacity + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvOutH + tpPos), (__ubuf__ void *)padValH, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvOut + tpPos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 3), 0, 0);
tpPos += n;
}
}

wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
RawSelectF32(stage, same, pair, numbers, tmpSel, realProducts);
pipe_barrier(PIPE_V);
auto finalS = stage;
if (anyD2) {
GatherU32(left, stage, (__ubuf__ uint32_t *)dupIndex, realProducts);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, stage, rp64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
finalS = prevF;
RawSelectF32(finalS, dup2Mask, pair, stage, tmpSel, realProducts);
pipe_barrier(PIPE_V);
}
if (anyDup) set_flag(PIPE_V, PIPE_S, EVENT_ID0);
GatherMaskU32(flatF, sortKey, endMask, realProducts);
if (anyDup) {
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
for (uint32_t w = 0u; w < words; ++w) {
uint64_t dw = dups[w];
while (dw) {
uint32_t pos = (w << 6) + FastCtz64(dw);
dw &= dw - 1ull;
finalS[pos] = finalS[pos - 1u] + numbers[pos];
}
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
}
GatherMaskU32(compactValues, finalS, endMask, realProducts);
// ZERO V->S stall here because local was already computed via popcount(endMask)!
}
}

if (!sentStatus) {
flags64[0] = uint64_t(local) | (uint64_t(na) << 20) | (uint64_t(selectedB) << 36) | (uint64_t(unsafe ? 1u : 0u) << 52);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm((__gm__ void *)(status + core * 4u), (__ubuf__ void *)flags64, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(4);
if constexpr (true) {
#pragma clang loop unroll(disable)
while (tpPos < tpEnd) {
uint32_t n = (tpEnd - tpPos < padChunk) ? (tpEnd - tpPos) : padChunk;
copy_ubuf_to_gm((__gm__ void *)(giOut + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(giOut + outputCapacity + tpPos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvOutH + tpPos), (__ubuf__ void *)padValH, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvOut + tpPos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 3), 0, 0);
tpPos += n;
}
}
}

auto ri = UbW<int64_t>((Width == 16u) ? 24576u : 26112u);
auto ci = UbW<int64_t>((Width == 16u) ? 28672u : 32640u);
const bool preparedOut = (!unsafe && local > 0u);
if (preparedOut) {
auto flatI = (__ubuf__ int32_t *)flatF;
auto outRow = UbW<int32_t>(19584);
auto outCol = UbW<int32_t>(19584u + limit);
const uint8_t rl64 = uint8_t((local + 63u) >> 6);
const uint8_t rl32 = uint8_t((local + 31u) >> 5);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vabs(flatF, flatF, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r(flatI, flatF, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)outRow, (__ubuf__ uint32_t *)flatI, 9u, rl64, 1, 1, 8, 8, false);
vshl((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)flatI, 23u, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(outRow, outRow, int32_t(first), rl64, 1, 1, 8, 8);
vshr((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)outCol, 23u, rl64, 1, 1, 8, 8, false);
if constexpr (IsFp16 && FlatF) vconv_f322f16r((__ubuf__ __fp16 *)flatF, compactValues, rl64, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull);
vconv_s322s64(ri, outRow, rl32, 1, 1, 8, 4);
vconv_s322s64(ci, outCol, rl32, 1, 1, 8, 4);
if constexpr (IsFp16 && !FlatF) {
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
vconv_f322f16r((__ubuf__ __fp16 *)outRow, compactValues, rl64, 1, 1, 4, 8);
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

CrossCoreWaitFlag<>(4);
copy_gm_to_ubuf((__ubuf__ void *)flags64, (__gm__ void *)status, 0, 1, uint16_t(Tasks), 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
CrossCoreSetFlag<0, PIPE_MTE2>(6);

uint64_t packedPrefix = 0ull;
for (uint32_t c = 0u; c < core; ++c) packedPrefix += flags64[c * 4u];
uint64_t packedTotal = packedPrefix;
for (uint32_t c = core; c < Tasks; ++c) packedTotal += flags64[c * 4u];
const uint32_t total = uint32_t(packedTotal & 0xfffffull);
const uint32_t outPos = uint32_t(packedPrefix & 0xfffffull);
const uint32_t coveredA = uint32_t((packedTotal >> 20) & 0xffffull);
const uint32_t coveredB = uint32_t((packedTotal >> 36) & 0xffffull);
const bool bad = ((packedTotal >> 52) != 0ull) || (coveredA != entriesA) || (coveredB != entriesB);

if (preparedOut) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
if (bad) {
CrossCoreWaitFlag<>(6);
set_mask_norm(); set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return false;
}

const bool statusInOut = (total > statusOff);
if (local) {
copy_ubuf_to_gm_align_b32((__gm__ void *)(giOut + outPos), (__ubuf__ void *)ri, 0, 1, local * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(giOut + outputCapacity + outPos), (__ubuf__ void *)ci, 0, 1, local * 8u, 0, 0, 0, 0);
}
if (statusInOut) CrossCoreWaitFlag<>(6);
if (local) {
if constexpr (IsFp16) copy_ubuf_to_gm_align_b16((__gm__ void *)(gvOutH + outPos), (__ubuf__ void *)(FlatF ? (__ubuf__ __fp16 *)flatF : UbW<__fp16>(19584)), 0, 1, local * 2u, 0, 0, 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gvOut + outPos), (__ubuf__ void *)compactValues, 0, 1, local * 4u, 0, 0, 0, 0);
}

if (total < upperLimit) {
uint32_t span = upperLimit - total;
uint32_t tAlign = (total + vAlign) & ~vAlign;
uint32_t start = (core == 0u) ? total : ((total + uint32_t(uint64_t(core) * span / Tasks)) & ~vAlign);
uint32_t endPos = (core + 1u == Tasks) ? upperLimit : ((total + uint32_t(uint64_t(core + 1u) * span / Tasks)) & ~vAlign);
if (core != 0u && start < tAlign) start = tAlign;
if (endPos < tAlign) endPos = tAlign;
if (endPos > upperLimit) endPos = upperLimit;
if (start > upperLimit) start = upperLimit;
uint32_t pos = start;
uint32_t remLead = ((vAlign + 1u) - (pos & vAlign)) & vAlign;
if (remLead && pos < endPos) {
uint32_t n = (endPos - pos < remLead) ? (endPos - pos) : remLead;
copy_ubuf_to_gm_align_b32((__gm__ void *)(giOut + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(giOut + outputCapacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
if (statusInOut || pos < statusOff) {
uint32_t vn = (!statusInOut && pos + n > statusOff) ? (statusOff - pos) : n;
if constexpr (IsFp16) copy_ubuf_to_gm_align_b16((__gm__ void *)(gvOutH + pos), (__ubuf__ void *)padValH, 0, 1, vn * 2u, 0, 0, 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gvOut + pos), (__ubuf__ void *)padVal, 0, 1, vn * 4u, 0, 0, 0, 0);
}
pos += n;
}
uint32_t midEndV = (!statusInOut && endPos > statusOff) ? statusOff : endPos;
while (pos < endPos) {
uint32_t n = (endPos - pos < padChunk) ? (endPos - pos) : padChunk;
copy_ubuf_to_gm((__gm__ void *)(giOut + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
copy_ubuf_to_gm((__gm__ void *)(giOut + outputCapacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if (pos < midEndV) {
uint32_t vn = (pos + n <= midEndV) ? n : (midEndV - pos);
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvOutH + pos), (__ubuf__ void *)padValH, 0, 1, uint16_t(vn >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvOut + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(vn >> 3), 0, 0);
}
pos += n;
}
if (!statusInOut) {
CrossCoreWaitFlag<>(6);
if (endPos > statusOff) {
uint32_t vs = (start > statusOff) ? start : statusOff;
if (vs & vAlign) {
uint32_t rl = ((vAlign + 1u) - (vs & vAlign)) & vAlign;
uint32_t n = (endPos - vs < rl) ? (endPos - vs) : rl;
if constexpr (IsFp16) copy_ubuf_to_gm_align_b16((__gm__ void *)(gvOutH + vs), (__ubuf__ void *)padValH, 0, 1, n * 2u, 0, 0, 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gvOut + vs), (__ubuf__ void *)padVal, 0, 1, n * 4u, 0, 0, 0, 0);
vs += n;
}
if (vs < endPos) {
uint32_t vn = endPos - vs;
if constexpr (IsFp16) copy_ubuf_to_gm((__gm__ void *)(gvOutH + vs), (__ubuf__ void *)padValH, 0, 1, uint16_t(vn >> 4), 0, 0);
else copy_ubuf_to_gm((__gm__ void *)(gvOut + vs), (__ubuf__ void *)padVal, 0, 1, uint16_t(vn >> 3), 0, 0);
}
}
}
} else {
if (!statusInOut) CrossCoreWaitFlag<>(6);
}
set_mask_norm(); set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return true;
}

public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR ic, GM_ADDR vc, const __gm__ SpspmmTilingData &t) {
if (t.m > 500 || t.k > 500 || t.n > 512 || t.e1 == 0 || t.e2 == 0 ||
    t.e1 > MaxAOneShot || t.e2 > TileB ||
    (((t.e1 | t.e2) & 7u) != 0u) || (t.u < (IsFp16 ? Tasks * 16u : Tasks * 8u)) ||
    (IsFp16 && ((t.u & 15u) != 0u)) || ((!IsFp16) && ((t.u & 7u) != 0u))) return false;
if (uint64_t(t.u) * 4u < TableWords) return false;
logicalRows = uint32_t(t.m);
innerRows = uint32_t(t.k);
entriesA = uint32_t(t.e1);
entriesB = uint32_t(t.e2);
outputCapacity = uint32_t(t.u);
return RunSinglePipe(ia, va, ib, vb, ic, vc);
}
};


// Eliminates BOTH GM flatB/flatA routing AND Sort/VectorPrefix! Only 2 functions, 3 barriers, ~10.5KB total code!


template<typename DT_VALUEA>
__aicore__ __attribute__((noinline)) void RunResidentBitmapCold(
GM_ADDR indexA, GM_ADDR valueA, GM_ADDR indexB, GM_ADDR valueB,
GM_ADDR indexC, GM_ADDR valueC, GM_ADDR workspace, const __gm__ SpspmmTilingData &data) {
OrderedSparsePackets<768,SpspmmVectorCompactRange,true,true,true,true,true,true> packets;
if(packets.TryPackets(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
SyncAll();
SpspmmResidentBitmapRange op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
template<typename DT_VALUEA>
__aicore__ __attribute__((noinline)) void RunResidentSparseCold(
GM_ADDR indexA, GM_ADDR valueA, GM_ADDR indexB, GM_ADDR valueB,
GM_ADDR indexC, GM_ADDR valueC, GM_ADDR workspace, const __gm__ SpspmmTilingData &data) {
OrderedSparsePackets<768,SpspmmVectorCompactRange,true,true,true,false,false,true> packets;
if(packets.TryPackets(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
SyncAll();
SpspmmResidentSparseRange op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
template<typename DT_VALUEA>
__aicore__ __attribute__((noinline)) void RunVectorCompactCold(
GM_ADDR indexA, GM_ADDR valueA, GM_ADDR indexB, GM_ADDR valueB,
GM_ADDR indexC, GM_ADDR valueC, GM_ADDR workspace, const __gm__ SpspmmTilingData &data) {
SpspmmVectorCompactGrouped<768,SpspmmVectorCompactRange,true,true> vector;
if(vector.Try(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
if(vector.TryPackets(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
if(vector.TryStable(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
SpspmmVectorCompactRange op;
if(!op.RunOutput(indexA,valueA,indexB,valueB,indexC,valueC,data) && GetBlockIdx()==0){
SpspmmSerial<DT_VALUEA> fallback;
fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
}
template<typename DT_VALUEA>
__aicore__ __attribute__((noinline)) void RunVectorWideCold(
GM_ADDR indexA, GM_ADDR valueA, GM_ADDR indexB, GM_ADDR valueB,
GM_ADDR indexC, GM_ADDR valueC, GM_ADDR workspace, const __gm__ SpspmmTilingData &data) {
WidePacketRows<1024,SpspmmVectorWideRange,false,false,true,true,true> vector;
if(vector.Try(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
if(vector.TryPackets(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
if(vector.TryStable(indexA,valueA,indexB,valueB,indexC,valueC,data))return;
SpspmmVectorWideRange op;
if(!op.RunOutput(indexA,valueA,indexB,valueB,indexC,valueC,data) && GetBlockIdx()==0){
SpspmmSerial<DT_VALUEA> fallback;
fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
}
}  // namespace


namespace matmul { __aicore__ static inline void clearWorkspace(GM_ADDR) {} }

namespace disjoint_range {

template <class T>
__aicore__ static __attribute__((noinline, cold)) void RunFallbackAiv(
    GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
    GM_ADDR ic, GM_ADDR vc, GM_ADDR ws, GM_ADDR tiling, uint32_t aid) {
#if defined(__DAV_C220_VEC__)
    AscendC::CrossCoreWaitFlag(0);
    pipe_barrier(PIPE_ALL); set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    CrossCoreSetFlag<0, PIPE_MTE3>(5); CrossCoreWaitFlag<>(5);
    if (aid == 0u) {
        const __gm__ SpspmmTilingData &data = *reinterpret_cast<const __gm__ SpspmmTilingData *>(tiling);
        SpspmmSerial<T> fallback; fallback.Run(ia, va, ib, vb, ic, vc, ws, data);
    }
#endif
}

template <class T>
__aicore__ static inline void PadTailI16(__ubuf__ int16_t *buf, uint32_t eCount, int16_t fillVal) {
#if defined(__DAV_C220_VEC__)
    if (eCount >= 1024u) return;
    uint32_t b4 = eCount & ~3u;
    uint32_t rem = eCount & 3u;
    if (rem) {
        set_mask_norm();
        set_vector_mask(~0ull, (~0ull) << (rem * 4u));
        vector_dup(buf + b4 * 4u, fillVal, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        b4 += 4u;
    }
    if (b4 < 1024u) {
        set_mask_count();
        set_vector_mask(0, (1024u - b4) * 4u);
        vector_dup(buf + b4 * 4u, fillVal, 1, 1, 1, 8, 0);
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
    }
#endif
}

__aicore__ static inline uint32_t Div5(uint32_t x) {
    return uint32_t((uint64_t(x) * 0xCCCCCCCDULL) >> 34);
}

template <class T>
__aicore__ static inline void RunDisjointRangeB5(
    GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
    GM_ADDR ic, GM_ADDR vc, GM_ADDR ws, GM_ADDR tiling) {
    const uint32_t core = uint32_t(get_block_idx());
#if defined(__DAV_C220_CUBE__)
    auto caN = (__ca__ uint32_t *)0;
    auto cbN = (__cb__ uint32_t *)0;
    auto ccN = (__cc__ int32_t *)0;
    create_ca_matrix(caN, (1LL << 16) | 8LL, uint32_t(0x01010101u));
    create_cb_matrix(cbN, (1LL << 16) | 4LL, uint32_t(0xFFFFFFFFu));
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(ccN, (__ca__ int8_t *)caN, (__cb__ int8_t *)cbN, 128, 1, 64, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    const __gm__ SpspmmTilingData &d = *reinterpret_cast<const __gm__ SpspmmTilingData *>(tiling);
    const uint32_t totalIdx = uint32_t(d.u) << 4;
    const uint32_t aStep = ((sizeof(T) == 4u ? ((totalIdx >> 3) + (totalIdx >> 5)) : ((totalIdx >> 3) + (totalIdx >> 6)))) & ~8191u;
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    __gm__ uint8_t *dst = (__gm__ uint8_t *)ic + core * aStep;
    uint32_t off = 0u;
    while (off + 32768u <= aStep) {
        copy_matrix_cc_to_gm((__gm__ int32_t *)(dst + off), ccN, 0, 64, 128, 256, 128, 0, QuantMode_t::NoQuant, 0, false, false);
        off += 32768u;
    }
    if (off < aStep) {
        uint16_t tailR = uint16_t((aStep - off) >> 8);
        copy_matrix_cc_to_gm((__gm__ int32_t *)(dst + off), ccN, 0, 64, tailR, tailR * 2u, 128, 0, QuantMode_t::NoQuant, 0, false, false);
    }
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0);
#elif defined(__DAV_C220_VEC__)
    auto inA  = (__ubuf__ int32_t *)0;
    auto inB  = (__ubuf__ int32_t *)8192;
    auto bufN = (__ubuf__ int32_t *)16384;
    auto bufZ = (__ubuf__ int32_t *)49152;
    const __gm__ SpspmmTilingData &d = *reinterpret_cast<const __gm__ SpspmmTilingData *>(tiling);
    const uint32_t u = uint32_t(d.u), e1 = uint32_t(d.e1), e2 = uint32_t(d.e2);
    if (__builtin_expect((e1 & 3u) == 0u, 1)) copy_gm_to_ubuf((__ubuf__ void *)inA, (__gm__ void *)((__gm__ int64_t *)ia + e1), 0, 1, uint16_t(e1 >> 2), 0, 0);
    else copy_gm_to_ubuf_align_b32((__ubuf__ void *)inA, (__gm__ void *)((__gm__ int64_t *)ia + e1), 0, 1, e1 * 8u, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect((e2 & 3u) == 0u, 1)) copy_gm_to_ubuf((__ubuf__ void *)inB, (__gm__ void *)ib, 0, 1, uint16_t(e2 >> 2), 0, 0);
    else copy_gm_to_ubuf_align_b32((__ubuf__ void *)inB, (__gm__ void *)ib, 0, 1, e2 * 8u, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    vector_dup(bufN, int32_t(-1), 64, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint32_t totalIdx = u << 4;
    const uint32_t aStep = ((sizeof(T) == 4u ? ((totalIdx >> 3) + (totalIdx >> 5)) : ((totalIdx >> 3) + (totalIdx >> 6)))) & ~8191u;
    const uint32_t aTot = aStep * 5u;
    const uint32_t iRem = totalIdx - aTot;
    const uint32_t iStep = Div5(iRem) & ~511u;
    const uint32_t iLen = (core == 4u) ? (iRem - (iStep << 2)) : iStep;
    __gm__ uint8_t *icp = (__gm__ uint8_t *)ic + aTot + core * iStep;
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect(iLen <= 49152u, 1)) {
        if (iLen > 32768u) {
            copy_ubuf_to_gm((__gm__ void *)icp, (__ubuf__ void *)bufN, 0, 1, 512, 0, 0);
            copy_ubuf_to_gm((__gm__ void *)(icp + 16384u), (__ubuf__ void *)bufN, 0, 1, 512, 0, 0);
            copy_ubuf_to_gm((__gm__ void *)(icp + 32768u), (__ubuf__ void *)bufN, 0, 1, uint16_t((iLen - 32768u) >> 5), 0, 0);
        } else if (iLen > 16384u) {
            copy_ubuf_to_gm((__gm__ void *)icp, (__ubuf__ void *)bufN, 0, 1, 512, 0, 0);
            copy_ubuf_to_gm((__gm__ void *)(icp + 16384u), (__ubuf__ void *)bufN, 0, 1, uint16_t((iLen - 16384u) >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm((__gm__ void *)icp, (__ubuf__ void *)bufN, 0, 1, uint16_t(iLen >> 5), 0, 0);
        }
    } else {
        uint32_t pi = 0u;
        while (pi + 16384u <= iLen) { copy_ubuf_to_gm((__gm__ void *)(icp + pi), (__ubuf__ void *)bufN, 0, 1, 512, 0, 0); pi += 16384u; }
        if (pi < iLen) copy_ubuf_to_gm((__gm__ void *)(icp + pi), (__ubuf__ void *)bufN, 0, 1, uint16_t((iLen - pi) >> 5), 0, 0);
    }

    vector_dup(bufZ, int32_t(0), 64, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    const uint32_t totalVal = u * uint32_t(sizeof(T));
    const uint32_t vStep = Div5(totalVal) & ~31u;
    const uint32_t vLen = (core == 4u) ? (totalVal - (vStep << 2)) : vStep;
    __gm__ uint8_t *vcp = (__gm__ uint8_t *)vc + core * vStep;
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if (__builtin_expect(vLen <= 32768u, 1)) {
        if (vLen > 16384u) {
            copy_ubuf_to_gm((__gm__ void *)vcp, (__ubuf__ void *)bufZ, 0, 1, 512, 0, 0);
            copy_ubuf_to_gm((__gm__ void *)(vcp + 16384u), (__ubuf__ void *)bufZ, 0, 1, uint16_t((vLen - 16384u) >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm((__gm__ void *)vcp, (__ubuf__ void *)bufZ, 0, 1, uint16_t(vLen >> 5), 0, 0);
        }
    } else {
        uint32_t pv = 0u;
        while (pv + 16384u <= vLen) { copy_ubuf_to_gm((__gm__ void *)(vcp + pv), (__ubuf__ void *)bufZ, 0, 1, 512, 0, 0); pv += 16384u; }
        if (pv < vLen) copy_ubuf_to_gm((__gm__ void *)(vcp + pv), (__ubuf__ void *)bufZ, 0, 1, uint16_t((vLen - pv) >> 5), 0, 0);
    }

    auto hA = (__ubuf__ int16_t *)inA, hB = (__ubuf__ int16_t *)inB;
    auto hOut = (__ubuf__ half *)114688;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect(e1 >= 512u && (e1 & 3u) == 0u, 1)) {
        vmax(hA, hA, hA + ((e1 - 512u) << 2), 16, 1, 1, 1, 8, 8, 8);
    } else {
        PadTailI16<T>(hA, e1, int16_t(0));
        pipe_barrier(PIPE_V);
        vmax(hA, hA, hA + 2048, 16, 1, 1, 1, 8, 8, 8);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    if (__builtin_expect(e2 >= 512u && (e2 & 3u) == 0u, 1)) {
        vmin(hB, hB, hB + ((e2 - 512u) << 2), 16, 1, 1, 1, 8, 8, 8);
    } else {
        PadTailI16<T>(hB, e2, int16_t(0x7FFF));
        pipe_barrier(PIPE_V);
        vmin(hB, hB, hB + 2048, 16, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmax(hA, hA, hA + 1024, 8, 1, 1, 1, 8, 8, 8);
    vmin(hB, hB, hB + 1024, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(hA, hA, hA + 512, 4, 1, 1, 1, 8, 8, 8);
    vmin(hB, hB, hB + 512, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(hA, hA, hA + 256, 2, 1, 1, 1, 8, 8, 8);
    vmin(hB, hB, hB + 256, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(hA, hA, hA + 128, 1, 1, 1, 1, 8, 8, 8);
    vmin(hB, hB, hB + 128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmax(hOut, (__ubuf__ half *)hA, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_vector_mask(0x1111111111111111ULL, 0x1111111111111111ULL);
    vcmin(hOut + 16, (__ubuf__ half *)hB, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint16_t maxA = *(volatile __ubuf__ uint16_t *)(hOut);
    uint16_t minB = *(volatile __ubuf__ uint16_t *)(hOut + 16);
    if (__builtin_expect(maxA >= minB, 0)) {
        RunFallbackAiv<T>(ia, va, ib, vb, ic, vc, ws, tiling, core);
    }
#endif
}

}  // namespace disjoint_range


#include "tiling_key_spspmm.h"
// Stable per-coordinate A-entry / B-entry order. One AIV owns all output rows.
template<uint32_t ACap, uint32_t BCap, uint32_t TileRows>
class SingleCoreSparseCsr {
static constexpr uint32_t S=512, Chunk=512;
TPipe pipe;
TBuf<QuePosition::VECCALC> aKeyBuf,aValBuf,bBuf,headBuf,cursorBuf,aHeadBuf,bMaskBuf;
TBuf<QuePosition::VECCALC> rowsBuf,colsBuf,valsBuf,pickBuf,prodBuf,patBuf,sumBuf,maskBuf;
LocalTensor<uint32_t> ak,b,head,cursor,mask,pat,ah,bm;
LocalTensor<half> av,iv;
LocalTensor<int64_t> ir,ic;
LocalTensor<int32_t> picked;
LocalTensor<float> sums,prod;
__aicore__ inline void Load(GM_ADDR index,GM_ADDR value,uint32_t entries,uint32_t start,uint32_t count){
GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)index);
GlobalTensor<half> gv;gv.SetGlobalBuffer((__gm__ half*)value);
DataCopyPad(ir,gi[start],DataCopyExtParams{1,count*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(ic,gi[entries+start],DataCopyExtParams{1,count*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
DataCopyPad(iv,gv[start],DataCopyExtParams{1,count*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});
PipeBarrier<PIPE_ALL>();
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR outIndex,GM_ADDR outValue,const __gm__ SpspmmTilingData &t){
pipe.InitBuffer(aKeyBuf,ACap*4);pipe.InitBuffer(aValBuf,ACap*2);pipe.InitBuffer(bBuf,BCap*4);
pipe.InitBuffer(bMaskBuf,S*16*4);pipe.InitBuffer(aHeadBuf,520*4);pipe.InitBuffer(headBuf,520*4);pipe.InitBuffer(cursorBuf,S*4);
pipe.InitBuffer(rowsBuf,Chunk*8);pipe.InitBuffer(colsBuf,Chunk*8);pipe.InitBuffer(valsBuf,Chunk*2);
pipe.InitBuffer(pickBuf,S*4);pipe.InitBuffer(prodBuf,S*4);pipe.InitBuffer(patBuf,256);
pipe.InitBuffer(sumBuf,TileRows*S*4);pipe.InitBuffer(maskBuf,TileRows*16*4);
ak=aKeyBuf.Get<uint32_t>();av=aValBuf.Get<half>();b=bBuf.Get<uint32_t>();
bm=bMaskBuf.Get<uint32_t>();ah=aHeadBuf.Get<uint32_t>();head=headBuf.Get<uint32_t>();cursor=cursorBuf.Get<uint32_t>();
ir=rowsBuf.Get<int64_t>();ic=colsBuf.Get<int64_t>();iv=valsBuf.Get<half>();
picked=pickBuf.Get<int32_t>();prod=prodBuf.Get<float>();pat=patBuf.Get<uint32_t>();
sums=sumBuf.Get<float>();mask=maskBuf.Get<uint32_t>();
uint32_t e1=uint32_t(t.e1),e2=uint32_t(t.e2),m=uint32_t(t.m),k=uint32_t(t.k),capacity=uint32_t(t.u);
Duplicate(bm,uint32_t(0),S*16);Duplicate(head,uint32_t(0),520);Duplicate(pat,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
// CSR counts and prefix. Input COO need not be sorted; duplicates stay distinct.
GlobalTensor<int64_t> gb;gb.SetGlobalBuffer((__gm__ int64_t*)ib);
for(uint32_t start=0;start<e2;start+=Chunk){uint32_t n=e2-start;if(n>Chunk)n=Chunk;
DataCopyPad(ir,gb[start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();
for(uint32_t q=0;q<n;++q){uint32_t row=uint32_t(ir.GetValue(q));head.SetValue(row+1,head.GetValue(row+1)+1);}
}
uint32_t prefix=0;
for(uint32_t row=0;row<k;++row){uint32_t count=head.GetValue(row+1);head.SetValue(row,prefix);cursor.SetValue(row,prefix);prefix+=count;}
head.SetValue(k,prefix);
for(uint32_t start=0;start<e2;start+=Chunk){uint32_t n=e2-start;if(n>Chunk)n=Chunk;Load(ib,vb,e2,start,n);
auto raw=iv.ReinterpretCast<uint16_t>();
for(uint32_t q=0;q<n;++q){uint32_t row=uint32_t(ir.GetValue(q)),col=uint32_t(ic.GetValue(q)),p=cursor.GetValue(row);
b.SetValue(p,(col<<16)|uint32_t(raw.GetValue(q)));cursor.SetValue(row,p+1);
uint32_t word=row*16+col/32;bm.SetValue(word,bm.GetValue(word)|(uint32_t(1)<<(col&31)));}
}
// Stable CSR for A removes full-A scans for every output tile.
Duplicate(ah,uint32_t(0),520);PipeBarrier<PIPE_ALL>();
GlobalTensor<int64_t> ga;ga.SetGlobalBuffer((__gm__ int64_t*)ia);
for(uint32_t start=0;start<e1;start+=Chunk){uint32_t n=e1-start;if(n>Chunk)n=Chunk;
DataCopyPad(ir,ga[start],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();
for(uint32_t q=0;q<n;++q){uint32_t row=uint32_t(ir.GetValue(q));ah.SetValue(row+1,ah.GetValue(row+1)+1);}
}
prefix=0;
for(uint32_t row=0;row<m;++row){uint32_t count=ah.GetValue(row+1);ah.SetValue(row,prefix);cursor.SetValue(row,prefix);prefix+=count;}
ah.SetValue(m,prefix);
for(uint32_t start=0;start<e1;start+=Chunk){uint32_t n=e1-start;if(n>Chunk)n=Chunk;Load(ia,va,e1,start,n);
for(uint32_t q=0;q<n;++q){uint32_t row=uint32_t(ir.GetValue(q)),p=cursor.GetValue(row);ak.SetValue(p,(row<<9)|uint32_t(ic.GetValue(q)));av.SetValue(p,iv.GetValue(q));cursor.SetValue(row,p+1);}
}
// Cursor is dead after CSR construction; reuse it for column sequence.
auto seq=cursor.ReinterpretCast<int32_t>();CreateVecIndex(seq,int32_t(0),S);PipeBarrier<PIPE_ALL>();
GlobalTensor<int64_t> go;go.SetGlobalBuffer((__gm__ int64_t*)outIndex);
GlobalTensor<half> gv;gv.SetGlobalBuffer((__gm__ half*)outValue);
auto bBase=(__ubuf__ uint32_t*)b.GetPhyAddr();auto sumBase=(__ubuf__ float*)sums.GetPhyAddr();uint32_t offset=0;
for(uint32_t begin=0;begin<m;begin+=TileRows){uint32_t end=begin+TileRows;if(end>m)end=m;
Duplicate(sums,0.0f,TileRows*S);Duplicate(mask,uint32_t(0),TileRows*16);PipeBarrier<PIPE_ALL>();
for(uint32_t row=begin;row<end;++row){uint32_t local=row-begin,aEnd=ah.GetValue(row+1);
for(uint32_t a=ah.GetValue(row);a<aEnd;++a){uint32_t inner=ak.GetValue(a)&511;float value=float(av.GetValue(a));
PipeBarrier<PIPE_V>();Or(mask[local*16].ReinterpretCast<uint16_t>(),mask[local*16].ReinterpretCast<uint16_t>(),bm[inner*16].ReinterpretCast<uint16_t>(),32);
auto entry=bBase+head.GetValue(inner);auto stop=bBase+head.GetValue(inner+1);
auto rowSums=sumBase+uint64_t(local)*S;
for(;entry<stop;++entry){uint64_t packed=*entry,col=packed>>16;
float product=value*float(*(__ubuf__ half*)entry);rowSums[col]=rowSums[col]+product;
}
}
}
PipeBarrier<PIPE_ALL>();
for(uint32_t row=begin;row<end;++row){uint32_t local=row-begin;auto bits=mask.ReinterpretCast<uint64_t>();auto pattern=pat.ReinterpretCast<uint64_t>();uint64_t any=0;
for(uint32_t w=0;w<8;++w){uint64_t bits64=bits.GetValue(local*8+w);pattern.SetValue(w*4,bits64);any|=bits64;}
if(!any)continue;
PipeBarrier<PIPE_ALL>();uint64_t kept=0;
GatherMask(picked,seq,pat,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
GatherMask(prod,sums[local*S],pat,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_ALL>();
uint32_t n=uint32_t(GetGatherMaskRemainCount());
Cast(ic,picked,RoundMode::CAST_NONE,n);Cast(iv,prod,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
Duplicate(prod.ReinterpretCast<int32_t>(),int32_t(row),n);PipeBarrier<PIPE_V>();Cast(ir,prod.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
DataCopyPad(go[offset],ir,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(go[capacity+offset],ic,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gv[offset],iv,DataCopyExtParams{1,n*2,0,0,0});PipeBarrier<PIPE_ALL>();offset+=n;
}
}
// Numeric workspace and B bitmaps are dead; reuse them for large padding DMA.
constexpr uint32_t Pad=(TileRows*S/2 < S*16*2 ? TileRows*S/2 : S*16*2);
auto padIndex=sums.ReinterpretCast<int64_t>();auto padValue=bm.ReinterpretCast<half>();
Duplicate(sums.ReinterpretCast<int32_t>(),int32_t(-1),Pad*2);Duplicate(padValue,half(0),Pad);PipeBarrier<PIPE_ALL>();
for(uint32_t p=offset;p<capacity;p+=Pad){uint32_t n=capacity-p;if(n>Pad)n=Pad;
DataCopyPad(go[p],padIndex,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(go[capacity+p],padIndex,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gv[p],padValue,DataCopyExtParams{1,n*2,0,0,0});}
PipeBarrier<PIPE_ALL>();
}
};


// while Cores 1..Owners-1 pad [SafeReserve, capacity) in a SINGLE DMA burst per array!
template<uint32_t Owners = 16u, uint32_t SafeReserve = 1024u>
class SingleJoinSparseKernel {
static constexpr uint32_t S = 512u;
static constexpr uint32_t Width = 16u;
static constexpr uint32_t Limit = SafeReserve;
static_assert(Limit == 1024u || Limit == 2048u, "Limit");
static_assert(Owners >= 2u, "Owners>=2");

template<typename T>
__aicore__ static inline __ubuf__ T *Ub(uint32_t b) { return reinterpret_cast<__ubuf__ T *>(uintptr_t(b)); }
__aicore__ static inline uint32_t FastCtz64(uint64_t x) { return 63u - uint32_t(clz(x & (0ull - x))); }
__aicore__ static inline void GM2UB_I64(__ubuf__ int64_t *dst, __gm__ int64_t *src, uint32_t n) {
if ((n & 3u) == 0u && ((uintptr_t(src) & 31u) == 0u)) copy_gm_to_ubuf((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_gm_to_ubuf_align_b32((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, n * 8u, 0, 0, 0, 0);
}
__aicore__ static inline void GM2UB_F16(__ubuf__ __fp16 *dst, __gm__ __fp16 *src, uint32_t n) {
if ((n & 15u) == 0u && ((uintptr_t(src) & 31u) == 0u)) copy_gm_to_ubuf((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, n * 2u, 0, 0, 0, 0);
}
__aicore__ static inline void BuildIota(__ubuf__ int32_t *dp, uint32_t n) {
for (uint32_t i = 0u; i < 8u; ++i) dp[i] = int32_t(i);
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_mask_norm();
set_vector_mask(0, 0xffull);       vadds(dp + 8,  dp, int32_t(8),  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffull);     vadds(dp + 16, dp, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull); vadds(dp + 32, dp, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
#pragma clang loop unroll(disable)
for (uint32_t s = 64u; s < n; s <<= 1) {
uint32_t c = (n - s < s) ? (n - s) : s;
vadds(dp + s, dp, int32_t(s), uint8_t((c + 63u) >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
__aicore__ static inline void GatherMaskU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *m, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vreducev2((__ubuf__ uint32_t *)dst, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)m, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ uint32_t *off, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vgather((__ubuf__ uint32_t *)dst, off, uint32_t(uintptr_t(src)), 8, 1);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherU16(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ uint32_t *off, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vgather((__ubuf__ uint16_t *)dst, off, uint32_t(uintptr_t(src)), 8, 1);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void RawSelectF32(__ubuf__ float *dst, __ubuf__ uint8_t *selMask,
__ubuf__ float *src0, __ubuf__ float *src1, __ubuf__ uint32_t *tmpAddr, uint32_t count) {
set_mask_count(); set_vector_mask(0, 8u);
vector_dup(tmpAddr, uint32_t(uintptr_t(selMask)), 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_cmpmask(tmpAddr);
pipe_barrier(PIPE_V);
set_vector_mask(0, count);
vsel(dst, src0, src1, 1, 1, 1, 1, 8, 8, 8, SELMODE::VSEL_TENSOR_TENSOR_MODE);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void PadTailF32(__ubuf__ float *buf, uint32_t cnt, uint32_t tile, float val) {
set_mask_norm();
if (cnt >= tile) { set_vector_mask(0, ~0ull); return; }
uint32_t b64 = cnt & ~63u, lo = cnt & 63u, end64 = b64 + 64u;
if (tile <= end64) {
uint32_t n = tile - cnt;
set_vector_mask(0, (n == 64u) ? ~0ull : (((1ull << n) - 1ull) << lo));
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
} else {
set_vector_mask(0, (~0ull) << lo);
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
uint32_t rem = tile - end64;
set_vector_mask(0, (rem == 64u) ? ~0ull : ((1ull << rem) - 1ull));
vector_dup(buf + end64, val, 1, 1, 1, 8, 0);
}
set_vector_mask(0, ~0ull);
}
__aicore__ static inline void Mrg4(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1,
__ubuf__ float *s2, __ubuf__ float *s3, uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t vb, uint8_t rep) {
__ubuf__ float *arr[4] = {s0, s1, s2, s3};
vmrgsort4(dst, arr, uint64_t(l0) | (uint64_t(l1)<<16) | (uint64_t(l2)<<32) | (uint64_t(l3)<<48), uint64_t(rep) | (uint64_t(vb & 0xFu)<<8));
}
__aicore__ static inline bool FastSortFloat(__ubuf__ float *sorted, __ubuf__ float *tmp,
__ubuf__ float *keys, __ubuf__ uint32_t *payload, uint32_t rep) {
vbitsort(tmp, keys, payload, uint8_t(rep));
if (rep <= 1u) return false;
pipe_barrier(PIPE_V);
const uint32_t tile = rep << 5;
const uint32_t full1 = rep >> 2, rem1 = rep & 3u;
if (full1) Mrg4(sorted, tmp, tmp + 64, tmp + 128, tmp + 192, 32, 32, 32, 32, 0xFu, uint8_t(full1));
if (rem1 > 1u) {
uint32_t off = full1 << 8;
Mrg4(sorted + off, tmp + off, tmp + off + 64u, tmp + off + (rem1 > 2u ? 128u : 0u), tmp + off, 32, 32, 32, 32, uint16_t((1u << rem1) - 1u), 1);
} else if (rem1 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(sorted + (full1 << 8)), (__ubuf__ void *)(tmp + (full1 << 8)), 0, 1, 8, 0, 0);
}
const uint32_t n1 = (rep + 3u) >> 2;
if (n1 <= 1u) return true;
pipe_barrier(PIPE_V);
const uint16_t last1 = uint16_t(tile - (n1 - 1u) * 128u);
const uint32_t full2 = (last1 == 128u) ? (n1 >> 2) : ((n1 - 1u) >> 2);
const uint32_t rem2 = n1 - (full2 << 2);
if (full2) Mrg4(tmp, sorted, sorted + 256, sorted + 512, sorted + 768, 128, 128, 128, 128, 0xFu, uint8_t(full2));
if (rem2 > 1u) {
uint32_t off = full2 << 10;
uint16_t ls[4] = {128, 128, 128, 128}; ls[rem2 - 1u] = last1;
Mrg4(tmp + off, sorted + off, sorted + off + 256u, sorted + off + (rem2 > 2u ? 512u : 0u), sorted + off + (rem2 > 3u ? 768u : 0u), ls[0], ls[1], ls[2], ls[3], uint16_t((1u << rem2) - 1u), 1);
} else if (rem2 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(tmp + (full2 << 10)), (__ubuf__ void *)(sorted + (full2 << 10)), 0, 1, uint16_t(last1 >> 2), 0, 0);
}
const uint32_t n2 = (n1 + 3u) >> 2;
if (n2 <= 1u) return false;
pipe_barrier(PIPE_V);
const uint16_t last2 = uint16_t(tile - (n2 - 1u) * 512u);
uint16_t ls[4] = {512, 512, 512, 512}; ls[n2 - 1u] = last2;
Mrg4(sorted, tmp, tmp + 1024u, tmp + (n2 > 2u ? 2048u : 0u), tmp + (n2 > 3u ? 3072u : 0u), ls[0], ls[1], ls[2], ls[3], uint16_t((1u << n2) - 1u), 1);
return true;
}
__aicore__ static inline void ExtractKV(__ubuf__ float *k, __ubuf__ uint32_t *v, __ubuf__ float *s, uint32_t rep32) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vreducev2((__ubuf__ uint32_t *)k, (__ubuf__ uint32_t *)s, (__ubuf__ uint32_t *)s, uint8_t(rep32), 1, 1, 8, 0);
vreducev2(v, (__ubuf__ uint32_t *)s, (__ubuf__ uint32_t *)s, uint8_t(rep32), 1, 2, 8, 0);
}

public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outIndex, GM_ADDR outValue, const __gm__ SpspmmTilingData &t) {
ICachePreLoad(4);
const uint32_t owner = GetBlockIdx();
const uint32_t capacity = uint32_t(t.u);
auto gIdx = (__gm__ int64_t *)outIndex;
auto gVal = (__gm__ __fp16 *)outValue;

if (owner != 0u) {
if (SafeReserve < capacity) {
constexpr uint32_t PadChunk = (Owners >= 18u) ? 13312u : 16640u; // 13312*10 = 133120 B << 192 KiB -> 1 burst per array!
auto padIdx = Ub<int64_t>(512u);
auto padVal = Ub<__fp16>(512u + PadChunk * 8u);
set_mask_norm();
set_vector_mask(0, ~0ull);
constexpr uint32_t pHalf = PadChunk >> 6;
if constexpr (pHalf <= 255u) {
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t(pHalf), 1, 1, 8, 0);
vector_dup((__ubuf__ int32_t *)padIdx + pHalf * 64u, int32_t(-1), uint8_t(pHalf), 1, 1, 8, 0);
} else {
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), 200, 1, 1, 8, 0);
vector_dup((__ubuf__ int32_t *)padIdx + 200u * 64u, int32_t(-1), 200, 1, 1, 8, 0);
vector_dup((__ubuf__ int32_t *)padIdx + 400u * 64u, int32_t(-1), uint8_t((PadChunk >> 5) - 400u), 1, 1, 8, 0);
}
set_vector_mask(~0ull, ~0ull);
vector_dup(padVal, __fp16(0.0f), uint8_t(PadChunk >> 7), 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
const uint32_t span = capacity - SafeReserve;
const uint32_t r = owner - 1u;
constexpr uint32_t PC = Owners - 1u;
uint32_t pb = (r == 0u) ? SafeReserve : ((SafeReserve + uint32_t(uint64_t(span) * r / PC) + 15u) & ~15u);
uint32_t pe = (r + 1u == PC) ? capacity : ((SafeReserve + uint32_t(uint64_t(span) * (r + 1u) / PC) + 15u) & ~15u);
if (pb > capacity) pb = capacity;
if (pe > capacity) pe = capacity;
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
const bool colAl = (capacity & 3u) == 0u;
uint32_t pos = pb;
const uint32_t alignedEnd = pos + ((pe - pos) & ~15u);
while (pos < alignedEnd) {
uint32_t n = (alignedEnd - pos < PadChunk) ? (alignedEnd - pos) : PadChunk;
copy_ubuf_to_gm((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if (colAl) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 4), 0, 0);
pos += n;
}
if (pos < pe) {
uint32_t n = pe - pos;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
}
}
CrossCoreSetFlag<0, PIPE_MTE3>(5);
CrossCoreWaitFlag<>(5);
pipe_barrier(PIPE_ALL);
return true;
}

// ===== Core 0: pure-vector single-core SpGEMM + pad [local, min(SafeReserve, capacity)) =====
const uint32_t e1 = uint32_t(t.e1), e2 = uint32_t(t.e2);
if (e1 > S || e2 > S || t.m > S || t.k > S || t.n > S) {
CrossCoreSetFlag<0, PIPE_MTE3>(5); CrossCoreWaitFlag<>(5); pipe_barrier(PIPE_ALL); return false;
}
auto ord       = Ub<int32_t>(512u);                  // 32 KB (8192 int32)
auto padIdx0   = Ub<int64_t>(33280u);                // 16 KB (2048 int64)
auto padVal0   = Ub<__fp16>(49664u);                 // 4 KB (2048 fp16)
auto baseTbl   = Ub<uint32_t>(53760u);               // 2 KB
auto maskTbl16 = Ub<uint16_t>(55808u);               // 1 KB
auto sColF     = Ub<float>(56832u);                  // 2 KB
auto sVal      = Ub<float>(58880u);                  // 2 KB
auto aRowF     = Ub<float>(60928u);                  // 2 KB
auto ac32      = Ub<int32_t>(62976u);                // 2 KB
auto av32      = Ub<float>(65024u);                  // 2 KB
auto aMask16   = Ub<uint16_t>(67072u);               // 1 KB
auto aBase4    = Ub<uint32_t>(68096u);               // 2 KB
// Scratch starts at 70144 (126,464 B free!)
auto br        = Ub<int64_t>(70144u);                // 8 KB (coalesced br+bc)
auto bcBuf     = Ub<int64_t>(78336u);                // 4 KB
auto bv        = Ub<__fp16>(82432u);                 // 1 KB
auto ar        = Ub<int64_t>(83456u);                // 8 KB (coalesced ar+ac)
auto acBuf     = Ub<int64_t>(91648u);                // 4 KB
auto av        = Ub<__fp16>(95744u);                 // 1 KB

auto gia = (__gm__ int64_t *)ia; auto gva = (__gm__ __fp16 *)va;
auto gib = (__gm__ int64_t *)ib; auto gvb = (__gm__ __fp16 *)vb;
const bool coalB = (e2 & 3u) == 0u;
const bool coalA = (e1 & 3u) == 0u;
auto bc = coalB ? (br + e2) : bcBuf;
auto ac = coalA ? (ar + e1) : acBuf;

if (e2) {
if (coalB) GM2UB_I64(br, gib, e2 * 2u);
else { GM2UB_I64(br, gib, e2); GM2UB_I64(bcBuf, gib + e2, e2); }
GM2UB_F16(bv, gvb, e2);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
if (e1) {
if (coalA) GM2UB_I64(ar, gia, e1 * 2u);
else { GM2UB_I64(ar, gia, e1); GM2UB_I64(acBuf, gia + e1, e1); }
GM2UB_F16(av, gva, e1);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

BuildIota(ord, 8192u);
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup((__ubuf__ int32_t *)baseTbl, int32_t(0), 8, 1, 1, 8, 0);
vector_dup((__ubuf__ int32_t *)maskTbl16, int32_t(0), 4, 1, 1, 8, 0);
vector_dup((__ubuf__ int32_t *)padIdx0, int32_t(-1), uint8_t((SafeReserve * 2u) >> 6), 1, 1, 8, 0);
set_vector_mask(~0ull, ~0ull);
vector_dup(padVal0, __fp16(0.0f), uint8_t(SafeReserve >> 7), 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

bool bad = false;
uint32_t nprod = 0u;
if (e1 && e2) {
auto br32       = Ub<int32_t>(96768u);               // 2 KB
auto bc32       = Ub<int32_t>(98816u);               // 2 KB
auto bv32       = Ub<float>(100864u);                // 2 KB
auto bKeyF      = Ub<float>(102912u);                // 2 KB
auto bSorted    = Ub<float>(104960u);                // 4 KB
auto bTmp       = Ub<float>(109056u);                // 4 KB
auto bOrd       = Ub<uint32_t>(113152u);             // 2 KB
auto bDupIdx    = Ub<int32_t>(115200u);              // 2 KB
auto bPrevF     = Ub<float>(117248u);                // 2 KB
auto bSortedRow = Ub<int32_t>(119296u);              // 2 KB
auto bDiff      = Ub<uint8_t>(121344u);              // 256 B
auto bcF        = Ub<float>(121600u);                // 2 KB
auto ar32       = Ub<int32_t>(123648u);              // 2 KB

const uint32_t tileB = (e2 + 31u) & ~31u, rndB = (e2 + 63u) & ~63u;
const uint8_t rb32 = uint8_t((e2 + 31u) >> 5), rb64 = uint8_t(rndB >> 6);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
set_mask_norm(); set_vector_mask(0, 0xffffffffull);
vconv_s642s32(br32, br, rb32, 1, 1, 4, 8);
vconv_s642s32(bc32, bc, rb32, 1, 1, 4, 8);
set_vector_mask(0, ~0ull);
vconv_f162f32(bv32, bv, rb64, 1, 1, 8, 4);
vadds(bDupIdx, ord, int32_t(-1), rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_s322f32(bKeyF, br32, rb64, 1, 1, 8, 8);
vconv_s322f32(bcF, bc32, rb64, 1, 1, 8, 8);
vmaxs(bDupIdx, bDupIdx, int32_t(0), rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
PadTailF32(bKeyF, e2, tileB, -1.0f);
vshl((__ubuf__ uint32_t *)bDupIdx, (__ubuf__ uint32_t *)bDupIdx, 2u, rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
bool inS = FastSortFloat(bSorted, bTmp, bKeyF, (__ubuf__ uint32_t *)ord, tileB >> 5);
pipe_barrier(PIPE_V);
ExtractKV(bKeyF, bOrd, inS ? bSorted : bTmp, tileB >> 5);
pipe_barrier(PIPE_V);
auto runPos = Ub<uint32_t>(125696u);
auto runRow = Ub<uint32_t>(127744u);
GatherU32(bPrevF, bKeyF, (__ubuf__ uint32_t *)bDupIdx, rndB);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(bOrd, bOrd, 2u, rb64, 1, 1, 8, 8);
vconv_f322s32r(bSortedRow, bKeyF, rb64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0, 1ull);
vector_dup(bPrevF, -2.0f, 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
vcmpv_ne(bDiff, bPrevF, bKeyF, rb64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
GatherMaskU32(runPos, ord, bDiff, e2);
GatherMaskU32(runRow, bSortedRow, bDiff, e2);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);

// Overlap B column/value permute + A conversion with V->S wait!
GatherU32(sColF, bcF, bOrd, e2);
GatherU32(sVal, bv32, bOrd, e2);
const uint32_t rndA = (e1 + 63u) & ~63u;
const uint8_t ra32 = uint8_t((e1 + 31u) >> 5), ra64 = uint8_t(rndA >> 6);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
set_mask_norm(); set_vector_mask(0, 0xffffffffull);
vconv_s642s32(ar32, ar, ra32, 1, 1, 4, 8);
vconv_s642s32(ac32, ac, ra32, 1, 1, 4, 8);
set_vector_mask(0, ~0ull);
vconv_f162f32(av32, av, ra64, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_s322f32(aRowF, ar32, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmuls(aRowF, aRowF, -512.0f, ra64, 1, 1, 8, 8);

wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t nRuns = uint32_t(GetGatherMaskRemainCount());
runPos[nRuns] = e2;
__ubuf__ uint32_t * __restrict__ btP = baseTbl;
__ubuf__ uint16_t * __restrict__ mtP = maskTbl16;
const __ubuf__ uint64_t * __restrict__ rp64P = reinterpret_cast<const __ubuf__ uint64_t *>(runPos);
const __ubuf__ uint64_t * __restrict__ rr64P = reinterpret_cast<const __ubuf__ uint64_t *>(runRow);
uint32_t overW = 0u, k = 0u;
if (nRuns >= 8u) {
uint64_t pq0 = rp64P[0], pq1 = rp64P[1], pq2 = rp64P[2], pq3 = rp64P[3];
uint64_t rq0 = rr64P[0], rq1 = rr64P[1], rq2 = rr64P[2], rq3 = rr64P[3];
#define RUN_STEP8(P8) do { const uint32_t p0=uint32_t(pq0),p1=uint32_t(pq0>>32),p2=uint32_t(pq1),p3=uint32_t(pq1>>32); const uint32_t p4=uint32_t(pq2),p5=uint32_t(pq2>>32),p6=uint32_t(pq3),p7=uint32_t(pq3>>32); const uint32_t r0=uint32_t(rq0),r1=uint32_t(rq0>>32),r2=uint32_t(rq1),r3=uint32_t(rq1>>32); const uint32_t r4=uint32_t(rq2),r5=uint32_t(rq2>>32),r6=uint32_t(rq3),r7=uint32_t(rq3>>32); const uint32_t l0=p1-p0,l1=p2-p1,l2=p3-p2,l3=p4-p3,l4=p5-p4,l5=p6-p5,l6=p7-p6,l7=(P8)-p7; overW|=uint32_t(l0>Width)|uint32_t(l1>Width)|uint32_t(l2>Width)|uint32_t(l3>Width)|uint32_t(l4>Width)|uint32_t(l5>Width)|uint32_t(l6>Width)|uint32_t(l7>Width); btP[r0]=p0<<2;btP[r1]=p1<<2;btP[r2]=p2<<2;btP[r3]=p3<<2;btP[r4]=p4<<2;btP[r5]=p5<<2;btP[r6]=p6<<2;btP[r7]=p7<<2; mtP[r0]=uint16_t((1u<<l0)-1u);mtP[r1]=uint16_t((1u<<l1)-1u);mtP[r2]=uint16_t((1u<<l2)-1u);mtP[r3]=uint16_t((1u<<l3)-1u); mtP[r4]=uint16_t((1u<<l4)-1u);mtP[r5]=uint16_t((1u<<l5)-1u);mtP[r6]=uint16_t((1u<<l6)-1u);mtP[r7]=uint16_t((1u<<l7)-1u); } while(0)
for (; k + 16u <= nRuns; k += 8u) {
const uint32_t hi = (k + 8u) >> 1;
const uint64_t npq0 = rp64P[hi], npq1 = rp64P[hi+1u], npq2 = rp64P[hi+2u], npq3 = rp64P[hi+3u];
const uint64_t nrq0 = rr64P[hi], nrq1 = rr64P[hi+1u], nrq2 = rr64P[hi+2u], nrq3 = rr64P[hi+3u];
RUN_STEP8(uint32_t(npq0));
pq0=npq0;pq1=npq1;pq2=npq2;pq3=npq3;rq0=nrq0;rq1=nrq1;rq2=nrq2;rq3=nrq3;
}
RUN_STEP8(runPos[k + 8u]);
#undef RUN_STEP8
k += 8u;
}
for (; k < nRuns; ++k) {
const uint32_t p0 = runPos[k], p1 = runPos[k + 1u], r0 = runRow[k], l0 = p1 - p0;
overW |= uint32_t(l0 > Width);
btP[r0] = p0 << 2; mtP[r0] = uint16_t((1u << l0) - 1u);
}
if (overW) bad = true;

if (!bad) {
auto keysF      = Ub<float>(70144u);                 // 8 KB
auto prods      = Ub<float>(78336u);                 // 8 KB
auto compactOrd = Ub<uint32_t>(86528u);              // 8 KB
auto ref        = Ub<uint32_t>(94720u);              // 8 KB
auto lane       = Ub<uint32_t>(102912u);             // 8 KB
auto coeff      = Ub<float>(111104u);                // 8 KB
auto outRowF    = Ub<float>(119296u);                // 8 KB
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl(ref, (__ubuf__ uint32_t *)ac32, 2u, ra64, 1, 1, 8, 8);
vshl(lane, (__ubuf__ uint32_t *)ac32, 1u, ra64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
GatherU16(aMask16, maskTbl16, lane, e1);
GatherU32(aBase4, baseTbl, ref, e1);
pipe_barrier(PIPE_V);
GatherMaskU32(compactOrd, ord, aMask16, e1 * Width);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
nprod = uint32_t(GetGatherMaskRemainCount());
if (nprod > Limit) {
bad = true;
} else if (nprod > 0u) {
const uint8_t rp64 = uint8_t((nprod + 63u) >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshr(ref, compactOrd, 4u, rp64, 1, 1, 8, 8, false);
vshl(lane, compactOrd, 28u, rp64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(ref, ref, 2u, rp64, 1, 1, 8, 8);
vshr(lane, lane, 26u, rp64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
GatherU32(compactOrd, aBase4, ref, nprod);
GatherU32(coeff, av32, ref, nprod);
GatherU32(outRowF, aRowF, ref, nprod);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd((__ubuf__ int32_t *)compactOrd, (__ubuf__ int32_t *)compactOrd, (__ubuf__ int32_t *)lane, rp64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
auto inColF = (__ubuf__ float *)ref;
auto inValF = (__ubuf__ float *)lane;
GatherU32(inColF, sColF, compactOrd, nprod);
GatherU32(inValF, sVal, compactOrd, nprod);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vmul(prods, coeff, inValF, rp64, 1, 1, 1, 8, 8, 8);
vsub(keysF, outRowF, inColF, rp64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
} else {
if (e2) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if (e1) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

if (bad) {
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
CrossCoreSetFlag<0, PIPE_MTE3>(5);
CrossCoreWaitFlag<>(5);
set_mask_norm(); set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return false;
}

uint32_t local = 0u;
const uint32_t padEnd = (SafeReserve < capacity) ? SafeReserve : capacity;
uint32_t remPadEnd = padEnd;
CrossCoreSetFlag<0, PIPE_MTE3>(5);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
{
const uint32_t epBeg = (nprod + 15u) & ~15u;
const uint32_t epEnd = padEnd & ~15u;
if (epBeg < epEnd) {
uint32_t n = epEnd - epBeg;
copy_ubuf_to_gm((__gm__ void *)(gIdx + epBeg), (__ubuf__ void *)padIdx0, 0, 1, uint16_t(n >> 2), 0, 0);
if ((capacity & 3u) == 0u) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + epBeg), (__ubuf__ void *)padIdx0, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + epBeg), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gVal + epBeg), (__ubuf__ void *)padVal0, 0, 1, uint16_t(n >> 4), 0, 0);
if (epEnd < padEnd) {
uint32_t tn = padEnd - epEnd;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + epEnd), (__ubuf__ void *)padIdx0, 0, 1, tn * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + epEnd), (__ubuf__ void *)padIdx0, 0, 1, tn * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + epEnd), (__ubuf__ void *)padVal0, 0, 1, tn * 2u, 0, 0, 0, 0);
}
remPadEnd = epBeg;
}
}
if (nprod > 0u) {
auto keysF    = Ub<float>(70144u);                   // 8 KB
auto prods    = Ub<float>(78336u);                   // 8 KB
auto sortKey  = Ub<float>(86528u);                   // 8 KB
auto numbers  = Ub<float>(94720u);                   // 8 KB
auto prevF    = Ub<float>(102912u);                  // 8 KB
auto sorted   = Ub<float>(111104u);                  // 16 KB
auto sortTmp  = Ub<float>(127488u);                  // 16 KB
auto dupIdx   = Ub<int32_t>(143872u);                // 8 KB
auto same     = Ub<uint8_t>(152064u);                // 512 B
auto dup2Mask = Ub<uint8_t>(152576u);                // 512 B
auto dupMask  = Ub<uint32_t>(153088u);               // 512 B
auto endMask  = Ub<uint32_t>(153600u);               // 512 B
auto tmpSel   = Ub<uint32_t>(154112u);               // 64 B

const uint32_t tile = (nprod + 31u) & ~31u, rounded = (nprod + 63u) & ~63u;
const uint8_t rr64 = uint8_t(rounded >> 6);
PadTailF32(keysF, nprod, tile, -1.0e9f);
vadds(dupIdx, ord, int32_t(-1), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIdx, dupIdx, int32_t(0), rr64, 1, 1, 8, 8);
bool inS = FastSortFloat(sorted, sortTmp, keysF, (__ubuf__ uint32_t *)prods, tile >> 5);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl((__ubuf__ uint32_t *)dupIdx, (__ubuf__ uint32_t *)dupIdx, 2u, rr64, 1, 1, 8, 8);
ExtractKV(sortKey, (__ubuf__ uint32_t *)numbers, inS ? sorted : sortTmp, tile >> 5);
pipe_barrier(PIPE_V);
GatherU32(prevF, sortKey, (__ubuf__ uint32_t *)dupIdx, rounded);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpv_eq(same, prevF, sortKey, rr64, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);

auto left = sorted, pair = sorted + Limit, stage = sortTmp;
GatherU32(left, numbers, (__ubuf__ uint32_t *)dupIdx, nprod);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, numbers, rr64, 1, 1, 1, 8, 8, 8);
vadds(dupIdx, dupIdx, int32_t(-4), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIdx, dupIdx, int32_t(0), rr64, 1, 1, 8, 8);

wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
auto bm = reinterpret_cast<__ubuf__ uint64_t *>(same);
auto d2p = reinterpret_cast<__ubuf__ uint64_t *>(dup2Mask);
auto dups = reinterpret_cast<__ubuf__ uint64_t *>(dupMask);
auto last = reinterpret_cast<__ubuf__ uint64_t *>(endMask);
const uint32_t words = rounded >> 6;
bm[0] &= ~1ull;
if (nprod & 63u) bm[words - 1u] &= (1ull << (nprod & 63u)) - 1ull;
uint64_t anyDup = 0ull, anyD2 = 0ull, prior2 = 0ull;
for (uint32_t w = 0u; w < words; ++w) {
uint64_t d = bm[w];
uint64_t after = (w + 1u < words) ? bm[w + 1u] : 0ull;
uint64_t prior = w ? bm[w - 1u] : 0ull;
uint64_t m = ~((d >> 1) | (after << 63));
if (w + 1u == words && (nprod & 63u)) m &= (1ull << (nprod & 63u)) - 1ull;
uint64_t d2 = d & ((d << 1) | (prior >> 63));
uint64_t dw = d2 & ((d2 << 2) | (prior2 >> 62));
prior2 = d2; d2p[w] = d2; dups[w] = dw; anyD2 |= d2; anyDup |= dw; last[w] = m;
local += uint32_t(GetBitCount<1>(m));
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
RawSelectF32(stage, same, pair, numbers, tmpSel, nprod);
pipe_barrier(PIPE_V);
auto finalS = stage;
if (anyD2) {
GatherU32(left, stage, (__ubuf__ uint32_t *)dupIdx, nprod);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, stage, rr64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
finalS = prevF;
RawSelectF32(finalS, dup2Mask, pair, stage, tmpSel, nprod);
pipe_barrier(PIPE_V);
}
if (anyDup) set_flag(PIPE_V, PIPE_S, EVENT_ID0);
GatherMaskU32(prods, sortKey, endMask, nprod);
if (anyDup) {
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
for (uint32_t w = 0u; w < words; ++w) {
uint64_t dw = dups[w];
while (dw) { uint32_t p = (w << 6) + FastCtz64(dw); dw &= dw - 1ull; finalS[p] = finalS[p - 1u] + numbers[p]; }
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
}
GatherMaskU32(keysF, finalS, endMask, nprod);
pipe_barrier(PIPE_V);

auto outRow = Ub<int32_t>(86528u);                   // 8 KB
auto outCol = Ub<int32_t>(94720u);                   // 8 KB
auto ri     = Ub<int64_t>(102912u);                  // 16 KB
auto ci     = Ub<int64_t>(119296u);                  // 16 KB
auto oval   = Ub<__fp16>(135680u);                   // 4 KB
const uint8_t rl64 = uint8_t((local + 63u) >> 6), rl32 = uint8_t((local + 31u) >> 5);
set_mask_norm(); set_vector_mask(0, ~0ull);
vabs(prods, prods, rl64, 1, 1, 8, 8);
vconv_f322f16r(oval, keysF, rl64, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r((__ubuf__ int32_t *)prods, prods, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)outRow, (__ubuf__ uint32_t *)prods, 9u, rl64, 1, 1, 8, 8, false);
vshl((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)prods, 23u, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)outCol, 23u, rl64, 1, 1, 8, 8, false);
set_vector_mask(0, 0xffffffffull);
vconv_s322s64(ri, outRow, rl32, 1, 1, 8, 4);
vconv_s322s64(ci, outCol, rl32, 1, 1, 8, 4);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b32((__gm__ void *)gIdx, (__ubuf__ void *)ri, 0, 1, local * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity), (__ubuf__ void *)ci, 0, 1, local * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)gVal, (__ubuf__ void *)oval, 0, 1, local * 2u, 0, 0, 0, 0);
}

if (local < remPadEnd) {
uint32_t pos = local;
const uint32_t lead = (16u - (pos & 15u)) & 15u;
if (lead && pos < remPadEnd) {
uint32_t n = (remPadEnd - pos < lead) ? (remPadEnd - pos) : lead;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal0, 0, 1, n * 2u, 0, 0, 0, 0);
pos += n;
}
if (pos < remPadEnd) {
uint32_t alEnd = pos + ((remPadEnd - pos) & ~15u);
if (pos < alEnd) {
uint32_t n = alEnd - pos;
copy_ubuf_to_gm((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx0, 0, 1, uint16_t(n >> 2), 0, 0);
if ((capacity & 3u) == 0u) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx0, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal0, 0, 1, uint16_t(n >> 4), 0, 0);
pos = alEnd;
}
if (pos < remPadEnd) {
uint32_t n = remPadEnd - pos;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx0, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal0, 0, 1, n * 2u, 0, 0, 0, 0);
}
}
}
CrossCoreWaitFlag<>(5);
set_mask_norm(); set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return true;
}
};


// Eliminates scalar overhead of v4 (17.01 us, sca=9.62 us):
//  1. Zero TPipe / TBuf / GlobalTensor / AllocEventID wrappers (direct UB pointers + raw CCE).
//  2. Single-pass exact B-order linked list (head/tail/nextB) — removes uniqK, counting pass,
//     prefix-sum pass, and bCsr packing pass!
//  3. Store-only first-touch rowSums (zero Duplicate(sums)!) + rowDeg[] + rowWordMask[]
//     (cuts uint64_t bitmap scalar UB reads ~24x: from ~288 to ~12!).
//  4. PadElems=4096 raw copy_ubuf_to_gm cuts PadRange loop to ~2 iterations/core!
// Also supports PadElems=8192 (2 bursts/core!), early CrossCoreSetFlag(5) right after popcount(endMask),
// and single 3-DMA contiguous writeback across all owned rows! 100% zero-workspace, 0-ULP exact FP32 accum.
template<uint32_t Owners = 20u, uint32_t Groups = 4u, uint32_t SlotG = 96u, uint32_t Chunk = 1600u,
         uint32_t PadElems = 8192u, uint32_t EarlyCap = 4096u, uint32_t Limit = 1024u, bool LatePadDup = false, bool EarlyBitsS = false>
class SkewedVecSparseKernel {
static_assert((Owners % Groups) == 0u, "Owners % Groups");
static_assert((SlotG & 15u) == 0u, "SlotG 16-aligned");
static_assert((Chunk & 63u) == 0u && Chunk <= 2048u, "Chunk");
static_assert((Limit & 127u) == 0u && Limit <= 2048u, "Limit");
static constexpr uint32_t CPG = Owners / Groups;
static constexpr uint32_t S = 512u;
static constexpr uint32_t ACap = 128u;
static constexpr uint32_t TotalStage = Owners * SlotG;
static constexpr uint32_t StagePad = (TotalStage + 127u) & ~127u;
static constexpr uint32_t SlotTot = Groups * SlotG;
static constexpr uint32_t SlotTotPad = (SlotTot + 127u) & ~127u;
static constexpr uint32_t TileRows = (ACap + Owners - 1u) / Owners;
static constexpr uint32_t BitsGStride = (((Chunk + 7u) >> 3) + 31u) & ~31u;

static constexpr uint32_t OFF_AKEY   = 512u;
static constexpr uint32_t OFF_AVAL   = OFF_AKEY + ACap * 4u;
static constexpr uint32_t OFF_GNEED  = OFF_AVAL + ACap * 2u;
static constexpr uint32_t OFF_CNT    = OFF_GNEED + S * 4u;
static constexpr uint32_t BitsRaw    = ((StagePad > Chunk ? StagePad : Chunk) + 7u) >> 3;
static constexpr uint32_t BitsBytes  = ((BitsRaw < 256u ? 256u : BitsRaw) + 63u) & ~31u;
static constexpr uint32_t OFF_BITS   = OFF_CNT + ((Owners + 1u) * 32u);
static constexpr uint32_t OFF_BITSG  = OFF_BITS + BitsBytes;
static constexpr uint32_t OFF_CONSTG = OFF_BITSG + Groups * BitsGStride;
static constexpr uint32_t OFF_RIDS   = OFF_CONSTG + ((Groups > 1u) ? (Groups * 256u) : 0u);
static constexpr uint32_t OFF_SLOTK  = OFF_RIDS + ((TileRows * 4u + 31u) & ~31u);
static constexpr uint32_t OFF_SLOTC  = OFF_SLOTK + SlotTotPad * 2u;
static constexpr uint32_t OFF_SLOTV  = OFF_SLOTC + SlotTotPad * 2u;
static constexpr uint32_t OFF_ORD    = OFF_SLOTV + SlotTotPad * 2u;
static constexpr uint32_t OFF_KEYSF  = OFF_ORD + Limit * 4u;
static constexpr uint32_t OFF_PRODS  = OFF_KEYSF + (Limit + 64u) * 4u;
static constexpr uint32_t OFF_PADIDX = OFF_PRODS + (Limit + 64u) * 4u;
static constexpr uint32_t OFF_PADVAL = OFF_PADIDX + PadElems * 8u;
static constexpr uint32_t OFF_SHARED = OFF_PADVAL + PadElems * 2u;
// Shared region:
//   Phase 1: Chunk * 26 B (41,600 B for Chunk=1600)
//   Phase 2: stageK/C/V (StagePad*6) + pkC[2]/pkV[2] (StagePad*8) + tmpR(S*4) + inColF(S*4)
//   Phase 3 (Sort+Dedup): sortKey(4L)+numbers(4L)+prevF(4L)+sorted(8L)+sortTmp(8L)+dupIdx(4L)+masks(2048) = 32L+2048 (34,816 B for L=1024)
//   Phase 4 (Emit): outRow(4L)+outCol(4L)+ri(8L)+ci(8L)+oval(2L) = 26L (26,624 B for L=1024)
static constexpr uint32_t P1Bytes = Chunk * 26u;
static constexpr uint32_t P2Bytes = StagePad * 14u + S * 8u;
static constexpr uint32_t P3Bytes = Limit * 32u + 2048u;
static constexpr uint32_t S0 = (P1Bytes > P2Bytes) ? P1Bytes : P2Bytes;
static constexpr uint32_t SharedBytes = (S0 > P3Bytes) ? S0 : P3Bytes;
static_assert(OFF_SHARED + SharedBytes <= 196608u, "SkewedVecSparseKernel UB exceeds 192 KiB");

template<typename T>
__aicore__ static inline __ubuf__ T *Ub(uint32_t byteOff) { return reinterpret_cast<__ubuf__ T *>(uintptr_t(byteOff)); }
__aicore__ static inline uint32_t FastCtz64(uint64_t x) { return 63u - uint32_t(clz(x & (0ull - x))); }
__aicore__ static inline void GM2UB_I64(__ubuf__ int64_t *dst, __gm__ int64_t *src, uint32_t n) {
if ((n & 3u) == 0u && ((uintptr_t(src) & 31u) == 0u)) copy_gm_to_ubuf((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_gm_to_ubuf_align_b32((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, n * 8u, 0, 0, 0, 0);
}
__aicore__ static inline void GM2UB_F16(__ubuf__ __fp16 *dst, __gm__ __fp16 *src, uint32_t n) {
if ((n & 15u) == 0u && ((uintptr_t(src) & 31u) == 0u)) copy_gm_to_ubuf((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, uint16_t(n >> 4), 0, 0);
else copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst, (__gm__ void *)src, 0, 1, n * 2u, 0, 0, 0, 0);
}
__aicore__ static inline void GatherMaskU16(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *m, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vreducev2((__ubuf__ uint16_t *)dst, (__ubuf__ uint16_t *)src, (__ubuf__ uint16_t *)m, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherMaskU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ void *m, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vreducev2((__ubuf__ uint32_t *)dst, (__ubuf__ uint32_t *)src, (__ubuf__ uint32_t *)m, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void GatherU32(__ubuf__ void *dst, __ubuf__ void *src, __ubuf__ uint32_t *off, uint32_t n) {
set_mask_count(); set_vector_mask(0, n);
vgather((__ubuf__ uint32_t *)dst, off, uint32_t(uintptr_t(src)), 8, 1);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void RawSelectF32(__ubuf__ float *dst, __ubuf__ uint8_t *selMask,
__ubuf__ float *src0, __ubuf__ float *src1, __ubuf__ uint32_t *tmpAddr, uint32_t count) {
set_mask_count(); set_vector_mask(0, 8u);
vector_dup(tmpAddr, uint32_t(uintptr_t(selMask)), 1, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_cmpmask(tmpAddr);
pipe_barrier(PIPE_V);
set_vector_mask(0, count);
vsel(dst, src0, src1, 1, 1, 1, 1, 8, 8, 8, SELMODE::VSEL_TENSOR_TENSOR_MODE);
set_mask_norm(); set_vector_mask(0, ~0ull);
}
__aicore__ static inline void PadTailF32(__ubuf__ float *buf, uint32_t cnt, uint32_t tile, float val) {
set_mask_norm();
if (cnt >= tile) { set_vector_mask(0, ~0ull); return; }
uint32_t b64 = cnt & ~63u, lo = cnt & 63u, end64 = b64 + 64u;
if (tile <= end64) {
uint32_t n = tile - cnt;
set_vector_mask(0, (n == 64u) ? ~0ull : (((1ull << n) - 1ull) << lo));
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
} else {
set_vector_mask(0, (~0ull) << lo);
vector_dup(buf + b64, val, 1, 1, 1, 8, 0);
uint32_t rem = tile - end64;
set_vector_mask(0, (rem == 64u) ? ~0ull : ((1ull << rem) - 1ull));
vector_dup(buf + end64, val, 1, 1, 1, 8, 0);
}
set_vector_mask(0, ~0ull);
}
__aicore__ static inline void Mrg4(__ubuf__ float *dst, __ubuf__ float *s0, __ubuf__ float *s1,
__ubuf__ float *s2, __ubuf__ float *s3, uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t vb, uint8_t rep) {
__ubuf__ float *arr[4] = {s0, s1, s2, s3};
vmrgsort4(dst, arr, uint64_t(l0) | (uint64_t(l1)<<16) | (uint64_t(l2)<<32) | (uint64_t(l3)<<48), uint64_t(rep) | (uint64_t(vb & 0xFu)<<8));
}
__aicore__ static inline bool FastSortFloat(__ubuf__ float *sorted, __ubuf__ float *tmp,
__ubuf__ float *keys, __ubuf__ uint32_t *payload, uint32_t rep) {
vbitsort(tmp, keys, payload, uint8_t(rep));
if (rep <= 1u) return false;
pipe_barrier(PIPE_V);
const uint32_t tile = rep << 5;
const uint32_t full1 = rep >> 2, rem1 = rep & 3u;
if (full1) Mrg4(sorted, tmp, tmp + 64, tmp + 128, tmp + 192, 32, 32, 32, 32, 0xFu, uint8_t(full1));
if (rem1 > 1u) {
uint32_t off = full1 << 8;
Mrg4(sorted + off, tmp + off, tmp + off + 64u, tmp + off + (rem1 > 2u ? 128u : 0u), tmp + off, 32, 32, 32, 32, uint16_t((1u << rem1) - 1u), 1);
} else if (rem1 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(sorted + (full1 << 8)), (__ubuf__ void *)(tmp + (full1 << 8)), 0, 1, 8, 0, 0);
}
const uint32_t n1 = (rep + 3u) >> 2;
if (n1 <= 1u) return true;
pipe_barrier(PIPE_V);
const uint16_t last1 = uint16_t(tile - (n1 - 1u) * 128u);
const uint32_t full2 = (last1 == 128u) ? (n1 >> 2) : ((n1 - 1u) >> 2);
const uint32_t rem2 = n1 - (full2 << 2);
if (full2) Mrg4(tmp, sorted, sorted + 256, sorted + 512, sorted + 768, 128, 128, 128, 128, 0xFu, uint8_t(full2));
if (rem2 > 1u) {
uint32_t off = full2 << 10;
uint16_t ls[4] = {128, 128, 128, 128}; ls[rem2 - 1u] = last1;
Mrg4(tmp + off, sorted + off, sorted + off + 256u, sorted + off + (rem2 > 2u ? 512u : 0u), sorted + off + (rem2 > 3u ? 768u : 0u), ls[0], ls[1], ls[2], ls[3], uint16_t((1u << rem2) - 1u), 1);
} else if (rem2 == 1u) {
copy_ubuf_to_ubuf((__ubuf__ void *)(tmp + (full2 << 10)), (__ubuf__ void *)(sorted + (full2 << 10)), 0, 1, uint16_t(last1 >> 2), 0, 0);
}
const uint32_t n2 = (n1 + 3u) >> 2;
if (n2 <= 1u) return false;
pipe_barrier(PIPE_V);
const uint16_t last2 = uint16_t(tile - (n2 - 1u) * 512u);
uint16_t ls[4] = {512, 512, 512, 512}; ls[n2 - 1u] = last2;
Mrg4(sorted, tmp, tmp + 1024u, tmp + (n2 > 2u ? 2048u : 0u), tmp + (n2 > 3u ? 3072u : 0u), ls[0], ls[1], ls[2], ls[3], uint16_t((1u << n2) - 1u), 1);
return true;
}
__aicore__ static inline void ExtractKV(__ubuf__ float *k, __ubuf__ uint32_t *v, __ubuf__ float *s, uint32_t rep32) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vreducev2((__ubuf__ uint32_t *)k, (__ubuf__ uint32_t *)s, (__ubuf__ uint32_t *)s, uint8_t(rep32), 1, 1, 8, 0);
vreducev2(v, (__ubuf__ uint32_t *)s, (__ubuf__ uint32_t *)s, uint8_t(rep32), 1, 2, 8, 0);
}
__aicore__ static inline void RotGM2UB_Grp(__ubuf__ void *dst, __gm__ void *src, uint32_t totalBlks, uint32_t lane) {
const uint32_t split = ((totalBlks * lane) / CPG) & ~7u;
auto d = (__ubuf__ uint8_t *)dst; auto s = (__gm__ uint8_t *)src;
if (split > 0u && split < totalBlks) {
copy_gm_to_ubuf((__ubuf__ void *)(d + split * 32u), (__gm__ void *)(s + split * 32u), 0, 1, uint16_t(totalBlks - split), 0, 0);
copy_gm_to_ubuf((__ubuf__ void *)d, (__gm__ void *)s, 0, 1, uint16_t(split), 0, 0);
} else {
copy_gm_to_ubuf((__ubuf__ void *)d, (__gm__ void *)s, 0, 1, uint16_t(totalBlks), 0, 0);
}
}
__aicore__ static inline void PadRange(uint32_t rangeBeg, uint32_t rangeEnd, uint32_t owner, uint32_t capacity,
__ubuf__ int64_t *padIdx, __ubuf__ __fp16 *padVal, __gm__ int64_t *gIdx, __gm__ __fp16 *gVal) {
if (rangeBeg >= rangeEnd) return;
const uint32_t span = rangeEnd - rangeBeg;
uint32_t padBegin = (owner == 0u) ? rangeBeg : ((rangeBeg + uint32_t(uint64_t(span) * owner / Owners) + 15u) & ~15u);
uint32_t padEnd = (owner + 1u == Owners) ? rangeEnd : ((rangeBeg + uint32_t(uint64_t(span) * (owner + 1u) / Owners) + 15u) & ~15u);
if (padBegin > rangeEnd) padBegin = rangeEnd;
if (padEnd > rangeEnd) padEnd = rangeEnd;
uint32_t pos = padBegin;
const uint32_t lead = (16u - (pos & 15u)) & 15u;
if (lead && pos < padEnd) {
const uint32_t n = (padEnd - pos < lead) ? (padEnd - pos) : lead;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
pos += n;
}
const uint32_t alignedEnd = pos + ((padEnd - pos) & ~15u);
const bool colAligned = (capacity & 3u) == 0u;
while (pos < alignedEnd) {
const uint32_t n = (alignedEnd - pos < PadElems) ? (alignedEnd - pos) : PadElems;
copy_ubuf_to_gm((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if (colAligned) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 4), 0, 0);
pos += n;
}
if (pos < padEnd) {
const uint32_t n = padEnd - pos;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
}
}
__aicore__ static inline void PadRangeSplitCol(uint32_t rangeBeg, uint32_t rangeEnd, uint32_t colCap,
uint32_t owner, uint32_t capacity, __ubuf__ int64_t *padIdx, __ubuf__ __fp16 *padVal,
__gm__ int64_t *gIdx, __gm__ __fp16 *gVal) {
if (rangeBeg >= rangeEnd) return;
const uint32_t span = rangeEnd - rangeBeg;
uint32_t padBegin = (owner == 0u) ? rangeBeg : ((rangeBeg + uint32_t(uint64_t(span) * owner / Owners) + 15u) & ~15u);
uint32_t padEnd = (owner + 1u == Owners) ? rangeEnd : ((rangeBeg + uint32_t(uint64_t(span) * (owner + 1u) / Owners) + 15u) & ~15u);
if (padBegin > rangeEnd) padBegin = rangeEnd;
if (padEnd > rangeEnd) padEnd = rangeEnd;
uint32_t pos = padBegin;
const uint32_t alignedEnd = pos + ((padEnd - pos) & ~15u);
const bool colAligned = (capacity & 3u) == 0u;
while (pos < alignedEnd) {
const uint32_t n = (alignedEnd - pos < PadElems) ? (alignedEnd - pos) : PadElems;
copy_ubuf_to_gm((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
if (pos + n <= colCap) {
if (colAligned) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
} else if (pos < colCap) {
const uint32_t nc = colCap - pos;
if (colAligned && ((nc & 3u) == 0u)) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(nc >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, nc * 8u, 0, 0, 0, 0);
}
copy_ubuf_to_gm((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, uint16_t(n >> 4), 0, 0);
pos += n;
}
if (pos < padEnd) {
const uint32_t n = padEnd - pos;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
if (pos < colCap) {
const uint32_t nc = (colCap - pos < n) ? (colCap - pos) : n;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, nc * 8u, 0, 0, 0, 0);
}
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + pos), (__ubuf__ void *)padVal, 0, 1, n * 2u, 0, 0, 0, 0);
}
}
__aicore__ static inline void PadColsOnly(uint32_t rBeg, uint32_t rEnd, uint32_t owner, uint32_t capacity,
__ubuf__ int64_t *padIdx, __gm__ int64_t *gIdx) {
if (rBeg >= rEnd) return;
const uint32_t span = rEnd - rBeg;
uint32_t padBegin = (owner == 0u) ? rBeg : ((rBeg + uint32_t(uint64_t(span) * owner / Owners) + 15u) & ~15u);
uint32_t padEnd = (owner + 1u == Owners) ? rEnd : ((rBeg + uint32_t(uint64_t(span) * (owner + 1u) / Owners) + 15u) & ~15u);
if (padBegin > rEnd) padBegin = rEnd;
if (padEnd > rEnd) padEnd = rEnd;
uint32_t pos = padBegin;
const uint32_t lead = (16u - (pos & 15u)) & 15u;
if (lead && pos < padEnd) {
const uint32_t n = (padEnd - pos < lead) ? (padEnd - pos) : lead;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
pos += n;
}
const uint32_t alignedEnd = pos + ((padEnd - pos) & ~15u);
const bool colAligned = (capacity & 3u) == 0u;
while (pos < alignedEnd) {
const uint32_t n = (alignedEnd - pos < PadElems) ? (alignedEnd - pos) : PadElems;
if (colAligned) copy_ubuf_to_gm((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, uint16_t(n >> 2), 0, 0);
else copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, n * 8u, 0, 0, 0, 0);
pos += n;
}
if (pos < padEnd) copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + pos), (__ubuf__ void *)padIdx, 0, 1, (padEnd - pos) * 8u, 0, 0, 0, 0);
}
public:
__aicore__ inline bool Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outIndex, GM_ADDR outValue, const __gm__ SpspmmTilingData &t) {
ICachePreLoad(5);
const uint32_t e1 = uint32_t(t.e1), e2 = uint32_t(t.e2);
const uint32_t mDim = uint32_t(t.m), kDim = uint32_t(t.k), nDim = uint32_t(t.n), capacity = uint32_t(t.u);
if (e1 > ACap || mDim > S || kDim > 500u || nDim > S || (e2 + Owners - 1u) / Owners + 16u > Chunk) return false;
const uint64_t countsByteOff = ((uint64_t(capacity) * 16ULL) - uint64_t(Owners) * 32ULL) & ~31ULL;
const uint64_t flagsByteOff = countsByteOff - uint64_t(Owners) * 32ULL;
const uint64_t stBytes = uint64_t(Groups) * uint64_t(TotalStage) * 2ULL;
if (flagsByteOff <= uint64_t(capacity) * 8ULL + stBytes * 3ULL + 96ULL) return false;
const uint64_t stageVByteOff = (flagsByteOff - stBytes) & ~31ULL;
const uint64_t stageCByteOff = (stageVByteOff - stBytes) & ~31ULL;
const uint64_t stageKByteOff = (stageCByteOff - stBytes) & ~31ULL;

auto aKey = Ub<uint32_t>(OFF_AKEY); auto aVal = Ub<__fp16>(OFF_AVAL);
auto gNeed = Ub<uint32_t>(OFF_GNEED);
auto cntUb = Ub<uint32_t>(OFF_CNT); auto allFlags = Ub<uint32_t>(OFF_CNT + 32u);
auto bits = Ub<uint8_t>(OFF_BITS); auto bitsG = Ub<uint8_t>(OFF_BITSG);
auto constG = Ub<int32_t>(OFF_CONSTG); auto myRowIds = Ub<uint32_t>(OFF_RIDS);
auto slotK = Ub<__fp16>(OFF_SLOTK); auto slotC = Ub<uint16_t>(OFF_SLOTC); auto slotV = Ub<__fp16>(OFF_SLOTV);
auto ord = Ub<int32_t>(OFF_ORD);
auto keysF = Ub<float>(OFF_KEYSF); auto prods = Ub<float>(OFF_PRODS);
auto padIdx = Ub<int64_t>(OFF_PADIDX); auto padVal = Ub<__fp16>(OFF_PADVAL);
// Reuse keysF temporarily to load tiny A (e1<=128 -> 2KB + 256B!)
auto aRawIdx = Ub<int64_t>(OFF_KEYSF);
auto aRawVal = Ub<__fp16>(OFF_KEYSF + ACap * 16u);

auto ir = Ub<int64_t>(OFF_SHARED);
auto ic = Ub<int64_t>(OFF_SHARED + Chunk * 8u);
auto iv = Ub<__fp16>(OFF_SHARED + Chunk * 16u);
auto ri = Ub<int32_t>(OFF_SHARED + Chunk * 18u);
auto flg = Ub<int32_t>(OFF_SHARED + Chunk * 22u);

auto gia = (__gm__ int64_t *)ia; auto gva = (__gm__ __fp16 *)va;
auto gib = (__gm__ int64_t *)ib; auto gvb = (__gm__ __fp16 *)vb;
auto gIdx = (__gm__ int64_t *)outIndex; auto gVal = (__gm__ __fp16 *)outValue;

const uint32_t owner = GetBlockIdx();
const uint32_t myGrp = owner / CPG;
const uint32_t myLane = owner - myGrp * CPG;
uint32_t sB = (owner == 0u) ? 0u : ((uint32_t(uint64_t(e2) * owner / Owners) + 15u) & ~15u);
uint32_t eB = (owner + 1u == Owners) ? e2 : ((uint32_t(uint64_t(e2) * (owner + 1u) / Owners) + 15u) & ~15u);
if (sB > e2) sB = e2;
if (eB > e2) eB = e2;
const uint32_t nB = eB - sB;

if (e1) {
GM2UB_I64(aRawIdx, gia, e1 * 2u);
GM2UB_F16(aRawVal, gva, e1);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}
if (nB) {
GM2UB_I64(ir, gib + sB, nB);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
GM2UB_I64(ic, gib + e2 + sB, nB);
GM2UB_F16(iv, gvb + sB, nB);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}

set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(gNeed, uint32_t(0), uint8_t(S >> 6), 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
if constexpr (Groups == 2u) {
vector_dup(constG, int32_t(0x20000000), 1, 1, 1, 8, 8);
} else if constexpr (Groups > 2u) {
#pragma unroll
for (uint32_t g = 0; g < Groups; ++g) vector_dup(constG + g * 64u, int32_t(1u << g), 1, 1, 1, 8, 8);
}
constexpr uint32_t padIdxReps = (PadElems * 2u) >> 6;
if constexpr (!LatePadDup) {
if constexpr (padIdxReps <= 255u) {
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t(padIdxReps), 1, 1, 8, 8);
} else {
constexpr uint32_t halfHi = padIdxReps >> 1;
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t(halfHi), 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t *)padIdx + halfHi * 64u, int32_t(-1), uint8_t(padIdxReps - halfHi), 1, 1, 8, 8);
}
set_vector_mask(~0ull, ~0ull);
vector_dup(padVal, __fp16(0.0f), uint8_t(PadElems >> 7), 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
} else {
set_vector_mask(~0ull, ~0ull);
}
vector_dup(slotK, __fp16(511.0f), uint8_t((SlotTot + 127u) >> 7), 1, 1, 8, 8);

uint32_t myRows = 0u, selectedA = 0u;
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
if (e1) {
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
const __ubuf__ int64_t * __restrict__ arP = aRawIdx;
const __ubuf__ int64_t * __restrict__ acP = aRawIdx + e1;
uint64_t rbmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
uint32_t q = 0u;
for (; q + 4u <= e1; q += 4u) {
const uint32_t r0 = uint32_t(arP[q]), r1 = uint32_t(arP[q+1u]), r2 = uint32_t(arP[q+2u]), r3 = uint32_t(arP[q+3u]);
rbmp[r0 >> 6] |= (1ULL << (r0 & 63u)); rbmp[r1 >> 6] |= (1ULL << (r1 & 63u));
rbmp[r2 >> 6] |= (1ULL << (r2 & 63u)); rbmp[r3 >> 6] |= (1ULL << (r3 & 63u));
}
for (; q < e1; ++q) { const uint32_t r = uint32_t(arP[q]); rbmp[r >> 6] |= (1ULL << (r & 63u)); }
uint32_t totalAct = 0u;
#pragma unroll
for (uint32_t w = 0; w < 8u; ++w) totalAct += uint32_t(GetBitCount<1>(rbmp[w]));
const uint32_t actBeg = totalAct * owner / Owners;
const uint32_t actEnd = totalAct * (owner + 1u) / Owners;
constexpr uint32_t NCut = (Groups > 1u) ? (Groups - 1u) : 1u;
uint32_t ge[NCut], gCut[NCut];
if constexpr (Groups > 1u) {
#pragma unroll
for (uint32_t k = 0; k < Groups - 1u; ++k) { ge[k] = (totalAct * (k + 1u)) / Groups; gCut[k] = 512u; }
}
uint32_t seen = 0u;
for (uint32_t w = 0; w < 8u; ++w) {
uint64_t b64 = rbmp[w];
const uint32_t wc = uint32_t(GetBitCount<1>(b64));
const uint32_t nxtS = seen + wc;
bool hit = (actBeg < actEnd) && (nxtS > actBeg) && (seen < actEnd);
if constexpr (Groups > 1u) {
#pragma unroll
for (uint32_t k = 0; k < Groups - 1u; ++k) hit = hit || (seen <= ge[k] && ge[k] < nxtS);
}
if (!hit) { seen = nxtS; continue; }
while (b64) {
const uint32_t r = (w << 6) + FastCtz64(b64);
b64 &= b64 - 1ULL;
if constexpr (Groups > 1u) {
#pragma unroll
for (uint32_t k = 0; k < Groups - 1u; ++k) { if (seen == ge[k]) gCut[k] = r; }
}
if (seen >= actBeg && seen < actEnd) { myRowIds[myRows++] = r; }
++seen;
}
}
const uint32_t rLo = myRows ? myRowIds[0] : 512u;
const uint32_t rHi = myRows ? (myRowIds[myRows - 1u] + 1u) : 0u;
for (uint32_t i = 0; i < e1; ++i) {
const uint32_t r = uint32_t(arP[i]), c = uint32_t(acP[i]);
if constexpr (Groups == 1u) {
gNeed[c] = 1u;
} else if constexpr (Groups == 2u) {
gNeed[c] |= (r >= gCut[0]) ? 0x40000000u : 0x20000000u;
} else {
uint32_t g = 0u;
#pragma unroll
for (uint32_t k = 0; k < Groups - 1u; ++k) g += uint32_t(r >= gCut[k]);
gNeed[c] |= (1u << g);
}
if (r >= rLo && r < rHi) { aKey[selectedA] = (r << 9) | c; aVal[selectedA] = aRawVal[i]; ++selectedA; }
}
}

uint32_t overflow = 0u;
if (nB) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if (e1) {
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
const uint32_t rounded = (nB + 63u) & ~63u;
const uint8_t r32 = uint8_t((nB + 31u) >> 5), r64 = uint8_t(rounded >> 6);
set_vector_mask(0, 0xffffffffull);
vconv_s642s32(ri, ir, r32, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
if (nB & 63u) {
set_vector_mask(0, (~0ull) << (nB & 63u));
vector_dup(ri + (nB & ~63u), int32_t(511), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
auto m32  = Ub<int32_t>(OFF_SHARED);
auto tmpM = Ub<int32_t>(OFF_SHARED + Chunk * 4u);
auto ic16 = Ub<uint16_t>(OFF_SHARED + Chunk * 8u);
set_vector_mask(0, ~0ull);
vshl((__ubuf__ uint32_t *)flg, (__ubuf__ uint32_t *)ri, 2u, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t *)m32, (__ubuf__ uint32_t *)flg, uint32_t(uintptr_t(gNeed)), 8, r64);
vconv_s322f32((__ubuf__ float *)flg, ri, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if constexpr (!EarlyBitsS) {
vconv_f322f16((__ubuf__ __fp16 *)ri, (__ubuf__ float *)flg, r64, 1, 1, 4, 8);
}
if constexpr (Groups == 1u) {
set_vector_mask(0, ~0ull);
vcmpvs_eq(bitsG, m32, int32_t(1), r64, 1, 1, 8, 8);
} else if constexpr (Groups == 2u) {
set_vector_mask(~0ull, ~0ull);
vand((__ubuf__ uint16_t *)tmpM, (__ubuf__ uint16_t *)m32, (__ubuf__ uint16_t *)constG, r64, 1, 1, 1, 8, 8, 0);
set_vector_mask(0, ~0ull);
vcmpvs_ge(bitsG + BitsGStride, (__ubuf__ float *)m32, 2.0f, r64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(bitsG, tmpM, int32_t(0x20000000), r64, 1, 1, 8, 8);
} else {
#pragma unroll
for (uint32_t g = 0; g < Groups; ++g) {
set_vector_mask(~0ull, ~0ull);
vand((__ubuf__ uint16_t *)tmpM, (__ubuf__ uint16_t *)m32, (__ubuf__ uint16_t *)(constG + g * 64u), r64, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
vcmpvs_eq(bitsG + g * BitsGStride, tmpM, int32_t(1u << g), r64, 1, 1, 8, 8);
if (g + 1u < Groups) pipe_barrier(PIPE_V);
}
}
set_flag(PIPE_V, PIPE_S, EVENT_ID0);
if constexpr (EarlyBitsS) {
set_vector_mask(0, ~0ull);
vconv_f322f16((__ubuf__ __fp16 *)ri, (__ubuf__ float *)flg, r64, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
set_vector_mask(0, 0xffffffffull);
vconv_s642s32(flg, ic, r32, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
set_vector_mask(~0ull, ~0ull);
vreducev2(ic16, (__ubuf__ uint16_t *)flg, (__ubuf__ uint16_t *)flg, r64, 1, 1, 8, 0);

wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const uint32_t nw = rounded >> 6;
const uint64_t lastMask = (nB & 63u) ? ((1ULL << (nB & 63u)) - 1ULL) : ~0ULL;
uint32_t selG[Groups];
#pragma unroll
for (uint32_t g = 0; g < Groups; ++g) {
const __ubuf__ uint64_t *bw = reinterpret_cast<const __ubuf__ uint64_t *>(bitsG + g * BitsGStride);
uint32_t cnt = 0u, wi = 0u;
for (; wi + 4u <= nw; wi += 4u) {
const uint64_t w0 = bw[wi], w1 = bw[wi + 1u], w2 = bw[wi + 2u];
uint64_t w3 = bw[wi + 3u]; if (wi + 4u == nw) w3 &= lastMask;
cnt += uint32_t(GetBitCount<1>(w0)) + uint32_t(GetBitCount<1>(w1))
     + uint32_t(GetBitCount<1>(w2)) + uint32_t(GetBitCount<1>(w3));
}
for (; wi < nw; ++wi) { uint64_t w = bw[wi]; if (wi + 1u == nw) w &= lastMask; cnt += uint32_t(GetBitCount<1>(w)); }
selG[g] = cnt; if (cnt > SlotG) overflow = 1u;
}
if (!overflow) {
pipe_barrier(PIPE_V);
#pragma unroll
for (uint32_t g = 0; g < Groups; ++g) {
if (selG[g]) {
GatherMaskU16(slotK + g * SlotG, ri,   bitsG + g * BitsGStride, nB);
GatherMaskU16(slotC + g * SlotG, ic16, bitsG + g * BitsGStride, nB);
GatherMaskU16(slotV + g * SlotG, iv,   bitsG + g * BitsGStride, nB);
}
}
}
} else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

auto gmStageK = (__gm__ __fp16 *)(outIndex + stageKByteOff);
auto gmStageC = (__gm__ uint16_t *)(outIndex + stageCByteOff);
auto gmStageV = (__gm__ __fp16 *)(outIndex + stageVByteOff);
auto gFlags = (__gm__ uint32_t *)(outIndex + flagsByteOff);
cntUb[0] = overflow;
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
constexpr uint16_t slotBlks = uint16_t(SlotG >> 4);
constexpr uint16_t dstGap = uint16_t((Owners - 1u) * (SlotG >> 4));
copy_ubuf_to_gm((__gm__ void *)(gmStageK + uint64_t(owner) * SlotG), (__ubuf__ void *)slotK, 0, uint16_t(Groups), slotBlks, 0, dstGap);
copy_ubuf_to_gm((__gm__ void *)(gmStageC + uint64_t(owner) * SlotG), (__ubuf__ void *)slotC, 0, uint16_t(Groups), slotBlks, 0, dstGap);
copy_ubuf_to_gm((__gm__ void *)(gmStageV + uint64_t(owner) * SlotG), (__ubuf__ void *)slotV, 0, uint16_t(Groups), slotBlks, 0, dstGap);
copy_ubuf_to_gm((__gm__ void *)(gFlags + owner * 8u), (__ubuf__ void *)cntUb, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(4);

const uint32_t maxOutBound = (e1 * nDim + 15u) & ~15u;
const uint32_t safePadStart = (EarlyCap > 0u && EarlyCap < maxOutBound) ? EarlyCap : maxOutBound;
const uint32_t safePadEnd = uint32_t(((stageKByteOff - uint64_t(capacity) * 8ULL) >> 3)) & ~15u;
const uint32_t safeCountsEnd = uint32_t(((countsByteOff - uint64_t(capacity) * 8ULL) >> 3)) & ~15u;
const bool didEarlyPad = (safePadStart < safePadEnd);
if constexpr (LatePadDup) {
set_mask_norm(); set_vector_mask(0, ~0ull);
if constexpr (padIdxReps <= 255u) {
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t(padIdxReps), 1, 1, 8, 8);
} else {
constexpr uint32_t halfHi = padIdxReps >> 1;
vector_dup((__ubuf__ int32_t *)padIdx, int32_t(-1), uint8_t(halfHi), 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t *)padIdx + halfHi * 64u, int32_t(-1), uint8_t(padIdxReps - halfHi), 1, 1, 8, 8);
}
set_vector_mask(~0ull, ~0ull);
vector_dup(padVal, __fp16(0.0f), uint8_t(PadElems >> 7), 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
if (didEarlyPad) PadRangeSplitCol(safePadStart, capacity, safePadEnd, owner, capacity, padIdx, padVal, gIdx, gVal);

// Build ord[0..Limit) overlapped with CrossCoreWaitFlag(4) (and zero sums/seen NOT needed!)
if (selectedA) {
for (uint32_t i = 0; i < 8u; ++i) ord[i] = int32_t(i);
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_mask_norm();
set_vector_mask(0, 0xffull);       vadds(ord + 8,  ord, int32_t(8),  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffull);     vadds(ord + 16, ord, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 0xffffffffull); vadds(ord + 32, ord, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, ~0ull);
for (uint32_t s = 64u; s < Limit; s <<= 1) {
vadds(ord + s, ord, int32_t(s), uint8_t(s >> 6), 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
}

auto stageK = Ub<__fp16>(OFF_SHARED);
auto stageC = Ub<uint16_t>(OFF_SHARED + StagePad * 2u);
auto stageV = Ub<__fp16>(OFF_SHARED + StagePad * 4u);
auto pkC0   = Ub<uint16_t>(OFF_SHARED + StagePad * 6u);
auto pkC1   = Ub<uint16_t>(OFF_SHARED + StagePad * 8u);
auto pkV0   = Ub<__fp16>(OFF_SHARED + StagePad * 10u);
auto pkV1   = Ub<__fp16>(OFF_SHARED + StagePad * 12u);
auto tmpR   = Ub<float>(OFF_SHARED + StagePad * 14u);
auto inColF = Ub<float>(OFF_SHARED + StagePad * 14u + S * 4u);

set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
CrossCoreWaitFlag<>(4);

copy_gm_to_ubuf((__ubuf__ void *)allFlags, (__gm__ void *)gFlags, 0, 1, uint16_t(Owners), 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
if (selectedA) {
constexpr uint32_t totBlks = TotalStage >> 4;
const uint64_t gOff = uint64_t(myGrp) * TotalStage;
RotGM2UB_Grp((__ubuf__ void *)stageK, (__gm__ void *)(gmStageK + gOff), totBlks, myLane);
RotGM2UB_Grp((__ubuf__ void *)stageC, (__gm__ void *)(gmStageC + gOff), totBlks, myLane);
RotGM2UB_Grp((__ubuf__ void *)stageV, (__gm__ void *)(gmStageV + gOff), totBlks, myLane);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
uint32_t anyOv = 0u;
for (uint32_t c = 0; c < Owners; ++c) anyOv |= allFlags[c * 8u];
if (anyOv) {
if (selectedA) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
CrossCoreSetFlag<0, PIPE_MTE2>(5); CrossCoreWaitFlag<>(5);
set_mask_norm(); set_vector_mask(~0ull, ~0ull); pipe_barrier(PIPE_ALL);
return false;
}

// ===== Phase 2: PURE-VECTOR Gather + Key/Prod build (ZERO scalar UB scatter!) =====
uint32_t nprod = 0u, realProducts = 0u, ov2 = 0u;
if (selectedA) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
if constexpr (StagePad > TotalStage) {
set_mask_norm(); set_vector_mask(0, ~0ull);
vector_dup(stageK + TotalStage, __fp16(511.0f), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
__ubuf__ uint16_t *pkCB[2] = {pkC0, pkC1};
__ubuf__ __fp16   *pkVB[2] = {pkV0, pkV1};
constexpr uint8_t stRep128 = uint8_t(StagePad >> 7);
#define ISSUE_G_V12(IDX, BUF) do { \
const uint32_t _in = aKey[(IDX)] & 511u; \
set_mask_norm(); set_vector_mask(~0ull, ~0ull); \
vcmpvs_eq(bits, stageK, __fp16(float(int32_t(_in))), stRep128, 1, 1, 8, 8); \
pipe_barrier(PIPE_V); \
GatherMaskU16(pkCB[(BUF)], stageC, bits, TotalStage); \
GatherMaskU16(pkVB[(BUF)], stageV, bits, TotalStage); \
if ((BUF) == 0u) set_flag(PIPE_V, PIPE_S, EVENT_ID0); else set_flag(PIPE_V, PIPE_S, EVENT_ID1); \
} while (0)
ISSUE_G_V12(0u, 0u);
for (uint32_t j = 0; j < selectedA; ++j) {
const uint32_t cur = j & 1u, nxt = cur ^ 1u;
const uint32_t key = aKey[j];
const uint32_t row = key >> 9;
float value = float(aVal[j]);
if (cur == 0u) wait_flag(PIPE_V, PIPE_S, EVENT_ID0); else wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
const uint32_t deg = uint32_t(GetGatherMaskRemainCount());
const uint32_t space = (deg + 7u) & ~7u;
if (deg > S || nprod + space > Limit) {
ov2 = 1u;
if (j + 1u < selectedA) {
// no pending gather yet
}
break;
}
if (j + 1u < selectedA) ISSUE_G_V12(j + 1u, nxt);
if (deg) {
const uint8_t rd = uint8_t((deg + 63u) >> 6);
set_mask_norm(); set_vector_mask(0, ~0ull);
vconv_s162f32(inColF, (__ubuf__ int16_t *)pkCB[cur], rd, 1, 1, 8, 4);
vconv_f162f32(prods + nprod, pkVB[cur], rd, 1, 1, 8, 4);
vector_dup(tmpR, -float(int32_t(row << 9)), rd, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vsub(keysF + nprod, tmpR, inColF, rd, 1, 1, 1, 8, 8, 8);
vmuls(prods + nprod, prods + nprod, value, rd, 1, 1, 8, 8);
if (deg < space) {
pipe_barrier(PIPE_V);
PadTailF32(keysF + nprod, deg, space, -1.0e9f);
}
nprod += space;
realProducts += deg;
}
}
#undef ISSUE_G_V12
pipe_barrier(PIPE_V);
}

// ===== Phase 3: Pure-vector FastSortFloat + Early CrossCoreSetFlag(5) + Dedup + Emit prep! =====
auto gCounts = (__gm__ uint32_t *)(outIndex + countsByteOff);
uint32_t localCount = 0u;
bool sentCnt = false;
auto outRow = Ub<int32_t>(OFF_SHARED);
auto outCol = Ub<int32_t>(OFF_SHARED + Limit * 4u);
auto riOut  = Ub<int64_t>(OFF_SHARED + Limit * 8u);
auto ciOut  = Ub<int64_t>(OFF_SHARED + Limit * 16u);
auto vOut   = Ub<__fp16>(OFF_SHARED + Limit * 24u);

if (!ov2 && realProducts > 0u) {
const uint32_t tile = (nprod + 31u) & ~31u;
if (tile > Limit) {
ov2 = 1u;
} else {
auto sortKey  = Ub<float>(OFF_SHARED);
auto numbers  = Ub<float>(OFF_SHARED + Limit * 4u);
auto prevF    = Ub<float>(OFF_SHARED + Limit * 8u);
auto sorted   = Ub<float>(OFF_SHARED + Limit * 12u);
auto sortTmp  = Ub<float>(OFF_SHARED + Limit * 20u);
auto dupIdx   = Ub<int32_t>(OFF_SHARED + Limit * 28u);
auto same     = Ub<uint8_t>(OFF_SHARED + Limit * 32u);
auto dup2Mask = Ub<uint8_t>(OFF_SHARED + Limit * 32u + 512u);
auto dupMask  = Ub<uint32_t>(OFF_SHARED + Limit * 32u + 1024u);
auto endMask  = Ub<uint32_t>(OFF_SHARED + Limit * 32u + 1536u);
auto tmpSel   = Ub<uint32_t>(OFF_SHARED + Limit * 32u + 1920u);

const uint32_t rounded = (realProducts + 63u) & ~63u;
const uint8_t rr64 = uint8_t(rounded >> 6);
PadTailF32(keysF, nprod, tile, -1.0e9f);
vadds(dupIdx, ord, int32_t(-1), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIdx, dupIdx, int32_t(0), rr64, 1, 1, 8, 8);
bool inS = FastSortFloat(sorted, sortTmp, keysF, (__ubuf__ uint32_t *)prods, tile >> 5);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vshl((__ubuf__ uint32_t *)dupIdx, (__ubuf__ uint32_t *)dupIdx, 2u, rr64, 1, 1, 8, 8);
ExtractKV(sortKey, (__ubuf__ uint32_t *)numbers, inS ? sorted : sortTmp, (realProducts + 31u) >> 5);
pipe_barrier(PIPE_V);
GatherU32(prevF, sortKey, (__ubuf__ uint32_t *)dupIdx, rounded);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vcmpv_eq(same, prevF, sortKey, rr64, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0);

auto left = sorted, pair = sorted + Limit, stage = sortTmp;
GatherU32(left, numbers, (__ubuf__ uint32_t *)dupIdx, realProducts);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, numbers, rr64, 1, 1, 1, 8, 8, 8);
vadds(dupIdx, dupIdx, int32_t(-4), rr64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmaxs(dupIdx, dupIdx, int32_t(0), rr64, 1, 1, 8, 8);

wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
auto bm = reinterpret_cast<__ubuf__ uint64_t *>(same);
auto d2p = reinterpret_cast<__ubuf__ uint64_t *>(dup2Mask);
auto dups = reinterpret_cast<__ubuf__ uint64_t *>(dupMask);
auto last = reinterpret_cast<__ubuf__ uint64_t *>(endMask);
const uint32_t words = rounded >> 6;
bm[0] &= ~1ull;
if (realProducts & 63u) bm[words - 1u] &= (1ull << (realProducts & 63u)) - 1ull;
uint64_t anyDup = 0ull, anyD2 = 0ull, prior2 = 0ull;
for (uint32_t w = 0u; w < words; ++w) {
uint64_t d = bm[w];
uint64_t after = (w + 1u < words) ? bm[w + 1u] : 0ull;
uint64_t prior = w ? bm[w - 1u] : 0ull;
uint64_t m = ~((d >> 1) | (after << 63));
if (w + 1u == words && (realProducts & 63u)) m &= (1ull << (realProducts & 63u)) - 1ull;
uint64_t d2 = d & ((d << 1) | (prior >> 63));
uint64_t dw = d2 & ((d2 << 2) | (prior2 >> 62));
prior2 = d2; d2p[w] = d2; dups[w] = dw; anyD2 |= d2; anyDup |= dw; last[w] = m;
localCount += uint32_t(GetBitCount<1>(m));
}
// EARLY CrossCoreSetFlag(5) BEFORE RawSelectF32 + GatherMask + s32->s64!
cntUb[0] = localCount;
set_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm((__gm__ void *)(gCounts + owner * 8u), (__ubuf__ void *)cntUb, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(5);
sentCnt = true;

wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
RawSelectF32(stage, same, pair, numbers, tmpSel, realProducts);
pipe_barrier(PIPE_V);
auto finalS = stage;
if (anyD2) {
GatherU32(left, stage, (__ubuf__ uint32_t *)dupIdx, realProducts);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(0, ~0ull);
vadd(pair, left, stage, rr64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
finalS = prevF;
RawSelectF32(finalS, dup2Mask, pair, stage, tmpSel, realProducts);
pipe_barrier(PIPE_V);
}
if (anyDup) set_flag(PIPE_V, PIPE_S, EVENT_ID0);
GatherMaskU32(prods, sortKey, endMask, realProducts);
if (anyDup) {
wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
for (uint32_t w = 0u; w < words; ++w) {
uint64_t dw = dups[w];
while (dw) { uint32_t p = (w << 6) + FastCtz64(dw); dw &= dw - 1ull; finalS[p] = finalS[p - 1u] + numbers[p]; }
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
pipe_barrier(PIPE_V);
}
GatherMaskU32(keysF, finalS, endMask, realProducts);
pipe_barrier(PIPE_V);

const uint8_t rl64 = uint8_t((localCount + 63u) >> 6), rl32 = uint8_t((localCount + 31u) >> 5);
set_mask_norm(); set_vector_mask(0, ~0ull);
vabs(prods, prods, rl64, 1, 1, 8, 8);
vconv_f322f16r(vOut, keysF, rl64, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
vconv_f322s32r((__ubuf__ int32_t *)prods, prods, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)outRow, (__ubuf__ uint32_t *)prods, 9u, rl64, 1, 1, 8, 8, false);
vshl((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)prods, 23u, rl64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr((__ubuf__ uint32_t *)outCol, (__ubuf__ uint32_t *)outCol, 23u, rl64, 1, 1, 8, 8, false);
set_vector_mask(0, 0xffffffffull);
vconv_s322s64(riOut, outRow, rl32, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_s322s64(ciOut, outCol, rl32, 1, 1, 8, 4);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
}
}
if (!sentCnt) {
cntUb[0] = ov2 ? 0x80000000u : 0u;
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm((__gm__ void *)(gCounts + owner * 8u), (__ubuf__ void *)cntUb, 0, 1, 1, 0, 0);
CrossCoreSetFlag<0, PIPE_MTE3>(5);
}

CrossCoreWaitFlag<>(5);
copy_gm_to_ubuf((__ubuf__ void *)allFlags, (__gm__ void *)gCounts, 0, 1, uint16_t(Owners), 0, 0);
CrossCoreSetFlag<0, PIPE_MTE2>(6);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

uint32_t outputBegin = 0u, total = 0u, lastNonEmpty = Owners, anyOv2 = 0u;
for (uint32_t c = 0; c < Owners; ++c) {
const uint32_t rawC = allFlags[c * 8u];
anyOv2 |= (rawC >> 31);
const uint32_t cnt = rawC & 0x7fffffffu;
if (c < owner) outputBegin += cnt;
if (cnt) lastNonEmpty = c;
total += cnt;
}
if (anyOv2) {
if (localCount) wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
CrossCoreWaitFlag<>(6);
set_mask_norm(); set_vector_mask(~0ull, ~0ull); pipe_barrier(PIPE_ALL);
return false;
}
uint32_t alignedTotal = (total + 15u) & ~15u;
if (alignedTotal > capacity) alignedTotal = capacity;
const bool emitHitsCounts = (alignedTotal > safeCountsEnd);
if (emitHitsCounts) CrossCoreWaitFlag<>(6);
if (didEarlyPad && alignedTotal > safePadStart) { CrossCoreSetFlag<0, PIPE_MTE3>(7); CrossCoreWaitFlag<>(7); }

if (localCount) {
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + outputBegin), (__ubuf__ void *)riOut, 0, 1, localCount * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + outputBegin), (__ubuf__ void *)ciOut, 0, 1, localCount * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + outputBegin), (__ubuf__ void *)vOut, 0, 1, localCount * 2u, 0, 0, 0, 0);
}
if (owner == lastNonEmpty && total < alignedTotal) {
const uint32_t ln = alignedTotal - total;
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + total), (__ubuf__ void *)padIdx, 0, 1, ln * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b32((__gm__ void *)(gIdx + capacity + total), (__ubuf__ void *)padIdx, 0, 1, ln * 8u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b16((__gm__ void *)(gVal + total), (__ubuf__ void *)padVal, 0, 1, ln * 2u, 0, 0, 0, 0);
}
if (didEarlyPad) {
if (alignedTotal < safePadStart) PadRange(alignedTotal, safePadStart, owner, capacity, padIdx, padVal, gIdx, gVal);
if (!emitHitsCounts) CrossCoreWaitFlag<>(6);
const uint32_t tailBeg = (alignedTotal > safePadEnd) ? alignedTotal : safePadEnd;
PadColsOnly(tailBeg, capacity, owner, capacity, padIdx, gIdx);
} else {
if (!emitHitsCounts) CrossCoreWaitFlag<>(6);
PadRange(alignedTotal, capacity, owner, capacity, padIdx, padVal, gIdx, gVal);
}
set_mask_norm(); set_vector_mask(~0ull, ~0ull);
pipe_barrier(PIPE_ALL);
return true;
}
};





#undef ISSUE_GATHER
template<typename DT_VALUEA, uint32_t ALGORITHM>
__global__ __aicore__ void spspmm(GM_ADDR indexA, GM_ADDR valueA, GM_ADDR indexB, GM_ADDR valueB,
GM_ADDR indexC, GM_ADDR valueC, GM_ADDR workspace, GM_ADDR tiling) {
REGISTER_TILING_DEFAULT(SpspmmTilingData);
using namespace SpspmmPolicy;
if constexpr(ALGORITHM==HalfSparsePacketSet){
disjoint_range::RunDisjointRangeB5<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,tiling);
return;
}else if constexpr(ALGORITHM==ParallelQuantileSet){
disjoint_range::RunDisjointRangeB5<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,tiling);
return;
}
if constexpr(ALGORITHM==TinyElementwiseFp16){
const __gm__ SpspmmTilingData &d=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);
if constexpr(sizeof(DT_VALUEA)==2){
if(d.u==1 && d.e1==1 && d.e2==1){
auto ua=(__ubuf__ __fp16*)uintptr_t(512);auto ub=(__ubuf__ __fp16*)uintptr_t(544);auto ui=(__ubuf__ int64_t*)uintptr_t(576);
copy_gm_to_ubuf_align_b16(ua,(__gm__ void*)valueA,0,1,2,0,0,0,0);
copy_gm_to_ubuf_align_b16(ub,(__gm__ void*)valueB,0,1,2,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
ui[0]=0;ui[1]=0;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);
copy_ubuf_to_gm_align_b32((__gm__ void*)indexC,ui,0,1,16,0,0,0,0);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
ua[0]=__fp16(float(ua[0])*float(ub[0]));
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID1);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID1);
copy_ubuf_to_gm_align_b16((__gm__ void*)valueC,ua,0,1,2,0,0,0,0);
return;
}
}
SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,d);
return;
}
if constexpr(ALGORITHM==SingleJoinSparseFp16){const __gm__ SpspmmTilingData &d=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);SingleJoinSparseKernel<20,2048> op;if(!op.Run(indexA,valueA,indexB,valueB,indexC,valueC,d)&&GetBlockIdx()==0){SingleCoreSparseCsr<6144,6144,32> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,d);}return;}
else if constexpr(ALGORITHM==SkewedVecJoinFp16){const __gm__ SpspmmTilingData &d=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);bool ok=false;if(d.e1<=52 && d.e2<=30720){SkewedVecSparseKernel<20,2,160,1600,8192,4096,1024,false,false> op;ok=op.Run(indexA,valueA,indexB,valueB,indexC,valueC,d);}else{SkewedVecSparseKernel<20,2,192,1664,11520,6144,1024,false,false> op;ok=op.Run(indexA,valueA,indexB,valueB,indexC,valueC,d);}if(!ok && GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,d);}return;}
else if constexpr(ALGORITHM==DenseGroupedFp16){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastRawSpGEMM<1024,36,1024,true,640,true,20,6,true,false,false,true> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}
else if constexpr(ALGORITHM==BalancedShortRowFp16){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastShortRowRaw<32,384,20,true,true,false,false,false,false,false,true,1,true,true,true> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){SingleCoreSparseCsr<6144,6144,32> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,data);}return;}
else if constexpr(ALGORITHM==AsymmetricShortRowFp16){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastShortRowRaw<16,768,20,true,true,true,true,false,false,false,true,1,true,false,true> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}
else if constexpr(ALGORITHM==ResidentBitmap && sizeof(DT_VALUEA)==4){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastShortRowRaw<32,384,20,false,false,false,false,false,false,false,false,1,true,true,false> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}
else if constexpr(ALGORITHM==ResidentSparse && sizeof(DT_VALUEA)==4){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastShortRowRaw<16,768,20,false,false,true,true,false,false,false,false,1,true,false,false> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}
else if constexpr(ALGORITHM==WideAsymmetricGroupedFp16){AscendC::InitSocState();const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);{FastRawSpGEMM<1024,36,1152,false,640,true,20,6,true> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}
else if constexpr(ALGORITHM==ResidentSparseDirect){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);SmallCooHalf op;op.Run<4,false>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);return;}
else if constexpr(ALGORITHM==SmallOwnerJoin){const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);if constexpr(sizeof(DT_VALUEA)==4){if(GetBlockNum()==36){FastCompactGroupedSpGEMM<1024,36> fast;if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;CrossCoreSetFlag<0,PIPE_MTE3>(2);CrossCoreWaitFlag<>(2);if(GetBlockIdx()==0){AscendC::InitSocState();SpspmmSerial<DT_VALUEA> fb;fb.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}}else if constexpr(sizeof(DT_VALUEA)==2){if(GetBlockNum()==4){SmallCooHalf op;op.Run<4,true>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);return;}}AscendC::InitSocState();if(GetBlockNum()==8){if constexpr(sizeof(DT_VALUEA)==4){SpspmmResidentSparseDirect op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}else{SmallCooHalf op;op.Run<8,true>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}return;}SpspmmSmallOwnerJoin<DT_VALUEA> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,data);return;}
AscendC::InitSocState();
const __gm__ SpspmmTilingData &data=*reinterpret_cast<__gm__ SpspmmTilingData*>(tiling);

if constexpr(ALGORITHM==HalfSort64Set){
SpspmmWitnessSetProof<DT_VALUEA> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
SpspmmHalfSort64 op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==ParallelChunkSet){
SpspmmParallelSetProof<DT_VALUEA,true> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
SpspmmResidentChunked op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==ResidentSparseDirect){
SpspmmResidentSparseDirect op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallOwnerJoin){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
// Typed selector alias: host compact dispatch uses FP32 and 40 cores.
// Keep the existing small-owner behavior and all FP16 code intact.
if constexpr(sizeof(DT_VALUEA)==4) {
if(GetBlockNum()==36) {
FastCompactGroupedSpGEMM<1024,36> fast;
if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data)) return;
SyncAll();
if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
return;
}
}
#endif
if constexpr(sizeof(DT_VALUEA)==2){
if(GetBlockNum()==4){
SmallCooHalf op;op.Run<4>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
return;
}
}
if(GetBlockNum()==8){
if constexpr(sizeof(DT_VALUEA)==4){
SpspmmResidentSparseDirect op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else{
SmallCooHalf op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
return;
}
SpspmmSmallOwnerJoin<DT_VALUEA> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,data);
}else if constexpr(ALGORITHM==SmallHalfCounted){
SpspmmSmallHalfCounted<DT_VALUEA,4> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallHalfSorted){
SpspmmSmallHalfSorted<DT_VALUEA,4> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallRowsGather){
SpspmmSmallRowsGather<DT_VALUEA,8> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallRowsSorted){
SpspmmSmallRowsSorted<DT_VALUEA,8> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==ParallelHalfSet){
SmallCooHalf op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==ParallelFullSet){
SpspmmParallelSetProof<DT_VALUEA,true> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
SpspmmResidentSorted op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==FullSetDmaPadding){
SpspmmFullSetProofUnrolled<DT_VALUEA,true> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
if(GetBlockIdx()==0){SpspmmRowUbDmaPadding<DT_VALUEA,true> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
}else if constexpr(ALGORITHM==ResidentSparseGather){
SpspmmResidentSparseGather op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallRowsCounted) {
SpspmmSmallRowsCounted<DT_VALUEA,8> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}else if constexpr(ALGORITHM==SmallRows) {
SpspmmSmallRows<DT_VALUEA,(sizeof(DT_VALUEA)==2?4:8)> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==ResidentSparseIndependent) {
SpspmmResidentSparseIndependent op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==ResidentBitmapDirect) {
SpspmmResidentBitmapDirectMetadata op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==ResidentBitmap) {
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
/* hoisted above */
// The existing resident cold implementation assumes40 owners.
SyncAll();
if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
return;
#endif
RunResidentBitmapCold<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==ResidentSparse) {
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
/* hoisted above */
// The old resident fallback assumes40 owners. Preserve correctness at reduced blockDim.
SyncAll();
if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
return;
#endif
RunResidentSparseCold<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==VectorCompact) {
SpspmmVectorCompactRange op;
if(!op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data) && GetBlockIdx()==0){SpspmmStableRows<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
}
else if constexpr(ALGORITHM==VectorCompactGrouped) {
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
{FastGroupedBitmapSpGEMM<1024> fast; if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}
#endif
RunVectorCompactCold<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==VectorWideUniquePreparation) {
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
{FastGroupedBitmapSpGEMM<1024,36,1152> fast; if(fast.Run(indexA,valueA,indexB,valueB,indexC,valueC,data))return;}
SyncAll();
if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
return;
#endif
RunVectorWideCold<DT_VALUEA>(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);
}
else if constexpr(ALGORITHM==VectorWide) {
SpspmmVectorWideRange op;
if(!op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data) && GetBlockIdx()==0){SpspmmStableRows<DT_VALUEA> fallback;fallback.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
}
else if constexpr(ALGORITHM==PartialSet || ALGORITHM==FullSet || ALGORITHM==FullSetUnrolled) {
if constexpr(ALGORITHM==PartialSet){
SpspmmDisjointRows<DT_VALUEA> proof;
if(proof.Run(indexA,indexB,indexC,valueC,data))return;
}else if constexpr(ALGORITHM==FullSetUnrolled){
SpspmmFullSetProofUnrolled<DT_VALUEA,true> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
}else{
SpspmmFullSetProof<DT_VALUEA,true> proof;
if(proof.Run(indexA,indexB,indexC,valueC))return;
}
if(GetBlockIdx()==0){SpspmmRowUb<DT_VALUEA,true> rows;rows.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
}else{
if(GetBlockIdx()==0){SpspmmSerial<DT_VALUEA> op;op.Run(indexA,valueA,indexB,valueB,indexC,valueC,workspace,data);}
}
}

namespace {
template<uint32_t owners, bool IsFp16>
__aicore__ __attribute__((noinline)) void SmallCooHalf::Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
static_assert(owners == 4 || owners == 8);
const uint32_t e1 = uint32_t(t.e1), e2 = uint32_t(t.e2);
constexpr uint32_t ownerRows = 64 / owners, lanes = ownerRows * 64;
constexpr uint32_t rowPatternWords = ownerRows * 8;
constexpr uint32_t OFF_AI         = 0;
constexpr uint32_t OFF_BI         = 4096;
constexpr uint32_t OFF_AVAL_H     = 8192;
constexpr uint32_t OFF_BVAL_H     = 8704;
constexpr uint32_t OFF_AVAL       = 9216;
constexpr uint32_t OFF_BVAL       = 10240;
constexpr uint32_t OFF_AALL       = 11264;
constexpr uint32_t OFF_BALL       = 13312;
constexpr uint32_t OFF_AROWS      = 15360;
constexpr uint32_t OFF_BROWS      = 16384;
constexpr uint32_t OFF_IDS        = 17408;
constexpr uint32_t OFF_ARKALL     = OFF_IDS + lanes * sizeof(int32_t);
constexpr uint32_t OFF_BSLOTALL   = OFF_ARKALL + 1024;
constexpr uint32_t OFF_MASK       = OFF_BSLOTALL + 1024;
constexpr uint32_t OFF_ZERO       = OFF_MASK + 384;
constexpr uint32_t OFF_BLOCAL     = OFF_ZERO;
constexpr uint32_t OFF_BOCC_LOC   = OFF_BLOCAL + lanes * sizeof(float);
constexpr uint32_t OFF_BMASK_LOC  = OFF_BOCC_LOC + lanes * sizeof(float);
constexpr uint32_t OFF_SUMS       = OFF_BMASK_LOC + 256;
constexpr uint32_t OFF_ROWPAT     = OFF_SUMS + lanes * sizeof(float);
constexpr uint32_t OFF_COMPACT    = OFF_ROWPAT + rowPatternWords * sizeof(uint32_t);
constexpr uint32_t OFF_COMPACT_H  = OFF_COMPACT + lanes * sizeof(float);
constexpr uint32_t OFF_COLS       = OFF_COMPACT_H + lanes * sizeof(half);
constexpr uint32_t OFF_ROWNUMS    = OFF_COLS + lanes * sizeof(int32_t);
constexpr uint32_t OFF_ROWBASE    = OFF_ROWNUMS + lanes * sizeof(int32_t);
constexpr uint32_t OFF_ROWOUT     = OFF_ROWBASE + lanes * sizeof(int32_t);
constexpr uint32_t OFF_COLOUT     = OFF_ROWOUT + lanes * sizeof(int64_t);
constexpr uint32_t OFF_PADIDX     = OFF_COLOUT + lanes * sizeof(int64_t);
constexpr uint32_t OFF_PADVAL_H   = OFF_PADIDX + lanes * sizeof(int64_t);
constexpr uint32_t OFF_CNT        = OFF_PADVAL_H + lanes * (IsFp16 ? sizeof(half) : sizeof(float));
constexpr uint32_t OFF_ALL        = OFF_CNT + 256;
constexpr uint32_t OFF_BDENSE_ALL = OFF_ALL + 256;
constexpr uint32_t OFF_BMASK_ALL  = OFF_BDENSE_ALL + 16384;
constexpr uint32_t OFF_ARK        = OFF_BMASK_ALL + 512;
constexpr uint32_t OFF_AVPACK     = OFF_ARK + 1024;
constexpr uint32_t OFF_BSLOT_PACK = OFF_AVPACK + 1024;
constexpr uint32_t OFF_BVAL_PACK  = OFF_BSLOT_PACK + 1024;
constexpr uint32_t zeroFloats    = (OFF_COMPACT - OFF_ZERO) / sizeof(float);
{
if ((e2 & 7u) == 0u) {
GlobalTensor<int64_t> gbi; gbi.SetGlobalBuffer((__gm__ int64_t*)ib, e2 * 2u);
DataCopy(Ub<int64_t>(OFF_BI, e2 * 2u), gbi, e2 * 2u);
} else {
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<int64_t>(OFF_BI, 256).GetPhyAddr(), (__gm__ void*)ib, 0, 1, e2 * 8u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<int64_t>(OFF_BI + 2048u, 256).GetPhyAddr(), (__gm__ void*)((__gm__ int64_t*)ib + e2), 0, 1, e2 * 8u, 0, 0, 0, 0);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr (IsFp16) {
GlobalTensor<half> gbv; gbv.SetGlobalBuffer((__gm__ half*)vb, e2);
DataCopyPad(Ub<half>(OFF_BVAL_H, 256), gbv, DataCopyExtParams{1, uint32_t(e2 * 2u), 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
} else if ((e2 & 7u) == 0u) {
GlobalTensor<float> gbv; gbv.SetGlobalBuffer((__gm__ float*)vb, e2);
DataCopy(Ub<float>(OFF_BVAL, e2), gbv, e2);
} else {
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<float>(OFF_BVAL, 256).GetPhyAddr(), (__gm__ void*)vb, 0, 1, e2 * 4u, 0, 0, 0, 0);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
if ((e1 & 7u) == 0u) {
GlobalTensor<int64_t> gai; gai.SetGlobalBuffer((__gm__ int64_t*)ia, e1 * 2u);
DataCopy(Ub<int64_t>(OFF_AI, e1 * 2u), gai, e1 * 2u);
} else {
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<int64_t>(OFF_AI, 256).GetPhyAddr(), (__gm__ void*)ia, 0, 1, e1 * 8u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<int64_t>(OFF_AI + 2048u, 256).GetPhyAddr(), (__gm__ void*)((__gm__ int64_t*)ia + e1), 0, 1, e1 * 8u, 0, 0, 0, 0);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
if constexpr (IsFp16) {
GlobalTensor<half> gav; gav.SetGlobalBuffer((__gm__ half*)va, e1);
DataCopyPad(Ub<half>(OFF_AVAL_H, 256), gav, DataCopyExtParams{1, uint32_t(e1 * 2u), 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
} else if ((e1 & 7u) == 0u) {
GlobalTensor<float> gav; gav.SetGlobalBuffer((__gm__ float*)va, e1);
DataCopy(Ub<float>(OFF_AVAL, e1), gav, e1);
} else {
copy_gm_to_ubuf_align_b32((__ubuf__ void*)Ub<float>(OFF_AVAL, 256).GetPhyAddr(), (__gm__ void*)va, 0, 1, e1 * 4u, 0, 0, 0, 0);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
}
const uint32_t core = GetBlockIdx(), first = core * ownerRows;
const uint32_t u = uint32_t(t.u);
auto idsPtr64 = (__ubuf__ uint64_t*)Ub<int32_t>(OFF_IDS, lanes).GetPhyAddr();
idsPtr64[0] = 0x0000000100000000ULL;
idsPtr64[1] = 0x0000000300000002ULL;
idsPtr64[2] = 0x0000000500000004ULL;
idsPtr64[3] = 0x0000000700000006ULL;
SetFlag<HardEvent::S_V>(EVENT_ID0);
Duplicate(Ub<float>(OFF_ZERO, zeroFloats), 0.0f, zeroFloats);
Duplicate(Ub<float>(OFF_BROWS, 256), -1.0f, 256);
Duplicate(Ub<float>(OFF_AROWS, 256), -1.0f, 256);
Duplicate(Ub<int32_t>(OFF_CNT, 8), int32_t(0), 8);
const float loF = float(int32_t(first));
const float hiF = float(int32_t(first + ownerRows));
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if ((e2 & 7u) == 0u) Cast(Ub<int32_t>(OFF_BALL, e2 * 2u), Ub<int64_t>(OFF_BI, e2 * 2u), RoundMode::CAST_NONE, e2 * 2u);
else { Cast(Ub<int32_t>(OFF_BALL, 256), Ub<int64_t>(OFF_BI, 256), RoundMode::CAST_NONE, e2); Cast(Ub<int32_t>(OFF_BALL + 1024u, 256), Ub<int64_t>(OFF_BI + 2048u, 256), RoundMode::CAST_NONE, e2); }
PipeBarrier<PIPE_V>();
Cast(Ub<float>(OFF_BROWS, 256), Ub<int32_t>(OFF_BALL, 256), RoundMode::CAST_NONE, e2);
Adds(Ub<int32_t>(OFF_BSLOTALL, 256), Ub<int32_t>(OFF_BALL, 256), -int32_t(first), 256);
PipeBarrier<PIPE_V>();
Compares(Ub<uint8_t>(OFF_MASK + 64, 32), Ub<float>(OFF_BROWS, 256), loF, CMPMODE::GE, 256);
Compares(Ub<uint8_t>(OFF_MASK + 96, 32), Ub<float>(OFF_BROWS, 256), hiF, CMPMODE::LT, 256);
ShiftLeft(Ub<uint32_t>(OFF_BSLOTALL, 256), Ub<uint32_t>(OFF_BSLOTALL, 256), uint32_t(6), 256);
PipeBarrier<PIPE_V>();
And(Ub<uint16_t>(OFF_MASK + 64, 16), Ub<uint16_t>(OFF_MASK + 64, 16), Ub<uint16_t>(OFF_MASK + 96, 16), 16);
const uint32_t bColOff = ((e2 & 7u) == 0u) ? (e2 * 4u) : 1024u;
Add(Ub<int32_t>(OFF_BSLOTALL, 256), Ub<int32_t>(OFF_BSLOTALL, 256), Ub<int32_t>(OFF_BALL + bColOff, 256), 256);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
if constexpr (IsFp16) { Cast(Ub<float>(OFF_BVAL, 256), Ub<half>(OFF_BVAL_H, 256), RoundMode::CAST_NONE, e2); }
PipeBarrier<PIPE_V>();
{
SetMaskCount();
set_vector_mask(0, e2);
vreducev2((__ubuf__ uint32_t*)Ub<int32_t>(OFF_BSLOT_PACK, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<int32_t>(OFF_BSLOTALL, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK + 64, 8).GetPhyAddr(),
uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_BVAL_PACK, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<float>(OFF_BVAL, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK + 64, 8).GetPhyAddr(),
uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
SetMaskNorm();
}
SetFlag<HardEvent::V_S>(EVENT_ID0);
WaitFlag<HardEvent::V_S>(EVENT_ID0);
auto maskAPtr = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK, 32).GetPhyAddr();
auto maskBPtr = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK + 64, 32).GetPhyAddr();
const uint32_t bCount = uint32_t(GetBitCount<1>(maskBPtr[0]))
+ uint32_t(GetBitCount<1>(maskBPtr[1]))
+ uint32_t(GetBitCount<1>(maskBPtr[2]))
+ uint32_t(GetBitCount<1>(maskBPtr[3]));
auto bDenseLocPtr = (__ubuf__ float*)Ub<float>(OFF_BLOCAL, lanes).GetPhyAddr();
auto bOccLocPtr = (__ubuf__ float*)Ub<float>(OFF_BOCC_LOC, lanes).GetPhyAddr();
auto bSlotPackPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_BSLOT_PACK, 256).GetPhyAddr();
auto bValPackPtr = (__ubuf__ float*)Ub<float>(OFF_BVAL_PACK, 256).GetPhyAddr();
uint32_t sb = 0;
if (bCount >= 2) {
uint32_t slot0 = bSlotPackPtr[0];
uint32_t slot1 = bSlotPackPtr[1];
float v0 = bValPackPtr[0];
float v1 = bValPackPtr[1];
#pragma unroll 1
for (; sb + 1 < bCount; sb += 2) {
const float old0 = bDenseLocPtr[slot0];
const float old1 = bDenseLocPtr[slot1];
const uint32_t nSlot0 = bSlotPackPtr[sb + 2];
const uint32_t nSlot1 = bSlotPackPtr[sb + 3];
const float nV0 = bValPackPtr[sb + 2];
const float nV1 = bValPackPtr[sb + 3];
bOccLocPtr[slot0] = 1.0f;
bOccLocPtr[slot1] = 1.0f;
const float sum0 = old0 + v0;
const float sum1 = (slot0 == slot1 ? sum0 : old1) + v1;
bDenseLocPtr[slot0] = sum0;
bDenseLocPtr[slot1] = sum1;
slot0 = nSlot0;
slot1 = nSlot1;
v0 = nV0;
v1 = nV1;
}
}
if (sb < bCount) {
const uint32_t slot0 = bSlotPackPtr[sb];
bDenseLocPtr[slot0] = bDenseLocPtr[slot0] + bValPackPtr[sb];
bOccLocPtr[slot0] = 1.0f;
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
SetFlag<HardEvent::S_V>(EVENT_ID3);
WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
GM_ADDR plane1 = ic + uint64_t(u) * sizeof(int64_t);
GlobalTensor<float> gBDense;
gBDense.SetGlobalBuffer((__gm__ float*)plane1, 4096);
GlobalTensor<uint32_t> gBMask;
gBMask.SetGlobalBuffer((__gm__ uint32_t*)(plane1 + 16384), 128);
DataCopy(gBDense[first * 64], Ub<float>(OFF_BLOCAL, lanes), lanes);
WaitFlag<HardEvent::S_V>(EVENT_ID3);
Compares(Ub<uint8_t>(OFF_BMASK_LOC, lanes / 8), Ub<float>(OFF_BOCC_LOC, lanes), 0.0f, CMPMODE::GT, lanes);
SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
DataCopy(gBMask[first * 2], Ub<uint32_t>(OFF_BMASK_LOC, ownerRows * 2), ownerRows * 2);
constexpr uint16_t bReadyFlag = 3, publishedFlag = 4, releaseFlag = 5;
CrossCoreSetFlag<0, PIPE_MTE3>(bReadyFlag);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
if ((e1 & 7u) == 0u) Cast(Ub<int32_t>(OFF_AALL, e1 * 2u), Ub<int64_t>(OFF_AI, e1 * 2u), RoundMode::CAST_NONE, e1 * 2u);
else { Cast(Ub<int32_t>(OFF_AALL, 256), Ub<int64_t>(OFF_AI, 256), RoundMode::CAST_NONE, e1); Cast(Ub<int32_t>(OFF_AALL + 1024u, 256), Ub<int64_t>(OFF_AI + 2048u, 256), RoundMode::CAST_NONE, e1); }
PipeBarrier<PIPE_V>();
Cast(Ub<float>(OFF_AROWS, 256), Ub<int32_t>(OFF_AALL, 256), RoundMode::CAST_NONE, e1);
Adds(Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_AALL, 256), -int32_t(first), 256);
PipeBarrier<PIPE_V>();
Compares(Ub<uint8_t>(OFF_MASK, 32), Ub<float>(OFF_AROWS, 256), loF, CMPMODE::GE, 256);
Compares(Ub<uint8_t>(OFF_MASK + 32, 32), Ub<float>(OFF_AROWS, 256), hiF, CMPMODE::LT, 256);
ShiftLeft(Ub<uint32_t>(OFF_ARKALL, 256), Ub<uint32_t>(OFF_ARKALL, 256), uint32_t(6), 256);
PipeBarrier<PIPE_V>();
And(Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK + 32, 16), 16);
const uint32_t aColOff = ((e1 & 7u) == 0u) ? (e1 * 4u) : 1024u;
Add(Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_AALL + aColOff, 256), 256);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
if constexpr (IsFp16) { Cast(Ub<float>(OFF_AVAL, 256), Ub<half>(OFF_AVAL_H, 256), RoundMode::CAST_NONE, e1); }
PipeBarrier<PIPE_V>();
{
SetMaskCount();
set_vector_mask(0, e1);
vreducev2((__ubuf__ uint32_t*)Ub<int32_t>(OFF_ARK, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<int32_t>(OFF_ARKALL, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK, 8).GetPhyAddr(),
uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_AVPACK, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<float>(OFF_AVAL, 256).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK, 8).GetPhyAddr(),
uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
SetMaskNorm();
}
SetFlag<HardEvent::V_S>(EVENT_ID1);
Duplicate(Ub<int32_t>(OFF_PADIDX, lanes * 2), int32_t(-1), lanes * 2);
if constexpr (IsFp16) { Duplicate(Ub<half>(OFF_PADVAL_H, lanes), half(0.0f), lanes); } else { Duplicate(Ub<float>(OFF_PADVAL_H, lanes), 0.0f, lanes); }
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::S_V>(EVENT_ID0);
Adds(Ub<int32_t>(OFF_IDS + 32, 8), Ub<int32_t>(OFF_IDS, 8), int32_t(8), 8);
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 64, 16), Ub<int32_t>(OFF_IDS, 16), int32_t(16), 16);
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 128, 32), Ub<int32_t>(OFF_IDS, 32), int32_t(32), 32);
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 256, 64), Ub<int32_t>(OFF_IDS, 64), int32_t(64), 64);
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 512, 128), Ub<int32_t>(OFF_IDS, 128), int32_t(128), 128);
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 1024, 256), Ub<int32_t>(OFF_IDS, 256), int32_t(256), 256);
if constexpr (lanes == 1024) {
PipeBarrier<PIPE_V>();
Adds(Ub<int32_t>(OFF_IDS + 2048, 512), Ub<int32_t>(OFF_IDS, 512), int32_t(512), 512);
}
CrossCoreWaitFlag<>(bReadyFlag);
DataCopy(Ub<uint32_t>(OFF_BMASK_ALL, 128), gBMask, 128);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
DataCopy(Ub<float>(OFF_BDENSE_ALL, 4096), gBDense, 4096);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
auto aRKPtr = (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ARK, 256).GetPhyAddr();
auto aVPackPtr = (__ubuf__ float*)Ub<float>(OFF_AVPACK, 256).GetPhyAddr();
auto bMaskAllPtr = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_BMASK_ALL, 128).GetPhyAddr();
auto mark = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_ROWPAT, rowPatternWords).GetPhyAddr();
WaitFlag<HardEvent::V_S>(EVENT_ID1);
const uint32_t aCount = uint32_t(GetBitCount<1>(maskAPtr[0]))
+ uint32_t(GetBitCount<1>(maskAPtr[1]))
+ uint32_t(GetBitCount<1>(maskAPtr[2]))
+ uint32_t(GetBitCount<1>(maskAPtr[3]));
WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
uint32_t out = 0;
if (aCount) {
uint32_t s = 0;
if (aCount >= 2) {
uint32_t rk0 = aRKPtr[0];
uint32_t rk1 = aRKPtr[1];
#pragma unroll 1
for (; s + 1 < aCount; s += 2) {
const uint64_t bm0 = bMaskAllPtr[rk0 & 63U];
const uint64_t bm1 = bMaskAllPtr[rk1 & 63U];
const uint32_t o0 = (rk0 >> 6) << 2;
const uint32_t o1 = (rk1 >> 6) << 2;
const uint64_t cur0 = mark[o0];
const uint64_t cur1 = mark[o1];
rk0 = aRKPtr[s + 2];
rk1 = aRKPtr[s + 3];
const uint64_t nxt0 = cur0 | bm0;
const uint64_t nxt1 = (o0 == o1 ? nxt0 : cur1) | bm1;
mark[o0] = nxt0;
mark[o1] = nxt1;
}
}
if (s < aCount) {
const uint32_t rk0 = aRKPtr[s];
const uint32_t o0 = (rk0 >> 6) << 2;
mark[o0] |= bMaskAllPtr[rk0 & 63U];
}
out = uint32_t(GetBitCount<1>(mark[0]))
+ uint32_t(GetBitCount<1>(mark[4]))
+ uint32_t(GetBitCount<1>(mark[8]))
+ uint32_t(GetBitCount<1>(mark[12]))
+ uint32_t(GetBitCount<1>(mark[16]))
+ uint32_t(GetBitCount<1>(mark[20]))
+ uint32_t(GetBitCount<1>(mark[24]))
+ uint32_t(GetBitCount<1>(mark[28]));
if constexpr (ownerRows == 16) {
#pragma unroll
for (uint32_t row = 8; row < ownerRows; ++row) {
out += uint32_t(GetBitCount<1>(mark[row * 4]));
}
}
}
((__ubuf__ int32_t*)Ub<int32_t>(OFF_CNT, 8).GetPhyAddr())[0] = int32_t(out);
SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
const uint32_t safeLimit = ((2u * u - 32u) & ~3u) - u;
GlobalTensor<int32_t> shared;
shared.SetGlobalBuffer((__gm__ int32_t*)(ic + uint64_t(u + safeLimit) * sizeof(int64_t)), owners * 8);
DataCopy(shared[core * 8], Ub<int32_t>(OFF_CNT, 8), 8);
WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
CrossCoreSetFlag<0, PIPE_MTE3>(publishedFlag);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
if (out) {
SetFlag<HardEvent::S_V>(EVENT_ID2);
WaitFlag<HardEvent::S_V>(EVENT_ID2);
SetMaskNorm();
SetVectorMask<float>(64);
uint32_t dirtyRows = 0;
uint32_t rkCur = aRKPtr[0];
float vCur = aVPackPtr[0];
#pragma unroll 1
for (uint32_t s = 0; s < aCount; ++s) {
const uint32_t r = rkCur >> 6;
const uint32_t k = rkCur & 63U;
const float scaleA = vCur;
rkCur = aRKPtr[s + 1];
vCur = aVPackPtr[s + 1];
const uint32_t rbit = 1U << r;
if (dirtyRows & rbit) {
PipeBarrier<PIPE_V>();
dirtyRows = 0;
}
Axpy<float, float, false>(Ub<float>(OFF_SUMS + r * 256, 64),
Ub<float>(OFF_BDENSE_ALL + k * 256, 64),
scaleA, uint64_t(64), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
dirtyRows |= rbit;
}
ResetMask();
PipeBarrier<PIPE_V>();
SetMaskNorm();
set_vector_mask(0, 0);
vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_COMPACT, lanes).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<float>(OFF_SUMS, lanes).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ROWPAT, rowPatternWords).GetPhyAddr(),
uint8_t(ownerRows), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(1));
vreducev2((__ubuf__ uint32_t*)Ub<int32_t>(OFF_COLS, lanes).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<int32_t>(OFF_IDS, lanes).GetPhyAddr(),
(__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ROWPAT, rowPatternWords).GetPhyAddr(),
uint8_t(ownerRows), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(1));
SetMaskNorm();
PipeBarrier<PIPE_V>();
const uint8_t reps64 = uint8_t((out + 63U) >> 6);
const uint8_t reps32 = uint8_t((out + 31U) >> 5);
SetVectorMask<float>(64);
if constexpr (IsFp16) { Cast<half, float, false>(Ub<half>(OFF_COMPACT_H, lanes), Ub<float>(OFF_COMPACT, lanes),
RoundMode::CAST_RINT, uint64_t(64), reps64, UnaryRepeatParams{1, 1, 4, 8}); }
ShiftRight<uint32_t, false>(Ub<uint32_t>(OFF_ROWNUMS, lanes), Ub<uint32_t>(OFF_COLS, lanes),
uint32_t(6), uint64_t(64), reps64, UnaryRepeatParams{1, 1, 8, 8});
PipeBarrier<PIPE_V>();
ShiftLeft<uint32_t, false>(Ub<uint32_t>(OFF_ROWBASE, lanes), Ub<uint32_t>(OFF_ROWNUMS, lanes),
uint32_t(6), uint64_t(64), reps64, UnaryRepeatParams{1, 1, 8, 8});
Adds<int32_t, false>(Ub<int32_t>(OFF_ROWNUMS, lanes), Ub<int32_t>(OFF_ROWNUMS, lanes),
int32_t(first), uint64_t(64), reps64, UnaryRepeatParams{1, 1, 8, 8});
PipeBarrier<PIPE_V>();
Sub<int32_t, false>(Ub<int32_t>(OFF_COLS, lanes), Ub<int32_t>(OFF_COLS, lanes),
Ub<int32_t>(OFF_ROWBASE, lanes), uint64_t(64), reps64, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
PipeBarrier<PIPE_V>();
SetVectorMask<int64_t>(32);
Cast<int64_t, int32_t, false>(Ub<int64_t>(OFF_ROWOUT, lanes), Ub<int32_t>(OFF_ROWNUMS, lanes),
RoundMode::CAST_NONE, uint64_t(32), reps32, UnaryRepeatParams{1, 1, 8, 4});
Cast<int64_t, int32_t, false>(Ub<int64_t>(OFF_COLOUT, lanes), Ub<int32_t>(OFF_COLS, lanes),
RoundMode::CAST_NONE, uint64_t(32), reps32, UnaryRepeatParams{1, 1, 8, 4});
ResetMask();
SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
}
CrossCoreWaitFlag<>(publishedFlag);
DataCopy(Ub<int32_t>(OFF_ALL, 64), shared, owners * 8);
CrossCoreSetFlag<0, PIPE_MTE2>(releaseFlag);
SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
auto allPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_ALL, 64).GetPhyAddr();
const uint32_t cnt0 = allPtr[0], cnt1 = allPtr[8], cnt2 = allPtr[16], cnt3 = allPtr[24];
uint32_t total = cnt0 + cnt1 + cnt2 + cnt3;
uint32_t offset = 0;
if (core > 0) offset += cnt0;
if (core > 1) offset += cnt1;
if (core > 2) offset += cnt2;
if constexpr (owners == 8) {
const uint32_t cnt4 = allPtr[32], cnt5 = allPtr[40], cnt6 = allPtr[48], cnt7 = allPtr[56];
total += cnt4 + cnt5 + cnt6 + cnt7;
if (core > 3) offset += cnt3;
if (core > 4) offset += cnt4;
if (core > 5) offset += cnt5;
if (core > 6) offset += cnt6;
}
GlobalTensor<int64_t> gi;
GlobalTensor<half> gv;
gi.SetGlobalBuffer((__gm__ int64_t*)ic, u * 2);
gv.SetGlobalBuffer((__gm__ half*)vc, u);
const uint32_t begin = total + first * 64;
const uint32_t n = begin < u ? (u - begin < lanes ? u - begin : lanes) : 0;
const bool deferOutCol = out && (offset + out > safeLimit);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
if (n) {
DataCopyPad(gi[begin], Ub<int64_t>(OFF_PADIDX, lanes), DataCopyExtParams{1, n * 8, 0, 0, 0});
if constexpr (IsFp16) { DataCopyPad(gv[begin], Ub<half>(OFF_PADVAL_H, lanes), DataCopyExtParams{1, n * 2, 0, 0, 0}); } else { GlobalTensor<float> gvf; gvf.SetGlobalBuffer((__gm__ float*)vc, u); DataCopyPad(gvf[begin], Ub<float>(OFF_PADVAL_H, lanes), DataCopyExtParams{1, n * 4, 0, 0, 0}); }
if (begin < safeLimit) {
const uint32_t preN = (begin + n <= safeLimit) ? n : (safeLimit - begin);
DataCopyPad(gi[u + begin], Ub<int64_t>(OFF_PADIDX, lanes), DataCopyExtParams{1, preN * 8, 0, 0, 0});
}
}
if (out) {
WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
DataCopyPad(gi[offset], Ub<int64_t>(OFF_ROWOUT, lanes), DataCopyExtParams{1, out * 8, 0, 0, 0});
if constexpr (IsFp16) { DataCopyPad(gv[offset], Ub<half>(OFF_COMPACT_H, lanes), DataCopyExtParams{1, out * 2, 0, 0, 0}); } else { GlobalTensor<float> gvf; gvf.SetGlobalBuffer((__gm__ float*)vc, u); DataCopyPad(gvf[offset], Ub<float>(OFF_COMPACT, lanes), DataCopyExtParams{1, out * 4, 0, 0, 0}); }
if (!deferOutCol) {
DataCopyPad(gi[u + offset], Ub<int64_t>(OFF_COLOUT, lanes), DataCopyExtParams{1, out * 8, 0, 0, 0});
}
}
CrossCoreWaitFlag<>(releaseFlag);
if (deferOutCol) {
DataCopyPad(gi[u + offset], Ub<int64_t>(OFF_COLOUT, lanes), DataCopyExtParams{1, out * 8, 0, 0, 0});
}
if (n && (begin + n > safeLimit)) {
const uint32_t postBegin = (begin > safeLimit) ? begin : safeLimit;
const uint32_t postN = begin + n - postBegin;
DataCopyPad(gi[u + postBegin], Ub<int64_t>(OFF_PADIDX, lanes), DataCopyExtParams{1, postN * 8, 0, 0, 0});
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}
}  // namespace
