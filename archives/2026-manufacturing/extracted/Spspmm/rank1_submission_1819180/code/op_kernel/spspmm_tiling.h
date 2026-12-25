#pragma once
#include <cstdint>
namespace SpspmmLaunchConfig { constexpr uint32_t Fp16SetOwners = 10; }
struct SpspmmTilingData { uint64_t m, k, n, e1, e2, u; };

#ifdef SPSPMM_INCLUDE_DEVICE_CLASSES
using namespace AscendC;
template<class T, uint32_t HEAD_SIZE=65536> class SpspmmSerial {
public:
    __aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        auto aidx=(__gm__ int64_t*)ia; auto bidx=(__gm__ int64_t*)ib; auto cidx=(__gm__ int64_t*)ic;
        auto av=(__gm__ T*)va; auto bv=(__gm__ T*)vb; auto cv=(__gm__ T*)vc;
        struct Accumulator { float sum; int32_t present; };
        union Cell { Accumulator entry; int64_t row; };
        static_assert(sizeof(Cell)==sizeof(int64_t));
        auto slots=(__gm__ Cell*)ic;
        auto links=(__gm__ int32_t*)(cidx+t.u);
        // The second output plane holds a stable B row list until compaction starts.
        const bool indexed=t.k+t.e2<=2*t.u;
        if(indexed){
            for(uint64_t k=0;k<t.k;++k)links[k]=-1;
            for(int64_t b=int64_t(t.e2)-1;b>=0;--b){
                uint64_t k=uint64_t(bidx[b]);links[t.k+b]=links[k];links[k]=int32_t(b);
            }
        }
        for(uint64_t pos=0;pos<t.u;++pos){slots[pos].entry.sum=0.0f;slots[pos].entry.present=0;}
        for(uint64_t a=0;a<t.e1;++a){
            const uint64_t row=uint64_t(aidx[a]),inner=uint64_t(aidx[t.e1+a]);
            const float coefficient=float(av[a]);
            int64_t b=indexed?int64_t(links[inner]):0;
            while(b>=0 && uint64_t(b)<t.e2){
                if(indexed || uint64_t(bidx[b])==inner){
                    const uint64_t slot=row*t.n+uint64_t(bidx[t.e2+b]);
                    float product=coefficient*float(bv[b]);
                    slots[slot].entry.sum=slots[slot].entry.sum+product;
                    slots[slot].entry.present=1;
                }
                b=indexed?int64_t(links[t.k+b]):b+1;
            }
        }
        uint64_t out=0;
        for(uint64_t slot=0;slot<t.u;++slot){
            if(slots[slot].entry.present){
                float value=slots[slot].entry.sum;
                slots[out].row=int64_t(slot/t.n);cidx[t.u+out]=int64_t(slot%t.n);cv[out]=T(value);++out;
            }
        }
        for(;out<t.u;++out){cidx[out]=-1;cidx[t.u+out]=-1;cv[out]=T(0);}
        dcci(cidx, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    }
};
template<class T> class SpspmmStableRows {
public:
    __aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        auto aidx=(__gm__ int64_t*)ia; auto bidx=(__gm__ int64_t*)ib; auto cidx=(__gm__ int64_t*)ic;
        auto av=(__gm__ T*)va; auto bv=(__gm__ T*)vb; auto cv=(__gm__ T*)vc;
        uint64_t offset=(t.u*4+511)/512*512;
        auto sums=(__gm__ float*)workspace;
        auto present=(__gm__ int32_t*)(workspace+offset);
        // Stable grouping retains every COO entry, including repeated coordinates.
        auto bc=(__gm__ int32_t*)(workspace+2*offset);
        auto bvpack=(__gm__ float*)(bc+t.e2);
        auto br=(__gm__ int32_t*)(bvpack+t.e2);
        auto cursor=br+t.k+1;
        auto ah=cursor+t.k;
        auto an=ah+t.m;
        for(uint64_t k=0;k<=t.k;++k)br[k]=0;
        for(uint64_t b=0;b<t.e2;++b)br[uint64_t(bidx[b])+1]++;
        for(uint64_t k=0;k<t.k;++k){br[k+1]+=br[k];cursor[k]=br[k];}
        for(uint64_t b=0;b<t.e2;++b){
            int32_t p=cursor[uint64_t(bidx[b])]++;
            bc[p]=int32_t(bidx[t.e2+b]);bvpack[p]=float(bv[b]);
        }
        for(uint64_t i=0;i<t.m;++i)ah[i]=-1;
        for(int64_t a=int64_t(t.e1)-1;a>=0;--a){uint64_t i=uint64_t(aidx[a]);an[a]=ah[i];ah[i]=int32_t(a);}
        // Flush scalar cache before DMA writes, then wait before scalar GM reads.
        dcci(sums,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
        TPipe clearPipe;
        TBuf<QuePosition::VECCALC> clearBuffer;
        clearPipe.InitBuffer(clearBuffer,16384);
        auto zeros=clearBuffer.Get<float>();
        Duplicate(zeros,0.0f,4096);
        auto vm=clearPipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(vm); WaitFlag<HardEvent::V_MTE3>(vm);
        GlobalTensor<float> target;
        uint32_t total=uint32_t(2*offset/4);
        target.SetGlobalBuffer(sums,total);
        auto sm=clearPipe.FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(sm); WaitFlag<HardEvent::S_MTE3>(sm);
        for(uint32_t pos=0;pos<total;pos+=4096){
            uint32_t count=(total-pos<4096)?total-pos:4096;
            DataCopy(target[pos],zeros,count);
        }
        auto ms=clearPipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(ms); WaitFlag<HardEvent::MTE3_S>(ms);
        dcci(sums,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
        for(uint64_t i=0;i<t.m;++i){
            for(int32_t a=ah[i];a>=0;a=an[a]){
                int64_t inner=aidx[t.e1+a];
                float value=(float)av[a];
                for(int32_t b=br[inner];b<br[inner+1];++b){
                    uint64_t slot=i*t.n+uint64_t(bc[b]);
                    float product=value*bvpack[b];
                    sums[slot]=sums[slot]+product;
                    present[slot]=1;
                }
            }
        }
        uint64_t out=0;
        for(uint64_t slot=0;slot<t.u;++slot){
            if(present[slot]){
                cidx[out]=int64_t(slot/t.n);cidx[t.u+out]=int64_t(slot%t.n);
                cv[out]=(T)sums[slot];++out;
            }
        }
        for(;out<t.u;++out){cidx[out]=int64_t(-1);cidx[t.u+out]=int64_t(-1);cv[out]=(T)0;}
        dcci(cidx, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    }
};
// Diagnostic prerequisite: row-local scratch, stable links preserve every contribution.
// Instantiated only behind resource guards whose UB requirements have been checked.
template<class T, bool VECTOR_INIT=false> class SpspmmRowUb {
public:
    __aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace,
                               const __gm__ SpspmmTilingData &t) {
        auto aidx=(__gm__ int64_t*)ia; auto bidx=(__gm__ int64_t*)ib;
        auto av=(__gm__ T*)va; auto bv=(__gm__ T*)vb;
        auto cidx=(__gm__ int64_t*)ic; auto cv=(__gm__ T*)vc;
        TPipe pipe;
        TBuf<QuePosition::VECCALC> storage;
        uint32_t bytes=uint32_t((8*t.n+4*(t.m+t.k+t.e1+t.e2)+31)&~31ULL);
        pipe.InitBuffer(storage,bytes);
        auto local=storage.Get<uint8_t>();
        auto sums=(__ubuf__ float*)local.GetPhyAddr();
        auto present=(__ubuf__ int32_t*)(sums+t.n);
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
        uint64_t out=0;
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
                    present[col]=1;
                }
            }
            for(uint64_t col=0;col<t.n;++col){
                if(present[col]){
                    cidx[out]=int64_t(row);cidx[t.u+out]=int64_t(col);
                    cv[out]=(T)sums[col];++out;
                }
            }
        }
        for(;out<t.u;++out){cidx[out]=-1;cidx[t.u+out]=-1;cv[out]=(T)0;}
        dcci(cidx,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
    }
};

// Exact input-dependent proof of no matching inner coordinate. Otherwise use the original path.
template<class T,bool PROVE_DISJOINT=false> class SpspmmFullSetProof {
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
                // Expanded k-set bitmap: exact 0/1, independent of numerical input values.
                Duplicate(f,0.0f,256);PipeBarrier<PIPE_ALL>();
                auto present=(__ubuf__ float*)f.GetPhyAddr();
                for(uint32_t q=0;q<1000;++q)present[uint32_t(ints.GetValue(q))]=1.0f;
                auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
                auto offsets=ints.ReinterpretCast<uint32_t>()[1024];ShiftLeft(offsets,offsets,uint32_t(2),1000);PipeBarrier<PIPE_V>();
                auto membership=raw.Get<float>();Gather(membership,f,offsets,uint32_t(0),1000);PipeBarrier<PIPE_V>();
                ReduceMax(r,membership,scratch,1000);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
                if(r.GetValue(0)>0.0f)return false;
            }else{return false;}
        }
        auto pi=oi.Get<int64_t>();auto pv=ov.Get<T>();
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),10000);Duplicate(pv,T(0),5000);
        auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,80000);GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,40000);
        uint32_t off=GetBlockIdx()*5000;DataCopy(gi[off],pi,5000);DataCopy(gi[40000+off],pi,5000);
        if constexpr(sizeof(T)==2) {
            // 5000 FP16 values occupy10000bytes; padded DMA handles non32byte-aligned tail and offsets.
            DataCopyPad(gv[off],pv,DataCopyExtParams{1,10000,0,0,0});
        } else {DataCopy(gv[off],pv,5000);}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);return true;
    }
};
template<class T,bool PROVE_DISJOINT=false> class SpspmmFullSetProofUnrolled {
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
                // Expanded k-set bitmap: exact 0/1, independent of numerical input values.
                Duplicate(f,0.0f,256);PipeBarrier<PIPE_ALL>();
                auto present=(__ubuf__ float*)f.GetPhyAddr();
                #pragma unroll 4
                for(uint32_t q=0;q<1000;++q)present[uint32_t(ints.GetValue(q))]=1.0f;
                auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
                auto offsets=ints.ReinterpretCast<uint32_t>()[1024];ShiftLeft(offsets,offsets,uint32_t(2),1000);PipeBarrier<PIPE_V>();
                auto membership=raw.Get<float>();Gather(membership,f,offsets,uint32_t(0),1000);PipeBarrier<PIPE_V>();
                ReduceMax(r,membership,scratch,1000);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
                if(r.GetValue(0)>0.0f)return false;
            }else{return false;}
        }
        auto pi=oi.Get<int64_t>();auto pv=ov.Get<T>();
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),10000);Duplicate(pv,T(0),5000);
        auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,80000);GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,40000);
        uint32_t off=GetBlockIdx()*5000;DataCopy(gi[off],pi,5000);DataCopy(gi[40000+off],pi,5000);
        if constexpr(sizeof(T)==2) {
            // 5000 FP16 values occupy10000bytes; padded DMA handles non32byte-aligned tail and offsets.
            DataCopyPad(gv[off],pv,DataCopyExtParams{1,10000,0,0,0});
        } else {DataCopy(gv[off],pv,5000);}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);return true;
    }
};
template<class T, uint32_t RowsPerTask> class SpspmmSmallRows {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, last=first+RowsPerTask;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);
        pipe.InitBuffer(padidx,4096);pipe.InitBuffer(padval,2048);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto next=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(pv,T(0),512);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k)head[k]=-1;
        uint32_t cachedK=64;int32_t cachedHead=-1;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedHead=head[k];cachedBits=0;
            }
            next[b]=cachedHead;cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64)present[cachedRow]|=cachedRowBits;
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k];b>=0;b=next[b]){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64)present[cachedRow]|=cachedRowBits;
        uint32_t offset=0,total=0;
        for(uint32_t word=0;word<64;++word){
            uint32_t count=uint32_t(GetBitCount<1>(present[word]));
            if(word<first)offset+=count;total+=count;
        }
        uint32_t out=0;
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];while(bits){uint32_t slot=word*64+uint32_t(__builtin_ctzll(bits));bits&=bits-1;
                rp[out]=slot>>6;cp[out]=slot&63;vp[out]=T(sums[slot]);++out;}
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(RowsPerTask*64);
        if(begin<u){uint32_t count=u-begin;if(count>RowsPerTask*64)count=RowsPerTask*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T, uint32_t RowsPerTask> class SpspmmSmallRowsCounted {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, last=first+RowsPerTask;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);
        pipe.InitBuffer(padidx,4096);pipe.InitBuffer(padval,2048);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto next=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(pv,T(0),512);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k)head[k]=-1;
        uint32_t cachedK=64;int32_t cachedHead=-1;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedHead=head[k];cachedBits=0;
            }
            next[b]=cachedHead;cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
        uint32_t offset=0,total=0;
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64){present[cachedRow]|=cachedRowBits;uint32_t count=uint32_t(GetBitCount<1>(cachedRowBits));total+=count;if(cachedRow<first)offset+=count;}
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k];b>=0;b=next[b]){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64){present[cachedRow]|=cachedRowBits;uint32_t count=uint32_t(GetBitCount<1>(cachedRowBits));total+=count;if(cachedRow<first)offset+=count;}
        uint32_t out=0;
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];while(bits){uint32_t slot=word*64+uint32_t(__builtin_ctzll(bits));bits&=bits-1;
                rp[out]=slot>>6;cp[out]=slot&63;vp[out]=T(sums[slot]);++out;}
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(RowsPerTask*64);
        if(begin<u){uint32_t count=u-begin;if(count>RowsPerTask*64)count=RowsPerTask*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T, uint32_t RowsPerTask> class SpspmmSmallRowsSorted {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, last=first+RowsPerTask;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);
        pipe.InitBuffer(padidx,4096);pipe.InitBuffer(padval,2048);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto ends=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(pv,T(0),512);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k){head[k]=0;ends[k]=0;}
        uint32_t cachedK=64;int32_t cachedHead=0,cachedEnd=0;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;ends[cachedK]=cachedEnd;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedEnd=b+1;cachedBits=0;
            }
            cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;ends[cachedK]=cachedEnd;mb[cachedK]|=cachedBits;}
        uint32_t offset=0,total=0;
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64){present[cachedRow]|=cachedRowBits;uint32_t count=uint32_t(GetBitCount<1>(cachedRowBits));total+=count;if(cachedRow<first)offset+=count;}
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k],end=ends[k];b<end;++b){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64){present[cachedRow]|=cachedRowBits;uint32_t count=uint32_t(GetBitCount<1>(cachedRowBits));total+=count;if(cachedRow<first)offset+=count;}
        uint32_t out=0;
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];while(bits){uint32_t slot=word*64+uint32_t(__builtin_ctzll(bits));bits&=bits-1;
                rp[out]=slot>>6;cp[out]=slot&63;vp[out]=T(sums[slot]);++out;}
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(RowsPerTask*64);
        if(begin<u){uint32_t count=u-begin;if(count>RowsPerTask*64)count=RowsPerTask*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T, uint32_t RowsPerTask> class SpspmmSmallRowsGather {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t ownerRows=64/GetBlockNum(), lanes=ownerRows*64;
        const uint32_t core=GetBlockIdx(), first=core*ownerRows, last=first+ownerRows;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,lanes*8);pipe.InitBuffer(oj,lanes*8);pipe.InitBuffer(ov,lanes*4);
        pipe.InitBuffer(padidx,lanes*8);pipe.InitBuffer(padval,lanes*4);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto next=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),2*lanes);Duplicate(pv,T(0),lanes);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k)head[k]=-1;
        uint32_t cachedK=64;int32_t cachedHead=-1;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedHead=head[k];cachedBits=0;
            }
            next[b]=cachedHead;cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64)present[cachedRow]|=cachedRowBits;
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k];b>=0;b=next[b]){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64)present[cachedRow]|=cachedRowBits;
        uint32_t offset=0,total=0;
        for(uint32_t word=0;word<64;++word){
            uint32_t count=uint32_t(GetBitCount<1>(present[word]));
            if(word<first)offset+=count;total+=count;
        }
        TBuf<QuePosition::VECCALC> compactIndices;pipe.InitBuffer(compactIndices,lanes*12);
        auto identity=compactIndices.Get<int32_t>();auto slots=identity[lanes];auto columns=identity[2*lanes];
        CreateVecIndex(identity,int32_t(first*64),lanes);Duplicate(bmask,uint32_t(0),ownerRows*8);
        SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto expanded=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        for(uint32_t row=0;row<ownerRows;++row)expanded[row*4]=present[first+row];
        auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
        uint64_t kept=0;
        GatherMask(vv,storage.Get<float>()[first*64],bmask,false,0,GatherMaskParams{1,uint8_t(ownerRows),8,1},kept);PipeBarrier<PIPE_V>();
        GatherMask(slots,identity,bmask,false,0,GatherMaskParams{1,uint8_t(ownerRows),8,1},kept);
        SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t out=uint32_t(GetGatherMaskRemainCount());
        if(out){
            ShiftRight(identity.ReinterpretCast<uint32_t>(),slots.ReinterpretCast<uint32_t>(),uint32_t(6),out);PipeBarrier<PIPE_V>();
            ShiftLeft(columns.ReinterpretCast<uint32_t>(),identity.ReinterpretCast<uint32_t>(),uint32_t(6),out);PipeBarrier<PIPE_V>();
            Sub(columns,slots,columns,out);PipeBarrier<PIPE_V>();
            Cast(ri,identity,RoundMode::CAST_NONE,out);Cast(ci,columns,RoundMode::CAST_NONE,out);
            auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(ownerRows*64);
        if(begin<u){uint32_t count=u-begin;if(count>ownerRows*64)count=ownerRows*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T> class SpspmmSmallOwnerJoin {
    template<bool PackedInputs>
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __aicore__ __attribute__((noinline)) void Impl(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
#else
    __aicore__ inline void Impl(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
#endif
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        const uint32_t owners=GetBlockNum(), core=GetBlockIdx();
        uint32_t first=core*(64/owners),last=first+64/owners;
#if !defined(ORIG_DTYPE_VALUEA) || (ORIG_DTYPE_VALUEA != DT_FLOAT && ORIG_DTYPE_VALUEA != DT_FLOAT16)
        if(owners==16 && e1){
            auto ready=pipe.FetchEventID(HardEvent::MTE2_S);
            SetFlag<HardEvent::MTE2_S>(ready);WaitFlag<HardEvent::MTE2_S>(ready);
            uint32_t anchor[5]={0,16,32,48,64};
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
            uint32_t previous=0;
            bool ordered=true;
#endif
            // Clipping keeps boundaries monotone, even for interleaved COO storage.
            for(uint32_t j=1;j<4;++j){
                uint32_t sample=uint32_t(ai.GetValue(e1*j/4)), center=16*j;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
                ordered=ordered && previous<=sample;
                previous=sample;
                // Reserve one row for each owner in this group and every group that follows.
                uint32_t low=anchor[j-1]+4,high=64-(4-j)*4;
                if(sample+2>=center && sample<=center+2)sample=center;
                anchor[j]=sample<low?low:(sample>high?high:sample);
#else
                uint32_t low=center-8,high=center+4;
                anchor[j]=(sample+2>=center && sample<=center+2)?center:
                          (sample<low?low:(sample>high?high:sample));
#endif
            }
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
            // Only a monotone sequence of samples can estimate cumulative row work.
            if(ordered){
#endif
                uint32_t g=core/4,r=core%4,width=anchor[g+1]-anchor[g];
                first=anchor[g]+width*r/4;last=anchor[g]+width*(r+1)/4;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
            }
#endif
        }
#endif
        const uint32_t ownerRows=last-first,lanes=ownerRows*64;
        TBuf<QuePosition::VECCALC> keys, selection, rowBuffer, output, exchange;
        pipe.InitBuffer(keys,4096);
        pipe.InitBuffer(selection,11264);
        pipe.InitBuffer(rowBuffer,lanes*4+ownerRows*32);
        pipe.InitBuffer(output,lanes*32);
        pipe.InitBuffer(exchange,(owners+1)*32);
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
        TBuf<QuePosition::VECCALC> suffixData;
        pipe.InitBuffer(suffixData,lanes*(sizeof(int64_t)+sizeof(T)));
        auto padIndex=suffixData.Get<int64_t>();
        auto padValue=suffixData.Get<T>()[lanes*(sizeof(int64_t)/sizeof(T))];
        Duplicate(padIndex.ReinterpretCast<int32_t>(),int32_t(-1),lanes*2);
        Duplicate(padValue,T(0),lanes);
#endif
        auto aKeys=keys.Get<int32_t>(), bKeys=aKeys[256];
        auto aRows=keys.Get<float>()[512], bRows=keys.Get<float>()[768];
        auto ids=selection.Get<int32_t>(), aSlots=ids[1024];
        auto maskData=selection.Get<uint8_t>()[9216];
        auto pattern=selection.Get<uint32_t>()[2432];
        auto sums=rowBuffer.Get<float>();
        auto rowPattern=rowBuffer.Get<uint32_t>()[lanes];
        auto mark=(__ubuf__ uint64_t*)rowPattern.GetPhyAddr();
        Duplicate(sums,0.0f,lanes);Duplicate(rowPattern,uint32_t(0),ownerRows*8);
        Duplicate(aRows,-1.0f,256);Duplicate(bRows,-1.0f,256);
        Duplicate(pattern,uint32_t(0),128);CreateVecIndex(ids,int32_t(0),1024);
        auto input=pipe.FetchEventID(HardEvent::MTE2_V);
        SetFlag<HardEvent::MTE2_V>(input);WaitFlag<HardEvent::MTE2_V>(input);
        GatherMaskParams extract;extract.repeatTimes=1;uint64_t kept=0;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
        // This output staging buffer is unused until the complete matching pass ends.
        auto weights=output.Get<float>();
        Cast(weights,bval,RoundMode::CAST_NONE,e2);
#endif
        GatherMask(aKeys,ai.ReinterpretCast<int32_t>(),uint8_t(1),true,e1*2,extract,kept);
        GatherMask(bKeys,bi.ReinterpretCast<int32_t>(),uint8_t(1),true,e2*2,extract,kept);
        PipeBarrier<PIPE_V>();
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
        Cast(aRows,aKeys,RoundMode::CAST_NONE,e1);
        // The small-owner dispatch bounds inner keys to six bits. The high projection
        // keeps the -1 sentinel in padded B lanes, so those lanes cannot match.
        auto highKeys = selection.Get<uint32_t>()[1280];
        auto lowKeys = selection.Get<uint32_t>()[1536];
        auto lowRows = selection.Get<float>()[1792];
        auto positionMasks = selection.Get<uint8_t>()[8192];
        ShiftRight(highKeys,bKeys.ReinterpretCast<uint32_t>(),uint32_t(3),e2);
        PipeBarrier<PIPE_V>();
        ShiftLeft(lowKeys,highKeys,uint32_t(3),e2);
        Cast(bRows,highKeys.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,e2);
        Duplicate(lowRows,-1.0f,256);
        PipeBarrier<PIPE_V>();
        Sub(lowKeys.ReinterpretCast<int32_t>(),bKeys,lowKeys.ReinterpretCast<int32_t>(),e2);
        PipeBarrier<PIPE_V>();
        Cast(lowRows,lowKeys.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,e2);
        PipeBarrier<PIPE_V>();
        for(int32_t bucket=0;bucket<8;++bucket){
            Compares(positionMasks[bucket*32],bRows,float(bucket),CMPMODE::EQ,256);
            Compares(positionMasks[(8+bucket)*32],lowRows,float(bucket),CMPMODE::EQ,256);
        }
#else
        Cast(aRows,aKeys,RoundMode::CAST_NONE,e1);Cast(bRows,bKeys,RoundMode::CAST_NONE,e2);
#endif
        PipeBarrier<PIPE_V>();
        Compares(maskData,aRows,float(int32_t(first)),CMPMODE::GE,256);
        Compares(maskData[32],aRows,float(int32_t(first+ownerRows)),CMPMODE::LT,256);
        PipeBarrier<PIPE_ALL>();
        auto maskWords=(__ubuf__ uint64_t*)maskData.GetPhyAddr();
        auto patternWords=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        for(uint32_t w=0;w<4;++w)patternWords[w*4]=maskWords[w]&maskWords[4+w];
        PipeBarrier<PIPE_ALL>();
        GatherMask(aSlots,ids,pattern,false,0,GatherMaskParams{1,4,8,1},kept);
        PipeBarrier<PIPE_ALL>();
        uint32_t aCount=uint32_t(GetGatherMaskRemainCount());
        auto aIdx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bIdx=(__ubuf__ int64_t*)bi.GetPhyAddr();
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ float*)weights.GetPhyAddr();
#else
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
#endif
        auto dense=(__ubuf__ float*)sums.GetPhyAddr();
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
        auto positions=(__ubuf__ uint64_t*)positionMasks.GetPhyAddr();
        for(uint32_t slot=0;slot<aCount;++slot){
                uint32_t a=uint32_t(aSlots.GetValue(slot));
                uint32_t row=uint32_t(aIdx[a])-first;
                uint32_t key=uint32_t(aIdx[200+a]);
                auto highPositions=positions+(key>>3)*4;
                auto lowPositions=positions+(8+(key&7))*4;
#else
        // Each comparison writes one 32-byte mask before the gather pattern.
        constexpr uint32_t maskBytes=2432*sizeof(uint32_t)-9216;
        constexpr uint32_t batchCapacity=maskBytes/32;
        for(uint32_t lo=0;lo<aCount;lo+=batchCapacity){
            uint32_t batch=aCount-lo<batchCapacity?aCount-lo:batchCapacity;
            uint32_t selected[batchCapacity];
            for(uint32_t q=0;q<batch;++q){
                selected[q]=uint32_t(aSlots.GetValue(lo+q));
                float key=float(int32_t(aIdx[200+selected[q]]));
                Compares(maskData[q*32],bRows,key,CMPMODE::EQ,256);
            }
            PipeBarrier<PIPE_ALL>();
            // Each compare produces four 64-bit words of B positions.
            // Walking their set bits preserves COO order, including duplicate coordinates.
            for(uint32_t q=0;q<batch;++q){
                uint32_t a=selected[q], row=uint32_t(aIdx[a])-first;
#endif
                auto rowSums=dense+row*64;
                float value=float(av[a]);
                uint64_t columns=mark[row*4];
                for(uint32_t w=0;w<4;++w){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT16
                    uint64_t live=highPositions[w]&lowPositions[w];
#else
                    uint64_t live=maskWords[q*4+w];
#endif
                    while(live){
                        uint32_t b=w*64+uint32_t(GetSFFValue<1>(live));
                        live&=live-1;
                        uint32_t col=uint32_t(bIdx[200+b]);
                        {
                            if(live){
                                uint32_t next=w*64+uint32_t(GetSFFValue<1>(live));
                                live&=live-1;
                                uint32_t nextCol=uint32_t(bIdx[200+next]);
                                float old=rowSums[col], nextOld=rowSums[nextCol];
                                float scale=float(bv[b]), nextScale=float(bv[next]);
                                float sum=old+value*scale;
                                // Preserve the original accumulation order for repeated columns.
                                float nextSum=(col==nextCol?sum:nextOld)+value*nextScale;
                                rowSums[col]=sum;
                                rowSums[nextCol]=nextSum;
                                columns|=(uint64_t(1)<<col)|(uint64_t(1)<<nextCol);
                                continue;
                            }
                        }

                        float product=value*float(bv[b]);
                        rowSums[col]=rowSums[col]+product;
                        columns|=uint64_t(1)<<col;
                    }
                }
                mark[row*4]=columns;
#if !defined(ORIG_DTYPE_VALUEA) || ORIG_DTYPE_VALUEA != DT_FLOAT16
            }
#endif
        }
        PipeBarrier<PIPE_ALL>();
        auto compact=output.Get<float>();auto columns=output.Get<int32_t>()[lanes];
        auto rowNums=output.Get<int32_t>()[2*lanes];
        auto rowOut=output.Get<int64_t>()[2*lanes];auto colOut=output.Get<int64_t>()[3*lanes];
        GatherMask(compact,sums,rowPattern,false,0,GatherMaskParams{1,uint8_t(ownerRows),8,1},kept);
        GatherMask(columns,ids,rowPattern,false,0,GatherMaskParams{1,uint8_t(ownerRows),8,1},kept);
        PipeBarrier<PIPE_ALL>();
        uint32_t out=uint32_t(GetGatherMaskRemainCount());
        auto cnt=exchange.Get<int32_t>();auto all=cnt[8];
        Duplicate(cnt,int32_t(0),8);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(out));
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> shared;shared.SetGlobalBuffer((__gm__ int32_t*)ic,owners*8);
        constexpr uint16_t publishedFlag=4,releaseFlag=5;
        DataCopy(shared[core*8],cnt,8);
        CrossCoreSetFlag<0,PIPE_MTE3>(publishedFlag);
        // The local coordinate conversion is independent of all other cores.
        if(out){
            ShiftRight(rowNums.ReinterpretCast<uint32_t>(),columns.ReinterpretCast<uint32_t>(),uint32_t(6),out);
            PipeBarrier<PIPE_V>();
            auto rowBase=ids;ShiftLeft(rowBase.ReinterpretCast<uint32_t>(),rowNums.ReinterpretCast<uint32_t>(),uint32_t(6),out);
            Adds(rowNums,rowNums,int32_t(first),out);PipeBarrier<PIPE_V>();
            Sub(columns,columns,rowBase,out);Cast(rowOut,rowNums,RoundMode::CAST_NONE,out);
            PipeBarrier<PIPE_V>();Cast(colOut,columns,RoundMode::CAST_NONE,out);
            if constexpr(sizeof(T)==2){Cast(rowBuffer.Get<T>(),compact,RoundMode::CAST_RINT,out);}
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreWaitFlag<>(publishedFlag);
        DataCopy(all,shared,owners*8);PipeBarrier<PIPE_ALL>();
        // This core has finished reading every count before acknowledging release.
        CrossCoreSetFlag<0,PIPE_MTE3>(releaseFlag);
        uint32_t offset=0,total=0;
        for(uint32_t q=0;q<owners;++q){
            uint32_t n=uint32_t(all.GetValue(q*8));if(q<core)offset+=n;total+=n;
        }
        // Counts are still live in the first index plane until every reader acknowledges.
        bool crossesPlane=u*sizeof(int64_t)<owners*32;
        if(crossesPlane)CrossCoreWaitFlag<>(releaseFlag);
        GlobalTensor<int64_t> gi;GlobalTensor<T> gv;
        gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){
            DataCopyPad(gi[u+offset],colOut,DataCopyExtParams{1,out*8,0,0,0});
            if constexpr(sizeof(T)==2){DataCopyPad(gv[offset],rowBuffer.Get<T>(),DataCopyExtParams{1,out*2,0,0,0});}
            else{DataCopyPad(gv[offset],compact,DataCopyExtParams{1,out*4,0,0,0});}
        }
        uint32_t begin=total+first*64;
        uint32_t n=begin<u?(u-begin<lanes?u-begin:lanes):0;
#if !defined(ORIG_DTYPE_VALUEA) || ORIG_DTYPE_VALUEA != DT_FLOAT16
        PipeBarrier<PIPE_ALL>();
        auto padIndex=colOut;
        auto padValue=output.Get<T>();
        Duplicate(padIndex.ReinterpretCast<int32_t>(),int32_t(-1),2*lanes);
        Duplicate(padValue,T(0),lanes);PipeBarrier<PIPE_ALL>();
#endif
        if(n){
            DataCopyPad(gi[u+begin],padIndex,DataCopyExtParams{1,n*8,0,0,0});
            DataCopyPad(gv[begin],padValue,DataCopyExtParams{1,n*uint32_t(sizeof(T)),0,0,0});
        }
        if(!crossesPlane)CrossCoreWaitFlag<>(releaseFlag);
        if(out)DataCopyPad(gi[offset],rowOut,DataCopyExtParams{1,out*8,0,0,0});
        if(n)DataCopyPad(gi[begin],padIndex,DataCopyExtParams{1,n*8,0,0,0});
        PipeBarrier<PIPE_ALL>();

    }
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    template <typename U>
    __aicore__ __attribute__((always_inline)) static LocalTensor<U> Ub(uint32_t byteOff, uint32_t count) {
        return LocalTensor<U>(TPosition::VECCALC, byteOff, count);
    }
#endif
public:
    __aicore__ __attribute__((noinline)) void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if(t.e1==200 && t.e2==200 && t.u>=64 && (t.u&1)==0 && GetBlockNum()==16){
            constexpr uint32_t e1 = 200, e2 = 200, owners = 16, ownerRows = 4, lanes = 256, batchCap = 32;
            constexpr uint32_t OFF_AI      = 0;
            constexpr uint32_t OFF_BI      = 3200;
            constexpr uint32_t OFF_AVAL    = 6400;
            constexpr uint32_t OFF_BVAL    = 7200;
            constexpr uint32_t OFF_AALL    = 8192;
            constexpr uint32_t OFF_BALL    = 9984;
            constexpr uint32_t OFF_AROWS   = 11776;
            constexpr uint32_t OFF_BROWS   = 12800;
            constexpr uint32_t OFF_IDS     = 13824;
            constexpr uint32_t OFF_ASLOTS  = 14848;
            constexpr uint32_t OFF_MASK    = 15872;
            constexpr uint32_t OFF_PATTERN = 16896;
            constexpr uint32_t OFF_SUMS    = 17152;
            constexpr uint32_t OFF_ROWPAT  = 18176;
            constexpr uint32_t OFF_COMPACT = 18432;
            constexpr uint32_t OFF_COLS    = 19456;
            constexpr uint32_t OFF_ROWNUMS = 20480;
            constexpr uint32_t OFF_ROWBASE = 21504;
            constexpr uint32_t OFF_ROWOUT  = 22528;
            constexpr uint32_t OFF_COLOUT  = 24576;
            constexpr uint32_t OFF_PADIDX  = 26624;
            constexpr uint32_t OFF_PADVAL  = 28672;
            constexpr uint32_t OFF_CNT     = 29696;
            constexpr uint32_t OFF_ALL     = 29952;

            const uint32_t u = uint32_t(t.u), core = GetBlockIdx(), first = core * ownerRows;

            // Stage 1: Issue index MTE2 loads first + early MTE2_V so Cast/SelectA overlap with aval/bval loads.
            {
                GlobalTensor<int64_t> gai, gbi;
                gai.SetGlobalBuffer((__gm__ int64_t*)ia, 400);
                gbi.SetGlobalBuffer((__gm__ int64_t*)ib, 400);
                DataCopy(Ub<int64_t>(OFF_AI, 400), gai, 400);
                DataCopy(Ub<int64_t>(OFF_BI, 400), gbi, 400);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                GlobalTensor<float> gav, gbv;
                gav.SetGlobalBuffer((__gm__ float*)va, e1);
                gbv.SetGlobalBuffer((__gm__ float*)vb, e2);
                DataCopy(Ub<float>(OFF_AVAL, e1), gav, e1);
                DataCopy(Ub<float>(OFF_BVAL, e2), gbv, e2);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }

            auto idsPtr64 = (__ubuf__ uint64_t*)Ub<int32_t>(OFF_IDS, 256).GetPhyAddr();
            idsPtr64[0] = 0x0000000100000000ULL;
            idsPtr64[1] = 0x0000000300000002ULL;
            idsPtr64[2] = 0x0000000500000004ULL;
            idsPtr64[3] = 0x0000000700000006ULL;
            SetFlag<HardEvent::S_V>(EVENT_ID0);

            Duplicate(Ub<float>(OFF_SUMS, 256), 0.0f, 256);
            Duplicate(Ub<uint32_t>(OFF_ROWPAT, 32), uint32_t(0), 32);
            Duplicate(Ub<float>(OFF_AROWS, 256), -1.0f, 256);
            Duplicate(Ub<float>(OFF_BROWS, 256), -1.0f, 256);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Adds(Ub<int32_t>(OFF_IDS + 32, 8), Ub<int32_t>(OFF_IDS, 8), int32_t(8), 8);
            Duplicate(Ub<uint32_t>(OFF_PATTERN, 32), uint32_t(0), 32);
            Duplicate(Ub<int32_t>(OFF_CNT, 8), int32_t(0), 8);
            PipeBarrier<PIPE_V>();
            Adds(Ub<int32_t>(OFF_IDS + 64, 16), Ub<int32_t>(OFF_IDS, 16), int32_t(16), 16);
            Duplicate(Ub<int32_t>(OFF_PADIDX, 512), int32_t(-1), 512);
            PipeBarrier<PIPE_V>();
            Adds(Ub<int32_t>(OFF_IDS + 128, 32), Ub<int32_t>(OFF_IDS, 32), int32_t(32), 32);
            Duplicate(Ub<float>(OFF_PADVAL, 256), 0.0f, 256);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            Adds(Ub<int32_t>(OFF_IDS + 256, 64), Ub<int32_t>(OFF_IDS, 64), int32_t(64), 64);
            PipeBarrier<PIPE_V>();
            Adds(Ub<int32_t>(OFF_IDS + 512, 128), Ub<int32_t>(OFF_IDS, 128), int32_t(128), 128);

            // Stage 2: Unpack int64 COO to int32 and select this core's owned A entries.
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(Ub<int32_t>(OFF_AALL, 400), Ub<int64_t>(OFF_AI, 400), RoundMode::CAST_NONE, 400);
            Cast(Ub<int32_t>(OFF_BALL, 400), Ub<int64_t>(OFF_BI, 400), RoundMode::CAST_NONE, 400);
            PipeBarrier<PIPE_V>();
            Cast(Ub<float>(OFF_AROWS, 256), Ub<int32_t>(OFF_AALL, 400), RoundMode::CAST_NONE, e1);
            Cast(Ub<float>(OFF_BROWS, 256), Ub<int32_t>(OFF_BALL, 400), RoundMode::CAST_NONE, e2);
            PipeBarrier<PIPE_V>();
            Compares(Ub<uint8_t>(OFF_MASK, 32), Ub<float>(OFF_AROWS, 256), float(int32_t(first)), CMPMODE::GE, 256);
            Compares(Ub<uint8_t>(OFF_MASK + 32, 32), Ub<float>(OFF_AROWS, 256), float(int32_t(first + ownerRows)), CMPMODE::LT, 256);
            PipeBarrier<PIPE_V>();
            And(Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK + 32, 16), 16);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            {
                auto maskPtr = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK, 32).GetPhyAddr();
                auto patPtr = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_PATTERN, 32).GetPhyAddr();
                patPtr[0] = maskPtr[0];
                patPtr[4] = maskPtr[1];
                patPtr[8] = maskPtr[2];
                patPtr[12] = maskPtr[3];
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);

            uint64_t kept = 0;
            GatherMask(Ub<int32_t>(OFF_ASLOTS, 256), Ub<int32_t>(OFF_IDS, 256),
                       Ub<uint32_t>(OFF_PATTERN, 32), false, 0, GatherMaskParams{1, 4, 8, 1}, kept);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            const uint32_t aCount = uint32_t(GetGatherMaskRemainCount());

            // Stage 3: Software-pipelined batched VCMPVS + compact prefetched 4-word bit-walk + curRow mask cache.
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            auto aRowPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_AALL, 400).GetPhyAddr();
            auto aColPtr = aRowPtr + e1;
            auto bColPtr = ((__ubuf__ uint32_t*)Ub<int32_t>(OFF_BALL, 400).GetPhyAddr()) + e2;
            auto avPtr = (__ubuf__ float*)Ub<float>(OFF_AVAL, e1).GetPhyAddr();
            auto bvPtr = (__ubuf__ float*)Ub<float>(OFF_BVAL, e2).GetPhyAddr();
            auto aSlotPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_ASLOTS, 256).GetPhyAddr();
            auto maskWords = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK, 1024).GetPhyAddr();
            auto dense = (__ubuf__ float*)Ub<float>(OFF_SUMS, 256).GetPhyAddr();
            auto mark = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_ROWPAT, 32).GetPhyAddr();

            uint32_t curRow = 4;
            uint64_t curCols = 0;
            for (uint32_t lo = 0; lo < aCount; lo += batchCap) {
                const uint32_t batch = (aCount - lo < batchCap) ? (aCount - lo) : batchCap;
                if (lo) {
                    SetFlag<HardEvent::S_V>(EVENT_ID2);
                    WaitFlag<HardEvent::S_V>(EVENT_ID2);
                }
                uint32_t aCur = aSlotPtr[lo];
                for (uint32_t q = 0; q < batch; ++q) {
                    uint32_t aNext = (q + 1 < batch) ? aSlotPtr[lo + q + 1] : aCur;
                    const float key = float(int32_t(aColPtr[aCur]));
                    Compares(Ub<uint8_t>(OFF_MASK + q * 32, 32), Ub<float>(OFF_BROWS, 256), key, CMPMODE::EQ, 256);
                    aCur = aNext;
                }
                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);

                uint32_t aIdx = aSlotPtr[lo];
                uint32_t rCur = aRowPtr[aIdx] - first;
                float vCur = avPtr[aIdx];
                for (uint32_t q = 0; q < batch; ++q) {
                    auto mw = maskWords + q * 4;
                    uint64_t live = mw[0];
                    uint32_t aNext = (q + 1 < batch) ? aSlotPtr[lo + q + 1] : aIdx;
                    auto rowSums = dense + (rCur << 6);
                    const float value = vCur;
                    if (rCur != curRow) {
                        if (curRow < 4) mark[curRow * 4] |= curCols;
                        curRow = rCur;
                        curCols = 0;
                    }
                    uint64_t cols = curCols;
                    for (uint32_t w = 0; w < 4; ++w) {
                        uint64_t nextLive = (w < 3) ? mw[w + 1] : 0;
                        const uint32_t base = w << 6;
                        while (live) {
                            uint32_t b0 = base + uint32_t(GetSFFValue<1>(live));
                            live &= live - 1;
                            uint32_t cnt0 = bColPtr[b0];
                            float s0 = bvPtr[b0];
                            if (live) {
                                uint32_t b1 = base + uint32_t(GetSFFValue<1>(live));
                                live &= live - 1;
                                uint32_t cnt1 = bColPtr[b1];
                                float s1 = bvPtr[b1];
                                float old0 = rowSums[cnt0], old1 = rowSums[cnt1];
                                float sum0 = old0 + value * s0;
                                float sum1 = (cnt0 == cnt1 ? sum0 : old1) + value * s1;
                                rowSums[cnt0] = sum0;
                                rowSums[cnt1] = sum1;
                                cols |= (uint64_t(1) << cnt0) | (uint64_t(1) << cnt1);
                                continue;
                            }
                            rowSums[cnt0] = rowSums[cnt0] + value * s0;
                            cols |= uint64_t(1) << cnt0;
                        }
                        live = nextLive;
                    }
                    curCols = cols;
                    aIdx = aNext;
                    if (q + 1 < batch) {
                        rCur = aRowPtr[aIdx] - first;
                        vCur = avPtr[aIdx];
                    }
                }
            }
            if (curRow < 4) mark[curRow * 4] |= curCols;
            SetFlag<HardEvent::S_V>(EVENT_ID3);
            WaitFlag<HardEvent::S_V>(EVENT_ID3);

            // Stage 4: Compact, publish counts in tail of Plane 1 (ic[2*u - 64 .. 2*u)), overlap non-tail writes with releaseFlag(5).
            GatherMask(Ub<float>(OFF_COMPACT, 256), Ub<float>(OFF_SUMS, 256),
                       Ub<uint32_t>(OFF_ROWPAT, 32), false, 0, GatherMaskParams{1, 4, 8, 1}, kept);
            GatherMask(Ub<int32_t>(OFF_COLS, 256), Ub<int32_t>(OFF_IDS, 256),
                       Ub<uint32_t>(OFF_ROWPAT, 32), false, 0, GatherMaskParams{1, 4, 8, 1}, kept);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
            const uint32_t out = uint32_t(GetGatherMaskRemainCount());

            ((__ubuf__ int32_t*)Ub<int32_t>(OFF_CNT, 8).GetPhyAddr())[0] = int32_t(out);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

            constexpr uint16_t publishedFlag = 4, releaseFlag = 5;
            const uint32_t safeLimit = u - 64;
            GlobalTensor<int32_t> shared;
            shared.SetGlobalBuffer((__gm__ int32_t*)(ic + uint64_t(u + safeLimit) * sizeof(int64_t)), owners * 8);
            DataCopy(shared[core * 8], Ub<int32_t>(OFF_CNT, 8), 8);
            CrossCoreSetFlag<0, PIPE_MTE3>(publishedFlag);

            if (out) {
                ShiftRight(Ub<uint32_t>(OFF_ROWNUMS, 256), Ub<uint32_t>(OFF_COLS, 256), uint32_t(6), out);
                PipeBarrier<PIPE_V>();
                ShiftLeft(Ub<uint32_t>(OFF_ROWBASE, 256), Ub<uint32_t>(OFF_ROWNUMS, 256), uint32_t(6), out);
                Adds(Ub<int32_t>(OFF_ROWNUMS, 256), Ub<int32_t>(OFF_ROWNUMS, 256), int32_t(first), out);
                PipeBarrier<PIPE_V>();
                Sub(Ub<int32_t>(OFF_COLS, 256), Ub<int32_t>(OFF_COLS, 256), Ub<int32_t>(OFF_ROWBASE, 256), out);
                Cast(Ub<int64_t>(OFF_ROWOUT, 256), Ub<int32_t>(OFF_ROWNUMS, 256), RoundMode::CAST_NONE, out);
                PipeBarrier<PIPE_V>();
                Cast(Ub<int64_t>(OFF_COLOUT, 256), Ub<int32_t>(OFF_COLS, 256), RoundMode::CAST_NONE, out);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            }

            CrossCoreWaitFlag<>(publishedFlag);
            DataCopy(Ub<int32_t>(OFF_ALL, 128), shared, owners * 8);
            CrossCoreSetFlag<0, PIPE_MTE2>(releaseFlag);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

            auto allPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_ALL, 128).GetPhyAddr();
            uint32_t offset = 0, total = 0;
            for (uint32_t q = 0; q < owners; ++q) {
                const uint32_t nq = allPtr[q * 8];
                if (q < core) offset += nq;
                total += nq;
            }

            GlobalTensor<int64_t> gi;
            GlobalTensor<float> gv;
            gi.SetGlobalBuffer((__gm__ int64_t*)ic, u * 2);
            gv.SetGlobalBuffer((__gm__ float*)vc, u);

            const uint32_t begin = total + first * 64;
            const uint32_t n = begin < u ? (u - begin < lanes ? u - begin : lanes) : 0;
            const bool deferOutCol = out && (offset + out > safeLimit);

            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (out) {
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopyPad(gi[offset], Ub<int64_t>(OFF_ROWOUT, 256), DataCopyExtParams{1, out * 8, 0, 0, 0});
                DataCopyPad(gv[offset], Ub<float>(OFF_COMPACT, 256), DataCopyExtParams{1, out * 4, 0, 0, 0});
                if (!deferOutCol) {
                    DataCopyPad(gi[u + offset], Ub<int64_t>(OFF_COLOUT, 256), DataCopyExtParams{1, out * 8, 0, 0, 0});
                }
            }
            if (n) {
                DataCopyPad(gi[begin], Ub<int64_t>(OFF_PADIDX, 256), DataCopyExtParams{1, n * 8, 0, 0, 0});
                DataCopyPad(gv[begin], Ub<float>(OFF_PADVAL, 256), DataCopyExtParams{1, n * 4, 0, 0, 0});
                if (begin < safeLimit) {
                    const uint32_t preN = (begin + n <= safeLimit) ? n : (safeLimit - begin);
                    DataCopyPad(gi[u + begin], Ub<int64_t>(OFF_PADIDX, 256), DataCopyExtParams{1, preN * 8, 0, 0, 0});
                }
            }

            CrossCoreWaitFlag<>(releaseFlag);
            if (deferOutCol) {
                DataCopyPad(gi[u + offset], Ub<int64_t>(OFF_COLOUT, 256), DataCopyExtParams{1, out * 8, 0, 0, 0});
            }
            if (n && (begin + n > safeLimit)) {
                const uint32_t postBegin = (begin > safeLimit) ? begin : safeLimit;
                const uint32_t postN = begin + n - postBegin;
                DataCopyPad(gi[u + postBegin], Ub<int64_t>(OFF_PADIDX, 256), DataCopyExtParams{1, postN * 8, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            return;
        }
#endif
        if(t.e1==200 && t.e2==200)Impl<true>(ia,va,ib,vb,ic,vc,t);
        else Impl<false>(ia,va,ib,vb,ic,vc,t);
    }
};

template<class T, uint32_t RowsPerTask> class SpspmmSmallHalfSorted {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, last=first+RowsPerTask;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);
        pipe.InitBuffer(padidx,4096);pipe.InitBuffer(padval,2048);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto ends=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(pv,T(0),512);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k){head[k]=0;ends[k]=0;}
        uint32_t cachedK=64;int32_t cachedHead=0,cachedEnd=0;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;ends[cachedK]=cachedEnd;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedEnd=b+1;cachedBits=0;
            }
            cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;ends[cachedK]=cachedEnd;mb[cachedK]|=cachedBits;}
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64)present[cachedRow]|=cachedRowBits;
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k],end=ends[k];b<end;++b){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64)present[cachedRow]|=cachedRowBits;
        uint32_t offset=0,total=0;
        for(uint32_t word=0;word<64;++word){
            uint32_t count=uint32_t(GetBitCount<1>(present[word]));
            if(word<first)offset+=count;total+=count;
        }
        uint32_t out=0;
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];while(bits){uint32_t slot=word*64+uint32_t(__builtin_ctzll(bits));bits&=bits-1;
                rp[out]=slot>>6;cp[out]=slot&63;vp[out]=T(sums[slot]);++out;}
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(RowsPerTask*64);
        if(begin<u){uint32_t count=u-begin;if(count>RowsPerTask*64)count=RowsPerTask*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T, uint32_t RowsPerTask> class SpspmmSmallHalfCounted {
    template<bool PackedInputs>
    __aicore__ inline void RunImpl(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, GM_ADDR workspace, const __gm__ SpspmmTilingData &t) {
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, last=first+RowsPerTask;
        const uint32_t e1=PackedInputs?200:uint32_t(t.e1),e2=PackedInputs?200:uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs;
        pipe.InitBuffer(inputs,8000);
        auto ai=inputs.Get<int64_t>();auto bi=ai[400];
        auto aval=inputs.Get<T>()[6400/sizeof(T)];auto bval=inputs.Get<T>()[7200/sizeof(T)];
        GlobalTensor<int64_t> gai,gbi;gai.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gbi.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        GlobalTensor<T> gav,gbv;gav.SetGlobalBuffer((__gm__ T*)va,e1);gbv.SetGlobalBuffer((__gm__ T*)vb,e2);
        if constexpr(PackedInputs){
        DataCopy(ai,gai,400);DataCopy(bi,gbi,400);
        if constexpr(sizeof(T)==2) {
            // FP16: 200 values are 400 bytes, so preserve the final 16 bytes with padded DMA.
            DataCopyPad(aval,gav,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
            DataCopyPad(bval,gbv,DataCopyExtParams{1,400,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
        } else {DataCopy(aval,gav,200);DataCopy(bval,gbv,200);}
        }else{
            if(e1){DataCopyPad(ai,gai,DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(ai[200],gai[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(aval,gav,DataCopyExtParams{1,e1*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
            if(e2){DataCopyPad(bi,gbi,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bi[200],gbi[e2],DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(bval,gbv,DataCopyExtParams{1,e2*uint32_t(sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});}
        }
        auto m2s=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(m2s);WaitFlag<HardEvent::MTE2_S>(m2s);
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr();auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ T*)aval.GetPhyAddr();auto bv=(__ubuf__ T*)bval.GetPhyAddr();
        TBuf<QuePosition::VECCALC> storage,bm,oi,oj,ov,padidx,padval;
        pipe.InitBuffer(storage,34048);pipe.InitBuffer(bm,512);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);
        pipe.InitBuffer(padidx,4096);pipe.InitBuffer(padval,2048);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub;auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768);auto next=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>();auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>();auto ci=oj.Get<int64_t>();auto vv=ov.Get<T>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr();auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr();auto vp=(__ubuf__ T*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>();auto pv=padval.Get<T>();
        Duplicate(storage.Get<float>(),0.0f,8192);Duplicate(bmask,uint32_t(0),128);
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(pv,T(0),512);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        for(uint32_t k=0;k<64;++k)head[k]=-1;
        uint32_t cachedK=64;int32_t cachedHead=-1;uint64_t cachedBits=0;
        for(int32_t b=int32_t(e2)-1;b>=0;--b){
            uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);
            if(k!=cachedK){
                if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
                cachedK=k;cachedHead=head[k];cachedBits=0;
            }
            next[b]=cachedHead;cachedHead=b;cachedBits|=uint64_t(1)<<j;
        }
        if(cachedK<64){head[cachedK]=cachedHead;mb[cachedK]|=cachedBits;}
        uint32_t cachedRow=64;uint64_t cachedRowBits=0;
        for(uint32_t a=0;a<e1;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            if(row!=cachedRow){
                if(cachedRow<64)present[cachedRow]|=cachedRowBits;
                cachedRow=row;cachedRowBits=0;
            }
            cachedRowBits|=mb[k];
            if(row<first || row>=last)continue;
            float value=float(av[a]);
            for(int32_t b=head[k];b>=0;b=next[b]){
                uint32_t slot=row*64+uint32_t(bidx[200+b]);
                float product=value*float(bv[b]);sums[slot]=sums[slot]+product;
            }
        }
        if(cachedRow<64)present[cachedRow]|=cachedRowBits;
        uint32_t offset=0,total=0;
        for(uint32_t word=0;word<64;++word){
            uint32_t count=uint32_t(GetBitCount<1>(present[word]));
            if(word<first)offset+=count;total+=count;
        }
        uint32_t out=0;
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];while(bits){uint32_t slot=word*64+uint32_t(__builtin_ctzll(bits));bits&=bits-1;
                rp[out]=slot>>6;cp[out]=slot&63;vp[out]=T(sums[slot]);++out;}
        }
        auto sm=pipe.FetchEventID(HardEvent::S_MTE3);SetFlag<HardEvent::S_MTE3>(sm);WaitFlag<HardEvent::S_MTE3>(sm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);
        GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});
            DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*uint32_t(sizeof(T)),0,0,0});}
        uint32_t begin=total+core*(RowsPerTask*64);
        if(begin<u){uint32_t count=u-begin;if(count>RowsPerTask*64)count=RowsPerTask*64;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});
            DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        // Full input planes occupy the complete fixed-capacity UB regions.
        if(t.e1==200&&t.e2==200)RunImpl<true>(ia,va,ib,vb,ic,vc,ws,t);
        else RunImpl<false>(ia,va,ib,vb,ic,vc,ws,t);
    }
};

template<class T> class SpspmmDisjointRows {
public:
    __aicore__ inline bool Run(GM_ADDR ia,GM_ADDR ib,GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t) {
        const uint32_t e1=uint32_t(t.e1),e2=uint32_t(t.e2),u=uint32_t(t.u);
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,packed,fp,tmp,result,oi,ov;
        pipe.InitBuffer(raw,16000);pipe.InitBuffer(packed,8192);pipe.InitBuffer(fp,8192);
        pipe.InitBuffer(tmp,4096);pipe.InitBuffer(result,128);pipe.InitBuffer(oi,40000);pipe.InitBuffer(ov,20000);
        auto in=raw.Get<int64_t>();GlobalTensor<int64_t> ga,gb;ga.SetGlobalBuffer((__gm__ int64_t*)ia,e1*2);gb.SetGlobalBuffer((__gm__ int64_t*)ib,e2*2);
        if(e1&&e2){
        DataCopyPad(in,ga[e1],DataCopyExtParams{1,e1*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        DataCopyPad(in[1000],gb,DataCopyExtParams{1,e2*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        auto mv=pipe.FetchEventID(HardEvent::MTE2_V);SetFlag<HardEvent::MTE2_V>(mv);WaitFlag<HardEvent::MTE2_V>(mv);
        auto ints=packed.Get<int32_t>();auto f=fp.Get<float>();auto r=result.Get<float>();auto scratch=tmp.Get<float>();
        uint64_t count=0;GatherMaskParams params;params.repeatTimes=1;
        // CANN's own uint64 dequantization path uses pattern1 to extract the lower32 bits.
        GatherMask(ints,in.ReinterpretCast<int32_t>(),uint8_t(1),true,e1*2,params,count);
        GatherMask(ints[1024],in[1000].ReinterpretCast<int32_t>(),uint8_t(1),true,e2*2,params,count);
        PipeBarrier<PIPE_V>();Cast(f,ints,RoundMode::CAST_NONE,e1);Cast(f[1024],ints[1024],RoundMode::CAST_NONE,e2);
        PipeBarrier<PIPE_V>();ReduceMin(r,f,scratch,e1);PipeBarrier<PIPE_V>();ReduceMax(r[8],f,scratch,e1);
        PipeBarrier<PIPE_V>();ReduceMin(r[16],f[1024],scratch,e2);PipeBarrier<PIPE_V>();ReduceMax(r[24],f[1024],scratch,e2);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        if(!(r.GetValue(8)<r.GetValue(16) || r.GetValue(24)<r.GetValue(0))){
            {
                // Observed extrema are actual members, so equality proves a real match.
                if(r.GetValue(0)==r.GetValue(16)||r.GetValue(0)==r.GetValue(24)||
                   r.GetValue(8)==r.GetValue(16)||r.GetValue(8)==r.GetValue(24))return false;
                // Expanded k-set bitmap: exact 0/1, independent of numerical input values.
                Duplicate(f,0.0f,256);PipeBarrier<PIPE_ALL>();
                auto present=(__ubuf__ float*)f.GetPhyAddr();
                if constexpr(sizeof(T)==4){
                    #pragma unroll 4
                    for(uint32_t q=0;q<e1;++q)present[uint32_t(ints.GetValue(q))]=1.0f;
                }else{for(uint32_t q=0;q<e1;++q)present[uint32_t(ints.GetValue(q))]=1.0f;}
                auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
                auto offsets=ints.ReinterpretCast<uint32_t>()[1024];ShiftLeft(offsets,offsets,uint32_t(2),e2);PipeBarrier<PIPE_V>();
                auto membership=raw.Get<float>();Gather(membership,f,offsets,uint32_t(0),e2);PipeBarrier<PIPE_V>();
                ReduceMax(r,membership,scratch,e2);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
                if(r.GetValue(0)>0.0f)return false;
            }
        }
        }
        auto pi=oi.Get<int64_t>();auto pv=ov.Get<T>();
        Duplicate(pi.ReinterpretCast<int32_t>(),int32_t(-1),10000);Duplicate(pv,T(0),5000);
        auto vm=pipe.FetchEventID(HardEvent::V_MTE3);SetFlag<HardEvent::V_MTE3>(vm);WaitFlag<HardEvent::V_MTE3>(vm);
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ic,u*2);GlobalTensor<T> gv;gv.SetGlobalBuffer((__gm__ T*)vc,u);
        uint32_t chunk=(u+7)/8,off=GetBlockIdx()*chunk,n=off<u?u-off:0;if(n>chunk)n=chunk;
        if(n){DataCopyPad(gi[off],pi,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gi[u+off],pi,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gv[off],pv,DataCopyExtParams{1,n*uint32_t(sizeof(T)),0,0,0});}
        auto ms=pipe.FetchEventID(HardEvent::MTE3_S);SetFlag<HardEvent::MTE3_S>(ms);WaitFlag<HardEvent::MTE3_S>(ms);return true;
    }
};

#include <cstdint>
namespace SpspmmPolicy {
// Stable algorithm identifiers; CANN assigns compiled tiling keys from the selector list.
enum Algorithm : uint32_t {
    CompactGroupedSpGEMM=65504, SmallOwnerJoin=65504, TinyElementwiseFp16=60001, BalancedShortRowFp16=60102, AsymmetricShortRowFp16=60103, DenseGroupedFp16=60104, WideAsymmetricGroupedFp16=60105, SingleJoinSparseFp16=60106, SkewedVecJoinFp16=60107, VectorWideUniquePreparation=65505, ResidentBitmapDirect=65506, ResidentSparseIndependent=65507, VectorCompactGrouped=65508, HalfSparsePacketSet=65513, HalfSort64Set=65518, ParallelQuantileSet=65525, ParallelChunkSet=65526, ResidentSparseDirect=65527, SmallHalfCounted=65528, SmallHalfSorted=65529, SmallRowsGather=65530, SmallRowsSorted=65531, ParallelHalfSet=65532, FullSetDmaPadding=65534, ParallelFullSet=65533, Generic=0, FullSet=16, FullSetUnrolled=80, SmallRows=512,
    PartialSet=1024, ResidentBitmap=2048, ResidentSparse=4096,
    ResidentSparseGather=65535, VectorCompact=8192, VectorWide=16384, SmallRowsCounted=32768
};
constexpr uint64_t UbBytes=196608, MaxOutput=250000;
constexpr uint64_t SmallExtent=64, SmallEntries=200;
constexpr uint64_t SetExtent=256, SetEntries=1000, SetOutput=40000;
constexpr uint64_t RowCapacity=512, InnerCapacity=500, ColumnStride=512;
constexpr uint64_t RowsPerTask=13, ParallelTasks=40;
constexpr uint64_t BitmapEntries=5000, SparseEntriesA=8000, SparseEntriesB=2000;
constexpr uint64_t CompactEntriesPerTask=768, WideEntriesPerTask=1024;
constexpr uint64_t BitmapWorkspace=2176768, SparseWorkspace=2120704;
constexpr uint64_t CompactWorkspace=7995392, WideWorkspace=8241152;

// The selected COO blocks and their count exchanges temporarily occupy the index output.
template<uint64_t Capacity> struct OutputLayout {
    static constexpr uint64_t slots=ParallelTasks*Capacity;
    static constexpr uint64_t a=((slots*8+4096+ParallelTasks*32+511)/512)*512;
    static constexpr uint64_t b=a+slots*12;
    static constexpr uint64_t counts=b+slots*12;
    static constexpr uint64_t bytes=counts+ParallelTasks*32;
};
}

// Bounded resident layout: stable B packing, row-owner accumulation, hardware barriers, sorted COO output.
class SpspmmResidentBitmapRange {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=20000, META=40000, CORECOUNTS=44096, ROWCOUNTS=45376;
    static constexpr uint32_t TMP_COL=47424, TMP_VAL=1096000, BBITS=2144768;
    __aicore__ inline void PackB(GM_ADDR ib,GM_ADDR vb,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,packed,counts,meta;
        pipe.InitBuffer(raw,40000);pipe.InitBuffer(idx,40000);pipe.InitBuffer(val,20000);pipe.InitBuffer(links,20000);
        pipe.InitBuffer(heads,64);pipe.InitBuffer(packed,40000);pipe.InitBuffer(counts,1280);pipe.InitBuffer(meta,128);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)vb,entriesB);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix,ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        DataCopyPad(ri,gi[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(vv,gv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        Cast(ix[5000],ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        for(uint32_t i=0;i<16;++i)head[i]=-1;
        // Select this core's B rows, preserving every original COO position and duplicate.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,1280);
        auto lo=membership.Get<uint8_t>();auto hi=lo[640];auto rf=raw.Get<float>();
        Duplicate(rf[(entriesB/64)*64],-1.0f,64);PipeBarrier<PIPE_V>();Cast(rf,ix,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesB+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesB+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesB+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesB/64&&entriesB%64)chosen&=(uint64_t(1)<<(entriesB%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t b=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[b]);next[b]=head[row-first];head[row-first]=int32_t(b);}}
        auto pc=packed.Get<int32_t>();auto pv=packed.Get<float>()[5000];
        auto cp=(__ubuf__ int32_t*)pc.GetPhyAddr();auto fp=(__ubuf__ float*)pv.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        TBuf<QuePosition::VECCALC> bbits;pipe.InitBuffer(bbits,832);
        Duplicate(bbits.Get<uint32_t>(),uint32_t(0),208);PipeBarrier<PIPE_ALL>();
        auto bp=(__ubuf__ uint64_t*)bbits.Get<uint64_t>().GetPhyAddr();
        uint32_t total=0;
        for(uint32_t r=0;r<13;++r){mp[r]=total;for(int32_t b=head[r];b>=0;b=next[b]){cp[total]=ip[5000+b];fp[total]=vp[b];uint32_t j=uint32_t(ip[5000+b]);bp[r*8+(j>>6)]|=uint64_t(1)<<(j&63);++total;}mp[16+r]=total-uint32_t(mp[r]);}
        auto cnt=counts.Get<int32_t>();Duplicate(cnt,int32_t(0),320);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(total));
        GlobalTensor<int32_t> gc;gc.SetGlobalBuffer((__gm__ int32_t*)(ws+CORECOUNTS),320);
        PipeBarrier<PIPE_ALL>();DataCopy(gc[core*8],cnt,8);SyncAll();
        DataCopy(cnt,gc,320);PipeBarrier<PIPE_ALL>();uint32_t offset=0;
        for(uint32_t k=0;k<core;++k)offset+=uint32_t(cnt.GetValue(k*8));
        for(uint32_t r=0;r<13;++r)mp[r]+=offset;
        GlobalTensor<int32_t> gcol,gmeta;GlobalTensor<float> gval;
        gcol.SetGlobalBuffer((__gm__ int32_t*)ws,5000);gval.SetGlobalBuffer((__gm__ float*)(ws+BVAL),5000);gmeta.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        PipeBarrier<PIPE_ALL>();
        if(total){DataCopyPad(gcol[offset],pc,DataCopyExtParams{1,total*4,0,0,0});DataCopyPad(gval[offset],pv,DataCopyExtParams{1,total*4,0,0,0});}
        uint32_t owned=first<innerRows ? ((innerRows-first<13)?innerRows-first:13) : 0;
        if(owned){GlobalTensor<uint64_t> gbb;gbb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4000);DataCopy(gbb[first*8],bbits.Get<uint64_t>(),owned*8);DataCopyPad(gmeta[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});DataCopyPad(gmeta[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}SyncAll();
    }
    template<bool OutputScratch>
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,40000);pipe.InitBuffer(idx,40000);pipe.InitBuffer(val,20000);pipe.InitBuffer(links,20000);pipe.InitBuffer(heads,64);
        pipe.InitBuffer(bcol,20000);pipe.InitBuffer(bval,20000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        TBuf<QuePosition::VECCALC> identityBuffer,patternBuffer;pipe.InitBuffer(identityBuffer,2048);pipe.InitBuffer(patternBuffer,256);
        auto identity=identityBuffer.Get<int32_t>();auto pattern=patternBuffer.Get<uint32_t>();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);
        auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesA*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix,ri,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_ALL>();
        DataCopyPad(ri,gi[entriesA],DataCopyExtParams{1,entriesA*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(vv,gv,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[5000],ri,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> gbc,gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;
        gbc.SetGlobalBuffer((__gm__ int32_t*)ws,5000);gbv.SetGlobalBuffer((__gm__ float*)(ws+BVAL),5000);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopy(bcol.Get<int32_t>(),gbc,5000);DataCopy(bval.Get<float>(),gbv,5000);DataCopy(meta.Get<int32_t>(),gbm,1024);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        for(uint32_t r=0;r<13;++r)head[r]=-1;
        // Vector membership only; visit surviving original COO positions in reverse to preserve stable A links.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,1280);
        auto lo=membership.Get<uint8_t>();auto hi=lo[640];auto rf=raw.Get<float>();
        Duplicate(rf[(entriesA/64)*64],-1.0f,64);PipeBarrier<PIPE_V>();
        Cast(rf,ix,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesA+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesA+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesA+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesA/64&&entriesA%64)chosen&=(uint64_t(1)<<(entriesA%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t a=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[a]);next[a]=head[row-first];head[row-first]=int32_t(a);}}
        GlobalTensor<uint16_t> gbits;gbits.SetGlobalBuffer((__gm__ uint16_t*)(ws+BBITS),16000);
        DataCopy(raw.Get<uint16_t>(),gbits,16000);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
            for(int32_t a=head[rr];a>=0;a=next[a]){uint32_t k=uint32_t(ip[5000+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                Or(mask.Get<uint16_t>(),mask.Get<uint16_t>(),raw.Get<uint16_t>()[k*32],32);PipeBarrier<PIPE_V>();
                for(uint32_t b=uint32_t(bm[k]);b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;}}
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        auto stagedCols=idx.Get<int32_t>();
        auto stagedValues=raw.Get<float>();
        if constexpr(OutputScratch){
            // The count prefix has been consumed. Stage this owner's compact rows in the released input buffers.
            for(uint32_t rr=0;rr<owned;++rr){
                const uint32_t row=first+rr,n=uint32_t(cnt.GetValue(row));
                if(n){
                    DataCopyPad(stagedCols[rr*512],gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
                    DataCopyPad(stagedValues[rr*512],gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
                }
            }
            // No final output write may overlap another owner's outstanding read.
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
            auto resultCols=oc;
            auto resultValues=ov;
            if constexpr(OutputScratch){
                resultCols=stagedCols[(row-first)*512];resultValues=stagedValues[(row-first)*512];
            }else{
            DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
            DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
            }
            Cast(ci,resultCols,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],resultValues,DataCopyExtParams{1,n*4,0,0,0});
            offset+=n;PipeBarrier<PIPE_ALL>();
        }
        Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
        uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
        for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
            DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);if(uint64_t(outputCapacity)*2*sizeof(int64_t)>=SpspmmPolicy::BitmapWorkspace){
            PackB(ib,vb,ic);Rows<true>(ia,va,ic,vc,ic);
        }else{
            PackB(ib,vb,ws);Rows<false>(ia,va,ic,vc,ws);
        }}
};

// Bounded resident layout: stable B packing, row-owner accumulation, hardware barriers, sorted COO output.
class SpspmmResidentBitmapDirectMetadata {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=20000, META=40000, CORECOUNTS=44096, ROWCOUNTS=45376;
    static constexpr uint32_t TMP_COL=47424, TMP_VAL=1096000, BBITS=2144768;
    __aicore__ inline void PackB(GM_ADDR ib,GM_ADDR vb,GM_ADDR ws) {
        const uint32_t first=GetBlockIdx()*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,meta,bbits;
        pipe.InitBuffer(raw,40000);pipe.InitBuffer(meta,128);pipe.InitBuffer(bbits,832);
        auto ri=raw.Get<int64_t>();GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        auto ready=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(ready);WaitFlag<HardEvent::MTE2_S>(ready);
        auto rows=(__ubuf__ int32_t*)ri.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        uint32_t lo=0,hi=entriesB;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<first)lo=mid+1;else hi=mid;}
        uint32_t bp=lo;const uint32_t ownedBegin=bp;
        for(uint32_t r=0;r<13;++r){uint32_t begin=bp;while(bp<entriesB&&uint32_t(rows[bp*2])==first+r)++bp;mp[r]=int32_t(begin);mp[16+r]=int32_t(bp-begin);}
        uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
        const uint32_t localEntries=bp-ownedBegin;
        Duplicate(bbits.Get<uint32_t>(),uint32_t(0),208);
        if(localEntries)DataCopyPad(ri,gi[entriesB+ownedBegin],DataCopyExtParams{1,localEntries*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        PipeBarrier<PIPE_ALL>();
        auto cols=(__ubuf__ int32_t*)ri.GetPhyAddr();auto bits=(__ubuf__ uint64_t*)bbits.Get<uint64_t>().GetPhyAddr();
        for(uint32_t r=0;r<owned;++r){uint32_t begin=uint32_t(mp[r])-ownedBegin,end=begin+uint32_t(mp[16+r]);
            for(uint32_t q=begin;q<end;++q){uint32_t j=uint32_t(cols[q*2]);bits[r*8+(j>>6)]|=uint64_t(1)<<(j&63);}}
        GlobalTensor<int32_t> gm;gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        PipeBarrier<PIPE_ALL>();
        if(owned){GlobalTensor<uint64_t> gbb;gbb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4000);
            DataCopy(gbb[first*8],bbits.Get<uint64_t>(),owned*8);
            DataCopyPad(gm[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});
            DataCopyPad(gm[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}
        SyncAll();
    }
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,40000);pipe.InitBuffer(idx,60000);
        pipe.InitBuffer(bcol,20000);pipe.InitBuffer(bval,20000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        TBuf<QuePosition::VECCALC> identityBuffer,patternBuffer;pipe.InitBuffer(identityBuffer,2048);pipe.InitBuffer(patternBuffer,256);
        auto identity=identityBuffer.Get<int32_t>();auto pattern=patternBuffer.Get<uint32_t>();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);
        auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        uint32_t low=0,high=entriesA;
        while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first)low=mid+1;else high=mid;}
        uint32_t ownedBegin=low;high=entriesA;
        while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first+13)low=mid+1;else high=mid;}
        uint32_t aCount=low-ownedBegin;
        const uint32_t span=(aCount+7)&~uint32_t(7);
        const uint32_t blockRows=first<logicalRows?((logicalRows-first<13)?logicalRows-first:13):0;
        const bool keepLocal=(3*span+2*blockRows*512<=15000);
        const uint32_t cacheBase=keepLocal?3*span:0;
        auto localCols=idx.Get<int32_t>()[cacheBase];
        auto localVals=idx.Get<float>()[cacheBase+blockRows*512];
        auto vv=idx.Get<float>()[2*span];
        if(aCount){
            DataCopyPad(ri,gi[ownedBegin],DataCopyExtParams{1,aCount*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix,ri,RoundMode::CAST_NONE,aCount);PipeBarrier<PIPE_ALL>();
            DataCopyPad(ri,gi[entriesA+ownedBegin],DataCopyExtParams{1,aCount*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(vv,gv[ownedBegin],DataCopyExtParams{1,aCount*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[span],ri,RoundMode::CAST_NONE,aCount);PipeBarrier<PIPE_ALL>();
        }
        GlobalTensor<int32_t> gbc,gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;
        GlobalTensor<int64_t> originalB;originalB.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gbv.SetGlobalBuffer((__gm__ float*)vb,entriesB);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopyPad(ri,originalB[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        DataCopyPad(bval.Get<float>(),gbv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});DataCopy(meta.Get<int32_t>(),gbm,1024);PipeBarrier<PIPE_ALL>();
        Cast(bcol.Get<int32_t>(),ri,RoundMode::CAST_NONE,entriesB);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        // Owned sorted COO rows form contiguous ranges; advancing preserves contribution order.
        uint32_t a=0;
        auto vs=pipe.FetchEventID(HardEvent::V_S);
        GlobalTensor<uint16_t> gbits;gbits.SetGlobalBuffer((__gm__ uint16_t*)(ws+BBITS),16000);
        DataCopy(raw.Get<uint16_t>(),gbits,16000);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            if(keepLocal){oc=localCols[rr*512];ov=localVals[rr*512];}
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
            for(;a<aCount && uint32_t(ip[a])==row;++a){uint32_t k=uint32_t(ip[span+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                Or(mask.Get<uint16_t>(),mask.Get<uint16_t>(),raw.Get<uint16_t>()[k*32],32);PipeBarrier<PIPE_V>();
                uint32_t b=uint32_t(bm[k]);
                // Unique COO columns within a B row make these accumulator updates independent.
                for(;b+3<end;b+=4){
                    uint32_t j0=uint32_t(bc[b]),j1=uint32_t(bc[b+1]),j2=uint32_t(bc[b+2]),j3=uint32_t(bc[b+3]);
                    float v0=bv[b],v1=bv[b+1],v2=bv[b+2],v3=bv[b+3];
                    float s0=sum[j0],s1=sum[j1],s2=sum[j2],s3=sum[j3];
                    sum[j0]=s0+value*v0;sum[j1]=s1+value*v1;sum[j2]=s2+value*v2;sum[j3]=s3+value*v3;
                }
                for(;b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;}
            }
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto sv=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n && !keepLocal){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
            if(keepLocal){oc=localCols[(row-first)*512];ov=localVals[(row-first)*512];}
            else {
            DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
            DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
            }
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
    __aicore__ __attribute__((noinline)) void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);PackB(ib,vb,ws);Rows(ia,va,ib,vb,ic,vc,ws);}
};

// Bounded resident layout: stable B packing, row-owner accumulation, hardware barriers, sorted COO output.
class SpspmmResidentSparseRange {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=8000, META=16000, CORECOUNTS=20096, ROWCOUNTS=21376;
    static constexpr uint32_t TMP_COL=23424, TMP_VAL=1072000;
    __aicore__ inline void PackB(GM_ADDR ib,GM_ADDR vb,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,packed,counts,meta;
        pipe.InitBuffer(raw,16000);pipe.InitBuffer(idx,16000);pipe.InitBuffer(val,8000);pipe.InitBuffer(links,8000);
        pipe.InitBuffer(heads,64);pipe.InitBuffer(packed,16000);pipe.InitBuffer(counts,1280);pipe.InitBuffer(meta,128);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)vb,entriesB);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix,ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        DataCopyPad(ri,gi[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(vv,gv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        Cast(ix[2000],ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        for(uint32_t i=0;i<16;++i)head[i]=-1;
        // Select this core's B rows, preserving every original COO position and duplicate.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,512);
        auto lo=membership.Get<uint8_t>();auto hi=lo[256];auto rf=raw.Get<float>();
        Duplicate(rf[(entriesB/64)*64],-1.0f,64);PipeBarrier<PIPE_V>();Cast(rf,ix,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesB+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesB+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesB+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesB/64&&entriesB%64)chosen&=(uint64_t(1)<<(entriesB%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t b=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[b]);next[b]=head[row-first];head[row-first]=int32_t(b);}}
        auto pc=packed.Get<int32_t>();auto pv=packed.Get<float>()[2000];
        auto cp=(__ubuf__ int32_t*)pc.GetPhyAddr();auto fp=(__ubuf__ float*)pv.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        uint32_t total=0;
        for(uint32_t r=0;r<13;++r){mp[r]=total;for(int32_t b=head[r];b>=0;b=next[b]){cp[total]=ip[2000+b];fp[total]=vp[b];++total;}mp[16+r]=total-uint32_t(mp[r]);}
        auto cnt=counts.Get<int32_t>();Duplicate(cnt,int32_t(0),320);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(total));
        GlobalTensor<int32_t> gc;gc.SetGlobalBuffer((__gm__ int32_t*)(ws+CORECOUNTS),320);
        PipeBarrier<PIPE_ALL>();DataCopy(gc[core*8],cnt,8);SyncAll();
        DataCopy(cnt,gc,320);PipeBarrier<PIPE_ALL>();uint32_t offset=0;
        for(uint32_t k=0;k<core;++k)offset+=uint32_t(cnt.GetValue(k*8));
        for(uint32_t r=0;r<13;++r)mp[r]+=offset;
        GlobalTensor<int32_t> gcol,gmeta;GlobalTensor<float> gval;
        gcol.SetGlobalBuffer((__gm__ int32_t*)ws,2000);gval.SetGlobalBuffer((__gm__ float*)(ws+BVAL),2000);gmeta.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        PipeBarrier<PIPE_ALL>();
        if(total){DataCopyPad(gcol[offset],pc,DataCopyExtParams{1,total*4,0,0,0});DataCopyPad(gval[offset],pv,DataCopyExtParams{1,total*4,0,0,0});}
        uint32_t owned=first<innerRows ? ((innerRows-first<13)?innerRows-first:13) : 0;
        if(owned){DataCopyPad(gmeta[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});DataCopyPad(gmeta[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}SyncAll();
    }
    template<bool OutputScratch>
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,16384);pipe.InitBuffer(idx,64000);pipe.InitBuffer(val,32000);pipe.InitBuffer(links,32000);pipe.InitBuffer(heads,64);
        pipe.InitBuffer(bcol,8000);pipe.InitBuffer(bval,8000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[entriesA+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[8000+pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        DataCopyPad(vv,gv,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> gbc,gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;
        gbc.SetGlobalBuffer((__gm__ int32_t*)ws,2000);gbv.SetGlobalBuffer((__gm__ float*)(ws+BVAL),2000);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopy(bcol.Get<int32_t>(),gbc,2000);DataCopy(bval.Get<float>(),gbv,2000);DataCopy(meta.Get<int32_t>(),gbm,1024);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        for(uint32_t r=0;r<13;++r)head[r]=-1;
        // Vector membership only; visit surviving original COO positions in reverse to preserve stable A links.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,2048);
        auto lo=membership.Get<uint8_t>();auto hi=lo[1024];
        // Links have not been built yet; reuse their storage for exact row conversion, then overwrite after V_S.
        auto rf=links.Get<float>();Cast(rf,ix,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesA+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesA+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesA+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesA/64&&entriesA%64)chosen&=(uint64_t(1)<<(entriesA%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t a=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[a]);next[a]=head[row-first];head[row-first]=int32_t(a);}}
        // Input conversion has finished; reuse raw scratch for column identity and expanded bit mask.
        auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
            for(int32_t a=head[rr];a>=0;a=next[a]){uint32_t k=uint32_t(ip[8000+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                for(uint32_t b=uint32_t(bm[k]);b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;bits[j>>6]|=uint64_t(1)<<(j&63);}}
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto compactReady=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(compactReady);WaitFlag<HardEvent::S_V>(compactReady);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        auto stagedCols=idx.Get<int32_t>();
        // The released value buffer holds 8,000 floats for at most 13 x 512 staged entries.
        auto stagedValues=val.Get<float>();
        if constexpr(OutputScratch){
            // The count prefix has been consumed. Stage this owner's compact rows in the released input buffers.
            for(uint32_t rr=0;rr<owned;++rr){
                const uint32_t row=first+rr,n=uint32_t(cnt.GetValue(row));
                if(n){
                    DataCopyPad(stagedCols[rr*512],gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
                    DataCopyPad(stagedValues[rr*512],gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
                }
            }
            // No final output write may overlap another owner's outstanding read.
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue(row));if(!n)continue;
            auto resultCols=oc;
            auto resultValues=ov;
            if constexpr(OutputScratch){
                resultCols=stagedCols[(row-first)*512];resultValues=stagedValues[(row-first)*512];
            }else{
            DataCopyPad(oc,gtc[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
            DataCopyPad(ov,gtv[row*512],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
            }
            Cast(ci,resultCols,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();Duplicate(oc,int32_t(row),n);PipeBarrier<PIPE_V>();Cast(rows,oc,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[offset],rows,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[offset],resultValues,DataCopyExtParams{1,n*4,0,0,0});
            offset+=n;PipeBarrier<PIPE_ALL>();
        }
        Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
        uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
        for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
            DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);if(uint64_t(outputCapacity)*2*sizeof(int64_t)>=SpspmmPolicy::SparseWorkspace){
            PackB(ib,vb,ic);Rows<true>(ia,va,ic,vc,ic);
        }else{
            PackB(ib,vb,ws);Rows<false>(ia,va,ic,vc,ws);
        }}
};

// Bounded resident layout: stable B packing, row-owner accumulation, hardware barriers, sorted COO output.
class SpspmmResidentSparseGather {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=8000, META=16000, CORECOUNTS=20096, ROWCOUNTS=21376;
    static constexpr uint32_t TMP_COL=23424, TMP_VAL=1072000;
    __aicore__ inline void PackB(GM_ADDR ib,GM_ADDR vb,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,packed,counts,meta;
        pipe.InitBuffer(raw,16000);pipe.InitBuffer(idx,16000);pipe.InitBuffer(val,8000);pipe.InitBuffer(links,8000);
        pipe.InitBuffer(heads,64);pipe.InitBuffer(packed,16000);pipe.InitBuffer(counts,1280);pipe.InitBuffer(meta,128);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)vb,entriesB);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix,ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        DataCopyPad(ri,gi[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(vv,gv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        Cast(ix[2000],ri,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        for(uint32_t i=0;i<16;++i)head[i]=-1;
        // Select this core's B rows, preserving every original COO position and duplicate.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,512);
        auto lo=membership.Get<uint8_t>();auto hi=lo[256];auto rf=raw.Get<float>();
        Duplicate(rf[(entriesB/64)*64],-1.0f,64);PipeBarrier<PIPE_V>();Cast(rf,ix,RoundMode::CAST_NONE,entriesB);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesB+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesB+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesB+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesB/64&&entriesB%64)chosen&=(uint64_t(1)<<(entriesB%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t b=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[b]);next[b]=head[row-first];head[row-first]=int32_t(b);}}
        auto pc=packed.Get<int32_t>();auto pv=packed.Get<float>()[2000];
        auto cp=(__ubuf__ int32_t*)pc.GetPhyAddr();auto fp=(__ubuf__ float*)pv.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        uint32_t total=0;
        for(uint32_t r=0;r<13;++r){mp[r]=total;for(int32_t b=head[r];b>=0;b=next[b]){cp[total]=ip[2000+b];fp[total]=vp[b];++total;}mp[16+r]=total-uint32_t(mp[r]);}
        auto cnt=counts.Get<int32_t>();Duplicate(cnt,int32_t(0),320);PipeBarrier<PIPE_ALL>();cnt.SetValue(0,int32_t(total));
        GlobalTensor<int32_t> gc;gc.SetGlobalBuffer((__gm__ int32_t*)(ws+CORECOUNTS),320);
        PipeBarrier<PIPE_ALL>();DataCopy(gc[core*8],cnt,8);SyncAll();
        DataCopy(cnt,gc,320);PipeBarrier<PIPE_ALL>();uint32_t offset=0;
        for(uint32_t k=0;k<core;++k)offset+=uint32_t(cnt.GetValue(k*8));
        for(uint32_t r=0;r<13;++r)mp[r]+=offset;
        GlobalTensor<int32_t> gcol,gmeta;GlobalTensor<float> gval;
        gcol.SetGlobalBuffer((__gm__ int32_t*)ws,2000);gval.SetGlobalBuffer((__gm__ float*)(ws+BVAL),2000);gmeta.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        PipeBarrier<PIPE_ALL>();
        if(total){DataCopyPad(gcol[offset],pc,DataCopyExtParams{1,total*4,0,0,0});DataCopyPad(gval[offset],pv,DataCopyExtParams{1,total*4,0,0,0});}
        uint32_t owned=first<innerRows ? ((innerRows-first<13)?innerRows-first:13) : 0;
        if(owned){DataCopyPad(gmeta[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});DataCopyPad(gmeta[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}SyncAll();
    }
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,16384);pipe.InitBuffer(idx,64000);pipe.InitBuffer(val,32000);pipe.InitBuffer(links,32000);pipe.InitBuffer(heads,64);
        pipe.InitBuffer(bcol,8000);pipe.InitBuffer(bval,8000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[entriesA+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[8000+pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        DataCopyPad(vv,gv,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> gbc,gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;
        gbc.SetGlobalBuffer((__gm__ int32_t*)ws,2000);gbv.SetGlobalBuffer((__gm__ float*)(ws+BVAL),2000);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopy(bcol.Get<int32_t>(),gbc,2000);DataCopy(bval.Get<float>(),gbv,2000);DataCopy(meta.Get<int32_t>(),gbm,1024);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        for(uint32_t r=0;r<13;++r)head[r]=-1;
        // Vector membership only; visit surviving original COO positions in reverse to preserve stable A links.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,2048);
        auto lo=membership.Get<uint8_t>();auto hi=lo[1024];
        // Links have not been built yet; reuse their storage for exact row conversion, then overwrite after V_S.
        auto rf=links.Get<float>();Cast(rf,ix,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesA+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesA+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesA+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesA/64&&entriesA%64)chosen&=(uint64_t(1)<<(entriesA%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t a=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[a]);next[a]=head[row-first];head[row-first]=int32_t(a);}}
        // Input conversion has finished; reuse raw scratch for column identity and expanded bit mask.
        auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
            for(int32_t a=head[rr];a>=0;a=next[a]){uint32_t k=uint32_t(ip[8000+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                for(uint32_t b=uint32_t(bm[k]);b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;bits[j>>6]|=uint64_t(1)<<(j&63);}}
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto compactReady=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(compactReady);WaitFlag<HardEvent::S_V>(compactReady);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);PackB(ib,vb,ws);Rows(ia,va,ic,vc,ws);}
};

// Sorted B stays in original COO order; row-owner accumulation and hardware barriers.
class SpspmmResidentSparseDirect {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=8000, META=16000, CORECOUNTS=20096, ROWCOUNTS=21376;
    static constexpr uint32_t TMP_COL=23424, TMP_VAL=1072000;
    __aicore__ inline void BuildBRows(GM_ADDR ib,GM_ADDR ws) {
        const uint32_t first=GetBlockIdx()*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,meta;pipe.InitBuffer(raw,16000);pipe.InitBuffer(meta,128);
        auto ri=raw.Get<int64_t>();GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        auto ready=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(ready);WaitFlag<HardEvent::MTE2_S>(ready);
        auto rows=(__ubuf__ int32_t*)ri.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        uint32_t lo=0,hi=entriesB;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<first)lo=mid+1;else hi=mid;}
        uint32_t bp=lo;
        for(uint32_t r=0;r<13;++r){uint32_t begin=bp;while(bp<entriesB && uint32_t(rows[bp*2])==first+r)++bp;mp[r]=int32_t(begin);mp[16+r]=int32_t(bp-begin);}
        uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
        GlobalTensor<int32_t> gm;gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);PipeBarrier<PIPE_ALL>();
        if(owned){DataCopyPad(gm[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});DataCopyPad(gm[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}
        SyncAll();
    }
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,16384);pipe.InitBuffer(idx,64000);pipe.InitBuffer(val,32000);pipe.InitBuffer(links,32000);pipe.InitBuffer(heads,64);
        pipe.InitBuffer(bcol,8000);pipe.InitBuffer(bval,8000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        for(uint32_t pos=0;pos<entriesA;pos+=2048){uint32_t n=entriesA-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[entriesA+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[8000+pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        DataCopyPad(vv,gv,DataCopyExtParams{1,entriesA*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;GlobalTensor<int64_t> originalB;
        originalB.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gbv.SetGlobalBuffer((__gm__ float*)vb,entriesB);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopyPad(ri,originalB[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        DataCopyPad(bval.Get<float>(),gbv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});DataCopy(meta.Get<int32_t>(),gbm,1024);PipeBarrier<PIPE_ALL>();
        Cast(bcol.Get<int32_t>(),ri,RoundMode::CAST_NONE,entriesB);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        for(uint32_t r=0;r<13;++r)head[r]=-1;
        // Vector membership only; visit surviving original COO positions in reverse to preserve stable A links.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,2048);
        auto lo=membership.Get<uint8_t>();auto hi=lo[1024];
        // Links have not been built yet; reuse their storage for exact row conversion, then overwrite after V_S.
        auto rf=links.Get<float>();Cast(rf,ix,RoundMode::CAST_NONE,entriesA);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((entriesA+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((entriesA+63)/64)*64);
        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        for(int32_t word=int32_t((entriesA+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==entriesA/64&&entriesA%64)chosen&=(uint64_t(1)<<(entriesA%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t a=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[a]);next[a]=head[row-first];head[row-first]=int32_t(a);}}
        // Input conversion has finished; reuse raw scratch for column identity and expanded bit mask.
        auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(mask.Get<uint32_t>(),uint32_t(0),16);PipeBarrier<PIPE_ALL>();
            for(int32_t a=head[rr];a>=0;a=next[a]){uint32_t k=uint32_t(ip[8000+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                for(uint32_t b=uint32_t(bm[k]);b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;bits[j>>6]|=uint64_t(1)<<(j&63);}}
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto compactReady=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(compactReady);WaitFlag<HardEvent::S_V>(compactReady);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ __attribute__((noinline)) void RunUnsortedFallback(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
                               GM_ADDR ic, GM_ADDR vc, const __gm__ SpspmmTilingData &t) {
        const uint32_t u=uint32_t(t.u), core=GetBlockIdx(), first=core*4, last=first+4, lanes=256;
        TPipe pipe;
        TBuf<QuePosition::VECCALC> inputs, storage, bm, oi, oj, ov, padidx, padval;
        pipe.InitBuffer(inputs, 8000);
        auto ai=inputs.Get<int64_t>(); auto bi=ai[400];
        auto aval=inputs.Get<float>()[1600]; auto bval=inputs.Get<float>()[1800];
        GlobalTensor<int64_t> gai, gbi; gai.SetGlobalBuffer((__gm__ int64_t*)ia, 400); gbi.SetGlobalBuffer((__gm__ int64_t*)ib, 400);
        GlobalTensor<float> gav, gbv; gav.SetGlobalBuffer((__gm__ float*)va, 200); gbv.SetGlobalBuffer((__gm__ float*)vb, 200);
        DataCopy(ai, gai, 400); DataCopy(bi, gbi, 400); DataCopy(aval, gav, 200); DataCopy(bval, gbv, 200);
        PipeBarrier<PIPE_ALL>();
        auto aidx=(__ubuf__ int64_t*)ai.GetPhyAddr(); auto bidx=(__ubuf__ int64_t*)bi.GetPhyAddr();
        auto av=(__ubuf__ float*)aval.GetPhyAddr(); auto bv=(__ubuf__ float*)bval.GetPhyAddr();
        pipe.InitBuffer(storage, 34048); pipe.InitBuffer(bm, 512);
        pipe.InitBuffer(oi, lanes*8); pipe.InitBuffer(oj, lanes*8); pipe.InitBuffer(ov, lanes*4);
        pipe.InitBuffer(padidx, lanes*8); pipe.InitBuffer(padval, lanes*4);
        auto ub=storage.Get<uint8_t>().GetPhyAddr();
        auto sums=(__ubuf__ float*)ub; auto present=(__ubuf__ uint64_t*)(ub+16384);
        auto head=(__ubuf__ int32_t*)(ub+32768); auto next=(__ubuf__ int32_t*)(ub+33024);
        auto bmask=bm.Get<uint32_t>(); auto mb=(__ubuf__ uint64_t*)bmask.GetPhyAddr();
        auto ri=oi.Get<int64_t>(); auto ci=oj.Get<int64_t>(); auto vv=ov.Get<float>();
        auto rp=(__ubuf__ int64_t*)ri.GetPhyAddr(); auto cp=(__ubuf__ int64_t*)ci.GetPhyAddr(); auto vp=(__ubuf__ float*)vv.GetPhyAddr();
        auto pi=padidx.Get<int64_t>(); auto pv=padval.Get<float>();
        Duplicate(storage.Get<float>(), 0.0f, 8192); Duplicate(bmask, uint32_t(0), 128);
        Duplicate(pi.ReinterpretCast<int32_t>(), int32_t(-1), 2*lanes); Duplicate(pv, 0.0f, lanes);
        PipeBarrier<PIPE_ALL>();
        for(uint32_t k=0;k<64;++k)head[k]=-1;
        for(int32_t b=199;b>=0;--b){uint32_t k=uint32_t(bidx[b]),j=uint32_t(bidx[200+b]);next[b]=head[k];head[k]=b;mb[k]|=uint64_t(1)<<j;}
        for(uint32_t a=0;a<200;++a){
            uint32_t row=uint32_t(aidx[a]),k=uint32_t(aidx[200+a]);
            present[row]|=mb[k];
            if(row<first||row>=last)continue;
            float value=av[a];
            for(int32_t b=head[k];b>=0;b=next[b]){uint32_t slot=row*64+uint32_t(bidx[200+b]);sums[slot]=sums[slot]+value*bv[b];}
        }
        uint32_t offset=0,total=0,out=0;
        for(uint32_t word=0;word<64;++word){uint32_t count=uint32_t(GetBitCount<1>(present[word]));if(word<first)offset+=count;total+=count;}
        for(uint32_t word=first;word<last;++word){
            uint64_t bits=present[word];
            while(bits){uint32_t c=uint32_t(GetSFFValue<1>(bits));bits&=bits-1;rp[out]=word;cp[out]=c;vp[out]=sums[word*64+c];++out;}
        }
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<int64_t> gi; gi.SetGlobalBuffer((__gm__ int64_t*)ic, u*2);
        GlobalTensor<float> gv; gv.SetGlobalBuffer((__gm__ float*)vc, u);
        if(out){DataCopyPad(gi[offset],ri,DataCopyExtParams{1,out*8,0,0,0});DataCopyPad(gi[u+offset],ci,DataCopyExtParams{1,out*8,0,0,0});DataCopyPad(gv[offset],vv,DataCopyExtParams{1,out*4,0,0,0});}
        uint32_t begin=total+core*lanes;
        if(begin<u){uint32_t count=u-begin;if(count>lanes)count=lanes;
            DataCopyPad(gi[begin],pi,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(gi[u+begin],pi,DataCopyExtParams{1,count*8,0,0,0});DataCopyPad(gv[begin],pv,DataCopyExtParams{1,count*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();
    }
    template <typename U>
    __aicore__ __attribute__((always_inline)) static LocalTensor<U> Ub(uint32_t byteOff, uint32_t count) {
        return LocalTensor<U>(TPosition::VECCALC, byteOff, count);
    }
    template <uint32_t OWNERS>
    __aicore__ __attribute__((always_inline)) void RunAivOnly(
        GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
        GM_ADDR ic, GM_ADDR vc) {
        // Zero-barrier AIV_ONLY small FP32 SpGEMM v5:
        // - Single-pass 64-bit ST.B64 bTable[4096] packing [bValBits, 0x3f800000+b] (only 200 stores!)
        // - Completely eliminates aKUsed, Gather(bNeed), Compares(bNeed), vreducev2(bNeed), and bNeed scatter loop!
        // - 2-phase 8-way ping-pong (zero MOV_XD_XN, low register pressure, compact I-cache)
        constexpr uint32_t e1 = 200, e2 = 200, u = 4096;
        constexpr uint32_t ownerRows = 64 / OWNERS;
        constexpr uint32_t lanes = ownerRows * 64;
        constexpr uint32_t idsCount = lanes > 256 ? lanes : 256;

        constexpr uint32_t OFF_AI         = 0;       // 3200B -> [0..3200)
        constexpr uint32_t OFF_BI         = 3200;    // 3200B -> [3200..6400)
        constexpr uint32_t OFF_AVAL       = 6400;    //  800B -> [6400..7200)
        constexpr uint32_t OFF_BVAL       = 7200;    //  800B -> [7200..8000)
        constexpr uint32_t OFF_AALL       = 8192;    // 1600B -> [8192..9792)
        constexpr uint32_t OFF_BALL       = 9984;    // 1600B -> [9984..11584)
        constexpr uint32_t OFF_BSLOT      = 11776;   // 1024B -> [11776..12800)
        constexpr uint32_t OFF_BSLOT64    = 12800;   // 2048B -> [12800..14848)
        constexpr uint32_t OFF_BSLOT_4    = 14848;   // 1024B (bSlot<<2 for Gather<float>) -> [14848..15872)
        constexpr uint32_t OFF_ASLOT_T    = 15872;   // 1024B -> [15872..16896)
        constexpr uint32_t OFF_ASLOT_T64  = 16896;   // 2048B -> [16896..18944)
        constexpr uint32_t OFF_AROWS      = 18944;   // 1024B -> [18944..19968)
        constexpr uint32_t OFF_ARKALL     = 19968;   // 1024B -> [19968..20992)
        constexpr uint32_t OFF_MASK       = 20992;   //  256B (0:maskA, 32:maskA_hi, 96:dupB) -> [20992..21248)

        // Contiguous zero-init block: BTABLE(32768)+AMASKT(16384)+SUMS(4096)+ROWPAT(512)
        constexpr uint32_t OFF_ZERO       = 21504;
        constexpr uint32_t OFF_BTABLE     = 21504;   // 32768B (4096 uint64: [val, tag]) -> [21504..54272)
        constexpr uint32_t OFF_AMASKT     = 54272;   // 16384B (4096 uint32)             -> [54272..70656)
        constexpr uint32_t OFF_SUMS       = 70656;   //  4096B (<=1024 float)            -> [70656..74752)
        constexpr uint32_t OFF_ROWPAT     = 74752;   //   512B (<=16x32B)                -> [74752..75264)
        constexpr uint32_t ZERO_FLOATS    = (OFF_ROWPAT + 512 - OFF_ZERO) / 4; // 13440 floats (210 repeats)

        constexpr uint32_t OFF_BDENSE     = 75264;   // 16384B (4096 float)              -> [75264..91648)
        constexpr uint32_t OFF_BOCC       = 91648;   // 16384B (4096 float)              -> [91648..108032)
        constexpr uint32_t OFF_BMASK      = 108032;  //   512B (128 uint32)              -> [108032..108544)
        constexpr uint32_t OFF_BMASK_BRCB = 108544;  //  4096B (128x32B blocks)          -> [108544..112640)
        constexpr uint32_t OFF_TMP        = 112640;  // 32768B (cMaskLo@+0, cMaskHi@+256)-> [112640..145408)
        constexpr uint32_t OFF_ARK        = 145408;  //  1024B                           -> [145408..146432)
        constexpr uint32_t OFF_AVPACK     = 146432;  //  1024B                           -> [146432..147456)
        constexpr uint32_t OFF_IDS        = 147456;  //  4096B (<=1024 int32)            -> [147456..151552)
        constexpr uint32_t OFF_BGA_TAG    = 151552;  //  1024B (256 float)               -> [151552..152576)
        constexpr uint32_t OFF_BEXP_TAG_F = 152576;  //  1024B (256 float: 0x3f800000+b) -> [152576..153600)
        constexpr uint32_t OFF_PADIDX     = 153600;  //  8192B (<=1024 int64)            -> [153600..161792)
        constexpr uint32_t OFF_PADVAL     = 161792;  //  4096B (<=1024 float)            -> [161792..165888)
        // Reuse dead OFF_BTABLE [21504..54272) for Stage 4b compaction + Cast outputs (32768B exact fit!):
        constexpr uint32_t OFF_COMPACT    = 21504;   //  4096B (<=1024 float)            -> [21504..25600)
        constexpr uint32_t OFF_COLS       = 25600;   //  4096B (<=1024 int32)            -> [25600..29696)
        constexpr uint32_t OFF_ROWNUMS    = 29696;   //  4096B (<=1024 int32)            -> [29696..33792)
        constexpr uint32_t OFF_ROWBASE    = 33792;   //  4096B (<=1024 int32)            -> [33792..37888)
        constexpr uint32_t OFF_ROWOUT     = 37888;   //  8192B (<=1024 int64)            -> [37888..46080)
        constexpr uint32_t OFF_COLOUT     = 46080;   //  8192B (<=1024 int64)            -> [46080..54272)

        // Stage 1: Fire all 4 input loads immediately (BI + BVAL first so Stage 3a bTable starts earliest).
        {
            GlobalTensor<int64_t> gbi, gai;
            gbi.SetGlobalBuffer((__gm__ int64_t*)ib, 400);
            gai.SetGlobalBuffer((__gm__ int64_t*)ia, 400);
            GlobalTensor<float> gbv, gav;
            gbv.SetGlobalBuffer((__gm__ float*)vb, e2);
            gav.SetGlobalBuffer((__gm__ float*)va, e1);
            DataCopy(Ub<int64_t>(OFF_BI, 400), gbi, 400);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DataCopy(Ub<float>(OFF_BVAL, e2), gbv, e2);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            DataCopy(Ub<int64_t>(OFF_AI, 400), gai, 400);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            DataCopy(Ub<float>(OFF_AVAL, e1), gav, e1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        const uint32_t core = GetBlockIdx(), first = core * ownerRows;
        const uint32_t zeroRT = core >> 16;
        const uint32_t allOnes32 = 0xFFFFFFFFU - zeroRT;

        auto idsPtr64 = (__ubuf__ uint64_t*)Ub<int32_t>(OFF_IDS, idsCount).GetPhyAddr();
        idsPtr64[0] = 0x0000000100000000ULL;
        idsPtr64[1] = 0x0000000300000002ULL;
        idsPtr64[2] = 0x0000000500000004ULL;
        idsPtr64[3] = 0x0000000700000006ULL;
        SetFlag<HardEvent::S_V>(EVENT_ID0);

        Duplicate(Ub<float>(OFF_ZERO, ZERO_FLOATS), 0.0f, ZERO_FLOATS);
        Duplicate(Ub<float>(OFF_AROWS, 256), -1.0f, 256);
        Duplicate(Ub<int32_t>(OFF_PADIDX, lanes * 2), int32_t(-1), lanes * 2);
        Duplicate(Ub<float>(OFF_PADVAL, lanes), 0.0f, lanes);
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
        Adds(Ub<int32_t>(OFF_BEXP_TAG_F, 256), Ub<int32_t>(OFF_IDS, 256), int32_t(0x3f800000), 256);
        if constexpr (idsCount > 256) {
            Adds(Ub<int32_t>(OFF_IDS + 1024, 256), Ub<int32_t>(OFF_IDS, 256), int32_t(256), 256);
        }
        if constexpr (idsCount > 512) {
            PipeBarrier<PIPE_V>();
            Adds(Ub<int32_t>(OFF_IDS + 2048, 512), Ub<int32_t>(OFF_IDS, 512), int32_t(512), 512);
        }

        // Stage 2a: Unpack BI -> bSlot, bSlot64, bSlot4 (bSlot<<2 for Gather<float>).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(Ub<int32_t>(OFF_BALL, 400), Ub<int64_t>(OFF_BI, 400), RoundMode::CAST_NONE, 400);
        PipeBarrier<PIPE_V>();
        ShiftLeft(Ub<uint32_t>(OFF_BSLOT, 256), Ub<uint32_t>(OFF_BALL, 256), uint32_t(6), 256);
        PipeBarrier<PIPE_V>();
        Add(Ub<int32_t>(OFF_BSLOT, 256), Ub<int32_t>(OFF_BSLOT, 256), Ub<int32_t>(OFF_BALL + 800, 256), 256);
        PipeBarrier<PIPE_V>();
        Cast(Ub<int64_t>(OFF_BSLOT64, 256), Ub<int32_t>(OFF_BSLOT, 256), RoundMode::CAST_NONE, e2);
        ShiftLeft(Ub<uint32_t>(OFF_BSLOT_4, 256), Ub<uint32_t>(OFF_BSLOT, 256), uint32_t(2), 256);
        SetFlag<HardEvent::V_S>(EVENT_ID0);

        // Stage 2b: Queue AI unpack + aSlotT64 + owner A compaction on PIPE_V (overlaps with Stage 3a bTable scatter!).
        const float loF = float(int32_t(first));
        const float hiF = float(int32_t(first + ownerRows));
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(Ub<int32_t>(OFF_AALL, 400), Ub<int64_t>(OFF_AI, 400), RoundMode::CAST_NONE, 400);
        PipeBarrier<PIPE_V>();
        Cast(Ub<float>(OFF_AROWS, 256), Ub<int32_t>(OFF_AALL, 400), RoundMode::CAST_NONE, e1);
        Adds(Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_AALL, 256), -int32_t(first), 256);
        ShiftLeft(Ub<uint32_t>(OFF_ASLOT_T, 256), Ub<uint32_t>(OFF_AALL + 800, 256), uint32_t(6), 256);
        PipeBarrier<PIPE_V>();
        Compares(Ub<uint8_t>(OFF_MASK, 32), Ub<float>(OFF_AROWS, 256), loF, CMPMODE::GE, 256);
        Compares(Ub<uint8_t>(OFF_MASK + 32, 32), Ub<float>(OFF_AROWS, 256), hiF, CMPMODE::LT, 256);
        ShiftLeft(Ub<uint32_t>(OFF_ARKALL, 256), Ub<uint32_t>(OFF_ARKALL, 256), uint32_t(6), 256);
        Add(Ub<int32_t>(OFF_ASLOT_T, 256), Ub<int32_t>(OFF_ASLOT_T, 256), Ub<int32_t>(OFF_AALL, 256), 256);
        PipeBarrier<PIPE_V>();
        And(Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK, 16), Ub<uint16_t>(OFF_MASK + 32, 16), 16);
        Add(Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_ARKALL, 256), Ub<int32_t>(OFF_AALL + 800, 256), 256);
        Cast(Ub<int64_t>(OFF_ASLOT_T64, 256), Ub<int32_t>(OFF_ASLOT_T, 256), RoundMode::CAST_NONE, e1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        PipeBarrier<PIPE_V>();
        {
            SetMaskCount();
#if defined(__DAV_VEC__)
            set_vector_mask(0, e1);
            vreducev2((__ubuf__ uint32_t*)Ub<int32_t>(OFF_ARK, 256).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<int32_t>(OFF_ARKALL, 256).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK, 8).GetPhyAddr(),
                      uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
            vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_AVPACK, 256).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<float>(OFF_AVAL, 256).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_MASK, 8).GetPhyAddr(),
                      uint8_t(1), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
#endif
            SetMaskNorm();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);

        // Stage 3a: Single-pass 2-phase 8-way ST.B64 bTable[slot] = (tag << 32) | bValBits (200 stores total!).
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        {
            auto bSlot64Ptr = (__ubuf__ uint64_t*)Ub<int64_t>(OFF_BSLOT64, 256).GetPhyAddr();
            auto bValU32 = (__ubuf__ uint32_t*)Ub<float>(OFF_BVAL, e2).GetPhyAddr();
            auto bTablePtr = (__ubuf__ uint64_t*)Ub<uint64_t>(OFF_BTABLE, 4096).GetPhyAddr();
            uint64_t a0 = bSlot64Ptr[0], a1 = bSlot64Ptr[1], a2 = bSlot64Ptr[2], a3 = bSlot64Ptr[3];
            uint64_t tagHi = uint64_t(0x3f800000U | zeroRT) << 32;
            constexpr uint64_t S1 = 1ULL << 32, S2 = 2ULL << 32, S3 = 3ULL << 32;
            constexpr uint64_t S4 = 4ULL << 32, S5 = 5ULL << 32, S6 = 6ULL << 32, S7 = 7ULL << 32;
            constexpr uint64_t S8 = 8ULL << 32;
            #pragma unroll 1
            for (uint32_t b = 0; b < 192U; b += 8U) {
                const uint64_t b0 = bSlot64Ptr[b + 4], b1 = bSlot64Ptr[b + 5];
                const uint64_t b2 = bSlot64Ptr[b + 6], b3 = bSlot64Ptr[b + 7];
                const uint64_t v0 = uint64_t(bValU32[b]),     v1 = uint64_t(bValU32[b + 1]);
                const uint64_t v2 = uint64_t(bValU32[b + 2]), v3 = uint64_t(bValU32[b + 3]);
                bTablePtr[a0] = v0 | tagHi;
                bTablePtr[a1] = v1 | (tagHi + S1);
                bTablePtr[a2] = v2 | (tagHi + S2);
                bTablePtr[a3] = v3 | (tagHi + S3);
                a0 = bSlot64Ptr[b + 8];  a1 = bSlot64Ptr[b + 9];
                a2 = bSlot64Ptr[b + 10]; a3 = bSlot64Ptr[b + 11];
                const uint64_t v4 = uint64_t(bValU32[b + 4]), v5 = uint64_t(bValU32[b + 5]);
                const uint64_t v6 = uint64_t(bValU32[b + 6]), v7 = uint64_t(bValU32[b + 7]);
                bTablePtr[b0] = v4 | (tagHi + S4);
                bTablePtr[b1] = v5 | (tagHi + S5);
                bTablePtr[b2] = v6 | (tagHi + S6);
                bTablePtr[b3] = v7 | (tagHi + S7);
                tagHi += S8;
            }
            const uint64_t b0 = bSlot64Ptr[196], b1 = bSlot64Ptr[197];
            const uint64_t b2 = bSlot64Ptr[198], b3 = bSlot64Ptr[199];
            bTablePtr[a0] = uint64_t(bValU32[192]) | tagHi;
            bTablePtr[a1] = uint64_t(bValU32[193]) | (tagHi + S1);
            bTablePtr[a2] = uint64_t(bValU32[194]) | (tagHi + S2);
            bTablePtr[a3] = uint64_t(bValU32[195]) | (tagHi + S3);
            bTablePtr[b0] = uint64_t(bValU32[196]) | (tagHi + S4);
            bTablePtr[b1] = uint64_t(bValU32[197]) | (tagHi + S5);
            bTablePtr[b2] = uint64_t(bValU32[198]) | (tagHi + S6);
            bTablePtr[b3] = uint64_t(bValU32[199]) | (tagHi + S7);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);

        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        {
            SetMaskCount();
#if defined(__DAV_VEC__)
            set_vector_mask(0, 8192);
            auto bTblU32 = (__ubuf__ uint32_t*)Ub<uint64_t>(OFF_BTABLE, 4096).GetPhyAddr();
            auto nullSrc1 = bTblU32 + 1024;
            vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_BDENSE, 4096).GetPhyAddr(),
                      bTblU32, nullSrc1, uint8_t(1), uint16_t(1), uint8_t(1), uint16_t(8), uint16_t(0));
            vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_BOCC, 4096).GetPhyAddr(),
                      bTblU32, nullSrc1, uint8_t(1), uint16_t(1), uint8_t(2), uint16_t(8), uint16_t(0));
#endif
            SetMaskNorm();
        }
        PipeBarrier<PIPE_V>();
        Compares(Ub<uint8_t>(OFF_BMASK, 512), Ub<float>(OFF_BOCC, 4096), 0.0f, CMPMODE::GT, 4096);
        Gather(Ub<float>(OFF_BGA_TAG, 256), Ub<float>(OFF_BOCC, 4096), Ub<uint32_t>(OFF_BSLOT_4, 256), uint32_t(0), e2);
        PipeBarrier<PIPE_V>();
        Brcb(Ub<uint32_t>(OFF_BMASK_BRCB, 1024), Ub<uint32_t>(OFF_BMASK, 128), uint8_t(16), BrcbRepeatParams{1, 8});
        Compare(Ub<uint8_t>(OFF_MASK + 96, 32), Ub<float>(OFF_BGA_TAG, 256), Ub<float>(OFF_BEXP_TAG_F, 256), CMPMODE::NE, 256);
        SetFlag<HardEvent::V_S>(EVENT_ID2);

        // Stage 3b: Compact 2-phase 8-way ping-pong A_mask_T[aCol*64 + aRow] = 0xFFFFFFFFU (200 stores, 100% LDP!).
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        {
            auto aSlotT64Ptr = (__ubuf__ uint64_t*)Ub<int64_t>(OFF_ASLOT_T64, 256).GetPhyAddr();
            auto aMaskTPtr = (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_AMASKT, 4096).GetPhyAddr();
            uint64_t a0 = aSlotT64Ptr[0], a1 = aSlotT64Ptr[1], a2 = aSlotT64Ptr[2], a3 = aSlotT64Ptr[3];
            #pragma unroll 1
            for (uint32_t a = 0; a < 192U; a += 8U) {
                const uint64_t b0 = aSlotT64Ptr[a + 4], b1 = aSlotT64Ptr[a + 5];
                const uint64_t b2 = aSlotT64Ptr[a + 6], b3 = aSlotT64Ptr[a + 7];
                aMaskTPtr[a0] = allOnes32; aMaskTPtr[a1] = allOnes32;
                aMaskTPtr[a2] = allOnes32; aMaskTPtr[a3] = allOnes32;
                a0 = aSlotT64Ptr[a + 8];  a1 = aSlotT64Ptr[a + 9];
                a2 = aSlotT64Ptr[a + 10]; a3 = aSlotT64Ptr[a + 11];
                aMaskTPtr[b0] = allOnes32; aMaskTPtr[b1] = allOnes32;
                aMaskTPtr[b2] = allOnes32; aMaskTPtr[b3] = allOnes32;
            }
            const uint64_t b0 = aSlotT64Ptr[196], b1 = aSlotT64Ptr[197];
            const uint64_t b2 = aSlotT64Ptr[198], b3 = aSlotT64Ptr[199];
            aMaskTPtr[a0] = allOnes32; aMaskTPtr[a1] = allOnes32;
            aMaskTPtr[a2] = allOnes32; aMaskTPtr[a3] = allOnes32;
            aMaskTPtr[b0] = allOnes32; aMaskTPtr[b1] = allOnes32;
            aMaskTPtr[b2] = allOnes32; aMaskTPtr[b3] = allOnes32;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID3);

        // Queue full 64x64 boolean matmul C_mask = A_bool @ B_bool on PIPE_V (overlaps with dupB check + VAXPY issue!).
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        SetMaskNorm();
        SetVectorMask<uint16_t>(128);
        And<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 16384), Ub<uint16_t>(OFF_AMASKT, 8192),
                             Ub<uint16_t>(OFF_BMASK_BRCB, 2048), uint64_t(128), uint8_t(64),
                             BinaryRepeatParams{1, 1, 0, 16, 8, 2});
        And<uint16_t, false>(Ub<uint16_t>(OFF_TMP + 256, 16256), Ub<uint16_t>(OFF_AMASKT, 8192),
                             Ub<uint16_t>(OFF_BMASK_BRCB + 32, 2032), uint64_t(128), uint8_t(64),
                             BinaryRepeatParams{1, 1, 0, 16, 8, 2});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 8192), Ub<uint16_t>(OFF_TMP, 8192),
                            Ub<uint16_t>(OFF_TMP + 16384, 8192), uint64_t(128), uint8_t(64),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 4096), Ub<uint16_t>(OFF_TMP, 4096),
                            Ub<uint16_t>(OFF_TMP + 8192, 4096), uint64_t(128), uint8_t(32),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 2048), Ub<uint16_t>(OFF_TMP, 2048),
                            Ub<uint16_t>(OFF_TMP + 4096, 2048), uint64_t(128), uint8_t(16),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 1024), Ub<uint16_t>(OFF_TMP, 1024),
                            Ub<uint16_t>(OFF_TMP + 2048, 1024), uint64_t(128), uint8_t(8),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 512), Ub<uint16_t>(OFF_TMP, 512),
                            Ub<uint16_t>(OFF_TMP + 1024, 512), uint64_t(128), uint8_t(4),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Or<uint16_t, false>(Ub<uint16_t>(OFF_TMP, 256), Ub<uint16_t>(OFF_TMP, 256),
                            Ub<uint16_t>(OFF_TMP + 512, 256), uint64_t(128), uint8_t(2),
                            BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        ResetMask();
        SetFlag<HardEvent::V_S>(EVENT_ID3);

        // Stage 4a: Exact dupB fixup (0..3 entries total!) + VAXPY (overlapped with And+Or-tree!).
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        auto maskAPtr = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK, 32).GetPhyAddr();
        const uint32_t aCount = uint32_t(GetBitCount<1>(maskAPtr[0]))
                              + uint32_t(GetBitCount<1>(maskAPtr[1]))
                              + uint32_t(GetBitCount<1>(maskAPtr[2]))
                              + uint32_t(GetBitCount<1>(maskAPtr[3]));
        if (aCount) {
            auto dupBPtr = (__ubuf__ uint64_t*)Ub<uint8_t>(OFF_MASK + 96, 32).GetPhyAddr();
            const uint64_t d0 = dupBPtr[0];
            const uint64_t d1 = dupBPtr[1];
            const uint64_t d2 = dupBPtr[2];
            const uint64_t d3 = dupBPtr[3] & 0xFFULL;
            if ((d0 | d1 | d2 | d3) != 0ULL) {
                auto bDensePtr = (__ubuf__ float*)Ub<float>(OFF_BDENSE, 4096).GetPhyAddr();
                auto bSlotAllPtr = (__ubuf__ uint32_t*)Ub<int32_t>(OFF_BSLOT, 256).GetPhyAddr();
                auto bValAllPtr = (__ubuf__ float*)Ub<float>(OFF_BVAL, 256).GetPhyAddr();
                uint64_t dw[4] = {d0, d1, d2, d3};
                #pragma unroll
                for (uint32_t w = 0; w < 4; ++w) {
                    uint64_t bits = dw[w];
                    while (bits) {
                        const uint32_t b = (w << 6) + uint32_t(GetSFFValue<1>(bits));
                        bits &= bits - 1;
                        const uint32_t sl = bSlotAllPtr[b];
                        bDensePtr[sl] = bDensePtr[sl] + bValAllPtr[b];
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }

            auto aRKPtr = (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ARK, 256).GetPhyAddr();
            auto aVPackPtr = (__ubuf__ float*)Ub<float>(OFF_AVPACK, 256).GetPhyAddr();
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
                                          Ub<float>(OFF_BDENSE + k * 256, 64),
                                          scaleA, uint64_t(64), uint8_t(1), UnaryRepeatParams{1, 1, 8, 8});
                dirtyRows |= rbit;
            }
            ResetMask();
        }

        // Stage 4b: Extract owner rowPat + out -> queue PIPE_V compaction/Cast -> 4-accumulator LDP popcnt!
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        auto cLo32 = (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_TMP, 64).GetPhyAddr();
        auto cHi32 = (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_TMP + 256, 64).GetPhyAddr();
        auto mark = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_ROWPAT, ownerRows * 8).GetPhyAddr();
        uint32_t out = 0;
        #pragma unroll
        for (uint32_t r = 0; r < ownerRows; ++r) {
            const uint64_t m = uint64_t(cLo32[first + r]) | (uint64_t(cHi32[first + r]) << 32);
            mark[r * 4] = m;
            out += uint32_t(GetBitCount<1>(m));
        }

        if (out) {
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
#if defined(__DAV_VEC__)
            set_vector_mask(0, 0);
            vreducev2((__ubuf__ uint32_t*)Ub<float>(OFF_COMPACT, lanes).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<float>(OFF_SUMS, lanes).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ROWPAT, ownerRows * 8).GetPhyAddr(),
                      uint8_t(ownerRows), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(1));
            vreducev2((__ubuf__ uint32_t*)Ub<int32_t>(OFF_COLS, lanes).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<int32_t>(OFF_IDS, lanes).GetPhyAddr(),
                      (__ubuf__ uint32_t*)Ub<uint32_t>(OFF_ROWPAT, ownerRows * 8).GetPhyAddr(),
                      uint8_t(ownerRows), uint16_t(1), uint8_t(0), uint16_t(8), uint16_t(1));
#endif
            SetMaskNorm();
            PipeBarrier<PIPE_V>();

            const uint8_t reps64 = uint8_t((out + 63U) >> 6);
            const uint8_t reps32 = uint8_t((out + 31U) >> 5);
            SetVectorMask<float>(64);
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

        auto cLo64 = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_TMP, 64).GetPhyAddr();
        auto cHi64 = (__ubuf__ uint64_t*)Ub<uint32_t>(OFF_TMP + 256, 64).GetPhyAddr();
        const uint32_t pStart = first >> 1;
        const uint32_t pEnd = (first + ownerRows) >> 1;
        uint32_t offset = 0, after = 0;
        {
            uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint32_t p = 0;
            for (; p + 3 < pStart; p += 4) {
                const uint64_t l0 = cLo64[p],     l1 = cLo64[p + 1];
                const uint64_t l2 = cLo64[p + 2], l3 = cLo64[p + 3];
                const uint64_t halfLo = cHi64[p],     halfHi = cHi64[p + 1];
                const uint64_t hv2 = cHi64[p + 2], hdr3 = cHi64[p + 3];
                s0 += uint32_t(GetBitCount<1>(l0)) + uint32_t(GetBitCount<1>(halfLo));
                s1 += uint32_t(GetBitCount<1>(l1)) + uint32_t(GetBitCount<1>(halfHi));
                s2 += uint32_t(GetBitCount<1>(l2)) + uint32_t(GetBitCount<1>(hv2));
                s3 += uint32_t(GetBitCount<1>(l3)) + uint32_t(GetBitCount<1>(hdr3));
            }
            for (; p < pStart; ++p) {
                s0 += uint32_t(GetBitCount<1>(cLo64[p])) + uint32_t(GetBitCount<1>(cHi64[p]));
            }
            offset = (s0 + s1) + (s2 + s3);
        }
        {
            uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint32_t p = pEnd;
            for (; p + 3 < 32U; p += 4) {
                const uint64_t l0 = cLo64[p],     l1 = cLo64[p + 1];
                const uint64_t l2 = cLo64[p + 2], l3 = cLo64[p + 3];
                const uint64_t halfLo = cHi64[p],     halfHi = cHi64[p + 1];
                const uint64_t hv2 = cHi64[p + 2], hdr3 = cHi64[p + 3];
                s0 += uint32_t(GetBitCount<1>(l0)) + uint32_t(GetBitCount<1>(halfLo));
                s1 += uint32_t(GetBitCount<1>(l1)) + uint32_t(GetBitCount<1>(halfHi));
                s2 += uint32_t(GetBitCount<1>(l2)) + uint32_t(GetBitCount<1>(hv2));
                s3 += uint32_t(GetBitCount<1>(l3)) + uint32_t(GetBitCount<1>(hdr3));
            }
            for (; p < 32U; ++p) {
                s0 += uint32_t(GetBitCount<1>(cLo64[p])) + uint32_t(GetBitCount<1>(cHi64[p]));
            }
            after = (s0 + s1) + (s2 + s3);
        }
        const uint32_t total = offset + out + after;

        // Stage 5: Direct barrier-free MTE3 writeback of padding and real outputs!
        GlobalTensor<int64_t> gi;
        GlobalTensor<float> gv;
        gi.SetGlobalBuffer((__gm__ int64_t*)ic, u * 2);
        gv.SetGlobalBuffer((__gm__ float*)vc, u);

        const uint32_t begin = total + first * 64;
        const uint32_t n = begin < u ? (u - begin < lanes ? u - begin : lanes) : 0;

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (n) {
            DataCopyPad(gi[begin], Ub<int64_t>(OFF_PADIDX, lanes), DataCopyExtParams{1, n * 8, 0, 0, 0});
            DataCopyPad(gi[u + begin], Ub<int64_t>(OFF_PADIDX, lanes), DataCopyExtParams{1, n * 8, 0, 0, 0});
            DataCopyPad(gv[begin], Ub<float>(OFF_PADVAL, lanes), DataCopyExtParams{1, n * 4, 0, 0, 0});
        }
        if (out) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyPad(gi[offset], Ub<int64_t>(OFF_ROWOUT, lanes), DataCopyExtParams{1, out * 8, 0, 0, 0});
            DataCopyPad(gi[u + offset], Ub<int64_t>(OFF_COLOUT, lanes), DataCopyExtParams{1, out * 8, 0, 0, 0});
            DataCopyPad(gv[offset], Ub<float>(OFF_COMPACT, lanes), DataCopyExtParams{1, out * 4, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
public:
    __aicore__ __attribute__((noinline)) void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){
        (void)ws; (void)t;
        RunAivOnly<4>(ia, va, ib, vb, ic, vc);
    }
};

// Sorted B stays in original COO order; row-owner accumulation and hardware barriers.
class SpspmmResidentSparseIndependent {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t BVAL=8000, META=16000, CORECOUNTS=20096, ROWCOUNTS=21376;
    static constexpr uint32_t TMP_COL=23424, TMP_VAL=1072000;
    __aicore__ inline void BuildBRows(GM_ADDR ib,GM_ADDR ws) {
        const uint32_t first=GetBlockIdx()*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,meta;pipe.InitBuffer(raw,16000);pipe.InitBuffer(meta,128);
        auto ri=raw.Get<int64_t>();GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);
        DataCopyPad(ri,gi,DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        auto ready=pipe.FetchEventID(HardEvent::MTE2_S);SetFlag<HardEvent::MTE2_S>(ready);WaitFlag<HardEvent::MTE2_S>(ready);
        auto rows=(__ubuf__ int32_t*)ri.GetPhyAddr();auto mp=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        uint32_t lo=0,hi=entriesB;while(lo<hi){uint32_t mid=(lo+hi)/2;if(uint32_t(rows[mid*2])<first)lo=mid+1;else hi=mid;}
        uint32_t bp=lo;
        for(uint32_t r=0;r<13;++r){uint32_t begin=bp;while(bp<entriesB && uint32_t(rows[bp*2])==first+r)++bp;mp[r]=int32_t(begin);mp[16+r]=int32_t(bp-begin);}
        uint32_t owned=first<innerRows?((innerRows-first<13)?innerRows-first:13):0;
        GlobalTensor<int32_t> gm;gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);PipeBarrier<PIPE_ALL>();
        if(owned){DataCopyPad(gm[first],meta.Get<int32_t>(),DataCopyExtParams{1,owned*4,0,0,0});DataCopyPad(gm[512+first],meta.Get<int32_t>()[16],DataCopyExtParams{1,owned*4,0,0,0});}
        SyncAll();
    }
    __aicore__ inline void Rows(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws) {
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> raw,idx,val,links,heads,bcol,bval,meta,sums,mask,outcol,outval,counts,col64,row64;
        pipe.InitBuffer(raw,16384);pipe.InitBuffer(idx,64000);pipe.InitBuffer(val,32000);pipe.InitBuffer(links,32000);pipe.InitBuffer(heads,64);
        pipe.InitBuffer(bcol,8000);pipe.InitBuffer(bval,8000);pipe.InitBuffer(meta,4096);pipe.InitBuffer(sums,2048);pipe.InitBuffer(mask,64);
        pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,2048);pipe.InitBuffer(col64,4096);pipe.InitBuffer(row64,4096);
        auto ri=raw.Get<int64_t>();auto ix=idx.Get<int32_t>();auto vv=val.Get<float>();
        GlobalTensor<int64_t> gi;gi.SetGlobalBuffer((__gm__ int64_t*)ia,entriesA*2);GlobalTensor<float> gv;gv.SetGlobalBuffer((__gm__ float*)va,entriesA);
        uint32_t low=0,high=entriesA;
        while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first)low=mid+1;else high=mid;}
        uint32_t ownedBegin=low;high=entriesA;
        while(low<high){uint32_t mid=low+(high-low)/2;if(uint32_t(gi.GetValue(mid))<first+13)low=mid+1;else high=mid;}
        uint32_t aCount=low-ownedBegin;
        for(uint32_t pos=0;pos<aCount;pos+=2048){uint32_t n=aCount-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[ownedBegin+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        for(uint32_t pos=0;pos<aCount;pos+=2048){uint32_t n=aCount-pos;if(n>2048)n=2048;
            DataCopyPad(ri,gi[entriesA+ownedBegin+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(ix[8000+pos],ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        if(aCount)DataCopyPad(vv,gv[ownedBegin],DataCopyExtParams{1,aCount*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();
        GlobalTensor<int32_t> gbm,gcounts,gtc;GlobalTensor<float> gbv,gtv;GlobalTensor<int64_t> originalB;
        originalB.SetGlobalBuffer((__gm__ int64_t*)ib,entriesB*2);gbv.SetGlobalBuffer((__gm__ float*)vb,entriesB);gbm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),1024);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);
        DataCopyPad(ri,originalB[entriesB],DataCopyExtParams{1,entriesB*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
        DataCopyPad(bval.Get<float>(),gbv,DataCopyExtParams{1,entriesB*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});DataCopy(meta.Get<int32_t>(),gbm,1024);PipeBarrier<PIPE_ALL>();
        Cast(bcol.Get<int32_t>(),ri,RoundMode::CAST_NONE,entriesB);
        Duplicate(counts.Get<int32_t>(),int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)vv.GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();auto next=(__ubuf__ int32_t*)links.Get<int32_t>().GetPhyAddr();
        auto bc=(__ubuf__ int32_t*)bcol.Get<int32_t>().GetPhyAddr();auto bv=(__ubuf__ float*)bval.Get<float>().GetPhyAddr();auto bm=(__ubuf__ int32_t*)meta.Get<int32_t>().GetPhyAddr();
        auto sum=(__ubuf__ float*)sums.Get<float>().GetPhyAddr();auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto cp=(__ubuf__ int32_t*)oc.GetPhyAddr();auto op=(__ubuf__ float*)ov.GetPhyAddr();auto cnt=counts.Get<int32_t>();
        for(uint32_t r=0;r<13;++r)head[r]=-1;
        // Vector membership only; visit surviving original COO positions in reverse to preserve stable A links.
        TBuf<QuePosition::VECCALC> membership;pipe.InitBuffer(membership,2048);
        auto lo=membership.Get<uint8_t>();auto hi=lo[1024];
        // Links have not been built yet; reuse their storage for exact row conversion, then overwrite after V_S.
        auto rf=links.Get<float>();
        if(aCount){Cast(rf,ix,RoundMode::CAST_NONE,aCount);PipeBarrier<PIPE_V>();
        Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,((aCount+63)/64)*64);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,((aCount+63)/64)*64);}

        auto vs=pipe.FetchEventID(HardEvent::V_S);SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
        auto ml=(__ubuf__ uint64_t*)lo.GetPhyAddr();auto mh=(__ubuf__ uint64_t*)hi.GetPhyAddr();
        int32_t previousRow=-1,cachedHead=-1;
        for(int32_t word=int32_t((aCount+63)/64)-1;word>=0;--word){uint64_t chosen=ml[word]&mh[word];if(uint32_t(word)==aCount/64&&aCount%64)chosen&=(uint64_t(1)<<(aCount%64))-1;
            while(chosen){uint32_t bit=63-uint32_t(__builtin_clzll(chosen));chosen&=~(uint64_t(1)<<bit);uint32_t a=uint32_t(word)*64+bit;
                uint32_t row=uint32_t(ip[a])-first;
                if(int32_t(row)!=previousRow){if(previousRow>=0)head[previousRow]=cachedHead;cachedHead=head[row];previousRow=int32_t(row);}
                next[a]=cachedHead;cachedHead=int32_t(a);}}
        if(previousRow>=0)head[previousRow]=cachedHead;
        // Input conversion has finished; reuse raw scratch for column identity and expanded bit mask.
        auto identity=raw.Get<int32_t>();auto pattern=raw.Get<uint32_t>()[512];auto gp=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
        auto structuralMarks=raw.Get<float>()[1024];auto mark=(__ubuf__ float*)structuralMarks.GetPhyAddr();
        CreateVecIndex(identity,int32_t(0),512);Duplicate(pattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
        for(uint32_t rr=0;rr<13 && first+rr<logicalRows;++rr){
            const uint32_t row=first+rr;Duplicate(sums.Get<float>(),0.0f,512);Duplicate(structuralMarks,0.0f,512);PipeBarrier<PIPE_ALL>();
            for(int32_t a=head[rr];a>=0;a=next[a]){uint32_t k=uint32_t(ip[8000+a]);float value=vp[a];uint32_t end=uint32_t(bm[k]+bm[512+k]);
                uint32_t b=uint32_t(bm[k]);
                for(;b+3<end;b+=4){
                    // COO uniqueness guarantees distinct columns within each B row.
                        uint32_t j0=uint32_t(bc[b]),j1=uint32_t(bc[b+1]),j2=uint32_t(bc[b+2]),j3=uint32_t(bc[b+3]);
                        float v0=bv[b],v1=bv[b+1],v2=bv[b+2],v3=bv[b+3];
                        float s0=sum[j0],s1=sum[j1],s2=sum[j2],s3=sum[j3];
                        sum[j0]=s0+value*v0;sum[j1]=s1+value*v1;sum[j2]=s2+value*v2;sum[j3]=s3+value*v3;
                        mark[j0]=1.0f;mark[j1]=1.0f;mark[j2]=1.0f;mark[j3]=1.0f;

                }
                for(;b<end;++b){uint32_t j=uint32_t(bc[b]);float product=value*bv[b];sum[j]=sum[j]+product;mark[j]=1.0f;}
            }
            auto structureReady=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(structureReady);WaitFlag<HardEvent::S_V>(structureReady);
            Compares(mask.Get<uint8_t>(),structuralMarks,0.0f,CMPMODE::NE,512);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
            for(uint32_t w=0;w<8;++w)gp[w*4]=bits[w];
            auto compactReady=pipe.FetchEventID(HardEvent::S_V);SetFlag<HardEvent::S_V>(compactReady);WaitFlag<HardEvent::S_V>(compactReady);
            uint64_t kept=0;GatherMask(ov,sums.Get<float>(),pattern,false,0,GatherMaskParams{1,8,8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(oc,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
            SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);uint32_t n=uint32_t(GetGatherMaskRemainCount());
            cnt.SetValue(rr,int32_t(n));PipeBarrier<PIPE_ALL>();
            if(n){DataCopyPad(gtc[row*512],oc,DataCopyExtParams{1,n*4,0,0,0});DataCopyPad(gtv[row*512],ov,DataCopyExtParams{1,n*4,0,0,0});}PipeBarrier<PIPE_ALL>();
        }
        uint32_t owned=first<logicalRows ? ((logicalRows-first<13)?logicalRows-first:13) : 0;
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
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ __attribute__((noinline)) void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc,GM_ADDR ws,const __gm__ SpspmmTilingData &t){logicalRows=uint32_t(t.m);innerRows=uint32_t(t.k);entriesA=uint32_t(t.e1);entriesB=uint32_t(t.e2);outputCapacity=uint32_t(t.u);BuildBRows(ib,ws);Rows(ia,va,ib,vb,ic,vc,ws);}
};

// Stable grouped COO for input slices already selected in original entry order.
template<uint32_t Capacity, bool GatherOutput=false> class SpspmmStableSelectedRows {
    static constexpr uint32_t Tasks=40, RowsPerTask=13, Stride=512;
    static constexpr uint32_t Slots=Tasks*Capacity, MetaOffset=Slots*8, CountOffset=MetaOffset+4096;
    __aicore__ inline void Pack(GM_ADDR ws,uint32_t bsel,uint32_t count,uint32_t inner){
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask;
        const uint32_t owned=first<inner ? ((inner-first<RowsPerTask)?inner-first:RowsPerTask):0;
        TPipe pipe;
        TBuf<QuePosition::VECCALC> input,packed,meta;
        pipe.InitBuffer(input,12*Capacity);pipe.InitBuffer(packed,8*Capacity);pipe.InitBuffer(meta,192);
        auto ix=input.Get<int32_t>();auto iv=input.Get<float>()[2*Capacity];
        auto pc=packed.Get<int32_t>();auto pv=packed.Get<float>()[Capacity];
        TBuf<QuePosition::VECCALC> packedMasks;
        if constexpr(GatherOutput){
            pipe.InitBuffer(packedMasks,RowsPerTask*64);
            Duplicate(packedMasks.Get<uint32_t>(),uint32_t(0),RowsPerTask*16);
        }
        auto start=meta.Get<int32_t>();auto size=start[16];auto cursor=start[32];
        GlobalTensor<int32_t> source,columns,table;GlobalTensor<float> values;
        source.SetGlobalBuffer((__gm__ int32_t*)(ws+bsel+core*Capacity*12),Capacity*3);
        columns.SetGlobalBuffer((__gm__ int32_t*)ws,Slots);
        values.SetGlobalBuffer((__gm__ float*)(ws+Slots*4),Slots);
        table.SetGlobalBuffer((__gm__ int32_t*)(ws+MetaOffset),1024);
        DataCopy(ix,source,Capacity*3);Duplicate(start,int32_t(0),48);PipeBarrier<PIPE_ALL>();
        for(uint32_t b=0;b<count;++b){uint32_t row=uint32_t(ix.GetValue(b))-first;size.SetValue(row,size.GetValue(row)+1);}
        uint32_t pos=0;
        for(uint32_t r=0;r<owned;++r){start.SetValue(r,core*Capacity+pos);cursor.SetValue(r,pos);pos+=uint32_t(size.GetValue(r));}
        for(uint32_t b=0;b<count;++b){
            uint32_t row=uint32_t(ix.GetValue(b))-first, dest=uint32_t(cursor.GetValue(row));
            uint32_t col=uint32_t(ix.GetValue(Capacity+b));
            cursor.SetValue(row,dest+1);pc.SetValue(dest,col);pv.SetValue(dest,iv.GetValue(b));
            if constexpr(GatherOutput){
                auto masks=packedMasks.Get<uint64_t>();
                uint32_t word=row*8+(col>>6);
                masks.SetValue(word,masks.GetValue(word)|(uint64_t(1)<<(col&63)));
            }
        }
        PipeBarrier<PIPE_ALL>();
        if(count){
            DataCopyPad(columns[core*Capacity],pc,DataCopyExtParams{1,count*4,0,0,0});
            DataCopyPad(values[core*Capacity],pv,DataCopyExtParams{1,count*4,0,0,0});
        }
        if(owned){
            DataCopyPad(table[first],start,DataCopyExtParams{1,owned*4,0,0,0});
            DataCopyPad(table[512+first],size,DataCopyExtParams{1,owned*4,0,0,0});
        }
        if constexpr(GatherOutput){
            // This owner has consumed its selected B entries and may reuse its slot.
            DataCopy(source,packedMasks.Get<int32_t>(),RowsPerTask*16);
        }
        SyncAll();
    }
public:
    __aicore__ inline void Run(GM_ADDR ws,uint32_t asel,uint32_t bsel,uint32_t na,uint32_t nb,
                              GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t){
        Pack(ws,bsel,nb,uint32_t(t.k));
        const uint32_t core=GetBlockIdx(), first=core*RowsPerTask, outputSize=uint32_t(t.u);
        const uint32_t owned=first<t.m ? ((t.m-first<RowsPerTask)?uint32_t(t.m)-first:RowsPerTask):0;
        TPipe pipe;TBuf<QuePosition::VECCALC> input,meta,brow,acc,mask,oi,oj,ov,counts;
        pipe.InitBuffer(input,12*Capacity);pipe.InitBuffer(meta,4096);constexpr uint32_t batchSlots=GatherOutput?4096:Capacity;
        pipe.InitBuffer(brow,8*batchSlots);
        pipe.InitBuffer(acc,RowsPerTask*Stride*4);pipe.InitBuffer(mask,RowsPerTask*64);
        pipe.InitBuffer(oi,4096);pipe.InitBuffer(oj,4096);pipe.InitBuffer(ov,2048);pipe.InitBuffer(counts,Tasks*32);
        auto ix=input.Get<int32_t>();auto av=input.Get<float>()[Capacity*2];auto starts=meta.Get<int32_t>();
        auto bc=brow.Get<int32_t>();auto bv=brow.Get<float>()[batchSlots];
        auto sums=acc.Get<float>();auto bits=mask.Get<uint64_t>();auto ct=counts.Get<int32_t>();
        GlobalTensor<int32_t> source,columns,table,coreCounts;GlobalTensor<float> values;
        source.SetGlobalBuffer((__gm__ int32_t*)(ws+asel+core*Capacity*12),Capacity*3);
        columns.SetGlobalBuffer((__gm__ int32_t*)ws,Slots);values.SetGlobalBuffer((__gm__ float*)(ws+Slots*4),Slots);
        table.SetGlobalBuffer((__gm__ int32_t*)(ws+MetaOffset),1024);
        coreCounts.SetGlobalBuffer((__gm__ int32_t*)(ws+CountOffset),Tasks*8);
        TBuf<QuePosition::VECCALC> rowMasks;
        if constexpr(GatherOutput){
            pipe.InitBuffer(rowMasks,Tasks*RowsPerTask*64);
            GlobalTensor<uint16_t> sharedMasks;
            sharedMasks.SetGlobalBuffer((__gm__ uint16_t*)(ws+bsel),Tasks*Capacity*6);
            DataCopyPad(rowMasks.Get<uint16_t>(),sharedMasks,
                DataCopyExtParams{Tasks,RowsPerTask*64,Capacity*12-RowsPerTask*64,0,0},
                DataCopyPadExtParams<uint16_t>{false,0,0,0});
        }
        DataCopy(ix,source,Capacity*3);DataCopy(starts,table,1024);
        Duplicate(sums,0.0f,RowsPerTask*Stride);Duplicate(mask.Get<uint32_t>(),uint32_t(0),RowsPerTask*16);
        PipeBarrier<PIPE_ALL>();
        if constexpr(GatherOutput){
            // Queue multiple independent B-row transfers before the scalar consumer waits.
            auto maskWords=mask.Get<uint16_t>();auto bMasks=rowMasks.Get<uint16_t>();
            uint32_t firstA=0;
            while(firstA<na){
                uint32_t endA=firstA,used=0;
                while(endA<na){
                    uint32_t k=uint32_t(ix.GetValue(Capacity+endA));
                    uint32_t n=uint32_t(starts.GetValue(512+k)),padded=(n+7)&~uint32_t(7);
                    if(used+padded>batchSlots)break;
                    if(n){
                        uint32_t begin=uint32_t(starts.GetValue(k)),r=uint32_t(ix.GetValue(endA))-first;
                        DataCopyPad(bc[used],columns[begin],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
                        DataCopyPad(bv[used],values[begin],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
                        Or(maskWords[r*32],maskWords[r*32],bMasks[k*32],32);PipeBarrier<PIPE_V>();
                    }
                    used+=padded;++endA;
                }
                PipeBarrier<PIPE_ALL>();
                uint32_t offset=0;
                for(uint32_t a=firstA;a<endA;++a){
                    uint32_t r=uint32_t(ix.GetValue(a))-first,k=uint32_t(ix.GetValue(Capacity+a));
                    uint32_t n=uint32_t(starts.GetValue(512+k));
                    float value=av.GetValue(a);
                    auto rowSums=(__ubuf__ float*)sums.GetPhyAddr()+r*Stride;
                    auto col=(__ubuf__ int32_t*)bc.GetPhyAddr()+offset;
                    auto val=(__ubuf__ float*)bv.GetPhyAddr()+offset;
                    // Keep stores in entry order so repeated columns observe the preceding update.
                    #pragma clang loop unroll_count(8)
                    for(uint32_t b=0;b<n;++b){
                        uint32_t j=uint32_t(col[b]);
                        float product=value*val[b];
                        rowSums[j]=rowSums[j]+product;
                    }
                    offset+=(n+7)&~uint32_t(7);
                }
                PipeBarrier<PIPE_ALL>();firstA=endA;
            }
        }else{
        for(uint32_t a=0;a<na;++a){
            uint32_t r=uint32_t(ix.GetValue(a))-first,k=uint32_t(ix.GetValue(Capacity+a));
            uint32_t n=uint32_t(starts.GetValue(512+k));if(!n)continue;
            uint32_t begin=uint32_t(starts.GetValue(k));float value=av.GetValue(a);
            if constexpr(GatherOutput){
                auto maskWords=mask.Get<uint16_t>();
                Or(maskWords[r*32],maskWords[r*32],rowMasks.Get<uint16_t>()[k*32],32);
            }
            DataCopyPad(bc,columns[begin],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
            DataCopyPad(bv,values[begin],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});
            PipeBarrier<PIPE_ALL>();
            for(uint32_t b=0;b<n;++b){
                uint32_t col=uint32_t(bc.GetValue(b)),slot=r*Stride+col,w=slot>>6;
                float product=value*bv.GetValue(b);
                sums.SetValue(slot,sums.GetValue(slot)+product);
                if constexpr(!GatherOutput)bits.SetValue(w,bits.GetValue(w)|(uint64_t(1)<<(col&63)));
            }
        }
        }
        uint32_t count=0;
        for(uint32_t w=0;w<owned*8;++w)count+=uint32_t(GetBitCount<1>(bits.GetValue(w)));
        ct.SetValue(0,count);PipeBarrier<PIPE_ALL>();DataCopy(coreCounts[core*8],ct,8);
        SyncAll();DataCopy(ct,coreCounts,Tasks*8);PipeBarrier<PIPE_ALL>();
        // All owners have finished consuming the shared output-backed rows and counts.
        SyncAll();
        uint32_t cursor=0,total=0;
        for(uint32_t i=0;i<Tasks;++i){uint32_t n=uint32_t(ct.GetValue(i*8));if(i<core)cursor+=n;total+=n;}
        auto rows=oi.Get<int64_t>();auto cols=oj.Get<int64_t>();auto out=ov.Get<float>();
        GlobalTensor<int64_t> gi;GlobalTensor<float> gv;
        gi.SetGlobalBuffer((__gm__ int64_t*)ic,outputSize*2);gv.SetGlobalBuffer((__gm__ float*)vc,outputSize);
        if constexpr(GatherOutput){
            TBuf<QuePosition::VECCALC> compact;
            pipe.InitBuffer(compact,2*Stride*4+256);
            auto identity=compact.Get<int32_t>();
            auto selected=identity[Stride];
            auto pattern=compact.Get<uint32_t>()[2*Stride];
            auto words=(__ubuf__ uint64_t*)pattern.GetPhyAddr();
            CreateVecIndex(identity,int32_t(0),Stride);
            Duplicate(pattern,uint32_t(0),64);
            PipeBarrier<PIPE_ALL>();
            for(uint32_t r=0;r<owned;++r){
                for(uint32_t w=0;w<8;++w)words[w*4]=bits.GetValue(r*8+w);
                PipeBarrier<PIPE_ALL>();
                uint64_t kept=0;
                GatherMask(out,sums[r*Stride],pattern,false,0,GatherMaskParams{1,8,8,1},kept);
                PipeBarrier<PIPE_V>();
                GatherMask(selected,identity,pattern,false,0,GatherMaskParams{1,8,8,1},kept);
                PipeBarrier<PIPE_ALL>();
                uint32_t n=uint32_t(GetGatherMaskRemainCount());
                if(!n)continue;
                Cast(cols,selected,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
                Duplicate(selected,int32_t(first+r),n);PipeBarrier<PIPE_V>();
                Cast(rows,selected,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
                DataCopyPad(gi[cursor],rows,DataCopyExtParams{1,n*8,0,0,0});
                DataCopyPad(gi[outputSize+cursor],cols,DataCopyExtParams{1,n*8,0,0,0});
                DataCopyPad(gv[cursor],out,DataCopyExtParams{1,n*4,0,0,0});
                PipeBarrier<PIPE_ALL>();cursor+=n;
            }
        }else{
        for(uint32_t r=0;r<owned;++r){
            uint32_t n=0;
            for(uint32_t w=0;w<8;++w){
                uint64_t live=bits.GetValue(r*8+w);
                while(live){uint32_t c=w*64+uint32_t(__builtin_ctzll(live));live&=live-1;
                    rows.SetValue(n,first+r);cols.SetValue(n,c);out.SetValue(n,sums.GetValue(r*Stride+c));++n;}
            }
            if(n){PipeBarrier<PIPE_ALL>();DataCopyPad(gi[cursor],rows,DataCopyExtParams{1,n*8,0,0,0});
                DataCopyPad(gi[outputSize+cursor],cols,DataCopyExtParams{1,n*8,0,0,0});
                DataCopyPad(gv[cursor],out,DataCopyExtParams{1,n*4,0,0,0});PipeBarrier<PIPE_ALL>();cursor+=n;}
        }
        }
        Duplicate(rows.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(out,0.0f,512);PipeBarrier<PIPE_ALL>();
        const uint32_t end=total+uint32_t(uint64_t(core+1)*(outputSize-total)/Tasks);
        for(uint32_t pos=total+uint32_t(uint64_t(core)*(outputSize-total)/Tasks);pos<end;pos+=512){
            uint32_t n=(end-pos<512)?end-pos:512;
            DataCopyPad(gi[pos],rows,DataCopyExtParams{1,n*8,0,0,0});
            DataCopyPad(gi[outputSize+pos],rows,DataCopyExtParams{1,n*8,0,0,0});
            DataCopyPad(gv[pos],out,DataCopyExtParams{1,n*4,0,0,0});
        }
        PipeBarrier<PIPE_ALL>();
    }
};

// Bounded physical layout: stable orderedVector contributions with conservative runtimeprecisionfallback.
class SpspmmVectorCompactRange {
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t CAP=768, LAYERS=4, BATCH=64;
    static constexpr uint32_t DENSE=0, OCC=4096000, BBITS=5120000, META=5152768, CORECOUNTS=5154816, PACKFLAGS=5156096, NUMFLAGS=5157376, ROWCOUNTS=5158656, ASEL=5160704, BSEL=5529344, TMP_COL=5897984, TMP_VAL=6946560;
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
        gs.SetGlobalBuffer((__gm__ int32_t*)(ws+dest+core*9216),2304);gsv.SetGlobalBuffer((__gm__ float*)(ws+dest+core*9216+6144),CAP);
        auto constants=bitconstant.Get<uint32_t>();Duplicate(constants,uint32_t(0x7f800000U),2048);Duplicate(constants[2048],uint32_t(0x7fffffffU),2048);Duplicate(pat,uint32_t(0),256);PipeBarrier<PIPE_ALL>();
        for(uint32_t pos=0;pos<entries;pos+=2048){uint32_t n=entries-pos;if(n>2048)n=2048;uint32_t padded=(n+63)/64*64;
            DataCopyPad(ri,gi[pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(rr,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();Cast(rf,rr,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            Compares(lo,rf,float(int32_t(first)),CMPMODE::GE,padded);Compares(hi,rf,float(int32_t(first+13)),CMPMODE::LT,padded);PipeBarrier<PIPE_ALL>();
            // All input rows belong to a row-owner core. Unowned chunks need no
            // column/value reads here; at least one owner still classifies every
            // value in each chunk, and Prepare globally ORs the invalid flags.
            uint64_t anyOwned=0;
            for(uint32_t w=0;w<padded/64;++w){uint64_t actual=~uint64_t(0);if(w==n/64&&n%64)actual=(uint64_t(1)<<(n%64))-1;anyOwned|=ml[w]&mh[w]&actual;}
            if(!anyOwned)continue;
            DataCopyPad(ri,gi[entries+pos],DataCopyExtParams{1,n*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});DataCopyPad(cv,gv[pos],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<float>{false,0,0,0});PipeBarrier<PIPE_ALL>();Cast(cc,ri,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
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
        pipe.InitBuffer(selected,9216);pipe.InitBuffer(dense,106496);pipe.InitBuffer(occ,26624);
        pipe.InitBuffer(bitmap,832);pipe.InitBuffer(heads,64);pipe.InitBuffer(meta,64);pipe.InitBuffer(flags,1280);
        GlobalTensor<int32_t> gs,gflags,gm;GlobalTensor<float> gd,gn;GlobalTensor<uint64_t> gb;
        gs.SetGlobalBuffer((__gm__ int32_t*)(ws+BSEL+core*9216),2304);
        gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+PACKFLAGS),320);
        gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
        gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*2048);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);
        gb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4096);
        auto ix=selected.Get<int32_t>();auto dv=dense.Get<float>();auto nn=occ.Get<float>();auto bit=bitmap.Get<uint64_t>();auto layer=meta.Get<int32_t>();auto ff=flags.Get<int32_t>();
        DataCopy(ix,gs,2304);Duplicate(dv,0.0f,26624);Duplicate(nn,0.0f,6656);Duplicate(bitmap.Get<uint32_t>(),uint32_t(0),208);Duplicate(layer,int32_t(0),16);Duplicate(ff,int32_t(0),320);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)selected.Get<float>()[1536].GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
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
        pipe.InitBuffer(selected,9216);pipe.InitBuffer(heads,64);pipe.InitBuffer(batch,131072);pipe.InitBuffer(bitmap,32768);pipe.InitBuffer(meta,2048);
        pipe.InitBuffer(sums,2048);pipe.InitBuffer(absolute,2048);pipe.InitBuffer(number,2048);pipe.InitBuffer(product,2048);pipe.InitBuffer(temporary,2048);
        pipe.InitBuffer(mask,64);pipe.InitBuffer(outcol,2048);pipe.InitBuffer(outval,2048);pipe.InitBuffer(counts,64);pipe.InitBuffer(prefix,2304);pipe.InitBuffer(slotmeta,512);pipe.InitBuffer(result,128);
        GlobalTensor<int32_t> ga,gm,gcounts,gtc,gflags;GlobalTensor<float> gd,gn,gtv;GlobalTensor<uint64_t> gb;
        ga.SetGlobalBuffer((__gm__ int32_t*)(ws+ASEL+core*9216),2304);gm.SetGlobalBuffer((__gm__ int32_t*)(ws+META),512);
        gd.SetGlobalBuffer((__gm__ float*)(ws+DENSE),500*2048);gn.SetGlobalBuffer((__gm__ float*)(ws+OCC),500*512);gb.SetGlobalBuffer((__gm__ uint64_t*)(ws+BBITS),4096);
        gcounts.SetGlobalBuffer((__gm__ int32_t*)(ws+ROWCOUNTS),512);gtc.SetGlobalBuffer((__gm__ int32_t*)(ws+TMP_COL),512*512);gtv.SetGlobalBuffer((__gm__ float*)(ws+TMP_VAL),512*512);gflags.SetGlobalBuffer((__gm__ int32_t*)(ws+NUMFLAGS),320);
        auto ix=selected.Get<int32_t>();auto layers=meta.Get<int32_t>();auto cnt=counts.Get<int32_t>();
        auto data=batch.Get<float>();auto coef=slotmeta.Get<float>();auto kind=slotmeta.Get<uint32_t>()[64];
        auto sum=sums.Get<float>();auto absSum=absolute.Get<float>();auto nSum=number.Get<float>();auto prod=product.Get<float>();auto temp=temporary.Get<float>();auto res=result.Get<float>();
        auto oc=outcol.Get<int32_t>();auto ov=outval.Get<float>();auto identity=prefix.Get<int32_t>();auto gatherPattern=prefix.Get<uint32_t>()[512];
        DataCopy(ix,ga,2304);DataCopy(layers,gm,512);DataCopy(bitmap.Get<uint64_t>(),gb,4096);Duplicate(cnt,int32_t(0),16);CreateVecIndex(identity,int32_t(0),512);Duplicate(gatherPattern,uint32_t(0),64);PipeBarrier<PIPE_ALL>();
        auto ip=(__ubuf__ int32_t*)ix.GetPhyAddr();auto vp=(__ubuf__ float*)selected.Get<float>()[1536].GetPhyAddr();auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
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
            // n<=4*768. Guarddifference bound includes FMA/separate rounding and underflow.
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
        SpspmmStableSelectedRows<CAP,true> stable;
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
template<uint32_t CAP,class StableSelector,bool ParallelIndexLoads=false,bool SectorLayers=false,bool FixedLayerPitch=false>
class SpspmmVectorCompactGrouped {
    bool unitBounded;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    // Fixed-pitch packing holds its selection counts here. Output-partitioned
    // packing instead holds row bounds for the lifetime of this invocation.
    union {uint32_t selectedA; uint32_t firstOutputRow;};
    union {uint32_t selectedB; uint32_t outputRowCount;};
#else
    uint32_t selectedA,selectedB;
#endif
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    union {bool invalidSelection; bool readOutputRows;};
#else
    bool invalidSelection;
#endif
    uint32_t logicalRows,innerRows,entriesA,entriesB,outputCapacity;
    static constexpr uint32_t DENSE=0, OCC=500*512*4, CORECOUNTS=OCC+500*512*4;
    static constexpr uint32_t META=CORECOUNTS+40*32, PACKFLAGS=META+512*4;
    static constexpr uint32_t NUMFLAGS=PACKFLAGS+40*32, ROWCOUNTS=NUMFLAGS+40*32;
    static constexpr uint32_t ASEL=(ROWCOUNTS+512*4+511)/512*512;
    static constexpr uint32_t BSEL=ASEL+40*CAP*12, ScratchBytes=BSEL+40*CAP*12;
    static constexpr uint32_t ExtraMeta=ScratchBytes, ExtraValues=ExtraMeta+512*4;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((SectorLayers && !FixedLayerPitch) ? 1024 : 4)))
#endif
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

#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __aicore__ inline uint32_t FrontGroupUnusedRows() const {
        constexpr uint32_t groupRows=10*13,totalRows=4*groupRows;
        if constexpr(SectorLayers && !FixedLayerPitch)
            if (logicalRows > totalRows-groupRows && logicalRows < totalRows)
                return (totalRows-logicalRows)/2;
        return 0;
    }
    __aicore__ inline uint32_t OutputBoundary(uint32_t owner,uint32_t unused) const {
        constexpr uint32_t groupSize=10,groupRows=groupSize*13;
        if(owner>=groupSize)return owner*13-unused;
        const uint32_t width=groupRows-unused,tilt=unused<width?unused:width;
        // Distribute spare slots more densely at the beginning of the group.
        return (groupSize*width*owner-tilt*owner*(groupSize-owner)+50)/100;
    }
#endif
    __aicore__ inline uint32_t GroupSlots() const {
        uint32_t entries=entriesA>entriesB?entriesA:entriesB;
        return (((entries+159)/160+64+31)/32)*32;
    }
    __aicore__ __attribute__((noinline)) bool WriteCoordinateKeys(GM_ADDR ii,GM_ADDR vi,GM_ADDR stage,uint32_t entries,bool firstOperand=false){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        uint32_t unused=0;
        if(firstOperand){
            ICachePreLoad(5);
            if constexpr(SectorLayers && !FixedLayerPitch){
                unused=FrontGroupUnusedRows();
                const uint32_t block=GetBlockIdx();
                const uint32_t begin=OutputBoundary(block,unused),end=OutputBoundary(block+1,unused);
                readOutputRows=true;
                firstOutputRow=begin;
                outputRowCount=begin<logicalRows?(end<logicalRows?end:logicalRows)-begin:0;
            }
        }
#else
        if(firstOperand)ICachePreLoad(5);
#endif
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
        #if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){
            Cast(encoded.ReinterpretCast<float>(),row,RoundMode::CAST_NONE,n);
        }else
#endif
        {
            DataCopy(encoded,row,(n+7)/8*8);
        }PipeBarrier<PIPE_ALL>();
        And(mag.ReinterpretCast<uint16_t>(),val.ReinterpretCast<uint16_t>(),col.ReinterpretCast<uint16_t>(),2*n);PipeBarrier<PIPE_V>();
        Maxs(row,mag,int32_t(0x00800000),n);Mins(col,mag,int32_t(0x3f800000),n);PipeBarrier<PIPE_V>();
        Compare(valid,row,col,CMPMODE::EQ,((n+63)/64)*64);Compares(valid[128],mag,int32_t(0),CMPMODE::EQ,((n+63)/64)*64);PipeBarrier<PIPE_V>();
        Or(valid.ReinterpretCast<uint16_t>(),valid.ReinterpretCast<uint16_t>(),valid[128].ReinterpretCast<uint16_t>(),(n+15)/16);PipeBarrier<PIPE_ALL>();
        auto m=(__ubuf__ uint64_t*)valid.GetPhyAddr();bool ok=true;
        for(uint32_t w=0;w<(n+63)/64;++w){uint32_t left=n-w*64;uint64_t expected=left>=64?~uint64_t(0):((uint64_t(1)<<left)-1);ok&=(m[w]&expected)==expected;}
        
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(!SectorLayers || FixedLayerPitch)
#endif
        {Cast(group.ReinterpretCast<float>(),encoded,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}

#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        const uint32_t rowOrigin=unused;
        if constexpr(SectorLayers && !FixedLayerPitch)
            Adds(group.ReinterpretCast<float>(),encoded.ReinterpretCast<float>(),float(int32_t(rowOrigin*512))+0.25f,n);
        else Adds(group.ReinterpretCast<float>(),group.ReinterpretCast<float>(),float(int32_t(rowOrigin*512))+0.25f,n);
#else
        Adds(group.ReinterpretCast<float>(),group.ReinterpretCast<float>(),0.25f,n);
#endif
PipeBarrier<PIPE_V>();
        Muls(group.ReinterpretCast<float>(),group.ReinterpretCast<float>(),1.0f/(130.0f*512.0f),n);PipeBarrier<PIPE_V>();
        Cast(group,group.ReinterpretCast<float>(),RoundMode::CAST_FLOOR,n);Duplicate(pat,uint32_t(0),128);PipeBarrier<PIPE_V>();
        uint32_t slots=GroupSlots(),plane=40*slots;auto pm=(__ubuf__ uint64_t*)pat.GetPhyAddr();
        for(uint32_t g=0;g<4;++g){
            #if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){
            Duplicate(keptKey.ReinterpretCast<float>(),-1.0f,slots);
        }else
#endif
        {
            Duplicate(keptKey,int32_t(-1),slots);
        }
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        bool outputRows=false;
        if constexpr(SectorLayers && !FixedLayerPitch){
            outputRows=readOutputRows;
            readOutputRows=false;
        }
        constexpr uint32_t tile=12288;const uint32_t core=GetBlockIdx();
        const uint32_t first=(SectorLayers && !FixedLayerPitch && outputRows)?firstOutputRow:core*13;
        const uint32_t last=(SectorLayers && !FixedLayerPitch && outputRows)?first+outputRowCount:first+13;
#else
        constexpr uint32_t tile=12288;const uint32_t first=GetBlockIdx()*13;
#endif

        TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,46080*4);
        auto a=arena.Get<int32_t>();auto keys=a;auto values=a[tile];auto fk=a[2*tile].ReinterpretCast<float>();
        auto ck=fk.ReinterpretCast<int32_t>();auto cv=keys;auto row=a[3*tile];auto col=row[CAP];
        auto bits=a[38400].ReinterpretCast<uint8_t>();auto above=bits[tile/8];
        auto pat=a[39200].ReinterpretCast<uint32_t>();auto off=a[40800].ReinterpretCast<uint32_t>();auto tmp=a[42400];
        // The first two words of each 32-byte gather-mask block encode its 64 data lanes.
        CreateVecIndex(off.ReinterpretCast<int32_t>(),int32_t(0),tile/8);PipeBarrier<PIPE_V>();
        ShiftRight(tmp.ReinterpretCast<uint32_t>(),off,uint32_t(3),tile/8);PipeBarrier<PIPE_V>();
        Muls(tmp,tmp,int32_t(24),tile/8);ShiftLeft(off,off,uint32_t(2),tile/8);PipeBarrier<PIPE_V>();Sub(off.ReinterpretCast<int32_t>(),off.ReinterpretCast<int32_t>(),tmp,tile/8);PipeBarrier<PIPE_V>();
        GlobalTensor<int32_t> code,vs,out;code.SetGlobalBuffer((__gm__ int32_t*)stage);vs.SetGlobalBuffer((__gm__ int32_t*)vi);
        out.SetGlobalBuffer((__gm__ int32_t*)selected);uint32_t total=0;
        for(uint32_t start=0;start<entries;start+=tile){
            uint32_t n=entries-start<tile?entries-start:tile,words=(n+63)/64,rounded=words*64;
            int32_t invalidKey=-1;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch) invalidKey=int32_t(0xbf800000u);
#endif
            if(n!=rounded)Duplicate(keys,invalidKey,rounded);
            PipeBarrier<PIPE_ALL>();DataCopyPad(keys,code[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{true,0,uint8_t((8-(n&7))&7),invalidKey});
            DataCopyPad(values,vs[start],DataCopyExtParams{1,n*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
            PipeBarrier<PIPE_ALL>();
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){ fk=keys.ReinterpretCast<float>(); }else
#endif
        {Cast(fk,keys,RoundMode::CAST_NONE,rounded);PipeBarrier<PIPE_V>();}
            Compares(bits,fk,float(int32_t(first*512)),CMPMODE::GE,rounded);
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        Compares(above,fk,float(int32_t(last*512)),CMPMODE::LT,rounded);
#else
Compares(above,fk,float(int32_t((first+13)*512)),CMPMODE::LT,rounded);
#endif
PipeBarrier<PIPE_V>();
            And(bits.ReinterpretCast<uint16_t>(),bits.ReinterpretCast<uint16_t>(),above.ReinterpretCast<uint16_t>(),rounded/16);PipeBarrier<PIPE_V>();
            Gather(pat,bits.ReinterpretCast<uint32_t>(),off,uint32_t(0),words*8);PipeBarrier<PIPE_V>();uint64_t kept=0;
            GatherMask(ck,keys,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_V>();
            GatherMask(cv,values,pat,false,0,GatherMaskParams{1,uint16_t(words),8,1},kept);PipeBarrier<PIPE_ALL>();
            uint32_t count=uint32_t(GetGatherMaskRemainCount());if(total+count>CAP)return CAP+1;
            if(count){
                
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){
            Cast(ck,ck.ReinterpretCast<float>(),RoundMode::CAST_RINT,count);PipeBarrier<PIPE_V>();
        }
#endif
                ShiftRight(row.ReinterpretCast<uint32_t>(),ck.ReinterpretCast<uint32_t>(),uint32_t(9),count);PipeBarrier<PIPE_V>();
                ShiftLeft(col.ReinterpretCast<uint32_t>(),row.ReinterpretCast<uint32_t>(),uint32_t(9),count);PipeBarrier<PIPE_V>();
                Sub(col,ck,col,count);PipeBarrier<PIPE_ALL>();
                DataCopyExtParams copy{1,count*4,0,0,0};DataCopyPad(out[total],row,copy);DataCopyPad(out[CAP+total],col,copy);DataCopyPad(out[2*CAP+total],cv,copy);
                total+=count;PipeBarrier<PIPE_ALL>();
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
    __aicore__ __attribute__((noinline)) bool PackPrimaryIndices(GM_ADDR ws,GM_ADDR out,uint32_t na,uint32_t nb,bool valid){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        constexpr bool mergePrimary=SectorLayers && !FixedLayerPitch;
#else
        constexpr bool mergePrimary=false;
#endif

        if constexpr(SectorLayers && !FixedLayerPitch)ICachePreLoad(6);
        uint32_t core=GetBlockIdx(),first=13*core,owned=first<innerRows?(innerRows-first<13?innerRows-first:13):0;
        const uint32_t bcount=valid?nb:0,n=owned*512;
        TPipe pipe;TBuf<QuePosition::VECCALC> arena;pipe.InitBuffer(arena,43840*4);
        auto memory=arena.Get<int32_t>();auto src=memory;auto map=memory[2304];
        auto primary=memory[8960];auto counts=memory[15616].ReinterpretCast<int16_t>();auto extra=memory[18944];
        auto lookup=memory[38912];auto ord=memory[39680];auto chosen=memory[40448];auto bits=memory[41216].ReinterpretCast<uint8_t>();
        auto pattern=memory[41248].ReinterpretCast<uint32_t>();auto meta=memory[41344];auto flags=memory[41360];
        GlobalTensor<int32_t> source,pack,globalMeta,globalFlags;
        source.SetGlobalBuffer((__gm__ int32_t*)(ws+core*SelectedWords*4+PacketB));
        pack.SetGlobalBuffer((__gm__ int32_t*)out);globalMeta.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketMeta));
        globalFlags.SetGlobalBuffer((__gm__ int32_t*)(ws+PacketFlags));
        DataCopy(src,source,3*CAP);Duplicate(map,int32_t(0),13*512);if constexpr(!mergePrimary)Duplicate(extra,int32_t(0),13*1536);
        Duplicate(meta,int32_t(1),16);Duplicate(pattern,uint32_t(0),96);PipeBarrier<PIPE_ALL>();
        auto firstSector=flags[320],lastSector=flags[336];
        if constexpr(SectorLayers && !FixedLayerPitch && !mergePrimary){Duplicate(firstSector,int32_t(7),16);Duplicate(lastSector,int32_t(0),16);PipeBarrier<PIPE_ALL>();}
        bool bad=!valid;
        if(bcount){
            Adds(src,src,-int32_t(first),bcount);PipeBarrier<PIPE_V>();
            ShiftLeft(src.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(9),bcount);PipeBarrier<PIPE_V>();
            Add(src,src,src[CAP],bcount);CreateVecIndex(ord,int32_t(8),bcount);PipeBarrier<PIPE_V>();
            ShiftLeft(lookup.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);
            ShiftLeft(ord.ReinterpretCast<uint32_t>(),ord.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);PipeBarrier<PIPE_ALL>();
            auto cell=(__ubuf__ uint32_t*)src.GetPhyAddr();auto address=(__ubuf__ uint32_t*)map.GetPhyAddr();
            if constexpr(ParallelIndexLoads){
                int32_t end=int32_t(bcount);
                while(end>=8){
                    uint32_t a0=cell[end-1],a1=cell[end-2],a2=cell[end-3],a3=cell[end-4];
                    uint32_t a4=cell[end-5],a5=cell[end-6],a6=cell[end-7],a7=cell[end-8];
                    uint32_t last=uint32_t(end)*4;
                    address[a0]=last+28;address[a1]=last+24;address[a2]=last+20;address[a3]=last+16;
                    address[a4]=last+12;address[a5]=last+8;address[a6]=last+4;address[a7]=last;
                    end-=8;
                }
                for(int32_t b=end-1;b>=0;--b)address[cell[b]]=uint32_t(b+8)*4;
            }else for(int32_t b=int32_t(bcount)-1;b>=0;--b)address[cell[b]]=uint32_t(b+8)*4;
        }
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch && !mergePrimary){
            if(bcount){
                auto sourceBits=src[2*CAP];
                auto sourceValues=sourceBits.template ReinterpretCast<float>();
                Muls(sourceValues,sourceValues,32768.0f,bcount);
                PipeBarrier<PIPE_V>();
                Mins(sourceValues,sourceValues,32767.0f,bcount);
                PipeBarrier<PIPE_V>();
                Cast(sourceBits,sourceValues,RoundMode::CAST_RINT,bcount);
                PipeBarrier<PIPE_V>();
                Cast(sourceValues,sourceBits,RoundMode::CAST_NONE,bcount);
                PipeBarrier<PIPE_V>();
                Muls(sourceValues,sourceValues,1.0f/32768.0f,bcount);
                PipeBarrier<PIPE_ALL>();
            }
        }
#endif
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
                if constexpr(SectorLayers && !FixedLayerPitch && !mergePrimary){
                    int32_t q=int32_t((cell&511)>>6);
                    if(q<firstSector.GetValue(r))firstSector.SetValue(r,q);
                    if(q>lastSector.GetValue(r))lastSector.SetValue(r,q);
                }
                copies[cell]=uint16_t(count);
                if constexpr(mergePrimary){
                    if(h[r]<count)h[r]=count;
                    auto merged=(__ubuf__ float*)primary.GetPhyAddr();
                    auto numeric=(__ubuf__ float*)values;
                    merged[cell]=merged[cell]+numeric[b];
                }else{
                    other[(r*3+count-2)*512+(cell&511)]=values[b];
                    if(h[r]<count)h[r]=count;
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr(FixedLayerPitch){
            constexpr uint32_t stride=1792;
            if(owned){
                DataCopyExtParams maskCopy{uint16_t(owned),1024,0,stride*4-1024,0};
                DataCopyExtParams valueCopy{uint16_t(owned),2048,0,stride*4-2048,0};
                DataCopyPad(pack[first*stride],counts.ReinterpretCast<int32_t>(),maskCopy);
                DataCopyPad(pack[first*stride+256],primary,valueCopy);
            }
            for(uint32_t r=0;r<owned;++r){
                uint32_t height=uint32_t(meta.GetValue(r));
                if(height>3){bad=true;break;}
                meta.SetValue(r,int32_t(((first+r)<<2)|(height-1)));
                if(height>1)DataCopy(pack[(first+r)*stride+768],extra[r*1536],(height-1)*512);
            }
        }else if constexpr(SectorLayers && !FixedLayerPitch){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
            // One B cell contributes at most four structural paths after validation.
            // Adjoin 512 exact one-byte multiplicities to the 512 FP32 values.
            const uint64_t reserved=uint64_t(16)*40*GroupSlots();
            if(uint64_t(outputCapacity)*4 < reserved+uint64_t(innerRows)*640){
                bad=true;
            }else if(owned){
                auto intermediate=extra.ReinterpretCast<half>();
                auto packed=map.ReinterpretCast<uint8_t>();
                Cast(intermediate,counts,RoundMode::CAST_NONE,n);
                PipeBarrier<PIPE_V>();
                Cast(packed,intermediate,RoundMode::CAST_RINT,n);
                PipeBarrier<PIPE_ALL>();
                // Columns 508..511 are padding on this route. Their private
                // int32 word bounds every other byte of the same output row.
                auto words=packed.ReinterpretCast<int32_t>();
                for(uint32_t r=0;r<owned;++r)words.SetValue(r*128+127,meta.GetValue(r));
                PipeBarrier<PIPE_ALL>();
                DataCopy(pack[first*640],primary,DataCopyParams{uint16_t(owned),64,0,16});
                DataCopy(pack[first*640+512],packed.ReinterpretCast<int32_t>(),DataCopyParams{uint16_t(owned),16,0,64});
            }
#else
            uint32_t units=(outputCapacity*4-16*40*GroupSlots())/64,pos=uint32_t(uint64_t(first)*units/innerRows),end=uint32_t(uint64_t(first+owned)*units/innerRows);
            uint32_t groupRow=0,groupBase=pos,groupLength=0;
            for(uint32_t r=0;r<=owned;++r){
                uint32_t h=1,start=0,span=0,repeats=8,length=0;
                if(r<owned){
                    h=uint32_t(meta.GetValue(r));
                    if(h>1){
                        start=uint32_t(firstSector.GetValue(r));
                        span=uint32_t(lastSector.GetValue(r))-start+1;
                    }
                    repeats=8+(h-1)*span;
                    length=4+repeats;
                }
                if(length!=groupLength){
                    if(r>groupRow){
                        const uint16_t rows=uint16_t(r-groupRow);
                        auto countSource=counts[groupRow*512].ReinterpretCast<int32_t>();
                        auto valueSource=primary[groupRow*512];
                        const uint32_t base=groupBase*64;
                        if(rows==1){
                            DataCopy(pack[base],countSource,256);
                            DataCopy(pack[base+256],valueSource,512);
                        }else{
                            DataCopy(pack[base],countSource,DataCopyParams{rows,32,0,uint16_t(groupLength*8-32)});
                            DataCopy(pack[base+256],valueSource,DataCopyParams{rows,64,0,uint16_t(groupLength*8-64)});
                        }
                    }
                    groupRow=r;groupBase=pos;groupLength=length;
                }
                if(r==owned)break;
                if(pos+4+repeats>end){bad=true;break;}
                meta.SetValue(r,(pos<<13)|(repeats<<7)|(start<<4)|span);

                for(uint32_t l=1;l<h;++l)DataCopy(pack[(pos+12+(l-1)*span)*64],extra[r*1536+(l-1)*512+start*64],span*64);
                pos+=4+repeats;
            }
#endif
        }else{
        uint32_t lines=(outputCapacity*4-16*40*GroupSlots())/256,pos=uint32_t(uint64_t(first)*lines/innerRows),limit=uint32_t(uint64_t(first+owned)*lines/innerRows);
        for(uint32_t r=0;r<owned;++r){
            uint32_t h=uint32_t(meta.GetValue(r)),len=1+2*h;if(pos+len>limit){bad=true;break;}
            meta.SetValue(r,(pos<<3)|h);
            DataCopy(pack[pos*256],counts[r*512].ReinterpretCast<int32_t>(),256);
            DataCopy(pack[pos*256+256],primary[r*512],512);
            if(h>1)DataCopy(pack[pos*256+768],extra[r*1536],(h-1)*512);pos+=len;
        }
        }
        if constexpr(FixedLayerPitch){
            // An owner that fails validation still participates in the prefix. Use
            // an in-bounds, single-layer descriptor during speculative accumulation.
            selectedA=na;selectedB=nb;invalidSelection=bad;
            if(bad){PipeBarrier<PIPE_ALL>();Duplicate(meta,int32_t(first<<2),16);}
        }
        PipeBarrier<PIPE_ALL>();if constexpr(!mergePrimary)if(owned)DataCopyPad(globalMeta[first],meta,DataCopyExtParams{1,owned*4,0,0,0});
        if constexpr(FixedLayerPitch){CrossCoreSetFlag<0,PIPE_MTE3>(5);return true;}
        flags.SetValue(0,bad?1:0);flags.SetValue(1,na);flags.SetValue(2,nb);PipeBarrier<PIPE_ALL>();
        DataCopy(globalFlags[core*8],flags,8);SyncAll();DataCopy(flags,globalFlags,320);PipeBarrier<PIPE_ALL>();
        uint32_t ca=0,cb=0;for(uint32_t c=0;c<40;++c){bad|=flags.GetValue(c*8)!=0;ca+=flags.GetValue(c*8+1);cb+=flags.GetValue(c*8+2);}
        bad|=ca!=entriesA || cb!=entriesB;if(bad)SyncAll();return !bad;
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((SectorLayers && !FixedLayerPitch && !Layered && !CountGuard) ? 32 : 4)))
#endif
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){
        auto slot=(__ubuf__ float*)data.GetPhyAddr();
        auto source=(__gm__ float*)packets.GetPhyAddr();
        auto next=descriptor+start;
        for(uint32_t x=0;x<n;++x){
            uint64_t entry=*next++;
            copy_gm_to_ubuf((__ubuf__ void*)slot,(__gm__ void*)(source+entry),0,1,80,0,0);
            slot+=640;
        }
            return;
        }
#endif
        for(uint32_t x=0;x<n;++x){
            uint32_t entry=descriptor[start+x];
            if constexpr(FixedLayerPitch)DataCopy(data[x*2304],packets[(entry>>2)*1792],768+(entry&3)*512);
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
            else if constexpr(SectorLayers)DataCopy(data[x*640],packets[entry],640);
#else
            else if constexpr(SectorLayers)DataCopy(data[x*2304],packets[(entry>>13)*64],(4+((entry>>7)&63))*64);
#endif
            else DataCopy(data[x*2304],packets[(entry>>3)*256],256+(entry&7)*512);
        }
    }
    __aicore__ inline void SumSequential(LocalTensor<float> data,LocalTensor<float> sum,LocalTensor<float> counts,
            __ubuf__ uint32_t *descriptor,__ubuf__ float *scale,int32_t start,uint32_t n){
        for(uint32_t x=0;x<n;++x){
            uint32_t h=descriptor[start+x]&7;
            auto values=data[x*2304+256];
            Muls<float,false>(values,values,float(scale[start+x]),uint64_t(64),uint8_t(SectorLayers?((descriptor[start+x]>>7)&63):h*8),UnaryRepeatParams{1,1,8,8});
        }
        PipeBarrier<PIPE_V>();
        auto pairs=counts.ReinterpretCast<int32_t>();
        for(uint32_t x=0;x<n;++x){
            uint32_t h=descriptor[start+x]&7;auto record=data[x*2304];
            Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
            Add<float,false>(sum,sum,record[256],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            if constexpr(SectorLayers){
                uint32_t e=descriptor[start+x],span=e&15,off=((e>>4)&7)*64,reps=(e>>7)&63;
                if(span){
                    auto acc=sum[off];
                    Add<float,false>(acc,acc,record[768],uint64_t(64),uint8_t(span),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
                    if(reps>8+span){Add<float,false>(acc,acc,record[768+span*64],uint64_t(64),uint8_t(span),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
                    if(reps>8+2*span){Add<float,false>(acc,acc,record[768+2*span*64],uint64_t(64),uint8_t(span),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
                }
            }else{
            if(h>=2){Add<float,false>(sum,sum,record[768],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
            if(h>=3){Add<float,false>(sum,sum,record[1280],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
            if(h==4){Add<float,false>(sum,sum,record[1792],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
            }
        }
    }
    __aicore__ inline void AccumulateOwnedRows(LocalTensor<float> data,LocalTensor<float> sums,LocalTensor<int32_t> counts,__ubuf__ uint32_t *locations,
            __ubuf__ uint32_t *descriptor,__ubuf__ float *scale,int32_t start,uint32_t n){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch){
            auto record=(__ubuf__ float*)data.GetPhyAddr();
            auto values=(__ubuf__ float*)sums.GetPhyAddr();
            auto structure=(__ubuf__ int32_t*)counts.GetPhyAddr();
            auto nextRow=locations+start;auto nextValue=scale+start;
            for(uint32_t x=0;x<n;++x){
                uint64_t row=*nextRow++;
                auto count=structure+(row/4);auto sum=values+row;
                vaxpy(sum,record,float(*nextValue++),8,1,1,8,8);
                vadd(count,count,(__ubuf__ int32_t*)(record+512),2,1,1,1,8,8,8);
                record+=640;PipeBarrier<PIPE_V>();
            }
        }else
#endif
        {
        for(uint32_t x=0;x<n;++x){
            const float coefficient=scale[start+x];uint32_t entry=locations[start+x],h=SectorLayers?0:(descriptor[start+x]&7);auto record=data[x*2304];
            uint32_t row=FixedLayerPitch?((entry>>2)<<9):SectorLayers?((entry>>13)<<9):entry;
            auto pairs=counts[row/2];auto sum=sums[row];
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
            if constexpr(SectorLayers && !FixedLayerPitch){
            Axpy<float,float,false>(sum,record[256],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});
            Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
            }else
#endif
            {
            Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
            Axpy<float,float,false>(sum,record[256],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});
            }
            PipeBarrier<PIPE_V>();
            if constexpr(FixedLayerPitch){
                if(entry&3){
                    Axpy<float,float,false>(sum,record[768],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
                    if((entry&3)>1){Axpy<float,float,false>(sum,record[1280],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
                }
            }else if constexpr(SectorLayers){
                uint32_t e=entry,span=e&15,off=((e>>4)&7)*64,reps=(e>>7)&63;
                if(span){
                    auto acc=sum[off];
                    Axpy<float,float,false>(acc,record[768],coefficient,uint64_t(64),uint8_t(span),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
                    if(reps>8+span){Axpy<float,float,false>(acc,record[768+span*64],coefficient,uint64_t(64),uint8_t(span),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
                    if(reps>8+2*span){Axpy<float,float,false>(acc,record[768+2*span*64],coefficient,uint64_t(64),uint8_t(span),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
                }
            }else{
            if(h>=2){Axpy<float,float,false>(sum,record[768],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
            if(h>=3){Axpy<float,float,false>(sum,record[1280],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
            if(h==4){Axpy<float,float,false>(sum,record[1792],coefficient,uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
            }
        }
    
        }
    }
    __aicore__ __attribute__((noinline)) bool PacketRows(GM_ADDR ic,GM_ADDR vc,uint32_t acount){
        ICachePreLoad(4);
        
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        const uint32_t core=GetBlockIdx();
        const uint32_t first=SectorLayers && !FixedLayerPitch?firstOutputRow:core*13;
#else
const uint32_t core=GetBlockIdx(),first=core*13;
#endif

        TPipe pipe;TBuf<QuePosition::VECCALC> selected,meta,links,heads,batch,sums,number,output,counts,result,stage,idx,pattern,mask;
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        constexpr bool singlePrimary=SectorLayers && !FixedLayerPitch;
#else
        constexpr bool singlePrimary=false;
#endif
        constexpr int32_t packetsPerHalf=singlePrimary?18:6;
        constexpr uint32_t slots=singlePrimary?36:(CAP<=768?12:8),prefix=CAP<=768?256:512,packetStride=(singlePrimary?512:4*512)+prefix;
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
        auto stageCols=stage.Get<int32_t>();auto stageValues=stage.Get<float>()[13*512];
        DataCopy(sx,ga,3*CAP);if constexpr(!singlePrimary)DataCopy(info,gm,512);
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(!SectorLayers || FixedLayerPitch)
#endif
        {
            Duplicate(cnt,int32_t(0),16);Duplicate(heads.Get<int32_t>(),int32_t(-1),16);
            Duplicate(gatherPattern,uint32_t(0),64);CreateVecIndex(identity,int32_t(0),512);
        }
        PipeBarrier<PIPE_ALL>();
        auto val=(__ubuf__ float*)selected.Get<float>()[2*CAP].GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
        auto code=links.Get<int32_t>();auto descriptor=(__ubuf__ uint32_t*)code.GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
        auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        // Every output row stays resident until this owner's input stream ends.
        // Interleaving independent rows preserves each coordinate's COO order.
        
// A selection leaves unused physical rows with zero structure.
        const uint32_t owned=first<logicalRows?(logicalRows-first<13?logicalRows-first:13):0;

        auto locations=(__ubuf__ uint32_t*)sx[CAP].GetPhyAddr();
        if(acount){
            if constexpr(singlePrimary){
                Muls(code,sx[CAP],int32_t(640),acount);PipeBarrier<PIPE_V>();
                Adds(sx[CAP],sx,-int32_t(first),acount);PipeBarrier<PIPE_V>();
                ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(9),acount);
            }else{
            auto addresses=data.ReinterpretCast<uint32_t>();
            ShiftLeft(addresses,sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),acount);PipeBarrier<PIPE_V>();
            Gather(code,info,addresses,uint32_t(0),acount);
            Adds(sx[CAP],sx,-int32_t(first),acount);PipeBarrier<PIPE_V>();
            if constexpr(FixedLayerPitch){
                ShiftLeft(addresses,code.ReinterpretCast<uint32_t>(),uint32_t(30),acount);
                ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),acount);PipeBarrier<PIPE_V>();
                ShiftRight(addresses,addresses,uint32_t(30),acount);PipeBarrier<PIPE_V>();
                Add(sx[CAP],sx[CAP],addresses.ReinterpretCast<int32_t>(),acount);
            }else if constexpr(SectorLayers){
                // All numerical fields and the output row fit in one local word.
                ShiftLeft(addresses,code.ReinterpretCast<uint32_t>(),uint32_t(19),acount);
                ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(13),acount);PipeBarrier<PIPE_V>();
                ShiftRight(addresses,addresses,uint32_t(19),acount);PipeBarrier<PIPE_V>();
                Add(sx[CAP],sx[CAP],addresses.ReinterpretCast<int32_t>(),acount);
            }else ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(9),acount);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if(owned){Duplicate(stageCols,int32_t(0),owned*256);Duplicate(stageValues,0.0f,owned*512);}
        PipeBarrier<PIPE_ALL>();
        auto firstReady=pipe.AllocEventID<HardEvent::MTE2_V>();auto secondReady=pipe.AllocEventID<HardEvent::MTE2_V>();
        auto firstFree=pipe.AllocEventID<HardEvent::V_MTE2>();auto secondFree=pipe.AllocEventID<HardEvent::V_MTE2>();
        bool unsafe=false;int32_t a=0,endA=int32_t(acount);uint32_t half=0;
        SetMaskNorm();SetVectorMask<float>(64);
                if(a<endA){
                    int32_t prev=a;uint32_t pn=endA-a>packetsPerHalf?packetsPerHalf:uint32_t(endA-a);
                    LoadSequential(data,packets,descriptor,prev,pn);
                    SetFlag<HardEvent::MTE2_V>(firstReady);a+=pn;
                    bool mustWait=false;
                    while(a<endA){
                        uint32_t next=half^1,n=endA-a>packetsPerHalf?packetsPerHalf:uint32_t(endA-a);
                        if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
                        LoadSequential(data[next*packetsPerHalf*packetStride],packets,descriptor,a,n);
                        SetFlag<HardEvent::MTE2_V>(next?secondReady:firstReady);
                        WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                        AccumulateOwnedRows(data[half*packetsPerHalf*packetStride],stageValues,stageCols,locations,descriptor,val,prev,pn);
                        SetFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);
                        mustWait=true;prev=a;pn=n;a+=n;half=next;
                    }
                    WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                    AccumulateOwnedRows(data[half*packetsPerHalf*packetStride],stageValues,stageCols,locations,descriptor,val,prev,pn);
                    if(mustWait)WaitFlag<HardEvent::V_MTE2>(half?firstFree:secondFree);
                }
        ResetMask();PipeBarrier<PIPE_ALL>();
        pipe.ReleaseEventID<HardEvent::MTE2_V>(firstReady);pipe.ReleaseEventID<HardEvent::MTE2_V>(secondReady);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(firstFree);pipe.ReleaseEventID<HardEvent::V_MTE2>(secondFree);
        constexpr uint32_t extent=13*512;
        const uint32_t elements=owned*512;
        auto keptKeys=data.ReinterpretCast<int32_t>();auto keptValues=data[extent];
        auto compactBits=data[2*extent].ReinterpretCast<uint8_t>();
        auto patternWords=data[2*extent+256].ReinterpretCast<uint32_t>();
        auto offsetsWords=patternWords[extent/8];auto indices=offsetsWords[extent/8].ReinterpretCast<int32_t>();
        uint32_t local=0;
        if(elements){
            if constexpr(singlePrimary){
                // With an accepted upper bound no byte carry is possible.
                // The bound itself is a full 32-bit lane and cannot receive
                // a carry from another word. Clear it before structural output.
                for(uint32_t r=0;r<owned;++r){
                    uint32_t slot=r*128+127;
                    unsafe|=uint32_t(stageCols.GetValue(slot))>255;
                    stageCols.SetValue(slot,0);
                }
                PipeBarrier<PIPE_ALL>();
                auto exact=data.ReinterpretCast<::half>();
                Cast(exact,stageCols.ReinterpretCast<uint8_t>(),RoundMode::CAST_NONE,elements);PipeBarrier<PIPE_V>();
                ReduceMax(result.Get<::half>(),exact,data[2*extent+4096].ReinterpretCast<::half>(),elements);
                Compares(compactBits,exact,::half(0),CMPMODE::GT,elements);
            }else{
                auto countsFloat=data;Cast(countsFloat,stageCols.ReinterpretCast<int16_t>(),RoundMode::CAST_NONE,elements);PipeBarrier<PIPE_V>();
                ReduceMax(result.Get<float>(),countsFloat,data[2*extent+4096],elements);
                Compares(compactBits,countsFloat,0.0f,CMPMODE::GT,elements);
            }
            CreateVecIndex(indices,int32_t(0),elements/8);PipeBarrier<PIPE_V>();
            ShiftRight(offsetsWords,indices.ReinterpretCast<uint32_t>(),uint32_t(3),elements/8);PipeBarrier<PIPE_V>();
            Muls(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),int32_t(-24),elements/8);
            ShiftLeft(indices.ReinterpretCast<uint32_t>(),indices.ReinterpretCast<uint32_t>(),uint32_t(2),elements/8);PipeBarrier<PIPE_V>();
            Add(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),indices,elements/8);PipeBarrier<PIPE_V>();
            Gather(patternWords,compactBits.ReinterpretCast<uint32_t>(),offsetsWords,uint32_t(0),elements/8);
            CreateVecIndex(stageCols,int32_t(0),elements);PipeBarrier<PIPE_V>();
            uint64_t used=0;
            GatherMask(keptValues,stageValues,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_V>();
            GatherMask(keptKeys,stageCols,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_ALL>();
            local=uint32_t(GetGatherMaskRemainCount());
            if constexpr(singlePrimary)unsafe|=!(float(result.Get<::half>().GetValue(0))<=24.0f);
            else unsafe=!(result.Get<float>().GetValue(0)<=24.0f);
        }
        auto ff=result.Get<int32_t>();
        if constexpr(FixedLayerPitch){unsafe|=invalidSelection;ff.SetValue(2,selectedA);ff.SetValue(3,selectedB);}
        ff.SetValue(0,unsafe?1:0);ff.SetValue(1,int32_t(local));PipeBarrier<PIPE_ALL>();
        DataCopy(gflags[core*8],ff,8);SyncAll();
        auto flags=data[2*extent].ReinterpretCast<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();
        if constexpr(FixedLayerPitch)CrossCoreSetFlag<0,PIPE_MTE2>(6);
        uint32_t total=0,offset=0;bool bad=false;
        uint32_t ca=0,cb=0;
        for(uint32_t c=0;c<40;++c){
            if constexpr(FixedLayerPitch){ca+=uint32_t(flags.GetValue(c*8+2));cb+=uint32_t(flags.GetValue(c*8+3));}
            uint32_t n=uint32_t(flags.GetValue(c*8+1));
            total+=n;if(c<core)offset+=n;bad|=flags.GetValue(c*8)!=0;
        }
        if constexpr(FixedLayerPitch)bad|=ca!=entriesA || cb!=entriesB;
        if constexpr(FixedLayerPitch)CrossCoreWaitFlag<>(6);else SyncAll();
        if(bad)return false;
        GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
        auto ci=data[2*extent].ReinterpretCast<int64_t>();
        if(local){
            auto r=stageCols,c=stageValues.ReinterpretCast<int32_t>();
            ShiftRight(r.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(9),local);
            ShiftLeft(c.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(23),local);PipeBarrier<PIPE_V>();
            ShiftRight(c.ReinterpretCast<uint32_t>(),c.ReinterpretCast<uint32_t>(),uint32_t(23),local);
            Adds(r,r,int32_t(first),local);PipeBarrier<PIPE_V>();
            Cast(ci,r,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[offset],ci,DataCopyExtParams{1,local*8,0,0,0});
            DataCopyPad(gvalues[offset],keptValues,DataCopyExtParams{1,local*4,0,0,0});PipeBarrier<PIPE_ALL>();
            Cast(ci,c,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,local*8,0,0,0});PipeBarrier<PIPE_ALL>();
        }
        Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
        uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
        for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
            DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();return true;
    }
public:
    __aicore__ inline bool BeginSelectedInner(GM_ADDR ic,GM_ADDR vc,const __gm__ SpspmmTilingData &t,uint32_t nb,bool valid){
        logicalRows=t.m;innerRows=t.k;entriesA=t.e1;entriesB=t.e2;outputCapacity=t.u;
        if(uint64_t(innerRows)*1792>uint64_t(outputCapacity)*4)return false;
        return PackPrimaryIndices(vc,ic,0,nb,valid && nb<=CAP);
    }
    __aicore__ inline bool FinishSelectedLeft(GM_ADDR ic,GM_ADDR vc,uint32_t na,bool valid){
        selectedA=na;invalidSelection|=!valid || na>CAP;
        CrossCoreWaitFlag<>(5);
        return PacketRows(ic,vc,valid && na<=CAP?na:0);
    }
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        if constexpr(SectorLayers && !FixedLayerPitch)if(t.n>508)return false;
#endif
        if(t.u*4<PacketBytes)return false;
        logicalRows=t.m;innerRows=t.k;entriesA=t.e1;entriesB=t.e2;outputCapacity=t.u;
        uint32_t split=RowsInIndex();
        if constexpr(CAP<=768)if(outputCapacity*4<SpillBase || (innerRows>split && uint64_t(innerRows-split)*2048*4>outputCapacity*4-SpillBase))return false;
        StableSelector selector;uint32_t na=0,nb=0;
        if((entriesA+39)/40>CAP || (entriesB+39)/40>CAP)return false;
        // The padded gather repeats its last lane. Keep a sentinel at that lane
        // so an exact-full tile still uses the general stable selection.
        if constexpr(CAP>=1024){if((entriesA+39)/40>=1024 || (entriesB+39)/40>=1024)return false;}
        bool valid;
        if constexpr(CAP<=768){
            uint32_t slots=GroupSlots(),plane=40*slots,words=16*plane;
            if(outputCapacity*4<=words || entriesA<40 || entriesB<40)return false;
            auto flatA=ic+(outputCapacity*4-words)*4,flatB=flatA+8*plane*4;
            constexpr uint16_t readyA=4,readyB=5;
            bool aok=WriteCoordinateKeys(ia,va,flatA,entriesA,true);
            CrossCoreSetFlag<0,PIPE_MTE3>(readyA);
            bool bok=WriteCoordinateKeys(ib,vb,flatB,entriesB);
            CrossCoreSetFlag<0,PIPE_MTE3>(readyB);
            auto local=vc+GetBlockIdx()*SelectedWords*4;
            uint32_t group=GetBlockIdx()/10,base=2*group*plane*4;
            CrossCoreWaitFlag<>(readyA);na=ReadCoordinateRange(flatA+base,flatA+base+plane*4,local,plane);
            CrossCoreWaitFlag<>(readyB);nb=ReadCoordinateRange(flatB+base,flatB+base+plane*4,local+PacketB,plane);
            valid=aok && bok && na<=CAP && nb<=CAP;
        }else valid=SelectBins(ia,va,ib,vb,ic,vc,na,nb);
        if constexpr(CAP<=768){if(!PackPrimaryIndices(vc,ic,na,nb,valid))return false;}else if(!PackPackets(vc,ic,na,nb,valid))return false;
        return PacketRows(ic,vc,na);
    }

};

// Bounded physical layout: stable orderedVector contributions with conservative runtimeprecisionfallback.
template<uint32_t CAP,class StableSelector,bool FullSourceSlice=false,bool DirectOwnership=false,bool ParallelIndexLoads=false,bool PerOwnerPrefix=false,bool DisjointPacking=false>
class WidePacketRows {
    bool unitBounded;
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
        if constexpr(DisjointPacking && CAP>=1024){
            Compares(normal,raw.Get<float>()[CAP],1.0f,CMPMODE::GT,padded);
        }else{Compares(normal,raw.Get<int32_t>()[CAP],int32_t(0x3f800000),CMPMODE::GT,padded);}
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
            if constexpr(DisjointPacking && CAP>=1024){
                auto fk=keys.ReinterpretCast<float>(),fa=adjacent.ReinterpretCast<float>();
                Cast(fk,keys,RoundMode::CAST_NONE,n);Cast(fa,adjacent,RoundMode::CAST_NONE,n-1);PipeBarrier<PIPE_V>();
                Compare(normal,fk,fa,CMPMODE::GE,padded);
            }else{Compare(normal,keys,adjacent,CMPMODE::GE,padded);}PipeBarrier<PIPE_ALL>();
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((DisjointPacking && CAP>=1024)?128:4)))
#endif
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
    __aicore__ __attribute__((noinline)) uint32_t ReadOwnedCoo(GM_ADDR ii,GM_ADDR vi,GM_ADDR selected,uint32_t entries,bool &valid){
        constexpr uint32_t tile=4096;
        const int32_t first=int32_t(GetBlockIdx()*13);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> arena;
        pipe.InitBuffer(arena,43264*4);
        auto mem=arena.Get<int32_t>();
        auto rawRows=mem.template ReinterpretCast<int64_t>();
        auto rawCols=rawRows[tile];
        auto values=mem[4*tile], rows=mem[5*tile], cols=mem[6*tile], packed=mem[7*tile];
        auto packedCols=mem[8*tile], packedValues=packedCols[CAP];
        auto bits=mem[9*tile].template ReinterpretCast<uint8_t>();
        auto high=bits[tile/8];
        auto pat=mem[9*tile+256].template ReinterpretCast<uint32_t>();
        auto bitOffsets=mem[9*tile+768].template ReinterpretCast<uint32_t>();
        auto tmp=mem[9*tile+1280];
        auto absMask=mem[9*tile+1792], magnitude=absMask[CAP], normal=magnitude[CAP];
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
            Compares(bits,rowKeys,float(first),CMPMODE::GE,rounded);Compares(high,rowKeys,float(first+13),CMPMODE::LT,rounded);PipeBarrier<PIPE_V>();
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
    template<bool CompactPacket=(CAP<=768)>
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((DisjointPacking && CAP>=1024)?512:4)))
#endif
    __aicore__ __attribute__((noinline)) bool PackPrimaryIndices(GM_ADDR ws,GM_ADDR out,uint32_t na,uint32_t nb,bool valid){
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
        constexpr bool mergePrimary=DisjointPacking && CompactPacket && CAP>=1024;
#else
        constexpr bool mergePrimary=false;
#endif

        if constexpr(DisjointPacking && CompactPacket)ICachePreLoad(6);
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
        DataCopy(src,source,3*CAP);Duplicate(map,int32_t(0),13*512);if constexpr(!mergePrimary)Duplicate(extra,int32_t(0),13*1536);
        Duplicate(meta,int32_t(1),16);Duplicate(pattern,uint32_t(0),CAP/8);PipeBarrier<PIPE_ALL>();
        bool bad=!valid;
        if(bcount){
            Adds(src,src,-int32_t(first),bcount);PipeBarrier<PIPE_V>();
            ShiftLeft(src.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(9),bcount);PipeBarrier<PIPE_V>();
            Add(src,src,src[CAP],bcount);CreateVecIndex(ord,int32_t(8),bcount);PipeBarrier<PIPE_V>();
            ShiftLeft(lookup.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);
            ShiftLeft(ord.ReinterpretCast<uint32_t>(),ord.ReinterpretCast<uint32_t>(),uint32_t(2),bcount);PipeBarrier<PIPE_ALL>();
            auto cell=(__ubuf__ uint32_t*)src.GetPhyAddr();auto address=(__ubuf__ uint32_t*)map.GetPhyAddr();
            if constexpr(ParallelIndexLoads){
                int32_t end=int32_t(bcount);
                while(end>=8){
                    uint32_t a0=cell[end-1],a1=cell[end-2],a2=cell[end-3],a3=cell[end-4];
                    uint32_t a4=cell[end-5],a5=cell[end-6],a6=cell[end-7],a7=cell[end-8];
                    uint32_t last=uint32_t(end)*4;
                    address[a0]=last+28;address[a1]=last+24;address[a2]=last+20;address[a3]=last+16;
                    address[a4]=last+12;address[a5]=last+8;address[a6]=last+4;address[a7]=last;
                    end-=8;
                }
                for(int32_t b=end-1;b>=0;--b)address[cell[b]]=uint32_t(b+8)*4;
            }else for(int32_t b=int32_t(bcount)-1;b>=0;--b)address[cell[b]]=uint32_t(b+8)*4;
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
                copies[cell]=uint16_t(count);
                if constexpr(mergePrimary){
                    // Full FP32 operands, original B-coordinate order. Structure
                    // counts retain every term, including zeros and cancellation.
                    auto merged=(__ubuf__ float*)primary.GetPhyAddr();
                    auto numeric=(__ubuf__ float*)values;
                    merged[cell]=merged[cell]+numeric[b];
                }else{
                    other[(r*3+count-2)*512+(cell&511)]=values[b];
                    if(h[r]<count)h[r]=count;
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        constexpr uint32_t prefix=CompactPacket?256:512;
        uint32_t available=outputCapacity*4;
        if constexpr(CAP<=768 || (DisjointPacking && CompactPacket))available-=16*40*GroupSlots();
        if constexpr(!CompactPacket)if(n){Cast(map.ReinterpretCast<float>(),counts,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();}
        uint32_t lines=available/prefix,pos=uint32_t(uint64_t(first)*lines/innerRows),limit=uint32_t(uint64_t(first+owned)*lines/innerRows);
        for(uint32_t r=0;r<owned;++r){
            uint32_t h=uint32_t(meta.GetValue(r)),len=1+h*(512/prefix);
            if(pos+len>limit){bad=true;break;}
            meta.SetValue(r,(pos<<3)|h);
            if constexpr(CompactPacket)DataCopy(pack[pos*prefix],counts[r*512].ReinterpretCast<int32_t>(),prefix);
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __aicore__ inline void LoadSequential(LocalTensor<float> data,GlobalTensor<float> packets,
            __ubuf__ uint32_t *descriptor,int32_t start,uint32_t n){
        for(uint32_t x=0;x<n;++x){
            uint32_t entry=descriptor[start+x];
            DataCopy(data[x*768],packets[(entry>>3)*256],768);
        }
    }
#else
    __aicore__ inline void LoadSequential(LocalTensor<float> data,GlobalTensor<float> packets,
            __ubuf__ uint32_t *descriptor,int32_t start,uint32_t n){
        for(uint32_t x=0;x<n;++x){
            uint32_t entry=descriptor[start+x];
            DataCopy(data[x*2304],packets[(entry>>3)*256],256+(entry&7)*512);
        }
    }
#endif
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
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __aicore__ inline void AccumulateOwnedRows(LocalTensor<float> data,LocalTensor<float> sums,LocalTensor<int32_t> counts,__ubuf__ uint32_t *locations,
            __ubuf__ uint32_t *descriptor,__ubuf__ float *scale,int32_t start,uint32_t n){
        for(uint32_t x=0;x<n;++x){
            auto record=data[x*768];
            uint32_t row=locations[start+x];auto sum=sums[row];auto pairs=counts[row/2];
            Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
            Axpy<float,float,false>(sum,record[256],float(scale[start+x]),uint64_t(64),uint8_t(8),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        }
    }
#else
    __aicore__ inline void AccumulateOwnedRows(LocalTensor<float> data,LocalTensor<float> sums,LocalTensor<int32_t> counts,__ubuf__ uint32_t *locations,
            __ubuf__ uint32_t *descriptor,__ubuf__ float *scale,int32_t start,uint32_t n){
        for(uint32_t x=0;x<n;++x){
            uint32_t h=descriptor[start+x]&7;
            auto values=data[x*2304+256];
            Muls<float,false>(values,values,float(scale[start+x]),uint64_t(64),uint8_t(h*8),UnaryRepeatParams{1,1,8,8});
        }
        PipeBarrier<PIPE_V>();
        for(uint32_t x=0;x<n;++x){
            uint32_t h=descriptor[start+x]&7;auto record=data[x*2304];
            uint32_t row=locations[start+x];auto sum=sums[row];auto pairs=counts[row/2];
            Add<int32_t,false>(pairs,pairs,record.ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(4),BinaryRepeatParams{1,1,1,8,8,8});
            Add<float,false>(sum,sum,record[256],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            if(h>=2){Add<float,false>(sum,sum,record[768],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
            if(h>=3){Add<float,false>(sum,sum,record[1280],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
            if(h==4){Add<float,false>(sum,sum,record[1792],uint64_t(64),uint8_t(8),BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
        }
    }
#endif
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((DisjointPacking && CAP>=1024)?128:4)))
#endif
    __aicore__ __attribute__((noinline)) bool WriteResidentRows(GM_ADDR ic,GM_ADDR vc,uint32_t acount){
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> selected,meta,links,heads,batch,sums,number,output,counts,result,stage,idx,pattern,mask;
        constexpr uint32_t slots=36,prefix=256,packetStride=512+prefix;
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
        auto stageCols=stage.Get<int32_t>();auto stageValues=stage.Get<float>()[13*512];
        DataCopy(sx,ga,3*CAP);DataCopy(info,gm,512);Duplicate(cnt,int32_t(0),16);Duplicate(heads.Get<int32_t>(),int32_t(-1),16);
        Duplicate(gatherPattern,uint32_t(0),64);CreateVecIndex(identity,int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto val=(__ubuf__ float*)selected.Get<float>()[2*CAP].GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
        auto descriptor=(__ubuf__ uint32_t*)sx.GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
        auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        // Every output row stays resident until this owner's input stream ends.
        // Interleaving independent rows preserves each coordinate's COO order.
        const uint32_t owned=first<logicalRows?(logicalRows-first<13?logicalRows-first:13):0;
        auto locations=(__ubuf__ uint32_t*)sx[CAP].GetPhyAddr();
        if(acount){
            auto addresses=data.ReinterpretCast<uint32_t>();
            ShiftLeft(addresses,sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),acount);PipeBarrier<PIPE_V>();
            Gather(data[1024].ReinterpretCast<int32_t>(),info,addresses,uint32_t(0),acount);
            Adds(sx[CAP],sx,-int32_t(first),acount);PipeBarrier<PIPE_V>();
            ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(9),acount);PipeBarrier<PIPE_ALL>();
            DataCopy(sx,data[1024].ReinterpretCast<int32_t>(),(acount+7)/8*8);
        }
        if(owned){Duplicate(stageCols,int32_t(0),owned*256);Duplicate(stageValues,0.0f,owned*512);}
        PipeBarrier<PIPE_ALL>();
        auto firstReady=pipe.AllocEventID<HardEvent::MTE2_V>();auto secondReady=pipe.AllocEventID<HardEvent::MTE2_V>();
        auto firstFree=pipe.AllocEventID<HardEvent::V_MTE2>();auto secondFree=pipe.AllocEventID<HardEvent::V_MTE2>();
        bool unsafe=false;int32_t a=0,endA=int32_t(acount);uint32_t half=0;
        SetMaskNorm();SetVectorMask<float>(64);
                if(a<endA){
                    int32_t prev=a;uint32_t pn=endA-a>18?18:uint32_t(endA-a);
                    LoadSequential(data,packets,descriptor,prev,pn);
                    SetFlag<HardEvent::MTE2_V>(firstReady);a+=pn;
                    bool mustWait=false;
                    while(a<endA){
                        uint32_t next=half^1,n=endA-a>18?18:uint32_t(endA-a);
                        if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
                        LoadSequential(data[next*18*768],packets,descriptor,a,n);
                        SetFlag<HardEvent::MTE2_V>(next?secondReady:firstReady);
                        WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                        AccumulateOwnedRows(data[half*18*768],stageValues,stageCols,locations,descriptor,val,prev,pn);
                        SetFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);
                        mustWait=true;prev=a;pn=n;a+=n;half=next;
                    }
                    WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                    AccumulateOwnedRows(data[half*18*768],stageValues,stageCols,locations,descriptor,val,prev,pn);
                    if(mustWait)WaitFlag<HardEvent::V_MTE2>(half?firstFree:secondFree);
                }
        ResetMask();PipeBarrier<PIPE_ALL>();
        pipe.ReleaseEventID<HardEvent::MTE2_V>(firstReady);pipe.ReleaseEventID<HardEvent::MTE2_V>(secondReady);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(firstFree);pipe.ReleaseEventID<HardEvent::V_MTE2>(secondFree);
        constexpr uint32_t extent=13*512;
        const uint32_t elements=owned*512;
        auto keptKeys=data.ReinterpretCast<int32_t>();auto keptValues=data[extent];
        auto compactBits=data[2*extent].ReinterpretCast<uint8_t>();
        auto patternWords=data[2*extent+256].ReinterpretCast<uint32_t>();
        auto offsetsWords=patternWords[extent/8];auto indices=offsetsWords[extent/8].ReinterpretCast<int32_t>();
        uint32_t local=0;
        if(elements){
            auto countsFloat=data;Cast(countsFloat,stageCols.ReinterpretCast<int16_t>(),RoundMode::CAST_NONE,elements);PipeBarrier<PIPE_V>();
            ReduceMax(result.Get<float>(),countsFloat,data[2*extent+4096],elements);
            Compares(compactBits,countsFloat,0.0f,CMPMODE::GT,elements);
            CreateVecIndex(indices,int32_t(0),elements/8);PipeBarrier<PIPE_V>();
            ShiftRight(offsetsWords,indices.ReinterpretCast<uint32_t>(),uint32_t(3),elements/8);PipeBarrier<PIPE_V>();
            Muls(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),int32_t(-24),elements/8);
            ShiftLeft(indices.ReinterpretCast<uint32_t>(),indices.ReinterpretCast<uint32_t>(),uint32_t(2),elements/8);PipeBarrier<PIPE_V>();
            Add(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),indices,elements/8);PipeBarrier<PIPE_V>();
            Gather(patternWords,compactBits.ReinterpretCast<uint32_t>(),offsetsWords,uint32_t(0),elements/8);
            CreateVecIndex(stageCols,int32_t(0),elements);PipeBarrier<PIPE_V>();
            uint64_t used=0;
            GatherMask(keptValues,stageValues,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_V>();
            GatherMask(keptKeys,stageCols,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_ALL>();
            local=uint32_t(GetGatherMaskRemainCount());
            unsafe=!(result.Get<float>().GetValue(0)<=24.0f);
        }
        auto ff=result.Get<int32_t>();
        ff.SetValue(0,unsafe?1:0);ff.SetValue(1,int32_t(local));PipeBarrier<PIPE_ALL>();
        DataCopy(gflags[core*8],ff,8);SyncAll();
        auto flags=data[2*extent].ReinterpretCast<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();
        uint32_t total=0,offset=0;bool bad=false;
        for(uint32_t c=0;c<40;++c){
            uint32_t n=uint32_t(flags.GetValue(c*8+1));
            total+=n;if(c<core)offset+=n;bad|=flags.GetValue(c*8)!=0;
        }
        SyncAll();if(bad)return false;
        GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
        auto ci=data[2*extent].ReinterpretCast<int64_t>();
        if(local){
            auto r=stageCols,c=stageValues.ReinterpretCast<int32_t>();
            ShiftRight(r.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(9),local);
            ShiftLeft(c.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(23),local);PipeBarrier<PIPE_V>();
            ShiftRight(c.ReinterpretCast<uint32_t>(),c.ReinterpretCast<uint32_t>(),uint32_t(23),local);
            Adds(r,r,int32_t(first),local);PipeBarrier<PIPE_V>();
            Cast(ci,r,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[offset],ci,DataCopyExtParams{1,local*8,0,0,0});
            DataCopyPad(gvalues[offset],keptValues,DataCopyExtParams{1,local*4,0,0,0});PipeBarrier<PIPE_ALL>();
            Cast(ci,c,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,local*8,0,0,0});PipeBarrier<PIPE_ALL>();
        }
        Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
        uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
        for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
            DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();return true;
    }
#else
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((DisjointPacking && CAP>=1024)?128:4)))
#endif
    __aicore__ __attribute__((noinline)) bool WriteResidentRows(GM_ADDR ic,GM_ADDR vc,uint32_t acount){
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> selected,meta,links,heads,batch,sums,number,output,counts,result,stage,idx,pattern,mask;
        constexpr uint32_t slots=12,prefix=256,packetStride=4*512+prefix;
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
        auto stageCols=stage.Get<int32_t>();auto stageValues=stage.Get<float>()[13*512];
        DataCopy(sx,ga,3*CAP);DataCopy(info,gm,512);Duplicate(cnt,int32_t(0),16);Duplicate(heads.Get<int32_t>(),int32_t(-1),16);
        Duplicate(gatherPattern,uint32_t(0),64);CreateVecIndex(identity,int32_t(0),512);PipeBarrier<PIPE_ALL>();
        auto val=(__ubuf__ float*)selected.Get<float>()[2*CAP].GetPhyAddr();
        auto head=(__ubuf__ int32_t*)heads.Get<int32_t>().GetPhyAddr();
        auto descriptor=(__ubuf__ uint32_t*)sx.GetPhyAddr();auto gp=(__ubuf__ uint64_t*)gatherPattern.GetPhyAddr();
        auto bits=(__ubuf__ uint64_t*)mask.Get<uint64_t>().GetPhyAddr();
        // Every output row stays resident until this owner's input stream ends.
        // Interleaving independent rows preserves each coordinate's COO order.
        const uint32_t owned=first<logicalRows?(logicalRows-first<13?logicalRows-first:13):0;
        auto locations=(__ubuf__ uint32_t*)sx[CAP].GetPhyAddr();
        if(acount){
            auto addresses=data.ReinterpretCast<uint32_t>();
            ShiftLeft(addresses,sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(2),acount);PipeBarrier<PIPE_V>();
            Gather(data[1024].ReinterpretCast<int32_t>(),info,addresses,uint32_t(0),acount);
            Adds(sx[CAP],sx,-int32_t(first),acount);PipeBarrier<PIPE_V>();
            ShiftLeft(sx[CAP].ReinterpretCast<uint32_t>(),sx[CAP].ReinterpretCast<uint32_t>(),uint32_t(9),acount);PipeBarrier<PIPE_ALL>();
            DataCopy(sx,data[1024].ReinterpretCast<int32_t>(),(acount+7)/8*8);
        }
        if(owned){Duplicate(stageCols,int32_t(0),owned*256);Duplicate(stageValues,0.0f,owned*512);}
        PipeBarrier<PIPE_ALL>();
        auto firstReady=pipe.AllocEventID<HardEvent::MTE2_V>();auto secondReady=pipe.AllocEventID<HardEvent::MTE2_V>();
        auto firstFree=pipe.AllocEventID<HardEvent::V_MTE2>();auto secondFree=pipe.AllocEventID<HardEvent::V_MTE2>();
        bool unsafe=false;int32_t a=0,endA=int32_t(acount);uint32_t half=0;
        SetMaskNorm();SetVectorMask<float>(64);
                if(a<endA){
                    int32_t prev=a;uint32_t pn=endA-a>6?6:uint32_t(endA-a);
                    LoadSequential(data,packets,descriptor,prev,pn);
                    SetFlag<HardEvent::MTE2_V>(firstReady);a+=pn;
                    bool mustWait=false;
                    while(a<endA){
                        uint32_t next=half^1,n=endA-a>6?6:uint32_t(endA-a);
                        if(mustWait)WaitFlag<HardEvent::V_MTE2>(next?secondFree:firstFree);
                        LoadSequential(data[next*6*2304],packets,descriptor,a,n);
                        SetFlag<HardEvent::MTE2_V>(next?secondReady:firstReady);
                        WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                        AccumulateOwnedRows(data[half*6*2304],stageValues,stageCols,locations,descriptor,val,prev,pn);
                        SetFlag<HardEvent::V_MTE2>(half?secondFree:firstFree);
                        mustWait=true;prev=a;pn=n;a+=n;half=next;
                    }
                    WaitFlag<HardEvent::MTE2_V>(half?secondReady:firstReady);
                    AccumulateOwnedRows(data[half*6*2304],stageValues,stageCols,locations,descriptor,val,prev,pn);
                    if(mustWait)WaitFlag<HardEvent::V_MTE2>(half?firstFree:secondFree);
                }
        ResetMask();PipeBarrier<PIPE_ALL>();
        pipe.ReleaseEventID<HardEvent::MTE2_V>(firstReady);pipe.ReleaseEventID<HardEvent::MTE2_V>(secondReady);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(firstFree);pipe.ReleaseEventID<HardEvent::V_MTE2>(secondFree);
        constexpr uint32_t extent=13*512;
        const uint32_t elements=owned*512;
        auto keptKeys=data.ReinterpretCast<int32_t>();auto keptValues=data[extent];
        auto compactBits=data[2*extent].ReinterpretCast<uint8_t>();
        auto patternWords=data[2*extent+256].ReinterpretCast<uint32_t>();
        auto offsetsWords=patternWords[extent/8];auto indices=offsetsWords[extent/8].ReinterpretCast<int32_t>();
        uint32_t local=0;
        if(elements){
            auto countsFloat=data;Cast(countsFloat,stageCols.ReinterpretCast<int16_t>(),RoundMode::CAST_NONE,elements);PipeBarrier<PIPE_V>();
            ReduceMax(result.Get<float>(),countsFloat,data[2*extent+4096],elements);
            Compares(compactBits,countsFloat,0.0f,CMPMODE::GT,elements);
            CreateVecIndex(indices,int32_t(0),elements/8);PipeBarrier<PIPE_V>();
            ShiftRight(offsetsWords,indices.ReinterpretCast<uint32_t>(),uint32_t(3),elements/8);PipeBarrier<PIPE_V>();
            Muls(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),int32_t(-24),elements/8);
            ShiftLeft(indices.ReinterpretCast<uint32_t>(),indices.ReinterpretCast<uint32_t>(),uint32_t(2),elements/8);PipeBarrier<PIPE_V>();
            Add(offsetsWords.ReinterpretCast<int32_t>(),offsetsWords.ReinterpretCast<int32_t>(),indices,elements/8);PipeBarrier<PIPE_V>();
            Gather(patternWords,compactBits.ReinterpretCast<uint32_t>(),offsetsWords,uint32_t(0),elements/8);
            CreateVecIndex(stageCols,int32_t(0),elements);PipeBarrier<PIPE_V>();
            uint64_t used=0;
            GatherMask(keptValues,stageValues,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_V>();
            GatherMask(keptKeys,stageCols,patternWords,false,0,GatherMaskParams{1,uint16_t(elements/64),8,1},used);PipeBarrier<PIPE_ALL>();
            local=uint32_t(GetGatherMaskRemainCount());
            unsafe=!(result.Get<float>().GetValue(0)<=24.0f);
        }
        auto ff=result.Get<int32_t>();
        ff.SetValue(0,unsafe?1:0);ff.SetValue(1,int32_t(local));PipeBarrier<PIPE_ALL>();
        DataCopy(gflags[core*8],ff,8);SyncAll();
        auto flags=data[2*extent].ReinterpretCast<int32_t>();DataCopy(flags,gflags,320);PipeBarrier<PIPE_ALL>();
        uint32_t total=0,offset=0;bool bad=false;
        for(uint32_t c=0;c<40;++c){
            uint32_t n=uint32_t(flags.GetValue(c*8+1));
            total+=n;if(c<core)offset+=n;bad|=flags.GetValue(c*8)!=0;
        }
        SyncAll();if(bad)return false;
        GlobalTensor<int64_t> gout;GlobalTensor<float> gvalues;gout.SetGlobalBuffer((__gm__ int64_t*)ic,outputCapacity*2);gvalues.SetGlobalBuffer((__gm__ float*)vc,outputCapacity);
        auto ci=data[2*extent].ReinterpretCast<int64_t>();
        if(local){
            auto r=stageCols,c=stageValues.ReinterpretCast<int32_t>();
            ShiftRight(r.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(9),local);
            ShiftLeft(c.ReinterpretCast<uint32_t>(),keptKeys.ReinterpretCast<uint32_t>(),uint32_t(23),local);PipeBarrier<PIPE_V>();
            ShiftRight(c.ReinterpretCast<uint32_t>(),c.ReinterpretCast<uint32_t>(),uint32_t(23),local);
            Adds(r,r,int32_t(first),local);PipeBarrier<PIPE_V>();
            Cast(ci,r,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[offset],ci,DataCopyExtParams{1,local*8,0,0,0});
            DataCopyPad(gvalues[offset],keptValues,DataCopyExtParams{1,local*4,0,0,0});PipeBarrier<PIPE_ALL>();
            Cast(ci,c,RoundMode::CAST_NONE,local);PipeBarrier<PIPE_ALL>();
            DataCopyPad(gout[outputCapacity+offset],ci,DataCopyExtParams{1,local*8,0,0,0});PipeBarrier<PIPE_ALL>();
        }
        Duplicate(ci.ReinterpretCast<int32_t>(),int32_t(-1),1024);Duplicate(ov,0.0f,512);PipeBarrier<PIPE_ALL>();
        uint32_t begin=total+uint32_t(uint64_t(core)*(outputCapacity-total)/40),end=total+uint32_t(uint64_t(core+1)*(outputCapacity-total)/40);
        for(uint32_t pos=begin;pos<end;pos+=512){uint32_t n=end-pos;if(n>512)n=512;
            DataCopyPad(gout[pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gout[outputCapacity+pos],ci,DataCopyExtParams{1,n*8,0,0,0});DataCopyPad(gvalues[pos],ov,DataCopyExtParams{1,n*4,0,0,0});}
        PipeBarrier<PIPE_ALL>();return true;
    }
#endif
    template<bool CompactPacket=(CAP<=768)>
#if defined(ORIG_DTYPE_VALUEA) && ORIG_DTYPE_VALUEA == DT_FLOAT
    __attribute__((aligned((DisjointPacking && CAP>=1024 && !CompactPacket)?64:4)))
#endif
    __aicore__ __attribute__((noinline)) bool PacketRows(GM_ADDR ic,GM_ADDR vc,uint32_t acount){
        const uint32_t core=GetBlockIdx(),first=core*13;
        TPipe pipe;TBuf<QuePosition::VECCALC> selected,meta,links,heads,batch,sums,number,output,counts,result,stage,idx,pattern,mask;
        constexpr uint32_t slots=CompactPacket?12:8,prefix=CompactPacket?256:512,packetStride=4*512+prefix;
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
            if constexpr(CompactPacket){
                if(a<endA){
                    int32_t prev=a;uint32_t pn=endA-a>6?6:uint32_t(endA-a);
                    LoadSequential(data,packets,descriptor,prev,pn);
                    SetFlag<HardEvent::MTE2_V>(firstReady);a+=pn;
                    bool mustWait=false;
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
            if constexpr(CompactPacket){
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
        if constexpr(CAP<=768 || PerOwnerPrefix){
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
        for(uint32_t row=first;row<first+13 && row<logicalRows;++row){uint32_t n=uint32_t(cnt.GetValue((CAP<=768 || PerOwnerPrefix)?row-first:row));if(!n)continue;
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
        if constexpr(DisjointPacking && CAP>=1024){
            if(TrySortedPackets(ia,va,ib,vb,ic,vc))return true;
        }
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
            na=ReadOwnedCoo(ia,va,local,entriesA,valid);
            nb=ReadOwnedCoo(ib,vb,local+PacketB,entriesB,valid);
            valid=valid && na<=CAP && nb<=CAP;
            if(!PackPrimaryIndices(vc,ic,na,nb,valid))return false;
            return PacketRows(ic,vc,na);
        }
        if(canGroup){
            auto flatA=ic+(outputCapacity*4-words)*4,flatB=flatA+8*plane*4;
            constexpr uint16_t readyA=4,readyB=5;
            bool aok=WriteCoordinateKeys(ia,va,flatA,entriesA);
            CrossCoreSetFlag<0,PIPE_MTE3>(readyA);
            bool bok=WriteCoordinateKeys(ib,vb,flatB,entriesB);
            CrossCoreSetFlag<0,PIPE_MTE3>(readyB);
            auto local=vc+GetBlockIdx()*SelectedWords*4;
            uint32_t group=GetBlockIdx()/10,base=2*group*plane*4;
            CrossCoreWaitFlag<>(readyA);na=ReadCoordinateRange(flatA+base,flatA+base+plane*4,local,plane);
            CrossCoreWaitFlag<>(readyB);nb=ReadCoordinateRange(flatB+base,flatB+base+plane*4,local+PacketB,plane);
            bool valid=aok && bok && na<=CAP && nb<=CAP;
            if constexpr(CAP<=768){
                if(!PackPrimaryIndices(vc,ic,na,nb,valid))return false;
                return PacketRows(ic,vc,na);
            }else{
                // Wide packets may reuse the group storage in the output index planes.
                if constexpr(!DisjointPacking){PipeBarrier<PIPE_ALL>();SyncAll();}
                if(PackPrimaryIndices<true>(vc,ic,na,nb,valid))return WriteResidentRows(ic,vc,na);
            }
        }
        if constexpr(CAP<=768)return false;
        bool valid=SelectBins(ia,va,ib,vb,ic,vc,na,nb);
        if(!PackPackets(vc,ic,na,nb,valid))return false;
        return PacketRows(ic,vc,na);
    }

private:
    __aicore__ __attribute__((noinline)) bool TrySortedPackets(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR ic,GM_ADDR vc){
        if constexpr(DisjointPacking && CAP>=1024){
            // Select already verifies strict row-major order and the row bounds of each slice.
            if(uint64_t(outputCapacity)*4>=PacketBytes && uint64_t(outputCapacity)*4>16*40*GroupSlots()){
                unitBounded=true;bool invalid=false;
                auto local=vc+GetBlockIdx()*CAP*12;
                uint32_t na=Select(ia,va,local,0,entriesA,invalid);
                uint32_t nb=Select(ib,vb,local,3*CAP*4,entriesB,invalid);
                bool valid=!invalid && unitBounded && na<=CAP && nb<=CAP;
                if(PackPrimaryIndices<true>(vc,ic,na,nb,valid) && WriteResidentRows(ic,vc,na))return true;
            }
        }
        return false;
    }

};


// Bounded physical layout: stable orderedVector contributions with conservative runtimeprecisionfallback.
#endif
