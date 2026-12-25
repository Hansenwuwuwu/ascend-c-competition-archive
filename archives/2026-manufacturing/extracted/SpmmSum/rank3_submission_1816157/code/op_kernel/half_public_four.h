#pragma once
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class HalfPublicFour {
    static constexpr uint32_t Cores=20,Front=20,Long=100,Short=100,Panel=104,Rows=(M+Cores-1)/Cores;
    static constexpr uint32_t Words=48*1024-128,MaxTail=2*(Rows+1),TailPad=(MaxTail+7)/8*8;
    static constexpr uint32_t Meta=Words-2*E-2*((Rows+8)/8*8);
    static constexpr uint32_t TailAt=Meta-MaxTail*K-9*TailPad;
    static_assert((Panel+Panel/4)*K+8*Panel<=Meta,"serial producer scratch precedes metadata");
    static_assert((Rows+1+Cores+1+2*Rows)*K<=TailAt,"final output and residuals are disjoint");
    uint32_t edges[Rows+1],owner[Rows+1],anchor[Rows+1],offset[Rows+2],tailCount_;
    static_assert(Front*Long+(Cores-Front)*Short==E && E==4*M && Long%4==0 && Short%4==0,"one checkpoint per output slot");
    static_assert((MaxTail+Rows+1+Cores+1+2*Rows)*K+9*TailPad<=Meta,"all local finalization operands fit");
    static_assert((Panel+Panel/4)*K+8*Panel<=Meta,"the producer tile fits");
public:
    __aicore__ inline bool Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR work) {
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ half*)value);mat_.SetGlobalBuffer((__gm__ half*)mat);
        out_.SetGlobalBuffer((__gm__ float*)work); result_.SetGlobalBuffer((__gm__ half*)out);pipe_.InitBuffer(store_,Words*4);
        const uint32_t core=GetBlockIdx(),begin=core*Rows,nrows=Rows;
        auto mem=store_.Get<float>(),weights=mem[Meta+E];
        auto cols=mem[Meta].template ReinterpretCast<int32_t>();
        auto ptr=mem[Meta+2*E].template ReinterpretCast<int64_t>();
        auto inputWeights=mem.template ReinterpretCast<half>();
        LoadData(cols,col_,E);LoadData(inputWeights,val_,E);LoadData(ptr,rp_[begin],nrows+1);
        Fence<HardEvent::MTE2_V>();
        Cast(weights,inputWeights,RoundMode::CAST_NONE,E);
        Maxs(cols,cols,int32_t(0),E);PipeBarrier<PIPE_V>();
        Mins(cols,cols,int32_t(7999),E);Fence<HardEvent::V_S>();PipeBarrier<PIPE_V>();
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        PublishCheckpoints(core,nrows,cols,weights,ptr);
        ResolveCheckpoints(begin,nrows);
        return true;
    }
private:
    __aicore__ inline uint32_t BandStart(uint32_t core) {
        return core*Long;
    }
    __aicore__ inline uint32_t BandOwner(uint32_t edge) {
        return edge/Long;
    }
    // The caller sets the full 64-lane FP32 mask before entering the scan.
    __aicore__ inline void RowScan(LocalTensor<float> data,uint32_t rows) {
        __ubuf__ float* words=(__ubuf__ float*)data.GetPhyAddr();
        for(uint32_t d=1;d<rows;d*=2) {
            const uint32_t stride=2*d*(K/8);
            if(d<=2 && stride<=255) {
                for(uint32_t j=0;j<d && d+j<rows;++j) {
                    const uint32_t n=1+(rows-1-d-j)/(2*d);
                    for(uint32_t f=0;f<K;f+=64)
                        vadd(words+(d+j)*K+f,words+(d+j)*K+f,words+(d-1)*K+f,
                             uint8_t(n),1,1,1,uint8_t(stride),uint8_t(stride),uint8_t(stride));
                }
            } else {
                for(uint32_t p=d;p<rows;p+=2*d) {
                    const uint32_t n=rows-p<d?rows-p:d;
                    for(uint32_t f=0;f<K;f+=64)
                        vadd(words+p*K+f,words+p*K+f,words+(p-1)*K+f,uint8_t(n),1,1,1,K/8,K/8,0);
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void FetchPrefixRows(LocalTensor<float> products,LocalTensor<int32_t> columns,uint32_t n) {
        // This native tile occupies the future packed-quartet area only during matrix reads.
        constexpr uint32_t batch=24;
        static_assert(Panel*K+batch*K/2<=TailAt, "half tile precedes live residual rows");
        auto raw=store_.Get<float>()[Panel*K].template ReinterpretCast<half>();
        for(uint32_t first=0;first<n;first+=batch) {
            const uint32_t count=n-first<batch ? n-first : batch;
            for(uint32_t j=0;j<count;++j) {
                const uint32_t col=uint32_t(columns.GetValue(first+j));
                DataCopy(raw[j*K],mat_[uint64_t(col)*K],K);
            }
            Fence<HardEvent::MTE2_V>();
            Cast(products[first*K],raw,RoundMode::CAST_NONE,count*K);
            Fence<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void WeightPrefixRows(LocalTensor<float> products,LocalTensor<float> weights,
                                           uint32_t count) {
        for(uint32_t start=0;start<count;start+=248) {
            const uint32_t n=count-start<248?count-start:248;
            for(uint32_t f=0;f<K;f+=64)
                Mul(products[start*K+f],products[start*K+f],weights[start*8],uint64_t(64),
                    uint8_t(n),{1,1,0,K/8,K/8,1});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IssueRemainders(uint32_t nrows,LocalTensor<int32_t> cols,LocalTensor<float> weights,LocalTensor<int64_t> ptr) {
        auto tails=store_.Get<float>()[TailAt],tailWeights=tails[MaxTail*K];
        auto query=tailWeights[TailPad].template ReinterpretCast<uint32_t>();
        auto factor=tailWeights[2*TailPad];
        auto columns=tailWeights[3*TailPad].template ReinterpretCast<int32_t>();
        auto tags=tailWeights[4*TailPad].template ReinterpretCast<uint32_t>();
        static_assert(5*TailPad<=8*TailPad,"temporary queries reuse the idle tail-broadcast area");
        for(uint32_t i=0;i<=nrows;++i) {
            const int64_t q=ptr.GetValue(i);edges[i]=q<0 ? 0 : q>E ? E : uint32_t(q);
        }
        uint32_t total=0;
        for(uint32_t i=0;i<=nrows;++i) {
            offset[i]=total;owner[i]=0;anchor[i]=M;
            const bool live=(i && edges[i-1]<edges[i]) || (i<nrows && edges[i]<edges[i+1]);
            if(!live || !edges[i])continue;
            const uint32_t e=edges[i],band=BandOwner(e-1);
            const bool backwards=(e&3U)==3;
            const uint32_t four=backwards?e+1:e&~3U;
            owner[i]=band;
            if(four>BandStart(band))anchor[i]=four/4-1;
            const uint32_t low=backwards?e:four,high=backwards?four:e;
            for(uint32_t j=low;j<high;++j) {
                tags.SetValue(total++,(j<<3)|uint32_t(backwards));
            }
        }
        offset[nrows+1]=total;
        tailCount_=total;
        if(total) {
            Fence<HardEvent::S_V>();
            ShiftRight(query,tags,uint32_t(1),total);
            auto bits=factor.template ReinterpretCast<uint32_t>();
            ShiftLeft(bits,tags,uint32_t(31),total);PipeBarrier<PIPE_V>();
            Adds(factor.template ReinterpretCast<int32_t>(),factor.template ReinterpretCast<int32_t>(),int32_t(0x3f800000),total);
            Gather(columns,cols,query,uint32_t(0),total);
            Gather(tailWeights,weights,query,uint32_t(0),total);
            PipeBarrier<PIPE_V>();Mul(tailWeights,tailWeights,factor,total);
            Fence<HardEvent::V_S>();
            FetchPrefixRows(tails,columns,total);
        }
    }
    __aicore__ inline void PublishCheckpoints(uint32_t core,uint32_t nrows,LocalTensor<int32_t> cols,
                                               LocalTensor<float> weights,LocalTensor<int64_t> ptr) {
        auto products=store_.Get<float>(),packed=products[Panel*K],broadcast=packed[(Panel/4)*K];
        const uint32_t first=BandStart(core),lead=first&7U;
        constexpr uint32_t count=Long,groups=count/4;
        static_assert(Panel>=104 && M==Rows*Cores && E==Long*Cores,"aligned weights and complete tiles");
        Brcb(broadcast,weights[first-lead],(count+lead+7)/8,{1,8});
        FetchPrefixRows(products,cols[first],count);
        SetFlag<HardEvent::MTE2_V>(6);
        WaitFlag<HardEvent::MTE2_V>(6);PipeBarrier<PIPE_V>();
        static_assert(K%64==0 && 4*(K/8)<=255 && Panel<=248,"native quartet repeat geometry");
        __ubuf__ float* rows=(__ubuf__ float*)products.GetPhyAddr();
        __ubuf__ float* scales=(__ubuf__ float*)broadcast.GetPhyAddr()+lead*8;
        __ubuf__ float* compact=(__ubuf__ float*)packed.GetPhyAddr();
        SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
        for(uint32_t f=0;f<K;f+=64)
            vmul(rows+f,rows+f,scales,uint8_t(count),1,1,0,K/8,K/8,1);
        PipeBarrier<PIPE_V>();
        for(uint32_t f=0;f<K;f+=64)
            vadd(rows+K+f,rows+K+f,rows+f,uint8_t(count/2),1,1,1,2*K/8,2*K/8,2*K/8);
        PipeBarrier<PIPE_V>();
        for(uint32_t f=0;f<K;f+=64)
            vadd(compact+f,rows+3*K+f,rows+K+f,uint8_t(groups),1,1,1,K/8,4*K/8,4*K/8);
        PipeBarrier<PIPE_V>();RowScan(packed,groups);ResetMask();
        Fence<HardEvent::V_MTE3>();
        auto halfChecks=products.template ReinterpretCast<half>();
        Cast(halfChecks,packed,RoundMode::CAST_RINT,groups*K);
        Fence<HardEvent::V_MTE3>();DataCopy(result_[(first/4)*K],halfChecks,groups*K);
        CrossCoreSetFlag<0,PIPE_MTE3>(8);
        Fence<HardEvent::MTE3_MTE2>();
        IssueRemainders(nrows,cols,weights,ptr);
    }
    __aicore__ inline void ResolveCheckpoints(uint32_t begin,uint32_t nrows) {
        auto ends=store_.Get<float>(),table=ends[(Rows+1)*K];
        auto answers=table[(Cores+1)*K],corrections=answers[Rows*K];
        auto tails=ends[TailAt],tailWeights=tails[MaxTail*K],broadcast=tailWeights[TailPad];
        constexpr uint32_t Queries=(Rows+8)/8*8;
        static_assert((Rows+1+Cores+1+Rows+Queries)*K+9*Queries+8<TailAt,
                      "packed checkpoint addresses remain below gathered tails");
        auto owners=corrections;
        static_assert(9*Queries+8<=E,"lookup fits in consumed column metadata");
        auto address=ends[Meta].template ReinterpretCast<uint32_t>();
        auto base=address[Queries*8],lane=base[Queries];
        for(uint32_t i=0;i<Queries;++i)base.SetValue(i,i<=nrows?owner[i]*K*4:0);
        Fence<HardEvent::S_V>();
        CreateVecIndex(lane.template ReinterpretCast<int32_t>(),int32_t(0),8);
        Brcb(address.template ReinterpretCast<float>(),base.template ReinterpretCast<float>(),Queries/8,{1,8});
        PipeBarrier<PIPE_V>();ShiftLeft(lane,lane,uint32_t(5),8);PipeBarrier<PIPE_V>();
        Add(address.template ReinterpretCast<int32_t>(),address.template ReinterpretCast<int32_t>(),
            lane.template ReinterpretCast<int32_t>(),uint64_t(64),uint8_t(Queries/8),{1,1,0,8,8,0});
        PipeBarrier<PIPE_V>();
        // Null endpoints share a single vector initialization before any DMA
        // can overwrite the corresponding live slots.
        Duplicate(ends,0.0f,(nrows+1)*K);
        Duplicate(table,0.0f,K);
        Fence<HardEvent::V_MTE2>();
        CrossCoreWaitFlag(8);
        constexpr uint32_t Gap=Long/4-1;
        auto rawTable=answers.template ReinterpretCast<half>();
        auto rawEnds=rawTable[(Cores+1)*K];
        // The tails above TailAt are still live. Use otherwise dead answer/correction space for native inputs.
        static_assert((Rows+1+Cores+1)*K+(Cores+1+Rows+1)*K/2<TailAt);
        Duplicate(rawEnds,half(0),Queries*K);
        Fence<HardEvent::V_MTE2>();
        DataCopy(rawTable,result_[Gap*K],DataCopyParams{Cores-1,K/16,Gap*(K/16),0});
        for(uint32_t i=0;i<=nrows;++i) {
            if(anchor[i]<M)DataCopy(rawEnds[i*K],result_[anchor[i]*K],K);
        }
        CrossCoreSetFlag<0,PIPE_MTE2>(9);Fence<HardEvent::MTE2_V>();
        Cast(table[K],rawTable,RoundMode::CAST_NONE,(Cores-1)*K);
        Cast(ends,rawEnds,RoundMode::CAST_NONE,(nrows+1)*K);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
        RowScan(table[K],Cores-1);ResetMask();
        // Eight blocks of a checkpoint per repeat, four independent feature quarters.
        for(uint32_t f=0;f<K;f+=64)
            Gatherb(owners[f].template ReinterpretCast<uint32_t>(),
                    table[f].template ReinterpretCast<uint32_t>(),address,uint8_t(nrows+1),{1,K/8});
        static_assert(K%64==0 && (Rows+1)*(K/64)<=255,"whole-row FP32 repeats");
        if(tailCount_)Brcb(broadcast,tailWeights,(tailCount_+7)/8,{1,8});
        PipeBarrier<PIPE_V>();
        __ubuf__ float* rem=(__ubuf__ float*)tails.GetPhyAddr();
        __ubuf__ float* scale=(__ubuf__ float*)broadcast.GetPhyAddr();
        __ubuf__ float* endpoint=(__ubuf__ float*)ends.GetPhyAddr();
        __ubuf__ float* carries=(__ubuf__ float*)owners.GetPhyAddr();
        __ubuf__ float* output=(__ubuf__ float*)answers.GetPhyAddr();
        SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
        if(tailCount_) {
            for(uint32_t f=0;f<K;f+=64)
                vmul(rem+f,rem+f,scale,uint8_t(tailCount_),1,1,0,K/8,K/8,1);
        }
        Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        for(uint32_t step=0;step<2;++step) {
            for(uint32_t i=0;i<=nrows;++i) {
                const uint32_t term=offset[i]+step;
                if(term<offset[i+1])
                    vadd(endpoint+i*K,endpoint+i*K,rem+term*K,K/64,1,1,1,8,8,8);
            }
            PipeBarrier<PIPE_V>();
        }
        vadd(endpoint,endpoint,carries,uint8_t((nrows+1)*(K/64)),1,1,1,8,8,8);
        PipeBarrier<PIPE_V>();
        vsub(output,endpoint+K,endpoint,uint8_t(nrows*(K/64)),1,1,1,8,8,8);
        PipeBarrier<PIPE_V>();
        for(uint32_t i=0;i<nrows;++i)
            if(edges[i]>=edges[i+1])vector_dup(output+i*K,0.0f,K/64,1,0,8,0);
        ResetMask();
        Fence<HardEvent::V_MTE3>();
        CrossCoreWaitFlag(9);
        auto converted=ends.template ReinterpretCast<half>();
        Cast(converted,answers,RoundMode::CAST_RINT,nrows*K);
        Fence<HardEvent::V_MTE3>();DataCopy(result_[uint64_t(begin)*K],converted,nrows*K);PipeBarrier<PIPE_ALL>();
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int64_t> rp_;GlobalTensor<int32_t> col_;
    GlobalTensor<half> val_,mat_,result_; GlobalTensor<float> out_;
};

