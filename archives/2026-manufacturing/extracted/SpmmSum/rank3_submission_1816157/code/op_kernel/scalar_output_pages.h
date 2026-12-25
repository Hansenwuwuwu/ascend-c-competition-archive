#pragma once

// Publish one FP32 sum per physical page into the result tensor, then copy
// the page table into each core before computing and writing any final rows.
template<uint32_t Page>
class ScalarOutputPages {
    static constexpr uint32_t Tile=1024, Rows=64, Slots=80;
    static constexpr uint32_t QueryElements=Slots*Page;
    static constexpr uint32_t Cap=QueryElements>Tile ? QueryElements : Tile;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> scratch_,tables_,dense_;
    GlobalTensor<int64_t> rp_;
    GlobalTensor<int32_t> ci_;
    GlobalTensor<half> weights_,matrix_,out_;
    GlobalTensor<float> exchange_;
    uint32_t e_,n_,pages_,pitch_;

    __aicore__ inline void Products(uint32_t count) {
        auto area=scratch_.Get<float>();
        auto ids=area.template ReinterpretCast<int32_t>();
        auto w=area[Cap],product=area[2*Cap];
        auto raw=area[3*Cap].template ReinterpretCast<half>();
        auto gathered=raw[Cap],matrix=dense_.Get<half>();
        Fence<HardEvent::MTE2_V>();
        Cast(w,raw,RoundMode::CAST_NONE,count);
        Maxs(ids,ids,int32_t(0),count);
        PipeBarrier<PIPE_V>();
        Mins(ids,ids,int32_t(n_-1),count);
        PipeBarrier<PIPE_V>();
        Muls(ids,ids,int32_t(2),count);
        PipeBarrier<PIPE_V>();
        Gather(gathered,matrix,ids.template ReinterpretCast<uint32_t>(),uint32_t(0),count);
        PipeBarrier<PIPE_V>();
        Cast(product,gathered,RoundMode::CAST_NONE,count);
        PipeBarrier<PIPE_V>();
        Mul(product,product,w,count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Publish() {
        auto area=scratch_.Get<float>(),product=area[2*Cap],pageSums=area[4*Cap];
        auto ids=area.template ReinterpretCast<int32_t>();
        auto raw=area[3*Cap].template ReinterpretCast<half>();
        const uint32_t groups=(pages_+7)/8;
        const uint32_t first=uint64_t(groups)*GetBlockIdx()/GetBlockNum()*8;
        const uint32_t limit=uint64_t(groups)*(GetBlockIdx()+1)/GetBlockNum()*8;
        const uint32_t stop=limit<pages_ ? limit : pages_;
        for (uint32_t p=first;p<stop;p+=Tile/Page) {
            const uint32_t count=stop-p<Tile/Page ? stop-p : Tile/Page;
            const uint32_t span=count*Page, edge=p*Page;
            const uint32_t live=e_-edge<span ? e_-edge : span;
            if (live<span) {
                Duplicate(ids,int32_t(0),span); Duplicate(raw,half(0.0f),span);
                PipeBarrier<PIPE_ALL>();
            }
            LoadData(ids,ci_[edge],live); LoadData(raw,weights_[edge],live);
            Products(span);
            WholeReduceSum(pageSums,product,uint64_t(Page),uint8_t(count),1,1,Page/8);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(exchange_[p],pageSums,DataCopyExtParams{1,count*4,0,0,0});
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline LocalTensor<float> PagePrefix() {
        auto before=tables_.Get<float>(),a=before[8],b=a[pitch_+8];
        auto ramp=b[pitch_].template ReinterpretCast<int32_t>();
        Duplicate(before,0.0f,8); Duplicate(a[pitch_],0.0f,8);
        LoadData(a,exchange_,pages_);
        CreateVecIndex(ramp,int32_t(0),pages_);
        PipeBarrier<PIPE_V>(); Muls(ramp,ramp,int32_t(4),pages_);
        PipeBarrier<PIPE_ALL>(); SyncAll();
        for (uint32_t step=1;step<pages_;step*=2) {
            if (step<8) {
                Gather(b,before,ramp.template ReinterpretCast<uint32_t>(),uint32_t((8-step)*4),pages_);
                PipeBarrier<PIPE_V>();
                Add(a,a,b,pages_);
            } else {
                Adds(b,a,0.0f,step);
                Add(b[step],a[step],a,pages_-step);
                auto swap=a;a=b;b=swap;
            }
            PipeBarrier<PIPE_V>();
        }
        return a;
    }

    __aicore__ inline static uint32_t Bound(int64_t x,uint32_t e) {
        return x<0 ? 0 : (x>e ? e : uint32_t(x));
    }
    __aicore__ inline void Resolve(uint32_t first,uint32_t n,LocalTensor<float> pagePrefix) {
        auto area=scratch_.Get<float>(),product=area[2*Cap],partial=area[4*Cap];
        auto ids=area.template ReinterpretCast<int32_t>();
        auto raw=area[3*Cap].template ReinterpretCast<half>();
        auto result=partial[2*Slots];
        auto packed=result[Slots].template ReinterpretCast<half>();
        auto pg=partial[3*Slots+Slots/2].template ReinterpretCast<uint32_t>();
        auto rawPos=pg[Slots].template ReinterpretCast<int64_t>();
        auto masks=rawPos[Slots].template ReinterpretCast<uint8_t>();
        const uint32_t count=n+1;
        LoadData(rawPos,rp_[first],count);
        Duplicate(ids,int32_t(0),count*Page);Duplicate(raw,half(0.0f),count*Page);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i=0;i<count;++i) {
            const uint32_t q=Bound(rawPos.GetValue(i),e_),p=q/Page,tail=q%Page;
            pg.SetValue(i,p);
            const uint64_t bits=(uint64_t(1)<<tail)-1;
            if constexpr (Page==16) masks.template ReinterpretCast<uint16_t>().SetValue(i,uint16_t(bits));
            if constexpr (Page==32) masks.template ReinterpretCast<uint32_t>().SetValue(i,uint32_t(bits));
            if constexpr (Page==64) masks.template ReinterpretCast<uint64_t>().SetValue(i,bits);
            if (tail) {
                const uint32_t edge=p*Page,available=e_-edge<Page ? e_-edge : Page;
                LoadData(ids[i*Page],ci_[edge],available);
                LoadData(raw[i*Page],weights_[edge],available);
            }
        }
        Fence<HardEvent::S_V>();
        Products(count*Page);
        Select(product,masks,product,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,count*Page);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(partial,product,uint64_t(Page),uint8_t(count),1,1,Page/8);
        Fence<HardEvent::V_S>();
        float previous=0.0f;
        uint32_t prevPos=0;
        for (uint32_t i=0;i<count;++i) {
            const uint32_t p=pg.GetValue(i),pos=Bound(rawPos.GetValue(i),e_);
            const float absolute=(p ? pagePrefix.GetValue(p-1) : 0.0f)+partial.GetValue(i);
            if (i) result.SetValue(i-1,pos>prevPos ? absolute-previous : 0.0f);
            previous=absolute;prevPos=pos;
        }
        Fence<HardEvent::S_V>();Cast(packed,result,RoundMode::CAST_RINT,n);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(out_[first],packed,DataCopyExtParams{1,n*2,0,0,0});
        PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR row,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR dst,const SpmmSumTilingData& d) {
        e_=d.edges;n_=d.columns;pages_=(e_+Page-1)/Page;pitch_=(pages_+7)/8*8;
        rp_.SetGlobalBuffer((__gm__ int64_t*)row);ci_.SetGlobalBuffer((__gm__ int32_t*)col);
        weights_.SetGlobalBuffer((__gm__ half*)val);matrix_.SetGlobalBuffer((__gm__ half*)mat);
        out_.SetGlobalBuffer((__gm__ half*)dst);exchange_.SetGlobalBuffer((__gm__ float*)dst);
        pipe_.InitBuffer(scratch_,(4*Cap+9*Slots+32)*4);
        pipe_.InitBuffer(tables_,(3*pitch_+16)*4);
        pipe_.InitBuffer(dense_,((n_+15)/16)*32);
        LoadData(dense_.Get<half>(),matrix_,n_);PipeBarrier<PIPE_ALL>();
        Publish();PipeBarrier<PIPE_ALL>();SyncAll();
        auto pagePrefix=PagePrefix();
        const uint32_t groups=(d.rows+15)/16;
        const uint32_t start=uint64_t(groups)*GetBlockIdx()/GetBlockNum()*16;
        const uint32_t end=uint64_t(groups)*(GetBlockIdx()+1)/GetBlockNum()*16;
        const uint32_t stop=end<d.rows ? end : d.rows;
        for (uint32_t i=start;i<stop;i+=Rows) Resolve(i,stop-i<Rows ? stop-i : Rows,pagePrefix);
    }
};
