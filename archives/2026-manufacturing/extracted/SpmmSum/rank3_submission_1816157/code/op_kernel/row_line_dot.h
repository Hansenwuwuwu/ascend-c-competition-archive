#pragma once

// An eight-feature FP32 row occupies one 32-byte UB line. A single Gatherb
// fetches all eight features for a group of edges after widening the matrix.
class RowLineDot {
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR dst,
                               const SpmmSumTilingData& d) {
        constexpr uint32_t K=8;
        GlobalTensor<int64_t> row;
        GlobalTensor<int32_t> col;
        GlobalTensor<half> weight,matrix,out;
        row.SetGlobalBuffer((__gm__ int64_t*)rp); col.SetGlobalBuffer((__gm__ int32_t*)ci);
        weight.SetGlobalBuffer((__gm__ half*)val); matrix.SetGlobalBuffer((__gm__ half*)mat);
        out.SetGlobalBuffer((__gm__ half*)dst);
        const uint32_t first=Bound(row.GetValue(0),d.edges),last=Bound(row.GetValue(1),d.edges);
        const uint32_t maxBatch=d.edges<2040 ? d.edges : 2040;
        const uint32_t pad=(maxBatch+15)/16*16,tableSize=(d.columns*K+15)/16*16;
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage,cache;
        pipe.InitBuffer(storage,pad*(2*K*4+10)+64);
        pipe.InitBuffer(cache,tableSize*6);
        auto terms=storage.Get<float>(),broad=terms[pad*K];
        auto ids=broad[pad*K].ReinterpretCast<int32_t>();
        auto weights=ids[pad].ReinterpretCast<float>();
        auto native=weights[pad].ReinterpretCast<half>();
        auto sums=native[pad].ReinterpretCast<float>();
        auto result=sums[8].ReinterpretCast<half>();
        auto table=cache.Get<float>();
        auto halfTable=table[tableSize].ReinterpretCast<half>();
        Duplicate(sums,0.0f,K);
        LoadData(halfTable,matrix,d.columns*K);
        Fence<HardEvent::MTE2_V>();
        Cast(table,halfTable,RoundMode::CAST_NONE,d.columns*K);
        PipeBarrier<PIPE_V>();
        for (uint32_t base=first;base<last;base+=maxBatch) {
            const uint32_t n=last-base<maxBatch ? last-base : maxBatch;
            const uint32_t aligned=(n+7)/8*8;
            Duplicate(ids,int32_t(0),aligned);
            PipeBarrier<PIPE_ALL>();
            LoadData(ids,col[base],n); LoadData(native,weight[base],n);
            Fence<HardEvent::MTE2_V>();
            Maxs(ids,ids,int32_t(0),aligned);
            Cast(weights,native,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();
            Mins(ids,ids,int32_t(d.columns-1),aligned);
            Brcb(broad,weights,uint8_t(aligned/8),{1,8});
            PipeBarrier<PIPE_V>();
            Muls(ids,ids,int32_t(32),aligned);
            PipeBarrier<PIPE_V>();
            Gatherb(terms.ReinterpretCast<uint32_t>(),table.ReinterpretCast<uint32_t>(),
                    ids.ReinterpretCast<uint32_t>(),uint8_t(aligned/8),{1,8});
            PipeBarrier<PIPE_V>();
            Mul(terms,terms,broad,n*K);
            PipeBarrier<PIPE_V>();
            for (uint32_t live=n;live>1;) {
                const uint32_t halfCount=(live+1)/2;
                Add(terms,terms,terms[halfCount*K],(live-halfCount)*K);
                PipeBarrier<PIPE_V>();
                live=halfCount;
            }
            Add(sums,sums,terms,K);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(result,sums,RoundMode::CAST_RINT,K);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(out,result,DataCopyExtParams{1,K*2,0,0,0});
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline static uint32_t Bound(int64_t x,uint32_t e) {
        return x<0 ? 0 : (x>e ? e : uint32_t(x));
    }
};
