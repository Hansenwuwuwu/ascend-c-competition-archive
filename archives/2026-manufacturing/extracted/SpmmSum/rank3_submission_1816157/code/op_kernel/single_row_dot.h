#pragma once

// A single FP16 output row. The matrix fits in UB. Form one contiguous FP32
// dot product per feature and reduce its octets of cache lines in two steps.
class SingleRowDot {
public:
    __aicore__ inline void Run(GM_ADDR rp, GM_ADDR ci, GM_ADDR val, GM_ADDR mat, GM_ADDR dst,
                               const SpmmSumTilingData& d) {
        GlobalTensor<int64_t> row;
        GlobalTensor<int32_t> col;
        GlobalTensor<half> value,matrix,output;
        row.SetGlobalBuffer((__gm__ int64_t*)rp);
        col.SetGlobalBuffer((__gm__ int32_t*)ci);
        value.SetGlobalBuffer((__gm__ half*)val);
        matrix.SetGlobalBuffer((__gm__ half*)mat);
        output.SetGlobalBuffer((__gm__ half*)dst);
        const uint32_t left=Bound(row.GetValue(0),d.edges);
        const uint32_t right=Bound(row.GetValue(1),d.edges);
        const uint32_t count=right>left ? right-left : 0;
        const uint32_t groups=(count+63)/64, padded=groups*64;
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage,cache;
        pipe.InitBuffer(storage,padded*14+1024);
        auto area=storage.Get<float>();
        auto offsets=area.ReinterpretCast<int32_t>();
        auto weights=area[padded], terms=area[2*padded];
        auto raw=area[3*padded].ReinterpretCast<half>();
        auto partial=area[3*padded+padded/2];
        auto sums=partial[64], packed=sums[8*8];
        auto result=packed[16].ReinterpretCast<half>();
        const uint32_t width=d.features;
        if (count) {
            pipe.InitBuffer(cache,(d.columns*width+15)/16*32);
            auto table=cache.Get<half>();
            LoadData(table,matrix,d.columns*width);
            LoadData(offsets,col[left],count);
            LoadData(raw,value[left],count);
            Fence<HardEvent::MTE2_V>();
            Muls(offsets,offsets,int32_t(2*width),count);
            Cast(weights,raw,RoundMode::CAST_NONE,count);
            Duplicate(terms[padded-64],0.0f,64);
            PipeBarrier<PIPE_V>();
            for (uint32_t f=0;f<width;++f) {
                Gather(raw,table,offsets.ReinterpretCast<uint32_t>(),f*2,count);
                PipeBarrier<PIPE_V>();
                Cast(terms,raw,RoundMode::CAST_NONE,count);
                PipeBarrier<PIPE_V>();
                Mul(terms,terms,weights,count);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(partial,terms,uint64_t(64),uint8_t(groups),1,1,8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sums[f*8],partial,uint64_t(groups),uint8_t(1),1,1,8);
                PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_S>();
            for (uint32_t f=0;f<width;++f) packed.SetValue(f,sums.GetValue(f*8));
            Fence<HardEvent::S_V>();
            Cast(result,packed,RoundMode::CAST_RINT,width);
        } else {
            Duplicate(result,half(0),width);
        }
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(output,result,DataCopyExtParams{1,width*2,0,0,0});
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline static uint32_t Bound(int64_t position,uint32_t edges) {
        return position<0 ? 0 : (position>edges ? edges : uint32_t(position));
    }
};
