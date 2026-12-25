#pragma once
template<class T>
class ShortNativeBlocks {
    __aicore__ inline static uint32_t Round8(uint32_t value) {return (value+7)/8*8;}
    __aicore__ inline void BlockSums(LocalTensor<float> dst,LocalTensor<float> src,uint32_t blocks) {
        for (uint32_t first=0;first<blocks;first+=128) {
            const uint32_t n=blocks-first<128 ? blocks-first : 128;
            WholeReduceSum(dst[first],src[first*8],uint64_t(8),uint8_t(n),1,1,1);
        }
        PipeBarrier<PIPE_V>();
    }
    // Cover the exact interval by aligned octets, groups of 64, and groups of 512.
    // Short and ill-aligned ends read the original FP32 products directly.
    __aicore__ inline float Sum(LocalTensor<float> data,LocalTensor<float> small,
        LocalTensor<float> medium,LocalTensor<float> large,uint32_t lo,uint32_t hi) {
        float sum=0.0f;
        if (hi<=lo+24) {
            for (uint32_t e=lo;e<hi;++e) sum+=data.GetValue(e);
            return sum;
        }
        uint32_t a=lo,b=hi;
        while ((a&7U) && a<b) sum+=data.GetValue(a++);
        while ((b&7U) && a<b) sum+=data.GetValue(--b);
        a/=8;b/=8;
        while ((a&7U) && a<b) sum+=small.GetValue(a++);
        while ((b&7U) && a<b) sum+=small.GetValue(--b);
        a/=8;b/=8;
        while ((a&7U) && a<b) sum+=medium.GetValue(a++);
        while ((b&7U) && a<b) sum+=medium.GetValue(--b);
        a/=8;b/=8;
        while (a<b) sum+=large.GetValue(a++);
        return sum;
    }
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d) {
        const uint32_t k=d.features,m=d.rows,e=d.edges;
        constexpr uint32_t Vector=32/sizeof(T);
        const uint32_t align=Vector/(k&(~k+1U)),groups=(m+align-1)/align;
        const uint32_t first=uint64_t(groups)*GetBlockIdx()/GetBlockNum()*align;
        uint32_t end=uint64_t(groups)*(GetBlockIdx()+1)/GetBlockNum()*align;if (end>m) end=m;
        const uint32_t rows=end-first;
        GlobalTensor<int64_t> row;GlobalTensor<int32_t> col;
        GlobalTensor<T> weight,matrix,output;
        row.SetGlobalBuffer((__gm__ int64_t*)rp);col.SetGlobalBuffer((__gm__ int32_t*)ci);
        weight.SetGlobalBuffer((__gm__ T*)val);matrix.SetGlobalBuffer((__gm__ T*)mat);
        output.SetGlobalBuffer((__gm__ T*)out);
        TPipe pipe;TBuf<TPosition::VECCALC> bounds,work,cache;
        pipe.InitBuffer(bounds,(rows+4)/4*32);
        auto ptr=bounds.Get<int64_t>();LoadData(ptr,row[first],rows+1);Fence<HardEvent::MTE2_S>();
        uint32_t low=e,high=0,longest=0;
        for (uint32_t i=0;i<rows;++i) {
            const uint32_t a=uint32_t(ptr.GetValue(i)),b=uint32_t(ptr.GetValue(i+1));
            if (b>a) {if (a<low) low=a;if (b>high) high=b;if (b-a>longest) longest=b-a;}
        }
        const uint32_t span=high>low ? high-low : 0,pad=(span+15)/16*16;
        const uint32_t blocks=Round8(span/8),chunks=Round8(span/64),big=Round8(span/512);
        const uint32_t sumAt=3*pad+pad/2+blocks+chunks+big+16;
        const uint32_t outAt=sumAt+Round8(rows*k);
        pipe.InitBuffer(work,(outAt+Round8(rows*k)+16)*4);
        auto area=work.Get<float>(),scale=area[pad],terms=area[2*pad];
        auto ids=area.ReinterpretCast<int32_t>();
        auto small=area[3*pad+pad/2],middle=small[blocks],large=middle[chunks],sums=area[sumAt];
        auto raw=area[3*pad].ReinterpretCast<half>(),saved=area[outAt].ReinterpretCast<half>();
        if (span) {
            const uint64_t elements=uint64_t(d.columns)*k;
            const bool dense=(elements+Vector-1)/Vector<=span;
            const uint32_t records=dense ? uint32_t((elements+Vector-1)/Vector) : span;
            pipe.InitBuffer(cache,records*32);
            auto table=cache.template Get<T>();
            LoadData(ids,col[low],span);
            if constexpr (sizeof(T)==2) {
                LoadData(raw,weight[low],span);Fence<HardEvent::MTE2_V>();
                Cast(scale,raw,RoundMode::CAST_NONE,span);
            } else LoadData(scale,weight[low],span);
            Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
            if (dense) {
                LoadData(table,matrix,uint32_t(elements));
                Muls(ids,ids,int32_t(k*sizeof(T)),span);
            } else {
                for (uint32_t i=0;i<span;++i)
                    LoadData(table[i*Vector],matrix[uint64_t(uint32_t(ids.GetValue(i)))*k],k);
                CreateVecIndex(ids,int32_t(0),span);PipeBarrier<PIPE_V>();Muls(ids,ids,int32_t(32),span);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t f=0;f<k;++f) {
                if constexpr (sizeof(T)==2) {
                    Gather(raw,table,ids.ReinterpretCast<uint32_t>(),uint32_t(f*2),span);PipeBarrier<PIPE_V>();
                    Cast(terms,raw,RoundMode::CAST_NONE,span);
                } else Gather(terms,table,ids.ReinterpretCast<uint32_t>(),uint32_t(f*4),span);
                PipeBarrier<PIPE_V>();
                Mul(terms,terms,scale,span);PipeBarrier<PIPE_V>();
                if (longest>24) {
                    if (span>=8) BlockSums(small,terms,span/8);
                    if (span>=64) BlockSums(middle,small,span/64);
                    if (span>=512) BlockSums(large,middle,span/512);
                }
                Fence<HardEvent::V_S>();
                for (uint32_t i=0;i<rows;++i) {
                    const uint32_t a=uint32_t(ptr.GetValue(i)),b=uint32_t(ptr.GetValue(i+1));
                    sums.SetValue(i*k+f,b>a ? Sum(terms,small,middle,large,a-low,b-low) : 0.0f);
                }
                PipeBarrier<PIPE_ALL>();
            }
        } else {Duplicate(sums,0.0f,rows*k);PipeBarrier<PIPE_ALL>();}
        if constexpr (sizeof(T)==2) {
            Fence<HardEvent::S_V>();Cast(saved,sums,RoundMode::CAST_RINT,rows*k);
            Fence<HardEvent::V_MTE3>();DataCopyPad(output[uint64_t(first)*k],saved,DataCopyExtParams{1,rows*k*2,0,0,0});
        } else {
            Fence<HardEvent::S_MTE3>();Fence<HardEvent::V_MTE3>();
            DataCopyPad(output[uint64_t(first)*k],sums,DataCopyExtParams{1,rows*k*4,0,0,0});
        }
        PipeBarrier<PIPE_ALL>();
    }
};
