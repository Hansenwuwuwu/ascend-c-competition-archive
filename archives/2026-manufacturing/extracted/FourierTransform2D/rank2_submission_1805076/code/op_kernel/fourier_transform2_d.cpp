#include "kernel_operator.h"

#include "fourier_transform2_d_tiling.h"

#include "tiling_key_fourier_transform2_d.h"

using namespace AscendC;

template<uint32_t INVERSE>
class KernelFourierNoCompensation {
    __aicore__ inline LocalTensor<float> V(uint32_t i){return work_[64*i];}
    __aicore__ inline void AddV(LocalTensor<float> d,LocalTensor<float> a,LocalTensor<float> b,uint32_t n){Add(d,a,b,n);PipeBarrier<PIPE_V>();}
    __aicore__ inline void SubV(LocalTensor<float> d,LocalTensor<float> a,LocalTensor<float> b,uint32_t n){Sub(d,a,b,n);PipeBarrier<PIPE_V>();}
    __aicore__ inline void MulV(LocalTensor<float> d,LocalTensor<float> a,LocalTensor<float> b,uint32_t n){Mul(d,a,b,n);PipeBarrier<PIPE_V>();}
    __aicore__ inline void ScaleV(LocalTensor<float> d,LocalTensor<float> a,float s,uint32_t n){Muls(d,a,s,n);PipeBarrier<PIPE_V>();}
    __aicore__ inline void Butterfly(uint32_t n){
        MulV(V(12),V(6),V(8),n);MulV(V(13),V(7),V(9),n);SubV(V(10),V(12),V(13),n);
        MulV(V(14),V(6),V(9),n);MulV(V(15),V(7),V(8),n);AddV(V(11),V(14),V(15),n);
        AddV(V(0),V(4),V(10),n);SubV(V(1),V(4),V(10),n);
        AddV(V(2),V(5),V(11),n);SubV(V(3),V(5),V(11),n);
    }
    __aicore__ inline void UnitButterfly(uint32_t half,uint32_t n){
        if(half==1){

            Add(V(0),V(4),V(6),n);Sub(V(1),V(4),V(6),n);
            Add(V(2),V(5),V(7),n);Sub(V(3),V(5),V(7),n);
            PipeBarrier<PIPE_V>();
        }else{


            Gather(V(10),V(6),patterns_[192],0,n);
            Gather(V(11),V(6),patterns_[256+192],0,n);
            PipeBarrier<PIPE_V>();
            const uint64_t valid=n==64?~0ULL:((1ULL<<n)-1);
            uint64_t odd[2]={0xAAAAAAAAAAAAAAAAULL&valid,0};
            const UnaryRepeatParams unary{1,1,8,8};
            if constexpr(INVERSE!=0){Muls(V(10),V(10),-1.0f,odd,1,unary);}
            else{Muls(V(11),V(11),-1.0f,odd,1,unary);}
            PipeBarrier<PIPE_V>();
            Add(V(0),V(4),V(10),n);Sub(V(1),V(4),V(10),n);
            Add(V(2),V(5),V(11),n);Sub(V(3),V(5),V(11),n);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void StridedButterfly(uint32_t base,uint32_t half,uint32_t n){


        const uint32_t width=half<64?half:64;
        const uint64_t mask=width;
        const uint8_t repeats=static_cast<uint8_t>(n/width);
        const uint8_t denseStride=repeats>1?static_cast<uint8_t>(width/8):0;
        const uint8_t wideStride=repeats>1?static_cast<uint8_t>(2*half/8):0;
        const BinaryRepeatParams product{1,1,1,denseStride,wideStride,denseStride};
        const BinaryRepeatParams output{1,1,1,wideStride,wideStride,denseStride};
        auto ur=hr_[base],ui=hi_[base],vr=hr_[base+half],vi=hi_[base+half];
        Mul(V(12),vr,V(8),mask,repeats,product);Mul(V(13),vi,V(9),mask,repeats,product);
        Mul(V(14),vr,V(9),mask,repeats,product);Mul(V(15),vi,V(8),mask,repeats,product);
        PipeBarrier<PIPE_V>();
        Sub(V(10),V(12),V(13),n);Add(V(11),V(14),V(15),n);
        PipeBarrier<PIPE_V>();
        Sub(vr,ur,V(10),mask,repeats,output);Sub(vi,ui,V(11),mask,repeats,output);

        PipeBarrier<PIPE_V>();
        Add(ur,ur,V(10),mask,repeats,output);Add(ui,ui,V(11),mask,repeats,output);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Meta(LocalTensor<uint32_t> d,uint32_t offset,uint32_t bytes){
        const DataCopyExtParams p{1,bytes,0,0,0};const DataCopyPadExtParams<uint32_t> pad{false,0,0,0};
        DataCopyPad(d,metadata_[offset],p,pad);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Coefficients(uint32_t len,uint32_t tile,uint32_t unique,uint32_t count,LocalTensor<uint32_t> index,uint32_t stageOffset){
        const uint32_t step=maxLen_/len;
        if(cache_){


            const uint32_t half=len/2,span=half<64?64:half;


            const CopyRepeatParams copy{1,1,8,8};
            Copy(V(8),coefficientCache_[stageOffset+tile],64ULL,1,copy);
            Copy(V(9),coefficientCache_[stageOffset+span+tile],64ULL,1,copy);
            PipeBarrier<PIPE_V>();
        }else{
            const DataCopyExtParams p{static_cast<uint16_t>(unique),16,(step-1)*16,0,0};
            const DataCopyPadExtParams<uint32_t> pad{false,0,0,0};
            DataCopyPad(coefficientIo_.template ReinterpretCast<uint32_t>(),metadata_[coefficientOffset_+4*tile*step],p,pad);PipeBarrier<PIPE_ALL>();
            Gather(V(8),coefficientIo_,index,0,count);
            Gather(V(9),coefficientIo_,index,8,count);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void LoadButterfly(uint32_t base,uint32_t half,uint32_t n,LocalTensor<uint32_t> index,bool packed){
        if(packed){
            Gather(V(4),hr_[base],index,0,n);
            Gather(V(5),hi_[base],index,0,n);
            Gather(V(6),hr_[base+half],index,0,n);
            Gather(V(7),hi_[base+half],index,0,n);
        }else{
            DataCopy(V(4),hr_[base],n);DataCopy(V(5),hi_[base],n);
            DataCopy(V(6),hr_[base+half],n);DataCopy(V(7),hi_[base+half],n);
        }PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void StoreButterfly(uint32_t base,uint32_t half,uint32_t n,LocalTensor<uint32_t> index,bool packed){
        if(packed){
            Gather(hr_[base],V(0),index,0,2*n);Gather(hi_[base],V(2),index,0,2*n);

        }else{
            DataCopy(hr_[base],V(0),n);DataCopy(hr_[base+half],V(1),n);DataCopy(hi_[base],V(2),n);DataCopy(hi_[base+half],V(3),n);

        }PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Fft(uint32_t n){
        uint32_t stage=0,stageOffset=0;
        for(uint32_t len=2;len<=n;len*=2,++stage){
            const uint32_t half=len/2;auto pattern=patterns_[256*stage];
            auto coefficientIndex=pattern[192];
            if(half<=64){
                for(uint32_t b=0;b<n/2;b+=64){
                    const uint32_t count=n/2-b<64?n/2-b:64,base=(b/half)*len;
                    if(b==0 && half>=4){Coefficients(len,0,half,count,coefficientIndex,stageOffset);}
                    if(half>=8){StridedButterfly(base,half,count);}
                    else{LoadButterfly(base,half,count,pattern,true);if(half<=2){UnitButterfly(half,count);}else{Butterfly(count);}StoreButterfly(base,half,count,pattern[64],true);}
                }
            }else{
                for(uint32_t tile=0;tile<half;tile+=64){
                    Coefficients(len,tile,64,64,coefficientIndex,stageOffset);
                    for(uint32_t g=0;g<n;g+=len){
                        StridedButterfly(g+tile,half,64);
                    }
                }
            }
            if(cache_){stageOffset+=2*(half<64?64:half);}
        }
    }
    __aicore__ inline uint32_t Reverse(uint32_t value,uint32_t count){
        uint32_t result=0;for(uint32_t bit=count/2;bit;bit/=2){if(value&1){result|=bit;}value>>=1;}return result;
    }
    __aicore__ inline void ReadAxis(const GlobalTensor<float>& source,uint64_t base,uint32_t n,uint32_t stride){
        const uint32_t chunk=n<64?n:64,groups=n/chunk;
        const DataCopyExtParams p{static_cast<uint16_t>(chunk),8,(groups*stride-1)*8,0,0};
        const DataCopyPadExtParams<float> pad{false,0,0,0};
        for(uint32_t b=0;b<groups;++b){
            DataCopyPad(io_,source[base+static_cast<uint64_t>(Reverse(b,groups))*stride*2],p,pad);PipeBarrier<PIPE_ALL>();
            Gather(hr_[b*chunk],io_,inputIndex_,0,chunk);Gather(hi_[b*chunk],io_,inputIndex_,4,chunk);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ReadRow(uint64_t base,uint32_t n){


        const DataCopyExtParams p{1,n*8,0,0,0};
        const DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyPad(rowIo_,x_[base],p,pad);PipeBarrier<PIPE_ALL>();
        const uint32_t chunk=n<64?n:64,groups=n/chunk;
        for(uint32_t b=0;b<groups;++b){
            const uint32_t sourceOffset=8*Reverse(b,groups);
            Gather(hr_[b*chunk],rowIo_,inputIndex_,sourceOffset,chunk);
            Gather(hi_[b*chunk],rowIo_,inputIndex_,sourceOffset+4,chunk);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void WriteRow(const GlobalTensor<float>& destination,uint64_t base,uint32_t n,LocalTensor<float> real){
        for(uint32_t begin=0;begin<n;begin+=64){
            const uint32_t count=n-begin<64?n-begin:64;
            Gather(io_,real[begin],rowIndex_,0,2*count);PipeBarrier<PIPE_ALL>();
            const DataCopyExtParams p{1,count*8,0,0,0};DataCopyPad(destination[base+2*begin],io_,p);PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Row(uint32_t batch,uint32_t row){
        const uint64_t offset=(static_cast<uint64_t>(batch)*rows_+row)*cols_*2;
        ReadRow(offset,cols_);
        Fft(cols_);WriteRow(y_,offset,cols_,hr_);
    }
    __aicore__ inline void ReadColumnGroup(uint32_t batch,uint32_t first){


        const uint64_t base=static_cast<uint64_t>(batch)*rows_*cols_*2+first*2;
        const DataCopyExtParams p{static_cast<uint16_t>(rows_),columnCacheWidth_*8,
            (cols_-columnCacheWidth_)*8,0,0};
        const DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyPad(rowIo_,y_[base],p,pad);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ReadCachedColumn(uint32_t col){
        const uint32_t chunk=rows_<64?rows_:64,groups=rows_/chunk;
        for(uint32_t b=0;b<groups;++b){
            const uint32_t sourceOffset=8*(columnCacheWidth_*Reverse(b,groups)+col);
            Gather(hr_[b*chunk],rowIo_,inputIndex_,sourceOffset,chunk);
            Gather(hi_[b*chunk],rowIo_,inputIndex_,sourceOffset+4,chunk);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void StoreCachedColumn(uint32_t col){
        const uint32_t lane=col%4;
        const CopyRepeatParams copy{4,1,32,8};
        for(uint32_t begin=0;begin<rows_;begin+=64){
            const uint32_t count=rows_-begin<64?rows_-begin:64;
            Gather(io_,hr_[begin],columnIndex_[lane*512],0,8*count);
            PipeBarrier<PIPE_V>();
            uint64_t bits=0x0303030303030303ULL<<(2*lane);
            if(count<8){bits&=(1ULL<<(8*count))-1;}
            const uint64_t mask[2]={bits,0};
            const uint8_t repeats=static_cast<uint8_t>(count<8?1:count/8);


            Copy(rowIo_[begin*columnCacheWidth_*2+(col/4)*8],io_,mask,repeats,copy);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void WriteColumnGroup(uint32_t batch,uint32_t first){
        const uint64_t base=static_cast<uint64_t>(batch)*rows_*cols_*2+first*2;
        const DataCopyExtParams p{static_cast<uint16_t>(rows_),columnCacheWidth_*8,
            0,(cols_-columnCacheWidth_)*8,0};
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(y_[base],rowIo_,p);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Column(uint32_t batch,uint32_t col,uint32_t cachedColumn){
        const uint64_t base=static_cast<uint64_t>(batch)*rows_*cols_*2+col*2;
        if(columnCacheWidth_){ReadCachedColumn(cachedColumn);}
        else{ReadAxis(y_,base,rows_,cols_);}
        Fft(rows_);
        if constexpr(INVERSE!=0){Muls(hr_,hr_,invScale_,rows_);Muls(hi_,hi_,invScale_,rows_);PipeBarrier<PIPE_ALL>();}
        if(columnCacheWidth_){StoreCachedColumn(cachedColumn);}
        else{
            for(uint32_t begin=0;begin<rows_;begin+=64){
                const uint32_t count=rows_-begin<64?rows_-begin:64;
                Gather(io_,hr_[begin],columnIndex_,0,8*count);PipeBarrier<PIPE_ALL>();
                const DataCopyExtParams p{static_cast<uint16_t>(count),8,0,cols_*8-8,0};
                DataCopyPad(y_[base+static_cast<uint64_t>(begin)*cols_*2],io_,p);PipeBarrier<PIPE_ALL>();
            }
        }
    }
public:
    __aicore__ inline void Init(GM_ADDR x,GM_ADDR y,GM_ADDR workspace,const FourierTransform2DTilingHeader& t,GM_ADDR rawTiling){
        batch_=t.batch;rows_=t.rows;cols_=t.cols;blocks_=t.blocks;block_=GetBlockIdx();maxLen_=t.geometry[FG_MAX_LEN];
        rowGroup_=t.geometry[FG_PRECISION_ROW_GROUP];colGroup_=t.geometry[FG_PRECISION_COL_GROUP];invScale_=t.invScale;
        columnCacheWidth_=t.geometry[FG_NOCOMP_COLUMN_CACHE];
        coefficientOffset_=t.geometry[FG_TW_OFFSET];cache_=t.geometry[FG_PRECISION_CACHE_COEFF]!=0;
        rowInputOffset_=t.geometry[FG_ROW_INDEX_OFFSET];columnInputOffset_=t.geometry[FG_COL_INDEX_OFFSET];
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));y_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        (void)workspace;
        metadata_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rawTiling));
        pipe_.InitBuffer(buffer_,t.geometry[FG_VECTOR_UB_BYTES]);whole_=buffer_.Get<float>();
        hr_=whole_;hi_=whole_[maxLen_];rowIo_=whole_[2*maxLen_];


        const uint32_t cachedFloats=2*rows_*columnCacheWidth_;
        const uint32_t axisIoFloats=cachedFloats>2*maxLen_?cachedFloats:2*maxLen_;
        uint32_t offset=2*maxLen_+axisIoFloats;work_=whole_[offset];offset+=16*64;
        io_=whole_[offset];offset+=512;coefficientIo_=whole_[offset];offset+=512;
        inputIndex_=whole_[offset].template ReinterpretCast<uint32_t>();offset+=64;
        rowIndex_=whole_[offset].template ReinterpretCast<uint32_t>();offset+=128;
        columnIndex_=whole_[offset].template ReinterpretCast<uint32_t>();offset+=4*512;
        patterns_=whole_[offset].template ReinterpretCast<uint32_t>();offset+=13*256;
        coefficientCache_=whole_[offset];
        Meta(rowIndex_,t.geometry[FG_ROW_PACK_OFFSET],128*4);Meta(columnIndex_,t.geometry[FG_COL_PACK_OFFSET],(columnCacheWidth_?4:1)*512*4);
        Meta(patterns_,t.geometry[FG_PRECISION_PATTERN_OFFSET],t.geometry[FG_PRECISION_PATTERN_BYTES]);
        if(cache_){Meta(coefficientCache_.template ReinterpretCast<uint32_t>(),coefficientOffset_,t.geometry[FG_TW_BYTES]);}
    }
    __aicore__ inline void Process(){
        Meta(inputIndex_,rowInputOffset_,64*4);
        const uint32_t rg=rows_/rowGroup_;const uint64_t rt=static_cast<uint64_t>(batch_)*rg;
        for(uint64_t task=rt*block_/blocks_;task<rt*(block_+1)/blocks_;++task){
            const uint32_t b=task/rg,first=(task%rg)*rowGroup_;
            for(uint32_t r=first;r<first+rowGroup_;++r){Row(b,r);}
        }
        PipeBarrier<PIPE_ALL>();SyncAll<true>();Meta(inputIndex_,columnInputOffset_,64*4);
        const uint32_t cg=cols_/colGroup_;const uint64_t ct=static_cast<uint64_t>(batch_)*cg;
        for(uint64_t task=ct*block_/blocks_;task<ct*(block_+1)/blocks_;++task){
            const uint32_t b=task/cg,first=(task%cg)*colGroup_;
            if(columnCacheWidth_){ReadColumnGroup(b,first);}
            for(uint32_t c=first;c<first+colGroup_;++c){Column(b,c,c-first);}
            if(columnCacheWidth_){WriteColumnGroup(b,first);}
        }
    }
private:
    TPipe pipe_;TBuf<TPosition::VECCALC> buffer_;
    LocalTensor<float> whole_,hr_,hi_,rowIo_,work_,io_,coefficientIo_,coefficientCache_;
    LocalTensor<uint32_t> inputIndex_,rowIndex_,columnIndex_,patterns_;
    GlobalTensor<float> x_,y_;GlobalTensor<uint32_t> metadata_;
    uint32_t batch_,rows_,cols_,blocks_,block_,maxLen_,rowGroup_,colGroup_,coefficientOffset_,rowInputOffset_,columnInputOffset_;
    uint32_t columnCacheWidth_;
    bool cache_;float invScale_;
};

template<uint32_t INVERSE>
__aicore__ inline void SmallFft8DifCce(__ubuf__ float* inRe, __ubuf__ float* outRe, __ubuf__ float* sc)
{

    __ubuf__ float* inIm = inRe + 64U;
    __ubuf__ float* outIm = outRe + 64U;
    __ubuf__ float* aRe = sc;
    __ubuf__ float* bRe = sc + 32U;
    __ubuf__ float* bIm = sc + 96U;
    __ubuf__ float* s13 = sc + 128U;
    __ubuf__ float* d13 = sc + 144U;

    set_vector_mask(0ULL, 0xFFFFFFFFULL); // 32
    vadd(aRe, inRe, inRe + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(bRe, inRe, inRe + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, 0xFFFFULL); // 16
    vadd(inRe,       aRe, aRe + 16U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(inRe + 16U, aRe, aRe + 16U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFULL); // 8
    vadd(s13, bRe + 8U, bIm + 8U, 2U, 1U, 1U, 1U, 1U, 2U, 2U);
    vsub(d13, bRe + 8U, bIm + 8U, 2U, 1U, 1U, 1U, 1U, 2U, 2U);
    if constexpr (INVERSE != 0U) {
        vsub(outRe + 8U,  bRe, bIm + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outRe + 24U, bRe, bIm + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 8U,  bIm, bRe + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 24U, bIm, bRe + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(outRe + 8U,  bRe, bIm + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outRe + 24U, bRe, bIm + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 8U,  bIm, bRe + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 24U, bIm, bRe + 16U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();

    vadd(outRe,       inRe, inRe + 8U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(outRe + 32U, inRe, inRe + 8U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    __ubuf__ float* v0Re = inRe + 48U;
    __ubuf__ float* v1Re = inRe + 56U;
    __ubuf__ float* v0Im = inIm + 48U;
    __ubuf__ float* v1Im = inIm + 56U;
    if constexpr (INVERSE != 0U) {
        vsub(outRe + 16U, inRe + 16U, inIm + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outRe + 48U, inRe + 16U, inIm + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 16U, inIm + 16U, inRe + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 48U, inIm + 16U, inRe + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(v0Re, d13, s13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(v1Re, d13, s13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(v0Im, s13, d13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(v1Im, s13, d13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(outRe + 16U, inRe + 16U, inIm + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outRe + 48U, inRe + 16U, inIm + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 16U, inIm + 16U, inRe + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 48U, inIm + 16U, inRe + 24U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(v0Re, s13, d13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(v1Re, s13, d13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(v0Im, d13, s13 + 8U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(v1Im, s13 + 8U, d13, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outRe + 40U), reinterpret_cast<__ubuf__ uint32_t*>(outRe + 8U),  2U, 1U, 1U, 8U, 8U);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(outRe + 56U), reinterpret_cast<__ubuf__ uint32_t*>(outRe + 24U), 2U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    if constexpr (INVERSE != 0U) {
        vaxpy(outRe + 8U,  v0Re,  0.7071067811865475244f, 2U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 40U, v0Re, -0.7071067811865475244f, 2U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 24U, v1Im, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 56U, v1Im,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 24U, v1Re,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 56U, v1Re, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
    } else {
        vaxpy(outRe + 8U,  v0Re,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 40U, v0Re, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 8U,  v0Im, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 40U, v0Im,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 24U, v1Im,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outRe + 56U, v1Im, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 24U, v1Re, -0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
        vaxpy(outIm + 56U, v1Re,  0.7071067811865475244f, 1U, 1U, 1U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((always_inline)) void RunNative8x8Single(GM_ADDR x, GM_ADDR y)
{
    ICachePreLoad(2);
    constexpr uint32_t kInRe = 0U, kOutRe = 16384U, kInIo = 32768U, kOutIo = 32896U, kSc = 33024U;
    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    LocalTensor<float> ub(TPosition::VECCALC, 0U, 33280U);
    DataCopy(ub[kInIo], xGm, 128U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_atomic_none();
    set_mask_norm();
    __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint64_t baseAddr = reinterpret_cast<uint64_t>(ubPtr);
    uint64_t src1[16], dst1[16], src2[16], dst2[16];
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        src1[i]          = baseAddr + 4ULL * kOutRe + 32ULL * i;
        src1[i + 8U]     = baseAddr + 4ULL * (kOutRe + 64U) + 32ULL * i;
        dst1[2U * i]     = baseAddr + 4ULL * kInRe + 32ULL * i;
        dst1[2U * i + 1U]= baseAddr + 4ULL * (kInRe + 64U) + 32ULL * i;
    }
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
        src2[2U * i]          = baseAddr + 4ULL * kOutRe + 32ULL * i;
        src2[2U * i + 1U]     = baseAddr + 4ULL * (kOutRe + 64U) + 32ULL * i;
        src2[8U + 2U * i]     = baseAddr + 4ULL * kOutRe + 32ULL * (i + 4U);
        src2[8U + 2U * i + 1U]= baseAddr + 4ULL * (kOutRe + 64U) + 32ULL * (i + 4U);
    }
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        dst2[2U * i]      = baseAddr + 4ULL * kOutIo + 64ULL * i;
        dst2[2U * i + 1U] = baseAddr + 4ULL * kOutIo + 64ULL * i + 32ULL;
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInRe),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInIo),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInIo),
              2U, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInRe + 64U),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInIo),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kInIo),
              2U, 1U, 2U, 8U, 0U);
    PipeBarrier<PIPE_V>();
    SmallFft8DifCce<INVERSE>(ubPtr + kInRe, ubPtr + kOutRe, ubPtr + kSc);
    TransDataTo5HD<float>(dst1, src1, TransDataTo5HDParams{false, false, 1, 0, 0});
    PipeBarrier<PIPE_V>();
    SmallFft8DifCce<INVERSE>(ubPtr + kInRe, ubPtr + kOutRe, ubPtr + kSc);
    if constexpr (INVERSE != 0U) {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(ubPtr + kOutRe, ubPtr + kOutRe, 0x1p-6f, 2U, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }
    TransDataTo5HD<float>(dst2, src2, TransDataTo5HDParams{false, false, 1, 0, 0});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(yGm, ub[kOutIo], 128U);
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((noinline)) void RunNative4x16Pair(GM_ADDR x, GM_ADDR y)
{
    ICachePreLoad(2);
    constexpr uint32_t ioWords = 256U;

    constexpr uint32_t kVertRe = 0U,     kHRe = 320U,   kBRe = 512U,   kOutRe = 832U;
    constexpr uint32_t kVertIm = 16384U, kHIm = 16704U, kBIm = 16896U, kOutIm = 17216U;
    constexpr uint32_t kSrcIo  = 32768U, kDstIo = 33024U;
    constexpr uint32_t kScR    = 33280U, kScI   = 33472U;
    constexpr uint32_t kTwR    = 33664U, kTwI   = 33856U;
    constexpr uint32_t ubWords = 34048U;

    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    LocalTensor<float> ub(TPosition::VECCALC, 0U, ubWords);

    DataCopy(ub[kSrcIo], xGm, ioWords);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_atomic_none();
    set_mask_norm();

    __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint64_t base = reinterpret_cast<uint64_t>(ubPtr);
    __ubuf__ float* vR   = ubPtr + kVertRe; __ubuf__ float* vI   = ubPtr + kVertIm;
    __ubuf__ float* hR   = ubPtr + kHRe;    __ubuf__ float* hI   = ubPtr + kHIm;
    __ubuf__ float* bR   = ubPtr + kBRe;    __ubuf__ float* bI   = ubPtr + kBIm;
    __ubuf__ float* outR = ubPtr + kOutRe;  __ubuf__ float* outI = ubPtr + kOutIm;
    __ubuf__ float* scR  = ubPtr + kScR;    __ubuf__ float* scI  = ubPtr + kScI;
    __ubuf__ float* twR  = ubPtr + kTwR;    __ubuf__ float* twI  = ubPtr + kTwI;

    {
        constexpr float sgn = (INVERSE != 0U) ? 1.0f : -1.0f;
        constexpr float sc6 = (INVERSE != 0U) ? 0x1p-6f : 1.0f;
        constexpr float c2 = 0.92387953251128675613f * sc6;
        constexpr float s2 = 0.38268343236508977173f * sc6;
        constexpr float c4 = 0.70710678118654752440f * sc6;
        set_vector_mask(0ULL, 0xFFULL); // 8
        vector_dup(twR + 0U,  static_cast<float>(sc6), 3, 1, 1, 4, 0);
        vector_dup(twR + 8U,  static_cast<float>(c2),  1, 1, 1, 1, 0);
        vector_dup(twR + 16U, static_cast<float>(c4),  2, 1, 1, 3, 0);
        vector_dup(twR + 24U, static_cast<float>(s2),  2, 1, 1, 6, 0);
        vector_dup(twR + 48U, 0.0f,                    1, 1, 1, 1, 0);
        vector_dup(twR + 56U, static_cast<float>(-c4), 2, 1, 1, 3, 0);
        vector_dup(twR + 88U, static_cast<float>(-c2), 1, 1, 1, 1, 0);

        vector_dup(twI + 0U,  0.0f,                         3, 1, 1, 4, 0);
        vector_dup(twI + 8U,  static_cast<float>(sgn * s2), 1, 1, 1, 1, 0);
        vector_dup(twI + 16U, static_cast<float>(sgn * c4), 2, 1, 1, 3, 0);
        vector_dup(twI + 56U, static_cast<float>(sgn * c4), 2, 1, 1, 3, 0);
        vector_dup(twI + 24U, static_cast<float>(sgn * c2), 2, 1, 1, 6, 0);
        vector_dup(twI + 48U, static_cast<float>(sgn * sc6),1, 1, 1, 1, 0);
        vector_dup(twI + 88U, static_cast<float>(-sgn * s2),1, 1, 1, 1, 0);
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);


    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vR),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kSrcIo),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kSrcIo),
              4U, 1U, 1U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vI),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kSrcIo),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kSrcIo),
              4U, 1U, 2U, 8U, 0U);
    PipeBarrier<PIPE_V>();


    set_vector_mask(0ULL, 0xFFFFULL); // 16
    vadd(scR + 0U,  vR + 0U,  vR + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scR + 16U, vR + 0U,  vR + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(scR + 32U, vR + 16U, vR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scR + 48U, vR + 16U, vR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(scI + 0U,  vI + 0U,  vI + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scI + 16U, vI + 0U,  vI + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(scI + 32U, vI + 16U, vI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scI + 48U, vI + 16U, vI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadd(vR + 0U,  scR + 0U, scR + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(vR + 32U, scR + 0U, scR + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(vI + 0U,  scI + 0U, scI + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(vI + 32U, scI + 0U, scI + 32U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(vR + 16U, scR + 16U, scI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(vR + 48U, scR + 16U, scI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(vI + 16U, scI + 16U, scR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(vI + 48U, scI + 16U, scR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(vR + 16U, scR + 16U, scI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(vR + 48U, scR + 16U, scI + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(vI + 16U, scI + 16U, scR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(vI + 48U, scI + 16U, scR + 48U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t sR[16], dR[16], sI[16], dI[16];
        #pragma unroll
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            sR[lane]      = base + 4ULL * kVertRe + 64ULL * lane;
            sR[8U + lane] = sR[lane] + 32ULL;
            sI[lane]      = base + 4ULL * kVertIm + 64ULL * lane;
            sI[8U + lane] = sI[lane] + 32ULL;
        }
        #pragma unroll
        for (uint32_t c = 0U; c < 8U; ++c) {
            dR[2U * c]      = base + 4ULL * kHRe + 32ULL * c;
            dR[2U * c + 1U] = base + 4ULL * kHRe + 32ULL * (c + 8U);
            dI[2U * c]      = base + 4ULL * kHIm + 32ULL * c;
            dI[2U * c + 1U] = base + 4ULL * kHIm + 32ULL * (c + 8U);
        }
        TransDataTo5HD<float>(dR, sR, TransDataTo5HDParams{false, false, 1U, 0U, 0U});
        TransDataTo5HD<float>(dI, sI, TransDataTo5HDParams{false, false, 1U, 0U, 0U});
    }
    PipeBarrier<PIPE_V>();


    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    vadd(scR + 0U,  hR + 0U, hR + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scR + 64U, hR + 0U, hR + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(scI + 0U,  hI + 0U, hI + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(scI + 64U, hI + 0U, hI + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, 0xFFFFFFFFULL); // 32
    vadd(bR + 0U,  scR + 0U, scR + 32U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    vsub(bR + 64U, scR + 0U, scR + 32U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    vadd(bI + 0U,  scI + 0U, scI + 32U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    vsub(bI + 64U, scI + 0U, scI + 32U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    if constexpr (INVERSE != 0U) {
        vsub(bR + 32U, scR + 64U, scI + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vadd(bR + 96U, scR + 64U, scI + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vadd(bI + 32U, scI + 64U, scR + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vsub(bI + 96U, scI + 64U, scR + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    } else {
        vadd(bR + 32U, scR + 64U, scI + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vsub(bR + 96U, scR + 64U, scI + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vsub(bI + 32U, scI + 64U, scR + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
        vadd(bI + 96U, scI + 64U, scR + 96U, 1U, 1U, 1U, 1U, 4U, 4U, 4U);
    }
    PipeBarrier<PIPE_V>();


    vmul(hI + 0U,   bR + 32U, twR, 3U, 1U, 1U, 1U, 4U, 4U, 4U);
    vmul(hR + 0U,   bI + 32U, twI, 3U, 1U, 1U, 1U, 4U, 4U, 4U);
    vmul(outI + 0U, bR + 32U, twI, 3U, 1U, 1U, 1U, 4U, 4U, 4U);
    vmul(outR + 0U, bI + 32U, twR, 3U, 1U, 1U, 1U, 4U, 4U, 4U);
    if constexpr (INVERSE != 0U) {
        vmuls(bR + 0U, bR + 0U, 0x1p-6f, 1U, 1U, 1U, 4U, 4U);
        vmuls(bI + 0U, bI + 0U, 0x1p-6f, 1U, 1U, 1U, 4U, 4U);
    }
    PipeBarrier<PIPE_V>();
    vsub(bR + 32U, hI + 0U,   hR + 0U,   3U, 1U, 1U, 1U, 4U, 4U, 4U);
    vadd(bI + 32U, outI + 0U, outR + 0U, 3U, 1U, 1U, 1U, 4U, 4U, 4U);
    PipeBarrier<PIPE_V>();


    set_vector_mask(0ULL, 0xFFFFULL); // 16
    vadd(scR + 0U,  bR + 0U, bR + 16U, 4U, 1U, 1U, 1U, 4U, 4U, 4U);
    vsub(scR + 16U, bR + 0U, bR + 16U, 4U, 1U, 1U, 1U, 4U, 4U, 4U);
    vadd(scI + 0U,  bI + 0U, bI + 16U, 4U, 1U, 1U, 1U, 4U, 4U, 4U);
    vsub(scI + 16U, bI + 0U, bI + 16U, 4U, 1U, 1U, 1U, 4U, 4U, 4U);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, 0xFFULL); // 8
    vadd(outR + 0U,  scR + 0U, scR + 8U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    vsub(outR + 64U, scR + 0U, scR + 8U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    vadd(outI + 0U,  scI + 0U, scI + 8U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    vsub(outI + 64U, scI + 0U, scI + 8U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    if constexpr (INVERSE != 0U) {
        vsub(outR + 32U, scR + 16U, scI + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vadd(outR + 96U, scR + 16U, scI + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vadd(outI + 32U, scI + 16U, scR + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vsub(outI + 96U, scI + 16U, scR + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    } else {
        vadd(outR + 32U, scR + 16U, scI + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vsub(outR + 96U, scR + 16U, scI + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vsub(outI + 32U, scI + 16U, scR + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
        vadd(outI + 96U, scI + 16U, scR + 24U, 4U, 1U, 1U, 1U, 1U, 4U, 4U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t src[16], dst[16];
        const uint64_t reBase = base + 4ULL * kOutRe;
        const uint64_t imBase = base + 4ULL * kOutIm;
        const uint64_t outBase = base + 4ULL * kDstIo;
        #pragma unroll
        for (uint32_t k = 0U; k < 4U; ++k) {
            src[2U * k] = reBase + 32ULL * k;
            src[2U * k + 1U] = imBase + 32ULL * k;
            src[8U + 2U * k] = reBase + 32ULL * (k + 4U);
            src[8U + 2U * k + 1U] = imBase + 32ULL * (k + 4U);
        }
        #pragma unroll
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            dst[2U * lane] = outBase + 128ULL * lane;
            dst[2U * lane + 1U] = outBase + 128ULL * lane + 32ULL;
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 2U, 2U, 8U});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(yGm, ub[kDstIo], ioWords);
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((always_inline)) void RunSquareFrequencyHalf(GM_ADDR x, GM_ADDR y, uint32_t block)
{
    const uint32_t rawBlocks = static_cast<uint32_t>(GetBlockNum());
    const uint32_t activeBlocks = (rawBlocks == 20U) ? 16U : rawBlocks;
    if (rawBlocks == 20U && block >= 4U) { block = (block < 8U) ? 16U : (block - 4U); }
    if (block >= activeBlocks) { return; }
    constexpr uint32_t inputWords = 2048U, halfWords = 1024U;
    constexpr uint32_t kReA = 0U, kReB = 1088U, kSc0 = 2176U;
    constexpr uint32_t kImA = 16448U, kImB = 17472U, kSc2 = 18560U;
    constexpr uint32_t kWorkR = 32768U, kWorkI = 34112U;
    constexpr uint32_t kTwHRe = 35840U, kTwHIm = 36352U, kTwVRe = 36864U, kTwVIm = 37376U;
    constexpr uint32_t ubWords = 38400U;
    const uint32_t batches = activeBlocks >> 1U;
    const bool odd = (block >= batches);
    const uint32_t batch = odd ? (batches - 1U - (block - batches)) : block;
    const uint64_t offset = static_cast<uint64_t>(batch) * inputWords;

    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(x) + offset;
    __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(y) + offset + (odd ? 64U : 0U);
    LocalTensor<float> ub(TPosition::VECCALC, 0U, ubWords);
    __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint32_t u0 = odd ? kImA : kReA;
    const uint32_t u1 = odd ? kReA : kImA;
    const uint32_t g0 = odd ? halfWords : 0U;
    const uint32_t g1 = odd ? 0U : halfWords;
    copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0), (__gm__ void*)(xPtr + g0), 0, 1U, 128U, 0U, 0U);
    copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u1), (__gm__ void*)(xPtr + g1), 0, 1U, 128U, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(2);
    set_atomic_none();
    set_mask_norm();
    const uint64_t base = reinterpret_cast<uint64_t>(ubPtr);
    __ubuf__ float* reA = ubPtr + kReA;     __ubuf__ float* reB = ubPtr + kReB;     __ubuf__ float* sc0 = ubPtr + kSc0;
    __ubuf__ float* imA = ubPtr + kImA;     __ubuf__ float* imB = ubPtr + kImB;     __ubuf__ float* sc2 = ubPtr + kSc2;
    __ubuf__ float* workR = ubPtr + kWorkR; __ubuf__ float* workI = ubPtr + kWorkI;
    __ubuf__ float* twHRe = ubPtr + kTwHRe; __ubuf__ float* twHIm = ubPtr + kTwHIm;
    __ubuf__ float* twVRe = ubPtr + kTwVRe; __ubuf__ float* twVIm = ubPtr + kTwVIm;


    constexpr float sgn = (INVERSE != 0U) ? 1.0f : -1.0f;
    constexpr float invS = (INVERSE != 0U) ? 0x1p-10f : 1.0f;
    set_vector_mask(0ULL, 0x000000000000FFFFULL); // 16
    vector_dup(twHRe + 0U,   1.0f,                  3, 1, 1, 16, 0);
    vector_dup(twHRe + 16U,  0x1.f6297c0000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 32U,  0x1.d906bc0000000p-1f, 2, 1, 1, 14, 0);
    vector_dup(twHRe + 48U,  0x1.a9b6620000000p-1f, 2, 1, 1, 28, 0);
    vector_dup(twHRe + 64U,  0x1.6a09e60000000p-1f, 2, 1, 1, 12, 0);
    vector_dup(twHRe + 80U,  0x1.1c73b40000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 96U,  0x1.87de2a0000000p-2f, 2, 1, 1, 10, 0);
    vector_dup(twHRe + 288U, 0x1.87de2a0000000p-2f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 112U, 0x1.8f8b840000000p-3f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 192U, 0.0f,                  1, 1, 1, 2,  0);
    vector_dup(twHRe + 208U,-0x1.87de2a0000000p-2f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 224U,-0x1.6a09e60000000p-1f, 2, 1, 1, 12, 0);
    vector_dup(twHRe + 240U,-0x1.d906bc0000000p-1f, 2, 1, 1, 14, 0);
    vector_dup(twHRe + 304U,-0x1.8f8b840000000p-3f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 336U,-0x1.f6297c0000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 368U,-0x1.1c73b40000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHIm + 0U,   0.0f,                  3, 1, 1, 16, 0);
    vector_dup(twHIm + 16U,  static_cast<float>(sgn * 0x1.8f8b840000000p-3f), 2, 1, 1, 40, 0);
    vector_dup(twHIm + 32U,  static_cast<float>(sgn * 0x1.87de2a0000000p-2f), 2, 1, 1, 14, 0);
    vector_dup(twHIm + 240U, static_cast<float>(sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 2,  0);
    vector_dup(twHIm + 48U,  static_cast<float>(sgn * 0x1.1c73b40000000p-1f), 2, 1, 1, 28, 0);
    vector_dup(twHIm + 64U,  static_cast<float>(sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twHIm + 224U, static_cast<float>(sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twHIm + 80U,  static_cast<float>(sgn * 0x1.a9b6620000000p-1f), 1, 1, 1, 2,  0);
    vector_dup(twHIm + 96U,  static_cast<float>(sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 10, 0);
    vector_dup(twHIm + 208U, static_cast<float>(sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 10, 0);
    vector_dup(twHIm + 112U, static_cast<float>(sgn * 0x1.f6297c0000000p-1f), 2, 1, 1, 24, 0);
    vector_dup(twHIm + 192U, static_cast<float>(sgn * 1.0f),                  1, 1, 1, 2,  0);
    vector_dup(twHIm + 352U, static_cast<float>(-sgn * 0x1.87de2a0000000p-2f),1, 1, 1, 2,  0);
    vector_dup(twHIm + 368U, static_cast<float>(-sgn * 0x1.a9b6620000000p-1f),1, 1, 1, 2,  0);

    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL); // 32
    if (!odd) {
        vector_dup(twVRe + 0U,   static_cast<float>(invS * 1.0f),                  3, 1, 1, 16, 0);
        vector_dup(twVRe + 32U,  static_cast<float>(invS * 0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 64U,  static_cast<float>(invS * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
        vector_dup(twVRe + 96U,  static_cast<float>(invS * 0x1.87de2a0000000p-2f), 2, 1, 1, 24, 0);
        vector_dup(twVRe + 192U, 0.0f,                                             1, 1, 1, 4,  0);
        vector_dup(twVRe + 224U, static_cast<float>(invS *-0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
        vector_dup(twVRe + 352U, static_cast<float>(invS *-0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVIm + 0U,   0.0f,                                             3, 1, 1, 16, 0);
        vector_dup(twVIm + 32U,  static_cast<float>(invS * sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
        vector_dup(twVIm + 64U,  static_cast<float>(invS * sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
        vector_dup(twVIm + 224U, static_cast<float>(invS * sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
        vector_dup(twVIm + 96U,  static_cast<float>(invS * sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 24, 0);
        vector_dup(twVIm + 192U, static_cast<float>(invS * sgn * 1.0f),                  1, 1, 1, 4,  0);
        vector_dup(twVIm + 352U, static_cast<float>(invS *-sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
    } else {
        vector_dup(twVRe + 0U,   static_cast<float>(invS * 1.0f),                  4, 1, 1, 16, 0);
        vector_dup(twVRe + 32U,  static_cast<float>(invS * 0x1.f6297c0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 64U,  static_cast<float>(invS * 0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 96U,  static_cast<float>(invS * 0x1.a9b6620000000p-1f), 2, 1, 1, 8,  0);
        vector_dup(twVRe + 192U, static_cast<float>(invS * 0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 224U, static_cast<float>(invS *-0x1.8f8b840000000p-3f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 288U, static_cast<float>(invS * 0x1.1c73b40000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 320U, static_cast<float>(invS *-0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 352U, static_cast<float>(invS *-0x1.f6297c0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 416U, static_cast<float>(invS * 0x1.8f8b840000000p-3f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 448U, static_cast<float>(invS *-0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVRe + 480U, static_cast<float>(invS *-0x1.1c73b40000000p-1f), 1, 1, 1, 4,  0);

        vector_dup(twVIm + 0U,   0.0f,                                                   4, 1, 1, 16, 0);
        vector_dup(twVIm + 32U,  static_cast<float>(invS * sgn * 0x1.8f8b840000000p-3f), 2, 1, 1, 40, 0);
        vector_dup(twVIm + 64U,  static_cast<float>(invS * sgn * 0x1.87de2a0000000p-2f), 2, 1, 1, 48, 0);
        vector_dup(twVIm + 96U,  static_cast<float>(invS * sgn * 0x1.1c73b40000000p-1f), 2, 1, 1, 8,  0);
        vector_dup(twVIm + 192U, static_cast<float>(invS * sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 16, 0);
        vector_dup(twVIm + 224U, static_cast<float>(invS * sgn * 0x1.f6297c0000000p-1f), 2, 1, 1, 24, 0);
        vector_dup(twVIm + 288U, static_cast<float>(invS * sgn * 0x1.a9b6620000000p-1f), 1, 1, 1, 4,  0);
        vector_dup(twVIm + 480U, static_cast<float>(invS *-sgn * 0x1.a9b6620000000p-1f), 1, 1, 1, 4,  0);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);


    if (odd) {
        vsub(workR, reA, imA, 16U, 1U, 1U, 1U, 9U, 8U, 8U);
    } else {
        vadd(workR, reA, imA, 16U, 1U, 1U, 1U, 9U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t r = 0U; r < 16U; ++r) { src[r] = base + 4ULL * (kWorkR + 72U * r); }
        #pragma unroll
        for (uint32_t q = 0U; q < 4U; ++q) {
            dst[4U * q + 0U] = base + 4ULL * (kReA + 16U * q);
            dst[4U * q + 1U] = base + 4ULL * (kReA + 16U * q + 8U);
            dst[4U * q + 2U] = base + 4ULL * (kImA + 16U * q);
            dst[4U * q + 3U] = base + 4ULL * (kImA + 16U * q + 8U);
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 8U, 10U, 1U});
    }
    PipeBarrier<PIPE_V>();


    vadd(workR + 0U,   reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workR + 384U, reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workR + 192U, reA + 160U, reA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workR + 512U, reA + 160U, reA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workI + 0U,   imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workI + 384U, imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workI + 192U, imA + 160U, imA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workI + 512U, imA + 160U, imA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    PipeBarrier<PIPE_V>();

    vadd(reB + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(reB + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(imB + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    vmul(sc2 + 64U, reB + 128U, twHRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(sc0 + 0U,  imB + 128U, twHIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(imA + 0U,  reB + 128U, twHIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(reA + 0U,  imB + 128U, twHRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vsub(reB + 128U, sc2 + 64U, sc0 + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 128U, imA + 0U,  reA + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();


    vadd(workR + 0U,   reB + 0U, reB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vsub(workR + 256U, reB + 0U, reB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vadd(workI + 0U,   imB + 0U, imB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vsub(workI + 256U, imB + 0U, imB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* es1i = sc0 + 0U;   __ubuf__ float* ed1r = sc0 + 128U; __ubuf__ float* p1   = sc0 + 256U; __ubuf__ float* q3   = sc0 + 320U;
    __ubuf__ float* es0r = sc0 + 448U; __ubuf__ float* ed0r = sc0 + 576U; __ubuf__ float* os0r = sc0 + 704U; __ubuf__ float* od0r = sc0 + 832U;
    __ubuf__ float* es1r = sc2 + 0U;   __ubuf__ float* ed1i = sc2 + 128U; __ubuf__ float* q1   = sc2 + 256U; __ubuf__ float* p3   = sc2 + 320U;
    __ubuf__ float* es0i = sc2 + 448U; __ubuf__ float* ed0i = sc2 + 576U; __ubuf__ float* os0i = sc2 + 704U; __ubuf__ float* od0i = sc2 + 832U;

    set_vector_mask(0ULL, 0x000000000000FFFFULL); // 16
    vadd(es0r, workR + 0U,  workR + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed0r, workR + 0U,  workR + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es1r, workR + 16U, workR + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed1r, workR + 16U, workR + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es0i, workI + 0U,  workI + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed0i, workI + 0U,  workI + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es1i, workI + 16U, workI + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed1i, workI + 16U, workI + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(os0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(od0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(os0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(od0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(p1,   workR + 272U, workI + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(q1,   workI + 272U, workR + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(p3,   workR + 304U, workI + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(q3,   workR + 304U, workI + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    } else {
        vadd(os0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(od0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(os0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(od0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(p1,   workR + 272U, workI + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(q1,   workI + 272U, workR + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(p3,   workI + 304U, workR + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(q3,   workI + 304U, workR + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    PipeBarrier<PIPE_V>();

    if constexpr (INVERSE != 0U) {
        vsub(reB + 0U,   p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(imB + 128U, p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 0U,   q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(reB + 128U, q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reB + 0U,   p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(imB + 128U, p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 0U,   q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(reB + 128U, q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    vadd(workR + 0U * 72U, es0r, es1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 4U * 72U, es0r, es1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 0U * 72U, es0i, es1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 4U * 72U, es0i, es1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vadd(workR + 6U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 2U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 2U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 6U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(workR + 2U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 6U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 6U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 2U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();

    vmuls(sc2 + 0U,   reB + 0U,   0.7071067811865475244f, 2U, 1U, 1U, 16U, 16U);
    vmuls(sc0 + 0U,   imB + 0U,   0.7071067811865475244f, 2U, 1U, 1U, 16U, 16U);
    PipeBarrier<PIPE_V>();

    vadd(workR + 1U * 72U, os0r, sc2 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 5U * 72U, os0r, sc2 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 1U * 72U, os0i, sc0 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 5U * 72U, os0i, sc0 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vadd(workR + 7U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 3U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 3U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 7U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(workR + 3U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 7U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 7U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 3U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t sR[16], dR[16], sI[16], dI[16];
        #pragma unroll
        for (uint32_t u = 0U; u < 8U; ++u) {
            sR[u]      = base + 4ULL * (kWorkR + 72U * u);
            sR[8U + u] = base + 4ULL * (kWorkR + 72U * u + 8U);
            sI[u]      = base + 4ULL * (kWorkI + 72U * u);
            sI[8U + u] = base + 4ULL * (kWorkI + 72U * u + 8U);
        }
        #pragma unroll
        for (uint32_t col = 0U; col < 8U; ++col) {
            dR[2U * col]      = base + 4ULL * (kReA + 32U * col);
            dR[2U * col + 1U] = base + 4ULL * (kReA + 320U + 32U * col);
            dI[2U * col]      = base + 4ULL * (kImA + 32U * col);
            dI[2U * col + 1U] = base + 4ULL * (kImA + 320U + 32U * col);
        }
        TransDataTo5HD<float>(dR, sR, TransDataTo5HDParams{false, false, 4U, 1U, 2U});
        TransDataTo5HD<float>(dI, sI, TransDataTo5HDParams{false, false, 4U, 1U, 2U});
    }
    PipeBarrier<PIPE_V>();


    if (!odd) {
        vadd(workR + 0U,   reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(workR + 384U, reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workR + 192U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(workR + 512U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 0U,   imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(workI + 384U, imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 192U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(workI + 512U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(reB + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reB + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE != 0U) {
            vsub(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vadd(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();


        vmul(sc2 + 64U, reB + 128U, twVRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(sc0 + 0U,  imB + 128U, twVIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(imA + 0U,  reB + 128U, twVIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(reA + 0U,  imB + 128U, twVRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE != 0U) {
            vmuls(reB + 0U, reB + 0U, 0x1p-10f, 2U, 1U, 1U, 8U, 8U);
            vmuls(imB + 0U, imB + 0U, 0x1p-10f, 2U, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
        vsub(reB + 128U, sc2 + 64U, sc0 + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 128U, imA + 0U,  reA + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    } else {

        if constexpr (INVERSE != 0U) {
            vsub(workR + 0U,   reA + 0U, imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e0r
            vadd(workR + 128U, reA + 0U, imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e1r
            vadd(workI + 0U,   imA + 0U, reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e0i
            vsub(workI + 128U, imA + 0U, reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e1i
        } else {
            vadd(workR + 0U,   reA + 0U, imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e0r
            vsub(workR + 128U, reA + 0U, imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e1r
            vsub(workI + 0U,   imA + 0U, reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e0i
            vadd(workI + 128U, imA + 0U, reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // e1i
        }
        vadd(workR + 256U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sR (BG0)
        vsub(workR + 384U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tR (BG0)
        vadd(workI + 256U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sI (BG1)
        vsub(workI + 384U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tI (BG1)
        PipeBarrier<PIPE_V>();




        if constexpr (INVERSE != 0U) {
            vsub(sc0 + 0U,   workR + 384U, workI + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tR - sI (o0r)
            vadd(sc0 + 128U, workR + 384U, workI + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tR + sI (o1i)
            vadd(sc2 + 0U,   workR + 256U, workI + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sR + tI (o0i)
            vsub(sc2 + 128U, workR + 256U, workI + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sR - tI (o1r)
        } else {
            vadd(sc0 + 0U,   workR + 384U, workI + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tR + sI (o0r)
            vsub(sc0 + 128U, workI + 256U, workR + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sI - tR (o1i)
            vsub(sc2 + 0U,   workI + 384U, workR + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // tI - sR (o0i)
            vadd(sc2 + 128U, workR + 256U, workI + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); // sR + tI (o1r)
        }
        PipeBarrier<PIPE_V>();

        vmuls(sc2 + 320U, sc0 + 0U, 0.7071067811865475244f, 4U, 1U, 1U, 8U, 8U); // o0r(320,O), o1i(448,O) in S1
        vmuls(sc0 + 256U, sc2 + 0U, 0.7071067811865475244f, 4U, 1U, 1U, 8U, 8U); // o0i(256,E), o1r(384,E) in S0
        PipeBarrier<PIPE_V>();

        vadd(reB + 0U,   workR + 0U, sc2 + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reB + 256U, workR + 0U, sc2 + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 0U,   workI + 0U, sc0 + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 256U, workI + 0U, sc0 + 256U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE != 0U) {
            vsub(reB + 128U, workR + 128U, sc2 + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(reB + 384U, workR + 128U, sc2 + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(imB + 128U, workI + 128U, sc0 + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(imB + 384U, workI + 128U, sc0 + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vadd(reB + 128U, workR + 128U, sc2 + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(reB + 384U, workR + 128U, sc2 + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(imB + 128U, workI + 128U, sc0 + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(imB + 384U, workI + 128U, sc0 + 384U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();


        vmul(sc2 + 64U, reB + 0U, twVRe, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(sc0 + 0U,  imB + 0U, twVIm, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(imA + 0U,  reB + 0U, twVIm, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(reA + 0U,  imB + 0U, twVRe, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vsub(reB + 0U, sc2 + 64U, sc0 + 0U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 0U, imA + 0U,  reA + 0U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }


    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL); // 32
    vadd(workR + 0U,   reB + 0U,  reB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workR + 384U, reB + 0U,  reB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workR + 192U, reB + 32U, reB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workR + 512U, reB + 32U, reB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workI + 0U,   imB + 0U,  imB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workI + 384U, imB + 0U,  imB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workI + 192U, imB + 32U, imB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workI + 512U, imB + 32U, imB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    PipeBarrier<PIPE_V>();

    vadd(reA + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(reA + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imA + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(imA + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(reA + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(reA + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imA + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imA + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reA + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reA + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imA + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imA + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t v = 0U; v < 4U; ++v) {
            src[2U * v + 0U]      = base + 4ULL * (kReA + 8U * v);
            src[2U * v + 1U]      = base + 4ULL * (kImA + 8U * v);
            src[8U + 2U * v + 0U] = base + 4ULL * (kReA + 32U + 8U * v);
            src[8U + 2U * v + 1U] = base + 4ULL * (kImA + 32U + 8U * v);
        }
        #pragma unroll
        for (uint32_t u = 0U; u < 8U; ++u) {
            dst[2U * u + 0U] = base + 4ULL * (kWorkR + 8U * u);
            dst[2U * u + 1U] = base + 4ULL * (kWorkR + 64U + 8U * u);
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 8U, 16U, 8U});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void*)yPtr, (__ubuf__ void*)(ubPtr + kWorkR), 0, 16U, 8U, 0U, 8U);
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((always_inline)) void RunNative16x32Radix4(GM_ADDR x, GM_ADDR y, uint32_t block)
{
    constexpr uint32_t halfWords = 1024U;
    constexpr uint32_t kReA = 0U, kReB = 1088U, kSc0 = 2176U;
    constexpr uint32_t kImA = 16448U, kImB = 17472U, kSc2 = 18560U;
    constexpr uint32_t kWorkR = 32768U, kWorkI = 34112U;
    constexpr uint32_t kTwHRe = 35840U, kTwHIm = 36352U, kTwVRe = 36864U, kTwVIm = 37376U;
    constexpr uint32_t ubWords = 38400U;
    const uint64_t offset = static_cast<uint64_t>(block) * halfWords;

    LocalTensor<float> ub(TPosition::VECCALC, 0U, ubWords);
    __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + kReB), (__gm__ void*)(reinterpret_cast<__gm__ float*>(x) + offset), 0, 1U, 128U, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ICachePreLoad(5);
    set_atomic_none();
    set_mask_norm();
    const uint64_t base = reinterpret_cast<uint64_t>(ubPtr);
    __ubuf__ float* reA = ubPtr + kReA;   __ubuf__ float* reB = ubPtr + kReB;   __ubuf__ float* sc0 = ubPtr + kSc0;
    __ubuf__ float* imA = ubPtr + kImA;   __ubuf__ float* imB = ubPtr + kImB;   __ubuf__ float* sc2 = ubPtr + kSc2;
    __ubuf__ float* workR = ubPtr + kWorkR; __ubuf__ float* workI = ubPtr + kWorkI;
    __ubuf__ float* twHRe = ubPtr + kTwHRe; __ubuf__ float* twHIm = ubPtr + kTwHIm;
    __ubuf__ float* twVRe = ubPtr + kTwVRe; __ubuf__ float* twVIm = ubPtr + kTwVIm;


    constexpr float sgn = (INVERSE != 0U) ? 1.0f : -1.0f;
    constexpr float invS = (INVERSE != 0U) ? 0x1p-9f : 1.0f;
    set_vector_mask(0ULL, 0x000000000000FFFFULL); // 16
    vector_dup(twHRe + 0U,   1.0f,                  3, 1, 1, 16, 0);
    vector_dup(twHRe + 16U,  0x1.f6297c0000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 32U,  0x1.d906bc0000000p-1f, 2, 1, 1, 14, 0);
    vector_dup(twHRe + 48U,  0x1.a9b6620000000p-1f, 2, 1, 1, 28, 0);
    vector_dup(twHRe + 64U,  0x1.6a09e60000000p-1f, 2, 1, 1, 12, 0);
    vector_dup(twHRe + 80U,  0x1.1c73b40000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 96U,  0x1.87de2a0000000p-2f, 2, 1, 1, 10, 0);
    vector_dup(twHRe + 288U, 0x1.87de2a0000000p-2f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 112U, 0x1.8f8b840000000p-3f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 192U, 0.0f,                  1, 1, 1, 2,  0);
    vector_dup(twHRe + 208U,-0x1.87de2a0000000p-2f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 224U,-0x1.6a09e60000000p-1f, 2, 1, 1, 12, 0);
    vector_dup(twHRe + 240U,-0x1.d906bc0000000p-1f, 2, 1, 1, 14, 0);
    vector_dup(twHRe + 304U,-0x1.8f8b840000000p-3f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 336U,-0x1.f6297c0000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHRe + 368U,-0x1.1c73b40000000p-1f, 1, 1, 1, 2,  0);
    vector_dup(twHIm + 0U,   0.0f,                  3, 1, 1, 16, 0);
    vector_dup(twHIm + 16U,  static_cast<float>(sgn * 0x1.8f8b840000000p-3f), 2, 1, 1, 40, 0);
    vector_dup(twHIm + 32U,  static_cast<float>(sgn * 0x1.87de2a0000000p-2f), 2, 1, 1, 14, 0);
    vector_dup(twHIm + 240U, static_cast<float>(sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 2,  0);
    vector_dup(twHIm + 48U,  static_cast<float>(sgn * 0x1.1c73b40000000p-1f), 2, 1, 1, 28, 0);
    vector_dup(twHIm + 64U,  static_cast<float>(sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twHIm + 224U, static_cast<float>(sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twHIm + 80U,  static_cast<float>(sgn * 0x1.a9b6620000000p-1f), 1, 1, 1, 2,  0);
    vector_dup(twHIm + 96U,  static_cast<float>(sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 10, 0);
    vector_dup(twHIm + 208U, static_cast<float>(sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 10, 0);
    vector_dup(twHIm + 112U, static_cast<float>(sgn * 0x1.f6297c0000000p-1f), 2, 1, 1, 24, 0);
    vector_dup(twHIm + 192U, static_cast<float>(sgn * 1.0f),                  1, 1, 1, 2,  0);
    vector_dup(twHIm + 352U, static_cast<float>(-sgn * 0x1.87de2a0000000p-2f),1, 1, 1, 2,  0);
    vector_dup(twHIm + 368U, static_cast<float>(-sgn * 0x1.a9b6620000000p-1f),1, 1, 1, 2,  0);

    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL); // 32
    vector_dup(twVRe + 0U,   static_cast<float>(invS * 1.0f),                  3, 1, 1, 16, 0);
    vector_dup(twVRe + 32U,  static_cast<float>(invS * 0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
    vector_dup(twVRe + 64U,  static_cast<float>(invS * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twVRe + 96U,  static_cast<float>(invS * 0x1.87de2a0000000p-2f), 2, 1, 1, 24, 0);
    vector_dup(twVRe + 192U, 0.0f,                                             1, 1, 1, 4,  0);
    vector_dup(twVRe + 224U, static_cast<float>(invS *-0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twVRe + 352U, static_cast<float>(invS *-0x1.d906bc0000000p-1f), 1, 1, 1, 4,  0);
    vector_dup(twVIm + 0U,   0.0f,                                             3, 1, 1, 16, 0);
    vector_dup(twVIm + 32U,  static_cast<float>(invS * sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
    vector_dup(twVIm + 64U,  static_cast<float>(invS * sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twVIm + 224U, static_cast<float>(invS * sgn * 0x1.6a09e60000000p-1f), 2, 1, 1, 12, 0);
    vector_dup(twVIm + 96U,  static_cast<float>(invS * sgn * 0x1.d906bc0000000p-1f), 2, 1, 1, 24, 0);
    vector_dup(twVIm + 192U, static_cast<float>(invS * sgn * 1.0f),                  1, 1, 1, 4,  0);
    vector_dup(twVIm + 352U, static_cast<float>(invS *-sgn * 0x1.87de2a0000000p-2f), 1, 1, 1, 4,  0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(workR), reinterpret_cast<__ubuf__ uint32_t*>(reB), 16U, 1U, 1U, 9U, 8U);
    PipeBarrier<PIPE_V>();


    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t r = 0U; r < 16U; ++r) { src[r] = base + 4ULL * (kWorkR + 72U * r); }
        #pragma unroll
        for (uint32_t q = 0U; q < 4U; ++q) {
            dst[4U * q + 0U] = base + 4ULL * (kReA + 16U * q);
            dst[4U * q + 1U] = base + 4ULL * (kReA + 16U * q + 8U);
            dst[4U * q + 2U] = base + 4ULL * (kImA + 16U * q);
            dst[4U * q + 3U] = base + 4ULL * (kImA + 16U * q + 8U);
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 8U, 10U, 1U});
    }
    PipeBarrier<PIPE_V>();


    vadd(workR + 0U,   reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workR + 384U, reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workR + 192U, reA + 160U, reA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workR + 512U, reA + 160U, reA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workI + 0U,   imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workI + 384U, imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vadd(workI + 192U, imA + 160U, imA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    vsub(workI + 512U, imA + 160U, imA + 480U, 2U, 1U, 1U, 1U, 8U, 10U, 10U);
    PipeBarrier<PIPE_V>();

    vadd(reB + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(reB + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(imB + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    vmul(sc2 + 64U, reB + 128U, twHRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(sc0 + 0U,  imB + 128U, twHIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(imA + 0U,  reB + 128U, twHIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(reA + 0U,  imB + 128U, twHRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vsub(reB + 128U, sc2 + 64U, sc0 + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 128U, imA + 0U,  reA + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();


    vadd(workR + 0U,   reB + 0U, reB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vsub(workR + 256U, reB + 0U, reB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vadd(workI + 0U,   imB + 0U, imB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    vsub(workI + 256U, imB + 0U, imB + 64U, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* es1i = sc0 + 0U;   __ubuf__ float* ed1r = sc0 + 128U; __ubuf__ float* p1   = sc0 + 256U; __ubuf__ float* q3   = sc0 + 320U;
    __ubuf__ float* es0r = sc0 + 448U; __ubuf__ float* ed0r = sc0 + 576U; __ubuf__ float* os0r = sc0 + 704U; __ubuf__ float* od0r = sc0 + 832U;
    __ubuf__ float* es1r = sc2 + 0U;   __ubuf__ float* ed1i = sc2 + 128U; __ubuf__ float* q1   = sc2 + 256U; __ubuf__ float* p3   = sc2 + 320U;
    __ubuf__ float* es0i = sc2 + 448U; __ubuf__ float* ed0i = sc2 + 576U; __ubuf__ float* os0i = sc2 + 704U; __ubuf__ float* od0i = sc2 + 832U;

    set_vector_mask(0ULL, 0x000000000000FFFFULL); // 16
    vadd(es0r, workR + 0U,  workR + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed0r, workR + 0U,  workR + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es1r, workR + 16U, workR + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed1r, workR + 16U, workR + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es0i, workI + 0U,  workI + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed0i, workI + 0U,  workI + 32U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    vadd(es1i, workI + 16U, workI + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(ed1i, workI + 16U, workI + 48U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(os0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(od0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(os0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(od0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(p1,   workR + 272U, workI + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(q1,   workI + 272U, workR + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(p3,   workR + 304U, workI + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(q3,   workR + 304U, workI + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    } else {
        vadd(os0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(od0r, workR + 256U, workI + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(os0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(od0i, workI + 256U, workR + 288U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vadd(p1,   workR + 272U, workI + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vsub(q1,   workI + 272U, workR + 272U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
        vsub(p3,   workI + 304U, workR + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U); vadd(q3,   workI + 304U, workR + 304U, 4U, 1U, 1U, 1U, 2U, 8U, 8U);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    PipeBarrier<PIPE_V>();

    if constexpr (INVERSE != 0U) {
        vsub(reB + 0U,   p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(imB + 128U, p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 0U,   q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(reB + 128U, q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reB + 0U,   p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(imB + 128U, p1, p3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 0U,   q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(reB + 128U, q1, q3, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    vadd(workR + 0U * 72U, es0r, es1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 4U * 72U, es0r, es1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 0U * 72U, es0i, es1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 4U * 72U, es0i, es1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vadd(workR + 6U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 2U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 2U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 6U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(workR + 2U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 6U * 72U, ed0r, ed1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 6U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 2U * 72U, ed0i, ed1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();

    vmuls(sc2 + 0U,   reB + 0U,   0.7071067811865475244f, 2U, 1U, 1U, 16U, 16U);
    vmuls(sc0 + 0U,   imB + 0U,   0.7071067811865475244f, 2U, 1U, 1U, 16U, 16U);
    PipeBarrier<PIPE_V>();

    vadd(workR + 1U * 72U, os0r, sc2 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 5U * 72U, os0r, sc2 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 1U * 72U, os0i, sc0 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 5U * 72U, os0i, sc0 + 0U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vadd(workR + 7U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 3U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 3U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 7U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(workR + 3U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workR + 7U * 72U, od0r, sc2 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(workI + 7U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(workI + 3U * 72U, od0i, sc0 + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t sR[16], dR[16], sI[16], dI[16];
        #pragma unroll
        for (uint32_t u = 0U; u < 8U; ++u) {
            sR[u]      = base + 4ULL * (kWorkR + 72U * u);
            sR[8U + u] = base + 4ULL * (kWorkR + 72U * u + 8U);
            sI[u]      = base + 4ULL * (kWorkI + 72U * u);
            sI[8U + u] = base + 4ULL * (kWorkI + 72U * u + 8U);
        }
        #pragma unroll
        for (uint32_t col = 0U; col < 8U; ++col) {
            dR[2U * col]      = base + 4ULL * (kReA + 32U * col);
            dR[2U * col + 1U] = base + 4ULL * (kReA + 320U + 32U * col);
            dI[2U * col]      = base + 4ULL * (kImA + 32U * col);
            dI[2U * col + 1U] = base + 4ULL * (kImA + 320U + 32U * col);
        }
        TransDataTo5HD<float>(dR, sR, TransDataTo5HDParams{false, false, 4U, 1U, 2U});
        TransDataTo5HD<float>(dI, sI, TransDataTo5HDParams{false, false, 4U, 1U, 2U});
    }
    PipeBarrier<PIPE_V>();


    vadd(workR + 0U,   reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(workR + 384U, reA + 0U,   reA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workR + 192U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(workR + 512U, reA + 128U, reA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 0U,   imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(workI + 384U, imA + 0U,   imA + 320U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(workI + 192U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(workI + 512U, imA + 128U, imA + 448U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    vadd(reB + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(reB + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(imB + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reB + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reB + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imB + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imB + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    vmul(sc2 + 64U, reB + 128U, twVRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(sc0 + 0U,  imB + 128U, twVIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(imA + 0U,  reB + 128U, twVIm, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(reA + 0U,  imB + 128U, twVRe, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vmuls(reB + 0U, reB + 0U, 0x1p-9f, 2U, 1U, 1U, 8U, 8U);
        vmuls(imB + 0U, imB + 0U, 0x1p-9f, 2U, 1U, 1U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();
    vsub(reB + 128U, sc2 + 64U, sc0 + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imB + 128U, imA + 0U,  reA + 0U, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();


    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL); // 32
    vadd(workR + 0U,   reB + 0U,  reB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workR + 384U, reB + 0U,  reB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workR + 192U, reB + 32U, reB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workR + 512U, reB + 32U, reB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workI + 0U,   imB + 0U,  imB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workI + 384U, imB + 0U,  imB + 64U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vadd(workI + 192U, imB + 32U, imB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    vsub(workI + 512U, imB + 32U, imB + 96U, 4U, 1U, 1U, 1U, 4U, 16U, 16U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); // 64
    PipeBarrier<PIPE_V>();

    vadd(reA + 0U,   workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(reA + 256U, workR + 0U, workR + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(imA + 0U,   workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(imA + 256U, workI + 0U, workI + 192U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    if constexpr (INVERSE != 0U) {
        vsub(reA + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(reA + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imA + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imA + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        vadd(reA + 128U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(reA + 384U, workR + 384U, workI + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(imA + 128U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(imA + 384U, workI + 384U, workR + 512U, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    PipeBarrier<PIPE_V>();


    {
        uint64_t src[16], dst[16];
        #pragma unroll
        for (uint32_t v = 0U; v < 4U; ++v) {
            src[2U * v + 0U]      = base + 4ULL * (kReA + 8U * v);
            src[2U * v + 1U]      = base + 4ULL * (kImA + 8U * v);
            src[8U + 2U * v + 0U] = base + 4ULL * (kReA + 32U + 8U * v);
            src[8U + 2U * v + 1U] = base + 4ULL * (kImA + 32U + 8U * v);
        }
        #pragma unroll
        for (uint32_t u = 0U; u < 8U; ++u) {
            dst[2U * u + 0U] = base + 4ULL * (kWorkR + 8U * u);
            dst[2U * u + 1U] = base + 4ULL * (kWorkR + 64U + 8U * u);
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 8U, 16U, 8U});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void*)(reinterpret_cast<__gm__ float*>(y) + offset), (__ubuf__ void*)(ubPtr + kWorkR), 0, 1U, 128U, 0U, 0U);
}

template<uint32_t INVERSE>
class KernelFourierNative8x8x8Case8 {
    static constexpr uint32_t kHalfGap = 64U;
    static constexpr uint32_t kHiOff = 2048U + kHalfGap; // 2112 floats
    static constexpr uint32_t kPlanePitch = 4160U;       // 2048 + 64 + 2048 (ODD relative to base)
    static constexpr uint32_t kEvenImPitch = 4224U;      // 33 * 128 (EVEN relative to base)
    static constexpr uint32_t kSkewImPitch = 4168U;      // +8 floats (+1 bank group) for 8/16 Axis dstT
    static constexpr uint32_t kSt2Q0Pitch = 576U;        // 256 + 64 + 256 per q0 for Stage 2
    static constexpr uint32_t kSt3Q1Pitch = 640U;        // 80 blocks (dB=2, dR=9 -> 0 bg_cflt, 0 rrSS in Stage 3!)
    static constexpr uint32_t kSt3ImPitch = 5184U;       // 8 * 640 + 64 (ODD)
    static constexpr uint32_t kSt2ImPitch = 4672U;       // 8 * 576 + 64 (ODD relative to kBufB)


    static constexpr uint32_t kBufA       = 0U;          // SLICE 0 [0, 8448): EVEN
    static constexpr uint32_t kW512Exp    = 8512U;       // SLICE 0 [8512, 15680): ODD!

    static constexpr uint32_t kBufB       = 16384U;      // SLICE 1 [16384, 25728): EVEN
    static constexpr uint32_t kW64Alt = 30592U;
    static constexpr uint32_t kW64Exp     = 26816U;      // SLICE 1 [26816, 27840): ODD!
    static constexpr uint32_t kW64ExpEven = 27904U;      // SLICE 1 [27904, 28928): EVEN
    static constexpr uint32_t kMetaSeeds  = 28928U;      // SLICE 1 [28928, 30288): EVEN

    static constexpr uint32_t kBufC       = 32768U;      // SLICE 2 [32768, 41472): EVEN
    static constexpr uint32_t kTmp1       = 32768U;      // EVEN
    static constexpr uint32_t kTmp2       = 36416U;      // ODD
    static constexpr uint32_t kTmp3       = 40064U;      // EVEN
    static constexpr uint32_t kTmp4       = 43712U;      // ODD
    static constexpr uint32_t kUbWords    = 47360U;      // 189,440 B (185.0 KiB <= 192 KiB)

    static constexpr uint32_t kWaveHiOff       = 1088U;
    static constexpr uint32_t kWavePlanePitch  = 2112U;
    static constexpr uint32_t kWaveEvenImPitch = 2176U;
    static constexpr uint32_t kWaveQtrPitch    = 576U;
    static constexpr uint32_t kWaveScratchR    = 8192U;  // SLICE 0 [8192, 9536): EVEN
    static constexpr uint32_t kWaveScratchI    = 9600U;  // SLICE 0 [9600, 10944): EVEN
    static constexpr uint32_t kW32RR           = 20736U; // SLICE 1 EVEN
    static constexpr uint32_t kW32II           = 22080U; // SLICE 1 ODD
    static constexpr uint32_t kW32RI           = 23424U; // SLICE 1 EVEN
    static constexpr uint32_t kW32IR           = 24768U; // SLICE 1 ODD
    static constexpr uint32_t kW32CrO          = 37440U; // SLICE 2 ODD
    static constexpr uint32_t kW32CiO          = 38848U; // SLICE 2 ODD

    __aicore__ inline void DeinterleaveWave(uint64_t ubBase, uint32_t waveIdx)
    {
        #pragma unroll
        for (uint32_t halfU = 0U; halfU < 2U; ++halfU) {
            const uint32_t srcBase = waveIdx * 4096U + halfU * 2048U;
            const uint32_t dstBase = halfU * kWaveHiOff;
            uint64_t srcD[16], dstD[16];
            #pragma unroll
            for (uint32_t b = 0U; b < 16U; ++b) { srcD[b] = ubBase + 4ULL * (srcBase + 8U * b); }
            #pragma unroll
            for (uint32_t m = 0U; m < 4U; ++m) {
                dstD[4U * m + 0U] = ubBase + 4ULL * (kBufB + dstBase + 8U * m);
                dstD[4U * m + 1U] = ubBase + 4ULL * (kBufB + dstBase + 32U + 8U * m);
                dstD[4U * m + 2U] = ubBase + 4ULL * (kBufB + kWavePlanePitch + dstBase + 8U * m);
                dstD[4U * m + 3U] = ubBase + 4ULL * (kBufB + kWavePlanePitch + dstBase + 32U + 8U * m);
            }
            TransDataTo5HD<float>(dstD, srcD, TransDataTo5HDParams{false, false, 16U, 8U, 16U});
        }
    }

    __aicore__ inline void Fft8DifNaturalWave512(
        __ubuf__ float* outRe, __ubuf__ float* outIm,
        __ubuf__ float* inRe, __ubuf__ float* inIm,
        __ubuf__ float* slotRe, __ubuf__ float* slotIm, __ubuf__ float* scratch)
    {
        __ubuf__ float* er0 = scratch + 0U;    __ubuf__ float* er1 = scratch + 576U;
        __ubuf__ float* ei0 = scratch + 1152U; __ubuf__ float* ei1 = scratch + 1728U;
        __ubuf__ float* dr  = scratch + 2304U; __ubuf__ float* di  = scratch + 3520U;

        vadd(er0,        inRe,        inRe + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(er1,        inRe + 512U, inRe + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dr,         inRe,        inRe + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dr + 512U,  inRe + 512U, inRe + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(ei0,        inIm,        inIm + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(ei1,        inIm + 512U, inIm + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(di,         inIm,        inIm + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(di + 512U,  inIm + 512U, inIm + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* es0r = slotRe + 0U;    __ubuf__ float* ed0r = slotRe + 256U;
        __ubuf__ float* es0i = slotRe + 512U;  __ubuf__ float* ed0i = slotRe + 768U;
        __ubuf__ float* os0r = slotRe + 1024U; __ubuf__ float* od0r = slotRe + 1280U;
        __ubuf__ float* u1r  = slotRe + 1536U; __ubuf__ float* u1i  = slotRe + 1792U;
        __ubuf__ float* es1r = slotIm + 0U;    __ubuf__ float* ed1r = slotIm + 256U;
        __ubuf__ float* es1i = slotIm + 512U;  __ubuf__ float* ed1i = slotIm + 768U;
        __ubuf__ float* os0i = slotIm + 1024U; __ubuf__ float* od0i = slotIm + 1280U;
        __ubuf__ float* u3r  = slotIm + 1536U; __ubuf__ float* u3i  = slotIm + 1792U;

        vadd(es0r, er0,        er1,        4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(ed0r, er0,        er1,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es1r, er0 + 256U, er1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(ed1r, er0 + 256U, er1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es0i, ei0,        ei1,        4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(ed0i, ei0,        ei1,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es1i, ei0 + 256U, ei1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(ed1i, ei0 + 256U, ei1 + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(os0r, dr,        di + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(od0r, dr,        di + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(os0i, di,        dr + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(od0i, di,        dr + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u1r,  dr + 256U, di + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(u1i,  di + 256U, dr + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u3r,  di + 768U, dr + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u3i,  dr + 768U, di + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(os0r, dr,        di + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(od0r, dr,        di + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(os0i, di,        dr + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(od0i, di,        dr + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u1r,  dr + 256U, di + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u1i,  di + 256U, dr + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u3r,  di + 768U, dr + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(u3i,  dr + 768U, di + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1rIn = scratch + 0U;   __ubuf__ float* od1iIn = scratch + 256U;
        __ubuf__ float* od1rIn = scratch + 512U; __ubuf__ float* os1iIn = scratch + 768U;
        vadd(outRe + 0U * 512U, es0r, es1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(outRe + 4U * 512U, es0r, es1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vadd(outIm + 0U * 512U, es0i, es1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(outIm + 4U * 512U, es0i, es1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(outRe + 2U * 512U, ed0r, ed1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outRe + 6U * 512U, ed0r, ed1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outIm + 2U * 512U, ed0i, ed1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outIm + 6U * 512U, ed0i, ed1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(os1rIn, u1r, u3r, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(od1rIn, u1r, u3r, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(os1iIn, u1i, u3i, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(od1iIn, u1i, u3i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(outRe + 2U * 512U, ed0r, ed1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outRe + 6U * 512U, ed0r, ed1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outIm + 2U * 512U, ed0i, ed1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outIm + 6U * 512U, ed0i, ed1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(os1rIn, u1r, u3r, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(od1rIn, u1r, u3r, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(os1iIn, u1i, u3i, 4U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(od1iIn, u1i, u3i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1r = slotIm + 0U;   __ubuf__ float* od1i = slotIm + 256U;
        __ubuf__ float* od1r = slotRe + 0U;   __ubuf__ float* os1i = slotRe + 256U;
        vmuls(os1r, os1rIn, 0.7071067811865475244f, 8U, 1U, 1U, 8U, 8U);
        vmuls(od1r, od1rIn, 0.7071067811865475244f, 8U, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(outRe + 1U * 512U, os0r, os1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(outRe + 5U * 512U, os0r, os1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vadd(outIm + 1U * 512U, os0i, os1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(outIm + 5U * 512U, os0i, os1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(outRe + 3U * 512U, od0r, od1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outRe + 7U * 512U, od0r, od1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outIm + 3U * 512U, od0i, od1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outIm + 7U * 512U, od0i, od1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        } else {
            vsub(outRe + 3U * 512U, od0r, od1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outRe + 7U * 512U, od0r, od1i, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vadd(outIm + 3U * 512U, od0i, od1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
            vsub(outIm + 7U * 512U, od0i, od1r, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProducerFft32DifWave512(__ubuf__ float* ubPtr, uint32_t waveIdx)
    {
        __ubuf__ float* planeRe = ubPtr + kBufB;
        __ubuf__ float* planeIm = ubPtr + kBufB + kWavePlanePitch;
        __ubuf__ float* scratch = ubPtr + kBufC;
        __ubuf__ float* s0r = scratch + 0U * kWaveQtrPitch; __ubuf__ float* s1r = scratch + 1U * kWaveQtrPitch;
        __ubuf__ float* d0r = scratch + 2U * kWaveQtrPitch; __ubuf__ float* d1i = scratch + 3U * kWaveQtrPitch;
        __ubuf__ float* s0i = scratch + 4U * kWaveQtrPitch; __ubuf__ float* s1i = scratch + 5U * kWaveQtrPitch;
        __ubuf__ float* d0i = scratch + 6U * kWaveQtrPitch; __ubuf__ float* d1r = scratch + 7U * kWaveQtrPitch;

        vadd(s0r, planeRe,        planeRe + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d0r, planeRe,        planeRe + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(s1r, planeRe + 512U, planeRe + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d1r, planeRe + 512U, planeRe + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(s0i, planeIm,        planeIm + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d0i, planeIm,        planeIm + kWaveHiOff,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(s1i, planeIm + 512U, planeIm + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d1i, planeIm + 512U, planeIm + kWaveHiOff + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* stage2Re = ubPtr + kBufB;
        __ubuf__ float* stage2Im = ubPtr + kBufB + kWaveEvenImPitch;
        vadd(stage2Re,              s0r,        s1r,        4U, 1U, 1U, 1U, 32U, 8U, 8U);
        vadd(stage2Re + kWaveHiOff, s0r + 256U, s1r + 256U, 4U, 1U, 1U, 1U, 32U, 8U, 8U);
        vadd(stage2Im,              s0i,        s1i,        4U, 1U, 1U, 1U, 32U, 8U, 8U);
        vadd(stage2Im + kWaveHiOff, s0i + 256U, s1i + 256U, 4U, 1U, 1U, 1U, 32U, 8U, 8U);
        vsub(stage2Re + 128U, s0r, s1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(stage2Im + 128U, s0i, s1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U);

        __ubuf__ float* u1r = ubPtr + kWaveScratchR;        __ubuf__ float* u2r = ubPtr + kWaveScratchR + 448U; __ubuf__ float* u3r = ubPtr + kWaveScratchR + 896U;
        __ubuf__ float* u1i = ubPtr + kWaveScratchI;        __ubuf__ float* u2i = ubPtr + kWaveScratchI + 448U; __ubuf__ float* u3i = ubPtr + kWaveScratchI + 896U;
        vsub(u2r, s0r + 64U, s1r + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(u2i, s0i + 64U, s1i + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(stage2Re + 64U,  d0r, d1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(stage2Im + 64U,  d0i, d1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(stage2Re + 192U, d0r, d1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(stage2Im + 192U, d0i, d1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u1r, d0r + 64U, d1i + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u1i, d0i + 64U, d1r + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u3r, d0r + 64U, d1i + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u3i, d0i + 64U, d1r + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(stage2Re + 64U,  d0r, d1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vadd(stage2Im + 64U,  d0i, d1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(stage2Re + 192U, d0r, d1i, 1U, 1U, 1U, 1U, 8U, 8U, 8U); vsub(stage2Im + 192U, d0i, d1r, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u1r, d0r + 64U, d1i + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u1i, d0i + 64U, d1r + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u3r, d0r + 64U, d1i + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u3i, d0i + 64U, d1r + 64U, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        vmul(ubPtr + kW32RR, ubPtr + kWaveScratchR, ubPtr + kW32CrO, 21U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(ubPtr + kW32II, ubPtr + kWaveScratchI, ubPtr + kW32CiO, 21U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(ubPtr + kW32RI, ubPtr + kWaveScratchR, ubPtr + kW32CiO, 21U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(ubPtr + kW32IR, ubPtr + kWaveScratchI, ubPtr + kW32CrO, 21U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        #pragma unroll
        for (uint32_t qi = 0U; qi < 3U; ++qi) {
            const uint32_t q = qi + 1U;
            const uint32_t off = qi * 448U;
            vsub(stage2Re + 256U + q * 64U,       ubPtr + kW32RR + off,        ubPtr + kW32II + off,        3U, 1U, 1U, 1U, 32U, 8U, 8U);
            vsub(stage2Re + kWaveHiOff + q * 64U, ubPtr + kW32RR + off + 192U, ubPtr + kW32II + off + 192U, 4U, 1U, 1U, 1U, 32U, 8U, 8U);
            vadd(stage2Im + 256U + q * 64U,       ubPtr + kW32RI + off,        ubPtr + kW32IR + off,        3U, 1U, 1U, 1U, 32U, 8U, 8U);
            vadd(stage2Im + kWaveHiOff + q * 64U, ubPtr + kW32RI + off + 192U, ubPtr + kW32IR + off + 192U, 4U, 1U, 1U, 1U, 32U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t pubBase = waveIdx * 4096U;
        Fft8DifNaturalWave512(ubPtr + pubBase, ubPtr + pubBase + 64U, stage2Re, stage2Im, stage2Re, stage2Im + 64U, scratch);
    }

    template<uint32_t OUT_STRIDE, uint32_t WIDTH = 512U>
    __aicore__ inline void Fft8Stages234(
        __ubuf__ float* outRe, __ubuf__ float* outIm,
        __ubuf__ float* slotRe, __ubuf__ float* slotIm, __ubuf__ float* scratch)
    {
        __ubuf__ float* er0 = scratch + 0U;    __ubuf__ float* er1 = scratch + (2U * WIDTH + 64U);
        __ubuf__ float* ei0 = scratch + (4U * WIDTH + 128U); __ubuf__ float* ei1 = scratch + (6U * WIDTH + 192U);
        __ubuf__ float* dr  = scratch + (8U * WIDTH + 256U); __ubuf__ float* di  = scratch + (12U * WIDTH + 320U);

        __ubuf__ float* es0r = slotRe + 0U;    __ubuf__ float* ed0r = slotRe + (1U * WIDTH);
        __ubuf__ float* es0i = slotRe + (2U * WIDTH); __ubuf__ float* ed0i = slotRe + (3U * WIDTH);
        __ubuf__ float* os0r = slotRe + (4U * WIDTH); __ubuf__ float* od0r = slotRe + (5U * WIDTH);
        __ubuf__ float* u1r  = slotRe + (6U * WIDTH); __ubuf__ float* u1i  = slotRe + (7U * WIDTH);
        __ubuf__ float* es1r = slotIm + 0U;    __ubuf__ float* ed1r = slotIm + (1U * WIDTH);
        __ubuf__ float* es1i = slotIm + (2U * WIDTH); __ubuf__ float* ed1i = slotIm + (3U * WIDTH);
        __ubuf__ float* os0i = slotIm + (4U * WIDTH); __ubuf__ float* od0i = slotIm + (5U * WIDTH);
        __ubuf__ float* u3r  = slotIm + (6U * WIDTH); __ubuf__ float* u3i  = slotIm + (7U * WIDTH);

        vadd(es0r, er0,        er1,        WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(ed0r, er0,        er1,        WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es1r, er0 + (1U * WIDTH), er1 + (1U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(ed1r, er0 + (1U * WIDTH), er1 + (1U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es0i, ei0,        ei1,        WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(ed0i, ei0,        ei1,        WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(es1i, ei0 + (1U * WIDTH), ei1 + (1U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(ed1i, ei0 + (1U * WIDTH), ei1 + (1U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);

        if constexpr (INVERSE == 0U) {
            vadd(os0r, dr,         di + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(od0r, dr,         di + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(os0i, di,         dr + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(od0i, di,         dr + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u1r,  dr + (1U * WIDTH),  di + (1U * WIDTH),  WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u1i,  di + (1U * WIDTH),  dr + (1U * WIDTH),  WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u3r,  di + (3U * WIDTH), dr + (3U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u3i,  dr + (3U * WIDTH), di + (3U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(os0r, dr,         di + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(od0r, dr,         di + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(os0i, di,         dr + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(od0i, di,         dr + (2U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u1r,  dr + (1U * WIDTH),  di + (1U * WIDTH),  WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u1i,  dr + (1U * WIDTH),  di + (1U * WIDTH),  WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(u3r,  dr + (3U * WIDTH), di + (3U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(u3i,  dr + (3U * WIDTH), di + (3U * WIDTH), WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1rIn = scratch + 0U;    __ubuf__ float* od1iIn = scratch + (1U * WIDTH);
        __ubuf__ float* od1rIn = scratch + (2U * WIDTH); __ubuf__ float* os1iIn = scratch + (3U * WIDTH);

        vadd(outRe + 0U * OUT_STRIDE, es0r, es1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outRe + 4U * OUT_STRIDE, es0r, es1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 0U * OUT_STRIDE, es0i, es1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 4U * OUT_STRIDE, es0i, es1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(outRe + 2U * OUT_STRIDE, ed0r, ed1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outRe + 6U * OUT_STRIDE, ed0r, ed1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outIm + 2U * OUT_STRIDE, ed0i, ed1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outIm + 6U * OUT_STRIDE, ed0i, ed1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(os1rIn, u1r, u3r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(od1rIn, u1r, u3r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(os1iIn, u1i, u3i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(od1iIn, u1i, u3i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(outRe + 2U * OUT_STRIDE, ed0r, ed1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outRe + 6U * OUT_STRIDE, ed0r, ed1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outIm + 2U * OUT_STRIDE, ed0i, ed1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outIm + 6U * OUT_STRIDE, ed0i, ed1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(os1rIn, u1r, u3r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(od1rIn, u1r, u3r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(os1iIn, u1i, u3i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(od1iIn, u1i, u3i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1r = slotIm + 0U; __ubuf__ float* od1i = slotIm + (1U * WIDTH);
        __ubuf__ float* od1r = slotRe + 0U; __ubuf__ float* os1i = slotRe + (1U * WIDTH);
        vmuls(os1r, os1rIn, 0.7071067811865475244f, WIDTH / 32U, 1U, 1U, 8U, 8U);
        vmuls(od1r, od1rIn, 0.7071067811865475244f, WIDTH / 32U, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(outRe + 1U * OUT_STRIDE, os0r, os1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outRe + 5U * OUT_STRIDE, os0r, os1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(outIm + 1U * OUT_STRIDE, os0i, os1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(outIm + 5U * OUT_STRIDE, os0i, os1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        if constexpr (INVERSE == 0U) {
            vadd(outRe + 3U * OUT_STRIDE, od0r, od1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outRe + 7U * OUT_STRIDE, od0r, od1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outIm + 3U * OUT_STRIDE, od0i, od1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outIm + 7U * OUT_STRIDE, od0i, od1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            vsub(outRe + 3U * OUT_STRIDE, od0r, od1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outRe + 7U * OUT_STRIDE, od0r, od1i, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vadd(outIm + 3U * OUT_STRIDE, od0i, od1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(outIm + 7U * OUT_STRIDE, od0i, od1r, WIDTH / 64U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
    }

    template<uint32_t OUT_STRIDE, uint32_t WIDTH = 512U>
    __aicore__ inline void Fft8DifNatural(
        __ubuf__ float* outRe, __ubuf__ float* outIm,
        __ubuf__ float* inRe, __ubuf__ float* inIm,
        __ubuf__ float* slotRe, __ubuf__ float* slotIm, __ubuf__ float* scratch)
    {
        vadd(scratch + 0U,    inRe,         inRe + (4U * WIDTH + 64U),         WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(scratch + (2U * WIDTH + 64U), inRe + (2U * WIDTH), inRe + (4U * WIDTH + 64U) + (2U * WIDTH), WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(scratch + (8U * WIDTH + 256U), inRe,         inRe + (4U * WIDTH + 64U),         WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(scratch + (10U * WIDTH + 256U), inRe + (2U * WIDTH), inRe + (4U * WIDTH + 64U) + (2U * WIDTH), WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(scratch + (4U * WIDTH + 128U), inIm,         inIm + (4U * WIDTH + 64U),         WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(scratch + (6U * WIDTH + 192U), inIm + (2U * WIDTH), inIm + (4U * WIDTH + 64U) + (2U * WIDTH), WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(scratch + (12U * WIDTH + 320U), inIm,         inIm + (4U * WIDTH + 64U),         WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(scratch + (14U * WIDTH + 320U), inIm + (2U * WIDTH), inIm + (4U * WIDTH + 64U) + (2U * WIDTH), WIDTH / 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        Fft8Stages234<OUT_STRIDE, WIDTH>(outRe, outIm, slotRe, slotIm, scratch);
    }


    static constexpr uint32_t kStripeRaw = 38912U;

    template<uint32_t WIDTH>
    __aicore__ inline void ReadColumnTile(const LocalTensor<float>& ub, const GlobalTensor<float>& yGm,
                                          uint64_t base, uint32_t column)
    {
        constexpr uint16_t blocks = WIDTH / 4U;

        DataCopy(ub[kStripeRaw + 2U * column], yGm[base + 2U * column],
                 DataCopyParams{8U, blocks, 4096U - blocks, 128U - blocks});
    }

    template<uint32_t WIDTH, uint32_t PITCH>
    __aicore__ inline void RotateColumnTile(__ubuf__ float* raw, __ubuf__ float* re, __ubuf__ float* im,
                                            const float* cr, const float* ci)
    {
        constexpr uint32_t repeats = WIDTH / 64U;
        vadds(re, raw, 0.0f, repeats, 1U, 1U, 8U, 16U);
        vadds(im, raw + 64U, 0.0f, repeats, 1U, 1U, 8U, 16U);
        #pragma unroll
        for (uint32_t r = 1U; r < 8U; ++r) {
            const uint32_t dst = r * PITCH + (r >= 4U ? 64U : 0U);
            vmuls(re + dst, raw + r * 1024U, static_cast<float>(cr[r - 1U]), repeats, 1U, 1U, 8U, 16U);
            vmuls(im + dst, raw + r * 1024U, static_cast<float>(ci[r - 1U]), repeats, 1U, 1U, 8U, 16U);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t r = 1U; r < 8U; ++r) {
            const uint32_t dst = r * PITCH + (r >= 4U ? 64U : 0U);
            vaxpy(re + dst, raw + r * 1024U + 64U, -ci[r - 1U], repeats, 1U, 1U, 8U, 16U);
            vaxpy(im + dst, raw + r * 1024U + 64U, static_cast<float>(cr[r - 1U]), repeats, 1U, 1U, 8U, 16U);
        }
        PipeBarrier<PIPE_V>();
    }

    template<bool HI_VA>
    __aicore__ __attribute__((always_inline)) static void VnchwFromUb(
        __ubuf__ float* dstVa, __ubuf__ float* srcVa, uint8_t rep, uint16_t dstRS, uint16_t srcRS)
    {
        __ubuf__ uint64_t* dPtr = reinterpret_cast<__ubuf__ uint64_t*>(dstVa);
        __ubuf__ uint64_t* sPtr = reinterpret_cast<__ubuf__ uint64_t*>(srcVa);
        if constexpr (!HI_VA) {
            vld_va_reg(VA0, dPtr, L128);
            vld_va_reg(VA1, dPtr, H128);
            vld_va_reg(VA2, sPtr, L128);
            vld_va_reg(VA3, sPtr, H128);
            scatter_vnchwconv_b32(VA0, VA2, rep, dstRS, srcRS);
        } else {
            vld_va_reg(VA4, dPtr, L128);
            vld_va_reg(VA5, dPtr, H128);
            vld_va_reg(VA6, sPtr, L128);
            vld_va_reg(VA7, sPtr, H128);
            scatter_vnchwconv_b32(VA4, VA6, rep, dstRS, srcRS);
        }
    }

    template<uint32_t WIDTH, bool WAIT_MTE3 = false>
    __aicore__ inline void TransformAndTransposeTile(__ubuf__ float* ptr, uint64_t base,
                                                     uint32_t column, const float* cr, const float* ci)
    {
        constexpr uint32_t imag = 8U * WIDTH + 128U;
        constexpr uint32_t out = 16U * WIDTH + 192U;
        constexpr uint32_t pitch = WIDTH + 8U;
        constexpr uint32_t outImag = out + 8U * pitch;
        static_assert(outImag + 8U * pitch <= kW512Exp, "tile overlaps persistent W512");
        static_assert(kBufC + 16U * WIDTH + 320U <= kStripeRaw, "tile scratch overlaps pending DMA");
        static_assert(kStripeRaw + 8192U <= kUbWords, "tile input exceeds UB");
        RotateColumnTile<WIDTH, WIDTH>(ptr + kStripeRaw + 2U * column, ptr, ptr + imag, cr, ci);
        Fft8DifNatural<pitch, WIDTH>(ptr + out, ptr + outImag, ptr, ptr + imag,
                                     ptr, ptr + imag + 64U, ptr + kBufC);
        static_assert(WIDTH == 256U && out == 4288U && pitch == 264U &&
                      kHiOff == 2112U && kBufB == 16384U && kSkewImPitch == 4168U,
                      "axis descriptors must match the live UB layout");
        static_assert(kMetaSeeds + kN8AxisVaOffset + kN8AxisVaWords <= kW64Alt,
                      "axis descriptors exceed persistent seed region");
        if constexpr (WAIT_MTE3) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        __ubuf__ float* src = ptr + kMetaSeeds + kN8AxisVaOffset;
        __ubuf__ float* dst = src + 32U + (column / WIDTH) * 32U;
        VnchwFromUb<false>(dst,       src,       8U, 32U, 4U);
        VnchwFromUb<true> (dst +  8U, src +  8U, 8U, 32U, 4U);
        VnchwFromUb<false>(dst + 16U, src + 16U, 8U, 32U, 4U);
        VnchwFromUb<true> (dst + 24U, src + 24U, 8U, 32U, 4U);
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
    {
        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        if (block < 8U) { ICachePreLoad(6); }
        GlobalTensor<float> xGm, yGm, metaGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw) + kFourierMetadataOffsetWords);

        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        const uint64_t ubBase = reinterpret_cast<uint64_t>(ubPtr);

        const DataCopyParams readWave{32U, 16U, 1008U, 0U};
        const DataCopyParams pubWave512{32U, 16U, 0U, 112U};
        DataCopy(ub[kMetaSeeds], metaGm[kN8W512Offset], kN8W512Words + kN8W64Words + kN8W32Words + kN8AxisVaWords);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);


        for (uint32_t pt = 0U; pt < 2U; ++pt) {
            const uint32_t ptask = block + 16U * pt;
            const uint32_t r0 = ptask & 7U;
            const uint32_t s0 = ptask >> 3U;
            const uint64_t baseIn = (static_cast<uint64_t>(r0) * 512U + static_cast<uint64_t>(s0) * 128U) * 2U;
            const uint64_t pubRowBase = static_cast<uint64_t>(32U * r0) * 1024U + static_cast<uint64_t>(s0) * 256U;

            if (pt > 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            DataCopy(ub[0U], xGm[baseIn], readWave);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
            if (pt > 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
            DataCopy(ub[4096U], xGm[baseIn + 128U], readWave);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            if (pt == 0U) {
                InitSocState();
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                Brcb(ub[kW32CrO], ub[kMetaSeeds + kN8W512Words + kN8W64Words],        21U, BrcbRepeatParams{1U, 8U});
                Brcb(ub[kW32CiO], ub[kMetaSeeds + kN8W512Words + kN8W64Words + 168U], 21U, BrcbRepeatParams{1U, 8U});
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            }

            WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
                SetFlag<HardEvent::S_V>(EVENT_ID7);
                WaitFlag<HardEvent::S_V>(EVENT_ID7);
            DeinterleaveWave(ubBase, 0U);
            PipeBarrier<PIPE_V>();
            ProducerFft32DifWave512(ubPtr, 0U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(yGm[pubRowBase], ub[0U], pubWave512);
            if (pt == 0U) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }

            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
                SetFlag<HardEvent::S_V>(EVENT_ID6);
                WaitFlag<HardEvent::S_V>(EVENT_ID6);
            DeinterleaveWave(ubBase, 1U);
            PipeBarrier<PIPE_V>();
            ProducerFft32DifWave512(ubPtr, 1U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(yGm[pubRowBase + 128U], ub[4096U], pubWave512);
            if (pt == 0U) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                CrossCoreSetFlag<0U, PIPE_MTE3>(9U);
            } else {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }

        constexpr uint16_t kPublishedFlag = 8U;
        CrossCoreSetFlag<0U, PIPE_MTE3>(kPublishedFlag);
        if (block < 8U) { ICachePreLoad(5); }

        DataCopy(ub[kW64ExpEven], metaGm[kN8W256Offset + (block << 1U) * kN8W256CoreWords], 32U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        Brcb(ub[kW512Exp], ub[kMetaSeeds], 112U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW64Exp], ub[kMetaSeeds + kN8W512Words], 16U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW64Alt], ub[kMetaSeeds + kN8W512Words], 16U, BrcbRepeatParams{1U, 8U});
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        float w256CrAll[2][7], w256CiAll[2][7];
        #pragma unroll
        for (uint32_t ct = 0U; ct < 2U; ++ct) {
            const uint32_t w256UbOff = kW64ExpEven + ct * kN8W256CoreWords;
            #pragma unroll
            for (uint32_t i = 0U; i < 7U; ++i) {
                w256CrAll[ct][i] = ub.GetValue(w256UbOff + i);
                w256CiAll[ct][i] = ub.GetValue(w256UbOff + 8U + i);
            }
        }

        CrossCoreWaitFlag(9U);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);


        for (uint32_t ct = 0U; ct < 2U; ++ct) {
            const uint32_t ctask = (block << 1U) + ct;
            const float* w256Cr = w256CrAll[ct];
            const float* w256Ci = w256CiAll[ct];
            const uint64_t consBase = static_cast<uint64_t>(ctask) * 1024U;
            __ubuf__ float* inRe = ubPtr + kBufA;
            __ubuf__ float* inIm = ubPtr + kBufA + kPlanePitch;
            if (ct == 0U) {
                ReadColumnTile<256U>(ub, yGm, consBase, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                #pragma nounroll
                for (uint32_t tile = 0U; tile < 2U; ++tile) {
                    if (tile == 1U) {
                        CrossCoreWaitFlag(kPublishedFlag);
                        ReadColumnTile<256U>(ub, yGm, consBase, 256U);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                    }
                    if (tile == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID4); }
                    else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID5); }
                    TransformAndTransposeTile<256U, false>(ubPtr, ubBase, tile * 256U, w256Cr, w256Ci);
                }
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                TransformAndTransposeTile<256U, true>(ubPtr, ubBase, 0U, w256Cr, w256Ci);
                TransformAndTransposeTile<256U, false>(ubPtr, ubBase, 256U, w256Cr, w256Ci);
            }


            __ubuf__ float* s1Re = ubPtr + kBufA;
            __ubuf__ float* s1Im = ubPtr + kBufA + 4096U;
            Fft8DifNatural<512U>(s1Re, s1Im, ubPtr + kBufB, ubPtr + kBufB + kSkewImPitch,
                                 ubPtr + kBufB, ubPtr + kBufB + kPlanePitch, ubPtr + kBufC);


            __ubuf__ float* st2Re = ubPtr + kBufB;
            __ubuf__ float* st2Im = ubPtr + kBufB + kSt2ImPitch;
            vadds(st2Re,        s1Re,        0.0f, 4U, 1U, 1U, 8U, 8U);
            vadds(st2Re + 320U, s1Re + 256U, 0.0f, 4U, 1U, 1U, 8U, 8U);
            vadds(st2Im,        s1Im,        0.0f, 4U, 1U, 1U, 8U, 8U);
            vadds(st2Im + 320U, s1Im + 256U, 0.0f, 4U, 1U, 1U, 8U, 8U);

            __ubuf__ float* w512Cr = ubPtr + kW512Exp;
            __ubuf__ float* w512Ci = ubPtr + kW512Exp + 3584U;
            __ubuf__ float* tmp1 = ubPtr + kTmp1; __ubuf__ float* tmp2 = ubPtr + kTmp2;
            __ubuf__ float* tmp3 = ubPtr + kTmp3; __ubuf__ float* tmp4 = ubPtr + kTmp4;
            vmul(tmp1, s1Re + 512U, w512Cr, 56U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(tmp2, s1Im + 512U, w512Ci, 56U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(tmp3, s1Re + 512U, w512Ci, 56U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(tmp4, s1Im + 512U, w512Cr, 56U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t b = 0U; b < 4U; ++b) {
                vsub(st2Re + kSt2Q0Pitch + b * 64U,        tmp1 + b * 64U,        tmp2 + b * 64U,        7U, 1U, 1U, 1U, 72U, 64U, 64U);
                vsub(st2Re + kSt2Q0Pitch + 320U + b * 64U, tmp1 + 256U + b * 64U, tmp2 + 256U + b * 64U, 7U, 1U, 1U, 1U, 72U, 64U, 64U);
                vadd(st2Im + kSt2Q0Pitch + b * 64U,        tmp3 + b * 64U,        tmp4 + b * 64U,        7U, 1U, 1U, 1U, 72U, 64U, 64U);
                vadd(st2Im + kSt2Q0Pitch + 320U + b * 64U, tmp3 + 256U + b * 64U, tmp4 + 256U + b * 64U, 7U, 1U, 1U, 1U, 72U, 64U, 64U);
            }
            PipeBarrier<PIPE_V>();


            {
                __ubuf__ float* scratch = ubPtr + kBufC;
                vadd(scratch + 0U,    st2Re + 0U,   st2Re + 320U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 4352U, st2Re + 0U,   st2Re + 320U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 512U,  st2Re + 64U,  st2Re + 384U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 4864U, st2Re + 64U,  st2Re + 384U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 1088U, st2Re + 128U, st2Re + 448U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 5376U, st2Re + 128U, st2Re + 448U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 1600U, st2Re + 192U, st2Re + 512U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 5888U, st2Re + 192U, st2Re + 512U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);

                vadd(scratch + 2176U, st2Im + 0U,   st2Im + 320U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 6464U, st2Im + 0U,   st2Im + 320U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 2688U, st2Im + 64U,  st2Im + 384U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 6976U, st2Im + 64U,  st2Im + 384U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 3264U, st2Im + 128U, st2Im + 448U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 7488U, st2Im + 128U, st2Im + 448U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vadd(scratch + 3776U, st2Im + 192U, st2Im + 512U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                vsub(scratch + 8000U, st2Im + 192U, st2Im + 512U, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
                PipeBarrier<PIPE_V>();

                Fft8Stages234<512U>(s1Re, s1Im, st2Re, st2Im, scratch);
            }


            __ubuf__ float* st3Re = ubPtr + kBufB;
            __ubuf__ float* st3Im = ubPtr + kBufB + kSt3ImPitch;
            vadds(st3Re, s1Re, 0.0f, 8U, 2U, 1U, 9U, 8U);
            vadds(st3Im, s1Im, 0.0f, 8U, 2U, 1U, 9U, 8U);

            #pragma unroll
            for (uint32_t qi = 0U; qi < 7U; ++qi) {
                const uint32_t q1 = qi + 1U;
                const uint32_t evenCoeff = (qi & 1U) ? kW64Alt : kW64Exp;
                const uint32_t oddCoeff = (qi & 1U) ? kW64Exp : kW64Alt;
                vmul(tmp1 + qi * 512U, s1Re + q1 * 512U, ubPtr + evenCoeff + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp1 + qi * 512U + 64U, s1Re + q1 * 512U + 64U, ubPtr + oddCoeff + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp2 + qi * 512U, s1Im + q1 * 512U, ubPtr + evenCoeff + 512U + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp2 + qi * 512U + 64U, s1Im + q1 * 512U + 64U, ubPtr + oddCoeff + 512U + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp3 + qi * 512U, s1Re + q1 * 512U, ubPtr + evenCoeff + 512U + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp3 + qi * 512U + 64U, s1Re + q1 * 512U + 64U, ubPtr + oddCoeff + 512U + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp4 + qi * 512U, s1Im + q1 * 512U, ubPtr + evenCoeff + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
                vmul(tmp4 + qi * 512U + 64U, s1Im + q1 * 512U + 64U, ubPtr + oddCoeff + qi * 64U, 4U, 1U, 1U, 1U, 16U, 16U, 0U);
            }
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t qi = 0U; qi < 7U; ++qi) {
                const uint32_t q1 = qi + 1U;
                vsub(st3Re + q1 * kSt3Q1Pitch, tmp1 + qi * 512U, tmp2 + qi * 512U, 8U, 2U, 1U, 1U, 9U, 8U, 8U);
                vadd(st3Im + q1 * kSt3Q1Pitch, tmp3 + qi * 512U, tmp4 + qi * 512U, 8U, 2U, 1U, 1U, 9U, 8U, 8U);
            }
            PipeBarrier<PIPE_V>();


            {
                __ubuf__ float* scratch = ubPtr + kBufC;
                vadd(scratch + 0U,    st3Re + 0U,  st3Re + 64U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 4352U, st3Re + 0U,  st3Re + 64U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 512U,  st3Re + 16U, st3Re + 80U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 4864U, st3Re + 16U, st3Re + 80U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 1088U, st3Re + 32U, st3Re + 96U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 5376U, st3Re + 32U, st3Re + 96U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 1600U, st3Re + 48U, st3Re + 112U, 8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 5888U, st3Re + 48U, st3Re + 112U, 8U, 1U, 9U, 9U, 8U, 80U, 80U);

                vadd(scratch + 2176U, st3Im + 0U,  st3Im + 64U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 6464U, st3Im + 0U,  st3Im + 64U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 2688U, st3Im + 16U, st3Im + 80U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 6976U, st3Im + 16U, st3Im + 80U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 3264U, st3Im + 32U, st3Im + 96U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 7488U, st3Im + 32U, st3Im + 96U,  8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vadd(scratch + 3776U, st3Im + 48U, st3Im + 112U, 8U, 1U, 9U, 9U, 8U, 80U, 80U);
                vsub(scratch + 8000U, st3Im + 48U, st3Im + 112U, 8U, 1U, 9U, 9U, 8U, 80U, 80U);
                PipeBarrier<PIPE_V>();

                Fft8Stages234<512U>(inRe, inIm, st2Re, st2Im, scratch);
            }

            if (ct == 0U) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                const uint64_t consBase1 = static_cast<uint64_t>((block << 1U) + 1U) * 1024U;
                DataCopy(ub[kStripeRaw], yGm[consBase1], DataCopyParams{8U, 128U, 3968U, 0U});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            }

            {
                uint64_t srcPk[16], dstPk[16];
                #pragma unroll
                for (uint32_t m = 0U; m < 8U; ++m) {
                    srcPk[2U * m]      = ubBase + 4ULL * (kBufA + m * 8U);
                    srcPk[2U * m + 1U] = ubBase + 4ULL * (kBufA + kPlanePitch + m * 8U);
                }
                #pragma unroll
                for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
                    dstPk[2U * k1]      = ubBase + 4ULL * (kBufB + k1 * 1040U);
                    dstPk[2U * k1 + 1U] = ubBase + 4ULL * (kBufB + k1 * 1040U + 8U);
                }
                TransDataTo5HD<float>(dstPk, srcPk, TransDataTo5HDParams{false, false, 64U, 2U, 8U});
            }
            if constexpr (INVERSE != 0U) {
                PipeBarrier<PIPE_V>();
                vmuls(ubPtr + kBufB, ubPtr + kBufB, 0x1p-17f, 130U, 1U, 1U, 8U, 8U);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(yGm[consBase], ub[kBufB], DataCopyParams{8U, 128U, 2U, 3968U});
            if (ct == 0U) { SetFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        }
        ResetMask();
    }
};

static __aicore__ __attribute__((always_inline)) void EmitV8Local(
    uint32_t vAdd, uint32_t vSub, __ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
{
    const uint32_t gAdd0 = (2U * vAdd) * 576U;
    const uint32_t gAdd1 = (2U * vAdd + 1U) * 576U;
    const uint32_t gSub0 = (2U * vSub) * 576U;
    const uint32_t gSub1 = (2U * vSub + 1U) * 576U;
    vadd(dst + gAdd0,        a,        b,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dst + gAdd0 + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dst + gAdd1,        a + 512U, b + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dst + gAdd1 + 320U, a + 768U, b + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + gSub0,        a,        b,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + gSub0 + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + gSub1,        a + 512U, b + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + gSub1 + 320U, a + 768U, b + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
}

[[maybe_unused]] static __aicore__ __attribute__((noinline)) void Fold64InvEvenStage0(
    __ubuf__ float* ubPtr, bool swapW)
{
    __ubuf__ float* workRe = ubPtr + 32896U;
    __ubuf__ float* workIm = ubPtr + 37568U;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vadd(workRe + 0U,    ubPtr + 0U,    ubPtr + 16448U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 64U,   ubPtr + 64U,   ubPtr + 16512U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 128U,  ubPtr + 128U,  ubPtr + 16576U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 192U,  ubPtr + 192U,  ubPtr + 16640U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    vadd(workRe + 2112U, ubPtr + 2048U, ubPtr + 18496U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 2176U, ubPtr + 2112U, ubPtr + 18560U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 2240U, ubPtr + 2176U, ubPtr + 18624U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workRe + 2304U, ubPtr + 2240U, ubPtr + 18688U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    PipeBarrier<PIPE_V>();
    __ubuf__ float* dBase = ubPtr + 48128U + 512U;
    __ubuf__ uint64_t* d0a = reinterpret_cast<__ubuf__ uint64_t*>(dBase + (swapW ? 48U : 32U));
    __ubuf__ uint64_t* s0a = reinterpret_cast<__ubuf__ uint64_t*>(dBase + 0U);
    vld_va_reg(VA0, d0a, L128); vld_va_reg(VA1, d0a, H128);
    vld_va_reg(VA2, s0a, L128); vld_va_reg(VA3, s0a, H128);
    scatter_vnchwconv_b32(VA0, VA2, 16U, 16U, 1U);
    __ubuf__ uint64_t* d0b = reinterpret_cast<__ubuf__ uint64_t*>(dBase + (swapW ? 56U : 40U));
    __ubuf__ uint64_t* s0b = reinterpret_cast<__ubuf__ uint64_t*>(dBase + 8U);
    vld_va_reg(VA4, d0b, L128); vld_va_reg(VA5, d0b, H128);
    vld_va_reg(VA6, s0b, L128); vld_va_reg(VA7, s0b, H128);
    scatter_vnchwconv_b32(VA4, VA6, 16U, 16U, 1U);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vadd(workIm + 0U,    ubPtr + 4672U, ubPtr + 21760U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 64U,   ubPtr + 4736U, ubPtr + 21824U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 128U,  ubPtr + 4800U, ubPtr + 21888U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 192U,  ubPtr + 4864U, ubPtr + 21952U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    vadd(workIm + 2112U, ubPtr + 6720U, ubPtr + 23808U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 2176U, ubPtr + 6784U, ubPtr + 23872U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 2240U, ubPtr + 6848U, ubPtr + 23936U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    vadd(workIm + 2304U, ubPtr + 6912U, ubPtr + 24000U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    PipeBarrier<PIPE_V>();
    __ubuf__ uint64_t* d1a = reinterpret_cast<__ubuf__ uint64_t*>(dBase + (swapW ? 32U : 48U));
    __ubuf__ uint64_t* s1a = reinterpret_cast<__ubuf__ uint64_t*>(dBase + 16U);
    vld_va_reg(VA0, d1a, L128); vld_va_reg(VA1, d1a, H128);
    vld_va_reg(VA2, s1a, L128); vld_va_reg(VA3, s1a, H128);
    scatter_vnchwconv_b32(VA0, VA2, 16U, 16U, 1U);
    __ubuf__ uint64_t* d1b = reinterpret_cast<__ubuf__ uint64_t*>(dBase + (swapW ? 40U : 56U));
    __ubuf__ uint64_t* s1b = reinterpret_cast<__ubuf__ uint64_t*>(dBase + 24U);
    vld_va_reg(VA4, d1b, L128); vld_va_reg(VA5, d1b, H128);
    vld_va_reg(VA6, s1b, L128); vld_va_reg(VA7, s1b, H128);
    scatter_vnchwconv_b32(VA4, VA6, 16U, 16U, 1U);
}

[[maybe_unused]] static __aicore__ __attribute__((noinline)) void Fold64InvEvenS2bc(__ubuf__ float* ubPtr)
{
    __ubuf__ float* reA    = ubPtr + 0U;
    __ubuf__ float* reB    = ubPtr + 4672U;
    __ubuf__ float* imA    = ubPtr + 17024U;
    __ubuf__ float* imB    = ubPtr + 21696U;
    __ubuf__ float* workRe = ubPtr + 32896U;
    __ubuf__ float* workIm = ubPtr + 37568U;
    __ubuf__ float* wRe    = workRe;
    __ubuf__ float* wIm    = workIm + 64U;

    vadd(workRe + 0U,    imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workRe + 512U,  imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workRe + 2176U, imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workRe + 2688U, imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workRe + 1088U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workRe + 1600U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workRe + 3264U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workRe + 3776U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);

    vadd(workIm + 0U,    reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workIm + 512U,  reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workIm + 2112U, reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workIm + 2624U, reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workIm + 1088U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vadd(workIm + 1600U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workIm + 3200U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
    vsub(workIm + 3712U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
    PipeBarrier<PIPE_V>();

    EmitV8Local(0U, 2U, reB, workRe,          workRe + 1088U);
    EmitV8Local(0U, 2U, imB, workIm,          workIm + 1088U);
    EmitV8Local(3U, 1U, reB, workRe + 2176U,  workIm + 3200U);
    EmitV8Local(1U, 3U, imB, workIm + 2112U,  workRe + 3264U);
    PipeBarrier<PIPE_V>();

                vmuls(wRe,         reB,         0x1p-13f, 18U, 1U, 1U, 8U,  8U);
                vmuls(wIm,         imB,         0x1p-13f, 18U, 1U, 1U, 8U,  8U);
                vmuls(wRe + 1152U, reB + 1152U, 0x1p-13f, 6U,  1U, 1U, 72U, 72U);
                vmuls(wIm + 1152U, imB + 1152U, 0x1p-13f, 6U,  1U, 1U, 72U, 72U);
                vmuls(wRe + 1216U, reB + 1216U, 0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1216U, imB + 1216U, 0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2368U, reB + 2368U, 0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2368U, imB + 2368U, 0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3520U, reB + 3520U, 0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3520U, imB + 3520U, 0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1280U, reB + 1280U, 0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1280U, imB + 1280U, 0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2432U, reB + 2432U, 0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2432U, imB + 2432U, 0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3584U, reB + 3584U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3584U, imB + 3584U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1344U, reB + 1344U, 0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1344U, imB + 1344U, 0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2496U, reB + 2496U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2496U, imB + 2496U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3648U, reB + 3648U, -0x1.8f8b83c69a608p-16f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3648U, imB + 3648U, -0x1.8f8b83c69a608p-16f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1472U, reB + 1472U, 0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1472U, imB + 1472U, 0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2624U, imB + 2624U, -0x1p-13f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2624U, reB + 2624U,  0x1p-13f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3776U, reB + 3776U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3776U, imB + 3776U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1536U, reB + 1536U, 0x1.1c73b39ae68c9p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1536U, imB + 1536U, 0x1.1c73b39ae68c9p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2688U, reB + 2688U, -0x1.87de2a6aea962p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2688U, imB + 2688U, -0x1.87de2a6aea962p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3840U, reB + 3840U, -0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3840U, imB + 3840U, -0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1600U, reB + 1600U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1600U, imB + 1600U, 0x1.87de2a6aea964p-15f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2752U, reB + 2752U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2752U, imB + 2752U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3904U, reB + 3904U, -0x1.d906bcf328d47p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3904U, imB + 3904U, -0x1.d906bcf328d47p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 1664U, reB + 1664U, 0x1.8f8b83c69a60dp-16f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 1664U, imB + 1664U, 0x1.8f8b83c69a60dp-16f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 2816U, reB + 2816U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 2816U, imB + 2816U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wRe + 3968U, reB + 3968U, -0x1.1c73b39ae68c8p-14f, 2U, 1U, 1U, 72U, 72U);
                vmuls(wIm + 3968U, imB + 3968U, -0x1.1c73b39ae68c8p-14f, 2U, 1U, 1U, 72U, 72U);
                PipeBarrier<PIPE_V>();
                vaxpy(wRe + 1216U, imB + 1216U, -0x1.8f8b83c69a60ap-16f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1216U, reB + 1216U, 0x1.8f8b83c69a60ap-16f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1280U, imB + 1280U, -0x1.87de2a6aea963p-15f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1280U, reB + 1280U, 0x1.87de2a6aea963p-15f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1344U, imB + 1344U, -0x1.1c73b39ae68c8p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1344U, reB + 1344U, 0x1.1c73b39ae68c8p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1536U, imB + 1536U, -0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1536U, reB + 1536U, 0x1.a9b66290ea1a3p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1472U, imB + 1472U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1472U, reB + 1472U, 0x1.6a09e667f3bccp-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1600U, imB + 1600U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1600U, reB + 1600U, 0x1.d906bcf328d46p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 1664U, imB + 1664U, -0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 1664U, reB + 1664U, 0x1.f6297cff75cb0p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2368U, imB + 2368U, -0x1.87de2a6aea963p-15f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2368U, reB + 2368U, 0x1.87de2a6aea963p-15f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2432U, imB + 2432U, -0x1.6a09e667f3bccp-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2432U, reB + 2432U, 0x1.6a09e667f3bccp-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2496U, imB + 2496U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2496U, reB + 2496U, 0x1.d906bcf328d46p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2688U, imB + 2688U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2688U, reB + 2688U, 0x1.d906bcf328d46p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2752U, imB + 2752U, -0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2752U, reB + 2752U, 0x1.6a09e667f3bcdp-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 2816U, imB + 2816U, -0x1.87de2a6aea965p-15f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 2816U, reB + 2816U, 0x1.87de2a6aea965p-15f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3520U, imB + 3520U, -0x1.1c73b39ae68c8p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3520U, reB + 3520U, 0x1.1c73b39ae68c8p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3584U, imB + 3584U, -0x1.d906bcf328d46p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3584U, reB + 3584U, 0x1.d906bcf328d46p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3648U, imB + 3648U, -0x1.f6297cff75cb0p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3648U, reB + 3648U, 0x1.f6297cff75cb0p-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3840U, imB + 3840U, -0x1.8f8b83c69a617p-16f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3840U, reB + 3840U, 0x1.8f8b83c69a617p-16f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3776U, imB + 3776U, -0x1.6a09e667f3bcdp-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3776U, reB + 3776U, 0x1.6a09e667f3bcdp-14f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3904U, imB + 3904U, 0x1.87de2a6aea961p-15f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3904U, reB + 3904U, -0x1.87de2a6aea961p-15f,  2U, 1U, 1U, 72U, 72U);
                vaxpy(wRe + 3968U, imB + 3968U, 0x1.a9b66290ea1a3p-14f, 2U, 1U, 1U, 72U, 72U);
                vaxpy(wIm + 3968U, reB + 3968U, -0x1.a9b66290ea1a3p-14f,  2U, 1U, 1U, 72U, 72U);
                PipeBarrier<PIPE_V>();

}

template<uint32_t INVERSE, uint32_t ROWS>
class KernelFourierFold16Aiv {
    static_assert(ROWS == 64U || ROWS == 128U, "Fold16 supports 64x128 and 128x128");


    static constexpr uint32_t kReA       = 0U;      // [0..4672)       S0 E
    static constexpr uint32_t kReB       = 4672U;   // [4672..9344)    S0 O
    static constexpr uint32_t kSc0       = 9344U;   // [9344..14016)   S0 E
    static constexpr uint32_t kTw64Re    = 14080U;  // [14080..14592)  S0 E (512)
    static constexpr uint32_t kImA       = 17024U;  // [17024..21696)  S1 E
    static constexpr uint32_t kImB       = 21696U;  // [21696..26368)  S1 O
    static constexpr uint32_t kSc2       = 26368U;  // [26368..31040)  S1 E
    static constexpr uint32_t kTw64Im    = 31104U;  // [31104..31616)  S1 E (512)
    static constexpr uint32_t kWorkRe    = 32896U;  // [32896..37504)  S2 E (4608, > 32832 S1+64 end!)
    static constexpr uint32_t kWorkIm    = 37568U;  // [37568..42176)  S2 O (4608)
    static constexpr uint32_t kW128ReE   = 42240U;  // [42240..44288)  S2 E (2048)
    static constexpr uint32_t kW128ImE   = 44288U;  // [44288..46336)  S2 E (2048)
    static constexpr uint32_t kTw32DenseRe = 46656U; // [46656..47104) S2 (448, > 46592 Stage2b end!)
    static constexpr uint32_t kTw32DenseIm = 47104U; // [47104..47552) S2 (448, < 48128 kMetaTmp!)
    static constexpr uint32_t kMetaTmp     = 48128U; // [48128..49152) S2 E (1024 = 4.0 KiB!)
    static constexpr uint32_t kUbWords     = 49152U;

    static_assert(kWorkIm + 4608U <= kW128ReE && kW128ImE + 2048U <= kTw32DenseRe);
    static_assert(kW128ReE + 3328U + 1024U <= kTw32DenseRe && kTw32DenseIm + 448U <= kMetaTmp && kMetaTmp + 1024U <= kUbWords);

    __aicore__ __attribute__((always_inline)) static void VAdd(
        __ubuf__ float* d, __ubuf__ float* a, __ubuf__ float* b, uint8_t rep,
        uint8_t dB, uint8_t aB, uint8_t bB, uint8_t dR, uint8_t aR, uint8_t bR)
    {
        vadd(d, a, b, rep, dB, aB, bB, dR, aR, bR);
    }
    __aicore__ __attribute__((always_inline)) static void VSub(
        __ubuf__ float* d, __ubuf__ float* a, __ubuf__ float* b, uint8_t rep,
        uint8_t dB, uint8_t aB, uint8_t bB, uint8_t dR, uint8_t aR, uint8_t bR)
    {
        vsub(d, a, b, rep, dB, aB, bB, dR, aR, bR);
    }
    __aicore__ __attribute__((always_inline)) static void VMul(
        __ubuf__ float* d, __ubuf__ float* a, __ubuf__ float* b, uint8_t rep,
        uint8_t dB, uint8_t aB, uint8_t bB, uint8_t dR, uint8_t aR, uint8_t bR)
    {
        vmul(d, a, b, rep, dB, aB, bB, dR, aR, bR);
    }
    __aicore__ __attribute__((always_inline)) static void VMuls(
        __ubuf__ float* d, __ubuf__ float* a, float s, uint8_t rep,
        uint16_t dB, uint16_t aB, uint16_t dR, uint16_t aR)
    {
        vmuls(d, a, s, rep, dB, aB, dR, aR);
    }
    __aicore__ __attribute__((always_inline)) static void VAxpy(
        __ubuf__ float* d, __ubuf__ float* a, float s, uint8_t rep,
        uint16_t dB, uint16_t aB, uint16_t dR, uint16_t aR)
    {
        vaxpy(d, a, s, rep, dB, aB, dR, aR);
    }
    __aicore__ __attribute__((always_inline)) static void VBrcb(
        __ubuf__ float* d, __ubuf__ float* s, uint8_t dB, uint8_t dR, uint8_t rep)
    {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(d), reinterpret_cast<__ubuf__ uint32_t*>(s), dB, dR, rep);
    }
    __aicore__ __attribute__((always_inline)) static void VCopy(
        __ubuf__ float* d, __ubuf__ float* s, uint8_t rep, uint8_t dB, uint8_t sB, uint8_t dR, uint8_t sR)
    {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(d), reinterpret_cast<__ubuf__ uint32_t*>(s), rep, dB, sB, dR, sR);
    }


    struct SumPlane {
        __ubuf__ float* high;
        __ubuf__ float* low;
        __ubuf__ float* next;
    };


    static __aicore__ __attribute__((always_inline)) void AccumulateSigned(
        SumPlane& sum, __ubuf__ float* term, int sign, __ubuf__ float* scratch)
    {
        __ubuf__ float* z = scratch;
        __ubuf__ float* recovered = scratch + 576U;
        __ubuf__ float* termError = scratch + 1088U;
        __ubuf__ float* highError = scratch + 1664U;
        if (sign > 0) {
            VAdd(sum.next, sum.high, term, 8U, 1U, 1U, 1U, 8U, 8U, 72U);
        } else {
            VSub(sum.next, sum.high, term, 8U, 1U, 1U, 1U, 8U, 8U, 72U);
        }
        PipeBarrier<PIPE_V>();
        VSub(z, sum.next, sum.high, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        VSub(recovered, sum.next, z, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        if (sign > 0) {
            VSub(termError, term, z, 8U, 1U, 1U, 1U, 8U, 72U, 8U);
        } else {
            VAdd(termError, term, z, 8U, 1U, 1U, 1U, 8U, 72U, 8U);
        }
        PipeBarrier<PIPE_V>();
        VSub(highError, sum.high, recovered, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        if (sign > 0) {
            VAdd(z, highError, termError, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            VSub(z, highError, termError, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();
        VAdd(sum.low, sum.low, z, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        __ubuf__ float* previous = sum.high;
        sum.high = sum.next;
        sum.next = previous;
    }

    static __aicore__ __attribute__((noinline)) void ForwardVertical8(
        __ubuf__ float* inR, __ubuf__ float* inI, __ubuf__ float* outR, __ubuf__ float* outI,
        __ubuf__ float* unit, __ubuf__ float* diagonal, __ubuf__ float* scratch, __ubuf__ float* extra)
    {
        constexpr float rtHigh = 0.707106769084930419921875f;
        constexpr float rtLow = 1.2101617485886798e-8f;
        __ubuf__ float* zero = extra + 2112U;
        VSub(zero, inR, inR, 8U, 1U, 1U, 1U, 8U, 72U, 72U);
        PipeBarrier<PIPE_V>();
        #pragma clang loop unroll(disable)
        for (uint32_t u = 0U; u < 8U; ++u) {
            #pragma clang loop unroll(disable)
            for (uint32_t component = 0U; component < 2U; ++component) {
                SumPlane a{unit, unit + 576U, unit + 1152U};
                SumPlane b{diagonal, diagonal + 576U, diagonal + 1152U};
                VCopy(a.high, zero, 8U, 1U, 1U, 8U, 8U);
                VCopy(a.low, zero, 8U, 1U, 1U, 8U, 8U);
                VCopy(b.high, zero, 8U, 1U, 1U, 8U, 8U);
                VCopy(b.low, zero, 8U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                #pragma clang loop unroll(disable)
                for (uint32_t t = 0U; t < 8U; ++t) {
                    const uint32_t e = (u * t) & 7U;
                    const uint32_t offset = (t + (t >= 4U ? 1U : 0U)) * 64U;
                    const int cosSign = (e <= 1U || e == 7U) ? 1 : ((e >= 3U && e <= 5U) ? -1 : 0);
                    const int sinSign = (e >= 1U && e <= 3U) ? -1 : ((e >= 5U) ? 1 : 0);
                    SumPlane& group = (e & 1U) ? b : a;
                    if (cosSign != 0) {
                        AccumulateSigned(group, (component ? inI : inR) + offset, cosSign, scratch);
                    }
                    if (sinSign != 0) {
                        AccumulateSigned(group, (component ? inR : inI) + offset, component ? sinSign : -sinSign, scratch);
                    }
                }
                __ubuf__ float* result = (component ? outI : outR) + u * 512U;
                if (u & 1U) {
                    VCopy(result, a.high, 8U, 1U, 1U, 8U, 8U);
                    VMuls(extra, b.low, rtHigh, 8U, 1U, 1U, 8U, 8U);
                    PipeBarrier<PIPE_V>();
                    VAxpy(result, b.high, rtHigh, 8U, 1U, 1U, 8U, 8U);
                    VAxpy(extra, b.high, rtLow, 8U, 1U, 1U, 8U, 8U);
                    PipeBarrier<PIPE_V>();
                    VAdd(extra + 576U, extra, a.low, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
                    PipeBarrier<PIPE_V>();
                    VAdd(result, result, extra + 576U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
                } else {
                    VAdd(result, a.high, a.low, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    template<bool HI_VA>
    __aicore__ __attribute__((always_inline)) static void VnchwFromUb(
        __ubuf__ float* dstVa, __ubuf__ float* srcVa, uint8_t rep, uint16_t dstRS, uint16_t srcRS)
    {
        __ubuf__ uint64_t* dPtr = reinterpret_cast<__ubuf__ uint64_t*>(dstVa);
        __ubuf__ uint64_t* sPtr = reinterpret_cast<__ubuf__ uint64_t*>(srcVa);
        if constexpr (!HI_VA) {
            vld_va_reg(VA0, dPtr, L128);
            vld_va_reg(VA1, dPtr, H128);
            vld_va_reg(VA2, sPtr, L128);
            vld_va_reg(VA3, sPtr, H128);
            scatter_vnchwconv_b32(VA0, VA2, rep, dstRS, srcRS);
        } else {
            vld_va_reg(VA4, dPtr, L128);
            vld_va_reg(VA5, dPtr, H128);
            vld_va_reg(VA6, sPtr, L128);
            vld_va_reg(VA7, sPtr, H128);
            scatter_vnchwconv_b32(VA4, VA6, rep, dstRS, srcRS);
        }
    }

    __aicore__ __attribute__((always_inline)) static void TransposeFromUb(__ubuf__ float* vaBase)
    {
        VnchwFromUb<false>(vaBase + 32U,  vaBase + 0U,  8U, 2U, 16U);
        VnchwFromUb<true> (vaBase + 40U,  vaBase + 8U,  8U, 2U, 16U);
        VnchwFromUb<false>(vaBase + 48U,  vaBase + 16U, 8U, 2U, 16U);
        VnchwFromUb<true> (vaBase + 56U,  vaBase + 24U, 8U, 2U, 16U);
        VnchwFromUb<false>(vaBase + 96U,  vaBase + 64U, 8U, 2U, 16U);
        VnchwFromUb<true> (vaBase + 104U, vaBase + 72U, 8U, 2U, 16U);
        VnchwFromUb<false>(vaBase + 112U, vaBase + 80U, 8U, 2U, 16U);
        VnchwFromUb<true> (vaBase + 120U, vaBase + 88U, 8U, 2U, 16U);
    }

    __aicore__ inline void AddToPitch264(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
    {
        VAdd(dst + 0U,   a + 0U,   b + 0U,   16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 64U,  a + 64U,  b + 64U,  16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 128U, a + 128U, b + 128U, 16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 192U, a + 192U, b + 192U, 16U, 1U, 1U, 1U, 33U, 32U, 32U);
    }

    __aicore__ inline void SubToPitch264(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
    {
        VSub(dst + 0U,   a + 0U,   b + 0U,   16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 64U,  a + 64U,  b + 64U,  16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 128U, a + 128U, b + 128U, 16U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 192U, a + 192U, b + 192U, 16U, 1U, 1U, 1U, 33U, 32U, 32U);
    }
    __aicore__ inline void AddToPitch264Half(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
    {
        VAdd(dst + 0U,   a + 0U,   b + 0U,   8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 64U,  a + 64U,  b + 64U,  8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 128U, a + 128U, b + 128U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VAdd(dst + 192U, a + 192U, b + 192U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    }
    __aicore__ inline void SubToPitch264Half(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
    {
        VSub(dst + 0U,   a + 0U,   b + 0U,   8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 64U,  a + 64U,  b + 64U,  8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 128U, a + 128U, b + 128U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
        VSub(dst + 192U, a + 192U, b + 192U, 8U, 1U, 1U, 1U, 33U, 32U, 32U);
    }

    __aicore__ inline void DeinterleavePitch264HalfRows(uint64_t ubBase, uint32_t srcOff, uint32_t dstReOff, uint32_t dstImOff, uint32_t rg)
    {
        uint64_t src[16], dst[16];
        uint64_t sBase = ubBase + 4ULL * srcOff;
        #pragma unroll
        for (uint32_t k = 0U; k < 16U; ++k) {
            src[k] = sBase + 1056ULL * k;
        }
        const uint64_t rBase = ubBase + 4ULL * (dstReOff + 16U * rg);
        const uint64_t iBase = ubBase + 4ULL * (dstImOff + 16U * rg);
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            dst[4U * j + 0U] = rBase + 128ULL * j;
            dst[4U * j + 1U] = rBase + 128ULL * j + 32ULL;
            dst[4U * j + 2U] = iBase + 128ULL * j;
            dst[4U * j + 3U] = iBase + 128ULL * j + 32ULL;
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 16U, 16U, 1U});
        #pragma unroll
        for (uint32_t k = 0U; k < 16U; ++k) {
            src[k] += 512ULL;
            dst[k] += 8448ULL;
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 16U, 16U, 1U});
    }

    __aicore__ inline void SubToPitch520(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b)
    {
        VSub(dst + 0U,   a + 0U,   b + 0U,   16U, 1U, 1U, 1U, 65U, 32U, 32U);
        VSub(dst + 64U,  a + 64U,  b + 64U,  16U, 1U, 1U, 1U, 65U, 32U, 32U);
        VSub(dst + 128U, a + 128U, b + 128U, 16U, 1U, 1U, 1U, 65U, 32U, 32U);
        VSub(dst + 192U, a + 192U, b + 192U, 16U, 1U, 1U, 1U, 65U, 32U, 32U);
    }

    __aicore__ inline void DeinterleavePitch520Contig64(uint64_t ubBase, uint32_t srcOff, uint32_t dstReOff, uint32_t dstImOff, uint32_t rg)
    {
        uint64_t src[16], dst[16];
        const uint64_t sBase = ubBase + 4ULL * srcOff;
        #pragma unroll
        for (uint32_t k = 0U; k < 16U; ++k) {
            src[k] = sBase + 2080ULL * k;
        }
        const uint64_t rBase = ubBase + 4ULL * (dstReOff + 16U * rg);
        const uint64_t iBase = ubBase + 4ULL * (dstImOff + 16U * rg);
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            dst[4U * j + 0U] = rBase + 128ULL * j;
            dst[4U * j + 1U] = rBase + 128ULL * j + 32ULL;
            dst[4U * j + 2U] = iBase + 128ULL * j;
            dst[4U * j + 3U] = iBase + 128ULL * j + 32ULL;
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 64U, 16U, 1U});
    }

    static constexpr uint32_t kColumnTilePitch = 1040U;
    static constexpr uint32_t kSecondDigitHalf = 512U;
    static_assert(3U * kColumnTilePitch + 1024U <= kSc0 - kReB);
    static_assert(3U * kColumnTilePitch + 1024U <= kSc2 - kImB);

    template<bool GAP_AT_RB3 = false>
    __aicore__ inline void TransposeTo32x144MidGap(uint64_t ubBase, uint32_t srcOff, uint32_t dstOff, uint32_t)
    {
        uint64_t src[16], dst[16];
        const uint64_t sBase = ubBase + 4ULL * srcOff;
        #pragma unroll
        for (uint32_t u = 0U; u < 8U; ++u) {
            src[u]      = sBase + 4ULL * (kColumnTilePitch * (u / 2U) + 64U * (u % 2U));
            src[8U + u] = src[u] + 32ULL;
        }
        const uint64_t dBase = ubBase + 4ULL * dstOff;
        #pragma unroll
        for (uint32_t rs = 0U; rs < 8U; ++rs) {
            dst[2U * rs]      = dBase + 576ULL * rs;
            dst[2U * rs + 1U] = dst[2U * rs] + 32ULL;
        }
        #pragma nounroll
        for (uint32_t rb = 0U; rb < 4U; ++rb) {
            TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 8U, 2U, 16U});
            if (rb < 3U) {
                const uint64_t dStep = (rb == (GAP_AT_RB3 ? 2U : 1U)) ? (4608ULL + 256ULL) : 4608ULL;
                #pragma unroll
                for (uint32_t k = 0U; k < 16U; ++k) {
                    src[k] += 64ULL;
                    dst[k] += dStep;
                }
            }
        }
    }

    __aicore__ inline void PackOutputHalf(uint64_t ubBase, uint32_t reOff, uint32_t imOff, uint32_t outOff, uint32_t halfIdx)
    {
        const uint32_t rOff = halfIdx * 16U * 128U;
        uint64_t src[16], dst[16];
        const uint64_t rBase = ubBase + 4ULL * (reOff + rOff);
        const uint64_t iBase = ubBase + 4ULL * (imOff + rOff);
        const uint64_t dBase = ubBase + 4ULL * outOff;
        #pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            src[2U * i]      = rBase + 32ULL * i;
            src[2U * i + 1U] = iBase + 32ULL * i;
            dst[2U * i]      = dBase + 64ULL * i;
            dst[2U * i + 1U] = dst[2U * i] + 32ULL;
        }
        TransDataTo5HD<float>(dst, src, TransDataTo5HDParams{false, false, 32U, 16U, 8U});
    }

    enum class ColumnOrder { Natural, FirstDigit, SecondDigit };

    template<uint32_t STRIDE, ColumnOrder ORDER>
    __aicore__ inline uint32_t DigitOffset(uint32_t digit)
    {
        if constexpr (ORDER == ColumnOrder::FirstDigit) {
            return (2U * (digit % 4U) + digit / 4U) * STRIDE;
        } else if constexpr (ORDER == ColumnOrder::SecondDigit) {
            return (digit % 4U) * kColumnTilePitch + (digit / 4U) * kSecondDigitHalf;
        }
        return digit * STRIDE;
    }

    template<uint8_t REP, uint32_t OUT_U_STRIDE, uint8_t OUT_REP_STRIDE, bool OUT_SPLIT4,
             ColumnOrder ORDER = ColumnOrder::Natural>
    __aicore__ inline void EmitAddSub(uint32_t uAdd, uint32_t uSub, __ubuf__ float* dst,
                                      __ubuf__ float* a, __ubuf__ float* b)
    {
        if constexpr (OUT_SPLIT4) {
            VAdd(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uAdd),        a,        b,        4U, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
            VAdd(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uAdd) + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
            VSub(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uSub),        a,        b,        4U, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
            VSub(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uSub) + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
        } else {
            VAdd(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uAdd), a, b, REP, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
            VSub(dst + DigitOffset<OUT_U_STRIDE, ORDER>(uSub), a, b, REP, 1U, 1U, 1U, OUT_REP_STRIDE, 8U, 8U);
        }
    }

    __aicore__ inline void EmitV8(uint32_t vAdd, uint32_t vSub, __ubuf__ float* dst,
                                  __ubuf__ float* a, __ubuf__ float* b)
    {
        const uint32_t gAdd0 = (2U * vAdd) * 576U;
        const uint32_t gAdd1 = (2U * vAdd + 1U) * 576U;
        const uint32_t gSub0 = (2U * vSub) * 576U;
        const uint32_t gSub1 = (2U * vSub + 1U) * 576U;
        VAdd(dst + gAdd0,        a,        b,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(dst + gAdd0 + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(dst + gAdd1,        a + 512U, b + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(dst + gAdd1 + 320U, a + 768U, b + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VSub(dst + gSub0,        a,        b,        4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VSub(dst + gSub0 + 320U, a + 256U, b + 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VSub(dst + gSub1,        a + 512U, b + 512U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        VSub(dst + gSub1 + 320U, a + 768U, b + 768U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
    }

    template<uint8_t REP, uint32_t IN_T_STRIDE, uint32_t IN_HI_GAP, uint8_t IN_REP_STRIDE,
             uint32_t OUT_U_STRIDE, uint8_t OUT_REP_STRIDE, bool OUT_SPLIT4 = false,
             ColumnOrder ORDER = ColumnOrder::Natural, bool EXT_S0 = false>
    __aicore__ inline void Fft8Dif3SliceToS2(__ubuf__ float* workRe, __ubuf__ float* workIm,
                                             __ubuf__ float* inRe, __ubuf__ float* inIm,
                                             __ubuf__ float* tmpRe, __ubuf__ float* tmpIm,
                                             __ubuf__ float* sc0, __ubuf__ float* sc2,
                                             __ubuf__ float* extS0Re, __ubuf__ float* extS0Im, bool useExtS0)
    {
        constexpr float rt = 0.7071067811865475244f;
        __ubuf__ float* e0r = workRe + 0U;    __ubuf__ float* e2r = workRe + 576U;
        __ubuf__ float* e1r = workRe + 1152U; __ubuf__ float* e3r = workRe + 1728U;
        __ubuf__ float* o0r = workRe + 2304U; __ubuf__ float* o2r = workRe + 2880U;
        __ubuf__ float* o1r = workRe + 3456U; __ubuf__ float* o3r = workRe + 4032U;
        __ubuf__ float* e0i = workIm + 0U;    __ubuf__ float* e2i = workIm + 576U;
        __ubuf__ float* e1i = workIm + 1152U; __ubuf__ float* e3i = workIm + 1728U;
        __ubuf__ float* o2i = workIm + 2304U; __ubuf__ float* o0i = workIm + 2880U;
        __ubuf__ float* o1i = workIm + 3456U; __ubuf__ float* o3i = workIm + 4032U;

        if constexpr (EXT_S0) {
            const uint8_t s0RS = useExtS0 ? 8U : IN_REP_STRIDE;
            __ubuf__ float* p0r = useExtS0 ? extS0Re : inRe;
            VAdd(e0r, p0r, inRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VSub(o0r, p0r, inRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
        } else {
            VAdd(e0r, inRe + 0U * IN_T_STRIDE, inRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o0r, inRe + 0U * IN_T_STRIDE, inRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        }
        VAdd(e1r, inRe + 1U * IN_T_STRIDE, inRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o1r, inRe + 1U * IN_T_STRIDE, inRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e2r, inRe + 2U * IN_T_STRIDE, inRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o2r, inRe + 2U * IN_T_STRIDE, inRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e3r, inRe + 3U * IN_T_STRIDE, inRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o3r, inRe + 3U * IN_T_STRIDE, inRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);

        if constexpr (EXT_S0) {
            const uint8_t s0RS = useExtS0 ? 8U : IN_REP_STRIDE;
            __ubuf__ float* p0i = useExtS0 ? extS0Im : inIm;
            VAdd(e0i, p0i, inIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VSub(o0i, p0i, inIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
        } else {
            VAdd(e0i, inIm + 0U * IN_T_STRIDE, inIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o0i, inIm + 0U * IN_T_STRIDE, inIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        }
        VAdd(e1i, inIm + 1U * IN_T_STRIDE, inIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o1i, inIm + 1U * IN_T_STRIDE, inIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e2i, inIm + 2U * IN_T_STRIDE, inIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o2i, inIm + 2U * IN_T_STRIDE, inIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e3i, inIm + 3U * IN_T_STRIDE, inIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o3i, inIm + 3U * IN_T_STRIDE, inIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* es1i = sc0 + 0U;    __ubuf__ float* ed1r = sc0 + 512U;
        __ubuf__ float* p1   = sc0 + 1024U; __ubuf__ float* q3   = sc0 + 1600U;
        __ubuf__ float* es0r = sc0 + 2112U; __ubuf__ float* ed0r = sc0 + 2624U;
        __ubuf__ float* os0r = sc0 + 3136U; __ubuf__ float* od0r = sc0 + 3648U;
        __ubuf__ float* es1r = sc2 + 0U;    __ubuf__ float* ed1i = sc2 + 512U;
        __ubuf__ float* q1   = sc2 + 1024U; __ubuf__ float* p3   = sc2 + 1600U;
        __ubuf__ float* es0i = sc2 + 2112U; __ubuf__ float* ed0i = sc2 + 2624U;
        __ubuf__ float* os0i = sc2 + 3136U; __ubuf__ float* od0i = sc2 + 3648U;

        VAdd(es0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);

        if constexpr (INVERSE != 0U) {
            VSub(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            VAdd(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        constexpr uint32_t kOd1Off = (INVERSE != 0U) ? 576U : 512U;
        __ubuf__ float* os1rIn = tmpRe + 0U; __ubuf__ float* od1iIn = tmpRe + kOd1Off;
        __ubuf__ float* os1iIn = tmpIm + 0U; __ubuf__ float* od1rIn = tmpIm + kOd1Off;
        if constexpr (INVERSE != 0U) {
            VSub(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            VAdd(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(0U, 4U, workRe, es0r, es1r);
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(0U, 4U, workIm, es0i, es1i);
        if constexpr (INVERSE != 0U) {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(6U, 2U, workRe, ed0r, ed1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(2U, 6U, workIm, ed0i, ed1r);
        } else {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(2U, 6U, workRe, ed0r, ed1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(6U, 2U, workIm, ed0i, ed1r);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1r = sc2 + 0U; __ubuf__ float* od1i = sc2 + 512U;
        __ubuf__ float* os1i = sc0 + 0U; __ubuf__ float* od1r = sc0 + 512U;
        if constexpr (INVERSE != 0U) {
            VMuls(os1r, os1rIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(od1i, od1iIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(os1i, os1iIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(od1r, od1rIn, rt, REP, 1U, 1U, 8U, 8U);
        } else {
            VMuls(os1r, os1rIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
            VMuls(os1i, os1iIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(1U, 5U, workRe, os0r, os1r);
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(1U, 5U, workIm, os0i, os1i);
        if constexpr (INVERSE != 0U) {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(7U, 3U, workRe, od0r, od1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(3U, 7U, workIm, od0i, od1r);
        } else {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(3U, 7U, workRe, od0r, od1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, OUT_SPLIT4, ORDER>(7U, 3U, workIm, od0i, od1r);
        }
    }

    template<uint8_t REP, uint32_t IN_T_STRIDE, uint32_t IN_HI_GAP, uint8_t IN_REP_STRIDE,
             uint32_t OUT_U_STRIDE, uint8_t OUT_REP_STRIDE, ColumnOrder ORDER = ColumnOrder::Natural, bool EXT_IN = false>
    __aicore__ inline void Fft8Dif3SliceFromS2(__ubuf__ float* outRe, __ubuf__ float* outIm,
                                               __ubuf__ float* workRe, __ubuf__ float* workIm,
                                               __ubuf__ float* tmpR, __ubuf__ float* tmpI,
                                               __ubuf__ float* sc0, __ubuf__ float* sc2,
                                               __ubuf__ float* inRe17 = nullptr, __ubuf__ float* inIm17 = nullptr)
    {
        constexpr float rt = 0.7071067811865475244f;
        __ubuf__ float* sRe = EXT_IN ? inRe17 : workRe;
        __ubuf__ float* sIm = EXT_IN ? inIm17 : workIm;
        __ubuf__ float* e0r = tmpR + 0U;    __ubuf__ float* e2r = tmpR + 576U;
        __ubuf__ float* e1r = tmpR + 1152U; __ubuf__ float* e3r = tmpR + 1728U;
        __ubuf__ float* o0r = tmpR + 2304U; __ubuf__ float* o2r = tmpR + 2880U;
        __ubuf__ float* o1r = tmpR + 3456U; __ubuf__ float* o3r = tmpR + 4032U;
        __ubuf__ float* e0i = tmpI + 0U;    __ubuf__ float* e2i = tmpI + 576U;
        __ubuf__ float* e1i = tmpI + 1152U; __ubuf__ float* e3i = tmpI + 1728U;
        __ubuf__ float* o0i = tmpI + 2304U; __ubuf__ float* o2i = tmpI + 2880U;
        __ubuf__ float* o3i = tmpI + 3456U; __ubuf__ float* o1i = tmpI + 4032U;

        VAdd(e0r, workRe + 0U * IN_T_STRIDE, sRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o0r, workRe + 0U * IN_T_STRIDE, sRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e1r, sRe + 1U * IN_T_STRIDE,    sRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o1r, sRe + 1U * IN_T_STRIDE,    sRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e2r, sRe + 2U * IN_T_STRIDE,    sRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o2r, sRe + 2U * IN_T_STRIDE,    sRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e3r, sRe + 3U * IN_T_STRIDE,    sRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o3r, sRe + 3U * IN_T_STRIDE,    sRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);

        VAdd(e0i, workIm + 0U * IN_T_STRIDE, sIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o0i, workIm + 0U * IN_T_STRIDE, sIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e1i, sIm + 1U * IN_T_STRIDE,    sIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o1i, sIm + 1U * IN_T_STRIDE,    sIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e2i, sIm + 2U * IN_T_STRIDE,    sIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o2i, sIm + 2U * IN_T_STRIDE,    sIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VAdd(e3i, sIm + 3U * IN_T_STRIDE,    sIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        VSub(o3i, sIm + 3U * IN_T_STRIDE,    sIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* es0r = workRe + 0U;    __ubuf__ float* ed0r = workRe + 512U;
        __ubuf__ float* os0r = workRe + 1024U; __ubuf__ float* od0r = workRe + 1536U;
        __ubuf__ float* es1i = workRe + 2048U; __ubuf__ float* ed1r = workRe + 2560U;
        __ubuf__ float* p1   = workRe + 3072U; __ubuf__ float* q1   = workRe + 3584U;
        __ubuf__ float* es1r = workIm + 0U;    __ubuf__ float* ed1i = workIm + 512U;
        __ubuf__ float* os0i = workIm + 1024U; __ubuf__ float* od0i = workIm + 1536U;
        __ubuf__ float* es0i = workIm + 2048U; __ubuf__ float* ed0i = workIm + 2560U;
        __ubuf__ float* p3   = workIm + 3072U; __ubuf__ float* q3   = workIm + 3584U;

        VAdd(es0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        VAdd(es1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);

        if constexpr (INVERSE != 0U) {
            VSub(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            VAdd(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        constexpr uint32_t kSc0BankFix = (INVERSE != 0U) ? 128U : 0U;
        __ubuf__ float* os1rIn = sc0 + kSc0BankFix;        __ubuf__ float* od1iIn = sc0 + kSc0BankFix + 512U;
        __ubuf__ float* os1iIn = sc2 + 0U;                 __ubuf__ float* od1rIn = sc2 + 512U;
        if constexpr (INVERSE != 0U) {
            VSub(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            VAdd(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(0U, 4U, outRe, es0r, es1r);
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(0U, 4U, outIm, es0i, es1i);
        if constexpr (INVERSE != 0U) {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(6U, 2U, outRe, ed0r, ed1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(2U, 6U, outIm, ed0i, ed1r);
        } else {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(2U, 6U, outRe, ed0r, ed1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(6U, 2U, outIm, ed0i, ed1r);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float* os1r = workIm + 0U;    __ubuf__ float* od1i = workIm + 512U;
        __ubuf__ float* os1i = workRe + 2048U; __ubuf__ float* od1r = workRe + 2560U;
        VMuls(os1r, os1rIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
        VMuls(os1i, os1iIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(1U, 5U, outRe, os0r, os1r);
        EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(1U, 5U, outIm, os0i, os1i);
        if constexpr (INVERSE != 0U) {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(7U, 3U, outRe, od0r, od1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(3U, 7U, outIm, od0i, od1r);
        } else {
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(3U, 7U, outRe, od0r, od1i);
            EmitAddSub<REP, OUT_U_STRIDE, OUT_REP_STRIDE, false, ORDER>(7U, 3U, outIm, od0i, od1r);
        }
    }

public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
    {
        uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rawBlocks = static_cast<uint32_t>(GetBlockNum());
        const uint32_t activeBlocks = (rawBlocks == 20U) ? 16U : rawBlocks;
        if constexpr (INVERSE != 0U) {
            if (rawBlocks == 20U && block >= 4U) { block = (block < 8U) ? 16U : (block - 4U); }
        }
        if (block >= activeBlocks) { return; }
        constexpr uint32_t kPktWords = ROWS == 64U ? 592U : (INVERSE != 0U ? 576U : 512U);
        constexpr uint32_t kMetaOffW128 = 0U;
        constexpr uint32_t kMetaOffTw64 = 128U;
        constexpr uint32_t kMetaOffTw32 = 256U;

        const uint32_t halfBlocks = activeBlocks >> 1U;
        uint32_t batch = 0U;
        uint32_t f = 0U;
        uint32_t metaSlot = 0U;
        if constexpr (ROWS == 64U) {
        const bool hi = block >= halfBlocks;
        const uint32_t local = hi ? block - halfBlocks : block;
        const uint32_t count = (ROWS == 64U) ? halfBlocks : (halfBlocks >> 1U);
        const uint32_t natural = (ROWS == 64U) ? local : (local >> 1U);
        batch = hi ? count - 1U - natural : natural;
        if constexpr (ROWS == 64U) {
            f = hi ? 1U : 0U;
            f ^= ((batch & 3U) == 1U) ? 1U : 0U;
            metaSlot = (f << 3U) | (batch & 7U);
        } else {
            const uint32_t bandPair = ((local & 1U) ^ (batch & 1U));
            f = (bandPair << 1U) | (hi ? 1U : 0U);
            metaSlot = (f << 2U) | (batch & 3U);
        }

        } else {
        if constexpr (ROWS == 64U) {
            const bool hi = (block >= halfBlocks);
            f = hi ? 1U : 0U;
            batch = hi ? (block - halfBlocks) : block;
            metaSlot = (f << 3U) | (batch & 7U);
        } else {
            const uint32_t hi = (block >= halfBlocks) ? 1U : 0U;
            const uint32_t sub = hi ? (block - halfBlocks) : block;
            batch = sub >> 1U;
            f = ((sub & 1U) << 1U) | hi;
            metaSlot = (f << 2U) | (batch & 3U);
        }

        }
        __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(batch) * ROWS * 256ULL;
        __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(batch) * ROWS * 256ULL + f * 256U;
        __gm__ float* metaPtr = reinterpret_cast<__gm__ float*>(tiling) + kFourierMetadataOffsetWords + 56U;
        [[maybe_unused]] typename std::conditional<INVERSE != 0U, uint32_t, GlobalTensor<float>>::type xGm{}, yGm{}, metaGm{};
        if constexpr (INVERSE == 0U) {
            xGm.SetGlobalBuffer(xPtr, ROWS * 256U);
            yGm.SetGlobalBuffer(yPtr, ROWS * 256U);
            metaGm.SetGlobalBuffer(metaPtr, 10240U);
        }

        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        const uint64_t ubBase = reinterpret_cast<uint64_t>(ubPtr);
        __ubuf__ float* reA    = ubPtr + kReA;
        __ubuf__ float* reB    = ubPtr + kReB;
        __ubuf__ float* sc0    = ubPtr + kSc0;
        __ubuf__ float* imA    = ubPtr + kImA;
        __ubuf__ float* imB    = ubPtr + kImB;
        __ubuf__ float* sc2    = ubPtr + kSc2;
        __ubuf__ float* workRe = ubPtr + kWorkRe;
        __ubuf__ float* workIm = ubPtr + kWorkIm;

        __ubuf__ float* s1InRe = reA;
        __ubuf__ float* s1InIm = imA;
        if constexpr (ROWS == 64U && INVERSE != 0U) {
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + kMetaTmp), (__gm__ void*)(metaPtr + metaSlot * kPktWords), 0, 1U, (kPktWords / 8U), 0U, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const bool swapW = ((((batch >> 2) ^ f) & 1U) != 0U);
            const uint32_t w0Lo = swapW ? 4096U  : 0U;
            const uint32_t w0Hi = swapW ? 12288U : 8192U;
            const uint32_t w1Lo = swapW ? 0U     : 4096U;
            const uint32_t w1Hi = swapW ? 8192U  : 12288U;
            const bool fZero = (f == 0U);
            const uint32_t uFirst  = fZero ? 0U     : 16448U;
            const uint32_t uSecond = fZero ? 16448U : 0U;
            const uint32_t gFirst  = fZero ? w0Lo   : w0Hi;
            const uint32_t gSecond = fZero ? w0Hi   : w0Lo;
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + uFirst),          (__gm__ void*)(xPtr + gFirst),          0, 1U, 256U, 0U, 0U);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + uSecond),         (__gm__ void*)(xPtr + gSecond),         0, 1U, 256U, 0U, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + uFirst + 2048U),  (__gm__ void*)(xPtr + gFirst + 2048U),  0, 1U, 256U, 0U, 0U);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + uSecond + 2048U), (__gm__ void*)(xPtr + gSecond + 2048U), 0, 1U, 256U, 0U, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            const uint32_t u1First  = fZero ? 4672U  : 21760U;
            const uint32_t u1Second = fZero ? 21760U : 4672U;
            const uint32_t g1First  = fZero ? w1Lo   : w1Hi;
            const uint32_t g1Second = fZero ? w1Hi   : w1Lo;
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u1First),          (__gm__ void*)(xPtr + g1First),          0, 1U, 256U, 0U, 0U);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u1Second),         (__gm__ void*)(xPtr + g1Second),         0, 1U, 256U, 0U, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u1First + 2048U),  (__gm__ void*)(xPtr + g1First + 2048U),  0, 1U, 256U, 0U, 0U);
            copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u1Second + 2048U), (__gm__ void*)(xPtr + g1Second + 2048U), 0, 1U, 256U, 0U, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            set_atomic_none();
            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            __ubuf__ float* pW128 = ubPtr + kW128ReE;
            #pragma clang loop unroll(disable)
            for (uint32_t bi = 0U; bi < 4U; ++bi, pW128 += 8U) {
                VBrcb(pW128,         ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
                VBrcb(pW128 + 2048U, ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            }

            if (f == 0U) {
                Fold64InvEvenStage0(ubPtr, swapW);
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SubToPitch264Half(workRe,         ubPtr + 0U,    ubPtr + 16448U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                SubToPitch264Half(workRe + 2112U, ubPtr + 2048U, ubPtr + 18496U);
                PipeBarrier<PIPE_V>();
                __ubuf__ float* dBase = ubPtr + kMetaTmp + 512U;
                __ubuf__ float* d0 = dBase + (swapW ? 48U : 32U);
                __ubuf__ float* d1 = dBase + (swapW ? 32U : 48U);
                VnchwFromUb<false>(d0 + 0U, dBase + 0U,  16U, 16U, 1U);
                VnchwFromUb<true> (d0 + 8U, dBase + 8U,  16U, 16U, 1U);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                SubToPitch264Half(workIm,         ubPtr + 4672U, ubPtr + 21760U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                SubToPitch264Half(workIm + 2112U, ubPtr + 6720U, ubPtr + 23808U);
                PipeBarrier<PIPE_V>();
                VnchwFromUb<false>(d1 + 0U, dBase + 16U, 16U, 16U, 1U);
                VnchwFromUb<true> (d1 + 8U, dBase + 24U, 16U, 16U, 1U);
            }
            PipeBarrier<PIPE_V>();
            s1InIm = imA + 64U;
        } else if constexpr (ROWS == 64U) {
            DataCopy(ub[kMetaTmp], metaGm[metaSlot * kPktWords], kPktWords);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            const bool swapW = ((((batch >> 2) ^ f) & 1U) != 0U);
            const uint32_t w0Lo = swapW ? 4096U  : 0U;
            const uint32_t w0Hi = swapW ? 12288U : 8192U;
            const uint32_t w1Lo = swapW ? 0U     : 4096U;
            const uint32_t w1Hi = swapW ? 8192U  : 12288U;
            if (f == 0U) {
                DataCopy(ub[0U],      xGm[w0Lo],         2048U);
                DataCopy(ub[16448U],  xGm[w0Hi],         2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ub[2048U],   xGm[w0Lo + 2048U], 2048U);
                DataCopy(ub[18496U],  xGm[w0Hi + 2048U], 2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            } else {
                DataCopy(ub[16448U],  xGm[w0Hi],         2048U);
                DataCopy(ub[0U],      xGm[w0Lo],         2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ub[18496U],  xGm[w0Hi + 2048U], 2048U);
                DataCopy(ub[2048U],   xGm[w0Lo + 2048U], 2048U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            DataCopy(ub[4672U],   xGm[w1Lo], 4096U);
            DataCopy(ub[21760U],  xGm[w1Hi], 4096U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            set_atomic_none();
            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            VBrcb(ubPtr + kW128ReE + 0U,  ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 8U,  ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 16U, ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 24U, ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 0U,  ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 8U,  ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 16U, ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 24U, ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (f == 0U) { AddToPitch264Half(workRe,         ubPtr + 0U,    ubPtr + 16448U); }
            else         { SubToPitch264Half(workRe,         ubPtr + 0U,    ubPtr + 16448U); }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            if (f == 0U) { AddToPitch264Half(workRe + 2112U, ubPtr + 2048U, ubPtr + 18496U); }
            else         { SubToPitch264Half(workRe + 2112U, ubPtr + 2048U, ubPtr + 18496U); }
            PipeBarrier<PIPE_V>();
            __ubuf__ float* dBase = ubPtr + kMetaTmp + 512U;
            __ubuf__ float* d0 = dBase + (swapW ? 48U : 32U);
            __ubuf__ float* d1 = dBase + (swapW ? 32U : 48U);
            VnchwFromUb<false>(d0 + 0U, dBase + 0U,  16U, 16U, 1U);
            VnchwFromUb<true> (d0 + 8U, dBase + 8U,  16U, 16U, 1U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (f == 0U) { AddToPitch264(workIm, ubPtr + 4672U, ubPtr + 21760U); }
            else         { SubToPitch264(workIm, ubPtr + 4672U, ubPtr + 21760U); }
            PipeBarrier<PIPE_V>();
            VnchwFromUb<false>(d1 + 0U, dBase + 16U, 16U, 16U, 1U);
            VnchwFromUb<true> (d1 + 8U, dBase + 24U, 16U, 16U, 1U);
            PipeBarrier<PIPE_V>();
            s1InIm = imA + 64U;
        } else {
            if constexpr (INVERSE != 0U) {
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + kMetaTmp), (__gm__ void*)(metaPtr + metaSlot * kPktWords), 0, 1U, (kPktWords / 8U), 0U, 0U);
            } else {
                DataCopy(ub[kMetaTmp], metaGm[metaSlot * kPktWords], kPktWords);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            const bool isOddF    = ((f & 1U) != 0U);
            const bool swapPairs = ((((f >> 1U) ^ (batch & 1U)) & 1U) != 0U);
            const bool swapWave  = ((((f & 1U) ^ ((batch >> 1U) & 1U)) & 1U) != 0U);
            const uint32_t aLoGm = swapPairs ? 8192U  : 0U;
            const uint32_t aHiGm = swapPairs ? 24576U : 16384U;
            const uint32_t bLoGm = swapPairs ? 0U     : 8192U;
            const uint32_t bHiGm = swapPairs ? 16384U : 24576U;
            const uint32_t w0Off = swapWave ? 4096U : 0U;
            const uint32_t w2Off = swapWave ? 0U    : 4096U;
            const uint32_t rg0   = swapWave ? 1U    : 0U;
            const uint32_t rg1   = swapWave ? 0U    : 1U;
            if constexpr (INVERSE != 0U) {
                const uint32_t u0a = isOddF ? 16448U : 0U;
                const uint32_t u0b = isOddF ? 0U     : 16448U;
                const uint32_t g0a = (isOddF ? aHiGm : aLoGm) + w0Off;
                const uint32_t g0b = (isOddF ? aLoGm : aHiGm) + w0Off;
                const uint32_t g1a = (isOddF ? bHiGm : bLoGm) + w0Off;
                const uint32_t g1b = (isOddF ? bLoGm : bHiGm) + w0Off;
                const uint32_t g2a = (isOddF ? aHiGm : aLoGm) + w2Off;
                const uint32_t g2b = (isOddF ? aLoGm : aHiGm) + w2Off;
                const uint32_t g3a = (isOddF ? bHiGm : bLoGm) + w2Off;
                const uint32_t g3b = (isOddF ? bLoGm : bHiGm) + w2Off;
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a),         (__gm__ void*)(xPtr + g0a), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b),         (__gm__ void*)(xPtr + g0b), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 4096U), (__gm__ void*)(xPtr + g1a), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 4096U), (__gm__ void*)(xPtr + g1b), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 8192U), (__gm__ void*)(xPtr + g2a), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 8192U), (__gm__ void*)(xPtr + g2b), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 12288U),(__gm__ void*)(xPtr + g3a), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 12288U),(__gm__ void*)(xPtr + g3b), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            } else {
                DataCopy(ub[0U],     xGm[aLoGm + w0Off], 4096U);
                DataCopy(ub[16448U], xGm[aHiGm + w0Off], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(ub[4096U],  xGm[bLoGm + w0Off], 4096U);
                DataCopy(ub[20544U], xGm[bHiGm + w0Off], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                DataCopy(ub[8192U],  xGm[aLoGm + w2Off], 4096U);
                DataCopy(ub[24640U], xGm[aHiGm + w2Off], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                DataCopy(ub[12288U], xGm[bLoGm + w2Off], 4096U);
                DataCopy(ub[28736U], xGm[bHiGm + w2Off], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            set_atomic_none();
            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            VBrcb(ubPtr + kW128ReE + 0U,  ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 8U,  ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 16U, ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ReE + 24U, ubPtr + kMetaTmp + kMetaOffW128,       4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 0U,  ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 8U,  ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 16U, ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);
            VBrcb(ubPtr + kW128ImE + 24U, ubPtr + kMetaTmp + kMetaOffW128 + 64U, 4U, 32U, 8U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (!isOddF) {
                VAdd(workRe, ubPtr + 0U, ubPtr + 16448U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                VAdd(workIm, ubPtr + 4096U, ubPtr + 20544U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                if (f == 0U) { AddToPitch264(ubPtr, workRe, workIm); }
                else if (swapPairs) { SubToPitch264(ubPtr, workIm, workRe); }
                else { SubToPitch264(ubPtr, workRe, workIm); }
                PipeBarrier<PIPE_V>();
                if constexpr (INVERSE != 0U) {
                    __ubuf__ float* table = ubPtr + kMetaTmp;
                    VnchwFromUb<false>(table + (rg0 ? 512U : 312U), table + 184U, 16U, 16U, 1U);
                    VnchwFromUb<true>(table + (rg0 ? 520U : 376U), table + 248U, 16U, 16U, 1U);
                } else {
                    DeinterleavePitch264HalfRows(ubBase, 0U, kWorkRe, kImA + 64U, rg0);
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                VAdd(workIm, ubPtr + 8192U, ubPtr + 24640U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                VAdd(ubPtr + 21760U, ubPtr + 12288U, ubPtr + 28736U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                if (f == 0U) { AddToPitch264(ubPtr, workIm, ubPtr + 21760U); }
                else if (swapPairs) { SubToPitch264(ubPtr, ubPtr + 21760U, workIm); }
                else { SubToPitch264(ubPtr, workIm, ubPtr + 21760U); }
                PipeBarrier<PIPE_V>();
                if constexpr (INVERSE != 0U) {
                    __ubuf__ float* table = ubPtr + kMetaTmp;
                    VnchwFromUb<false>(table + (rg1 ? 512U : 312U), table + 184U, 16U, 16U, 1U);
                    VnchwFromUb<true>(table + (rg1 ? 520U : 376U), table + 248U, 16U, 16U, 1U);
                } else {
                    DeinterleavePitch264HalfRows(ubBase, 0U, kWorkRe, kImA + 64U, rg1);
                }

                PipeBarrier<PIPE_V>();
                s1InRe = workRe;
                s1InIm = imA + 64U;
            } else {
                SubToPitch520(workRe,        ubPtr + 0U,    ubPtr + 16448U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                SubToPitch520(workRe + 256U, ubPtr + 4096U, ubPtr + 20544U);
                PipeBarrier<PIPE_V>();
                if constexpr (INVERSE != 0U) {
                    __ubuf__ float* table = ubPtr + kMetaTmp;
                    VnchwFromUb<false>(table + (rg0 ? 312U : 248U), table + 184U, 64U, 16U, 1U);
                } else {
                    DeinterleavePitch520Contig64(ubBase, kWorkRe, 0U, 16448U, rg0);
                }
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                SubToPitch520(workRe,        ubPtr + 8192U,  ubPtr + 24640U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                SubToPitch520(workRe + 256U, ubPtr + 12288U, ubPtr + 28736U);
                PipeBarrier<PIPE_V>();
                if constexpr (INVERSE != 0U) {
                    __ubuf__ float* table = ubPtr + kMetaTmp;
                    VnchwFromUb<false>(table + (rg1 ? 312U : 248U), table + 184U, 64U, 16U, 1U);
                } else {
                    DeinterleavePitch520Contig64(ubBase, kWorkRe, 0U, 16448U, rg1);
                }
                PipeBarrier<PIPE_V>();

                __ubuf__ float* uRe = swapPairs ? (ubPtr + 4096U)  : (ubPtr + 0U);
                __ubuf__ float* uIm = swapPairs ? (ubPtr + 20544U) : (ubPtr + 16448U);
                __ubuf__ float* vRe = swapPairs ? (ubPtr + 0U)     : (ubPtr + 4096U);
                __ubuf__ float* vIm = swapPairs ? (ubPtr + 16448U) : (ubPtr + 20544U);
                const bool plusI = (INVERSE != 0U) ? (f == 1U) : (f == 3U);
                if (plusI) {
                    VSub(workRe,         uRe,         vIm,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workRe + 2112U, uRe + 2048U, vIm + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workIm,         uIm,         vRe,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workIm + 2112U, uIm + 2048U, vRe + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                } else {
                    VAdd(workRe,         uRe,         vIm,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workRe + 2112U, uRe + 2048U, vIm + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workIm,         uIm,         vRe,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workIm + 2112U, uIm + 2048U, vRe + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                PipeBarrier<PIPE_V>();
                s1InRe = workRe;
                s1InIm = workIm;
            }
        }


        VAdd(imB + 0U,    s1InRe + 0U,    s1InRe + 2112U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VAdd(imB + 2112U, s1InRe + 1024U, s1InRe + 3136U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VSub(sc2 + 64U,   s1InRe + 0U,    s1InRe + 2112U, 32U, 1U, 1U, 1U, 8U,  8U, 8U);
        VAdd(reB + 0U,    s1InIm + 0U,    s1InIm + 2112U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VAdd(reB + 2112U, s1InIm + 1024U, s1InIm + 3136U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VSub(sc0 + 64U,   s1InIm + 0U,    s1InIm + 2112U, 32U, 1U, 1U, 1U, 8U,  8U, 8U);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* w128Re = ubPtr + kW128ReE;
        __ubuf__ float* w128Im = ubPtr + kW128ImE;
        VMul(reA + 0U,     sc2 + 64U, w128Re, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        VMul(workIm + 0U,  sc0 + 64U, w128Im, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        VMul(workRe + 64U, sc2 + 64U, w128Im, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        VMul(imA + 0U,     sc0 + 64U, w128Re, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        VSub(imB + 8U,    reA + 0U,       workIm + 0U,    16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VSub(imB + 2120U, reA + 1024U,    workIm + 1024U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VAdd(reB + 8U,    workRe + 64U,   imA + 0U,       16U, 2U, 1U, 1U, 16U, 8U, 8U);
        VAdd(reB + 2120U, workRe + 1088U, imA + 1024U,    16U, 2U, 1U, 1U, 16U, 8U, 8U);
        PipeBarrier<PIPE_V>();


        if constexpr (ROWS == 64U && INVERSE != 0U) {
            Fft8Dif3SliceToS2<8U, 512U, 64U, 8U, 576U, 8U, true, ColumnOrder::FirstDigit, false>(workRe, workIm, imB, reB, reB, imB, sc0, sc2, imB, reB, false);
            VCopy(sc2 + 64U,  workRe + 64U,  8U, 1U, 1U, 8U, 8U);
            VCopy(reB + 64U,  workIm + 64U,  8U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1216U, workRe + 1216U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1216U, workIm + 1216U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1280U, workRe + 1280U, 0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 1280U, workIm + 1280U, 0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 1344U, workRe + 1344U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1344U, workIm + 1344U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3520U, workRe + 3520U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3520U, workIm + 3520U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 640U, workRe + 640U, 0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 640U, workIm + 640U, 0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 2432U, workRe + 2432U, 0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2432U, workIm + 2432U, 0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1536U, workRe + 1536U, 0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VMuls(reB + 1536U, workIm + 1536U, 0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VMuls(sc2 + 1600U, workRe + 1600U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 168U, 168U);
            VMuls(reB + 1600U, workIm + 1600U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 168U, 168U);
            VMuls(sc2 + 2496U, workRe + 2496U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 2496U, workIm + 2496U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 1664U, workRe + 1664U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1664U, workIm + 1664U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4096U, workRe + 4096U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4096U, workIm + 4096U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 704U, workRe + 704U, 0x1.6a09e667f3bcdp-1f, 2U, 1U, 1U, 240U, 240U);
            VMuls(reB + 704U, workIm + 704U, 0x1.6a09e667f3bcdp-1f, 2U, 1U, 1U, 240U, 240U);
            VMuls(sc2 + 3648U, workRe + 3648U, 0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3648U, workIm + 3648U, 0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1856U, workRe + 1856U, 0x1.1c73b39ae68c9p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 1856U, workIm + 1856U, 0x1.1c73b39ae68c9p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 768U, workRe + 768U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 248U, 248U);
            VMuls(reB + 768U, workIm + 768U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 248U, 248U);
            VMuls(sc2 + 3008U, workRe + 3008U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 96U, 96U);
            VMuls(reB + 3008U, workIm + 3008U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 96U, 96U);
            VMuls(sc2 + 2816U, workRe + 2816U, 0x1.8f8b83c69a60dp-3f, 2U, 1U, 1U, 168U, 168U);
            VMuls(reB + 2816U, workIm + 2816U, 0x1.8f8b83c69a60dp-3f, 2U, 1U, 1U, 168U, 168U);
            VMuls(sc2 + 1920U, workRe + 1920U, 0x1.917a6bc29b438p-4f, 2U, 1U, 1U, 240U, 240U);
            VMuls(reB + 1920U, workIm + 1920U, 0x1.917a6bc29b438p-4f, 2U, 1U, 1U, 240U, 240U);
            VMuls(sc2 + 896U, workIm + 896U, -1.0f, 1U, 1U, 1U, 8U, 8U);
            VCopy(reB + 896U, workRe + 896U,  1U,   1U, 1U, 8U, 8U);
            VMuls(sc2 + 3072U, workRe + 3072U, -0x1.8f8b83c69a608p-3f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 3072U, workIm + 3072U, -0x1.8f8b83c69a608p-3f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 960U, workRe + 960U, -0x1.87de2a6aea962p-2f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 960U, workIm + 960U, -0x1.87de2a6aea962p-2f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 3968U, workRe + 3968U, -0x1.e2b5d3806f63cp-2f, 2U, 1U, 1U, 32U, 32U);
            VMuls(reB + 3968U, workIm + 3968U, -0x1.e2b5d3806f63cp-2f, 2U, 1U, 1U, 32U, 32U);
            VMuls(sc2 + 1024U, workRe + 1024U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1024U, workIm + 1024U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3200U, workRe + 3200U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3200U, workIm + 3200U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 2112U, workRe + 2112U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2112U, workIm + 2112U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1088U, workRe + 1088U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1088U, workIm + 1088U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4352U, workRe + 4352U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4352U, workIm + 4352U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 2176U, workRe + 2176U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 2176U, workIm + 2176U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 2240U, workRe + 2240U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2240U, workIm + 2240U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4416U, workRe + 4416U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4416U, workIm + 4416U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3328U, workRe + 3328U, -0x1.d906bcf328d47p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3328U, workIm + 3328U, -0x1.d906bcf328d47p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3392U, workRe + 3392U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 3392U, workIm + 3392U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 4544U, workRe + 4544U, 0x1.917a6bc29b407p-4f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4544U, workIm + 4544U, 0x1.917a6bc29b407p-4f, 1U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            VAxpy(sc2 + 1280U, workIm + 1280U, -0x1.8f8b83c69a60ap-3f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 1280U, workRe + 1280U, 0x1.8f8b83c69a60ap-3f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 1216U, workIm + 1216U, -0x1.917a6bc29b42cp-4f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1216U, workRe + 1216U, 0x1.917a6bc29b42cp-4f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 640U, workIm + 640U, -0x1.87de2a6aea963p-2f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 640U, workRe + 640U, 0x1.87de2a6aea963p-2f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 1344U, workIm + 1344U, -0x1.294062ed59f05p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1344U, workRe + 1344U, 0x1.294062ed59f05p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2432U, workIm + 2432U, -0x1.87de2a6aea963p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2432U, workRe + 2432U, 0x1.87de2a6aea963p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 3520U, workIm + 3520U, -0x1.294062ed59f05p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3520U, workRe + 3520U, 0x1.294062ed59f05p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1536U, workIm + 1536U, -0x1.e2b5d3806f63bp-2f, 2U, 1U, 1U, 32U, 32U);
            VAxpy(reB + 1536U, workRe + 1536U, 0x1.e2b5d3806f63bp-2f,  2U, 1U, 1U, 32U, 32U);
            VAxpy(sc2 + 1600U, workIm + 1600U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 168U, 168U);
            VAxpy(reB + 1600U, workRe + 1600U, 0x1.1c73b39ae68c8p-1f,  2U, 1U, 1U, 168U, 168U);
            VAxpy(sc2 + 1664U, workIm + 1664U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1664U, workRe + 1664U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2496U, workIm + 2496U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 2496U, workRe + 2496U, 0x1.1c73b39ae68c8p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 4096U, workIm + 4096U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4096U, workRe + 4096U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 704U, workIm + 704U, -0x1.6a09e667f3bccp-1f, 2U, 1U, 1U, 240U, 240U);
            VAxpy(reB + 704U, workRe + 704U, 0x1.6a09e667f3bccp-1f,  2U, 1U, 1U, 240U, 240U);
            VAxpy(sc2 + 768U, workIm + 768U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 248U, 248U);
            VAxpy(reB + 768U, workRe + 768U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 248U, 248U);
            VAxpy(sc2 + 3648U, workIm + 3648U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3648U, workRe + 3648U, 0x1.8bc806b151741p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2816U, workIm + 2816U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 168U, 168U);
            VAxpy(reB + 2816U, workRe + 2816U, 0x1.f6297cff75cb0p-1f,  2U, 1U, 1U, 168U, 168U);
            VAxpy(sc2 + 1856U, workIm + 1856U, -0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 1856U, workRe + 1856U, 0x1.a9b66290ea1a3p-1f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 1920U, workIm + 1920U, -0x1.fd88da3d12525p-1f, 2U, 1U, 1U, 240U, 240U);
            VAxpy(reB + 1920U, workRe + 1920U, 0x1.fd88da3d12525p-1f,  2U, 1U, 1U, 240U, 240U);
            VAxpy(sc2 + 3008U, workIm + 3008U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 96U, 96U);
            VAxpy(reB + 3008U, workRe + 3008U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 96U, 96U);
            VAxpy(sc2 + 3072U, workIm + 3072U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 3072U, workRe + 3072U, 0x1.f6297cff75cb0p-1f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 960U, workIm + 960U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 960U, workRe + 960U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3968U, workIm + 3968U, -0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VAxpy(reB + 3968U, workRe + 3968U, 0x1.c38b2f180bdb1p-1f,  2U, 1U, 1U, 32U, 32U);
            VAxpy(sc2 + 2112U, workIm + 2112U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2112U, workRe + 2112U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1024U, workIm + 1024U, -0x1.6a09e667f3bcdp-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1024U, workRe + 1024U, 0x1.6a09e667f3bcdp-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1088U, workIm + 1088U, -0x1.87de2a6aea965p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1088U, workRe + 1088U, 0x1.87de2a6aea965p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 3200U, workIm + 3200U, -0x1.6a09e667f3bcdp-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3200U, workRe + 3200U, 0x1.6a09e667f3bcdp-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2240U, workIm + 2240U, 0x1.294062ed59f01p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2240U, workRe + 2240U, -0x1.294062ed59f01p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4352U, workIm + 4352U, -0x1.87de2a6aea965p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4352U, workRe + 4352U, 0x1.87de2a6aea965p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4416U, workIm + 4416U, 0x1.294062ed59f01p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4416U, workRe + 4416U, -0x1.294062ed59f01p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2176U, workIm + 2176U, -0x1.8f8b83c69a617p-3f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 2176U, workRe + 2176U, 0x1.8f8b83c69a617p-3f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3392U, workIm + 3392U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 3392U, workRe + 3392U, -0x1.a9b66290ea1a3p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3328U, workIm + 3328U, 0x1.87de2a6aea961p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3328U, workRe + 3328U, -0x1.87de2a6aea961p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4544U, workIm + 4544U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4544U, workRe + 4544U, -0x1.fd88da3d12526p-1f,  1U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            Fft8Dif3SliceFromS2<8U, 64U, 64U, 72U, 528U, 8U, ColumnOrder::SecondDigit, true>(reB, imB, workRe, workIm, reA, imA, sc0, sc2, sc2, reB);
            PipeBarrier<PIPE_V>();
        } else {
                Fft8Dif3SliceToS2<8U, 512U, 64U, 8U, 576U, 8U, true, ColumnOrder::FirstDigit, false>(workRe, workIm, imB, reB, reB, imB, sc0, sc2, imB, reB, false);
        VBrcb(reA,        ubPtr + kMetaTmp + kMetaOffTw64,       9U, 72U, 7U);
        VBrcb(reA + 64U,  ubPtr + kMetaTmp + kMetaOffTw64,       9U, 72U, 7U);
        VBrcb(imA,        ubPtr + kMetaTmp + kMetaOffTw64 + 64U, 9U, 72U, 7U);
        VBrcb(imA + 64U,  ubPtr + kMetaTmp + kMetaOffTw64 + 64U, 9U, 72U, 7U);
        if constexpr (!(ROWS == 64U && INVERSE != 0U)) {
            VBrcb(ubPtr + kW128ReE + 0U,   ubPtr + kMetaTmp + kMetaOffTw32,       9U, 72U, 7U);
            VBrcb(ubPtr + kW128ReE + 64U,  ubPtr + kMetaTmp + kMetaOffTw32,       9U, 72U, 7U);
            VBrcb(ubPtr + kW128ReE + 128U, ubPtr + kMetaTmp + kMetaOffTw32 + 64U, 9U, 72U, 7U);
            VBrcb(ubPtr + kW128ReE + 192U, ubPtr + kMetaTmp + kMetaOffTw32 + 64U, 9U, 72U, 7U);
        }
        PipeBarrier<PIPE_V>();



        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            const uint32_t qSlot = qi * 576U + ((qi < 3U) ? 64U : 0U);
            VMul(sc2 + 64U + dstOff, workRe + wOff, reA + qSlot, 7U, 1U, 1U, 0U, 8U, 72U, 9U);
        }
        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            const uint32_t qSlot = qi * 576U + ((qi < 3U) ? 0U : 64U);
            VMul(imB + 64U + dstOff, workIm + wOff, reA + qSlot, 7U, 1U, 1U, 0U, 8U, 72U, 9U);
        }
        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            const uint32_t qSlot = qi * 576U + ((qi < 3U) ? 0U : 64U);
            VMul(sc0 + dstOff,       workIm + wOff, imA + qSlot, 7U, 1U, 1U, 0U, 8U, 72U, 9U);
        }
        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            const uint32_t qSlot = qi * 576U + ((qi < 3U) ? 64U : 0U);
            VMul(reB + dstOff,       workRe + wOff, imA + qSlot, 7U, 1U, 1U, 0U, 8U, 72U, 9U);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            VSub(workRe + wOff, sc2 + 64U + dstOff, sc0 + dstOff, 7U, 1U, 1U, 1U, 72U, 8U, 8U);
        }
        #pragma unroll
        for (uint32_t qi = 0U; qi < 7U; ++qi) {
            const uint32_t s = (qi < 3U) ? (qi + 1U) : (qi + 2U);
            const uint32_t wOff = 576U + s * 64U, dstOff = qi * 7U * 64U;
            VAdd(workIm + wOff, imB + 64U + dstOff, reB + dstOff, 7U, 1U, 1U, 1U, 72U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();


        Fft8Dif3SliceFromS2<8U, 64U, 64U, 72U, 528U, 8U, ColumnOrder::SecondDigit>(reB, imB, workRe, workIm, reA, imA, sc0, sc2);
        PipeBarrier<PIPE_V>();
        }
        TransposeFromUb(ubPtr + kMetaTmp + 384U);
        PipeBarrier<PIPE_V>();

        if constexpr (ROWS == 64U && INVERSE != 0U) {
            constexpr float rt = 0.7071067811865475244f;
            __ubuf__ float* wRe = workRe;
            __ubuf__ float* wIm = workIm + 64U;
            if (f == 0U) {
                Fold64InvEvenS2bc(ubPtr);
            } else {
                constexpr float sqrt2 = 1.4142135623730950488f;
                VSub(workRe + 0U,    imA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 512U,  imA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2176U, imA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2688U, imA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 0U,    reA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 512U,  reA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2112U, reA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2624U, reA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(sc0 + 0U,       imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(sc0 + 512U,     imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(sc0 + 1088U,    imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(sc0 + 1600U,    imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(sc2 + 0U,       reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(sc2 + 512U,     reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(sc2 + 1088U,    reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(sc2 + 1600U,    reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();

                VSub(workRe + 1088U, sc0 + 1088U,   sc2 + 0U,    16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VMuls(imA + 128U,    workRe + 0U,   sqrt2,       16U, 1U, 1U,     8U, 8U);
                VAdd(workIm + 1088U, sc2 + 1088U,   sc0 + 0U,    16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VMuls(reA + 64U,     workIm + 0U,   sqrt2,       16U, 1U, 1U,     8U, 8U);
                VSub(workRe + 3264U, sc0 + 0U,      sc2 + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VMuls(imA + 2048U,   workRe + 2176U, sqrt2,      16U, 1U, 1U,     8U, 8U);
                VAdd(workIm + 3200U, sc2 + 0U,      sc0 + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VMuls(reA + 2048U,   workIm + 2112U, sqrt2,      16U, 1U, 1U,     8U, 8U);
                PipeBarrier<PIPE_V>();

                EmitV8(0U, 2U, reB, imA + 128U,  workRe + 1088U);
                EmitV8(0U, 2U, imB, reA + 64U,   workIm + 1088U);
                EmitV8(3U, 1U, reB, imA + 2048U, workIm + 3200U);
                EmitV8(1U, 3U, imB, reA + 2048U, workRe + 3264U);
                PipeBarrier<PIPE_V>();

                VMuls(wRe, reB, 0x1.6a09e667f3bccp-14f, 8U, 1U, 1U, 72U, 72U);
                VMuls(wIm, imB, 0x1.6a09e667f3bccp-14f, 8U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 64U, reB + 64U, 0x1.684b9c80f1a8bp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 64U, imB + 64U, 0x1.684b9c80f1a8bp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1216U, reB + 1216U, 0x1.5a730c6c21c66p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1216U, imB + 1216U, 0x1.5a730c6c21c66p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2368U, reB + 2368U, 0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2368U, imB + 2368U, 0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3520U, reB + 3520U, 0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3520U, imB + 3520U, 0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 128U, reB + 128U, 0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 128U, imB + 128U, 0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1280U, reB + 1280U, 0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1280U, imB + 1280U, 0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2432U, reB + 2432U, 0x1.92469c0dcf32ep-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2432U, imB + 2432U, 0x1.92469c0dcf32ep-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3584U, reB + 3584U, 0x1.1a855dec071b6p-16f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3584U, imB + 3584U, 0x1.1a855dec071b6p-16f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 192U, reB + 192U, 0x1.5a730c6c21c66p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 192U, imB + 192U, 0x1.5a730c6c21c66p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1344U, reB + 1344U, 0x1.cb598cc4bee9fp-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1344U, imB + 1344U, 0x1.cb598cc4bee9fp-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2496U, reB + 2496U, 0x1.1be35182fe5b3p-17f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2496U, imB + 2496U, 0x1.1be35182fe5b3p-17f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3648U, reB + 3648U, -0x1.5553e3f5b5e58p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3648U, imB + 3648U, -0x1.5553e3f5b5e58p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 320U, reB + 320U, 0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 320U, imB + 320U, 0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1472U, reB + 1472U, 0x1.1517a7bdb3895p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1472U, imB + 1472U, 0x1.1517a7bdb3895p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2624U, reB + 2624U, -0x1.1517a7bdb3894p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2624U, imB + 2624U, -0x1.1517a7bdb3894p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3776U, reB + 3776U, -0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3776U, imB + 3776U, -0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 384U, reB + 384U, 0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 384U, imB + 384U, 0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1536U, reB + 1536U, 0x1.1be35182fe5b3p-17f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1536U, imB + 1536U, 0x1.1be35182fe5b3p-17f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2688U, reB + 2688U, -0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2688U, imB + 2688U, -0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3840U, reB + 3840U, -0x1.5a730c6c21c67p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3840U, imB + 3840U, -0x1.5a730c6c21c67p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 448U, reB + 448U, 0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 448U, imB + 448U, 0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1600U, reB + 1600U, -0x1.1a855dec071b3p-16f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1600U, imB + 1600U, -0x1.1a855dec071b3p-16f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2752U, reB + 2752U, -0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2752U, imB + 2752U, -0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3904U, reB + 3904U, -0x1.92469c0dcf32cp-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3904U, imB + 3904U, -0x1.92469c0dcf32cp-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 512U, reB + 512U, 0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 512U, imB + 512U, 0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 1664U, reB + 1664U, -0x1.5553e3f5b5e58p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 1664U, imB + 1664U, -0x1.5553e3f5b5e58p-15f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 2816U, reB + 2816U, -0x1.5a730c6c21c67p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 2816U, imB + 2816U, -0x1.5a730c6c21c67p-14f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wRe + 3968U, reB + 3968U, 0x1.1be35182fe590p-17f, 2U, 1U, 1U, 72U, 72U);
                VMuls(wIm + 3968U, imB + 3968U, 0x1.1be35182fe590p-17f, 2U, 1U, 1U, 72U, 72U);
                PipeBarrier<PIPE_V>();
                VAxpy(wRe + 64U, imB + 64U, -0x1.1be35182fe5aap-17f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 64U, reB + 64U, 0x1.1be35182fe5aap-17f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 128U, imB + 128U, -0x1.1a855dec071b4p-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 128U, reB + 128U, 0x1.1a855dec071b4p-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 192U, imB + 192U, -0x1.a4608aafa8525p-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 192U, reB + 192U, 0x1.a4608aafa8525p-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 384U, imB + 384U, -0x1.5553e3f5b5e57p-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 384U, reB + 384U, 0x1.5553e3f5b5e57p-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 320U, imB + 320U, -0x1.1517a7bdb3894p-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 320U, reB + 320U, 0x1.1517a7bdb3894p-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 448U, imB + 448U, -0x1.92469c0dcf32cp-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 448U, reB + 448U, 0x1.92469c0dcf32cp-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 512U, imB + 512U, -0x1.cb598cc4bee9fp-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 512U, reB + 512U, 0x1.cb598cc4bee9fp-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1216U, imB + 1216U, -0x1.a4608aafa8525p-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1216U, reB + 1216U, 0x1.a4608aafa8525p-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1280U, imB + 1280U, -0x1.92469c0dcf32cp-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1280U, reB + 1280U, 0x1.92469c0dcf32cp-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1344U, imB + 1344U, -0x1.17dc13dab2dd5p-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1344U, reB + 1344U, 0x1.17dc13dab2dd5p-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1536U, imB + 1536U, -0x1.684b9c80f1a8ap-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1536U, reB + 1536U, 0x1.684b9c80f1a8ap-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1472U, imB + 1472U, -0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1472U, reB + 1472U, 0x1.4e7ae9144f0fbp-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1600U, imB + 1600U, -0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1600U, reB + 1600U, 0x1.63150b15e8535p-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 1664U, imB + 1664U, -0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 1664U, reB + 1664U, 0x1.3f4a237187eaep-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2368U, imB + 2368U, -0x1.5553e3f5b5e57p-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2368U, reB + 2368U, 0x1.5553e3f5b5e57p-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2432U, imB + 2432U, -0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2432U, reB + 2432U, 0x1.2d062ef88e319p-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2496U, imB + 2496U, -0x1.684b9c80f1a8ap-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2496U, reB + 2496U, 0x1.684b9c80f1a8ap-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2688U, imB + 2688U, -0x1.cb598cc4bee9fp-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2688U, reB + 2688U, 0x1.cb598cc4bee9fp-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2624U, imB + 2624U, -0x1.4e7ae9144f0fbp-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2624U, reB + 2624U, 0x1.4e7ae9144f0fbp-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2752U, imB + 2752U, -0x1.1a855dec071bdp-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2752U, reB + 2752U, 0x1.1a855dec071bdp-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 2816U, imB + 2816U, 0x1.a4608aafa851fp-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 2816U, reB + 2816U, -0x1.a4608aafa851fp-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3520U, imB + 3520U, -0x1.cb598cc4bee9fp-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3520U, reB + 3520U, 0x1.cb598cc4bee9fp-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3584U, imB + 3584U, -0x1.63150b15e8535p-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3584U, reB + 3584U, 0x1.63150b15e8535p-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3648U, imB + 3648U, -0x1.3f4a237187eaep-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3648U, reB + 3648U, 0x1.3f4a237187eaep-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3840U, imB + 3840U, 0x1.a4608aafa851fp-16f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3840U, reB + 3840U, -0x1.a4608aafa851fp-16f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3776U, imB + 3776U, -0x1.1517a7bdb3896p-15f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3776U, reB + 3776U, 0x1.1517a7bdb3896p-15f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3904U, imB + 3904U, 0x1.2d062ef88e319p-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3904U, reB + 3904U, -0x1.2d062ef88e319p-14f,  2U, 1U, 1U, 72U, 72U);
                VAxpy(wRe + 3968U, imB + 3968U, 0x1.684b9c80f1a8bp-14f, 2U, 1U, 1U, 72U, 72U);
                VAxpy(wIm + 3968U, reB + 3968U, -0x1.684b9c80f1a8bp-14f,  2U, 1U, 1U, 72U, 72U);
                PipeBarrier<PIPE_V>();
            }

            constexpr uint8_t REP = 8U;
            constexpr uint32_t IN_T_STRIDE = 64U, IN_HI_GAP = 64U;
            constexpr uint8_t IN_REP_STRIDE = 72U;
            __ubuf__ float* e0r = reB + 0U;    __ubuf__ float* e2r = reB + 576U;
            __ubuf__ float* e1r = reB + 1152U; __ubuf__ float* e3r = reB + 1728U;
            __ubuf__ float* o0r = reB + 2304U; __ubuf__ float* o2r = reB + 2880U;
            __ubuf__ float* o1r = reB + 3456U; __ubuf__ float* o3r = reB + 4032U;
            __ubuf__ float* e0i = imB + 0U;    __ubuf__ float* e2i = imB + 576U;
            __ubuf__ float* e1i = imB + 1152U; __ubuf__ float* e3i = imB + 1728U;
            __ubuf__ float* o0i = imB + 2304U; __ubuf__ float* o2i = imB + 2880U;
            __ubuf__ float* o3i = imB + 3456U; __ubuf__ float* o1i = imB + 4032U;

            VAdd(e0r, wRe + 0U * IN_T_STRIDE, wRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o0r, wRe + 0U * IN_T_STRIDE, wRe + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e1r, wRe + 1U * IN_T_STRIDE, wRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1r, wRe + 1U * IN_T_STRIDE, wRe + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2r, wRe + 2U * IN_T_STRIDE, wRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2r, wRe + 2U * IN_T_STRIDE, wRe + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3r, wRe + 3U * IN_T_STRIDE, wRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3r, wRe + 3U * IN_T_STRIDE, wRe + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);

            VAdd(e0i, wIm + 0U * IN_T_STRIDE, wIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o0i, wIm + 0U * IN_T_STRIDE, wIm + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e1i, wIm + 1U * IN_T_STRIDE, wIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1i, wIm + 1U * IN_T_STRIDE, wIm + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2i, wIm + 2U * IN_T_STRIDE, wIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2i, wIm + 2U * IN_T_STRIDE, wIm + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3i, wIm + 3U * IN_T_STRIDE, wIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3i, wIm + 3U * IN_T_STRIDE, wIm + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* es0r = workRe + 0U;    __ubuf__ float* ed0r = workRe + 512U;
            __ubuf__ float* os0r = workRe + 1024U; __ubuf__ float* od0r = workRe + 1536U;
            __ubuf__ float* es1i = workRe + 2048U; __ubuf__ float* ed1r = workRe + 2560U;
            __ubuf__ float* p1   = workRe + 3072U; __ubuf__ float* q1   = workRe + 3584U;
            __ubuf__ float* es1r = workIm + 0U;    __ubuf__ float* ed1i = workIm + 512U;
            __ubuf__ float* os0i = workIm + 1024U; __ubuf__ float* od0i = workIm + 1536U;
            __ubuf__ float* es0i = workIm + 2048U; __ubuf__ float* ed0i = workIm + 2560U;
            __ubuf__ float* p3   = workIm + 3072U; __ubuf__ float* q3   = workIm + 3584U;

            VAdd(es0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);

            VSub(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* outR = reA;
            __ubuf__ float* outI = imA + 64U;
            __ubuf__ float* os1rIn = sc0 + 128U; __ubuf__ float* od1iIn = sc0 + 640U;
            __ubuf__ float* os1iIn = sc2 + 0U;   __ubuf__ float* od1rIn = sc2 + 512U;
            VSub(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);

            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, outR, es0r, es1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, outI, es0i, es1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(3U, 1U, outR, ed0r, ed1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(1U, 3U, outI, ed0i, ed1r);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* mBase = ubPtr + kMetaTmp;
            VnchwFromUb<false>(mBase + 248U, mBase + 184U, 32U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            __ubuf__ float* os1r = workIm + 0U;    __ubuf__ float* od1i = workIm + 512U;
            __ubuf__ float* os1i = workRe + 2048U; __ubuf__ float* od1r = workRe + 2560U;
            VMuls(os1r, os1rIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
            VMuls(os1i, os1iIn, rt, 2U * REP, 1U, 1U, 8U, 8U);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 0U),     (__ubuf__ void*)(ubPtr + kReB + 0U),    0, 4U, 32U, 0U, 32U);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 4096U),  (__ubuf__ void*)(ubPtr + kReB + 1024U), 0, 4U, 32U, 0U, 32U);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 8192U),  (__ubuf__ void*)(ubPtr + kReB + 2048U), 0, 4U, 32U, 0U, 32U);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 12288U), (__ubuf__ void*)(ubPtr + kReB + 3072U), 0, 4U, 32U, 0U, 32U);
            PipeBarrier<PIPE_V>();

            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, outR, os0r, os1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, outI, os0i, os1i);
            PipeBarrier<PIPE_V>();

            VnchwFromUb<true>(mBase + 376U, mBase + 312U, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(7U, 6U, outR, od0r, od1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(6U, 7U, outI, od0i, od1r);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 2048U),  (__ubuf__ void*)(ubPtr + kImB + 0U),    0, 4U, 32U, 0U, 32U);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 10240U), (__ubuf__ void*)(ubPtr + kImB + 1024U), 0, 4U, 32U, 0U, 32U);
            PipeBarrier<PIPE_V>();

            VnchwFromUb<false>(mBase + 584U, mBase + 576U, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 6144U),  (__ubuf__ void*)(ubPtr + kImB + 2048U), 0, 4U, 32U, 0U, 32U);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + 14336U), (__ubuf__ void*)(ubPtr + kImB + 3072U), 0, 4U, 32U, 0U, 32U);
        } else {

        constexpr float rt = 0.7071067811865475244f;
        __ubuf__ float* evA0i = workIm;
        __ubuf__ float* evB0r = workRe + 1088U;
        __ubuf__ float* evB0i = workIm + 1088U;
        __ubuf__ float* evA1r = workRe + 2176U;
        __ubuf__ float* evB1r = workIm + 3200U;
        __ubuf__ float* evA1i = workIm + 2112U;
        __ubuf__ float* evB1i = workRe + 3264U;

        bool didOctant = false;
        if constexpr (ROWS == 128U) {
            if ((f & 1U) != 0U) {
                didOctant = true;
                constexpr float c1 = 0.92387953251128675613f;
                constexpr float s1 = 0.38268343236508977173f;
                const bool isF1 = (f == 1U);

                if (isF1) {
                    if constexpr (INVERSE != 0U) {
                        VSub(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workIm + 0U,   reA + 2368U,      imA + 2304U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workIm + 576U, reA + 2368U + 64U,imA + 2304U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    } else {
                        VAdd(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workIm + 0U,   reA + 2368U,      imA + 2304U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workIm + 576U, reA + 2368U + 64U,imA + 2304U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    }
                } else {
                    if constexpr (INVERSE != 0U) {
                        VAdd(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workIm + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workIm + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    } else {
                        VSub(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VSub(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workIm + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                        VAdd(workIm + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    }
                }
                VSub(workRe + 1088U, imA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 1600U, imA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2176U, imA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2688U, imA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 1088U, reA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 1600U, reA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 2176U, reA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 2688U, reA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();

                const float rtR = isF1 ? rt : -rt;
                const float rtI = (isF1 || (INVERSE != 0U)) ? rt : -rt;
                VMuls(reB + 0U,  workRe + 0U,   rtR, 8U, 1U, 1U, 18U, 8U);
                VMuls(reB + 64U, workRe + 576U, rtR, 8U, 1U, 1U, 18U, 8U);
                VMuls(imB + 0U,  workIm + 0U,   rtI, 8U, 1U, 1U, 18U, 8U);
                VMuls(imB + 64U, workIm + 576U, rtI, 8U, 1U, 1U, 18U, 8U);

                __ubuf__ float* pm = workRe + 1088U;
                __ubuf__ float* pp = workRe + 2176U;
                __ubuf__ float* qm = workIm + 1088U;
                __ubuf__ float* qp = workIm + 2176U;
                const bool useSetA = (INVERSE != 0U) ? isF1 : !isF1;
                __ubuf__ float* a0 = useSetA ? pm : qp;
                __ubuf__ float* a1 = useSetA ? qm : pp;
                __ubuf__ float* a2 = useSetA ? qp : pm;
                __ubuf__ float* a3 = useSetA ? pp : qm;
                __ubuf__ float* b0 = useSetA ? qm : pp;
                __ubuf__ float* b1 = useSetA ? pm : qp;
                __ubuf__ float* b2 = useSetA ? pp : qm;
                __ubuf__ float* b3 = useSetA ? qp : pm;
                constexpr float kA = (INVERSE != 0U) ? c1 : s1;
                constexpr float kB = (INVERSE != 0U) ? s1 : c1;
                const float sa0 = useSetA ? kA : ((INVERSE != 0U) ? -kA : kA);
                const float sa1 = useSetA ? kA : ((INVERSE != 0U) ? kA : -kA);
                const float sa2 = useSetA ? kA : ((INVERSE != 0U) ? kA : -kA);
                const float sa3 = useSetA ? kA : ((INVERSE != 0U) ? -kA : kA);
                const float sb0 = useSetA ? ((INVERSE != 0U) ? -kB : kB) : kB;
                const float sb1 = useSetA ? ((INVERSE != 0U) ? kB : -kB) : kB;
                const float sb2 = useSetA ? ((INVERSE != 0U) ? kB : -kB) : kB;
                const float sb3 = useSetA ? ((INVERSE != 0U) ? -kB : kB) : kB;

                VMuls(sc2 + 64U,   a0, sa0, 16U, 1U, 1U, 8U, 8U);
                VMuls(sc2 + 1152U, a1, sa1, 16U, 1U, 1U, 8U, 8U);
                VMuls(sc0 + 64U,   a2, sa2, 16U, 1U, 1U, 8U, 8U);
                VMuls(sc0 + 1152U, a3, sa3, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();

                VAdd(workRe + 0U,    imA + 0U,  reB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 512U,  imA + 64U, reB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 0U,  reB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 64U, reB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 64U,   reA + 0U,  imB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 576U,  reA + 64U, imB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3200U, reA + 0U,  imB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3712U, reA + 64U, imB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);

                VAxpy(sc2 + 64U,   b0, sb0, 16U, 1U, 1U, 8U, 8U);
                VAxpy(sc2 + 1152U, b1, sb1, 16U, 1U, 1U, 8U, 8U);
                VAxpy(sc0 + 64U,   b2, sb2, 16U, 1U, 1U, 8U, 8U);
                VAxpy(sc0 + 1152U, b3, sb3, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();

                evA0i = workIm + 64U;
                evB0r = sc2 + 64U;
                evB0i = sc0 + 64U;
                evA1r = workRe + 3264U;
                evB1r = sc2 + 1152U;
                evA1i = workIm + 3200U;
                evB1i = sc0 + 1152U;
            }
        }
        if (!didOctant) {
            if (f != 0U) {
                if constexpr (INVERSE != 0U) {
                    VSub(workRe + 0U,    imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workRe + 512U,  imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workRe + 2176U, imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workRe + 2688U, imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 0U,    reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 512U,  reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 2112U, reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 2624U, reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                } else {
                    VAdd(workRe + 0U,    imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workRe + 512U,  imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workRe + 2176U, imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workRe + 2688U, imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 0U,    reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 512U,  reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 2112U, reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 2624U, reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                }
                VAdd(workRe + 1088U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1600U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1088U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1600U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3264U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3776U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();

                if constexpr (INVERSE != 0U) {
                    VSub(sc0 + 0U,    workRe + 3264U, workIm + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(sc2 + 0U,    workIm + 3264U, workRe + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(sc0 + 1088U, workRe + 1088U, workIm + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(sc2 + 1088U, workIm + 1088U, workRe + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                } else {
                    VAdd(sc0 + 0U,    workRe + 3264U, workIm + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(sc2 + 0U,    workIm + 3264U, workRe + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(sc0 + 1088U, workRe + 1088U, workIm + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(sc2 + 1088U, workIm + 1088U, workRe + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                PipeBarrier<PIPE_V>();
                VMuls(workRe + 1088U, sc0 + 0U,    rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workIm + 1088U, sc2 + 0U,    rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workRe + 3264U, sc0 + 1088U, rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workIm + 3200U, sc2 + 1088U, rt, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();
            } else {
                VAdd(workRe + 0U,    imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 512U,  imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 2176U, imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 2688U, imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1088U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1600U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);

                VAdd(workIm + 0U,    reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 512U,  reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2112U, reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2624U, reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1088U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1600U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3200U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3712U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();
            }
        }
        EmitV8(0U, 2U, reB, workRe, evB0r);
        EmitV8(0U, 2U, imB, evA0i, evB0i);
        if constexpr (INVERSE != 0U) {
            EmitV8(3U, 1U, reB, evA1r, evB1r);
            EmitV8(1U, 3U, imB, evA1i, evB1i);
        } else {
            EmitV8(1U, 3U, reB, evA1r, evB1r);
            EmitV8(3U, 1U, imB, evA1i, evB1i);
        }
        PipeBarrier<PIPE_V>();


        const bool nzF = (f != 0U);
        const uint8_t rep2c = nzF ? 8U : 6U;
        const uint32_t base2c = nzF ? 0U : 1152U;

        __ubuf__ float* pReB = reB + base2c;
        __ubuf__ float* pImB = imB + base2c;
        __ubuf__ float* tw32Base = ubPtr + kW128ReE;
        #pragma unroll
        for (uint32_t ti = 0U; ti < 7U; ++ti) {
            const uint32_t hi = (ti >= 3U) ? 1U : 0U;
            const uint32_t s = ti + 1U + hi;
            const uint32_t sOff = s * 64U;
            const uint32_t sOdd = (s & 1U);
            const uint32_t dE = ti * 640U + (sOdd ? 0U : 64U);
            const uint32_t dO = ti * 640U + (sOdd ? 64U : 0U);
            const uint32_t twRe = ti * 576U + (((s ^ ti) & 1U) ? 64U : 0U);
            const uint32_t twIm = twRe + 128U;
            VMul(sc2 + dE, pReB + sOff, tw32Base + twRe, rep2c, 1U, 1U, 0U, 8U, 72U, 9U);
            VMul(imA + dO, pReB + sOff, tw32Base + twIm, rep2c, 1U, 1U, 0U, 8U, 72U, 9U);
            VMul(sc0 + dO, pImB + sOff, tw32Base + twIm, rep2c, 1U, 1U, 0U, 8U, 72U, 9U);
            VMul(reA + dE, pImB + sOff, tw32Base + twRe, rep2c, 1U, 1U, 0U, 8U, 72U, 9U);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t ti = 0U; ti < 7U; ++ti) {
            const uint32_t hi = (ti >= 3U) ? 1U : 0U;
            const uint32_t s = ti + 1U + hi;
            const uint32_t sOff = s * 64U;
            const uint32_t sOdd = (s & 1U);
            const uint32_t dE = ti * 640U + (sOdd ? 0U : 64U);
            const uint32_t dO = ti * 640U + (sOdd ? 64U : 0U);
            VSub(pReB + sOff, sc2 + dE, sc0 + dO, rep2c, 1U, 1U, 1U, 72U, 8U, 8U);
            VAdd(pImB + sOff, imA + dO, reA + dE, rep2c, 1U, 1U, 1U, 72U, 8U, 8U);
        }
        __ubuf__ float* s0Re = sc2 + 576U; // S1 (27328): 3-slice zero-conflict with reB(S0) & workRe(S2)!
        __ubuf__ float* s0Im = sc0 + 576U; // S0 (10944): 3-slice zero-conflict with imB(S1) & workIm(S2)!
        if constexpr (INVERSE != 0U) {
            constexpr float invScale2c = (ROWS == 64U) ? 0x1p-13f : 0x1p-14f;
            if (nzF) {
                VMuls(s0Re, reB, invScale2c, 8U, 1U, 1U, 8U, 72U);
                VMuls(s0Im, imB, invScale2c, 8U, 1U, 1U, 8U, 72U);
            } else {
                VMuls(reB,         reB,         invScale2c, 18U, 1U, 1U, 8U,  8U);
                VMuls(imB,         imB,         invScale2c, 18U, 1U, 1U, 8U,  8U);
                VMuls(reB + 1152U, reB + 1152U, invScale2c, 6U,  1U, 1U, 72U, 72U);
                VMuls(imB + 1152U, imB + 1152U, invScale2c, 6U,  1U, 1U, 72U, 72U);
            }
        }
        PipeBarrier<PIPE_V>();


        constexpr uint16_t kOutGapBlk = (ROWS == 64U) ? 32U : 96U;
        constexpr uint32_t kRowStep = (ROWS == 64U) ? 512U : 1024U;
        constexpr uint32_t kHalfGmStep = 16U * kRowStep;
        if constexpr (ROWS == 128U && INVERSE == 0U) {
            ForwardVertical8(reB, imB, workRe, workIm, reA, imA, sc0, sc2);
            PipeBarrier<PIPE_V>();
            PackOutputHalf(ubBase, kWorkRe, kWorkIm, kReA, 0U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(yGm[0U], ub[kReA], DataCopyParams{16U, 32U, 0U, kOutGapBlk});
            PackOutputHalf(ubBase, kWorkRe, kWorkIm, kImA, 1U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(yGm[kHalfGmStep], ub[kImA], DataCopyParams{16U, 32U, 0U, kOutGapBlk});
        } else {
            constexpr uint8_t REP = 8U;
            constexpr uint32_t IN_T_STRIDE = 64U, IN_HI_GAP = 64U;
            constexpr uint8_t IN_REP_STRIDE = 72U;
            __ubuf__ float* e0r = workRe + 0U;    __ubuf__ float* e2r = workRe + 576U;
            __ubuf__ float* e1r = workRe + 1152U; __ubuf__ float* e3r = workRe + 1728U;
            __ubuf__ float* o0r = workRe + 2304U; __ubuf__ float* o2r = workRe + 2880U;
            __ubuf__ float* o1r = workRe + 3456U; __ubuf__ float* o3r = workRe + 4032U;
            __ubuf__ float* e0i = workIm + 0U;    __ubuf__ float* e2i = workIm + 576U;
            __ubuf__ float* e1i = workIm + 1152U; __ubuf__ float* e3i = workIm + 1728U;
            __ubuf__ float* o2i = workIm + 2304U; __ubuf__ float* o0i = workIm + 2880U;
            __ubuf__ float* o1i = workIm + 3456U; __ubuf__ float* o3i = workIm + 4032U;

            if constexpr (INVERSE != 0U) {
                const uint8_t s0RS = nzF ? 8U : IN_REP_STRIDE;
                __ubuf__ float* p0r = nzF ? s0Re : reB;
                VAdd(e0r, p0r, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
                VSub(o0r, p0r, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            } else {
                VAdd(e0r, reB + 0U * IN_T_STRIDE, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
                VSub(o0r, reB + 0U * IN_T_STRIDE, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            }
            VAdd(e1r, reB + 1U * IN_T_STRIDE, reB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1r, reB + 1U * IN_T_STRIDE, reB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2r, reB + 2U * IN_T_STRIDE, reB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2r, reB + 2U * IN_T_STRIDE, reB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3r, reB + 3U * IN_T_STRIDE, reB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3r, reB + 3U * IN_T_STRIDE, reB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);

            if constexpr (INVERSE != 0U) {
                const uint8_t s0RS = nzF ? 8U : IN_REP_STRIDE;
                __ubuf__ float* p0i = nzF ? s0Im : imB;
                VAdd(e0i, p0i, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
                VSub(o0i, p0i, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            } else {
                VAdd(e0i, imB + 0U * IN_T_STRIDE, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
                VSub(o0i, imB + 0U * IN_T_STRIDE, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            }
            VAdd(e1i, imB + 1U * IN_T_STRIDE, imB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1i, imB + 1U * IN_T_STRIDE, imB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2i, imB + 2U * IN_T_STRIDE, imB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2i, imB + 2U * IN_T_STRIDE, imB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3i, imB + 3U * IN_T_STRIDE, imB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3i, imB + 3U * IN_T_STRIDE, imB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* es1i = sc0 + 0U;    __ubuf__ float* ed1r = sc0 + 512U;
            __ubuf__ float* p1   = sc0 + 1024U; __ubuf__ float* q3   = sc0 + 1600U;
            __ubuf__ float* es0r = sc0 + 2112U; __ubuf__ float* ed0r = sc0 + 2624U;
            __ubuf__ float* os0r = sc0 + 3136U; __ubuf__ float* od0r = sc0 + 3648U;
            __ubuf__ float* es1r = sc2 + 0U;    __ubuf__ float* ed1i = sc2 + 512U;
            __ubuf__ float* q1   = sc2 + 1024U; __ubuf__ float* p3   = sc2 + 1600U;
            __ubuf__ float* es0i = sc2 + 2112U; __ubuf__ float* ed0i = sc2 + 2624U;
            __ubuf__ float* os0i = sc2 + 3136U; __ubuf__ float* od0i = sc2 + 3648U;

            VAdd(es0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);

            if constexpr (INVERSE != 0U) {
                VSub(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VSub(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(p3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            } else {
                VAdd(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VSub(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VSub(p3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q3, o3i, o3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            }
            PipeBarrier<PIPE_V>();

            constexpr uint32_t kS2dOd1Off = (INVERSE != 0U) ? 640U : 576U;
            __ubuf__ float* os1rIn = reA + 64U; __ubuf__ float* od1iIn = reA + kS2dOd1Off;
            __ubuf__ float* os1iIn = imA + 64U; __ubuf__ float* od1rIn = imA + kS2dOd1Off;
            if constexpr (INVERSE != 0U) {
                VSub(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            } else {
                VAdd(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
                VSub(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            }

            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, workRe, es0r, es1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, workIm, es0i, es1i);
            if constexpr (INVERSE != 0U) {
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(3U, 1U, workRe, ed0r, ed1i);
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(1U, 3U, workIm, ed0i, ed1r);
            } else {
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(1U, 3U, workRe, ed0r, ed1i);
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(3U, 1U, workIm, ed0i, ed1r);
            }
            PipeBarrier<PIPE_V>();


            __ubuf__ float* mBase = ubPtr + kMetaTmp;
            constexpr uint32_t kEvSrc  = (ROWS == 64U) ? 184U : 528U;
            constexpr uint32_t kEvDst  = (ROWS == 64U) ? 248U : 536U;
            constexpr uint32_t kOdSrc  = (ROWS == 64U) ? 312U : 544U;
            constexpr uint32_t kOdDst  = (ROWS == 64U) ? 376U : 552U;
            constexpr uint32_t kOd2Src = (ROWS == 64U) ? 576U : 560U;
            constexpr uint32_t kOd2Dst = (ROWS == 64U) ? 584U : 568U;
            VnchwFromUb<false>(mBase + kEvDst, mBase + kEvSrc, 32U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            __ubuf__ float* os1r = sc2 + 0U; __ubuf__ float* od1i = sc2 + 512U;
            __ubuf__ float* os1i = sc0 + 0U; __ubuf__ float* od1r = sc0 + 512U;
            VMuls(os1r, os1rIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(os1i, os1iIn, rt, REP, 1U, 1U, 8U, 8U);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if constexpr (INVERSE != 0U) {
                const uint32_t qf = ((f & 1U) != 0U) ? 3U : 0U;
                copy_ubuf_to_gm((__gm__ void*)(yPtr + ((0U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (0U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + ((1U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (1U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + ((2U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (2U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + ((3U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (3U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            } else {
                DataCopy(yGm[0U  * kRowStep], ub[kReB + 0U],    DataCopyParams{4U, 32U, 0U, kOutGapBlk});
                DataCopy(yGm[8U  * kRowStep], ub[kReB + 1024U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
                DataCopy(yGm[16U * kRowStep], ub[kReB + 2048U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
                DataCopy(yGm[24U * kRowStep], ub[kReB + 3072U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
            }
            PipeBarrier<PIPE_V>();


            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, workRe, os0r, os1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, workIm, os0i, os1i);
            VMuls(od1i, od1iIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(od1r, od1rIn, rt, REP, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            VnchwFromUb<true>(mBase + kOdDst, mBase + kOdSrc, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            if constexpr (INVERSE != 0U) {
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(7U, 6U, workRe, od0r, od1i);
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(6U, 7U, workIm, od0i, od1r);
            } else {
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(6U, 7U, workRe, od0r, od1i);
                EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(7U, 6U, workIm, od0i, od1r);
            }
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            if constexpr (INVERSE != 0U) {
                const uint32_t pf = (f & 1U);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + (4U  + pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + pf * 1024U),        0, 4U, 32U, 0U, kOutGapBlk);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + (20U - pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + (1U - pf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            } else {
                DataCopy(yGm[4U  * kRowStep], ub[kImB + 0U],    DataCopyParams{4U, 32U, 0U, kOutGapBlk});
                DataCopy(yGm[20U * kRowStep], ub[kImB + 1024U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
            }
            PipeBarrier<PIPE_V>();

            VnchwFromUb<false>(mBase + kOd2Dst, mBase + kOd2Src, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            if constexpr (INVERSE != 0U) {
                const uint32_t pf2 = (f & 1U);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + (12U + pf2 * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + 2048U + pf2 * 1024U),        0, 4U, 32U, 0U, kOutGapBlk);
                copy_ubuf_to_gm((__gm__ void*)(yPtr + (28U - pf2 * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + 2048U + (1U - pf2) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            } else {
                DataCopy(yGm[12U * kRowStep], ub[kImB + 2048U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
                DataCopy(yGm[28U * kRowStep], ub[kImB + 3072U], DataCopyParams{4U, 32U, 0U, kOutGapBlk});
            }
        }
        }
    }

    static __aicore__ __attribute__((always_inline)) void LaunchBatch16Wave0(
        GM_ADDR x, __ubuf__ float* ubPtr, uint32_t bIdx, uint32_t f, bool isOddF, uint32_t u0a, uint32_t u0b)
    {
        __gm__ float* xp = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bIdx) * 32768ULL;
        const bool sp = ((((f >> 1U) ^ (bIdx & 1U)) & 1U) != 0U);
        const bool sw = ((((f & 1U) ^ ((bIdx >> 1U) & 1U)) & 1U) != 0U);
        const uint32_t aLo = sp ? 8192U  : 0U;
        const uint32_t aHi = sp ? 24576U : 16384U;
        const uint32_t w0  = sw ? 4096U  : 0U;
        const uint32_t g0a = (isOddF ? aHi : aLo) + w0;
        const uint32_t g0b = (isOddF ? aLo : aHi) + w0;
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a), (__gm__ void*)(xp + g0a), 0, 1U, 512U, 0U, 0U);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b), (__gm__ void*)(xp + g0b), 0, 1U, 512U, 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    static __aicore__ __attribute__((always_inline)) void LaunchBatch16Waves123(
        GM_ADDR x, __ubuf__ float* ubPtr, uint32_t bIdx, uint32_t f, bool isOddF, uint32_t u0a, uint32_t u0b)
    {
        __gm__ float* xp = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bIdx) * 32768ULL;
        const bool sp = ((((f >> 1U) ^ (bIdx & 1U)) & 1U) != 0U);
        const bool sw = ((((f & 1U) ^ ((bIdx >> 1U) & 1U)) & 1U) != 0U);
        const uint32_t aLo = sp ? 8192U  : 0U;
        const uint32_t aHi = sp ? 24576U : 16384U;
        const uint32_t bLo = sp ? 0U     : 8192U;
        const uint32_t bHi = sp ? 16384U : 24576U;
        const uint32_t w0  = sw ? 4096U  : 0U;
        const uint32_t w2  = sw ? 0U     : 4096U;
        const uint32_t g1a = (isOddF ? bHi : bLo) + w0;
        const uint32_t g1b = (isOddF ? bLo : bHi) + w0;
        const uint32_t g2a = (isOddF ? aHi : aLo) + w2;
        const uint32_t g2b = (isOddF ? aLo : aHi) + w2;
        const uint32_t g3a = (isOddF ? bHi : bLo) + w2;
        const uint32_t g3b = (isOddF ? bLo : bHi) + w2;
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 4096U),  (__gm__ void*)(xp + g1a), 0, 1U, 512U, 0U, 0U);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 4096U),  (__gm__ void*)(xp + g1b), 0, 1U, 512U, 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 8192U),  (__gm__ void*)(xp + g2a), 0, 1U, 512U, 0U, 0U);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 8192U),  (__gm__ void*)(xp + g2b), 0, 1U, 512U, 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 12288U), (__gm__ void*)(xp + g3a), 0, 1U, 512U, 0U, 0U);
        copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 12288U), (__gm__ void*)(xp + g3b), 0, 1U, 512U, 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    }

    __aicore__ inline void ProcessBatch16Inv128(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
    {
        static_assert(INVERSE == 1U && ROWS == 128U, "ProcessBatch16Inv128 requires INVERSE=1, ROWS=128");
        ICachePreLoad(5);
        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t activeBlocks = static_cast<uint32_t>(GetBlockNum());
        if (block >= activeBlocks || block >= 64U) { return; }

        constexpr uint32_t kPktWords = 576U;
        constexpr uint32_t kMetaOffW128 = 0U;
        constexpr uint32_t kMetaOffTw64 = 128U;
        constexpr uint32_t kMetaOffTw32 = 256U;
        constexpr uint16_t kOutGapBlk = 96U;
        constexpr uint32_t kRowStep = 1024U;
        constexpr float rt = 0.7071067811865475244f;
        constexpr float c1 = 0.92387953251128675613f;
        constexpr float s1 = 0.38268343236508977173f;
        constexpr float invScale2c = 0x1p-14f;

        // activeBlocks is a multiple of 4 (16, 32, 40, 64), so f is loop-invariant per core.
        const uint32_t f = block & 3U;
        const bool isOddF = ((f & 1U) != 0U);
        const bool nzF = (f != 0U);
        const bool isF1 = (f == 1U);
        const uint8_t rep2c = nzF ? 8U : 6U;
        const uint32_t base2c = nzF ? 0U : 1152U;
        const uint32_t qf = isOddF ? 3U : 0U;
        const uint32_t pf = f & 1U;

        __gm__ float* metaPtr = reinterpret_cast<__gm__ float*>(tiling) + kFourierMetadataOffsetWords + 56U;
        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        __ubuf__ float* reA    = ubPtr + kReA;
        __ubuf__ float* reB    = ubPtr + kReB;
        __ubuf__ float* sc0    = ubPtr + kSc0;
        __ubuf__ float* imA    = ubPtr + kImA;
        __ubuf__ float* imB    = ubPtr + kImB;
        __ubuf__ float* sc2    = ubPtr + kSc2;
        __ubuf__ float* workRe = ubPtr + kWorkRe;
        __ubuf__ float* workIm = ubPtr + kWorkIm;
        __ubuf__ float* mBase  = ubPtr + kMetaTmp;

        // Load f-specific metadata packet once per core; kMetaTmp is never overwritten.
        copy_gm_to_ubuf((__ubuf__ void*)mBase, (__gm__ void*)(metaPtr + block * kPktWords), 0, 1U, (kPktWords / 8U), 0U, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        set_atomic_none();
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        const uint32_t u0a = isOddF ? 16448U : 0U;
        const uint32_t u0b = isOddF ? 0U     : 16448U;

        // Prologue: launch first task's MTE2 and broadcast W128.
        LaunchBatch16Wave0(x, ubPtr, block >> 2U, f, isOddF, u0a, u0b);
        LaunchBatch16Waves123(x, ubPtr, block >> 2U, f, isOddF, u0a, u0b);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        VBrcb(ubPtr + kW128ReE + 0U,  mBase + kMetaOffW128,       4U, 32U, 8U);
        VBrcb(ubPtr + kW128ReE + 8U,  mBase + kMetaOffW128,       4U, 32U, 8U);
        VBrcb(ubPtr + kW128ReE + 16U, mBase + kMetaOffW128,       4U, 32U, 8U);
        VBrcb(ubPtr + kW128ReE + 24U, mBase + kMetaOffW128,       4U, 32U, 8U);
        VBrcb(ubPtr + kW128ImE + 0U,  mBase + kMetaOffW128 + 64U, 4U, 32U, 8U);
        VBrcb(ubPtr + kW128ImE + 8U,  mBase + kMetaOffW128 + 64U, 4U, 32U, 8U);
        VBrcb(ubPtr + kW128ImE + 16U, mBase + kMetaOffW128 + 64U, 4U, 32U, 8U);
        VBrcb(ubPtr + kW128ImE + 24U, mBase + kMetaOffW128 + 64U, 4U, 32U, 8U);
        VBrcb(ubPtr + kTw32DenseRe,   mBase + kMetaOffTw32,       1U,  8U, 7U);
        VBrcb(ubPtr + kTw32DenseIm,   mBase + kMetaOffTw32 + 64U, 1U,  8U, 7U);

        #pragma clang loop unroll(disable)
        for (uint32_t task = block; task < 64U; task += activeBlocks) {
            const uint32_t batch = task >> 2U;
            __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(batch) * 32768ULL + f * 256U;

            const bool swapPairs = ((((f >> 1U) ^ (batch & 1U)) & 1U) != 0U);
            const bool swapWave  = ((((f & 1U) ^ ((batch >> 1U) & 1U)) & 1U) != 0U);
            const uint32_t rg0   = swapWave ? 1U    : 0U;
            const uint32_t rg1   = swapWave ? 0U    : 1U;

            __ubuf__ float* s1InRe = workRe;
            __ubuf__ float* s1InIm = imA + 64U;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (!isOddF) {
                VAdd(workRe, ubPtr + 0U, ubPtr + 16448U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                VAdd(workIm, ubPtr + 4096U, ubPtr + 20544U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                if (f == 0U) { AddToPitch264(ubPtr, workRe, workIm); }
                else if (swapPairs) { SubToPitch264(ubPtr, workIm, workRe); }
                else { SubToPitch264(ubPtr, workRe, workIm); }
                PipeBarrier<PIPE_V>();
                VnchwFromUb<false>(mBase + (rg0 ? 512U : 312U), mBase + 184U, 16U, 16U, 1U);
                VnchwFromUb<true> (mBase + (rg0 ? 520U : 376U), mBase + 248U, 16U, 16U, 1U);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                VAdd(workIm, ubPtr + 8192U, ubPtr + 24640U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                VAdd(ubPtr + 21760U, ubPtr + 12288U, ubPtr + 28736U, 64U, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                if (f == 0U) { AddToPitch264(ubPtr, workIm, ubPtr + 21760U); }
                else if (swapPairs) { SubToPitch264(ubPtr, ubPtr + 21760U, workIm); }
                else { SubToPitch264(ubPtr, workIm, ubPtr + 21760U); }
                PipeBarrier<PIPE_V>();
                VnchwFromUb<false>(mBase + (rg1 ? 512U : 312U), mBase + 184U, 16U, 16U, 1U);
                VnchwFromUb<true> (mBase + (rg1 ? 520U : 376U), mBase + 248U, 16U, 16U, 1U);
                PipeBarrier<PIPE_V>();
            } else {
                SubToPitch520(workRe,        ubPtr + 0U,    ubPtr + 16448U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                SubToPitch520(workRe + 256U, ubPtr + 4096U, ubPtr + 20544U);
                PipeBarrier<PIPE_V>();
                VnchwFromUb<false>(mBase + (rg0 ? 312U : 248U), mBase + 184U, 64U, 16U, 1U);
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                SubToPitch520(workRe,        ubPtr + 8192U,  ubPtr + 24640U);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                SubToPitch520(workRe + 256U, ubPtr + 12288U, ubPtr + 28736U);
                PipeBarrier<PIPE_V>();
                VnchwFromUb<false>(mBase + (rg1 ? 312U : 248U), mBase + 184U, 64U, 16U, 1U);
                PipeBarrier<PIPE_V>();

                __ubuf__ float* uRe = swapPairs ? (ubPtr + 4096U)  : (ubPtr + 0U);
                __ubuf__ float* uIm = swapPairs ? (ubPtr + 20544U) : (ubPtr + 16448U);
                __ubuf__ float* vRe = swapPairs ? (ubPtr + 0U)     : (ubPtr + 4096U);
                __ubuf__ float* vIm = swapPairs ? (ubPtr + 16448U) : (ubPtr + 20544U);
                if (isF1) {
                    VSub(workRe,         uRe,         vIm,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workRe + 2112U, uRe + 2048U, vIm + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workIm,         uIm,         vRe,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workIm + 2112U, uIm + 2048U, vRe + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                } else {
                    VAdd(workRe,         uRe,         vIm,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VAdd(workRe + 2112U, uRe + 2048U, vIm + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workIm,         uIm,         vRe,         32U, 1U, 1U, 1U, 8U, 8U, 8U);
                    VSub(workIm + 2112U, uIm + 2048U, vRe + 2048U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
                }
                PipeBarrier<PIPE_V>();
                s1InIm = workIm;
            }

            VAdd(imB + 0U,    s1InRe + 0U,    s1InRe + 2112U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VAdd(imB + 2112U, s1InRe + 1024U, s1InRe + 3136U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VSub(sc2 + 64U,   s1InRe + 0U,    s1InRe + 2112U, 32U, 1U, 1U, 1U, 8U,  8U, 8U);
            VAdd(reB + 0U,    s1InIm + 0U,    s1InIm + 2112U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VAdd(reB + 2112U, s1InIm + 1024U, s1InIm + 3136U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VSub(sc0 + 64U,   s1InIm + 0U,    s1InIm + 2112U, 32U, 1U, 1U, 1U, 8U,  8U, 8U);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* w128Re = ubPtr + kW128ReE;
            __ubuf__ float* w128Im = ubPtr + kW128ImE;
            VMul(reA + 0U,     sc2 + 64U, w128Re, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            VMul(workIm + 0U,  sc0 + 64U, w128Im, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            VMul(workRe + 64U, sc2 + 64U, w128Im, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            VMul(imA + 0U,     sc0 + 64U, w128Re, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            VSub(imB + 8U,    reA + 0U,       workIm + 0U,    16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VSub(imB + 2120U, reA + 1024U,    workIm + 1024U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VAdd(reB + 8U,    workRe + 64U,   imA + 0U,       16U, 2U, 1U, 1U, 16U, 8U, 8U);
            VAdd(reB + 2120U, workRe + 1088U, imA + 1024U,    16U, 2U, 1U, 1U, 16U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            Fft8Dif3SliceToS2<8U, 512U, 64U, 8U, 576U, 8U, true, ColumnOrder::FirstDigit, false>(workRe, workIm, imB, reB, reB, imB, sc0, sc2, imB, reB, false);
            VCopy(sc2 + 64U,  workRe + 64U,  8U, 1U, 1U, 8U, 8U);
            VCopy(reB + 64U,  workIm + 64U,  8U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1216U, workRe + 1216U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1216U, workIm + 1216U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1280U, workRe + 1280U, 0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 1280U, workIm + 1280U, 0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 1344U, workRe + 1344U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1344U, workIm + 1344U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3520U, workRe + 3520U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3520U, workIm + 3520U, 0x1.e9f4156c62ddap-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 640U, workRe + 640U, 0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 640U, workIm + 640U, 0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 2432U, workRe + 2432U, 0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2432U, workIm + 2432U, 0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1536U, workRe + 1536U, 0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VMuls(reB + 1536U, workIm + 1536U, 0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VMuls(sc2 + 1600U, workRe + 1600U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 168U, 168U);
            VMuls(reB + 1600U, workIm + 1600U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 168U, 168U);
            VMuls(sc2 + 2496U, workRe + 2496U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 2496U, workIm + 2496U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 1664U, workRe + 1664U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1664U, workIm + 1664U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4096U, workRe + 4096U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4096U, workIm + 4096U, 0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 704U, workRe + 704U, 0x1.6a09e667f3bcdp-1f, 2U, 1U, 1U, 240U, 240U);
            VMuls(reB + 704U, workIm + 704U, 0x1.6a09e667f3bcdp-1f, 2U, 1U, 1U, 240U, 240U);
            VMuls(sc2 + 3648U, workRe + 3648U, 0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3648U, workIm + 3648U, 0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1856U, workRe + 1856U, 0x1.1c73b39ae68c9p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 1856U, workIm + 1856U, 0x1.1c73b39ae68c9p-1f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 768U, workRe + 768U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 248U, 248U);
            VMuls(reB + 768U, workIm + 768U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 248U, 248U);
            VMuls(sc2 + 3008U, workRe + 3008U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 96U, 96U);
            VMuls(reB + 3008U, workIm + 3008U, 0x1.87de2a6aea964p-2f, 2U, 1U, 1U, 96U, 96U);
            VMuls(sc2 + 2816U, workRe + 2816U, 0x1.8f8b83c69a60dp-3f, 2U, 1U, 1U, 168U, 168U);
            VMuls(reB + 2816U, workIm + 2816U, 0x1.8f8b83c69a60dp-3f, 2U, 1U, 1U, 168U, 168U);
            VMuls(sc2 + 1920U, workRe + 1920U, 0x1.917a6bc29b438p-4f, 2U, 1U, 1U, 240U, 240U);
            VMuls(reB + 1920U, workIm + 1920U, 0x1.917a6bc29b438p-4f, 2U, 1U, 1U, 240U, 240U);
            VMuls(sc2 + 896U, workIm + 896U, -1.0f, 1U, 1U, 1U, 8U, 8U);
            VCopy(reB + 896U, workRe + 896U,  1U,   1U, 1U, 8U, 8U);
            VMuls(sc2 + 3072U, workRe + 3072U, -0x1.8f8b83c69a608p-3f, 2U, 1U, 1U, 104U, 104U);
            VMuls(reB + 3072U, workIm + 3072U, -0x1.8f8b83c69a608p-3f, 2U, 1U, 1U, 104U, 104U);
            VMuls(sc2 + 960U, workRe + 960U, -0x1.87de2a6aea962p-2f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 960U, workIm + 960U, -0x1.87de2a6aea962p-2f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 3968U, workRe + 3968U, -0x1.e2b5d3806f63cp-2f, 2U, 1U, 1U, 32U, 32U);
            VMuls(reB + 3968U, workIm + 3968U, -0x1.e2b5d3806f63cp-2f, 2U, 1U, 1U, 32U, 32U);
            VMuls(sc2 + 1024U, workRe + 1024U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1024U, workIm + 1024U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3200U, workRe + 3200U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3200U, workIm + 3200U, -0x1.6a09e667f3bccp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 2112U, workRe + 2112U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2112U, workIm + 2112U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 1088U, workRe + 1088U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 1088U, workIm + 1088U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4352U, workRe + 4352U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4352U, workIm + 4352U, -0x1.d906bcf328d46p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 2176U, workRe + 2176U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 2176U, workIm + 2176U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 2240U, workRe + 2240U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 2240U, workIm + 2240U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 4416U, workRe + 4416U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4416U, workIm + 4416U, -0x1.e9f4156c62ddbp-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3328U, workRe + 3328U, -0x1.d906bcf328d47p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 3328U, workIm + 3328U, -0x1.d906bcf328d47p-1f, 1U, 1U, 1U, 8U, 8U);
            VMuls(sc2 + 3392U, workRe + 3392U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(reB + 3392U, workIm + 3392U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VMuls(sc2 + 4544U, workRe + 4544U, 0x1.917a6bc29b407p-4f, 1U, 1U, 1U, 8U, 8U);
            VMuls(reB + 4544U, workIm + 4544U, 0x1.917a6bc29b407p-4f, 1U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            VAxpy(sc2 + 1280U, workIm + 1280U, -0x1.8f8b83c69a60ap-3f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 1280U, workRe + 1280U, 0x1.8f8b83c69a60ap-3f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 1216U, workIm + 1216U, -0x1.917a6bc29b42cp-4f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1216U, workRe + 1216U, 0x1.917a6bc29b42cp-4f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 640U, workIm + 640U, -0x1.87de2a6aea963p-2f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 640U, workRe + 640U, 0x1.87de2a6aea963p-2f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 1344U, workIm + 1344U, -0x1.294062ed59f05p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1344U, workRe + 1344U, 0x1.294062ed59f05p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2432U, workIm + 2432U, -0x1.87de2a6aea963p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2432U, workRe + 2432U, 0x1.87de2a6aea963p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 3520U, workIm + 3520U, -0x1.294062ed59f05p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3520U, workRe + 3520U, 0x1.294062ed59f05p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1536U, workIm + 1536U, -0x1.e2b5d3806f63bp-2f, 2U, 1U, 1U, 32U, 32U);
            VAxpy(reB + 1536U, workRe + 1536U, 0x1.e2b5d3806f63bp-2f,  2U, 1U, 1U, 32U, 32U);
            VAxpy(sc2 + 1600U, workIm + 1600U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 168U, 168U);
            VAxpy(reB + 1600U, workRe + 1600U, 0x1.1c73b39ae68c8p-1f,  2U, 1U, 1U, 168U, 168U);
            VAxpy(sc2 + 1664U, workIm + 1664U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1664U, workRe + 1664U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2496U, workIm + 2496U, -0x1.1c73b39ae68c8p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 2496U, workRe + 2496U, 0x1.1c73b39ae68c8p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 4096U, workIm + 4096U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4096U, workRe + 4096U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 704U, workIm + 704U, -0x1.6a09e667f3bccp-1f, 2U, 1U, 1U, 240U, 240U);
            VAxpy(reB + 704U, workRe + 704U, 0x1.6a09e667f3bccp-1f,  2U, 1U, 1U, 240U, 240U);
            VAxpy(sc2 + 768U, workIm + 768U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 248U, 248U);
            VAxpy(reB + 768U, workRe + 768U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 248U, 248U);
            VAxpy(sc2 + 3648U, workIm + 3648U, -0x1.8bc806b151741p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3648U, workRe + 3648U, 0x1.8bc806b151741p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2816U, workIm + 2816U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 168U, 168U);
            VAxpy(reB + 2816U, workRe + 2816U, 0x1.f6297cff75cb0p-1f,  2U, 1U, 1U, 168U, 168U);
            VAxpy(sc2 + 1856U, workIm + 1856U, -0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 1856U, workRe + 1856U, 0x1.a9b66290ea1a3p-1f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 1920U, workIm + 1920U, -0x1.fd88da3d12525p-1f, 2U, 1U, 1U, 240U, 240U);
            VAxpy(reB + 1920U, workRe + 1920U, 0x1.fd88da3d12525p-1f,  2U, 1U, 1U, 240U, 240U);
            VAxpy(sc2 + 3008U, workIm + 3008U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 96U, 96U);
            VAxpy(reB + 3008U, workRe + 3008U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 96U, 96U);
            VAxpy(sc2 + 3072U, workIm + 3072U, -0x1.f6297cff75cb0p-1f, 2U, 1U, 1U, 104U, 104U);
            VAxpy(reB + 3072U, workRe + 3072U, 0x1.f6297cff75cb0p-1f,  2U, 1U, 1U, 104U, 104U);
            VAxpy(sc2 + 960U, workIm + 960U, -0x1.d906bcf328d46p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 960U, workRe + 960U, 0x1.d906bcf328d46p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3968U, workIm + 3968U, -0x1.c38b2f180bdb1p-1f, 2U, 1U, 1U, 32U, 32U);
            VAxpy(reB + 3968U, workRe + 3968U, 0x1.c38b2f180bdb1p-1f,  2U, 1U, 1U, 32U, 32U);
            VAxpy(sc2 + 2112U, workIm + 2112U, -0x1.44cf325091dd6p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2112U, workRe + 2112U, 0x1.44cf325091dd6p-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1024U, workIm + 1024U, -0x1.6a09e667f3bcdp-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1024U, workRe + 1024U, 0x1.6a09e667f3bcdp-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 1088U, workIm + 1088U, -0x1.87de2a6aea965p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 1088U, workRe + 1088U, 0x1.87de2a6aea965p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 3200U, workIm + 3200U, -0x1.6a09e667f3bcdp-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3200U, workRe + 3200U, 0x1.6a09e667f3bcdp-1f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2240U, workIm + 2240U, 0x1.294062ed59f01p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 2240U, workRe + 2240U, -0x1.294062ed59f01p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4352U, workIm + 4352U, -0x1.87de2a6aea965p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4352U, workRe + 4352U, 0x1.87de2a6aea965p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4416U, workIm + 4416U, 0x1.294062ed59f01p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4416U, workRe + 4416U, -0x1.294062ed59f01p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 2176U, workIm + 2176U, -0x1.8f8b83c69a617p-3f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 2176U, workRe + 2176U, 0x1.8f8b83c69a617p-3f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3392U, workIm + 3392U, 0x1.a9b66290ea1a3p-1f, 2U, 1U, 1U, 136U, 136U);
            VAxpy(reB + 3392U, workRe + 3392U, -0x1.a9b66290ea1a3p-1f,  2U, 1U, 1U, 136U, 136U);
            VAxpy(sc2 + 3328U, workIm + 3328U, 0x1.87de2a6aea961p-2f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 3328U, workRe + 3328U, -0x1.87de2a6aea961p-2f,  1U, 1U, 1U, 8U, 8U);
            VAxpy(sc2 + 4544U, workIm + 4544U, 0x1.fd88da3d12526p-1f, 1U, 1U, 1U, 8U, 8U);
            VAxpy(reB + 4544U, workRe + 4544U, -0x1.fd88da3d12526p-1f,  1U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            Fft8Dif3SliceFromS2<8U, 64U, 64U, 72U, 528U, 8U, ColumnOrder::SecondDigit, true>(reB, imB, workRe, workIm, reA, imA, sc0, sc2, sc2, reB);
            PipeBarrier<PIPE_V>();
            TransposeFromUb(mBase + 384U);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* evA0i = workIm;
            __ubuf__ float* evB0r = workRe + 1088U;
            __ubuf__ float* evB0i = workIm + 1088U;
            __ubuf__ float* evA1r = workRe + 2176U;
            __ubuf__ float* evB1r = workIm + 3200U;
            __ubuf__ float* evA1i = workIm + 2112U;
            __ubuf__ float* evB1i = workRe + 3264U;

            if (isOddF) {
                if (isF1) {
                    VSub(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 0U,   reA + 2368U,      imA + 2304U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workIm + 576U, reA + 2368U + 64U,imA + 2304U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                } else {
                    VAdd(workRe + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VAdd(workRe + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 0U,   imA + 2304U,      reA + 2368U,      8U, 1U, 1U, 1U, 8U, 18U, 18U);
                    VSub(workIm + 576U, imA + 2304U + 64U,reA + 2368U + 64U,8U, 1U, 1U, 1U, 8U, 18U, 18U);
                }
                VSub(workRe + 1088U, imA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 1600U, imA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2176U, imA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2688U, imA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 1088U, reA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 1600U, reA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 2176U, reA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 2688U, reA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();

                const float rtR = isF1 ? rt : -rt;
                VMuls(reB + 0U,  workRe + 0U,   rtR, 8U, 1U, 1U, 18U, 8U);
                VMuls(reB + 64U, workRe + 576U, rtR, 8U, 1U, 1U, 18U, 8U);
                VMuls(imB + 0U,  workIm + 0U,   rt,  8U, 1U, 1U, 18U, 8U);
                VMuls(imB + 64U, workIm + 576U, rt,  8U, 1U, 1U, 18U, 8U);

                __ubuf__ float* pm = workRe + 1088U;
                __ubuf__ float* pp = workRe + 2176U;
                __ubuf__ float* qm = workIm + 1088U;
                __ubuf__ float* qp = workIm + 2176U;
                __ubuf__ float* a0 = isF1 ? pm : qp;
                __ubuf__ float* a1 = isF1 ? qm : pp;
                __ubuf__ float* a2 = isF1 ? qp : pm;
                __ubuf__ float* a3 = isF1 ? pp : qm;
                __ubuf__ float* b0 = isF1 ? qm : pp;
                __ubuf__ float* b1 = isF1 ? pm : qp;
                __ubuf__ float* b2 = isF1 ? pp : qm;
                __ubuf__ float* b3 = isF1 ? qp : pm;
                const float sa0 = isF1 ? c1 : -c1;
                const float sa3 = isF1 ? c1 : -c1;
                const float sb0 = isF1 ? -s1 : s1;
                const float sb3 = isF1 ? -s1 : s1;

                VMuls(sc2 + 64U,   a0, sa0, 16U, 1U, 1U, 8U, 8U);
                VMuls(sc2 + 1152U, a1, c1,  16U, 1U, 1U, 8U, 8U);
                VMuls(sc0 + 64U,   a2, c1,  16U, 1U, 1U, 8U, 8U);
                VMuls(sc0 + 1152U, a3, sa3, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();

                VAdd(workRe + 0U,    imA + 0U,  reB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 512U,  imA + 64U, reB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 0U,  reB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 64U, reB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 64U,   reA + 0U,  imB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 576U,  reA + 64U, imB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3200U, reA + 0U,  imB + 0U,  8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3712U, reA + 64U, imB + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);

                VAxpy(sc2 + 64U,   b0, sb0, 16U, 1U, 1U, 8U, 8U);
                VAxpy(sc2 + 1152U, b1, s1,  16U, 1U, 1U, 8U, 8U);
                VAxpy(sc0 + 64U,   b2, s1,  16U, 1U, 1U, 8U, 8U);
                VAxpy(sc0 + 1152U, b3, sb3, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();

                evA0i = workIm + 64U;
                evB0r = sc2 + 64U;
                evB0i = sc0 + 64U;
                evA1r = workRe + 3264U;
                evB1r = sc2 + 1152U;
                evA1i = workIm + 3200U;
                evB1i = sc0 + 1152U;
            } else if (nzF) {
                VSub(workRe + 0U,    imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 512U,  imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2176U, imA + 0U,  reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 2688U, imA + 64U, reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 0U,    reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 512U,  reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2112U, reA + 0U,  imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2624U, reA + 64U, imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1088U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1600U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1088U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1600U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3264U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3776U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();

                VSub(sc0 + 0U,    workRe + 3264U, workIm + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(sc2 + 0U,    workIm + 3264U, workRe + 1088U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VSub(sc0 + 1088U, workRe + 1088U, workIm + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                VAdd(sc2 + 1088U, workIm + 1088U, workRe + 3264U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                VMuls(workRe + 1088U, sc0 + 0U,    rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workIm + 1088U, sc2 + 0U,    rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workRe + 3264U, sc0 + 1088U, rt, 16U, 1U, 1U, 8U, 8U);
                VMuls(workIm + 3200U, sc2 + 1088U, rt, 16U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();
            } else {
                VAdd(workRe + 0U,    imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 512U,  imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 2176U, imA + 0U,          imA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 2688U, imA + 64U,         imA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1088U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workRe + 1600U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3264U, imA + 1152U,       imA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workRe + 3776U, imA + 1152U + 64U, imA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);

                VAdd(workIm + 0U,    reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 512U,  reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2112U, reA + 0U,          reA + 2368U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 2624U, reA + 64U,         reA + 2368U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1088U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VAdd(workIm + 1600U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3200U, reA + 1152U,       reA + 3520U,       8U, 1U, 1U, 1U, 8U, 18U, 18U);
                VSub(workIm + 3712U, reA + 1152U + 64U, reA + 3520U + 64U, 8U, 1U, 1U, 1U, 8U, 18U, 18U);
                PipeBarrier<PIPE_V>();
            }
            EmitV8(0U, 2U, reB, workRe, evB0r);
            EmitV8(0U, 2U, imB, evA0i, evB0i);
            EmitV8(3U, 1U, reB, evA1r, evB1r);
            EmitV8(1U, 3U, imB, evA1i, evB1i);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* pReB = reB + base2c;
            __ubuf__ float* pImB = imB + base2c;
            __ubuf__ float* tw32Re = ubPtr + kTw32DenseRe;
            __ubuf__ float* tw32Im = ubPtr + kTw32DenseIm;
            #pragma unroll
            for (uint32_t ti = 0U; ti < 7U; ++ti) {
                const uint32_t hi = (ti >= 3U) ? 1U : 0U;
                const uint32_t s = ti + 1U + hi;
                const uint32_t sOff = s * 64U;
                const uint32_t sOdd = (s & 1U);
                const uint32_t dE = ti * 640U + (sOdd ? 0U : 64U);
                const uint32_t dO = ti * 640U + (sOdd ? 64U : 0U);
                const uint32_t twOff = ti * 64U;
                VMul(sc2 + dE, pReB + sOff, tw32Re + twOff, rep2c, 1U, 1U, 0U, 8U, 72U, 1U);
                VMul(imA + dO, pReB + sOff, tw32Im + twOff, rep2c, 1U, 1U, 0U, 8U, 72U, 1U);
                VMul(sc0 + dO, pImB + sOff, tw32Im + twOff, rep2c, 1U, 1U, 0U, 8U, 72U, 1U);
                VMul(reA + dE, pImB + sOff, tw32Re + twOff, rep2c, 1U, 1U, 0U, 8U, 72U, 1U);
            }
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t ti = 0U; ti < 7U; ++ti) {
                const uint32_t hi = (ti >= 3U) ? 1U : 0U;
                const uint32_t s = ti + 1U + hi;
                const uint32_t sOff = s * 64U;
                const uint32_t sOdd = (s & 1U);
                const uint32_t dE = ti * 640U + (sOdd ? 0U : 64U);
                const uint32_t dO = ti * 640U + (sOdd ? 64U : 0U);
                VSub(pReB + sOff, sc2 + dE, sc0 + dO, rep2c, 1U, 1U, 1U, 72U, 8U, 8U);
                VAdd(pImB + sOff, imA + dO, reA + dE, rep2c, 1U, 1U, 1U, 72U, 8U, 8U);
            }
            __ubuf__ float* s0Re = sc2 + 576U;
            __ubuf__ float* s0Im = sc0 + 576U;
            if (nzF) {
                VMuls(s0Re, reB, invScale2c, 8U, 1U, 1U, 8U, 72U);
                VMuls(s0Im, imB, invScale2c, 8U, 1U, 1U, 8U, 72U);
            } else {
                VMuls(reB,         reB,         invScale2c, 18U, 1U, 1U, 8U,  8U);
                VMuls(imB,         imB,         invScale2c, 18U, 1U, 1U, 8U,  8U);
                VMuls(reB + 1152U, reB + 1152U, invScale2c, 6U,  1U, 1U, 72U, 72U);
                VMuls(imB + 1152U, imB + 1152U, invScale2c, 6U,  1U, 1U, 72U, 72U);
            }
            PipeBarrier<PIPE_V>();

            constexpr uint8_t REP = 8U;
            constexpr uint32_t IN_T_STRIDE = 64U, IN_HI_GAP = 64U;
            constexpr uint8_t IN_REP_STRIDE = 72U;
            __ubuf__ float* e0r = workRe + 0U;    __ubuf__ float* e2r = workRe + 576U;
            __ubuf__ float* e1r = workRe + 1152U; __ubuf__ float* e3r = workRe + 1728U;
            __ubuf__ float* o0r = workRe + 2304U; __ubuf__ float* o2r = workRe + 2880U;
            __ubuf__ float* o1r = workRe + 3456U; __ubuf__ float* o3r = workRe + 4032U;
            __ubuf__ float* e0i = workIm + 0U;    __ubuf__ float* e2i = workIm + 576U;
            __ubuf__ float* e1i = workIm + 1152U; __ubuf__ float* e3i = workIm + 1728U;
            __ubuf__ float* o2i = workIm + 2304U; __ubuf__ float* o0i = workIm + 2880U;
            __ubuf__ float* o1i = workIm + 3456U; __ubuf__ float* o3i = workIm + 4032U;

            const uint8_t s0RS = nzF ? 8U : IN_REP_STRIDE;
            __ubuf__ float* p0r = nzF ? s0Re : reB;
            __ubuf__ float* p0i = nzF ? s0Im : imB;
            VAdd(e0r, p0r, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VSub(o0r, p0r, reB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VAdd(e1r, reB + 1U * IN_T_STRIDE, reB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1r, reB + 1U * IN_T_STRIDE, reB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2r, reB + 2U * IN_T_STRIDE, reB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2r, reB + 2U * IN_T_STRIDE, reB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3r, reB + 3U * IN_T_STRIDE, reB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3r, reB + 3U * IN_T_STRIDE, reB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);

            VAdd(e0i, p0i, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VSub(o0i, p0i, imB + 4U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, s0RS, IN_REP_STRIDE);
            VAdd(e1i, imB + 1U * IN_T_STRIDE, imB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o1i, imB + 1U * IN_T_STRIDE, imB + 5U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e2i, imB + 2U * IN_T_STRIDE, imB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o2i, imB + 2U * IN_T_STRIDE, imB + 6U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VAdd(e3i, imB + 3U * IN_T_STRIDE, imB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            VSub(o3i, imB + 3U * IN_T_STRIDE, imB + 7U * IN_T_STRIDE + IN_HI_GAP, REP, 1U, 1U, 1U, 8U, IN_REP_STRIDE, IN_REP_STRIDE);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* es1i = sc0 + 0U;    __ubuf__ float* ed1r = sc0 + 512U;
            __ubuf__ float* p1   = sc0 + 1024U; __ubuf__ float* q3   = sc0 + 1600U;
            __ubuf__ float* es0r = sc0 + 2112U; __ubuf__ float* ed0r = sc0 + 2624U;
            __ubuf__ float* os0r = sc0 + 3136U; __ubuf__ float* od0r = sc0 + 3648U;
            __ubuf__ float* es1r = sc2 + 0U;    __ubuf__ float* ed1i = sc2 + 512U;
            __ubuf__ float* q1   = sc2 + 1024U; __ubuf__ float* p3   = sc2 + 1600U;
            __ubuf__ float* es0i = sc2 + 2112U; __ubuf__ float* ed0i = sc2 + 2624U;
            __ubuf__ float* os0i = sc2 + 3136U; __ubuf__ float* od0i = sc2 + 3648U;

            VAdd(es0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0r, e0r, e2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1r, e1r, e3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed0i, e0i, e2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(es1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(ed1i, e1i, e3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);

            VSub(os0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od0r, o0r, o2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od0i, o0i, o2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VSub(p1, o1r, o1i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VAdd(q1, o1i, o1r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(p3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);   VSub(q3, o3r, o3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* os1rIn = reA + 64U; __ubuf__ float* od1iIn = reA + 640U;
            __ubuf__ float* os1iIn = imA + 64U; __ubuf__ float* od1rIn = imA + 640U;
            VSub(os1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VAdd(od1rIn, p1, p3, REP, 1U, 1U, 1U, 8U, 8U, 8U);
            VAdd(os1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U); VSub(od1iIn, q1, q3, REP, 1U, 1U, 1U, 8U, 8U, 8U);

            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, workRe, es0r, es1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(0U, 2U, workIm, es0i, es1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(3U, 1U, workRe, ed0r, ed1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(1U, 3U, workIm, ed0i, ed1r);
            PipeBarrier<PIPE_V>();

            VnchwFromUb<false>(mBase + 536U, mBase + 528U, 32U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            __ubuf__ float* os1r = sc2 + 0U; __ubuf__ float* od1i = sc2 + 512U;
            __ubuf__ float* os1i = sc0 + 0U; __ubuf__ float* od1r = sc0 + 512U;
            VMuls(os1r, os1rIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(os1i, os1iIn, rt, REP, 1U, 1U, 8U, 8U);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + ((0U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (0U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + ((1U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (1U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + ((2U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (2U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + ((3U ^ qf) * 8U) * kRowStep), (__ubuf__ void*)(ubPtr + kReB + (3U ^ qf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            const uint32_t nextTask = task + activeBlocks;
            const bool hasNext = (nextTask < 64U);
            if (hasNext) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, workRe, os0r, os1r);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(4U, 5U, workIm, os0i, os1i);
            VMuls(od1i, od1iIn, rt, REP, 1U, 1U, 8U, 8U);
            VMuls(od1r, od1rIn, rt, REP, 1U, 1U, 8U, 8U);
            if (hasNext) {
                // reA [0..4096) and imA [16448..20544) are dead after VMuls(od1r); overlap next Wave 0 MTE2 with tail V+MTE3!
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                LaunchBatch16Wave0(x, ubPtr, nextTask >> 2U, f, isOddF, u0a, u0b);
            }
            PipeBarrier<PIPE_V>();

            VnchwFromUb<true>(mBase + 552U, mBase + 544U, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(7U, 6U, workRe, od0r, od1i);
            EmitAddSub<REP, 512U, 8U, false, ColumnOrder::Natural>(6U, 7U, workIm, od0i, od1r);
            if (hasNext) {
                // sc0/sc2 [12288..16384) and [28736..32832) are dead after EmitAddSub(7,6); prefetch Wave 3 early!
                SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
                const uint32_t nb = nextTask >> 2U;
                __gm__ float* xp = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(nb) * 32768ULL;
                const bool sp = ((((f >> 1U) ^ (nb & 1U)) & 1U) != 0U);
                const bool sw = ((((f & 1U) ^ ((nb >> 1U) & 1U)) & 1U) != 0U);
                const uint32_t aLo = sp ? 8192U  : 0U;
                const uint32_t bLo = sp ? 0U     : 8192U;
                const uint32_t bHi = sp ? 16384U : 24576U;
                const uint32_t w2  = sw ? 0U     : 4096U;
                const uint32_t w0  = sw ? 4096U  : 0U;
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0a + 12288U), (__gm__ void*)(xp + (isOddF ? bHi : bLo) + w2), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + u0b + 12288U), (__gm__ void*)(xp + (isOddF ? bLo : bHi) + w2), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + 4096U), (__gm__ void*)(xp + bLo + w0), 0, 1U, 512U, 0U, 0U);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + 8192U), (__gm__ void*)(xp + aLo + w2), 0, 1U, 512U, 0U, 0U);
            }
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + (4U  + pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + pf * 1024U),        0, 4U, 32U, 0U, kOutGapBlk);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + (20U - pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + (1U - pf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);
            PipeBarrier<PIPE_V>();

            VnchwFromUb<false>(mBase + 568U, mBase + 560U, 16U, 16U, 8U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + (12U + pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + 2048U + pf * 1024U),        0, 4U, 32U, 0U, kOutGapBlk);
            copy_ubuf_to_gm((__gm__ void*)(yPtr + (28U - pf * 16U) * kRowStep), (__ubuf__ void*)(ubPtr + kImB + 2048U + (1U - pf) * 1024U), 0, 4U, 32U, 0U, kOutGapBlk);

            if (hasNext) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                const uint32_t nb = nextTask >> 2U;
                __gm__ float* xp = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(nb) * 32768ULL;
                const bool sp = ((((f >> 1U) ^ (nb & 1U)) & 1U) != 0U);
                const bool sw = ((((f & 1U) ^ ((nb >> 1U) & 1U)) & 1U) != 0U);
                const uint32_t aHi = sp ? 24576U : 16384U;
                const uint32_t bHi = sp ? 16384U : 24576U;
                const uint32_t w0  = sw ? 4096U  : 0U;
                const uint32_t w2  = sw ? 0U     : 4096U;
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + 20544U), (__gm__ void*)(xp + bHi + w0), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                copy_gm_to_ubuf((__ubuf__ void*)(ubPtr + 24640U), (__gm__ void*)(xp + aHi + w2), 0, 1U, 512U, 0U, 0U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
        }
    }
};

template<uint32_t INVERSE, uint32_t ROWS>
static __aicore__ __attribute__((always_inline)) void RunFold16Aiv(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelFourierFold16Aiv<INVERSE, ROWS> op;
    op.Process(x, y, tiling);
}

static __aicore__ __attribute__((noinline)) void RunBatch16Fold128Inv(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelFourierFold16Aiv<1U, 128U> op;
    op.ProcessBatch16Inv128(x, y, tiling);
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((noinline)) void RunNativeSingle2x2Scalar(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), 8U);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), 8U);
    LocalTensor<float> ub(TPosition::VECCALC, 0U, 16U);
    DataCopy(ub, xGm, 8U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ float* p = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const float r00 = p[0], i00 = p[1], r01 = p[2], i01 = p[3];
    const float r10 = p[4], i10 = p[5], r11 = p[6], i11 = p[7];
    const float s0r = r00 + r01, s0i = i00 + i01;
    const float d0r = r00 - r01, d0i = i00 - i01;
    const float s1r = r10 + r11, s1i = i10 + i11;
    const float d1r = r10 - r11, d1i = i10 - i11;
    float y0r = s0r + s1r, y0i = s0i + s1i;
    float y1r = d0r + d1r, y1i = d0i + d1i;
    float y2r = s0r - s1r, y2i = s0i - s1i;
    float y3r = d0r - d1r, y3i = d0i - d1i;
    if constexpr (INVERSE != 0U) {
        y0r *= 0.25f; y0i *= 0.25f;
        y1r *= 0.25f; y1i *= 0.25f;
        y2r *= 0.25f; y2i *= 0.25f;
        y3r *= 0.25f; y3i *= 0.25f;
    }
    p[8]  = y0r; p[9]  = y0i; p[10] = y1r; p[11] = y1i;
    p[12] = y2r; p[13] = y2i; p[14] = y3r; p[15] = y3i;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(yGm, ub[8U], 8U);
}

template<uint32_t INVERSE>
static __aicore__ __attribute__((noinline)) void RunNative8x8x8Case8(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
    KernelFourierNative8x8x8Case8<INVERSE> op;
    op.Process(x, y, raw);
}


// ============================================================================
// Shared Zero-Conflict 8x8x4 256-pt Engine (Forward & Inverse) + VnchwFromUb
// Deduplicated across H2, H3, H4, H5, H6, H7 (public 8 cases prefix untouched)
// ============================================================================
struct Shared256Const {
    static constexpr uint32_t kBufBImOff    = 4224U;
    static constexpr uint32_t kBufBImOutOff = 4160U;
    static constexpr uint32_t kSt1HiOff     = 2112U;
    static constexpr uint32_t kSt1ImOff     = 4288U;
    static constexpr uint32_t kSlotImOff    = 4160U;
    static constexpr uint32_t kSt2Q0Str     = 576U;
    static constexpr uint32_t kSt2ImOff     = 4672U;
    static constexpr uint32_t kSt3Q1Str     = 640U;
    static constexpr uint32_t kSt3ImOff     = 5184U;
};

template<bool HI_VA>
__aicore__ __attribute__((always_inline)) static void SharedVnchwFromUb(
    __ubuf__ float* dstVa, __ubuf__ float* srcVa, uint8_t rep, uint16_t dstRS, uint16_t srcRS)
{
    __ubuf__ uint64_t* dPtr = reinterpret_cast<__ubuf__ uint64_t*>(dstVa);
    __ubuf__ uint64_t* sPtr = reinterpret_cast<__ubuf__ uint64_t*>(srcVa);
    if constexpr (!HI_VA) {
        vld_va_reg(VA0, dPtr, L128); vld_va_reg(VA1, dPtr, H128);
        vld_va_reg(VA2, sPtr, L128); vld_va_reg(VA3, sPtr, H128);
        scatter_vnchwconv_b32(VA0, VA2, rep, dstRS, srcRS);
    } else {
        vld_va_reg(VA4, dPtr, L128); vld_va_reg(VA5, dPtr, H128);
        vld_va_reg(VA6, sPtr, L128); vld_va_reg(VA7, sPtr, H128);
        scatter_vnchwconv_b32(VA4, VA6, rep, dstRS, srcRS);
    }
}

template<bool IS_INV>
static __aicore__ __attribute__((noinline)) void SharedFft8Stages234(
    __ubuf__ float* outRe, __ubuf__ float* outIm,
    __ubuf__ float* slotRe, __ubuf__ float* slotIm,
    __ubuf__ float* sc)
{
    __ubuf__ float *er0 = sc + 0U,    *er1 = sc + 1088U;
    __ubuf__ float *ei0 = sc + 2176U, *ei1 = sc + 3264U;
    __ubuf__ float *dr  = sc + 4352U, *di  = sc + 6464U;

    __ubuf__ float *es0r = slotRe + 0U,    *ed0r = slotRe + 512U;
    __ubuf__ float *es0i = slotRe + 1024U, *ed0i = slotRe + 1536U;
    __ubuf__ float *os0r = slotRe + 2048U, *od0r = slotRe + 2560U;
    __ubuf__ float *u1r  = slotRe + 3072U, *u1i  = slotRe + 3584U;
    __ubuf__ float *es1r = slotIm + 0U,    *ed1r = slotIm + 512U;
    __ubuf__ float *es1i = slotIm + 1024U, *ed1i = slotIm + 1536U;
    __ubuf__ float *os0i = slotIm + 2048U, *od0i = slotIm + 2560U;
    __ubuf__ float *u3r  = slotIm + 3072U, *u3i  = slotIm + 3584U;

    vadd(es0r, er0,        er1,        8U, 1U,1U,1U, 8U,8U,8U); vsub(ed0r, er0,        er1,        8U, 1U,1U,1U, 8U,8U,8U);
    vadd(es1r, er0 + 512U, er1 + 512U, 8U, 1U,1U,1U, 8U,8U,8U); vsub(ed1r, er0 + 512U, er1 + 512U, 8U, 1U,1U,1U, 8U,8U,8U);
    vadd(es0i, ei0,        ei1,        8U, 1U,1U,1U, 8U,8U,8U); vsub(ed0i, ei0,        ei1,        8U, 1U,1U,1U, 8U,8U,8U);
    vadd(es1i, ei0 + 512U, ei1 + 512U, 8U, 1U,1U,1U, 8U,8U,8U); vsub(ed1i, ei0 + 512U, ei1 + 512U, 8U, 1U,1U,1U, 8U,8U,8U);

    if constexpr (!IS_INV) {
        vadd(os0r, dr,         di + 1024U, 8U, 1U,1U,1U, 8U,8U,8U); vsub(od0r, dr,         di + 1024U, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(os0i, di,         dr + 1024U, 8U, 1U,1U,1U, 8U,8U,8U); vadd(od0i, di,         dr + 1024U, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(u1r,  dr + 512U,  di + 512U,  8U, 1U,1U,1U, 8U,8U,8U); vsub(u1i,  di + 512U,  dr + 512U,  8U, 1U,1U,1U, 8U,8U,8U);
        vsub(u3r,  di + 1536U, dr + 1536U, 8U, 1U,1U,1U, 8U,8U,8U); vadd(u3i,  dr + 1536U, di + 1536U, 8U, 1U,1U,1U, 8U,8U,8U);
    } else {
        vsub(os0r, dr,         di + 1024U, 8U, 1U,1U,1U, 8U,8U,8U); vadd(od0r, dr,         di + 1024U, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(os0i, di,         dr + 1024U, 8U, 1U,1U,1U, 8U,8U,8U); vsub(od0i, di,         dr + 1024U, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(u1r,  dr + 512U,  di + 512U,  8U, 1U,1U,1U, 8U,8U,8U); vadd(u1i,  dr + 512U,  di + 512U,  8U, 1U,1U,1U, 8U,8U,8U);
        vadd(u3r,  dr + 1536U, di + 1536U, 8U, 1U,1U,1U, 8U,8U,8U); vsub(u3i,  dr + 1536U, di + 1536U, 8U, 1U,1U,1U, 8U,8U,8U);
    }
    PipeBarrier<PIPE_V>();

    __ubuf__ float *os1rIn = sc + 0U,    *od1iIn = sc + 512U;
    __ubuf__ float *od1rIn = sc + 1024U, *os1iIn = sc + 1536U;
    vadd(outRe + 0U*512U, es0r, es1r, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outRe + 4U*512U, es0r, es1r, 8U, 1U,1U,1U, 8U,8U,8U);
    vadd(outIm + 0U*512U, es0i, es1i, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outIm + 4U*512U, es0i, es1i, 8U, 1U,1U,1U, 8U,8U,8U);
    if constexpr (!IS_INV) {
        vadd(outRe + 2U*512U, ed0r, ed1i, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outRe + 6U*512U, ed0r, ed1i, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(outIm + 2U*512U, ed0i, ed1r, 8U, 1U,1U,1U, 8U,8U,8U); vadd(outIm + 6U*512U, ed0i, ed1r, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(os1rIn, u1r, u3r, 8U, 1U,1U,1U, 8U,8U,8U); vsub(od1rIn, u1r, u3r, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(os1iIn, u1i, u3i, 8U, 1U,1U,1U, 8U,8U,8U); vadd(od1iIn, u1i, u3i, 8U, 1U,1U,1U, 8U,8U,8U);
    } else {
        vsub(outRe + 2U*512U, ed0r, ed1i, 8U, 1U,1U,1U, 8U,8U,8U); vadd(outRe + 6U*512U, ed0r, ed1i, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(outIm + 2U*512U, ed0i, ed1r, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outIm + 6U*512U, ed0i, ed1r, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(os1rIn, u1r, u3r, 8U, 1U,1U,1U, 8U,8U,8U); vadd(od1rIn, u1r, u3r, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(os1iIn, u1i, u3i, 8U, 1U,1U,1U, 8U,8U,8U); vsub(od1iIn, u1i, u3i, 8U, 1U,1U,1U, 8U,8U,8U);
    }
    PipeBarrier<PIPE_V>();

    __ubuf__ float *os1r = slotIm + 0U, *od1i = slotIm + 512U;
    __ubuf__ float *od1r = slotRe + 0U, *os1i = slotRe + 512U;
    vmuls(os1r, os1rIn, 0.7071067811865475244f, 16U, 1U,1U, 8U,8U);
    vmuls(od1r, od1rIn, 0.7071067811865475244f, 16U, 1U,1U, 8U,8U);
    PipeBarrier<PIPE_V>();

    vadd(outRe + 1U*512U, os0r, os1r, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outRe + 5U*512U, os0r, os1r, 8U, 1U,1U,1U, 8U,8U,8U);
    vadd(outIm + 1U*512U, os0i, os1i, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outIm + 5U*512U, os0i, os1i, 8U, 1U,1U,1U, 8U,8U,8U);
    if constexpr (!IS_INV) {
        vadd(outRe + 3U*512U, od0r, od1i, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outRe + 7U*512U, od0r, od1i, 8U, 1U,1U,1U, 8U,8U,8U);
        vsub(outIm + 3U*512U, od0i, od1r, 8U, 1U,1U,1U, 8U,8U,8U); vadd(outIm + 7U*512U, od0i, od1r, 8U, 1U,1U,1U, 8U,8U,8U);
    } else {
        vsub(outRe + 3U*512U, od0r, od1i, 8U, 1U,1U,1U, 8U,8U,8U); vadd(outRe + 7U*512U, od0r, od1i, 8U, 1U,1U,1U, 8U,8U,8U);
        vadd(outIm + 3U*512U, od0i, od1r, 8U, 1U,1U,1U, 8U,8U,8U); vsub(outIm + 7U*512U, od0i, od1r, 8U, 1U,1U,1U, 8U,8U,8U);
    }
    PipeBarrier<PIPE_V>();
}

template<bool IS_INV>
static __aicore__ __attribute__((noinline)) void SharedFft256Step1W256(
    __ubuf__ float* bufA, __ubuf__ float* bufBRe, __ubuf__ float* sc,
    __ubuf__ float* w256Re, __ubuf__ float* w256Im, float q0Scale)
{
    __ubuf__ float* bufBIm = bufBRe + Shared256Const::kBufBImOff;
    __ubuf__ float *s1ReLo = bufA, *s1ReHi = bufA + Shared256Const::kSt1HiOff;
    __ubuf__ float *s1ImLo = bufA + Shared256Const::kSt1ImOff, *s1ImHi = bufA + Shared256Const::kSt1ImOff + Shared256Const::kSt1HiOff;
    vadd(sc + 0U,    s1ReLo + 0U,    s1ReHi + 0U,    16U, 1U,1U,1U, 8U,8U,8U);
    vadd(sc + 1088U, s1ReLo + 1024U, s1ReHi + 1024U, 16U, 1U,1U,1U, 8U,8U,8U);
    vsub(sc + 4352U, s1ReLo + 0U,    s1ReHi + 0U,    16U, 1U,1U,1U, 8U,8U,8U);
    vsub(sc + 5376U, s1ReLo + 1024U, s1ReHi + 1024U, 16U, 1U,1U,1U, 8U,8U,8U);
    vadd(sc + 2176U, s1ImLo + 0U,    s1ImHi + 0U,    16U, 1U,1U,1U, 8U,8U,8U);
    vadd(sc + 3264U, s1ImLo + 1024U, s1ImHi + 1024U, 16U, 1U,1U,1U, 8U,8U,8U);
    vsub(sc + 6464U, s1ImLo + 0U,    s1ImHi + 0U,    16U, 1U,1U,1U, 8U,8U,8U);
    vsub(sc + 7488U, s1ImLo + 1024U, s1ImHi + 1024U, 16U, 1U,1U,1U, 8U,8U,8U);
    PipeBarrier<PIPE_V>();
    SharedFft8Stages234<IS_INV>(bufBRe, bufBIm, bufA, bufA + Shared256Const::kSlotImOff, sc);

    __ubuf__ float *st2Re = bufA, *st2Im = bufA + Shared256Const::kSt2ImOff;
    if constexpr (!IS_INV) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st2Re),        reinterpret_cast<__ubuf__ uint32_t*>(bufBRe),        4U, 1U,1U, 8U,8U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st2Re + 320U), reinterpret_cast<__ubuf__ uint32_t*>(bufBRe + 256U), 4U, 1U,1U, 8U,8U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st2Im),        reinterpret_cast<__ubuf__ uint32_t*>(bufBIm),        4U, 1U,1U, 8U,8U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st2Im + 320U), reinterpret_cast<__ubuf__ uint32_t*>(bufBIm + 256U), 4U, 1U,1U, 8U,8U);
    } else {
        vmuls(st2Re,        bufBRe,        q0Scale, 4U, 1U,1U, 8U,8U);
        vmuls(st2Re + 320U, bufBRe + 256U, q0Scale, 4U, 1U,1U, 8U,8U);
        vmuls(st2Im,        bufBIm,        q0Scale, 4U, 1U,1U, 8U,8U);
        vmuls(st2Im + 320U, bufBIm + 256U, q0Scale, 4U, 1U,1U, 8U,8U);
    }
    vmul(sc + 0U,    bufBRe + 512U, w256Re, 56U, 1U,1U,1U, 8U,8U,8U);
    vmul(sc + 3648U, bufBIm + 512U, w256Im, 56U, 1U,1U,1U, 8U,8U,8U);
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t b = 0U; b < 4U; ++b) {
        vsub(st2Re + Shared256Const::kSt2Q0Str + b*64U,        sc + b*64U,        sc + 3648U + b*64U,        7U, 1U,1U,1U, 72U,64U,64U);
        vsub(st2Re + Shared256Const::kSt2Q0Str + 320U + b*64U, sc + 256U + b*64U, sc + 3648U + 256U + b*64U, 7U, 1U,1U,1U, 72U,64U,64U);
    }
    PipeBarrier<PIPE_V>();
    vmul(sc + 0U,    bufBRe + 512U, w256Im, 56U, 1U,1U,1U, 8U,8U,8U);
    vmul(sc + 3648U, bufBIm + 512U, w256Re, 56U, 1U,1U,1U, 8U,8U,8U);
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t b = 0U; b < 4U; ++b) {
        vadd(st2Im + Shared256Const::kSt2Q0Str + b*64U,        sc + b*64U,        sc + 3648U + b*64U,        7U, 1U,1U,1U, 72U,64U,64U);
        vadd(st2Im + Shared256Const::kSt2Q0Str + 320U + b*64U, sc + 256U + b*64U, sc + 3648U + 256U + b*64U, 7U, 1U,1U,1U, 72U,64U,64U);
    }
    PipeBarrier<PIPE_V>();
}

template<bool IS_INV>
static __aicore__ __attribute__((noinline)) void SharedFft256Step2(
    __ubuf__ float* bufA, __ubuf__ float* bufBRe, __ubuf__ float* sc)
{
    __ubuf__ float* bufBIm = bufBRe + Shared256Const::kBufBImOff;
    __ubuf__ float *st2Re = bufA, *st2Im = bufA + Shared256Const::kSt2ImOff;
    vadd(sc + 0U,    st2Re + 0U,   st2Re + 320U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 4352U, st2Re + 0U,   st2Re + 320U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 512U,  st2Re + 64U,  st2Re + 384U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 4864U, st2Re + 64U,  st2Re + 384U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 1088U, st2Re + 128U, st2Re + 448U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 5376U, st2Re + 128U, st2Re + 448U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 1600U, st2Re + 192U, st2Re + 512U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 5888U, st2Re + 192U, st2Re + 512U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 2176U, st2Im + 0U,   st2Im + 320U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 6464U, st2Im + 0U,   st2Im + 320U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 2688U, st2Im + 64U,  st2Im + 384U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 6976U, st2Im + 64U,  st2Im + 384U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 3264U, st2Im + 128U, st2Im + 448U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 7488U, st2Im + 128U, st2Im + 448U, 8U, 1U,1U,1U, 8U,72U,72U);
    vadd(sc + 3776U, st2Im + 192U, st2Im + 512U, 8U, 1U,1U,1U, 8U,72U,72U);
    vsub(sc + 8000U, st2Im + 192U, st2Im + 512U, 8U, 1U,1U,1U, 8U,72U,72U);
    PipeBarrier<PIPE_V>();
    SharedFft8Stages234<IS_INV>(bufBRe, bufBIm, bufA, bufA + Shared256Const::kSlotImOff, sc);
}

template<bool IS_INV>
static __aicore__ __attribute__((noinline)) void SharedFft256Step3(
    __ubuf__ float* bufA, __ubuf__ float* bufBRe, __ubuf__ float* sc,
    __ubuf__ float* w32ReO, __ubuf__ float* w32ImO,
    __ubuf__ float* w32ReE, __ubuf__ float* w32ImE)
{
    __ubuf__ float* bufBIm = bufBRe + Shared256Const::kBufBImOff;
    __ubuf__ float *st3Re = bufA, *st3Im = bufA + Shared256Const::kSt3ImOff;
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st3Re), reinterpret_cast<__ubuf__ uint32_t*>(bufBRe), 8U, 2U,1U, 9U,8U);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(st3Im), reinterpret_cast<__ubuf__ uint32_t*>(bufBIm), 8U, 2U,1U, 9U,8U);
    #pragma unroll
    for (uint32_t qi = 0U; qi < 7U; ++qi) {
        const uint32_t off = (qi + 1U) * 512U;
        __ubuf__ float* wrOdd  = ((qi & 1U) ? w32ReE : w32ReO) + qi * 64U;
        __ubuf__ float* wrEven = ((qi & 1U) ? w32ReO : w32ReE) + qi * 64U;
        __ubuf__ float* wiOdd  = ((qi & 1U) ? w32ImE : w32ImO) + qi * 64U;
        __ubuf__ float* wiEven = ((qi & 1U) ? w32ImO : w32ImE) + qi * 64U;
        vmul(sc + qi*512U,               bufBRe + off,       wrOdd,  4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + qi*512U + 64U,         bufBRe + off + 64U, wrEven, 4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + 3648U + qi*512U,       bufBIm + off,       wiOdd,  4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + 3648U + qi*512U + 64U, bufBIm + off + 64U, wiEven, 4U, 1U,1U,1U, 16U,16U,0U);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t qi = 0U; qi < 7U; ++qi) {
        vsub(st3Re + (qi + 1U) * Shared256Const::kSt3Q1Str, sc + qi*512U, sc + 3648U + qi*512U, 8U, 2U,1U,1U, 9U,8U,8U);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t qi = 0U; qi < 7U; ++qi) {
        const uint32_t off = (qi + 1U) * 512U;
        __ubuf__ float* wrOdd  = ((qi & 1U) ? w32ReE : w32ReO) + qi * 64U;
        __ubuf__ float* wrEven = ((qi & 1U) ? w32ReO : w32ReE) + qi * 64U;
        __ubuf__ float* wiOdd  = ((qi & 1U) ? w32ImE : w32ImO) + qi * 64U;
        __ubuf__ float* wiEven = ((qi & 1U) ? w32ImO : w32ImE) + qi * 64U;
        vmul(sc + qi*512U,               bufBRe + off,       wiOdd,  4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + qi*512U + 64U,         bufBRe + off + 64U, wiEven, 4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + 3648U + qi*512U,       bufBIm + off,       wrOdd,  4U, 1U,1U,1U, 16U,16U,0U);
        vmul(sc + 3648U + qi*512U + 64U, bufBIm + off + 64U, wrEven, 4U, 1U,1U,1U, 16U,16U,0U);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t qi = 0U; qi < 7U; ++qi) {
        vadd(st3Im + (qi + 1U) * Shared256Const::kSt3Q1Str, sc + qi*512U, sc + 3648U + qi*512U, 8U, 2U,1U,1U, 9U,8U,8U);
    }
    PipeBarrier<PIPE_V>();

    __ubuf__ float *a0r = sc + 0U,    *a1r = sc + 1024U;
    __ubuf__ float *b0r = sc + 2112U, *b1r = sc + 3136U;
    __ubuf__ float *a0i = sc + 4224U, *a1i = sc + 5248U;
    __ubuf__ float *b0i = sc + 6336U, *b1i = sc + 7360U;
    #pragma unroll
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t dstO = 8U * h, srcO = 16U * h;
        vadd(a0r + dstO, st3Re + 0U  + srcO, st3Re + 64U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vsub(a1r + dstO, st3Re + 0U  + srcO, st3Re + 64U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vadd(b0r + dstO, st3Re + 32U + srcO, st3Re + 96U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vsub(b1r + dstO, st3Re + 32U + srcO, st3Re + 96U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vadd(a0i + dstO, st3Im + 0U  + srcO, st3Im + 64U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vsub(a1i + dstO, st3Im + 0U  + srcO, st3Im + 64U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vadd(b0i + dstO, st3Im + 32U + srcO, st3Im + 96U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
        vsub(b1i + dstO, st3Im + 32U + srcO, st3Im + 96U + srcO, 8U, 2U,9U,9U, 16U,80U,80U);
    }
    PipeBarrier<PIPE_V>();
    __ubuf__ float* bufBImOut = bufBRe + Shared256Const::kBufBImOutOff;
    vadd(bufBRe + 0U,       a0r, b0r, 16U, 1U,1U,1U, 8U,8U,8U);
    vsub(bufBRe + 2048U,    a0r, b0r, 16U, 1U,1U,1U, 8U,8U,8U);
    vadd(bufBImOut + 0U,    a0i, b0i, 16U, 1U,1U,1U, 8U,8U,8U);
    vsub(bufBImOut + 2048U, a0i, b0i, 16U, 1U,1U,1U, 8U,8U,8U);
    if constexpr (!IS_INV) {
        vadd(bufBRe + 1024U,    a1r, b1i, 16U, 1U,1U,1U, 8U,8U,8U);
        vsub(bufBRe + 3072U,    a1r, b1i, 16U, 1U,1U,1U, 8U,8U,8U);
        vsub(bufBImOut + 1024U, a1i, b1r, 16U, 1U,1U,1U, 8U,8U,8U);
        vadd(bufBImOut + 3072U, a1i, b1r, 16U, 1U,1U,1U, 8U,8U,8U);
    } else {
        vsub(bufBRe + 1024U,    a1r, b1i, 16U, 1U,1U,1U, 8U,8U,8U);
        vadd(bufBRe + 3072U,    a1r, b1i, 16U, 1U,1U,1U, 8U,8U,8U);
        vadd(bufBImOut + 1024U, a1i, b1r, 16U, 1U,1U,1U, 8U,8U,8U);
        vsub(bufBImOut + 3072U, a1i, b1r, 16U, 1U,1U,1U, 8U,8U,8U);
    }
    PipeBarrier<PIPE_V>();
}

// Unified H2 (8x256x256) & H3 (16x256x256) template using shared 8x8x4 engine
template<bool IS_H3>
class KernelFourier256x256Shared {
    static constexpr uint32_t kIo0          = 0U;
    static constexpr uint32_t kIo1          = 8576U;
    static constexpr uint32_t kBufA         = 17152U;
    static constexpr uint32_t kW256Re       = 27584U;
    static constexpr uint32_t kW256Im       = 31296U;
    static constexpr uint32_t kW32ReO       = 35008U;
    static constexpr uint32_t kW32ImO       = 35520U;
    static constexpr uint32_t kW32ReE       = 36096U;
    static constexpr uint32_t kW32ImE       = 36608U;
    static constexpr uint32_t kBufB         = 37120U;
    static constexpr uint32_t kSt1HiOff     = Shared256Const::kSt1HiOff;
    static constexpr uint32_t kSt1ImOff     = Shared256Const::kSt1ImOff;
    static constexpr uint32_t kVaTable      = 45440U;
    static constexpr uint32_t kUbWords      = 45632U;

    __aicore__ inline void DeinterleaveTransposeRow(__ubuf__ float* va, uint32_t cur)
    {
        SharedVnchwFromUb<false>(va + 4U * 8U, va + (cur * 2U + 0U) * 8U, 32U, 8U, 1U);
        SharedVnchwFromUb<true> (va + 5U * 8U, va + (cur * 2U + 1U) * 8U, 32U, 8U, 1U);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void TransposeInterleaveRow(__ubuf__ float* va, uint32_t cur)
    {
        __ubuf__ float* dstBase = va + (10U + cur * 4U) * 8U;
        SharedVnchwFromUb<false>(dstBase +  0U, va + 6U * 8U, 16U, 4U, 32U);
        SharedVnchwFromUb<true> (dstBase +  8U, va + 7U * 8U, 16U, 4U, 32U);
        SharedVnchwFromUb<false>(dstBase + 16U, va + 8U * 8U, 16U, 4U, 32U);
        SharedVnchwFromUb<true> (dstBase + 24U, va + 9U * 8U, 16U, 4U, 32U);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void DeinterleaveCol(__ubuf__ float* ubPtr, uint32_t ioOff)
    {
        __ubuf__ uint32_t* lo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff);
        __ubuf__ uint32_t* hi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff + 4096U);
        __ubuf__ uint32_t* dReLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA);
        __ubuf__ uint32_t* dReHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1HiOff);
        __ubuf__ uint32_t* dImLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff);
        __ubuf__ uint32_t* dImHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff + kSt1HiOff);
        vcopy(dReLo + 0U, lo + 0U,  16U, 2U, 4U, 16U, 32U);
        vcopy(dReLo + 8U, lo + 8U,  16U, 2U, 4U, 16U, 32U);
        vcopy(dReHi + 0U, hi + 0U,  16U, 2U, 4U, 16U, 32U);
        vcopy(dReHi + 8U, hi + 8U,  16U, 2U, 4U, 16U, 32U);
        vcopy(dImLo + 0U, lo + 16U, 16U, 2U, 4U, 16U, 32U);
        vcopy(dImLo + 8U, lo + 24U, 16U, 2U, 4U, 16U, 32U);
        vcopy(dImHi + 0U, hi + 16U, 16U, 2U, 4U, 16U, 32U);
        vcopy(dImHi + 8U, hi + 24U, 16U, 2U, 4U, 16U, 32U);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void InterleaveCol(__ubuf__ float* va, uint32_t cur)
    {
        SharedVnchwFromUb<false>(va + 19U * 8U, va + 18U * 8U, 64U, 16U, 8U);
        PipeBarrier<PIPE_V>();
        SharedVnchwFromUb<true>(va + (20U + cur) * 8U, va + 19U * 8U, 64U, 16U, 16U);
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
    {
        constexpr uint32_t kTotalTiles = IS_H3 ? 256U : 128U;
        constexpr uint32_t kHalfTiles  = kTotalTiles >> 1U;
        constexpr uint32_t kWavePer32  = IS_H3 ? 4U : 2U;
        constexpr uint32_t kWaveMask   = kWavePer32 - 1U;
        constexpr uint32_t kWaveFlagT  = kWavePer32 - 1U;
        constexpr uint64_t kHalfGmStep = IS_H3 ? 1048576ULL : 524288ULL;
        constexpr uint32_t kMetaWords  = IS_H3 ? kH3MetadataWords : kH2MetadataWords;
        constexpr uint32_t kVaOff      = IS_H3 ? kH3VaOffsetWords : kH2VaOffsetWords;
        constexpr uint32_t kW256Seed   = IS_H3 ? kH3W256SeedWords : kH2W256SeedWords;

        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t numBlocks = static_cast<uint32_t>(GetBlockNum());
        const bool is32 = (numBlocks == 32U);
        const uint32_t baseT = is32 ? (kWavePer32 * 2U) : (kTotalTiles / numBlocks);
        const uint32_t remT  = is32 ? 0U : (kTotalTiles % numBlocks);
        const uint32_t numTiles  = baseT + (block < remT ? 1U : 0U);
        const uint32_t tileStart = block * baseT + (block < remT ? block : remT);

        GlobalTensor<float> xGm, yGm, metaGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw) + kFourierMetadataOffsetWords);

        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        __ubuf__ float* vaPtr = ubPtr + kVaTable;
        const DataCopyParams rowRead {16U, 64U, 0U, 1U};
        const DataCopyParams rowWrite{16U, 64U, 1U, 0U};

        DataCopy(ub[kBufA], metaGm[(block & 7U) * 1408U], kMetaWords);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        const uint32_t p1Tile0 = is32 ? (block * kWavePer32) : tileStart;
        if (numTiles > 0U) {
            DataCopy(ub[kIo0], xGm[static_cast<uint64_t>(p1Tile0) * 8192ULL], rowRead);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        ICachePreLoad(6);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(vaPtr),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kVaOff),
              3U, 1U, 1U, 8U, 8U);
        Brcb(ub[kW256Re], ub[kBufA],                    56U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW256Im], ub[kBufA + 448U],             56U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ReO], ub[kBufA + kW256Seed],        7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ImO], ub[kBufA + kW256Seed + 56U],  7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ReE], ub[kBufA + kW256Seed],        7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ImE], ub[kBufA + kW256Seed + 56U],  7U,  BrcbRepeatParams{1U, 8U});
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        for (uint32_t t = 0U; t < numTiles; ++t) {
            const uint32_t cur = t & 1U;
            const uint32_t curOff = cur ? kIo1 : kIo0;
            const uint32_t nxtOff = cur ? kIo0 : kIo1;
            const uint32_t curTid = is32 ? (((t & kWavePer32) ? kHalfTiles : 0U) + block * kWavePer32 + (t & kWaveMask)) : (tileStart + t);
            if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            if (t + 1U < numTiles) {
                if (t >= 1U) {
                    if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
                    else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                }
                const uint32_t nt = t + 1U;
                const uint32_t nxtTid = is32 ? (((nt & kWavePer32) ? kHalfTiles : 0U) + block * kWavePer32 + (nt & kWaveMask)) : (tileStart + nt);
                DataCopy(ub[nxtOff], xGm[static_cast<uint64_t>(nxtTid) * 8192ULL], rowRead);
                if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            DeinterleaveTransposeRow(vaPtr, cur);
            SharedFft256Step1W256<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff, ubPtr + kW256Re, ubPtr + kW256Im, 1.0f);
            SharedFft256Step2<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff);
            SharedFft256Step3<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
            TransposeInterleaveRow(vaPtr, cur);
            if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
            else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
            DataCopy(yGm[static_cast<uint64_t>(curTid) * 8192ULL], ub[curOff], rowWrite);
            if (is32 && t == kWaveFlagT) { CrossCoreSetFlag<0U, PIPE_MTE3>(9U); }
            if (is32) {
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            } else if (t + 2U < numTiles) {
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            }
        }

        CrossCoreSetFlag<0U, PIPE_MTE3>(8U);
        if (is32) { CrossCoreWaitFlag(9U); }
        else      { CrossCoreWaitFlag(8U); }

        const DataCopyParams colRead {256U, 4U, 60U, 0U};
        const DataCopyParams colWrite{256U, 4U, 0U, 60U};
        const uint32_t b2 = numBlocks - 1U - block;
        const uint32_t numTiles2 = baseT + (b2 < remT ? 1U : 0U);
        const uint32_t tileStart2 = b2 * baseT + (b2 < remT ? b2 : remT);
        const uint64_t colBase32 = IS_H3
            ? (static_cast<uint64_t>(b2 >> 2U) * 131072ULL + static_cast<uint64_t>(b2 & 3U) * 128ULL)
            : (static_cast<uint64_t>(b2 >> 3U) * 131072ULL + static_cast<uint64_t>(b2 & 7U) * 64ULL);

        if (numTiles2 > 0U) {
            if (is32) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            const uint64_t off0 = is32
                ? colBase32
                : (static_cast<uint64_t>(tileStart2 >> 4U) * 131072ULL + static_cast<uint64_t>(tileStart2 & 15U) * 32ULL);
            DataCopy(ub[kIo0], yGm[off0], colRead);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t t = 0U; t < numTiles2; ++t) {
            const uint32_t cur = t & 1U;
            const uint32_t curOff = cur ? kIo1 : kIo0;
            const uint32_t nxtOff = cur ? kIo0 : kIo1;
            const uint64_t curGm = is32
                ? (((t & kWavePer32) ? kHalfGmStep : 0ULL) + colBase32 + static_cast<uint64_t>(t & kWaveMask) * 32ULL)
                : (static_cast<uint64_t>((tileStart2 + t) >> 4U) * 131072ULL + static_cast<uint64_t>((tileStart2 + t) & 15U) * 32ULL);
            if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            DeinterleaveCol(ubPtr, curOff);
            SharedFft256Step1W256<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff, ubPtr + kW256Re, ubPtr + kW256Im, 1.0f);
            SharedFft256Step2<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff);
            if (t + 1U < numTiles2) {
                if (is32 && t == kWaveFlagT) { CrossCoreWaitFlag(8U); }
                if (is32 || t >= 1U) {
                    if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
                    else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                }
                const uint32_t nt = t + 1U;
                const uint64_t nxtGm = is32
                    ? (((nt & kWavePer32) ? kHalfGmStep : 0ULL) + colBase32 + static_cast<uint64_t>(nt & kWaveMask) * 32ULL)
                    : (static_cast<uint64_t>((tileStart2 + nt) >> 4U) * 131072ULL + static_cast<uint64_t>((tileStart2 + nt) & 15U) * 32ULL);
                DataCopy(ub[nxtOff], yGm[nxtGm], colRead);
                if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            SharedFft256Step3<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + curOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
            InterleaveCol(vaPtr, cur);
            if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
            else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
            DataCopy(yGm[curGm], ub[curOff], colWrite);
            if (t + 2U < numTiles2) {
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            }
        }
        ResetMask();
    }
};

static __aicore__ __attribute__((noinline)) void RunH2_8x256x256(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
    KernelFourier256x256Shared<false> op;
    op.Process(x, y, raw);
}

static __aicore__ __attribute__((noinline)) void RunH3_16x256x256(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
    KernelFourier256x256Shared<true> op;
    op.Process(x, y, raw);
}

class KernelFourierH4_1x1024x1024 {
static constexpr uint32_t kIo0          = 0U;      // 8448 floats (EVEN)
static constexpr uint32_t kIo1          = 8576U;   // 8448 floats (EVEN)
static constexpr uint32_t kBufA         = 17152U;  // 10432 floats (EVEN)
static constexpr uint32_t kW256Re       = 27584U;  // 3584 floats (ODD)
static constexpr uint32_t kW256Im       = 31168U;  // 3584 floats (ODD)
static constexpr uint32_t kW32ReO       = 34752U;  // 448 floats (ODD)
static constexpr uint32_t kW32ImO       = 35264U;  // 448 floats (ODD)
static constexpr uint32_t kW32ReE       = 35712U;  // 448 floats (EVEN)
static constexpr uint32_t kW32ImE       = 36224U;  // 448 floats (EVEN)
static constexpr uint32_t kBufB         = 36736U;  // 9216 floats (EVEN)
static constexpr uint32_t kW1024W1      = 46016U;  // 512 floats (ODD)
static constexpr uint32_t kW1024W2      = 46528U;  // 512 floats (ODD)
static constexpr uint32_t kW1024W3      = 47040U;  // 512 floats (ODD)
static constexpr uint32_t kVaTable      = 47616U;  // 384 floats (EVEN)
static constexpr uint32_t kUbWords      = 48000U;  // 186.5 KiB <= 192 KiB
static_assert(kUbWords * sizeof(float) <= 192U * 1024U, "H4 UB exceeds 192 KiB");
static constexpr uint32_t kBufBImOff    = 4224U;
static constexpr uint32_t kBufBImOutOff = 4160U;
static constexpr uint32_t kP1BufBImOff  = 4672U;   // 72*64 (EVEN)
static constexpr uint32_t kSt1HiOff     = 2112U;
static constexpr uint32_t kSt1ImOff     = 4288U;
static constexpr uint32_t kSlotImOff    = 4160U;
static constexpr uint32_t kSt2Q0Str     = 576U;
static constexpr uint32_t kSt2ImOff     = 4672U;
static constexpr uint32_t kSt3Q1Str     = 640U;
static constexpr uint32_t kSt3ImOff     = 5184U;

template<uint32_t REP, uint16_t SRC_BLK, uint16_t SRC_REP>
__aicore__ __attribute__((always_inline)) static void Radix4Stage1(
__ubuf__ float* t,
__ubuf__ float* s0r, __ubuf__ float* s1r, __ubuf__ float* s2r, __ubuf__ float* s3r,
__ubuf__ float* s0i, __ubuf__ float* s1i, __ubuf__ float* s2i, __ubuf__ float* s3i)
{
constexpr uint32_t W = REP * 64U;
vadd(t + 0U * W, s0r, s2r, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vsub(t + 1U * W, s0r, s2r, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vadd(t + 2U * W + 64U, s1r, s3r, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vsub(t + 3U * W + 64U, s1r, s3r, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vadd(t + 4U * W + 128U, s0i, s2i, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vsub(t + 5U * W + 128U, s0i, s2i, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vadd(t + 6U * W + 192U, s1i, s3i, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
vsub(t + 7U * W + 192U, s1i, s3i, REP, 1U, SRC_BLK, SRC_BLK, 8U, SRC_REP, SRC_REP);
}

template<uint32_t W_STR, uint32_t REP>
__aicore__ __attribute__((always_inline)) static void Radix4Stage2Half(
__ubuf__ float* d0r, __ubuf__ float* d1r, __ubuf__ float* d2r, __ubuf__ float* d3r,
__ubuf__ float* d0i, __ubuf__ float* d1i, __ubuf__ float* d2i, __ubuf__ float* d3i,
__ubuf__ float* t)
{
__ubuf__ float* t0r = t + 0U * W_STR; __ubuf__ float* t1r = t + 1U * W_STR;
__ubuf__ float* t2r = t + 2U * W_STR + 64U; __ubuf__ float* t3r = t + 3U * W_STR + 64U;
__ubuf__ float* t0i = t + 4U * W_STR + 128U; __ubuf__ float* t1i = t + 5U * W_STR + 128U;
__ubuf__ float* t2i = t + 6U * W_STR + 192U; __ubuf__ float* t3i = t + 7U * W_STR + 192U;
vadd(d0r, t0r, t2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(d2r, t0r, t2r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(d0i, t0i, t2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(d2i, t0i, t2i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(d1r, t1r, t3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(d3r, t1r, t3i, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(d1i, t1i, t3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(d3i, t1i, t3r, REP, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline static void Fft256Batch16PartA(__ubuf__ float* ubPtr, uint32_t scOff) {
SharedFft256Step1W256<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW256Re, ubPtr + kW256Im, 1.0f);
SharedFft256Step2<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff);
}
__aicore__ inline static void Fft256Batch16PartB(__ubuf__ float* ubPtr, uint32_t scOff) {
SharedFft256Step3<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
}
template<bool HI_VA>
__aicore__ __attribute__((always_inline)) static void VnchwFromUb(__ubuf__ float* d, __ubuf__ float* s, uint8_t r, uint16_t dRS, uint16_t sRS) {
SharedVnchwFromUb<HI_VA>(d, s, r, dRS, sRS);
}

__aicore__ inline void PrepareRow1024Tile(__ubuf__ float* ubPtr, __ubuf__ float* va, uint32_t rawOff, uint32_t r)
{
__ubuf__ float* aRe = ubPtr + kBufA;
__ubuf__ float* aIm = ubPtr + kBufA + kSt1ImOff;
__ubuf__ float* bRe = ubPtr + kBufB;
__ubuf__ float* bIm = ubPtr + kBufB + kP1BufBImOff;
__ubuf__ float* rawP = ubPtr + rawOff;
__ubuf__ float* w1r = ubPtr + kW1024W1;
__ubuf__ float* w1i = ubPtr + kW1024W1 + 256U;
__ubuf__ float* w2r = ubPtr + kW1024W2;
__ubuf__ float* w2i = ubPtr + kW1024W2 + 256U;
__ubuf__ float* w3r = ubPtr + kW1024W3;
__ubuf__ float* w3i = ubPtr + kW1024W3 + 256U;
constexpr uint32_t kCS = 1152U;
constexpr uint32_t kKS = 1088U;
constexpr uint32_t kQB = 264U;

// Step 0: 8 x vreducev2(32) natural-order deinterleave with +64 ODD skew on q=2,3 (0% BG conflict!)
__ubuf__ uint32_t* rawU = reinterpret_cast<__ubuf__ uint32_t*>(rawP);
__ubuf__ uint32_t* aReU = reinterpret_cast<__ubuf__ uint32_t*>(aRe);
__ubuf__ uint32_t* aImU = reinterpret_cast<__ubuf__ uint32_t*>(aIm);
vreducev2(aReU + 0U,    rawU + 0U,    rawU + 0U,    32U, 1U, 1U, 8U, 0U);
vreducev2(aReU + 1024U, rawU + 2048U, rawU + 2048U, 32U, 1U, 1U, 8U, 0U);
vreducev2(aReU + 2112U, rawU + 4096U, rawU + 4096U, 32U, 1U, 1U, 8U, 0U);
vreducev2(aReU + 3136U, rawU + 6144U, rawU + 6144U, 32U, 1U, 1U, 8U, 0U);
vreducev2(aImU + 0U,    rawU + 0U,    rawU + 0U,    32U, 1U, 2U, 8U, 0U);
vreducev2(aImU + 1024U, rawU + 2048U, rawU + 2048U, 32U, 1U, 2U, 8U, 0U);
vreducev2(aImU + 2112U, rawU + 4096U, rawU + 4096U, 32U, 1U, 2U, 8U, 0U);
vreducev2(aImU + 3136U, rawU + 6144U, rawU + 6144U, 32U, 1U, 2U, 8U, 0U);
PipeBarrier<PIPE_V>();

// Step 1: Col Radix-4 (16-rep) writing bRe/bIm with +576 ODD skew on cols 512..1023
Radix4Stage1<16U, 1U, 8U>(rawP, aRe + 0U, aRe + 1024U, aRe + 2112U, aRe + 3136U,
aIm + 0U, aIm + 1024U, aIm + 2112U, aIm + 3136U);
PipeBarrier<PIPE_V>();
Radix4Stage2Half<1024U, 8U>(
bRe + 0U * kCS, bRe + 1U * kCS, bRe + 2U * kCS, bRe + 3U * kCS,
bIm + 0U * kCS, bIm + 1U * kCS, bIm + 2U * kCS, bIm + 3U * kCS, rawP);
Radix4Stage2Half<1024U, 8U>(
bRe + 0U * kCS + 576U, bRe + 1U * kCS + 576U, bRe + 2U * kCS + 576U, bRe + 3U * kCS + 576U,
bIm + 0U * kCS + 576U, bIm + 1U * kCS + 576U, bIm + 2U * kCS + 576U, bIm + 3U * kCS + 576U, rawP + 512U);
float cr1 = w1r[r], ci1 = w1i[r];
float cr2 = w2r[r], ci2 = w2i[r];
float cr3 = w3r[r], ci3 = w3i[r];
float nci1 = -ci1, nci2 = -ci2, nci3 = -ci3;
PipeBarrier<PIPE_V>();

__ubuf__ float* aImE = ubPtr + kBufA + 3584U;
// Step 2: Scalar W1024^(p*r) for p=1,2,3 into aRe/aIm preserving +576 ODD skew (p=0 stays in bRe/bIm)
vmuls(aRe + 0U * kCS,        bRe + 1U * kCS,        cr1, 8U, 1U, 1U, 8U, 8U);
vmuls(aRe + 0U * kCS + 576U, bRe + 1U * kCS + 576U, cr1, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 0U * kCS,        bRe + 1U * kCS,        ci1, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 0U * kCS + 576U, bRe + 1U * kCS + 576U, ci1, 8U, 1U, 1U, 8U, 8U);
vmuls(aRe + 1U * kCS,        bRe + 2U * kCS,        cr2, 8U, 1U, 1U, 8U, 8U);
vmuls(aRe + 1U * kCS + 576U, bRe + 2U * kCS + 576U, cr2, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 1U * kCS,        bRe + 2U * kCS,        ci2, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 1U * kCS + 576U, bRe + 2U * kCS + 576U, ci2, 8U, 1U, 1U, 8U, 8U);
vmuls(aRe + 2U * kCS,        bRe + 3U * kCS,        cr3, 8U, 1U, 1U, 8U, 8U);
vmuls(aRe + 2U * kCS + 576U, bRe + 3U * kCS + 576U, cr3, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 2U * kCS,        bRe + 3U * kCS,        ci3, 8U, 1U, 1U, 8U, 8U);
vmuls(aImE + 2U * kCS + 576U, bRe + 3U * kCS + 576U, ci3, 8U, 1U, 1U, 8U, 8U);
PipeBarrier<PIPE_V>();
vaxpy(aRe + 0U * kCS,        bIm + 1U * kCS,        nci1, 8U, 1U, 1U, 8U, 8U);
vaxpy(aRe + 0U * kCS + 576U, bIm + 1U * kCS + 576U, nci1, 8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 0U * kCS,        bIm + 1U * kCS,        cr1,  8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 0U * kCS + 576U, bIm + 1U * kCS + 576U, cr1,  8U, 1U, 1U, 8U, 8U);
vaxpy(aRe + 1U * kCS,        bIm + 2U * kCS,        nci2, 8U, 1U, 1U, 8U, 8U);
vaxpy(aRe + 1U * kCS + 576U, bIm + 2U * kCS + 576U, nci2, 8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 1U * kCS,        bIm + 2U * kCS,        cr2,  8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 1U * kCS + 576U, bIm + 2U * kCS + 576U, cr2,  8U, 1U, 1U, 8U, 8U);
vaxpy(aRe + 2U * kCS,        bIm + 3U * kCS,        nci3, 8U, 1U, 1U, 8U, 8U);
vaxpy(aRe + 2U * kCS + 576U, bIm + 3U * kCS + 576U, nci3, 8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 2U * kCS,        bIm + 3U * kCS,        cr3,  8U, 1U, 1U, 8U, 8U);
vaxpy(aImE + 2U * kCS + 576U, bIm + 3U * kCS + 576U, cr3,  8U, 1U, 1U, 8U, 8U);
PipeBarrier<PIPE_V>();

// Step 3: Row Radix-4 Stage 1 directly in natural order (0 intermediate Vnchw! 0% BG conflict via +576 skew!)
__ubuf__ float* pSr[4] = {bRe, aRe + 0U * kCS, aRe + 1U * kCS, aRe + 2U * kCS};
__ubuf__ float* pSi[4] = {bIm, aImE + 0U * kCS, aImE + 1U * kCS, aImE + 2U * kCS};
#pragma unroll
for (uint32_t p = 0U; p < 4U; ++p) {
__ubuf__ float* sr = pSr[p];
__ubuf__ float* si = pSi[p];
const uint32_t po = p * 256U;
vadd(rawP + 0U    + po, sr + 0U,   sr + 576U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(rawP + 1024U + po, sr + 0U,   sr + 576U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(rawP + 2112U + po, sr + 256U, sr + 832U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(rawP + 3136U + po, sr + 256U, sr + 832U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(rawP + 4224U + po, si + 0U,   si + 576U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(rawP + 5248U + po, si + 0U,   si + 576U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(rawP + 6336U + po, si + 256U, si + 832U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(rawP + 7360U + po, si + 256U, si + 832U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
}
PipeBarrier<PIPE_V>();

// Row Radix-4 Stage 2:
// - ks=0 writes directly to bRe/bIm + p*kQB (eliminating all 8 vcopy!)
// - ks=1,2,3 writes 16-rep contiguous into aRe[0..3071] and aIm2=aRe[3072..6143] (Slice 1, ALL EVEN!)
__ubuf__ float* t0r = rawP + 0U;    __ubuf__ float* t1r = rawP + 1024U;
__ubuf__ float* t2r = rawP + 2112U; __ubuf__ float* t3r = rawP + 3136U;
__ubuf__ float* t0i = rawP + 4224U; __ubuf__ float* t1i = rawP + 5248U;
__ubuf__ float* t2i = rawP + 6336U; __ubuf__ float* t3i = rawP + 7360U;
#pragma unroll
for (uint32_t p = 0U; p < 4U; ++p) {
vadd(bRe + p * kQB, t0r + p * 256U, t2r + p * 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(bIm + p * kQB, t0i + p * 256U, t2i + p * 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
}
__ubuf__ float* aIm2 = aRe + 3072U;
vadd(aRe  + 0U,    t1r, t3i, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(aRe  + 1024U, t0r, t2r, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(aRe  + 2048U, t1r, t3i, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(aIm2 + 0U,    t1i, t3r, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(aIm2 + 1024U, t0i, t2i, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(aIm2 + 2048U, t1i, t3r, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
PipeBarrier<PIPE_V>();

// Step 4: Slice-isolated 0% BG-conflict W1024 twiddle (Slice 1 EVEN * Slice 2 ODD -> Slice 0/1/2)
__ubuf__ float* wr[3] = {w1r, w2r, w3r};
__ubuf__ float* wi[3] = {w1i, w2i, w3i};
#pragma unroll
for (uint32_t kIdx = 0U; kIdx < 3U; ++kIdx) {
__ubuf__ float* kr = aRe  + kIdx * 1024U;
__ubuf__ float* ki = aIm2 + kIdx * 1024U;
__ubuf__ float* imDst = bIm + (kIdx + 1U) * kKS;
__ubuf__ float* wiTmp = aRe + 6144U + kIdx * kKS;
const uint32_t off = kIdx * 1024U;
#pragma unroll
for (uint32_t p = 0U; p < 4U; ++p) {
vmul(rawP  + 0U    + off + p * 256U, kr + p * 256U, wr[kIdx], 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(rawP  + 3136U + off + p * 256U, ki + p * 256U, wi[kIdx], 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(wiTmp + p * 256U,               kr + p * 256U, wi[kIdx], 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(imDst + p * kQB,                ki + p * 256U, wr[kIdx], 4U, 1U, 1U, 1U, 8U, 8U, 8U);
}
}
PipeBarrier<PIPE_V>();
#pragma unroll
for (uint32_t kIdx = 0U; kIdx < 3U; ++kIdx) {
__ubuf__ float* reDst = bRe + (kIdx + 1U) * kKS;
__ubuf__ float* imDst = bIm + (kIdx + 1U) * kKS;
__ubuf__ float* wiTmp = aRe + 6144U + kIdx * kKS;
const uint32_t off = kIdx * 1024U;
#pragma unroll
for (uint32_t p = 0U; p < 4U; ++p) {
vsub(reDst + p * kQB, rawP + 0U + off + p * 256U, rawP + 3136U + off + p * 256U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(imDst + p * kQB, wiTmp + p * 256U,           imDst + p * kQB,               4U, 1U, 1U, 1U, 8U, 8U, 8U);
}
}
PipeBarrier<PIPE_V>();

// Step 5: Layer 3 4 x Vnchw(16) from kBufB -> kBufA (va[0..3] -> va[4..7])
VnchwFromUb<false>(va + 4U * 8U, va + 0U * 8U, 16U, 16U, 1U);
VnchwFromUb<true> (va + 5U * 8U, va + 1U * 8U, 16U, 16U, 1U);
VnchwFromUb<false>(va + 6U * 8U, va + 2U * 8U, 16U, 16U, 1U);
VnchwFromUb<true> (va + 7U * 8U, va + 3U * 8U, 16U, 16U, 1U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void PackPlanarRowTile1024(__ubuf__ float* va, uint32_t cur)
{
__ubuf__ float* d = va + (10U + cur * 2U) * 8U;
VnchwFromUb<false>(d + 0U, va + 8U * 8U, 32U, 8U, 16U);
VnchwFromUb<true> (d + 8U, va + 9U * 8U, 32U, 8U, 16U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void UnpackPlanarColTile(__ubuf__ float* ubPtr, uint32_t rawOff)
{
__ubuf__ uint32_t* ioU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + rawOff);
__ubuf__ uint32_t* reAU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA);
__ubuf__ uint32_t* imAU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff);
vcopy(reAU,             ioU + 0U,    32U, 1U, 2U, 8U, 16U);
vcopy(imAU,             ioU + 8U,    32U, 1U, 2U, 8U, 16U);
vcopy(reAU + kSt1HiOff, ioU + 4096U, 32U, 1U, 2U, 8U, 16U);
vcopy(imAU + kSt1HiOff, ioU + 4104U, 32U, 1U, 2U, 8U, 16U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void IntColTile1024(__ubuf__ float* va, uint32_t cur)
{
VnchwFromUb<false>(va + 16U * 8U, va + 14U * 8U, 32U, 32U, 16U);
VnchwFromUb<true> (va + 17U * 8U, va + 15U * 8U, 32U, 32U, 16U);
PipeBarrier<PIPE_V>();
__ubuf__ float* dB = va + (20U + cur * 2U) * 8U;
VnchwFromUb<false>(dB + 0U, va + 18U * 8U, 32U, 32U, 32U);
VnchwFromUb<true> (dB + 8U, va + 19U * 8U, 32U, 32U, 32U);
PipeBarrier<PIPE_V>();
}

public:
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
const uint32_t blocks = static_cast<uint32_t>(GetBlockNum());
GlobalTensor<float> xGm, yGm, metaGm;
xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw) + kFourierMetadataOffsetWords);
LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
__ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
__ubuf__ float* vaPtr = ubPtr + kVaTable;
DataCopy(ub[kBufA], metaGm[(block & 7U) * 1920U], kH4MetadataWords);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
const uint32_t basePerCore = 256U / blocks;
const uint32_t rem = 256U % blocks;
const uint32_t tStart = block * basePerCore + (block < rem ? block : rem);
const uint32_t nTasks = basePerCore + (block < rem ? 1U : 0U);
if (nTasks > 0U) {
const uint64_t r0 = static_cast<uint64_t>(tStart);
#pragma unroll
for (uint32_t q = 0U; q < 4U; ++q) {
DataCopy(ub[kIo0 + q * 2048U], xGm[(r0 + q * 256ULL) * 2048ULL], 2048U);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
ICachePreLoad(6);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(vaPtr),
reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kH4VaOffset),
3U, 1U, 1U, 8U, 8U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kW1024W1),
reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kH4W1024Offset),
8U, 1U, 1U, 8U, 8U);
Brcb(ub[kW256Re], ub[kBufA],                          56U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW256Im], ub[kBufA + 448U],                   56U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ReO], ub[kBufA + kH4W256SeedWords],       7U,  BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ImO], ub[kBufA + kH4W256SeedWords + 56U], 7U,  BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ReE], ub[kBufA + kH4W256SeedWords],       7U,  BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ImE], ub[kBufA + kH4W256SeedWords + 56U], 7U,  BrcbRepeatParams{1U, 8U});
PipeBarrier<PIPE_V>();
set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
__ubuf__ float* w1r = ubPtr + kW1024W1;
__ubuf__ float* w1i = ubPtr + kW1024W1 + 256U;
__ubuf__ float* w2r = ubPtr + kW1024W2;
__ubuf__ float* w2i = ubPtr + kW1024W2 + 256U;
__ubuf__ float* w3r = ubPtr + kW1024W3;
__ubuf__ float* w3i = ubPtr + kW1024W3 + 256U;
vmul(ubPtr + kBufB,        w1r, w1r, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(ubPtr + kBufB + 320U, w1i, w1i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(ubPtr + kBufB + 640U, w1r, w1i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
PipeBarrier<PIPE_V>();
vsub(w2r, ubPtr + kBufB, ubPtr + kBufB + 320U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(w2i, ubPtr + kBufB + 640U, ubPtr + kBufB + 640U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
PipeBarrier<PIPE_V>();
vmul(ubPtr + kBufB,         w2r, w1r, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(ubPtr + kBufB + 320U,  w2i, w1i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(ubPtr + kBufB + 640U,  w2r, w1i, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(ubPtr + kBufB + 960U,  w2i, w1r, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
PipeBarrier<PIPE_V>();
vsub(w3r, ubPtr + kBufB, ubPtr + kBufB + 320U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(w3i, ubPtr + kBufB + 640U, ubPtr + kBufB + 960U, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
SetFlag<HardEvent::V_S>(EVENT_ID2);
WaitFlag<HardEvent::V_S>(EVENT_ID2);
PipeBarrier<PIPE_V>();
for (uint32_t t = 0U; t < nTasks; ++t) {
const uint32_t cur = t & 1U;
const uint32_t curOff = cur ? kIo1 : kIo0;
const uint32_t nxtOff = cur ? kIo0 : kIo1;
const uint32_t r = tStart + t;
if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
if (t + 1U < nTasks) {
if (t >= 1U) {
if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
}
const uint64_t nr = static_cast<uint64_t>(r + 1U);
#pragma unroll
for (uint32_t q = 0U; q < 4U; ++q) {
DataCopy(ub[nxtOff + q * 2048U], xGm[(nr + q * 256ULL) * 2048ULL], 2048U);
}
if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
}
PrepareRow1024Tile(ubPtr, vaPtr, curOff, r);
Fft256Batch16PartA(ubPtr, curOff);
Fft256Batch16PartB(ubPtr, curOff);
PackPlanarRowTile1024(vaPtr, cur);
if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
const uint64_t yOff = static_cast<uint64_t>(4U * r) * 2048ULL;
DataCopy(yGm[yOff], ub[curOff], DataCopyParams{2U, 256U, 2U, 0U});
DataCopy(yGm[yOff + 4096ULL], ub[curOff + 4176U], DataCopyParams{2U, 256U, 2U, 0U});
if (t + 2U < nTasks) {
if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
}
}
CrossCoreSetFlag<0U, PIPE_MTE3>(8U);
CrossCoreWaitFlag(8U);
const DataCopyParams colRead{256U, 4U, 1020U, 0U};
const DataCopyParams colWrite{256U, 4U, 0U, 1020U};
const uint32_t b2 = blocks - 1U - block;
const uint32_t tStart2 = b2 * basePerCore + (b2 < rem ? b2 : rem);
const uint32_t nTasks2 = basePerCore + (b2 < rem ? 1U : 0U);
const uint64_t colBase = static_cast<uint64_t>(tStart2 >> 6U) * 2048ULL + static_cast<uint64_t>(tStart2 & 63U) * 32ULL;
if (nTasks2 > 0U) {
DataCopy(ub[kIo0], yGm[colBase], colRead);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
for (uint32_t t = 0U; t < nTasks2; ++t) {
const uint32_t cur = t & 1U;
const uint32_t curOff = cur ? kIo1 : kIo0;
const uint32_t nxtOff = cur ? kIo0 : kIo1;
const uint32_t tileId = tStart2 + t;
const uint64_t gmOff = (blocks == 32U)
    ? (colBase + static_cast<uint64_t>(t) * 32ULL)
    : (static_cast<uint64_t>(tileId >> 6U) * 2048ULL + static_cast<uint64_t>(tileId & 63U) * 32ULL);
if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
UnpackPlanarColTile(ubPtr, curOff);
Fft256Batch16PartA(ubPtr, curOff);
if (t + 1U < nTasks2) {
if (t >= 1U) {
if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
}
const uint32_t nt = tileId + 1U;
const uint64_t nxtGm = (blocks == 32U)
    ? (gmOff + 32ULL)
    : (static_cast<uint64_t>(nt >> 6U) * 2048ULL + static_cast<uint64_t>(nt & 63U) * 32ULL);
DataCopy(ub[nxtOff], yGm[nxtGm], colRead);
if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
}
Fft256Batch16PartB(ubPtr, curOff);
IntColTile1024(vaPtr, cur);
if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
DataCopy(yGm[gmOff], ub[curOff], colWrite);
if (t + 2U < nTasks2) {
if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
}
}
ResetMask();
}
};
static __aicore__ __attribute__((noinline)) void RunH4_1x1024x1024(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
KernelFourierH4_1x1024x1024 op;
op.Process(x, y, raw);
}

class KernelFourierH5_4x512x512 {
static constexpr uint32_t kIo0       = 0U;      // 8512 floats (EVEN)
static constexpr uint32_t kIo1       = 8576U;   // 8512 floats (EVEN)
static constexpr uint32_t kBufA      = 17152U;  // 10304 floats (EVEN)
static constexpr uint32_t kW256Re    = 27456U;  // 3584 floats (ODD)
static constexpr uint32_t kW256Im    = 31040U;  // 3584 floats (ODD)
static constexpr uint32_t kW32ReO    = 34624U;  // 448 floats (ODD)
static constexpr uint32_t kW32ReE    = 35072U;  // 448 floats (EVEN)
static constexpr uint32_t kW32ImO    = 35520U;  // 448 floats (ODD)
static constexpr uint32_t kW32ImE    = 35968U;  // 448 floats (EVEN)
static constexpr uint32_t kBufB      = 36480U;  // 8576 floats (EVEN)
static constexpr uint32_t kW512Seed  = 45056U;  // 512 floats (EVEN)
static constexpr uint32_t kVaTable   = 45568U;  // 256 floats (EVEN; 20 VA descs = 160 words)
static constexpr uint32_t kW512Cr    = 45888U;  // 2048 floats (ODD: 717*64; persistent W512 cos!)
static constexpr uint32_t kUbWords   = 47936U;  // 187.25 KiB <= 192 KiB
static_assert(kUbWords * sizeof(float) <= 192U * 1024U, "H5 8x8x4 UB exceeds 192 KiB");

static constexpr uint32_t kBufBImOff    = 4224U;
static constexpr uint32_t kBufBImOutOff = 4160U;
static constexpr uint32_t kP1BImOff     = 4288U; // +67*64 (ODD, +8 banks vs kBufB!)
static constexpr uint32_t kSt1HiOff     = 2112U;
static constexpr uint32_t kSt1ImOff     = 4288U;
static constexpr uint32_t kSlotImOff    = 4160U;
static constexpr uint32_t kSt2Q0Str     = 576U;
static constexpr uint32_t kSt2ImOff     = 4672U;
static constexpr uint32_t kSt3Q1Str     = 640U;
static constexpr uint32_t kSt3ImOff     = 5184U;

template<bool HI_VA>
__aicore__ __attribute__((always_inline)) static void VnchwFromUb(__ubuf__ float* d, __ubuf__ float* s, uint8_t r, uint16_t dRS, uint16_t sRS) {
SharedVnchwFromUb<HI_VA>(d, s, r, dRS, sRS);
}
__aicore__ inline static void Fft256Batch16PartA(__ubuf__ float* ubPtr, uint32_t scOff) {
SharedFft256Step1W256<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW256Re, ubPtr + kW256Im, 1.0f);
}
__aicore__ inline static void Fft256Batch16PartB(__ubuf__ float* ubPtr, uint32_t scOff) {
SharedFft256Step2<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff);
SharedFft256Step3<false>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
}
__aicore__ inline void PrepareRow512Tile(
LocalTensor<float>& ub, __ubuf__ float* ubPtr, __ubuf__ float* va, uint32_t rawOff, uint32_t r0)
{
__ubuf__ float* raw    = ubPtr + rawOff;
__ubuf__ float* aReLo  = ubPtr + kBufA;
__ubuf__ float* aReHi  = ubPtr + kBufA + kSt1HiOff;
__ubuf__ float* aImLo  = ubPtr + kBufA + kSt1ImOff;
__ubuf__ float* aImHi  = ubPtr + kBufA + kSt1ImOff + kSt1HiOff;
__ubuf__ float* bRe    = ubPtr + kBufB;
__ubuf__ float* bIm    = ubPtr + kBufB + kP1BImOff;
__ubuf__ float* w512Ub = ubPtr + kW512Seed;

// Scalar pre-write of 16 floats into kBufA tail [8512..8527]
__ubuf__ float* wColSeedR = ubPtr + kBufA + 8512U;
__ubuf__ float* wColSeedI = ubPtr + kBufA + 8520U;
__ubuf__ float* wColRE    = ubPtr + kBufA + 8576U; // EVEN
__ubuf__ float* wColRO    = ubPtr + kBufA + 8640U; // ODD
__ubuf__ float* wColIE    = ubPtr + kBufA + 8704U; // EVEN
__ubuf__ float* wColIO    = ubPtr + kBufA + 8768U; // ODD
wColSeedR[0] = 1.0f; wColSeedR[1] = w512Ub[r0 + 0U];
wColSeedR[2] = 1.0f; wColSeedR[3] = w512Ub[r0 + 1U];
wColSeedR[4] = 1.0f; wColSeedR[5] = w512Ub[r0 + 2U];
wColSeedR[6] = 1.0f; wColSeedR[7] = w512Ub[r0 + 3U];
wColSeedI[0] = 0.0f; wColSeedI[1] = w512Ub[256U + r0 + 0U];
wColSeedI[2] = 0.0f; wColSeedI[3] = w512Ub[256U + r0 + 1U];
wColSeedI[4] = 0.0f; wColSeedI[5] = w512Ub[256U + r0 + 2U];
wColSeedI[6] = 0.0f; wColSeedI[7] = w512Ub[256U + r0 + 3U];
SetFlag<HardEvent::S_V>(EVENT_ID3);

// 1. Col Radix-2 DIF split into bRe/bIm (16 distinct UB banks for DeintTranspose512!)
#pragma unroll
for (uint32_t m = 0U; m < 4U; ++m) {
vadd(bRe + m * 1040U,        raw + m * 1040U,        raw + (m + 4U) * 1040U,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(bRe + m * 1040U + 520U, raw + m * 1040U + 512U, raw + (m + 4U) * 1040U + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(bIm + m * 1040U,        raw + m * 1040U,        raw + (m + 4U) * 1040U,        8U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(bIm + m * 1040U + 520U, raw + m * 1040U + 512U, raw + (m + 4U) * 1040U + 512U, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
}
PipeBarrier<PIPE_V>();

// 2. Host-VA DeintTranspose512 + W512Ci Brcb (W512Cr is persistent in UB!) + dual-parity wCol
VnchwFromUb<false>(va + 2U * 8U, va + 0U * 8U, 32U, 4U, 1U);
VnchwFromUb<true> (va + 3U * 8U, va + 1U * 8U, 32U, 4U, 1U);
Brcb(ub[rawOff + 64U], ub[kW512Seed + 256U], 32U, BrcbRepeatParams{1U, 8U}); // ODD
WaitFlag<HardEvent::S_V>(EVENT_ID3);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wColRE), reinterpret_cast<__ubuf__ uint32_t*>(wColSeedR), 1U, 1U, 0U, 8U, 0U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wColRO), reinterpret_cast<__ubuf__ uint32_t*>(wColSeedR), 1U, 1U, 0U, 8U, 0U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wColIE), reinterpret_cast<__ubuf__ uint32_t*>(wColSeedI), 1U, 1U, 0U, 8U, 0U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wColIO), reinterpret_cast<__ubuf__ uint32_t*>(wColSeedI), 1U, 1U, 0U, 8U, 0U);
PipeBarrier<PIPE_V>();

// 3. Row Radix-2 DIF + W_512^c (bRe EVEN, bImE EVEN for vmul vs ODD w512Cr/Ci; write final Im to bIm ODD!)
__ubuf__ float* w512Cr = ubPtr + kW512Cr; // ODD
__ubuf__ float* w512Ci = raw + 64U;       // ODD
__ubuf__ float* diffIm = raw + 2176U; // EVEN (non-overlapping with w512Ci [64..2111] & bIm!)
vadd(bRe,         aReLo, aReHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
vadd(bIm,         aImLo, aImHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U); // ODD!
vsub(bRe + 2048U, aReLo, aReHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
vsub(diffIm,      aImLo, aImHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U); // EVEN!
PipeBarrier<PIPE_V>();
vmul(aReLo, bRe + 2048U, w512Cr, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(aReHi, diffIm,      w512Ci, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(aImLo, bRe + 2048U, w512Ci, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
vmul(aImHi, diffIm,      w512Cr, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
PipeBarrier<PIPE_V>();
vsub(bRe + 2048U, aReLo, aReHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U); // EVEN
vadd(bIm + 2048U, aImLo, aImHi, 32U, 1U, 1U, 1U, 8U, 8U, 8U); // ODD!
PipeBarrier<PIPE_V>();

// 4. Column twiddle W_512^{r0+m}: 100% ZERO bankgroup conflict! (bRe EVEN, bIm ODD)
vmul(raw + 0U,    bRe, wColRO, 64U, 1U, 1U, 1U, 8U, 8U, 0U); // EVEN * ODD -> EVEN
vmul(raw + 4160U, bIm, wColIE, 64U, 1U, 1U, 1U, 8U, 8U, 0U); // ODD  * EVEN -> ODD
PipeBarrier<PIPE_V>();
vsub(aReLo + 0U, raw + 0U,    raw + 4160U + 0U,    16U, 2U, 1U, 1U, 16U, 8U, 8U);
vsub(aReLo + 8U, raw + 2048U, raw + 4160U + 2048U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
vsub(aReHi + 0U, raw + 1024U, raw + 4160U + 1024U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
vsub(aReHi + 8U, raw + 3072U, raw + 4160U + 3072U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
vmul(bRe, bRe, wColIO, 64U, 1U, 1U, 1U, 8U, 8U, 0U); // EVEN * ODD -> EVEN
vmul(bIm, bIm, wColRE, 64U, 1U, 1U, 1U, 8U, 8U, 0U); // ODD  * EVEN -> ODD
PipeBarrier<PIPE_V>();
vadd(aImLo + 0U, bRe + 0U,    bIm + 0U,    16U, 2U, 1U, 1U, 16U, 8U, 8U); // EVEN + ODD!
vadd(aImLo + 8U, bRe + 2048U, bIm + 2048U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
vadd(aImHi + 0U, bRe + 1024U, bIm + 1024U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
vadd(aImHi + 8U, bRe + 3072U, bIm + 3072U, 16U, 2U, 1U, 1U, 16U, 8U, 8U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void PackPlanarRowTile512(__ubuf__ float* va, uint32_t cur)
{
__ubuf__ float* d = va + (8U + 4U * cur) * 8U;
VnchwFromUb<false>(d +  0U, va + 4U * 8U, 16U, 8U, 32U);
VnchwFromUb<true> (d +  8U, va + 5U * 8U, 16U, 8U, 32U);
VnchwFromUb<false>(d + 16U, va + 6U * 8U, 16U, 8U, 32U);
VnchwFromUb<true> (d + 24U, va + 7U * 8U, 16U, 8U, 32U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void UnpackPlanarColTile(__ubuf__ float* ubPtr, uint32_t rawOff)
{
__ubuf__ uint32_t* ioU  = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + rawOff);
__ubuf__ uint32_t* dReLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA);
__ubuf__ uint32_t* dReHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1HiOff);
__ubuf__ uint32_t* dImLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff);
__ubuf__ uint32_t* dImHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff + kSt1HiOff);
vcopy(dReLo + 0U, ioU + 0U,    16U, 2U, 4U, 16U, 32U);
vcopy(dReLo + 8U, ioU + 8U,    16U, 2U, 4U, 16U, 32U);
vcopy(dReHi + 0U, ioU + 4096U, 16U, 2U, 4U, 16U, 32U);
vcopy(dReHi + 8U, ioU + 4104U, 16U, 2U, 4U, 16U, 32U);
vcopy(dImLo + 0U, ioU + 16U,   16U, 2U, 4U, 16U, 32U);
vcopy(dImLo + 8U, ioU + 24U,   16U, 2U, 4U, 16U, 32U);
vcopy(dImHi + 0U, ioU + 4112U, 16U, 2U, 4U, 16U, 32U);
vcopy(dImHi + 8U, ioU + 4120U, 16U, 2U, 4U, 16U, 32U);
PipeBarrier<PIPE_V>();
}

__aicore__ inline void IntColTile512(__ubuf__ float* va, uint32_t cur)
{
VnchwFromUb<false>(va + 17U * 8U, va + 16U * 8U, 64U, 16U, 8U);
PipeBarrier<PIPE_V>();
VnchwFromUb<true>(va + (18U + cur) * 8U, va + 17U * 8U, 64U, 16U, 16U);
PipeBarrier<PIPE_V>();
}

public:
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
const uint32_t block  = static_cast<uint32_t>(GetBlockIdx());
const uint32_t blocks = static_cast<uint32_t>(GetBlockNum());
const bool is32 = (blocks == 32U);
const uint32_t basePerCore = is32 ? 8U : (256U / blocks);
const uint32_t rem         = is32 ? 0U : (256U % blocks);
const uint32_t tStart = is32 ? (block * 4U) : (block * basePerCore + (block < rem ? block : rem));
const uint32_t nTasks = is32 ? 8U : (basePerCore + (block < rem ? 1U : 0U));

GlobalTensor<float> xGm, yGm, metaGm;
xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw) + kFourierMetadataOffsetWords);

LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
__ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
__ubuf__ float* vaPtr = ubPtr + kVaTable;

DataCopy(ub[kBufA], metaGm[(block & 7U) * 1920U], kH5MetadataWords);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

const DataCopyParams p1ReadHalf{4U, 128U, 0U, 2U};
const DataCopyParams p1Write{8U, 128U, 2U, 0U};

if (nTasks > 0U) {
const uint32_t b0 = tStart >> 6U;
const uint32_t r0 = (tStart & 63U) * 4U;
const uint64_t offTop = static_cast<uint64_t>(b0) * 524288ULL + static_cast<uint64_t>(r0) * 1024ULL;
DataCopy(ub[kIo0],              xGm[offTop],             p1ReadHalf);
DataCopy(ub[kIo0 + 4U * 1040U], xGm[offTop + 262144ULL], p1ReadHalf);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
ICachePreLoad(6);

WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
__ubuf__ uint32_t* metaU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kW512Seed), metaU + kH5W512SeedOffset, 8U, 1U, 1U, 8U, 8U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(vaPtr),             metaU + kH5VaOffset,       3U, 1U, 1U, 8U, 8U);
Brcb(ub[kW512Cr], ub[kBufA + kH5W512SeedOffset], 32U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW256Re], ub[kBufA],                                      56U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW256Im], ub[kBufA + kH5W256SeedHalfWords],               56U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ReO], ub[kBufA + kH5W32SeedOffset],                   7U,  BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ReE], ub[kBufA + kH5W32SeedOffset],                   7U,  BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ImO], ub[kBufA + kH5W32SeedOffset + kH5W32SeedHalfWords], 7U, BrcbRepeatParams{1U, 8U});
Brcb(ub[kW32ImE], ub[kBufA + kH5W32SeedOffset + kH5W32SeedHalfWords], 7U, BrcbRepeatParams{1U, 8U});
SetFlag<HardEvent::V_S>(EVENT_ID2);
WaitFlag<HardEvent::V_S>(EVENT_ID2);
PipeBarrier<PIPE_V>();
set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);

const DataCopyParams colRead {256U, 4U, 252U, 0U};
const DataCopyParams colWrite{256U, 4U, 0U, 252U};

for (uint32_t t = 0U; t < nTasks; ++t) {
const uint32_t cur = t & 1U;
const uint32_t curOff = cur ? kIo1 : kIo0;
const uint32_t nxtOff = cur ? kIo0 : kIo1;
const uint32_t tileId = is32 ? (((t & 4U) << 5U) + block * 4U + (t & 3U)) : (tStart + t);
const uint32_t b = tileId >> 6U;
const uint32_t r0 = (tileId & 63U) * 4U;
const uint64_t yOff = static_cast<uint64_t>(b) * 524288ULL + static_cast<uint64_t>(2U * r0) * 1024ULL;
if (cur == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
if (t + 1U < nTasks) {
if (t >= 1U) {
if (cur == 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
else { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
}
const uint32_t nt = is32 ? ((((t + 1U) & 4U) << 5U) + block * 4U + ((t + 1U) & 3U)) : (tileId + 1U);
const uint64_t nTop = static_cast<uint64_t>(nt >> 6U) * 524288ULL + static_cast<uint64_t>((nt & 63U) * 4U) * 1024ULL;
DataCopy(ub[nxtOff], xGm[nTop], p1ReadHalf);
DataCopy(ub[nxtOff + 4U * 1040U], xGm[nTop + 262144ULL], p1ReadHalf);
if (cur == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
}
PrepareRow512Tile(ub, ubPtr, vaPtr, curOff, r0);
Fft256Batch16PartA(ubPtr, curOff);
Fft256Batch16PartB(ubPtr, curOff);
PackPlanarRowTile512(vaPtr, cur);
if (cur == 0U) { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
else { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
DataCopy(yGm[yOff], ub[curOff], p1Write);
if (is32) {
if (t == 3U) { CrossCoreSetFlag<0U, PIPE_MTE3>(9U); }
if (t == 7U) { CrossCoreSetFlag<0U, PIPE_MTE3>(8U); }
if (cur == 0U) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
else { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
} else if (t + 2U < nTasks) {
if (cur == 0U) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
else { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
}
}
const uint32_t b2 = block;
const uint32_t tStart2 = is32 ? (b2 * 4U) : (b2 * basePerCore + (b2 < rem ? b2 : rem));
const uint32_t nTasks2 = is32 ? 8U : (basePerCore + (b2 < rem ? 1U : 0U));
if (is32) {
CrossCoreWaitFlag(9U);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
} else {
CrossCoreSetFlag<0U, PIPE_MTE3>(8U);
CrossCoreWaitFlag(8U);
}
if (nTasks2 > 0U) {
const uint64_t off0 = static_cast<uint64_t>(tStart2 >> 6U) * 524288ULL +
static_cast<uint64_t>((tStart2 >> 5U) & 1U) * 1024ULL + static_cast<uint64_t>(tStart2 & 31U) * 32ULL;
DataCopy(ub[kIo0], yGm[off0], colRead);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
for (uint32_t t = 0U; t < nTasks2; ++t) {
const uint32_t cur = t & 1U;
const uint32_t curOff = cur ? kIo1 : kIo0;
const uint32_t nxtOff = cur ? kIo0 : kIo1;
const uint32_t tileId = is32 ? (((t & 4U) << 5U) + b2 * 4U + (t & 3U)) : (tStart2 + t);
const uint64_t gmOff = static_cast<uint64_t>(tileId >> 6U) * 524288ULL +
static_cast<uint64_t>((tileId >> 5U) & 1U) * 1024ULL + static_cast<uint64_t>(tileId & 31U) * 32ULL;
if (cur == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
if (t + 1U < nTasks2 && !(is32 && t == 3U)) {
if (is32 || t >= 1U) {
if (cur == 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
else { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
}
const uint32_t nt = is32 ? ((((t + 1U) & 4U) << 5U) + b2 * 4U + ((t + 1U) & 3U)) : (tileId + 1U);
const uint64_t nxtGmOff = static_cast<uint64_t>(nt >> 6U) * 524288ULL +
static_cast<uint64_t>((nt >> 5U) & 1U) * 1024ULL + static_cast<uint64_t>(nt & 31U) * 32ULL;
DataCopy(ub[nxtOff], yGm[nxtGmOff], colRead);
if (cur == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
}
UnpackPlanarColTile(ubPtr, curOff);
Fft256Batch16PartA(ubPtr, curOff);
if (t + 1U < nTasks2 && (is32 && t == 3U)) {
CrossCoreWaitFlag(8U);
if (cur == 0U) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
else { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
const uint32_t nt = 128U + b2 * 4U;
const uint64_t nxtGmOff = static_cast<uint64_t>(nt >> 6U) * 524288ULL +
static_cast<uint64_t>((nt >> 5U) & 1U) * 1024ULL + static_cast<uint64_t>(nt & 31U) * 32ULL;
DataCopy(ub[nxtOff], yGm[nxtGmOff], colRead);
if (cur == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
}
Fft256Batch16PartB(ubPtr, curOff);
IntColTile512(vaPtr, cur);
if (cur == 0U) { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
else { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
DataCopy(yGm[gmOff], ub[curOff], colWrite);
if (t + 2U < nTasks2) {
if (cur == 0U) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
else { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
}
}
ResetMask();
}
};

static __aicore__ __attribute__((noinline)) void RunH5_4x512x512(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
KernelFourierH5_4x512x512 op;
op.Process(x, y, raw);
}

class KernelFourierH6Split256{
static constexpr uint32_t kRaw0=0U;
static constexpr uint32_t kRaw1=8576U;
static constexpr uint32_t kBufA=17152U;
static constexpr uint32_t kW256Re=27456U;
static constexpr uint32_t kW256Im=31040U;
static constexpr uint32_t kW32ReO=34624U;
static constexpr uint32_t kW32ReE=35072U;
static constexpr uint32_t kW32ImO=35520U;
static constexpr uint32_t kW32ImE=35968U;
static constexpr uint32_t kBufB=36480U;
static constexpr uint32_t kBufBImOff=4224U;
static constexpr uint32_t kBufBImOutOff=4160U;
static constexpr uint32_t kP1BImOff=4224U;
static constexpr uint32_t kSt1HiOff=2112U;
static constexpr uint32_t kSt1ImOff=4288U;
static constexpr uint32_t kSlotImOff=4160U;
static constexpr uint32_t kSt2Q0Str=576U;
static constexpr uint32_t kSt2ImOff=4672U;
static constexpr uint32_t kSt3Q1Str=640U;
static constexpr uint32_t kSt3ImOff=5184U;
static constexpr uint32_t kW1024=45120U;
static constexpr uint32_t kVaTable=46656U;
static constexpr uint32_t kW512=47040U;
static constexpr uint32_t kUbWords=47552U;
static_assert(kUbWords * sizeof(float) <= 192U * 1024U, "H6 Split256 UB exceeds 192 KiB");
template<bool HI_VA>
__aicore__ __attribute__((always_inline)) static void VnchwFromUb(__ubuf__ float* d, __ubuf__ float* s, uint8_t r, uint16_t dRS, uint16_t sRS) {
SharedVnchwFromUb<HI_VA>(d, s, r, dRS, sRS);
}
__aicore__ inline static void Fft256Batch16InvPartA(__ubuf__ float* ubPtr, float k0Scale, uint32_t scOff) {
SharedFft256Step1W256<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW256Re, ubPtr + kW256Im, k0Scale);
}
__aicore__ inline static void Fft256Batch16InvPartB(__ubuf__ float* ubPtr, uint32_t scOff) {
SharedFft256Step2<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff);
SharedFft256Step3<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
}
__aicore__ __attribute__((always_inline)) static void RowRadix4W1024Pair(
__ubuf__ float* out0Re,__ubuf__ float* out0Im,__ubuf__ float* in0Re,__ubuf__ float* in0Im,
__ubuf__ float* out1Re,__ubuf__ float* out1Im,__ubuf__ float* in1Re,__ubuf__ float* in1Im,
__ubuf__ float* sc,__ubuf__ float* w1024,__ubuf__ float* tmp)
{
__ubuf__ float* a0r=sc+0U;__ubuf__ float* a1r=sc+256U;
__ubuf__ float* a2r=sc+576U;__ubuf__ float* a3r=sc+832U;
__ubuf__ float* a0i=sc+1152U;__ubuf__ float* a1i=sc+1408U;
__ubuf__ float* a2i=sc+1728U;__ubuf__ float* a3i=sc+1984U;
__ubuf__ float* b0r=sc+2240U;__ubuf__ float* b1r=sc+2496U;
__ubuf__ float* b2r=sc+2816U;__ubuf__ float* b3r=sc+3072U;
__ubuf__ float* b0i=sc+3392U;__ubuf__ float* b1i=sc+3648U;
__ubuf__ float* b2i=sc+3968U;__ubuf__ float* b3i=sc+4224U;
vadd(a0r,in0Re+0U,in0Re+512U,4U,1U,1U,1U,8U,8U,8U);
vsub(a1r,in0Re+0U,in0Re+512U,4U,1U,1U,1U,8U,8U,8U);
vadd(a2r,in0Re+256U,in0Re+768U,4U,1U,1U,1U,8U,8U,8U);
vsub(a3r,in0Re+256U,in0Re+768U,4U,1U,1U,1U,8U,8U,8U);
vadd(a0i,in0Im+0U,in0Im+512U,4U,1U,1U,1U,8U,8U,8U);
vsub(a1i,in0Im+0U,in0Im+512U,4U,1U,1U,1U,8U,8U,8U);
vadd(a2i,in0Im+256U,in0Im+768U,4U,1U,1U,1U,8U,8U,8U);
vsub(a3i,in0Im+256U,in0Im+768U,4U,1U,1U,1U,8U,8U,8U);
vadd(b0r,in1Re+0U,in1Re+576U,4U,1U,1U,1U,8U,8U,8U);
vsub(b1r,in1Re+0U,in1Re+576U,4U,1U,1U,1U,8U,8U,8U);
vadd(b2r,in1Re+256U,in1Re+832U,4U,1U,1U,1U,8U,8U,8U);
vsub(b3r,in1Re+256U,in1Re+832U,4U,1U,1U,1U,8U,8U,8U);
vadd(b0i,in1Im+0U,in1Im+576U,4U,1U,1U,1U,8U,8U,8U);
vsub(b1i,in1Im+0U,in1Im+576U,4U,1U,1U,1U,8U,8U,8U);
vadd(b2i,in1Im+256U,in1Im+832U,4U,1U,1U,1U,8U,8U,8U);
vsub(b3i,in1Im+256U,in1Im+832U,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
__ubuf__ float* t01r=tmp+0U;__ubuf__ float* t01i=tmp+256U;
__ubuf__ float* t02r=tmp+512U;__ubuf__ float* t02i=tmp+768U;
__ubuf__ float* t03r=tmp+1024U;__ubuf__ float* t03i=tmp+1280U;
__ubuf__ float* t11r=tmp+1536U;__ubuf__ float* t11i=tmp+1792U;
__ubuf__ float* t12r=tmp+2048U;__ubuf__ float* t12i=tmp+2304U;
__ubuf__ float* t13r=tmp+2560U;__ubuf__ float* t13i=tmp+2816U;
vadd(out0Re+0U,a0r,a2r,4U,1U,1U,1U,8U,8U,8U);
vadd(out0Im+0U,a0i,a2i,4U,1U,1U,1U,8U,8U,8U);
vsub(t01r,a1r,a3i,4U,1U,1U,1U,8U,8U,8U);
vadd(t01i,a1i,a3r,4U,1U,1U,1U,8U,8U,8U);
vsub(t02r,a0r,a2r,4U,1U,1U,1U,8U,8U,8U);
vsub(t02i,a0i,a2i,4U,1U,1U,1U,8U,8U,8U);
vadd(t03r,a1r,a3i,4U,1U,1U,1U,8U,8U,8U);
vsub(t03i,a1i,a3r,4U,1U,1U,1U,8U,8U,8U);
vadd(out1Re+0U,b0r,b2r,4U,1U,1U,1U,8U,8U,8U);
vadd(out1Im+0U,b0i,b2i,4U,1U,1U,1U,8U,8U,8U);
vsub(t11r,b1r,b3i,4U,1U,1U,1U,8U,8U,8U);
vadd(t11i,b1i,b3r,4U,1U,1U,1U,8U,8U,8U);
vsub(t12r,b0r,b2r,4U,1U,1U,1U,8U,8U,8U);
vsub(t12i,b0i,b2i,4U,1U,1U,1U,8U,8U,8U);
vadd(t13r,b1r,b3i,4U,1U,1U,1U,8U,8U,8U);
vsub(t13i,b1i,b3r,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
__ubuf__ float* cr1=w1024+0U;__ubuf__ float* ci1=w1024+256U;
__ubuf__ float* cr2=w1024+512U;__ubuf__ float* ci2=w1024+768U;
__ubuf__ float* cr3=w1024+1024U;__ubuf__ float* ci3=w1024+1280U;
vmul(sc+0U,t01r,cr1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+320U,t01i,ci1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+576U,t01r,ci1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+896U,t01i,cr1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+1152U,t03r,cr3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+1472U,t03i,ci3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+1728U,t03r,ci3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+2048U,t03i,cr3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+2304U,t11r,cr1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+2624U,t11i,ci1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+2880U,t11r,ci1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+3200U,t11i,cr1,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+3456U,t13r,cr3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+3776U,t13i,ci3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+4032U,t13r,ci3,4U,1U,1U,1U,8U,8U,8U);
vmul(sc+4352U,t13i,cr3,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Re+0U,t02r,cr2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Re+320U,t02i,ci2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Re+576U,t02r,ci2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Re+832U,t02i,cr2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Im+0U,t12r,cr2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Im+320U,t12i,ci2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Im+576U,t12r,ci2,4U,1U,1U,1U,8U,8U,8U);
vmul(in1Im+832U,t12i,cr2,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
vsub(out0Re+264U,sc+0U,sc+320U,4U,1U,1U,1U,8U,8U,8U);
vadd(out0Im+264U,sc+576U,sc+896U,4U,1U,1U,1U,8U,8U,8U);
vsub(out0Re+528U,in1Re+0U,in1Re+320U,4U,1U,1U,1U,8U,8U,8U);
vadd(out0Im+528U,in1Re+576U,in1Re+832U,4U,1U,1U,1U,8U,8U,8U);
vsub(out0Re+792U,sc+1152U,sc+1472U,4U,1U,1U,1U,8U,8U,8U);
vadd(out0Im+792U,sc+1728U,sc+2048U,4U,1U,1U,1U,8U,8U,8U);
vsub(out1Re+264U,sc+2304U,sc+2624U,4U,1U,1U,1U,8U,8U,8U);
vadd(out1Im+264U,sc+2880U,sc+3200U,4U,1U,1U,1U,8U,8U,8U);
vsub(out1Re+528U,in1Im+0U,in1Im+320U,4U,1U,1U,1U,8U,8U,8U);
vadd(out1Im+528U,in1Im+576U,in1Im+832U,4U,1U,1U,1U,8U,8U,8U);
vsub(out1Re+792U,sc+3456U,sc+3776U,4U,1U,1U,1U,8U,8U,8U);
vadd(out1Im+792U,sc+4032U,sc+4352U,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
}
__aicore__ inline void Pass1PreAndTranspose(__ubuf__ float* ubPtr,uint32_t cur,uint32_t rawOff,
float cr0,float ci0,float cr1,float ci1)
{
__ubuf__ float* raw=ubPtr+rawOff;
__ubuf__ float* aRe=ubPtr+kBufA;
__ubuf__ float* bRe=ubPtr+kBufB;
__ubuf__ float* bIm=ubPtr+kBufB+kP1BImOff;
__ubuf__ float* sc=ubPtr+kBufA+4224U;
__ubuf__ float* w1024=ubPtr+kW1024;
__ubuf__ float* va=ubPtr+kVaTable;
vadd(bRe,raw+0U,raw+4160U,64U,1U,1U,1U,8U,8U,8U);
vsub(bIm,raw+0U,raw+4160U,64U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
VnchwFromUb<false>(va+(2U+cur)*8U,va+0U*8U,32U,16U,16U);
VnchwFromUb<true>(va+(36U+cur)*8U,va+1U*8U,32U,16U,16U);
PipeBarrier<PIPE_V>();
VnchwFromUb<false>(va+6U*8U,va+(4U+cur)*8U,32U,8U,16U);
VnchwFromUb<true>(va+7U*8U,va+(38U+cur)*8U,32U,8U,16U);
PipeBarrier<PIPE_V>();
float negCi0=-ci0;
float negCi1=-ci1;
__ubuf__ float* oddRe=aRe+4224U;
__ubuf__ float* oddIm=aRe+6336U;
vmuls(raw+0U,   oddRe+0U,   cr0,8U,1U,1U,8U,8U);
vmuls(raw+576U, oddRe+512U, cr0,8U,1U,1U,8U,8U);
vmuls(raw+2304U,oddRe+0U,   ci0,8U,1U,1U,8U,8U);
vmuls(raw+2880U,oddRe+512U, ci0,8U,1U,1U,8U,8U);
vmuls(raw+1152U,oddRe+1024U,cr1,8U,1U,1U,8U,8U);
vmuls(raw+1728U,oddRe+1536U,cr1,8U,1U,1U,8U,8U);
vmuls(raw+3456U,oddRe+1024U,ci1,8U,1U,1U,8U,8U);
vmuls(raw+4032U,oddRe+1536U,ci1,8U,1U,1U,8U,8U);
PipeBarrier<PIPE_V>();
vaxpy(raw+0U,   oddIm+0U,   negCi0,8U,1U,1U,8U,8U);
vaxpy(raw+576U, oddIm+512U, negCi0,8U,1U,1U,8U,8U);
vaxpy(raw+2304U,oddIm+0U,   cr0,   8U,1U,1U,8U,8U);
vaxpy(raw+2880U,oddIm+512U, cr0,   8U,1U,1U,8U,8U);
vaxpy(raw+1152U,oddIm+1024U,negCi1,8U,1U,1U,8U,8U);
vaxpy(raw+1728U,oddIm+1536U,negCi1,8U,1U,1U,8U,8U);
vaxpy(raw+3456U,oddIm+1024U,cr1,   8U,1U,1U,8U,8U);
vaxpy(raw+4032U,oddIm+1536U,cr1,   8U,1U,1U,8U,8U);
PipeBarrier<PIPE_V>();
RowRadix4W1024Pair(bRe+0U,bIm+0U,aRe+0U,aRe+2112U,
bRe+1056U,bIm+1056U,raw+0U,raw+2304U,sc,w1024,raw+4608U);
RowRadix4W1024Pair(bRe+2112U,bIm+2112U,aRe+1024U,aRe+3136U,
bRe+3168U,bIm+3168U,raw+1152U,raw+3456U,sc,w1024,raw+4608U);
VnchwFromUb<false>(va+12U*8U,va+8U*8U, 16U,16U,1U);
VnchwFromUb<true>( va+13U*8U,va+9U*8U, 16U,16U,1U);
VnchwFromUb<false>(va+14U*8U,va+10U*8U,16U,16U,1U);
VnchwFromUb<true>( va+15U*8U,va+11U*8U,16U,16U,1U);
PipeBarrier<PIPE_V>();
}
__aicore__ inline void Pass1PackPlanar(__ubuf__ float* ubPtr,uint32_t cur)
{
__ubuf__ float* va=ubPtr+kVaTable;
__ubuf__ float* dstBase=va+(24U+cur*4U)*8U;
VnchwFromUb<false>(va+20U*8U,va+16U*8U,16U,16U,32U);
VnchwFromUb<true>( va+21U*8U,va+17U*8U,16U,16U,32U);
VnchwFromUb<false>(va+40U*8U,va+18U*8U,16U,16U,32U);
VnchwFromUb<true>( va+41U*8U,va+19U*8U,16U,16U,32U);
PipeBarrier<PIPE_V>();
VnchwFromUb<false>(dstBase+0U*8U,va+22U*8U,16U,16U,16U);
VnchwFromUb<true>( dstBase+1U*8U,va+23U*8U,16U,16U,16U);
VnchwFromUb<false>(dstBase+2U*8U,va+42U*8U,16U,16U,16U);
VnchwFromUb<true>( dstBase+3U*8U,va+43U*8U,16U,16U,16U);
PipeBarrier<PIPE_V>();
}
__aicore__ inline void UnpackPlanarColTile(__ubuf__ float* ubPtr,uint32_t rawOff)
{
__ubuf__ uint32_t* ioU=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+rawOff);
__ubuf__ uint32_t* dReLo=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kBufA);
__ubuf__ uint32_t* dReHi=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kBufA+kSt1HiOff);
__ubuf__ uint32_t* dImLo=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kBufA+kSt1ImOff);
__ubuf__ uint32_t* dImHi=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kBufA+kSt1ImOff+kSt1HiOff);
vcopy(dReLo,ioU+0U,   32U,1U,2U,8U,16U);
vcopy(dImLo,ioU+8U,   32U,1U,2U,8U,16U);
vcopy(dReHi,ioU+4096U,32U,1U,2U,8U,16U);
vcopy(dImHi,ioU+4104U,32U,1U,2U,8U,16U);
PipeBarrier<PIPE_V>();
}
__aicore__ inline void IntColTile(__ubuf__ float* ubPtr,uint32_t cur)
{
__ubuf__ float* va=ubPtr+kVaTable;
VnchwFromUb<false>(va+33U*8U,va+32U*8U,64U,16U,8U);
PipeBarrier<PIPE_V>();
VnchwFromUb<true>(va+(34U+cur)*8U,va+33U*8U,64U,16U,16U);
PipeBarrier<PIPE_V>();
}
public:
__aicore__ inline void Process(GM_ADDR x,GM_ADDR y,GM_ADDR raw)
{
const uint32_t block=static_cast<uint32_t>(GetBlockIdx());
const uint32_t blocks=static_cast<uint32_t>(GetBlockNum());
const bool is32=(blocks==32U);
const uint32_t basePerCore=is32 ? 8U : (256U / blocks);
const uint32_t rem=is32 ? 0U : (256U % blocks);
const uint32_t tStart=is32 ? (block*4U) : (block*basePerCore+(block<rem ? block : rem));
const uint32_t nTasks=is32 ? 8U : (basePerCore+(block<rem ? 1U : 0U));
GlobalTensor<float> xGm,yGm,metaGm;
xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw)+kFourierMetadataOffsetWords);
LocalTensor<float> ub(TPosition::VECCALC,0U,kUbWords);
__ubuf__ float* ubPtr=reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
DataCopy(ub[kBufA],metaGm[(block & 7U)*kH6S2MetaStride],kH6S2BulkMetaWords);
if(is32){
DataCopy(ub[kW512],metaGm[kH6S2W512Offset+(block*4U)*4U],16U);
}else{
DataCopy(ub[kW512],metaGm[kH6S2W512Offset],512U);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
if(nTasks>0U){
const uint32_t b0=tStart>>7U;
const uint32_t r0=(tStart & 127U)*2U;
const uint64_t bOff0=static_cast<uint64_t>(b0)*1048576ULL;
DataCopy(ub[kRaw0],xGm[bOff0+static_cast<uint64_t>(r0)*2048ULL],4096U);
DataCopy(ub[kRaw0+4160U],xGm[bOff0+static_cast<uint64_t>(r0+256U)*2048ULL],4096U);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
ICachePreLoad(6);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
set_vector_mask(0ULL,0xFFFFFFFFFFFFFFFFULL);
__ubuf__ uint32_t* metaU=reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kBufA);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kW1024),metaU+kH6S2W1024Offset,8U,1U,1U,8U,8U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kVaTable),metaU+kH6S2VaOffset,6U,1U,1U,8U,8U);
Brcb(ub[kW256Re],ub[kBufA],56U,BrcbRepeatParams{1U,8U});
Brcb(ub[kW256Im],ub[kBufA+kH6S2W256SeedHalfWords],56U,BrcbRepeatParams{1U,8U});
Brcb(ub[kW32ReO],ub[kBufA+kH6S2W32SeedOffset],7U,BrcbRepeatParams{1U,8U});
Brcb(ub[kW32ReE],ub[kBufA+kH6S2W32SeedOffset],7U,BrcbRepeatParams{1U,8U});
Brcb(ub[kW32ImO],ub[kBufA+kH6S2W32SeedOffset+kH6S2W32SeedHalfWords],7U,BrcbRepeatParams{1U,8U});
Brcb(ub[kW32ImE],ub[kBufA+kH6S2W32SeedOffset+kH6S2W32SeedHalfWords],7U,BrcbRepeatParams{1U,8U});
PipeBarrier<PIPE_V>();
set_vector_mask(0ULL,0xFFFFFFFFFFFFFFFFULL);
// Synthesize W1024^2 (lo 128) & W1024^3 (256) on-chip in UB using dead kBufB (overlaps tile 0 DMA!)
{
__ubuf__ float* w1r=ubPtr+kW1024;
__ubuf__ float* w1i=ubPtr+kW1024+256U;
__ubuf__ float* t0=ubPtr+kBufB+0U;
__ubuf__ float* t1=ubPtr+kBufB+320U;
__ubuf__ float* t2=ubPtr+kBufB+640U;
__ubuf__ float* t3=ubPtr+kBufB+960U;
__ubuf__ float* w2r=ubPtr+kBufB+1280U;
__ubuf__ float* w2i=ubPtr+kBufB+1600U;
vmul(t0,w1r,w1r,4U,1U,1U,1U,8U,8U,8U);
vmul(t1,w1i,w1i,4U,1U,1U,1U,8U,8U,8U);
vmul(t2,w1r,w1i,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
vsub(w2r,t0,t1,4U,1U,1U,1U,8U,8U,8U);
vadd(w2i,t2,t2,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kW1024+512U),reinterpret_cast<__ubuf__ uint32_t*>(w2r),4U,1U,1U,8U,8U);
vcopy(reinterpret_cast<__ubuf__ uint32_t*>(ubPtr+kW1024+768U),reinterpret_cast<__ubuf__ uint32_t*>(w2i),4U,1U,1U,8U,8U);
vmul(t0,w2r,w1r,4U,1U,1U,1U,8U,8U,8U);
vmul(t1,w2i,w1i,4U,1U,1U,1U,8U,8U,8U);
vmul(t2,w2r,w1i,4U,1U,1U,1U,8U,8U,8U);
vmul(t3,w2i,w1r,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
vsub(ubPtr+kW1024+1024U,t0,t1,4U,1U,1U,1U,8U,8U,8U);
vadd(ubPtr+kW1024+1280U,t2,t3,4U,1U,1U,1U,8U,8U,8U);
PipeBarrier<PIPE_V>();
}
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
const DataCopyParams colRead{256U,4U,508U,0U};
const DataCopyParams colWrite{256U,4U,0U,508U};
constexpr float halfScale=0.0013810679320049757f;

for(uint32_t t=0U;t<nTasks;++t){
const uint32_t cur=t & 1U;
const uint32_t curOff=cur ? kRaw1 : kRaw0;
const uint32_t nxtOff=cur ? kRaw0 : kRaw1;
const uint32_t tileId=is32 ? (((t&4U)<<5U)+block*4U+(t&3U)) : (tStart+t);
const uint32_t b=tileId>>7U;
const uint32_t p=tileId & 127U;
const uint64_t yGmOff=static_cast<uint64_t>(b)*1048576ULL+static_cast<uint64_t>(p)*8192ULL;
if(cur==0U){WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);}
else{WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);}
if(t+1U<nTasks){
if(t>=1U){
if(cur==0U){WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
else{WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
}
const uint32_t nt=is32 ? ((((t+1U)&4U)<<5U)+block*4U+((t+1U)&3U)) : (tileId+1U);
const uint64_t nbOff=static_cast<uint64_t>(nt>>7U)*1048576ULL;
const uint32_t nr0=(nt & 127U)*2U;
DataCopy(ub[nxtOff],xGm[nbOff+static_cast<uint64_t>(nr0)*2048ULL],4096U);
DataCopy(ub[nxtOff+4160U],xGm[nbOff+static_cast<uint64_t>(nr0+256U)*2048ULL],4096U);
if(cur==0U){SetFlag<HardEvent::MTE2_V>(EVENT_ID1);}
else{SetFlag<HardEvent::MTE2_V>(EVENT_ID0);}
}
const uint32_t wIdx=is32 ? (t & 3U) : p;
const float cr0=ubPtr[kW512+4U*wIdx+0U];
const float ci0=ubPtr[kW512+4U*wIdx+1U];
const float cr1=ubPtr[kW512+4U*wIdx+2U];
const float ci1=ubPtr[kW512+4U*wIdx+3U];
Pass1PreAndTranspose(ubPtr,cur,curOff,cr0,ci0,cr1,ci1);
Fft256Batch16InvPartA(ubPtr,halfScale,curOff);
Fft256Batch16InvPartB(ubPtr,curOff);
Pass1PackPlanar(ubPtr,cur);
if(cur==0U){SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);}
else{SetFlag<HardEvent::V_MTE3>(EVENT_ID1);WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);}
DataCopy(yGm[yGmOff],ub[curOff],8192U);
if(is32){
if(t==3U){CrossCoreSetFlag<0U,PIPE_MTE3>(9U);}
if(t==7U){CrossCoreSetFlag<0U,PIPE_MTE3>(8U);}
if(cur==0U){SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
else{SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
}else if(t+2U<nTasks){
if(cur==0U){SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
else{SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
}
}

const uint32_t blockP2=blocks-1U-block;
const uint32_t tStartP2=is32 ? (blockP2*4U) : (blockP2*basePerCore+(blockP2<rem ? blockP2 : rem));
const uint32_t nTasksP2=is32 ? 8U : (basePerCore+(blockP2<rem ? 1U : 0U));
if(is32){
CrossCoreWaitFlag(9U);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}else{
CrossCoreSetFlag<0U,PIPE_MTE3>(8U);
CrossCoreWaitFlag(8U);
}
if(nTasksP2>0U){
const uint64_t off0=static_cast<uint64_t>(tStartP2>>7U)*1048576ULL+
static_cast<uint64_t>((tStartP2>>6U)&1U)*2048ULL+static_cast<uint64_t>(tStartP2 & 63U)*32ULL;
DataCopy(ub[kRaw0],yGm[off0],colRead);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
for(uint32_t t=0U;t<nTasksP2;++t){
const uint32_t cur=t & 1U;
const uint32_t curOff=cur ? kRaw1 : kRaw0;
const uint32_t nxtOff=cur ? kRaw0 : kRaw1;
const uint32_t tileId=is32 ? (((t&4U)<<5U)+blockP2*4U+(t&3U)) : (tStartP2+t);
const uint64_t gmOff=static_cast<uint64_t>(tileId>>7U)*1048576ULL+
static_cast<uint64_t>((tileId>>6U)&1U)*2048ULL+static_cast<uint64_t>(tileId & 63U)*32ULL;
if(cur==0U){WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);}
else{WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);}
UnpackPlanarColTile(ubPtr,curOff);
Fft256Batch16InvPartA(ubPtr,halfScale,curOff);
if(t+1U<nTasksP2){
if(is32 && t==3U){CrossCoreWaitFlag(8U);}
if(is32 || t>=1U){
if(cur==0U){WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
else{WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
}
const uint32_t nt=is32 ? ((((t+1U)&4U)<<5U)+blockP2*4U+((t+1U)&3U)) : (tileId+1U);
const uint64_t nxtGmOff=static_cast<uint64_t>(nt>>7U)*1048576ULL+
static_cast<uint64_t>((nt>>6U)&1U)*2048ULL+static_cast<uint64_t>(nt & 63U)*32ULL;
DataCopy(ub[nxtOff],yGm[nxtGmOff],colRead);
if(cur==0U){SetFlag<HardEvent::MTE2_V>(EVENT_ID1);}
else{SetFlag<HardEvent::MTE2_V>(EVENT_ID0);}
}
Fft256Batch16InvPartB(ubPtr,curOff);
IntColTile(ubPtr,cur);
if(cur==0U){SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);}
else{SetFlag<HardEvent::V_MTE3>(EVENT_ID1);WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);}
DataCopy(yGm[gmOff],ub[curOff],colWrite);
if(t+2U<nTasksP2){
if(cur==0U){SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
else{SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
}
}
ResetMask();
}
};
static __aicore__ __attribute__((noinline)) void RunH6Split256(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
    KernelFourierH6Split256 op;
    op.Process(x, y, raw);
}

class KernelFourier2x256x2048R4Path24 {
    // 192 KiB Zero-Conflict Unified 8x(8x8x4) Inverse Engine (modeled on h3-opt):
    // Pass 1: 2x2048 = 8 x (8x8x4) + Host VA VnchwFromUb + 8-col local planar
    // Pass 2: 256x16 = h3-opt 8x8x4 Inverse + fused 1/524288 + 2-call VnchwFromUb + stagger + 128x2 half-split
    static constexpr uint32_t kIo0          = 0U;      // 8512 floats (EVEN; ends 8512)
    static constexpr uint32_t kIo1          = 8576U;   // 8512 floats (EVEN: 134*64; ends 17088)
    static constexpr uint32_t kBufA         = 17152U;  // 10304 floats (EVEN: 268*64; ends 27456)
    static constexpr uint32_t kW256Re       = 27456U;  // 3584 floats (ODD: 429*64; ends 31040)
    static constexpr uint32_t kW256Im       = 31040U;  // 3584 floats (ODD: 485*64; ends 34624)
    static constexpr uint32_t kW32ReO       = 34624U;  // 448 floats (ODD: 541*64; ends 35072)
    static constexpr uint32_t kW32ReE       = 35072U;  // 448 floats (EVEN: 548*64; ends 35520)
    static constexpr uint32_t kW32ImO       = 35520U;  // 448 floats (ODD: 555*64; ends 35968)
    static constexpr uint32_t kW32ImE       = 35968U;  // 448 floats (EVEN: 562*64; ends 36416)
    static constexpr uint32_t kBufB         = 36480U;  // 8512 floats (EVEN: 570*64; ends 44992)
    static constexpr uint32_t kBufBImOff    = 4224U;   // +66*64 (EVEN, for W256/W32)
    static constexpr uint32_t kBufBImOutOff = 4160U;   // +65*64 (ODD, opposite parity to Re for output)
    static constexpr uint32_t kBufBP1ImOff  = 4288U;   // +67*64 (ODD, Pass 1 Stage 1 bIm)
    static constexpr uint32_t kSt1HiOff     = 2112U;   // +33*64 (ODD)
    static constexpr uint32_t kSt1ImOff     = 4288U;   // +67*64 (ODD)
    static constexpr uint32_t kSlotImOff    = 4160U;   // +65*64 (ODD)
    static constexpr uint32_t kSt2Q0Str     = 576U;    // 9*64 (ODD)
    static constexpr uint32_t kSt2ImOff     = 4672U;   // 73*64 (ODD)
    static constexpr uint32_t kSt3Q1Str     = 640U;    // 80 blocks (dB=2, dR=9)
    static constexpr uint32_t kSt3ImOff     = 5184U;   // 8*640 + 64 (ODD)
    static constexpr uint32_t kW2048Cr      = 44992U;  // 1792 floats (ODD: 703*64; ends 46784)
    static constexpr uint32_t kW2048Ci      = 46848U;  // 1792 floats (EVEN: 732*64; ends 48640)
    static constexpr uint32_t kVaTable      = 48640U;  // 128 floats (12 VA descs; ends 48768 <= 49152)
    static constexpr uint32_t kUbWords      = 49152U;
    static_assert(kVaTable + 128U <= kUbWords && kUbWords * 4U <= 192U * 1024U, "H7 8x8x4 UB");

    template<bool HI_VA>
    __aicore__ __attribute__((always_inline)) static void VnchwFromUb(__ubuf__ float* d, __ubuf__ float* s, uint8_t r, uint16_t dRS, uint16_t sRS) {
        SharedVnchwFromUb<HI_VA>(d, s, r, dRS, sRS);
    }
    __aicore__ inline static void Fft256Batch16InvPartA(uint32_t scOff, float q0Scale) {
        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        SharedFft256Step1W256<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW256Re, ubPtr + kW256Im, q0Scale);
        SharedFft256Step2<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff);
    }
    __aicore__ inline static void Fft256Batch16InvPartB(uint32_t scOff) {
        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        SharedFft256Step3<true>(ubPtr + kBufA, ubPtr + kBufB, ubPtr + scOff, ubPtr + kW32ReO, ubPtr + kW32ImO, ubPtr + kW32ReE, ubPtr + kW32ImE);
    }
    // Pass 1: 2 rows x 2048-pt Inverse DIF = 8 x (8x8x4) + Host VA VnchwFromUb + 8-col local planar
    __aicore__ inline void Fft2x2048InvPartA(__ubuf__ float* ubPtr, __ubuf__ float* va, uint32_t ioOff)
    {
        __ubuf__ float *aRe = ubPtr + kBufA, *aIm = ubPtr + kBufA + kSt1ImOff;
        __ubuf__ float *bRe = ubPtr + kBufB, *bIm = ubPtr + kBufB + kBufBP1ImOff;
        __ubuf__ float *sc  = ubPtr + ioOff;
        __ubuf__ uint32_t *rawU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff);
        __ubuf__ uint32_t *aReU = reinterpret_cast<__ubuf__ uint32_t*>(aRe);
        __ubuf__ uint32_t *aImU = reinterpret_cast<__ubuf__ uint32_t*>(aIm);

        // Deinterleave 2 bank-skewed rows with +64 skew on n2=4..7 (0% bank-group conflict in Stage 1 Wave 1!)
        vreducev2(aReU + 0U,    rawU + 0U,    rawU + 0U,    32U, 1U,1U, 8U,0U);
        vreducev2(aReU + 1088U, rawU + 2048U, rawU + 2048U, 32U, 1U,1U, 8U,0U);
        vreducev2(aImU + 0U,    rawU + 0U,    rawU + 0U,    32U, 1U,2U, 8U,0U);
        vreducev2(aImU + 1088U, rawU + 2048U, rawU + 2048U, 32U, 1U,2U, 8U,0U);
        vreducev2(aReU + 2112U, rawU + 4104U, rawU + 4104U, 32U, 1U,1U, 8U,0U);
        vreducev2(aReU + 3200U, rawU + 6152U, rawU + 6152U, 32U, 1U,1U, 8U,0U);
        vreducev2(aImU + 2112U, rawU + 4104U, rawU + 4104U, 32U, 1U,2U, 8U,0U);
        vreducev2(aImU + 3200U, rawU + 6152U, rawU + 6152U, 32U, 1U,2U, 8U,0U);
        PipeBarrier<PIPE_V>();

        // Stage 1: Full-width Radix-8 Inverse DIF along n2=0..7 (inner m=0..255, REP=4, 0% bank-group conflict!)
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            const uint32_t ro = r * 2048U, io = r * 2112U;
            __ubuf__ float *xR = aRe + io, *xI = aIm + io, *yE = bRe + ro, *yO = bIm + ro;
            vadd(yE+0U,    xR+0U,   xR+1088U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yE+512U,  xR+0U,   xR+1088U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yE+256U,  xR+256U, xR+1344U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yE+768U,  xR+256U, xR+1344U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yO+0U,    xR+512U, xR+1600U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yO+512U,  xR+512U, xR+1600U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yO+256U,  xR+768U, xR+1856U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yE+1792U, xR+768U, xR+1856U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yE+1024U, xI+0U,   xI+1088U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yE+1536U, xI+0U,   xI+1088U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yE+1280U, xI+256U, xI+1344U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yO+768U,  xI+256U, xI+1344U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yO+1024U, xI+512U, xI+1600U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yO+1536U, xI+512U, xI+1600U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(yO+1280U, xI+768U, xI+1856U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(yO+1792U, xI+768U, xI+1856U, 4U, 1U,1U,1U, 8U,8U,8U);
        }
        PipeBarrier<PIPE_V>();

        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            const uint32_t ro = r * 2048U;
            __ubuf__ float *yE = bRe + ro, *yO = bIm + ro, *tE = aRe + ro, *tO = aIm + ro;
            vadd(tE+0U,    yE+0U,    yO+0U,    4U, 1U,1U,1U, 8U,8U,8U); vsub(tE+256U,  yE+0U,    yO+0U,    4U, 1U,1U,1U, 8U,8U,8U);
            vadd(tO+0U,    yE+256U,  yO+256U,  4U, 1U,1U,1U, 8U,8U,8U); vsub(tE+768U,  yE+256U,  yO+256U,  4U, 1U,1U,1U, 8U,8U,8U);
            vadd(tO+512U,  yE+1024U, yO+1024U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(tO+768U,  yE+1024U, yO+1024U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(tE+512U,  yE+1280U, yO+1280U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(tO+256U,  yE+1280U, yO+1280U, 4U, 1U,1U,1U, 8U,8U,8U);
            vsub(tE+1024U, yE+512U,  yO+1536U, 4U, 1U,1U,1U, 8U,8U,8U); vadd(tE+1280U, yE+512U,  yO+1536U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(tO+1024U, yE+1536U, yO+512U,  4U, 1U,1U,1U, 8U,8U,8U); vsub(tO+1280U, yE+1536U, yO+512U,  4U, 1U,1U,1U, 8U,8U,8U);
            vsub(tE+1536U, yE+768U,  yO+768U,  4U, 1U,1U,1U, 8U,8U,8U); vadd(tE+1792U, yE+768U,  yO+768U,  4U, 1U,1U,1U, 8U,8U,8U);
            vadd(tO+1536U, yE+1792U, yO+1792U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(tO+1792U, yE+1792U, yO+1792U, 4U, 1U,1U,1U, 8U,8U,8U);
        }
        PipeBarrier<PIPE_V>();

        // aRe (EVEN) vs aIm (ODD) -> 0% bank-group conflict!
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            const uint32_t ro = r * 2048U, bo = r * 2112U, so = r * 1024U;
            __ubuf__ float *tE = aRe + ro, *tO = aIm + ro, *oR = bRe + bo, *oI = bIm + bo;
            vadd(oR+0U*256U, tE+0U,   tO+0U,   4U, 1U,1U,1U, 8U,8U,8U); vsub(oR+4U*256U, tE+0U,   tO+0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vadd(oI+0U*256U, tO+512U, tE+512U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(oI+4U*256U, tO+512U, tE+512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vsub(oR+2U*256U, tE+256U, tO+256U, 4U, 1U,1U,1U, 8U,8U,8U); vadd(oR+6U*256U, tE+256U, tO+256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(oI+2U*256U, tO+768U, tE+768U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(oI+6U*256U, tO+768U, tE+768U, 4U, 1U,1U,1U, 8U,8U,8U);
            vsub(sc+so+0U,   tE+1536U, tO+1536U, 4U, 1U,1U,1U, 8U,8U,8U); vadd(sc+so+256U, tE+1536U, tO+1536U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(sc+so+512U, tE+1792U, tO+1792U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(sc+so+768U, tE+1792U, tO+1792U, 4U, 1U,1U,1U, 8U,8U,8U);
        }
        PipeBarrier<PIPE_V>();

        vmuls(sc + 2112U, sc, 0.7071067811865475244f, 32U, 1U,1U, 8U,8U);
        PipeBarrier<PIPE_V>();

        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            const uint32_t ro = r * 2048U, bo = r * 2112U, so = 2112U + r * 1024U;
            __ubuf__ float *tE = aRe + ro, *tO = aIm + ro, *oR = bRe + bo, *oI = bIm + bo;
            vadd(oR+1U*256U, tE+1024U, sc+so+0U,   4U, 1U,1U,1U, 8U,8U,8U); vsub(oR+5U*256U, tE+1024U, sc+so+0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vadd(oI+1U*256U, tO+1024U, sc+so+512U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(oI+5U*256U, tO+1024U, sc+so+512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vsub(oR+3U*256U, tE+1280U, sc+so+768U, 4U, 1U,1U,1U, 8U,8U,8U); vadd(oR+7U*256U, tE+1280U, sc+so+768U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(oI+3U*256U, tO+1280U, sc+so+256U, 4U, 1U,1U,1U, 8U,8U,8U); vsub(oI+7U*256U, tO+1280U, sc+so+256U, 4U, 1U,1U,1U, 8U,8U,8U);
        }
        PipeBarrier<PIPE_V>();

        // Contiguous 28-rep W2048 vmul, then scatter-write to 264-float strided rows (16 distinct banks for Vnchw!)
        __ubuf__ float *w2048R = ubPtr + kW2048Cr, *w2048I = ubPtr + kW2048Ci;
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            const uint32_t bo = r * 2112U;
            vmul(aRe,        bRe + bo + 256U, w2048R, 28U, 1U,1U,1U, 8U,8U,8U);
            vmul(sc + 1984U, bIm + bo + 256U, w2048I, 28U, 1U,1U,1U, 8U,8U,8U);
            vmul(sc,         bRe + bo + 256U, w2048I, 28U, 1U,1U,1U, 8U,8U,8U);
            vmul(aIm,        bIm + bo + 256U, w2048R, 28U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            #pragma unroll
            for (uint32_t c = 0U; c < 4U; ++c) {
                const uint32_t co = c * 64U;
                vsub(bRe + bo + 264U + co, aRe + co, sc + 1984U + co, 7U, 1U,1U,1U, 33U,32U,32U);
                vadd(bIm + bo + 264U + co, sc + co,  aIm + co,        7U, 1U,1U,1U, 33U,32U,32U);
            }
            PipeBarrier<PIPE_V>();
        }

        // Transpose bRe/bIm[16][264] -> bufA[256][16] via Host-prepacked VA VnchwFromUb (0 scalar addr setup!)
        VnchwFromUb<false>(va + 4U*8U, va + 0U*8U, 16U, 16U, 1U);
        VnchwFromUb<true> (va + 5U*8U, va + 1U*8U, 16U, 16U, 1U);
        VnchwFromUb<false>(va + 6U*8U, va + 2U*8U, 16U, 16U, 1U);
        VnchwFromUb<true> (va + 7U*8U, va + 3U*8U, 16U, 16U, 1U);
        PipeBarrier<PIPE_V>();

    }

    __aicore__ inline void Fft2x2048InvPartB(__ubuf__ float* ubPtr, uint32_t ioOff)
    {
        Fft256Batch16InvPartA(ioOff, 0.0013810679320049757f);
        Fft256Batch16InvPartB(ioOff);
        __ubuf__ uint32_t *rawU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff);
        __ubuf__ uint32_t *bReU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufB);
        __ubuf__ uint32_t *bImU = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufB + kBufBImOutOff);
        vcopy(rawU + 0U,          bReU + 0U, 32U, 2U,2U, 16U,16U);
        vcopy(rawU + 8U,          bImU + 0U, 32U, 2U,2U, 16U,16U);
        vcopy(rawU + 4104U + 0U,  bReU + 8U, 32U, 2U,2U, 16U,16U);
        vcopy(rawU + 4104U + 8U,  bImU + 8U, 32U, 2U,2U, 16U,16U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DeinterleaveCol(__ubuf__ float* ubPtr, uint32_t ioOff)
    {
        __ubuf__ uint32_t *lo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff);
        __ubuf__ uint32_t *hi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + ioOff + 4096U);
        __ubuf__ uint32_t *dReLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA);
        __ubuf__ uint32_t *dReHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1HiOff);
        __ubuf__ uint32_t *dImLo = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff);
        __ubuf__ uint32_t *dImHi = reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kSt1ImOff + kSt1HiOff);
        vcopy(dReLo, lo + 0U, 32U, 1U,2U, 8U,16U);
        vcopy(dImLo, lo + 8U, 32U, 1U,2U, 8U,16U);
        vcopy(dReHi, hi + 0U, 32U, 1U,2U, 8U,16U);
        vcopy(dImHi, hi + 8U, 32U, 1U,2U, 8U,16U);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InterleaveCol(__ubuf__ float* va, uint32_t cur)
    {
        VnchwFromUb<false>(va + 9U * 8U, va + 8U * 8U, 64U, 16U, 8U);
        PipeBarrier<PIPE_V>();
        VnchwFromUb<true>(va + (10U + cur) * 8U, va + 9U * 8U, 64U, 16U, 16U);
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR rawTiling)
    {
        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blocks = static_cast<uint32_t>(GetBlockNum());
        const bool is32 = (blocks == 32U);
        const uint32_t basePer = is32 ? 8U : (256U / blocks);
        const uint32_t rem     = is32 ? 0U : (256U % blocks);
        const uint32_t nTasks  = basePer + ((block < rem) ? 1U : 0U);
        const uint32_t taskBegin = block * basePer + ((block < rem) ? block : rem);

        GlobalTensor<float> xGm, yGm, metaGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rawTiling) + kFourierMetadataOffsetWords);

        LocalTensor<float> ub(TPosition::VECCALC, 0U, kUbWords);
        __ubuf__ float* ubPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        __ubuf__ float* vaPtr = ubPtr + kVaTable;

        const DataCopyParams rowRead {2U, 512U, 0U, 1U};
        const DataCopyParams rowWrite{2U, 512U, 1U, 0U};
        DataCopy(ub[kBufA], metaGm[(block & 7U) * 1664U], kR4MetaWords);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        const uint32_t p1Tile0 = is32 ? (block * 4U) : taskBegin;
        if (nTasks > 0U) {
            DataCopy(ub[kIo0], xGm[static_cast<uint64_t>(p1Tile0) * 8192ULL], rowRead);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        ICachePreLoad(6);

        set_atomic_none();
        set_mask_norm();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(vaPtr),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPtr + kBufA + kH7VaOff),
              2U, 1U,1U, 8U,8U);
        Brcb(ub[kW256Re], ub[kBufA + kH7W256SeedCrOff], 56U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW256Im], ub[kBufA + kH7W256SeedCiOff], 56U, BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ReO], ub[kBufA + kH7W32SeedCrOff],  7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ImO], ub[kBufA + kH7W32SeedCiOff],  7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ReE], ub[kBufA + kH7W32SeedCrOff],  7U,  BrcbRepeatParams{1U, 8U});
        Brcb(ub[kW32ImE], ub[kBufA + kH7W32SeedCiOff],  7U,  BrcbRepeatParams{1U, 8U});
        {
            __ubuf__ float* wCr = ubPtr + kW2048Cr;
            __ubuf__ float* wCi = ubPtr + kW2048Ci;
            __ubuf__ float* s1r = ubPtr + kBufA + kH7W2048CrOff;
            __ubuf__ float* s1i = ubPtr + kBufA + kH7W2048CiOff;
            __ubuf__ float* scE = ubPtr + kBufB;
            __ubuf__ float* scO = ubPtr + kBufB + 4160U;
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wCr), reinterpret_cast<__ubuf__ uint32_t*>(s1r), 4U, 1U,1U, 8U,8U);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wCi), reinterpret_cast<__ubuf__ uint32_t*>(s1i), 4U, 1U,1U, 8U,8U);
            vmul(scE + 0U,   s1r, s1r, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 0U,   s1i, s1i, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 256U, s1r, s1i, 4U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            vsub(wCr + 256U, scE + 0U,   scO + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 256U, scE + 256U, scE + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            vmul(scE + 0U,   wCr + 256U, s1r,        4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 0U,   wCi + 256U, wCi + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 256U, wCr + 256U, wCi + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 256U, wCi + 256U, wCr + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 512U, wCr + 256U, wCr + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 512U, wCi + 256U, wCi + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 768U, wCr + 256U, wCi + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            vsub(wCr + 512U, scE + 0U,   scO + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 512U, scE + 256U, scO + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vsub(wCr + 768U, scE + 512U, scO + 512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 768U, scE + 768U, scE + 768U, 4U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            vmul(scE + 0U,    wCr + 768U, s1r,        4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 0U,    wCi + 768U, wCi + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 256U,  wCr + 768U, wCi + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 256U,  wCi + 768U, wCr + 0U,   4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 512U,  wCr + 768U, wCr + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 512U,  wCi + 768U, wCi + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 768U,  wCr + 768U, wCi + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 768U,  wCi + 768U, wCr + 256U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 1024U, wCr + 768U, wCr + 512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 1024U, wCi + 768U, wCi + 512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scE + 1280U, wCr + 768U, wCi + 512U, 4U, 1U,1U,1U, 8U,8U,8U);
            vmul(scO + 1280U, wCi + 768U, wCr + 512U, 4U, 1U,1U,1U, 8U,8U,8U);
            PipeBarrier<PIPE_V>();
            vsub(wCr + 1024U, scE + 0U,    scO + 0U,    4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 1024U, scE + 256U,  scO + 256U,  4U, 1U,1U,1U, 8U,8U,8U);
            vsub(wCr + 1280U, scE + 512U,  scO + 512U,  4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 1280U, scE + 768U,  scO + 768U,  4U, 1U,1U,1U, 8U,8U,8U);
            vsub(wCr + 1536U, scE + 1024U, scO + 1024U, 4U, 1U,1U,1U, 8U,8U,8U);
            vadd(wCi + 1536U, scE + 1280U, scO + 1280U, 4U, 1U,1U,1U, 8U,8U,8U);
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);

        // Pass 1: True 3-stage Ping-Pong + Batch-Wave Split (is32: t=0..3 Batch 0 -> Flag(9), t=4..7 Batch 1 -> Flag(8))

        for (uint32_t t = 0U; t < nTasks; ++t) {
            const uint32_t cur = t & 1U;
            const uint32_t curOff = cur ? kIo1 : kIo0;
            const uint32_t nxtOff = cur ? kIo0 : kIo1;
            if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            if (t + 1U < nTasks) {
                if (t >= 1U) {
                    if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
                    else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                }
                DataCopy(ub[nxtOff], xGm[static_cast<uint64_t>((is32 ? ((((t + 1U) & 4U) ? 128U : 0U) + block * 4U + ((t + 1U) & 3U)) : (taskBegin + t + 1U))) * 8192ULL], rowRead);
                if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            Fft2x2048InvPartA(ubPtr, vaPtr, curOff);
            Fft2x2048InvPartB(ubPtr, curOff);
            if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
            else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
            DataCopy(yGm[static_cast<uint64_t>((is32 ? (((t & 4U) ? 128U : 0U) + block * 4U + (t & 3U)) : (taskBegin + t))) * 8192ULL], ub[curOff], rowWrite);
            if (is32 && t == 3U) {
                CrossCoreSetFlag<0U, PIPE_MTE3>(9U);
            }
            if (is32) {
                // Set MTE3_MTE2 on all 8 tiles (t=6,7 consumed by Pass 2 t=0,1 to protect kIo0/kIo1!)
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            } else if (t + 2U < nTasks) {
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            }
        }

        CrossCoreSetFlag<0U, PIPE_MTE3>(8U);
        if (is32) { CrossCoreWaitFlag(9U); }
        else      { CrossCoreWaitFlag(8U); }

        // Pass 2: True 3-stage Ping-Pong + Batch-Wave Split + b2 stagger
        const DataCopyParams colRead  {256U, 4U, 508U, 0U};
        const DataCopyParams colWrite {256U, 4U, 0U, 508U};
        const uint32_t b2 = blocks - 1U - block;
        const uint32_t nTasks2 = basePer + ((b2 < rem) ? 1U : 0U);
        const uint32_t taskBegin2 = b2 * basePer + ((b2 < rem) ? b2 : rem);


        if (nTasks2 > 0U) {
            if (is32) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); } // wait Pass 1 t=6 kIo0
            DataCopy(ub[kIo0], yGm[(is32 ? (static_cast<uint64_t>(b2 * 4U) * 32ULL) : (static_cast<uint64_t>(taskBegin2 >> 7U) * 1048576ULL + static_cast<uint64_t>(taskBegin2 & 127U) * 32ULL))], colRead);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }


        for (uint32_t t = 0U; t < nTasks2; ++t) {
            const uint32_t cur = t & 1U;
            const uint32_t curOff = cur ? kIo1 : kIo0;
            const uint32_t nxtOff = cur ? kIo0 : kIo1;
            if (cur) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            else     { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            DeinterleaveCol(ubPtr, curOff);
            Fft256Batch16InvPartA(curOff, 0.0013810679320049757f);
            if (t + 1U < nTasks2) {
                if (is32 && t == 3U) {
                    CrossCoreWaitFlag(8U);
                }
                if (is32 || t >= 1U) {
                    if (cur) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
                    else     { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                }
                DataCopy(ub[nxtOff], yGm[(is32 ? ((((t + 1U) & 4U) ? 1048576ULL : 0ULL) + static_cast<uint64_t>(b2 * 4U + ((t + 1U) & 3U)) * 32ULL) : (static_cast<uint64_t>((taskBegin2 + t + 1U) >> 7U) * 1048576ULL + static_cast<uint64_t>((taskBegin2 + t + 1U) & 127U) * 32ULL))], colRead);
                if (cur) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else     { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            Fft256Batch16InvPartB(curOff);
            InterleaveCol(vaPtr, cur);
            if (cur) { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
            else     { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
            DataCopy(yGm[(is32 ? (((t & 4U) ? 1048576ULL : 0ULL) + static_cast<uint64_t>(b2 * 4U + (t & 3U)) * 32ULL) : (static_cast<uint64_t>((taskBegin2 + t) >> 7U) * 1048576ULL + static_cast<uint64_t>((taskBegin2 + t) & 127U) * 32ULL))], ub[curOff], colWrite);
            if (t + 2U < nTasks2) {
                if (cur) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
                else     { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
            }
        }
        ResetMask();
    }
};

static __aicore__ __attribute__((noinline)) void RunPath24R4Inverse2x256x2048(GM_ADDR x, GM_ADDR y, GM_ADDR raw)
{
    KernelFourier2x256x2048R4Path24 op;
    op.Process(x, y, raw);
}

template<uint32_t LO, uint32_t HI>
__aicore__ __attribute__((always_inline)) static inline void EmitPadRange()
{
    if constexpr (HI - LO == 1U) {
        if constexpr ((LO & 1U) == 0U) { PipeBarrier<PIPE_V>(); } else { PipeBarrier<PIPE_MTE2>(); }
    } else if constexpr (HI > LO) {
        constexpr uint32_t MID = LO + ((HI - LO) >> 1U);
        EmitPadRange<LO, MID>(); EmitPadRange<MID, HI>();
    }
}

template<uint32_t N>
__aicore__ __attribute__((always_inline)) static inline void EmitPadNops()
{
    EmitPadRange<0U, N>();
}

static constexpr uint32_t kPadC4 = 182U;
static constexpr uint32_t kPadC5 = 354U;
static constexpr uint32_t kPadC7 = 1048U;
static constexpr uint32_t kPadC8 = 1251U;
static constexpr uint32_t kPadC6 = 1303U;

template <typename DT_X, uint32_t PATH, uint32_t INVERSE>
__global__ __aicore__ void fourier_transform2_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(FourierTransform2DTilingData);
    if constexpr (PATH == 16U && INVERSE == 1U) {
        if (x == nullptr) { EmitPadNops<kPadC4>(); }
        return;
    } else if constexpr (PATH == 12U && INVERSE == 1U) {
        if (x == nullptr) { EmitPadNops<kPadC5>(); }
        return;
    } else if constexpr (PATH == 14U && INVERSE == 0U) {
        if (x == nullptr) { EmitPadNops<kPadC7>(); }
        return;
    } else if constexpr (PATH == 9U && INVERSE == 0U) {
        if (x == nullptr) { EmitPadNops<kPadC8>(); }
        return;
    } else if constexpr (PATH == 8U && INVERSE == 1U) {
        if (x == nullptr) { EmitPadNops<kPadC6>(); }
        return;
    } else if constexpr (PATH == kSmallSingle2x2Path) {
        RunNativeSingle2x2Scalar<INVERSE>(x, y);
    } else if constexpr (PATH == kSmallSingle8x8Path) {
        RunNative8x8Single<INVERSE>(x, y);
    } else if constexpr (PATH == kSmall4x16PairPath) {
        RunNative4x16Pair<INVERSE>(x, y);
    } else if constexpr (PATH == 10U) {
        RunFold16Aiv<INVERSE, 64U>(x, y, tiling);
    } else if constexpr (PATH == 11U) {
        RunFold16Aiv<INVERSE, 128U>(x, y, tiling);
    } else if constexpr (PATH == kCase8Native8x8x8Path) {
        RunNative8x8x8Case8<INVERSE>(x, y, tiling);
    } else if constexpr (PATH == 9U) {
        RunNative16x32Radix4<INVERSE>(x, y, static_cast<uint32_t>(GetBlockIdx()));
    } else if constexpr (PATH == 8U) {
        RunSquareFrequencyHalf<INVERSE>(x, y, static_cast<uint32_t>(GetBlockIdx()));
    } else if constexpr (PATH == kBatch16Fold128InvPath && INVERSE == 1U) {
        RunBatch16Fold128Inv(x, y, tiling);
    } else if constexpr (PATH == kH4_1x1024x1024Path && INVERSE == 0U) {
        RunH4_1x1024x1024(x, y, tiling);
    } else if constexpr (PATH == kH3_16x256x256Path && INVERSE == 0U) {
        RunH3_16x256x256(x, y, tiling);
    } else if constexpr (PATH == kH2_8x256x256Path && INVERSE == 0U) {
        RunH2_8x256x256(x, y, tiling);
    } else if constexpr (PATH == kPath2x512x1024Inv && INVERSE == 1U) {
        RunH6Split256(x, y, tiling);
    } else if constexpr (PATH == kH5_4x512x512Path && INVERSE == 0U) {
        RunH5_4x512x512(x, y, tiling);
    } else if constexpr (PATH == kPath2x256x2048Inverse && INVERSE == 1U) {
        RunPath24R4Inverse2x256x2048(x, y, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingHeader, tiling_data, tiling);
        KernelFourierNoCompensation<INVERSE> op;
        op.Init(x, y, workspace, tiling_data, tiling);
        op.Process();
    }
}

#if defined(TILING_KEY_VAR) && !defined(ASCENDC_DUMP) && \
    !defined(ASCENDC_TIME_STAMP_ON) && !defined(ASCENDC_OOM) && \
    !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
namespace AscendC {
__aicore__ inline void SkipFastPathSystemWorkspace(GM_ADDR) {}
}
#define SetSysWorkspaceForce SkipFastPathSystemWorkspace
#define icache_preload(x) ((void)0)
#endif
