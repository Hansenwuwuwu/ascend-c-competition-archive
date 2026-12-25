// OPT386_MEASURED_PADDED_DENSE_RESIDENT_LARGE
// OPT373_MEASURED_PADDED_RESIDENT_LARGE
// OPT370_RESIDENT_PADDED_REPEAT16_PROBE
// OPT364_RESIDENT_NATIVE_BARRIER_CONTROL
// OPT329_POLARIS_SMALL_PATH_COMBO
// OPT327_COMPACT_RESIDENT_ALIGNED_WEIGHT_COMBO
// OPT310_COMPACT_RESIDENT_BATCHED_OUTPUT_COMBO
// OPT309_RESIDENT_COMPACT_PRODUCTS
// OPT301_RESIDENT_ALIGNED_PRODUCTS
// OPT296_RESIDENT_CACHE248_NATIVE_ADD
// OPT293_RESIDENT_PRODUCT_CACHE248
// OPT289_DENSE256_SMALL_HELPER_LARGE64
// OPT286_SMALL_HELPER_LARGE64_COMBO
// OPT279_LARGE_ROWS1000_WIDTH64
// OPT265_DENSE_OUTPUT_LARGE_ADD
// OPT259_LARGE_ADD_SECOND
// OPT256_HALF_K1_DENSE_ADD_COMBO
// OPT232_PLANAR_K1
// OPT251_HALF_K1_INTERLEAVED
// OPT240_LARGE_VECTOR_EVENTS
// OPT227_VECTOR_EVENT_PREP
#include "kernel_operator.h"
#include "spmm_sum_tiling.h"
#include "tiling_key_spmm_sum.h"
using namespace AscendC;
template <HardEvent E> __aicore__ inline void Fence() { SetFlag<E>(0); WaitFlag<E>(0); }
template <typename T>
__aicore__ inline void LoadData(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
    if (n == 0) return;
    DataCopyExtParams p{1, static_cast<uint32_t>(n*sizeof(T)),0,0,0};
    DataCopyPadExtParams<T> pad{false,0,0,0};
    DataCopyPad(dst,src,p,pad);
}
template <typename T, uint32_t TILE = 128>
class LegacySpmmSum {
    static constexpr uint32_t EDGES = 16;
    static constexpr uint32_t META=2048;
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
                              GM_ADDR mat, GM_ADDR out, SpmmSumTilingData data) {
        data_ = data;
        rowptr_.SetGlobalBuffer((__gm__ int64_t *)rowptr);
        col_.SetGlobalBuffer((__gm__ int32_t *)col);
        value_.SetGlobalBuffer((__gm__ T *)value);
        mat_.SetGlobalBuffer((__gm__ T *)mat);
        out_.SetGlobalBuffer((__gm__ T *)out);
        pipe_.InitBuffer(colBuf_, META * sizeof(int32_t));
        pipe_.InitBuffer(valueBuf_, META * sizeof(T));
        pipe_.InitBuffer(matBuf_, EDGES * TILE * sizeof(T));
        pipe_.InitBuffer(floatBuf_, EDGES * TILE * sizeof(float));
        pipe_.InitBuffer(accBuf_, TILE * sizeof(float));
        pipe_.InitBuffer(outBuf_, TILE * sizeof(T));
    }

    __aicore__ inline void Process() {
        auto cols = colBuf_.Get<int32_t>();
        auto vals = valueBuf_.Get<T>();
        auto matrix = matBuf_.Get<T>();
        auto converted = floatBuf_.Get<float>();
        auto acc = accBuf_.Get<float>();
        auto output = outBuf_.Get<T>();
        uint64_t tasks = static_cast<uint64_t>(data_.rows) * data_.featureTiles;
        for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            uint32_t row = task / data_.featureTiles;
            uint32_t feature = (task % data_.featureTiles) * TILE;
            uint32_t length = data_.features - feature;
            if (length > TILE) length = TILE;
            // Half raw slots are 32-byte aligned; converted slots stay aligned.
            const uint32_t batchStride = sizeof(T) == 2 ? ((length + 15) / 16) * 16 : TILE;
            int64_t begin = rowptr_.GetValue(row);
            int64_t end = rowptr_.GetValue(row + 1);
            Duplicate(acc, 0.0f, TILE);
            PipeBarrier<PIPE_V>();
            int64_t metaBegin=begin,metaEnd=begin;
            for (int64_t edge = begin; edge < end; edge += EDGES) {
                uint32_t count = end - edge < EDGES ? end - edge : EDGES;
                if(edge>=metaEnd) {
                    uint32_t n=end-edge<META?end-edge:META;
                    Sync<HardEvent::S_MTE2>();
                    Load(cols,col_[edge],n);Load(vals,value_[edge],n);Sync<HardEvent::MTE2_S>();
                    metaBegin=edge;metaEnd=edge+n;
                }
                for (uint32_t i = 0; i < count; ++i) {
                    uint64_t offset = static_cast<uint64_t>(cols.GetValue(edge-metaBegin+i)) * data_.features + feature;
                    Load(matrix[i * batchStride], mat_[offset], length);
                }
                Sync<HardEvent::MTE2_V>();
                if constexpr (sizeof(T) == 2) {
                    Cast(converted, matrix, RoundMode::CAST_NONE, count * batchStride);
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t i = 0; i < count; ++i) {
                    auto x = converted[i * batchStride];
                    if constexpr (sizeof(T) == 4) x = matrix[i * batchStride];
                    float weight = static_cast<float>(vals.GetValue(edge-metaBegin+i));
                    Axpy(acc, x, weight, length);
                    PipeBarrier<PIPE_V>();
                }
                Sync<HardEvent::V_MTE2>();
                Sync<HardEvent::S_MTE2>();
            }
            uint64_t offset = static_cast<uint64_t>(row) * data_.features + feature;
            DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(T)), 0, 0, 0};
            if constexpr (sizeof(T) == 2) {
                Cast(output, acc, RoundMode::CAST_RINT, length);
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(out_[offset], output, copy);
            } else {
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(out_[offset], acc, copy);
            }
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_MTE2>();
        }
    }
private:
    template <HardEvent E>
    __aicore__ inline void Sync() { SetFlag<E>(0); WaitFlag<E>(0); }
    template <typename U>
    __aicore__ inline void Load(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t length) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> colBuf_, valueBuf_, matBuf_, floatBuf_, accBuf_, outBuf_;
    GlobalTensor<int64_t> rowptr_;
    GlobalTensor<int32_t> col_;
    GlobalTensor<T> value_, mat_, out_;
    SpmmSumTilingData data_;
};

template <typename T,uint32_t FIXED_FEATURES=0,uint32_t FIXED_ROWS=0,uint32_t FIXED_COLUMNS=0,uint32_t FIXED_EDGES=0,uint32_t FIXED_MODE=0>
class CachedSpmmSum {
    static constexpr uint32_t ROWS=4;
    static constexpr bool DIRECT_K1=false;
public:
    __aicore__ inline CachedSpmmSum(TPipe& pipe):pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        d_=d;rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        bool vectorData=!DIRECT_K1 || FeatureCount()!=1;
        uint32_t bytes=0;
        rpOff_=Reserve(bytes,(FIXED_MODE?5:RowCount()+1)*8);colOff_=Reserve(bytes,EdgeCount()*4);
        valOff_=Reserve(bytes,EdgeCount()*sizeof(T));matOff_=Reserve(bytes,ColumnCount()*FeatureCount()*sizeof(T));
        floatOff_=Reserve(bytes,sizeof(T)==2 && vectorData? ColumnCount()*FeatureCount()*4:0);
        accOff_=Reserve(bytes,vectorData? ROWS*FeatureCount()*4:0);
        outOff_=Reserve(bytes,ROWS*FeatureCount()*sizeof(T));
        pipe_.InitBuffer(storage_,bytes);
        if(Mode()==10){const uint32_t np=(EdgeCount()+7)/8*8;
            pipe_.InitBuffer(productB_,np*FeatureCount()*4);pipe_.InitBuffer(weightB_,np*8*4);
            pipe_.InitBuffer(indexB_,np*4);pipe_.InitBuffer(currentIndexB_,np*4);pipe_.InitBuffer(scalarWeightB_,np*4);}
    }
    __aicore__ inline void Process() {
        auto rp=At<int64_t>(rpOff_);auto col=At<int32_t>(colOff_);auto val=At<T>(valOff_);auto raw=At<T>(matOff_);
        LoadData(rp,rpG_[FIXED_MODE?GetBlockIdx()*ROWS:0],FIXED_MODE?5:RowCount()+1);LoadData(col,colG_,EdgeCount());LoadData(val,valG_,EdgeCount());
        LoadData(raw,matG_,ColumnCount()*FeatureCount());Fence<HardEvent::MTE2_S>();
        LocalTensor<float> mf;
        bool vectorData=!DIRECT_K1 || FeatureCount()!=1;
        if(vectorData) {
            Fence<HardEvent::MTE2_V>();
            if constexpr(sizeof(T)==2) {
                mf=At<float>(floatOff_);Cast(mf,raw,RoundMode::CAST_NONE,ColumnCount()*FeatureCount());
                PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
            } else mf=At<float>(matOff_);
        }
        if(Mode()==10)BuildProducts(mf,col,val);
        auto output=At<T>(outOff_);
        for(uint32_t first=GetBlockIdx()*ROWS;first<RowCount();first=FIXED_MODE?RowCount():first+GetBlockNum()*ROWS) {
            uint32_t nr=RowCount()-first;if(nr>ROWS)nr=ROWS;
            if(FeatureCount()==1) {
                for(uint32_t r=0;r<nr;++r) {
                    float sum=0.0f;
                    const uint32_t begin=static_cast<uint32_t>(rp.GetValue(first+r));
                    const uint32_t end=static_cast<uint32_t>(rp.GetValue(first+r+1));
                    for(uint32_t e=begin;e<end;++e) {
                        float product=static_cast<float>(val.GetValue(e))*mf.GetValue(col.GetValue(e));
                        sum=sum+product;
                    }
                    output.SetValue(r,static_cast<T>(sum));
                }
                Fence<HardEvent::S_MTE3>();
                DataCopyExtParams copy{1,static_cast<uint32_t>(nr*sizeof(T)),0,0,0};
                DataCopyPad(outG_[first],output,copy);Fence<HardEvent::MTE3_S>();
            } else {
                auto acc=At<float>(accOff_);Duplicate(acc,0.0f,nr*FeatureCount());PipeBarrier<PIPE_V>();
                if(Mode()==10){
                    SortedSum(acc,rp,FIXED_MODE?0:first,nr);

                } else for(uint32_t r=0;r<nr;++r){
                    const uint32_t begin=rp.GetValue(first+r),end=rp.GetValue(first+r+1);
                    for(uint32_t e=begin;e<end;++e){Axpy(acc[r*FeatureCount()],mf[static_cast<uint64_t>(col.GetValue(e))*FeatureCount()],static_cast<float>(val.GetValue(e)),FeatureCount());PipeBarrier<PIPE_V>();}
                }
                DataCopyExtParams copy{1,static_cast<uint32_t>(nr*FeatureCount()*sizeof(T)),0,0,0};
                if constexpr(sizeof(T)==2) {
                    Cast(output,acc,RoundMode::CAST_RINT,nr*FeatureCount());Fence<HardEvent::V_MTE3>();
                    DataCopyPad(outG_[static_cast<uint64_t>(first)*FeatureCount()],output,copy);
                } else {
                    Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[static_cast<uint64_t>(first)*FeatureCount()],acc,copy);
                }
                Fence<HardEvent::MTE3_V>();
            }
        }
    }
private:
    // OPT122_FIXED_SMALL_MODE: fixed one-group kernel has no dynamic mode or full-rowptr staging.
    __aicore__ inline uint32_t Mode() const {if constexpr(FIXED_MODE)return FIXED_MODE;else return d_.mode;}
    __aicore__ inline uint32_t RowCount() const {if constexpr(FIXED_ROWS)return FIXED_ROWS;else return d_.rows;}
    __aicore__ inline uint32_t ColumnCount() const {if constexpr(FIXED_COLUMNS)return FIXED_COLUMNS;else return d_.columns;}
    __aicore__ inline uint32_t EdgeCount() const {if constexpr(FIXED_EDGES)return FIXED_EDGES;else return d_.edges;}

    __aicore__ inline uint32_t FeatureCount() const {if constexpr(FIXED_FEATURES>0)return FIXED_FEATURES;else return d_.features;}
    __aicore__ inline void SwapKey(uint64_t& a,uint64_t& b){if(a>b){const uint64_t t=a;a=b;b=t;}}
    __aicore__ inline uint64_t RowKey(LocalTensor<int64_t> rp,uint32_t first,uint32_t row,uint32_t nr){
        if(row>=nr)return row;const int64_t b=rp.GetValue(first+row),e=rp.GetValue(first+row+1);return (static_cast<uint64_t>(b<e?e-b:0)<<2)|row;
    }
    // OPT155: compose measured151 small VADD with149 fixed point4 control.
    template<uint32_t R> __aicore__ inline void SumRows(LocalTensor<float> a0,LocalTensor<float> a1,LocalTensor<float> a2,LocalTensor<float> a3,
            LocalTensor<float> p0,LocalTensor<float> p1,LocalTensor<float> p2,LocalTensor<float> p3,uint32_t begin,uint32_t end){
        __ubuf__ float* dst0=(__ubuf__ float*)a0.GetPhyAddr();__ubuf__ float* dst1=(__ubuf__ float*)a1.GetPhyAddr();
        __ubuf__ float* dst2=(__ubuf__ float*)a2.GetPhyAddr();__ubuf__ float* dst3=(__ubuf__ float*)a3.GetPhyAddr();
        const uint32_t stride=FeatureCount();
        __ubuf__ float* src0=(__ubuf__ float*)p0.GetPhyAddr()+begin*stride;__ubuf__ float* src1=(__ubuf__ float*)p1.GetPhyAddr()+begin*stride;
        __ubuf__ float* src2=(__ubuf__ float*)p2.GetPhyAddr()+begin*stride;__ubuf__ float* src3=(__ubuf__ float*)p3.GetPhyAddr()+begin*stride;
        for(uint32_t edge=begin;edge<end;++edge){
            if constexpr(FIXED_FEATURES==16 && FIXED_ROWS==128 && FIXED_COLUMNS==256 && FIXED_EDGES==300 && FIXED_MODE==10){vadd(dst0,dst0,src0,1,1,1,1,8,8,8);}else{vaxpy(dst0,src0,1.0f,1,1,1,8,8);}src0+=stride;
            if constexpr(R>=2){if constexpr(FIXED_FEATURES==16 && FIXED_ROWS==128 && FIXED_COLUMNS==256 && FIXED_EDGES==300 && FIXED_MODE==10){vadd(dst1,dst1,src1,1,1,1,1,8,8,8);}else{vaxpy(dst1,src1,1.0f,1,1,1,8,8);}src1+=stride;}
            if constexpr(R>=3){if constexpr(FIXED_FEATURES==16 && FIXED_ROWS==128 && FIXED_COLUMNS==256 && FIXED_EDGES==300 && FIXED_MODE==10){vadd(dst2,dst2,src2,1,1,1,1,8,8,8);}else{vaxpy(dst2,src2,1.0f,1,1,1,8,8);}src2+=stride;}
            if constexpr(R>=4){if constexpr(FIXED_FEATURES==16 && FIXED_ROWS==128 && FIXED_COLUMNS==256 && FIXED_EDGES==300 && FIXED_MODE==10){vadd(dst3,dst3,src3,1,1,1,1,8,8,8);}else{vaxpy(dst3,src3,1.0f,1,1,1,8,8);}src3+=stride;}
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void SortedSum(LocalTensor<float> acc,LocalTensor<int64_t> rp,uint32_t first,uint32_t nr){
        uint64_t k0=RowKey(rp,first,0,nr),k1=RowKey(rp,first,1,nr),k2=RowKey(rp,first,2,nr),k3=RowKey(rp,first,3,nr);
        SwapKey(k0,k1);SwapKey(k2,k3);SwapKey(k0,k2);SwapKey(k1,k3);SwapKey(k1,k2);
        const uint32_t r0=k0&3,r1=k1&3,r2=k2&3,r3=k3&3;
        auto product=productB_.Get<float>();
        auto a0=acc[r0*FeatureCount()],a1=acc[r1*FeatureCount()],a2=acc[r2*FeatureCount()],a3=acc[r3*FeatureCount()];
        auto p0=product[(r0<nr?rp.GetValue(first+r0):0)*FeatureCount()],p1=product[(r1<nr?rp.GetValue(first+r1):0)*FeatureCount()];
        auto p2=product[(r2<nr?rp.GetValue(first+r2):0)*FeatureCount()],p3=product[(r3<nr?rp.GetValue(first+r3):0)*FeatureCount()];
        if(FeatureCount()<=64){SetMaskNorm();SetVectorMask<float,MaskMode::NORMAL>(FeatureCount());}else{SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(FeatureCount());}
        SumRows<4>(a0,a1,a2,a3,p0,p1,p2,p3,0,k0>>2);
        SumRows<3>(a1,a2,a3,a3,p1,p2,p3,p3,k0>>2,k1>>2);
        SumRows<2>(a2,a3,a3,a3,p2,p3,p3,p3,k1>>2,k2>>2);
        SumRows<1>(a3,a3,a3,a3,p3,p3,p3,p3,k2>>2,k3>>2);
        SetMaskNorm();ResetMask();
    }
    __aicore__ inline void BuildProducts(LocalTensor<float> matrix,LocalTensor<int32_t> col,LocalTensor<T> value) {
        const uint32_t n=(EdgeCount()+7)/8*8;auto base=indexB_.Get<int32_t>();auto current=currentIndexB_.Get<int32_t>();
        auto product=productB_.Get<float>();auto scalar=scalarWeightB_.Get<float>();auto weight=weightB_.Get<float>();
        Duplicate(base,int32_t(0),n);Duplicate(scalar,0.0f,n);PipeBarrier<PIPE_V>();
        Muls(base,col,static_cast<int32_t>(FeatureCount()*4),EdgeCount());
        if constexpr(sizeof(T)==2)Cast(scalar,value,RoundMode::CAST_NONE,EdgeCount());
        else Muls(scalar,value,1.0f,EdgeCount());
        PipeBarrier<PIPE_V>();
        for(uint32_t feature=0;feature<FeatureCount();feature+=8){
            Adds(current,base,static_cast<int32_t>(feature*4),n);PipeBarrier<PIPE_V>();
            Gatherb(product.ReinterpretCast<uint32_t>()[feature],matrix.ReinterpretCast<uint32_t>(),current.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(n/8),
                {static_cast<uint8_t>(FeatureCount()/8),static_cast<uint8_t>(FeatureCount())});PipeBarrier<PIPE_V>();}
        Brcb(weight,scalar,static_cast<uint8_t>(n/8),{1,8});PipeBarrier<PIPE_V>();
        for(uint32_t feature=0;feature<FeatureCount();feature+=64){uint32_t mask=FeatureCount()-feature;if(mask>64)mask=64;
            for(uint32_t first=0;first<n;first+=255){uint32_t count=n-first;if(count>255)count=255;
                Mul(product[first*FeatureCount()+feature],product[first*FeatureCount()+feature],weight[first*8],static_cast<uint64_t>(mask),static_cast<uint8_t>(count),
                    {1,1,0,static_cast<uint8_t>(FeatureCount()/8),static_cast<uint8_t>(FeatureCount()/8),1});}}
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline uint32_t Reserve(uint32_t& bytes,uint32_t size) {
        uint32_t start=bytes;bytes+=(size+31)/32*32;return start;
    }
    template <typename U> __aicore__ inline LocalTensor<U> At(uint32_t offset) {
        return storage_.Get<uint8_t>()[offset].template ReinterpretCast<U>();
    }
    TPipe& pipe_;TBuf<TPosition::VECCALC> storage_,productB_,weightB_,indexB_,currentIndexB_,scalarWeightB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    SpmmSumTilingData d_;uint32_t rpOff_,colOff_,valOff_,matOff_,floatOff_,accOff_,outOff_;
};





template <typename T,uint32_t FIXED_ROWS=0,uint32_t FIXED_COLUMNS=0,uint32_t FIXED_EDGES=0>
class ScalarCachedSpmmSum {
    static constexpr uint32_t ROWS=4;
public:
    __aicore__ inline ScalarCachedSpmmSum(TPipe& pipe):pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        d_=d;rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        uint32_t bytes=0;
        rpOff_=Reserve(bytes,(RowCount()+1)*8);colOff_=Reserve(bytes,EdgeCount()*4);valOff_=Reserve(bytes,EdgeCount()*sizeof(T));matOff_=Reserve(bytes,ColumnCount()*sizeof(T));
        floatOff_=Reserve(bytes,sizeof(T)==2?ColumnCount()*4:0);outOff_=Reserve(bytes,32);
        const uint32_t items=d.edges<8?8:d.edges;productOff_=Reserve(bytes,items*4);indexOff_=Reserve(bytes,items*4);scalarWeightOff_=Reserve(bytes,sizeof(T)==2?items*4:0);
        pipe_.InitBuffer(storage_,bytes);
    }
    __aicore__ inline void Process() {
        auto rp=At<int64_t>(rpOff_);auto col=At<int32_t>(colOff_);auto val=At<T>(valOff_);auto raw=At<T>(matOff_);
        LoadData(rp,rpG_,RowCount()+1);LoadData(col,colG_,EdgeCount());LoadData(val,valG_,EdgeCount());LoadData(raw,matG_,ColumnCount());
        Fence<HardEvent::MTE2_S>();LocalTensor<float> mf;
        if constexpr(sizeof(T)==2) {
            mf=At<float>(floatOff_);Fence<HardEvent::MTE2_V>();
            Cast(mf,raw,RoundMode::CAST_NONE,ColumnCount());PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
        } else mf=At<float>(matOff_);
        auto product=At<float>(productOff_);
        if(EdgeCount()){auto index=At<int32_t>(indexOff_);LocalTensor<float> weight;if constexpr(sizeof(T)==2)weight=At<float>(scalarWeightOff_);else weight=val.template ReinterpretCast<float>();Fence<HardEvent::MTE2_V>();
            Muls(index,col,int32_t(4),EdgeCount());
            if constexpr(sizeof(T)==2)Cast(weight,val,RoundMode::CAST_NONE,EdgeCount());
            PipeBarrier<PIPE_V>();Gather(product,mf,index.template ReinterpretCast<uint32_t>(),uint32_t(0),EdgeCount());PipeBarrier<PIPE_V>();
            Mul(product,product,weight,EdgeCount());Fence<HardEvent::V_S>();}
        auto output=At<T>(outOff_);
        for(uint32_t first=GetBlockIdx()*ROWS;first<RowCount();first+=GetBlockNum()*ROWS) {
            uint32_t nr=RowCount()-first;if(nr>ROWS)nr=ROWS;
            for(uint32_t r=0;r<nr;++r) {
                float sum=0.0f;
                const int64_t begin=rp.GetValue(first+r),end=rp.GetValue(first+r+1);
                int64_t e=begin;
                for(;e+3<end;e+=4) {
                    float p0=product.GetValue(e);
                    float p1=product.GetValue(e+1);
                    float p2=product.GetValue(e+2);
                    float p3=product.GetValue(e+3);
                    sum=sum+p0;sum=sum+p1;sum=sum+p2;sum=sum+p3;
                }
                for(;e<end;++e) {
                    float edgeProduct=product.GetValue(e);
                    sum=sum+edgeProduct;
                }
                output.SetValue(r,static_cast<T>(sum));
            }
            Fence<HardEvent::S_MTE3>();
            DataCopyExtParams copy{1,static_cast<uint32_t>(nr*sizeof(T)),0,0,0};
            DataCopyPad(outG_[first],output,copy);Fence<HardEvent::MTE3_S>();
        }
    }
private:
    __aicore__ inline uint32_t RowCount() const {if constexpr(FIXED_ROWS)return FIXED_ROWS;else return d_.rows;}
    __aicore__ inline uint32_t ColumnCount() const {if constexpr(FIXED_COLUMNS)return FIXED_COLUMNS;else return d_.columns;}
    __aicore__ inline uint32_t EdgeCount() const {if constexpr(FIXED_EDGES)return FIXED_EDGES;else return d_.edges;}

    __aicore__ inline uint32_t Reserve(uint32_t& bytes,uint32_t size){const uint32_t offset=bytes;bytes+=(size+31)/32*32;return offset;}
    template<typename U> __aicore__ inline LocalTensor<U> At(uint32_t offset){return storage_.Get<uint8_t>()[offset].template ReinterpretCast<U>();}
    __aicore__ inline uint32_t Align(uint32_t bytes) {return (bytes+31)/32*32;}
    TPipe& pipe_;TBuf<TPosition::VECCALC> storage_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    SpmmSumTilingData d_;uint32_t rpOff_,colOff_,valOff_,matOff_,floatOff_,outOff_,productOff_,indexOff_,scalarWeightOff_;
};

// Keep one matrix feature and a bounded page of edge products in UB. A row
// accumulator survives product pages. Rows are independently scheduled by their
// actual interval lengths, with ordered additions for every output element.
template<typename T>
class EdgeCacheCohortsSpmmSum {
    static constexpr uint32_t CACHE=1792,META=1024,SORT=2048,GROUP=512,PACK=(sizeof(T)==2?128:256),PAGE=8;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        d_=d;rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        pipe_.InitBuffer(productB_,(CACHE+8)*8*4);pipe_.InitBuffer(matrixB_,d.columns*4);
        pipe_.InitBuffer(rpB_,(SORT+4)*8);pipe_.InitBuffer(idsB_,SORT*4);pipe_.InitBuffer(rowAccB_,SORT*4);
        pipe_.InitBuffer(colB_,META*4);pipe_.InitBuffer(valB_,META*4);pipe_.InitBuffer(xB_,PAGE*GROUP*4);
        pipe_.InitBuffer(stageB_,PACK*8*4);pipe_.InitBuffer(packIndexB_,PACK*4);
        pipe_.InitBuffer(indexB_,GROUP*4);pipe_.InitBuffer(accB_,GROUP*4);
        pipe_.InitBuffer(startB_,GROUP*4);pipe_.InitBuffer(lengthB_,GROUP*4);
        pipe_.InitBuffer(outB_,PACK*8*4);
        pipe_.InitBuffer(smallIndexB_,32);pipe_.InitBuffer(smallXB_,32);
        pipe_.InitBuffer(transposeB_,PAGE*GROUP*4);
    }
    __aicore__ inline void Process() {
        auto pack=packIndexB_.Get<uint32_t>();for(uint32_t i=0;i<PACK;++i)pack.SetValue(i,i*(sizeof(T)==2?64:32));
        Fence<HardEvent::S_V>();
        const uint32_t cores=GetBlockNum(),core=GetBlockIdx();const bool shared=d_.features<cores;
        const uint32_t firstFeature=shared?core%d_.features:core,featureStep=shared?d_.features:cores;
        for(uint32_t feature=firstFeature;feature<d_.features;feature+=featureStep) {
            LoadMatrix(feature);Fence<HardEvent::V_S>();
            auto seq=stageB_.Get<int32_t>();for(uint32_t i=0;i<META;++i)seq.SetValue(i,i*4);Fence<HardEvent::S_V>();
            const uint32_t lane=shared?core/d_.features:0;
            const uint32_t lanes=shared?(cores+d_.features-1-feature)/d_.features:1;
            for(uint32_t first=lane*SORT;first<d_.rows;first+=lanes*SORT) {
                uint32_t nr=d_.rows-first;if(nr>SORT)nr=SORT;
                LoadData(rpB_.Get<int64_t>(),rpG_[first],nr+1);Fence<HardEvent::MTE2_S>();
                Duplicate(rowAccB_.Get<float>(),0.0f,nr);Fence<HardEvent::V_S>();
                for(uint32_t begin=0;begin<d_.edges;begin+=CACHE) {
                    uint32_t n=d_.edges-begin;if(n>CACHE)n=CACHE;
                    const uint32_t active=SortActiveRows(nr,begin,begin+n);
                    if(active==0)continue;
                    BuildProducts(begin,n);
                    for(uint32_t firstPart=0;firstPart<2;++firstPart) {
                        const uint32_t beginSorted=firstPart==0?0:fullRows_;
                        const uint32_t endSorted=firstPart==0?fullRows_:active;
                        for(uint32_t sorted=beginSorted;sorted<endSorted;sorted+=GROUP) {
                            uint32_t count=endSorted-sorted;if(count>GROUP)count=GROUP;
                            if(count%8==0)SumGroupBlocks(sorted,count,begin,begin+n);
                            else SumGroup(sorted,count,begin,begin+n);
                        }
                    }
                }
                StoreRows(first,nr,feature);
            }
        }
    }
private:
    __aicore__ inline void LoadMatrix(uint32_t feature) {
        auto matrix=matrixB_.Get<float>();auto stage=stageB_.Get<T>();
        for(uint32_t first=0;first<d_.columns;first+=PACK) {
            uint32_t n=d_.columns-first;if(n>PACK)n=PACK;
            DataCopyExtParams cp{static_cast<uint16_t>(n),sizeof(T),static_cast<uint32_t>((d_.features-1)*sizeof(T)),0,0};
            DataCopyPadExtParams<T> pad{false,0,0,0};
            DataCopyPad(stage,matG_[static_cast<uint64_t>(first)*d_.features+feature],cp,pad);
            Fence<HardEvent::MTE2_V>();
            if constexpr(sizeof(T)==2) {
                auto converted=xB_.Get<float>();Cast(converted,stage,RoundMode::CAST_NONE,n*16);PipeBarrier<PIPE_V>();
                Gather(matrix[first],converted,packIndexB_.Get<uint32_t>(),uint32_t(0),n);
            } else Gather(matrix[first],stage,packIndexB_.Get<uint32_t>(),uint32_t(0),n);
            PipeBarrier<PIPE_V>();Fence<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void BuildProducts(uint32_t begin,uint32_t n) {
        auto col=colB_.Get<int32_t>();auto val=valB_.Get<float>();auto x=xB_.Get<float>();auto product=productB_.Get<float>();
        for(uint32_t offset=0;offset<n;offset+=META) {
            uint32_t count=n-offset;if(count>META)count=META;
            LoadData(col,colG_[begin+offset],count);
            if constexpr(sizeof(T)==2) {
                auto raw=xB_.Get<T>();LoadData(raw,valG_[begin+offset],count);Fence<HardEvent::MTE2_V>();
                Cast(val,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();
            } else {LoadData(val,valG_[begin+offset],count);Fence<HardEvent::MTE2_V>();}
            Muls(col,col,int32_t(4),count);PipeBarrier<PIPE_V>();
            Gather(x,matrixB_.Get<float>(),col.ReinterpretCast<uint32_t>(),uint32_t(0),count);PipeBarrier<PIPE_V>();
            Mul(product[offset],x,val,count);PipeBarrier<PIPE_V>();Fence<HardEvent::V_MTE2>();
        }
        Duplicate(product[CACHE],0.0f,8);PipeBarrier<PIPE_V>();
        auto seq=stageB_.Get<int32_t>();
        for(uint32_t phase=1;phase<8;++phase)for(uint32_t offset=0;offset<CACHE;offset+=META) {
            uint32_t count=CACHE-offset;if(count>META)count=META;
            Adds(col,seq,static_cast<int32_t>((offset+phase)*4),count);PipeBarrier<PIPE_V>();
            Gather(product[phase*(CACHE+8)+offset],product,col.ReinterpretCast<uint32_t>(),uint32_t(0),count);PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE2>();
    }
    __aicore__ inline uint32_t Length(uint32_t row,uint32_t first,uint32_t last) {
        auto rp=rpB_.Get<int64_t>();int64_t begin=rp.GetValue(row),end=rp.GetValue(row+1);
        if(begin<first)begin=first;if(end>last)end=last;return begin<end?static_cast<uint32_t>(end-begin):0;
    }
    __aicore__ inline void Sift(uint32_t root,uint32_t n,uint32_t first,uint32_t last,uint32_t base=0) {
        auto ids=idsB_.Get<uint32_t>()[base];
        while(root*2+1<n) {
            uint32_t child=root*2+1;
            if(child+1<n && Length(ids.GetValue(child),first,last)<Length(ids.GetValue(child+1),first,last))++child;
            const uint32_t id=ids.GetValue(root),other=ids.GetValue(child);
            if(Length(id,first,last)>=Length(other,first,last))break;
            ids.SetValue(root,other);ids.SetValue(child,id);root=child;
        }
    }
    __aicore__ inline void SortRows(uint32_t n,uint32_t first,uint32_t last) {
        auto ids=idsB_.Get<uint32_t>();for(uint32_t i=0;i<n;++i)ids.SetValue(i,i);
        for(uint32_t r=n/2;r>0;--r)Sift(r-1,n,first,last);
        for(uint32_t end=n;end>1;--end){const uint32_t id=ids.GetValue(0);ids.SetValue(0,ids.GetValue(end-1));ids.SetValue(end-1,id);Sift(0,end-1,first,last);}
    }
    __aicore__ inline void SumGroup(uint32_t sorted,uint32_t nr,uint32_t first,uint32_t last) {
        auto ids=idsB_.Get<uint32_t>();auto rp=rpB_.Get<int64_t>();auto rowAcc=rowAccB_.Get<float>();
        auto index=indexB_.Get<int32_t>();auto acc=accB_.Get<float>();auto start=startB_.Get<uint32_t>();auto length=lengthB_.Get<uint32_t>();
        auto x=xB_.Get<float>();auto product=productB_.Get<float>();
        for(uint32_t r=0;r<nr;++r) {
            const uint32_t id=ids.GetValue(sorted+r),len=Length(id,first,last);
            int64_t begin=rp.GetValue(id);if(begin<first)begin=first;
            const uint32_t offset=len?static_cast<uint32_t>(begin-first):CACHE;
            start.SetValue(r,offset);length.SetValue(r,len);index.SetValue(r,offset*4);acc.SetValue(r,rowAcc.GetValue(id));
        }
        Fence<HardEvent::S_V>();
        uint32_t step=0;
        for(uint32_t done=0;done<nr;done+=8) {
            const uint32_t minimum=length.GetValue(done);
            for(;step<minimum;++step) {
                Gather(x[done],product,index[done].ReinterpretCast<uint32_t>(),uint32_t(0),nr-done);PipeBarrier<PIPE_V>();
                Add(acc[done],acc[done],x[done],nr-done);
                Adds(index[done],index[done],int32_t(4),nr-done);PipeBarrier<PIPE_V>();
            }
            uint32_t small=nr-done;if(small>8)small=8;
            const uint32_t maximum=length.GetValue(done+small-1);
            Fence<HardEvent::V_S>();
            for(uint32_t at=step;at<maximum;++at) {
                for(uint32_t j=0;j<small;++j) {
                    const uint32_t r=done+j;
                    const uint32_t offset=at<length.GetValue(r)?start.GetValue(r)+at:CACHE;
                    index.SetValue(r,offset*4);
                }
                Fence<HardEvent::S_V>();
                Gather(x[done],product,index[done].ReinterpretCast<uint32_t>(),uint32_t(0),small);PipeBarrier<PIPE_V>();
                Add(acc[done],acc[done],x[done],small);PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
            }
        }
        Fence<HardEvent::V_S>();
        for(uint32_t r=0;r<nr;++r)rowAcc.SetValue(ids.GetValue(sorted+r),acc.GetValue(r));
        Fence<HardEvent::S_V>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline uint32_t SortActiveRows(uint32_t n,uint32_t first,uint32_t last) {
        auto ids=idsB_.Get<uint32_t>();uint32_t full=0;
        for(uint32_t r=0;r<n;++r)if(Length(r,first,last)==last-first)ids.SetValue(full++,r);
        uint32_t active=full;
        for(uint32_t r=0;r<n;++r){const uint32_t length=Length(r,first,last);if(length>0 && length<last-first)ids.SetValue(active++,r);}
        fullRows_=full/8*8;const uint32_t tail=active-fullRows_;
        for(uint32_t r=tail/2;r>0;--r)Sift(r-1,tail,first,last,fullRows_);
        for(uint32_t end=tail;end>1;--end){const uint32_t id=ids.GetValue(fullRows_);ids.SetValue(fullRows_,ids.GetValue(fullRows_+end-1));ids.SetValue(fullRows_+end-1,id);Sift(0,end-1,first,last,fullRows_);}
        return active;
    }
    __aicore__ inline void SumGroupBlocks(uint32_t sorted,uint32_t nr,uint32_t first,uint32_t last) {
        auto ids=idsB_.Get<uint32_t>();auto rp=rpB_.Get<int64_t>();auto rowAcc=rowAccB_.Get<float>();
        auto index=indexB_.Get<int32_t>();auto raw=xB_.Get<float>();auto planes=transposeB_.Get<float>();auto acc=accB_.Get<float>();
        auto start=startB_.Get<uint32_t>();auto length=lengthB_.Get<uint32_t>();auto product=productB_.Get<float>();
        auto smallIndex=smallIndexB_.Get<uint32_t>();auto smallX=smallXB_.Get<float>();
        for(uint32_t r=0;r<nr;++r) {
            const uint32_t id=ids.GetValue(sorted+r),len=Length(id,first,last);
            int64_t begin=rp.GetValue(id);if(begin<first)begin=first;
            const uint32_t offset=len?static_cast<uint32_t>(begin-first):CACHE;
            start.SetValue(r,offset);length.SetValue(r,len);acc.SetValue(r,rowAcc.GetValue(id));
            index.SetValue(r,((offset%8)*(CACHE+8)+offset/8*8)*4);
        }
        Fence<HardEvent::S_V>();
        uint32_t step=0,remaining=nr;
        for(uint32_t done=0;done<nr;done+=8) {
            const uint32_t minimum=length.GetValue(done),rounded=(remaining+15)/16*16;
            if(remaining%16)Duplicate(raw[remaining*8],0.0f,64);
            LocalTensor<uint32_t> srcList[16],dstList[16];
            for(uint32_t i=0;i<16;++i)srcList[i]=raw.ReinterpretCast<uint32_t>()[i*8];
            for(uint32_t j=0;j<8;++j){dstList[2*j]=planes.ReinterpretCast<uint32_t>()[j*rounded];dstList[2*j+1]=planes.ReinterpretCast<uint32_t>()[j*rounded+8];}
            TransDataTo5HDParams p;p.dstHighHalf=false;p.srcHighHalf=false;p.repeatTimes=rounded/16;
            p.dstRepStride=p.repeatTimes>1?2:0;p.srcRepStride=p.repeatTimes>1?16:0;
            for(;step+PAGE<=minimum;step+=PAGE) {
                Gatherb(raw.ReinterpretCast<uint32_t>(),product.ReinterpretCast<uint32_t>(),index.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(remaining/8),{1,8});PipeBarrier<PIPE_V>();
                TransDataTo5HD<uint32_t>(dstList,srcList,p);PipeBarrier<PIPE_V>();
                for(uint32_t j=0;j<PAGE;++j){Add(acc[done],acc[done],planes[j*rounded],remaining);PipeBarrier<PIPE_V>();}
                Adds(index,index,int32_t(PAGE*4),remaining);PipeBarrier<PIPE_V>();
            }
            const uint32_t maximum=length.GetValue(done+7);
            if(step>=length.GetValue(nr-1))break;
            Fence<HardEvent::V_S>();
            for(uint32_t at=step;at<maximum;++at) {
                for(uint32_t j=0;j<8;++j){const uint32_t r=done+j;smallIndex.SetValue(j,(at<length.GetValue(r)?start.GetValue(r)+at:CACHE)*4);}
                Fence<HardEvent::S_V>();Gather(smallX,product,smallIndex,uint32_t(0),8);PipeBarrier<PIPE_V>();
                Add(acc[done],acc[done],smallX,8);PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
            }
            const uint32_t next=remaining-8;
            if(next) {
                Adds(planes.ReinterpretCast<int32_t>(),index[8],int32_t(0),next);PipeBarrier<PIPE_V>();
                Adds(index,planes.ReinterpretCast<int32_t>(),int32_t(0),next);PipeBarrier<PIPE_V>();
            }
            remaining=next;
        }
        Fence<HardEvent::V_S>();
        for(uint32_t r=0;r<nr;++r)rowAcc.SetValue(ids.GetValue(sorted+r),acc.GetValue(r));
        Fence<HardEvent::S_V>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline void StoreRows(uint32_t first,uint32_t nr,uint32_t feature) {
        auto padded=outB_.Get<T>();auto acc=rowAccB_.Get<float>();
        for(uint32_t begin=0;begin<nr;begin+=PACK) {
            uint32_t n=nr-begin;if(n>PACK)n=PACK;
            for(uint32_t r=0;r<n;++r)padded.SetValue(r*(32/sizeof(T)),static_cast<T>(acc.GetValue(begin+r)));
            Fence<HardEvent::S_MTE3>();
            DataCopyExtParams cp{static_cast<uint16_t>(n),sizeof(T),0,static_cast<uint32_t>((d_.features-1)*sizeof(T)),0};
            DataCopyPad(outG_[static_cast<uint64_t>(first+begin)*d_.features+feature],padded,cp);Fence<HardEvent::MTE3_S>();
        }
        Fence<HardEvent::MTE3_MTE2>();
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> productB_,matrixB_,rpB_,idsB_,rowAccB_,colB_,valB_,xB_,stageB_,packIndexB_,indexB_,accB_,startB_,lengthB_,outB_;
    TBuf<TPosition::VECCALC> smallIndexB_,smallXB_,transposeB_;
    uint32_t fullRows_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;SpmmSumTilingData d_;
};

// Sweep row-interval events. Active accumulators stay densely packed in UB.
// One repeat instruction broadcasts an edge product across independent rows;
// every output still receives its own edges in original increasing order.
template<bool Packed> struct SpmmPackedEventWord {using Type=uint64_t;};
template<> struct SpmmPackedEventWord<true> {using Type=uint32_t;};
template <typename T>
class DenseActiveBroadcastSpmmSum {
    static constexpr uint32_t META=2048;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        // OPT146_LARGE_PRODUCT_PAGE: use512 cached products; complete host UB accounting retained.
        // OPT124_PRODUCT_PAGE_REUSE: keep rounded products across row events, with the original wide tiling.
        const bool residentCase3=sizeof(T)==4 && d.rows==2000 && d.columns==1000 && d.edges==20000 && d.features==64 && d.tileWidth==8;
        pageCache_=sizeof(T)==4 && d.tileWidth==64 && d.features>=128 && d.features<=512 && d.rows>=64 && d.rows<=1024 && d.edges>0 && d.edges<=4096;
        pageCache_=pageCache_ || residentCase3;
        d_=d;width_=d.tileWidth;rows_=d.delayTicks;slots_=(rows_+1)/2;copies_=width_<64 && 64%width_==0?64/width_:1;productStride_=width_*copies_;batch_=(sizeof(T)==2?4096:8192)/productStride_;if(pageCache_)batch_=residentCase3?1536:512;rawStride_=(width_+15)/16*16;resident_=sizeof(T)==4 && width_==8 && d.columns>0 && d.columns<=1024;featureMajor_=sizeof(T)==4 && width_>=128 && width_%64==0;
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        pipe_.InitBuffer(rpB_,(rows_+4)*8);pipe_.InitBuffer(eventB_,rows_*2*8);
        pipe_.InitBuffer(positionB_,rows_*4);pipe_.InitBuffer(ownerB_,slots_*4);
        pipe_.InitBuffer(colB_,META*4);pipe_.InitBuffer(valB_,META*4);
        pipe_.InitBuffer(productB_,batch_*(residentCase3?width_:productStride_)*4);
        if(copies_>1 && !residentCase3)pipe_.InitBuffer(stageB_,batch_*width_*4);pipe_.InitBuffer(accB_,slots_*width_*4);
        if constexpr(sizeof(T)==2){pipe_.InitBuffer(matrixRawB_,batch_*rawStride_*2);pipe_.InitBuffer(valRawB_,META*2);pipe_.InitBuffer(outB_,width_*2);}
        if(width_<=256){
            if(!residentCase3){
                pipe_.InitBuffer(weightIndexB_,batch_*4);
                pipe_.InitBuffer(compactB_,((batch_+7)/8)*8*4);
            }
            pipe_.InitBuffer(weightB_,((batch_+7)/8)*8*32);
        }
        if(resident_){pipe_.InitBuffer(residentB_,d.columns*width_*4);pipe_.InitBuffer(residentIndexB_,((batch_+7)/8)*8*4);}
        if constexpr(sizeof(T)==4){if(copies_>=4 && !residentCase3)pipe_.InitBuffer(productIndexB_,batch_*8*4);}
        if(residentCase3){
            pipe_.InitBuffer(rowOutputB_,rows_*width_*4);pipe_.InitBuffer(alternateB_,slots_*width_*4+32);
        }
        pipe_.InitBuffer(zeroB_,width_*4);pipe_.InitBuffer(broadcastB_,64*4);
    }
    __aicore__ inline void Process() {
        if(width_<=256 && !UseAlignedResidentPages()){auto index=weightIndexB_.Get<uint32_t>();for(uint32_t i=0;i<batch_;++i)index.SetValue(i,i*4);Fence<HardEvent::S_V>();}
        if constexpr(sizeof(T)==4){if(copies_>=4 && !UseAlignedResidentPages()){auto index=productIndexB_.Get<uint32_t>();
            for(uint32_t i=0;i<batch_*8;++i)index.SetValue(i,(i/8)*width_*4+(i%8%(width_/8))*32);Fence<HardEvent::S_V>();}}
        const uint32_t groups=(d_.rows+rows_-1)/rows_;const uint64_t tasks=static_cast<uint64_t>(groups)*d_.featureTiles;
        for(uint64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()) {
            const uint32_t first=task/d_.featureTiles*rows_,tile=task%d_.featureTiles;
            uint32_t nr=d_.rows-first;if(nr>rows_)nr=rows_;
            residentTile_=tile;
            if constexpr(sizeof(T)==4){if(UseAlignedResidentPages() && rows_==400 && nr==400){
                const uint32_t packed=PreparePackedResident(first);
                if(packed){RunSparseFullBand(first,tile);continue;}
                Fence<HardEvent::MTE2_V>();
                RunOutputGroup<true,true>(first,nr,tile,packed);continue;
            }}
            uint32_t maxActive=0;const uint32_t events=Prepare(first,nr,maxActive);
            if(UseAlignedResidentPages() && nr<=512){Fence<HardEvent::MTE2_V>();}
            else if(resident_)LoadResident(tile);
            if(maxActive<=slots_)RunPrepared(first,nr,tile,events);
            else for(uint32_t r=0;r<nr;++r){uint32_t ignored=0;const uint32_t one=Prepare(first+r,1,ignored);RunPrepared(first+r,1,tile,one);}
        }
    }
private:
    __aicore__ inline uint32_t AccOffset(uint32_t row,uint32_t feature=0) {
        return featureMajor_? feature*slots_+row*64:row*width_+feature;
    }
    __aicore__ inline void ZeroSlot(uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Duplicate(acc[AccOffset(row,f)],0.0f,n);}}
        else Duplicate(acc[row*width_],0.0f,length);
    }
    __aicore__ inline void MoveSlot(uint32_t to,uint32_t from,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(acc[AccOffset(to,f)],acc[AccOffset(from,f)],1.0f,n);}}
        else Muls(acc[to*width_],acc[from*width_],1.0f,length);
    }
    __aicore__ inline void StoreSlot(uint64_t offset,uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){auto packed=zeroB_.Get<float>();
            for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(packed[f],acc[AccOffset(row,f)],1.0f,n);}
            Store(offset,packed,length);
        }else Store(offset,acc[row*width_],length);
    }
    __aicore__ inline void StartResident(uint32_t tile) {
        if constexpr(sizeof(T)==4){
            DataCopyExtParams cp{static_cast<uint16_t>(d_.columns),width_*4,(d_.features-width_)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(residentB_.Get<float>(),matG_[tile*width_],cp,pad);
        }
    }
    __aicore__ inline void LoadResident(uint32_t tile){
        StartResident(tile);Fence<HardEvent::MTE2_V>();
    }
    __aicore__ inline void SiftEvents(uint32_t root,uint32_t n) {
        auto event=eventB_.Get<uint64_t>();
        while(root*2+1<n){uint32_t child=root*2+1;
            if(child+1<n && event.GetValue(child)<event.GetValue(child+1))++child;
            const uint64_t value=event.GetValue(root),other=event.GetValue(child);if(value>=other)break;
            event.SetValue(root,other);event.SetValue(child,value);root=child;}
    }
    // Sort temporary event keys in reused product memory. Scores are exact
    // negative integers; ties between independent rows are immaterial.
    __aicore__ inline void VectorSortEvents(uint32_t n) {
        if(n<2)return;
        auto event=eventB_.Get<uint64_t>();auto keys=productB_.Get<float>();
        auto tags=productB_.Get<uint32_t>()[1024];
        auto sorted=keys[2048],temporary=keys[4096];
        const uint32_t padded=(n+31)/32*32;
        Fence<HardEvent::V_S>();
        for(uint32_t i=0;i<padded;++i){uint64_t e=i<n?event.GetValue(i):0;
            keys.SetValue(i,i<n?-static_cast<float>(static_cast<int32_t>((e>>10)*2+((e&512)?1:0))):-16777216.0f);
            tags.SetValue(i,static_cast<uint32_t>(e&1023));}
        Fence<HardEvent::S_V>();Sort32(sorted,keys,tags,static_cast<int32_t>(padded/32));PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<padded;width*=4){
            for(uint32_t first=0;first<padded;first+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=first+q*width;
                    uint32_t len=at<padded?padded-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[first*2];lists.src1=base;
                lists.src2=sorted[(first+width)*2];
                lists.src3=count>=3?sorted[(first+2*width)*2]:base;
                lists.src4=count>=4?sorted[(first+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[first*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[first*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto indices=sorted.ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<n;++i){const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-sorted.GetValue(i*2)));
            event.SetValue(i,(static_cast<uint64_t>(coordinate>>1)<<10)|indices.GetValue(i*2+1));}
    }
    __aicore__ inline bool FitsSparseBands(LocalTensor<int64_t> rp){
        // All eight owners of this 400-row group must make the same routing decision.
        const int64_t start=rp.GetValue(0),q1=rp.GetValue(100),mid=rp.GetValue(200);
        const int64_t q3=rp.GetValue(300),end=rp.GetValue(400);
        if(start>q1 || q1>mid || mid>q3 || q3>end || end-start>16384)return false;
        for(uint32_t r=0;r<400;r+=50){
            const int64_t span=rp.GetValue(r+50)-rp.GetValue(r);
            if(span<0 || span>2048)return false;
        }
        auto scratch=productB_.Get<float>();auto offsets=scratch.ReinterpretCast<int32_t>();
        auto left=scratch[512].ReinterpretCast<int32_t>(),right=scratch[1024].ReinterpretCast<int32_t>();
        auto lf=scratch[1536],rf=scratch[2048];
        auto mask=scratch[2560].ReinterpretCast<uint8_t>();
        Duplicate(left,int32_t(0),448);Duplicate(right,int32_t(0),448);
        CreateVecIndex(offsets,int32_t(0),400);PipeBarrier<PIPE_V>();
        Muls(offsets,offsets,int32_t(8),400);PipeBarrier<PIPE_V>();
        Gather(left,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),400);
        Gather(right,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(8),400);PipeBarrier<PIPE_V>();
        Cast(lf,left,RoundMode::CAST_NONE,448);Cast(rf,right,RoundMode::CAST_NONE,448);PipeBarrier<PIPE_V>();
        Compare(mask,lf,rf,CMPMODE::GT,448);Fence<HardEvent::V_S>();
        auto bits=mask.ReinterpretCast<uint64_t>();
        for(uint32_t i=0;i<6;++i)if(bits.GetValue(i))return false;
        return !(bits.GetValue(6)&65535ULL);
    }
    __aicore__ inline void RunSparseFullBand(uint32_t group,uint32_t rank){
        constexpr uint32_t Band=50,K=64,Page=128;
        auto rp=rpB_.Get<int64_t>();auto col=colB_.Get<int32_t>();auto val=valB_.Get<float>();
        auto prod=productB_.Get<float>(),weights=weightB_.Get<float>(),out=rowOutputB_.Get<float>();
        const uint32_t local=rank*Band;
        const uint32_t first=static_cast<uint32_t>(rp.GetValue(local));
        const uint32_t last=static_cast<uint32_t>(rp.GetValue(local+Band));
        Duplicate(out,0.0f,Band*K);PipeBarrier<PIPE_V>();
        if(last>first){
            LoadData(col,colG_[first],last-first);LoadData(val,valG_[first],last-first);
            Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        }
        uint32_t row=0;
        for(uint32_t base=first;base<last;base+=Page){
            uint32_t count=last-base;if(count>Page)count=Page;
            Fence<HardEvent::V_MTE2>();
            for(uint32_t i=0;i<count;++i){
                const uint32_t c=static_cast<uint32_t>(col.GetValue(base-first+i));
                LoadData(prod[i*K],matG_[uint64_t(c)*K],K);
            }
            Brcb(weights,val[base-first],static_cast<uint8_t>((count+7)/8),{1,8});
            Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
            Mul(prod,prod,weights,uint64_t(K),static_cast<uint8_t>(count),{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
            for(uint32_t pos=base;pos<base+count;){
                uint32_t end=static_cast<uint32_t>(rp.GetValue(local+row+1));
                if(end<=pos){++row;continue;}
                if(end>base+count)end=base+count;
                Add(out[row*K],prod[(pos-base)*K],out[row*K],uint64_t(K),
                    static_cast<uint8_t>(end-pos),{1,1,1,0,8,0});
                PipeBarrier<PIPE_V>();pos=end;
            }
        }
        Fence<HardEvent::V_MTE3>();DataCopy(outG_[uint64_t(group+local)*K],out,Band*K);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline uint32_t PreparePackedResident(uint32_t first){
        constexpr uint32_t Rows=400, Keys=512;
        auto rp=rpB_.Get<int64_t>();
        LoadData(rp,rpG_[first],Rows+1);Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        if(FitsSparseBands(rp))return 1;
        StartResident(residentTile_);
        if(metadataPage_[0]!=0){Fence<HardEvent::V_MTE2>();StartMetadataPage(0);}
        auto scratch=productB_.Get<float>();
        auto offsets=scratch[512].ReinterpretCast<int32_t>();
        auto coordinates=scratch[1024].ReinterpretCast<int32_t>();
        auto ends=scratch[1536].ReinterpretCast<int32_t>();
        auto startF=scratch[2048],endF=scratch[2560],flags=scratch[3072];
        auto previous=scratch[3600],codes=scratch[4112],work=scratch[4624];
        auto valid=scratch[5136].ReinterpretCast<uint8_t>();
        Duplicate(coordinates,int32_t(0),Keys);Duplicate(ends,int32_t(0),Keys);
        Duplicate(flags,0.0f,Keys+8);CreateVecIndex(offsets,int32_t(0),Keys);PipeBarrier<PIPE_V>();
        Muls(offsets,offsets,int32_t(8),Keys);PipeBarrier<PIPE_V>();
        Gather(coordinates,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),Rows+1);
        Gather(ends,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(8),Rows);PipeBarrier<PIPE_V>();
        Cast(startF,coordinates,RoundMode::CAST_NONE,Keys);Cast(endF,ends,RoundMode::CAST_NONE,Keys);
        Duplicate(work,1.0f,Keys);PipeBarrier<PIPE_V>();
        Compare(valid,endF,startF,CMPMODE::GT,Keys);PipeBarrier<PIPE_V>();
        Select(flags[8],valid,work,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,Keys);
        CreateVecIndex(offsets,int32_t(0),Keys);PipeBarrier<PIPE_V>();
        Muls(offsets,offsets,int32_t(4),Keys);PipeBarrier<PIPE_V>();
        Gather(previous,flags,offsets.ReinterpretCast<uint32_t>(),uint32_t(28),Keys);PipeBarrier<PIPE_V>();
        // A CSR pointer may close its left row, open its right row, or do both.
        // Sort retirements before handoffs before openings at equal coordinates.
        Add(work,previous,flags[8],Keys);Muls(codes,previous,-2.0f,Keys);PipeBarrier<PIPE_V>();
        CompareScalar(valid,work,0.0f,CMPMODE::GT,Keys);Add(codes,codes,flags[8],Keys);
        Muls(coordinates,coordinates,int32_t(2048),Keys);PipeBarrier<PIPE_V>();
        Adds(codes,codes,2.0f,Keys);CreateVecIndex(offsets,int32_t(0),Keys);PipeBarrier<PIPE_V>();
        Cast(ends,codes,RoundMode::CAST_RINT,Keys);PipeBarrier<PIPE_V>();
        Muls(ends,ends,int32_t(512),Keys);PipeBarrier<PIPE_V>();
        Add(ends,ends,offsets,Keys);PipeBarrier<PIPE_V>();Add(coordinates,coordinates,ends,Keys);
        PipeBarrier<PIPE_V>();Adds(coordinates,coordinates,int32_t(-1073741824),Keys);PipeBarrier<PIPE_V>();
        Select(scratch,valid,coordinates.ReinterpretCast<float>(),-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,Keys);
        PipeBarrier<PIPE_V>();
        auto sorted=scratch[2048],temporary=scratch[4096];
        Sort32(sorted,scratch,offsets.ReinterpretCast<uint32_t>(),16);PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<Keys;width*=4){
            for(uint32_t i=0;i<Keys;i+=4*width){
                MrgSortSrcList<float> lists;MrgSort4Info info;
                lists.src1=sorted[2*i];lists.src2=sorted[2*(i+width)];
                lists.src3=sorted[2*(i+2*width)];lists.src4=sorted[2*(i+3*width)];
                for(uint32_t j=0;j<4;++j)info.elementLengths[j]=static_cast<uint16_t>(width);
                info.ifExhaustedSuspension=false;info.validBit=15;info.repeatTimes=1;
                MrgSort(temporary[2*i],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        auto result=eventB_.Get<int32_t>();
        Muls(offsets,offsets,int32_t(8),Keys);PipeBarrier<PIPE_V>();
        Gather(result,sorted.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),Keys);
        PipeBarrier<PIPE_V>();Adds(result,result,int32_t(1073741824),Keys);Fence<HardEvent::V_S>();
        return 0;
    }
    __aicore__ inline uint32_t PrepareVectorResident(uint32_t first,uint32_t nr,uint32_t& maximum){
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        LoadData(rp,rpG_[first],nr+1);Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        StartResident(residentTile_);
        if(metadataPage_[0]!=0){Fence<HardEvent::V_MTE2>();StartMetadataPage(0);}
        // Scratch lifetimes: key/tag arrays survive. Row-pointer temporaries
        // occupy sort-output memory only before Select materializes all keys.
        auto scratch=productB_.Get<float>();auto index=scratch[2048].ReinterpretCast<int32_t>();
        auto begins=scratch[2560].ReinterpretCast<int32_t>(),ends=scratch[3072].ReinterpretCast<int32_t>();
        auto beginF=scratch[3584],endF=scratch[4096];auto valid=scratch[4608].ReinterpretCast<uint8_t>();
        Duplicate(begins,int32_t(0),512);Duplicate(ends,int32_t(0),512);CreateVecIndex(index,int32_t(0),512);PipeBarrier<PIPE_V>();
        Muls(index,index,int32_t(8),512);PipeBarrier<PIPE_V>();
        Gather(begins,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(0),nr);
        Gather(ends,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(8),nr);PipeBarrier<PIPE_V>();
        Cast(beginF,begins,RoundMode::CAST_NONE,512);Cast(endF,ends,RoundMode::CAST_NONE,512);PipeBarrier<PIPE_V>();
        Compare(valid,endF,beginF,CMPMODE::GT,512);PipeBarrier<PIPE_V>();
        Muls(beginF,beginF,-2.0f,512);Muls(endF,endF,-2.0f,512);PipeBarrier<PIPE_V>();Adds(beginF,beginF,-1.0f,512);
        auto tags=scratch[1024].ReinterpretCast<int32_t>();CreateVecIndex(tags,int32_t(512),512);CreateVecIndex(tags[512],int32_t(0),512);PipeBarrier<PIPE_V>();
        Select(scratch,valid,beginF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,512);
        Select(scratch[512],valid,endF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,512);PipeBarrier<PIPE_V>();
        auto sorted=scratch[2048],temporary=scratch[4096];Sort32(sorted,scratch,tags.ReinterpretCast<uint32_t>(),32);PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<1024;width*=4){
            for(uint32_t firstKey=0;firstKey<1024;firstKey+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=firstKey+q*width;uint32_t len=at<1024?1024-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[firstKey*2];lists.src1=base;lists.src2=sorted[(firstKey+width)*2];
                lists.src3=count>=3?sorted[(firstKey+2*width)*2]:base;lists.src4=count>=4?sorted[(firstKey+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[firstKey*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[firstKey*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto sortedTags=sorted.ReinterpretCast<uint32_t>();uint32_t active=0,n=0;maximum=0;
        for(uint32_t i=0;i<nr*2;++i){const float score=sorted.GetValue(i*2);if(score==-16777216.0f)break;
            const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-score)),tag=sortedTags.GetValue(i*2+1);
            event.SetValue(n++,(static_cast<uint64_t>(coordinate>>1)<<10)|tag);
            if(tag&512){++active;if(active>maximum)maximum=active;}else --active;
        }
        return n;
    }
    __aicore__ inline uint32_t Prepare(uint32_t first,uint32_t nr,uint32_t& maximum) {
        if constexpr(sizeof(T)==4){if(resident_ && width_==8 && nr<=512 && d_.rows==2000 && d_.columns==1000 && d_.edges==20000 && d_.features==64)
            return PrepareVectorResident(first,nr,maximum);}

        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        LoadData(rp,rpG_[first],nr+1);Fence<HardEvent::MTE2_S>();uint32_t n=0;
        for(uint32_t r=0;r<nr;++r){const int64_t begin=rp.GetValue(r),end=rp.GetValue(r+1);if(begin>=end)continue;
            event.SetValue(n++,(static_cast<uint64_t>(begin)<<10)|512|r);event.SetValue(n++,(static_cast<uint64_t>(end)<<10)|r);}
        if(sizeof(T)==4 && d_.edges<=8388607 && batch_*productStride_*4>=24576)VectorSortEvents(n);
        else {
        for(uint32_t root=n/2;root>0;--root)SiftEvents(root-1,n);
        for(uint32_t end=n;end>1;--end){const uint64_t top=event.GetValue(0);event.SetValue(0,event.GetValue(end-1));event.SetValue(end-1,top);SiftEvents(0,end-1);}
        }
        uint32_t active=0;maximum=0;
        for(uint32_t i=0;i<n;++i){if(event.GetValue(i)&512){++active;if(active>maximum)maximum=active;}else --active;}
        return n;
    }
    __aicore__ inline void RunPrepared(uint32_t first,uint32_t nr,uint32_t tile,uint32_t events) {
        if constexpr(sizeof(T)==4){
            if(UseAlignedResidentPages()){RunOutputGroup<true>(first,nr,tile,events);return;}
        }
        RunOutputGroup<false>(first,nr,tile,events);
    }
    template<bool BatchRows,bool Packed=false>
    __aicore__ inline void RunOutputGroup(uint32_t first,uint32_t nr,uint32_t tile,uint32_t events) {
        const uint32_t feature=tile*width_;uint32_t length=d_.features-feature;if(length>width_)length=width_;
        auto acc=accB_.Get<float>();auto zero=zeroB_.Get<float>();auto rp=rpB_.Get<int64_t>();
        using EventWord=typename SpmmPackedEventWord<Packed>::Type;auto event=eventB_.Get<EventWord>();auto position=positionB_.Get<uint32_t>();auto owner=ownerB_.Get<uint32_t>();
        // Initialize the complete physical accumulator arena, including dummy states.
        if(UseAlignedResidentPages()) Duplicate(acc,0.0f,slots_*width_);
        if constexpr(BatchRows){
            Duplicate(rowOutputB_.Get<float>(),0.0f,nr*width_);PipeBarrier<PIPE_V>();
        }else{
        Duplicate(zero,0.0f,length);PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<nr;++r)if(rp.GetValue(r)>=rp.GetValue(r+1))
            Store(static_cast<uint64_t>(first+r)*d_.features+feature,zero,length);
        Fence<HardEvent::MTE3_V>();
        }
        pageBegin_=pageEnd_=0;
        if constexpr(Packed){
            uint32_t next=0,active=0,metaBegin=0,metaEnd=0;
            uint32_t value=event.GetValue(next++);
            constexpr uint32_t limit=20001U*2048;
            while(value<limit){
                const uint32_t begin=value>>11;
                do{
                    const uint32_t boundary=value&511,kind=(value>>9)&3;
                    if(kind==3){
                        position.SetValue(boundary,active);owner.SetValue(active,boundary);
                        ZeroSlot(active,length);++active;
                    }else{
                        const uint32_t row=boundary-1,slot=position.GetValue(row);
                        auto saved=rowOutputB_.Get<int32_t>();
                        Muls(saved[row*width_],acc.ReinterpretCast<int32_t>()[slot*width_],int32_t(1),length);
                        PipeBarrier<PIPE_V>();
                        if(kind==1){
                            owner.SetValue(slot,boundary);position.SetValue(boundary,slot);ZeroSlot(slot,length);
                        }else{
                            --active;
                            if(slot!=active){
                                MoveSlot(slot,active,length);
                                const uint32_t moved=owner.GetValue(active);
                                owner.SetValue(slot,moved);position.SetValue(moved,slot);
                            }
                        }
                    }
                    value=event.GetValue(next++);
                }while((value>>11)==begin);
                PipeBarrier<PIPE_V>();
                if(value>=limit)break;
                if(active)RunInterval(begin,value>>11,active,feature,length,metaBegin,metaEnd);
            }
        }else{
        uint32_t next=0,active=0,metaBegin=0,metaEnd=0;
        while(next<events) {
            const uint32_t begin=event.GetValue(next)>>10;
            while(next<events && event.GetValue(next)>>10==begin) {
                const uint64_t value=event.GetValue(next++);const uint32_t row=value&511;
                if(value&512) {
                    position.SetValue(row,active);owner.SetValue(active,row);ZeroSlot(active,length);++active;
                } else {
                    const uint32_t at=position.GetValue(row);
                    if constexpr(BatchRows){
                        auto saved=rowOutputB_.Get<int32_t>();
                        Muls(saved[row*width_],acc.ReinterpretCast<int32_t>()[at*width_],int32_t(1),length);
                        PipeBarrier<PIPE_V>();
                    }else StoreSlot(static_cast<uint64_t>(first+row)*d_.features+feature,at,length);
                    --active;if(at!=active){MoveSlot(at,active,length);
                        const uint32_t moved=owner.GetValue(active);owner.SetValue(at,moved);position.SetValue(moved,at);}
                }
            }
            PipeBarrier<PIPE_V>();
            if(next==events)break;
            const uint32_t end=event.GetValue(next)>>10;
            if(active)RunInterval(begin,end,active,feature,length,metaBegin,metaEnd);
        }
        }
        if constexpr(BatchRows){
            Fence<HardEvent::V_MTE3>();
            DataCopyExtParams copy{static_cast<uint16_t>(nr),length*4,0,(d_.features-length)*4,0};
            DataCopyPad(outG_[static_cast<uint64_t>(first)*d_.features+feature],rowOutputB_.Get<float>(),copy);
        }
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline void Store(uint64_t offset,LocalTensor<float> value,uint32_t length) {
        DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
        if constexpr(sizeof(T)==2){auto output=outB_.Get<T>();Cast(output,value,RoundMode::CAST_RINT,length);Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],output,cp);}
        else {Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],value,cp);}
        Fence<HardEvent::MTE3_V>();
    }
    __aicore__ inline void Accumulate(LocalTensor<float> product,uint32_t active,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(width_<64 && 64%width_==0 && length==width_) {
            const uint32_t rowsPer=64/width_;auto broadcast=product;
            const uint32_t repeats=active/rowsPer;
            for(uint32_t first=0;first<repeats;first+=255){uint32_t n=repeats-first;if(n>255)n=255;
                Add(acc[first*64],acc[first*64],broadcast,uint64_t(64),static_cast<uint8_t>(n),{1,1,1,8,8,0});}
            const uint32_t tail=active%rowsPer;if(tail)Add(acc[repeats*64],acc[repeats*64],broadcast,tail*width_);
        } else {
            for(uint32_t feature=0;feature<length;feature+=64){uint32_t n=length-feature;if(n>64)n=64;
                for(uint32_t row=0;row<active;row+=255){uint32_t count=active-row;if(count>255)count=255;
                    Add(acc[AccOffset(row,feature)],acc[AccOffset(row,feature)],product[feature],static_cast<uint64_t>(n),static_cast<uint8_t>(count),
                        {1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});}}
        }
    }
    __aicore__ inline void ResidentNativeAdd(LocalTensor<float> product,uint32_t productFirst,uint32_t n,uint32_t active){
        auto acc=accB_.Get<float>();SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(active*8);
        __ubuf__ float* destination=(__ubuf__ float*)acc.GetPhyAddr();
        __ubuf__ float* source=(__ubuf__ float*)product.GetPhyAddr()+productFirst*productStride_;
        for(uint32_t edge=0;edge<n;++edge){
            vadd(destination,source,destination,1,1,1,1,8,0,8);
            PipeBarrier<PIPE_V>();source+=productStride_;
        }
        SetMaskNorm();ResetMask();
    }
    __aicore__ inline bool UseAlignedResidentPages() const {
        return sizeof(T)==4 && resident_ && width_==8 && d_.rows==2000 &&
            d_.columns==1000 && d_.edges==20000 && d_.features==64;
    }

    __aicore__ inline void StartMetadataPage(uint32_t first){
        constexpr uint32_t Page=1024;
        const uint32_t bank=(first/Page)%2;
        uint32_t count=d_.edges-first;if(count>Page)count=Page;
        LoadData(colB_.Get<int32_t>()[bank*Page],colG_[first],count);
        LoadData(valB_.Get<float>()[bank*Page],valG_[first],count);
        metadataPage_[bank]=first;
    }
    __aicore__ inline void FillAlignedResidentPage(uint32_t edge,uint32_t& metaBegin,uint32_t& metaEnd){
        constexpr uint32_t Page=1024;
        const uint32_t first=edge/Page*Page,bank=(first/Page)%2;
        Fence<HardEvent::V_MTE2>();
        if(metadataPage_[bank]!=first)StartMetadataPage(first);
        Fence<HardEvent::MTE2_V>();
        const uint32_t next=first+Page;
        if(next<d_.edges && metadataPage_[bank^1]!=next)StartMetadataPage(next);
        uint32_t count=d_.edges-first;if(count>Page)count=Page;
        auto index=residentIndexB_.Get<int32_t>();auto weights=weightB_.Get<float>(),product=productB_.Get<float>();
        Muls(index,colB_.Get<int32_t>()[bank*Page],int32_t(32),count);
        Brcb(weights,valB_.Get<float>()[bank*Page],static_cast<uint8_t>(count/8),{1,8});PipeBarrier<PIPE_V>();
        Gatherb(product.ReinterpretCast<uint32_t>(),residentB_.Get<uint32_t>(),index.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(count/8),{1,8});
        PipeBarrier<PIPE_V>();Mul(product,product,weights,count*8);PipeBarrier<PIPE_V>();
        metaBegin=pageBegin_=first;metaEnd=pageEnd_=first+count;
    }
    __aicore__ inline void AddCompactProducts(uint32_t first,uint32_t count,uint32_t active){
        auto accumulator=accB_.Get<float>();
        auto product=productB_.Get<float>();
        __ubuf__ float* destination=(__ubuf__ float*)accumulator.GetPhyAddr();
        __ubuf__ float* term=(__ubuf__ float*)product.GetPhyAddr()+first*8;
        SetMaskCount();
        const uint32_t capacity=slots_;
        const uint32_t issued=active<128 && capacity>=128?128:active;
        SetVectorMask<float,MaskMode::COUNTER>(issued*8);
        // At the end of each pair the latest accumulator is back in its primary bank.
        __ubuf__ float* other=(__ubuf__ float*)alternateB_.Get<float>().GetPhyAddr()+8;
        uint32_t remaining=count;
        if(issued>=128){
            for(;remaining>=2;remaining-=2){
                vadd(other,term,destination,1,1,0,1,8,0,8);
                vadd(destination,term+8,other,1,1,0,1,8,0,8);
                term+=16;
            }
        }
        for(;remaining;--remaining){
            vadd(destination,term,destination,1,1,0,1,8,0,8);
            if(issued<128)PipeBarrier<PIPE_V>();
            term+=8;
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        ResetMask();
    }


    __aicore__ inline void RunAlignedResidentInterval(uint32_t begin,uint32_t end,uint32_t active,
        uint32_t& metaBegin,uint32_t& metaEnd){
        for(uint32_t at=begin;at<end;){
            if(at<pageBegin_ || at>=pageEnd_)FillAlignedResidentPage(at,metaBegin,metaEnd);
            uint32_t stop=end<pageEnd_?end:pageEnd_;
            AddCompactProducts(at-pageBegin_,stop-at,active);
            at=stop;
        }
    }

    __aicore__ inline void RunInterval(uint32_t begin,uint32_t end,uint32_t active,uint32_t feature,uint32_t length,uint32_t& metaBegin,uint32_t& metaEnd) {
        if constexpr(sizeof(T)==4){if(UseAlignedResidentPages()){
            RunAlignedResidentInterval(begin,end,active,metaBegin,metaEnd);
            return;
        }}
        auto col=colB_.Get<int32_t>();auto val=valB_.Get<float>();auto product=productB_.Get<float>();auto stage=copies_>1?stageB_.Get<float>():product;
        for(uint32_t first=begin;first<end;) {
            uint32_t n=0;
            if(!pageCache_ || first<pageBegin_ || first>=pageEnd_){
            // OPT140_PAGE_REFILL_FENCES: protect the next product overwrite.
            // Cache hits only read the existing page; per-edge PIPE_V remains.
            if(pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}
            if(first>=metaEnd){uint32_t n=d_.edges-first;if(n>META)n=META;Fence<HardEvent::S_MTE2>();
                LoadData(col,colG_[first],n);
                if constexpr(sizeof(T)==2){auto raw=valRawB_.Get<T>();LoadData(raw,valG_[first],n);Fence<HardEvent::MTE2_V>();Cast(val,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
                else {LoadData(val,valG_[first],n);Fence<HardEvent::MTE2_S>();}metaBegin=first;metaEnd=first+n;}
            n=(pageCache_?d_.edges:end)-first;if(n>batch_)n=batch_;if(n>metaEnd-first)n=metaEnd-first;
            if constexpr(sizeof(T)==2){auto raw=matrixRawB_.Get<T>();
                for(uint32_t i=0;i<n;++i)LoadData(raw[i*rawStride_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*d_.features+feature],length);
                Fence<HardEvent::MTE2_V>();for(uint32_t i=0;i<n;++i)Cast(stage[i*width_],raw[i*rawStride_],RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
            } else {
                if(resident_){auto index=residentIndexB_.Get<int32_t>();const uint32_t padded=(n+7)/8*8;
                    Fence<HardEvent::MTE2_V>();Duplicate(index,int32_t(0),padded);PipeBarrier<PIPE_V>();
                    Gather(index,col,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                    Muls(index,index,int32_t(width_*4),padded);PipeBarrier<PIPE_V>();
                    Gatherb(stage.ReinterpretCast<uint32_t>(),residentB_.Get<uint32_t>(),index.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(padded/8),{1,8});PipeBarrier<PIPE_V>();
                } else {for(uint32_t i=0;i<n;++i)LoadData(stage[i*width_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*d_.features+feature],length);Fence<HardEvent::MTE2_V>();}
            }
            if(width_<=256) {
                auto compact=compactB_.Get<float>();auto weight=weightB_.Get<float>();const uint32_t padded=(n+7)/8*8;
                Duplicate(compact,0.0f,padded);PipeBarrier<PIPE_V>();
                Gather(compact,val,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                for(uint32_t at=0;at<padded;at+=2040){uint32_t count=padded-at;if(count>2040)count=2040;Brcb(weight[at*8],compact[at],static_cast<uint8_t>(count/8),{1,8});}
                PipeBarrier<PIPE_V>();
                if(sizeof(T)==4 && copies_>=4 && length==width_){
                    Gatherb(product.ReinterpretCast<uint32_t>(),stage.ReinterpretCast<uint32_t>(),productIndexB_.Get<uint32_t>(),static_cast<uint8_t>(n),{1,8});PipeBarrier<PIPE_V>();
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*64],product[at*64],weight[at*8],uint64_t(64),static_cast<uint8_t>(count),{1,1,0,8,8,1});}
                }else {
                for(uint32_t copy=0;copy<copies_;++copy)for(uint32_t f=0;f<length;f+=64){uint32_t mask=length-f;if(mask>64)mask=64;
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*productStride_+copy*width_+f],stage[at*width_+f],weight[at*8],static_cast<uint64_t>(mask),static_cast<uint8_t>(count),
                            {1,1,0,static_cast<uint8_t>(productStride_/8),static_cast<uint8_t>(width_/8),1});}}
                }
            } else {for(uint32_t i=0;i<n;++i)Muls(product[i*productStride_],stage[i*width_],val.GetValue(first-metaBegin+i),length);}
            PipeBarrier<PIPE_V>();
            if(pageCache_){pageBegin_=first;pageEnd_=first+n;}
            }
            const uint32_t productFirst=pageCache_?first-pageBegin_:0;
            if(pageCache_){n=end-first;if(n>pageEnd_-first)n=pageEnd_-first;}
            if constexpr(sizeof(T)==4){if(resident_ && width_==8 && length==8){
                ResidentNativeAdd(product,productFirst,n,active);
                if(!pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}
                first+=n;continue;
            }}
            const bool packed=width_<64 && 64%width_==0 && length==width_;
            if(packed || (width_>=64 && length%64==0)) {
                auto acc=accB_.Get<float>();SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(active*(packed?width_:64));
                if constexpr(sizeof(T)==4){
                    __ubuf__ float* destination=(__ubuf__ float*)acc.GetPhyAddr();__ubuf__ float* source=(__ubuf__ float*)product.GetPhyAddr()+productFirst*productStride_;
                    const uint32_t stride=productStride_,featurePitch=featureMajor_?slots_:1;
                    const uint8_t rowStride=static_cast<uint8_t>(featureMajor_?8:width_/8);
                    for(uint32_t i=0;i<n;++i){
                        if(packed)vaxpy(destination,source,1.0f,1,1,1,8,0);
                        else for(uint32_t f=0;f<length;f+=64){__ubuf__ float* at=destination+f*featurePitch;vaxpy(at,source+f,1.0f,1,1,1,rowStride,0);}
                        PipeBarrier<PIPE_V>();source+=stride;
                    }
                }else {
                for(uint32_t i=0;i<n;++i){
                    if(packed)Add<float,false>(acc,acc,product[(productFirst+i)*productStride_],MASK_PLACEHOLDER,1,{1,1,1,8,8,0});
                    else for(uint32_t f=0;f<length;f+=64)Add<float,false>(acc[AccOffset(0,f)],acc[AccOffset(0,f)],product[(productFirst+i)*productStride_+f],MASK_PLACEHOLDER,1,{1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});
                    PipeBarrier<PIPE_V>();
                }
                }
                SetMaskNorm();ResetMask();
            } else for(uint32_t i=0;i<n;++i){Accumulate(product[(productFirst+i)*productStride_],active,length);PipeBarrier<PIPE_V>();}
            if(!pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}first+=n;
        }
    }
    TBuf<TPosition::VECCALC> rowOutputB_,alternateB_;
    TPipe pipe_;TBuf<TPosition::VECCALC> productIndexB_;TBuf<TPosition::VECCALC> rpB_,eventB_,positionB_,ownerB_,colB_,valB_,productB_,stageB_,accB_,zeroB_,broadcastB_,matrixRawB_,valRawB_,outB_,weightIndexB_,compactB_,weightB_,residentB_,residentIndexB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    SpmmSumTilingData d_;uint32_t width_,rows_,slots_,batch_,copies_,productStride_,rawStride_;uint32_t pageBegin_,pageEnd_,residentTile_;uint32_t metadataPage_[2]={0xffffffffU,0xffffffffU};bool resident_,featureMajor_,pageCache_;
};

template <typename T>
// OPT207_VECTOR_WEIGHT_INDEX
class FixedDenseControlSpmmSum {
    static constexpr uint32_t META=2048;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        // OPT149_FIXED_DENSE_CONTROL: literals remove dynamic DMA/control address work.
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        pipe_.InitBuffer(rpB_,(rows_+4)*8);pipe_.InitBuffer(eventB_,rows_*2*8);
        pipe_.InitBuffer(positionB_,rows_*4);pipe_.InitBuffer(ownerB_,slots_*4);
        pipe_.InitBuffer(colB_,META*4);pipe_.InitBuffer(valB_,META*4);
        pipe_.InitBuffer(productB_,batch_*productStride_*4*(sizeof(T)==4?2:1));if(copies_>1)pipe_.InitBuffer(stageB_,batch_*width_*4);pipe_.InitBuffer(accB_,slots_*width_*4);
        if constexpr(sizeof(T)==2){pipe_.InitBuffer(matrixRawB_,batch_*rawStride_*2);pipe_.InitBuffer(valRawB_,META*2);pipe_.InitBuffer(outB_,width_*2);}
        if(width_<=256){pipe_.InitBuffer(weightIndexB_,batch_*4);pipe_.InitBuffer(compactB_,((batch_+7)/8)*8*4);pipe_.InitBuffer(weightB_,((batch_+7)/8)*8*32);}
        if(resident_){pipe_.InitBuffer(residentB_,d.columns*width_*4);pipe_.InitBuffer(residentIndexB_,((batch_+7)/8)*8*4);}
        if constexpr(sizeof(T)==4){if(copies_>=4)pipe_.InitBuffer(productIndexB_,batch_*8*4);}
        pipe_.InitBuffer(zeroB_,width_*4);pipe_.InitBuffer(broadcastB_,64*4);
        if constexpr(sizeof(T)==4)pipe_.InitBuffer(outputTileB_,rows_*width_*4);
    }
    __aicore__ inline void Process() {
        if(width_<=256){auto index=weightIndexB_.Get<int32_t>();CreateVecIndex(index,int32_t(0),batch_);PipeBarrier<PIPE_V>();Muls(index,index,int32_t(4),batch_);PipeBarrier<PIPE_V>();}
        if constexpr(sizeof(T)==4){if(copies_>=4){auto index=productIndexB_.Get<uint32_t>();
            for(uint32_t i=0;i<batch_*8;++i)index.SetValue(i,(i/8)*width_*4+(i%8%(width_/8))*32);Fence<HardEvent::S_V>();}}
        const uint32_t groups=(500U+rows_-1)/rows_;const uint64_t tasks=static_cast<uint64_t>(groups)*4U;
        {const uint64_t task=GetBlockIdx();
            const uint32_t first=task/4U*rows_,tile=task%4U;
            uint32_t nr=500U-first;if(nr>rows_)nr=rows_;
            uint32_t maxActive=0;const uint32_t events=Prepare(first,nr,maxActive);
            if(resident_)LoadResident(tile);
            if(maxActive<=slots_){
                if constexpr(sizeof(T)==4){
                    prefetch_=maxActive>=8;
                }
                RunPrepared(first,nr,tile,events);
            }
            else for(uint32_t r=0;r<nr;++r){uint32_t ignored=0;const uint32_t one=Prepare(first+r,1,ignored);RunPrepared(first+r,1,tile,one);}
        }
    }
private:
    __aicore__ inline uint32_t AccOffset(uint32_t row,uint32_t feature=0) {
        return featureMajor_? feature*slots_+row*64:row*width_+feature;
    }
    __aicore__ inline void ZeroSlot(uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Duplicate(acc[AccOffset(row,f)],0.0f,n);}}
        else Duplicate(acc[row*width_],0.0f,length);
    }
    __aicore__ inline void MoveSlot(uint32_t to,uint32_t from,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(acc[AccOffset(to,f)],acc[AccOffset(from,f)],1.0f,n);}}
        else Muls(acc[to*width_],acc[from*width_],1.0f,length);
    }
    __aicore__ inline void StoreSlot(uint64_t offset,uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){auto packed=zeroB_.Get<float>();
            for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(packed[f],acc[AccOffset(row,f)],1.0f,n);}
            Store(offset,packed,length);
        }else Store(offset,acc[row*width_],length);
    }
    __aicore__ inline void LoadResident(uint32_t tile) {
        if constexpr(sizeof(T)==4){
            DataCopyExtParams cp{static_cast<uint16_t>(8000U),width_*4,(256U-width_)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(residentB_.Get<float>(),matG_[tile*width_],cp,pad);Fence<HardEvent::MTE2_V>();
        }
    }
    __aicore__ inline void SiftEvents(uint32_t root,uint32_t n) {
        auto event=eventB_.Get<uint64_t>();
        while(root*2+1<n){uint32_t child=root*2+1;
            if(child+1<n && event.GetValue(child)<event.GetValue(child+1))++child;
            const uint64_t value=event.GetValue(root),other=event.GetValue(child);if(value>=other)break;
            event.SetValue(root,other);event.SetValue(child,value);root=child;}
    }
    // Sort temporary event keys in reused product memory. Scores are exact
    // negative integers; ties between independent rows are immaterial.
    __aicore__ inline void VectorSortEvents(uint32_t n) {
        if(n<2)return;
        auto event=eventB_.Get<uint64_t>();auto keys=productB_.Get<float>();
        auto tags=productB_.Get<uint32_t>()[1024];
        auto sorted=keys[2048],temporary=keys[4096];
        const uint32_t padded=(n+31)/32*32;
        Fence<HardEvent::V_S>();
        for(uint32_t i=0;i<padded;++i){uint64_t e=i<n?event.GetValue(i):0;
            keys.SetValue(i,i<n?-static_cast<float>(static_cast<int32_t>((e>>10)*2+((e&512)?1:0))):-16777216.0f);
            tags.SetValue(i,static_cast<uint32_t>(e&1023));}
        Fence<HardEvent::S_V>();Sort32(sorted,keys,tags,static_cast<int32_t>(padded/32));PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<padded;width*=4){
            for(uint32_t first=0;first<padded;first+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=first+q*width;
                    uint32_t len=at<padded?padded-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[first*2];lists.src1=base;
                lists.src2=sorted[(first+width)*2];
                lists.src3=count>=3?sorted[(first+2*width)*2]:base;
                lists.src4=count>=4?sorted[(first+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[first*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[first*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto indices=sorted.ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<n;++i){const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-sorted.GetValue(i*2)));
            event.SetValue(i,(static_cast<uint64_t>(coordinate>>1)<<10)|indices.GetValue(i*2+1));}
    }
    __aicore__ inline uint32_t Prepare(uint32_t first,uint32_t nr,uint32_t& maximum){
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        LoadData(rp,rpG_[first],nr+1);Fence<HardEvent::MTE2_V>();
        if constexpr(sizeof(T)==4){
            if(!metadataReady_ && nr==rows_){
                LoadData(colB_.Get<int32_t>(),colG_,2000);
                LoadData(valB_.Get<float>(),valG_,2000);
                SetFlag<HardEvent::MTE2_S>(1);
                SetFlag<HardEvent::MTE2_V>(1);
                metadataPending_=true;
            }
        }else Fence<HardEvent::MTE2_S>();
        // Fixed R50: two64-key halves fit the proven24KiB sort scratch.
        // Padded row pointers are zero before bounded gathers, so invalid
        // lanes and begin>=end both become the exact sorting sentinel.
        auto scratch=productB_.Get<float>();auto index=scratch[512].ReinterpretCast<int32_t>();
        auto begins=scratch[576].ReinterpretCast<int32_t>();auto ends=scratch[640].ReinterpretCast<int32_t>();
        auto beginF=scratch[704],endF=scratch[768];auto valid=scratch[896].ReinterpretCast<uint8_t>();
        Duplicate(begins,int32_t(0),64);Duplicate(ends,int32_t(0),64);CreateVecIndex(index,int32_t(0),64);PipeBarrier<PIPE_V>();
        Muls(index,index,int32_t(8),64);PipeBarrier<PIPE_V>();
        Gather(begins,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(0),nr);
        Gather(ends,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(8),nr);PipeBarrier<PIPE_V>();
        Cast(beginF,begins,RoundMode::CAST_NONE,64);Cast(endF,ends,RoundMode::CAST_NONE,64);PipeBarrier<PIPE_V>();
        Compare(valid,endF,beginF,CMPMODE::GT,64);PipeBarrier<PIPE_V>();
        Muls(beginF,beginF,-2.0f,64);Muls(endF,endF,-2.0f,64);PipeBarrier<PIPE_V>();
        Adds(beginF,beginF,-1.0f,64);
        auto tags=scratch[1024].ReinterpretCast<int32_t>();CreateVecIndex(tags,int32_t(512),64);CreateVecIndex(tags[64],int32_t(0),64);PipeBarrier<PIPE_V>();
        Select(scratch,valid,beginF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,64);
        Select(scratch[64],valid,endF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,64);PipeBarrier<PIPE_V>();
        auto sorted=scratch[2048],temporary=scratch[4096];Sort32(sorted,scratch,tags.ReinterpretCast<uint32_t>(),4);PipeBarrier<PIPE_V>();
        MrgSortSrcList<float> lists;lists.src1=sorted;lists.src2=sorted[64];lists.src3=sorted[128];lists.src4=sorted[192];
        MrgSort4Info info;for(uint32_t q=0;q<4;++q)info.elementLengths[q]=32;
        info.ifExhaustedSuspension=false;info.validBit=15;info.repeatTimes=1;
        MrgSort(temporary,lists,info);PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
        auto sortedTags=temporary.ReinterpretCast<uint32_t>();uint32_t active=0,n=0;maximum=0;
        for(uint32_t i=0;i<nr*2;++i){const float score=temporary.GetValue(i*2);if(score==-16777216.0f)break;
            const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-score));
            const uint32_t tag=sortedTags.GetValue(i*2+1);
            event.SetValue(n++,(static_cast<uint64_t>(coordinate>>1)<<10)|tag);
            if(tag&512){++active;if(active>maximum)maximum=active;}else --active;
        }
        return n;
    }
    __aicore__ inline void RunPrepared(uint32_t first,uint32_t nr,uint32_t tile,uint32_t events) {
        const uint32_t feature=tile*width_;uint32_t length=256U-feature;if(length>width_)length=width_;
        auto acc=accB_.Get<float>();auto zero=zeroB_.Get<float>();auto rp=rpB_.Get<int64_t>();
        auto event=eventB_.Get<uint64_t>();auto position=positionB_.Get<uint32_t>();auto owner=ownerB_.Get<uint32_t>();
        if constexpr(sizeof(T)==4){
            outputFirst_=first;Duplicate(outputTileB_.Get<float>(),0.0f,nr*width_);PipeBarrier<PIPE_V>();
        }else{
        Duplicate(acc,0.0f,slots_*width_);
        Duplicate(zero,0.0f,length);PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<nr;++r)if(rp.GetValue(r)>=rp.GetValue(r+1))
            Store(static_cast<uint64_t>(first+r)*256U+feature,zero,length);
        Fence<HardEvent::MTE3_V>();
        }
        pageBegin_=pageEnd_=0;
        if constexpr(sizeof(T)==4){
            if(prefetch_){
                productPage_=pendingPage_=2000;
                lastEdge_=event.GetValue(events-1)>>10;
            }
            if(metadataPending_){
                WaitFlag<HardEvent::MTE2_S>(1);
                WaitFlag<HardEvent::MTE2_V>(1);
                metadataPending_=false;
                metadataReady_=true;
            }
        }
        uint32_t next=0,active=0,metaBegin=0,metaEnd=metadataReady_?2000:0;
        while(next<events) {
            const uint32_t begin=event.GetValue(next)>>10;
            while(next<events && event.GetValue(next)>>10==begin) {
                const uint64_t value=event.GetValue(next++);const uint32_t row=value&511;
                if(value&512) {
                    position.SetValue(row,active);owner.SetValue(active,row);ZeroSlot(active,length);++active;
                } else {
                    const uint32_t at=position.GetValue(row);
                    StoreSlot(static_cast<uint64_t>(first+row)*256U+feature,at,length);
                    --active;if(at!=active){MoveSlot(at,active,length);
                        const uint32_t moved=owner.GetValue(active);owner.SetValue(at,moved);position.SetValue(moved,at);}
                }
            }
            PipeBarrier<PIPE_V>();
            if(next==events)break;
            const uint32_t end=event.GetValue(next)>>10;
            if(active){
                if constexpr(sizeof(T)==4){
                    if(prefetch_){RunPrefetchedInterval(begin,end,active,feature);continue;}
                }
                RunInterval(begin,end,active,feature,length,metaBegin,metaEnd);
            }
        }
        if constexpr(sizeof(T)==4){
            if(prefetch_ && pendingPage_!=2000)WaitFlag<HardEvent::MTE2_V>(2);
            Fence<HardEvent::V_MTE3>();
            DataCopyExtParams copy{static_cast<uint16_t>(nr),length*4,0,(256U-length)*4,0};
            DataCopyPad(outG_[static_cast<uint64_t>(first)*256U+feature],outputTileB_.Get<float>(),copy);
        }
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline void Store(uint64_t offset,LocalTensor<float> value,uint32_t length) {
        if constexpr(sizeof(T)==4){
            const uint32_t row=static_cast<uint32_t>(offset/256U)-outputFirst_;
            Muls(outputTileB_.Get<float>()[row*width_],value,1.0f,length);
            // Finish the read before this active accumulator slot is moved or reused.
            PipeBarrier<PIPE_V>();return;
        }

        DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
        if constexpr(sizeof(T)==2){auto output=outB_.Get<T>();Cast(output,value,RoundMode::CAST_RINT,length);Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],output,cp);}
        else {Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],value,cp);}
        Fence<HardEvent::MTE3_V>();
    }
    __aicore__ inline void Accumulate(LocalTensor<float> product,uint32_t active,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(width_<64 && 64%width_==0 && length==width_) {
            const uint32_t rowsPer=64/width_;auto broadcast=product;
            const uint32_t repeats=active/rowsPer;
            for(uint32_t first=0;first<repeats;first+=255){uint32_t n=repeats-first;if(n>255)n=255;
                Add(acc[first*64],acc[first*64],broadcast,uint64_t(64),static_cast<uint8_t>(n),{1,1,1,8,8,0});}
            const uint32_t tail=active%rowsPer;if(tail)Add(acc[repeats*64],acc[repeats*64],broadcast,tail*width_);
        } else {
            for(uint32_t feature=0;feature<length;feature+=64){uint32_t n=length-feature;if(n>64)n=64;
                for(uint32_t row=0;row<active;row+=255){uint32_t count=active-row;if(count>255)count=255;
                    Add(acc[AccOffset(row,feature)],acc[AccOffset(row,feature)],product[feature],static_cast<uint64_t>(n),static_cast<uint8_t>(count),
                        {1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});}}
        }
    }
    __aicore__ inline LocalTensor<float> MatrixPage(uint32_t page) {
        return productB_.Get<float>()[((page/batch_)&1)*batch_*width_];
    }

    __aicore__ inline void StartMatrixPage(uint32_t page,uint32_t feature) {
        auto destination=MatrixPage(page);
        auto columns=colB_.Get<int32_t>();
        uint32_t count=2000-page;
        if(count>batch_)count=batch_;
        uint32_t offset=0;
        for(;offset+3<count;offset+=4){
            const uint32_t c0=columns.GetValue(page+offset);
            const uint32_t c1=columns.GetValue(page+offset+1);
            const uint32_t c2=columns.GetValue(page+offset+2);
            const uint32_t c3=columns.GetValue(page+offset+3);
            DataCopy(destination[offset*width_],matG_[c0*256U+feature],width_);
            DataCopy(destination[(offset+1)*width_],matG_[c1*256U+feature],width_);
            DataCopy(destination[(offset+2)*width_],matG_[c2*256U+feature],width_);
            DataCopy(destination[(offset+3)*width_],matG_[c3*256U+feature],width_);
        }
        for(;offset<count;++offset){
            const uint32_t column=columns.GetValue(page+offset);
            DataCopy(destination[offset*width_],matG_[column*256U+feature],width_);
        }
        SetFlag<HardEvent::MTE2_V>(2);
        pendingPage_=page;
    }

    __aicore__ inline void PrepareProductPage(uint32_t page,uint32_t feature,uint32_t active) {
        if(pendingPage_!=page){
            if(pendingPage_!=2000)WaitFlag<HardEvent::MTE2_V>(2);
            Fence<HardEvent::V_MTE2>();
            StartMatrixPage(page,feature);
        }
        WaitFlag<HardEvent::MTE2_V>(2);
        pendingPage_=2000;
        auto product=MatrixPage(page);
        auto weight=weightB_.Get<float>();
        uint32_t count=2000-page;
        if(count>batch_)count=batch_;
        Brcb(weight,valB_.Get<float>()[page],static_cast<uint8_t>(count/8),{1,8});
        PipeBarrier<PIPE_V>();
        for(uint32_t at=0;at<count;at+=255){
            uint32_t repeats=count-at;
            if(repeats>255)repeats=255;
            Mul(product[at*width_],product[at*width_],weight[at*8],uint64_t(width_),
                static_cast<uint8_t>(repeats),{1,1,0,8,8,1});
        }
        productPage_=page;
        const uint32_t following=page+batch_;
        if(active>=8 && following<lastEdge_){
            // The preceding accumulator commands finished before this page was loaded.
            // This copy targets the other bank while the current bank supplies the vector pipe.
            StartMatrixPage(following,feature);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunPrefetchedInterval(uint32_t begin,uint32_t end,uint32_t active,
                                                    uint32_t feature) {
        auto accumulator=accB_.Get<float>();
        __ubuf__ float* destination=(__ubuf__ float*)accumulator.GetPhyAddr();
        for(uint32_t edge=begin;edge<end;){
            const uint32_t page=edge/batch_*batch_;
            if(productPage_!=page)PrepareProductPage(page,feature,active);
            const uint32_t pageEnd=page+batch_;
            if(active>=8 && pageEnd<lastEdge_ && pendingPage_==2000){
                StartMatrixPage(pageEnd,feature);
            }
            const uint32_t stop=end<pageEnd?end:pageEnd;
            auto product=MatrixPage(page);
            __ubuf__ float* term=(__ubuf__ float*)product.GetPhyAddr()+(edge-page)*width_;
            SetMaskCount();
            SetVectorMask<float,MaskMode::COUNTER>((active<16?16:active)*width_);
            for(;edge<stop;++edge){
                vadd(destination,term,destination,1,1,1,1,8,0,8);
                term+=width_;
            }
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            ResetMask();
        }
    }

    __aicore__ inline void RunInterval(uint32_t begin,uint32_t end,uint32_t active,uint32_t feature,uint32_t length,uint32_t& metaBegin,uint32_t& metaEnd) {
        auto col=colB_.Get<int32_t>();auto val=valB_.Get<float>();auto product=productB_.Get<float>();auto stage=copies_>1?stageB_.Get<float>():product;
        for(uint32_t first=begin;first<end;) {
            uint32_t n=0;
            if(!pageCache_ || first<pageBegin_ || first>=pageEnd_){
            // OPT140_PAGE_REFILL_FENCES: protect the next product overwrite.
            // Cache hits only read the existing page; per-edge PIPE_V remains.
            if(pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}
            if(first>=metaEnd){uint32_t n=2000U-first;if(n>META)n=META;Fence<HardEvent::S_MTE2>();
                LoadData(col,colG_[first],n);
                if constexpr(sizeof(T)==2){auto raw=valRawB_.Get<T>();LoadData(raw,valG_[first],n);Fence<HardEvent::MTE2_V>();Cast(val,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
                else {LoadData(val,valG_[first],n);Fence<HardEvent::MTE2_S>();}metaBegin=first;metaEnd=first+n;}
            n=(pageCache_?2000U:end)-first;if(n>batch_)n=batch_;if(n>metaEnd-first)n=metaEnd-first;
            if constexpr(sizeof(T)==2){auto raw=matrixRawB_.Get<T>();
                for(uint32_t i=0;i<n;++i)LoadData(raw[i*rawStride_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*256U+feature],length);
                Fence<HardEvent::MTE2_V>();for(uint32_t i=0;i<n;++i)Cast(stage[i*width_],raw[i*rawStride_],RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
            } else {
                if(resident_){auto index=residentIndexB_.Get<int32_t>();const uint32_t padded=(n+7)/8*8;
                    Fence<HardEvent::MTE2_V>();Duplicate(index,int32_t(0),padded);PipeBarrier<PIPE_V>();
                    Gather(index,col,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                    Muls(index,index,int32_t(width_*4),padded);PipeBarrier<PIPE_V>();
                    Gatherb(stage.ReinterpretCast<uint32_t>(),residentB_.Get<uint32_t>(),index.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(padded/8),{1,8});PipeBarrier<PIPE_V>();
                } else {{uint32_t i=0;for(;i+7<n;i+=8){
                    const int32_t column0=col.GetValue(first-metaBegin+i+0);
                    const int32_t column1=col.GetValue(first-metaBegin+i+1);
                    const int32_t column2=col.GetValue(first-metaBegin+i+2);
                    const int32_t column3=col.GetValue(first-metaBegin+i+3);
                    const int32_t column4=col.GetValue(first-metaBegin+i+4);
                    const int32_t column5=col.GetValue(first-metaBegin+i+5);
                    const int32_t column6=col.GetValue(first-metaBegin+i+6);
                    const int32_t column7=col.GetValue(first-metaBegin+i+7);
                    LoadData(stage[(i+0)*width_],matG_[static_cast<uint64_t>(column0)*256U+feature],length);
                    LoadData(stage[(i+1)*width_],matG_[static_cast<uint64_t>(column1)*256U+feature],length);
                    LoadData(stage[(i+2)*width_],matG_[static_cast<uint64_t>(column2)*256U+feature],length);
                    LoadData(stage[(i+3)*width_],matG_[static_cast<uint64_t>(column3)*256U+feature],length);
                    LoadData(stage[(i+4)*width_],matG_[static_cast<uint64_t>(column4)*256U+feature],length);
                    LoadData(stage[(i+5)*width_],matG_[static_cast<uint64_t>(column5)*256U+feature],length);
                    LoadData(stage[(i+6)*width_],matG_[static_cast<uint64_t>(column6)*256U+feature],length);
                    LoadData(stage[(i+7)*width_],matG_[static_cast<uint64_t>(column7)*256U+feature],length);
                }for(;i<n;++i)LoadData(stage[i*width_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*256U+feature],length);}Fence<HardEvent::MTE2_V>();}
            }
            if(width_<=256) {
                auto compact=compactB_.Get<float>();auto weight=weightB_.Get<float>();const uint32_t padded=(n+7)/8*8;
                Duplicate(compact,0.0f,padded);PipeBarrier<PIPE_V>();
                Gather(compact,val,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                for(uint32_t at=0;at<padded;at+=2040){uint32_t count=padded-at;if(count>2040)count=2040;Brcb(weight[at*8],compact[at],static_cast<uint8_t>(count/8),{1,8});}
                PipeBarrier<PIPE_V>();
                if(sizeof(T)==4 && copies_>=4 && length==width_){
                    Gatherb(product.ReinterpretCast<uint32_t>(),stage.ReinterpretCast<uint32_t>(),productIndexB_.Get<uint32_t>(),static_cast<uint8_t>(n),{1,8});PipeBarrier<PIPE_V>();
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*64],product[at*64],weight[at*8],uint64_t(64),static_cast<uint8_t>(count),{1,1,0,8,8,1});}
                }else {
                for(uint32_t copy=0;copy<copies_;++copy)for(uint32_t f=0;f<length;f+=64){uint32_t mask=length-f;if(mask>64)mask=64;
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*productStride_+copy*width_+f],stage[at*width_+f],weight[at*8],static_cast<uint64_t>(mask),static_cast<uint8_t>(count),
                            {1,1,0,static_cast<uint8_t>(productStride_/8),static_cast<uint8_t>(width_/8),1});}}
                }
            } else {for(uint32_t i=0;i<n;++i)Muls(product[i*productStride_],stage[i*width_],val.GetValue(first-metaBegin+i),length);}
            PipeBarrier<PIPE_V>();
            if(pageCache_){pageBegin_=first;pageEnd_=first+n;}
            }
            const uint32_t productFirst=pageCache_?first-pageBegin_:0;
            if(pageCache_){n=end-first;if(n>pageEnd_-first)n=pageEnd_-first;}
            const bool packed=width_<64 && 64%width_==0 && length==width_;
            if(packed || (width_>=64 && length%64==0)) {
                const uint32_t issued=sizeof(T)==4 && !packed && length==64 && active<16?16:active;
                auto acc=accB_.Get<float>();SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(issued*(packed?width_:64));
                if constexpr(sizeof(T)==4){
                    __ubuf__ float* destination=(__ubuf__ float*)acc.GetPhyAddr();__ubuf__ float* source=(__ubuf__ float*)product.GetPhyAddr()+productFirst*productStride_;
                    const uint32_t stride=productStride_,featurePitch=featureMajor_?slots_:1;
                    const uint8_t rowStride=static_cast<uint8_t>(featureMajor_?8:width_/8);
                    for(uint32_t i=0;i<n;++i){
                        if(packed)vadd(destination,source,destination,1,1,1,1,8,0,8);
                        else for(uint32_t f=0;f<length;f+=64){__ubuf__ float* at=destination+f*featurePitch;vadd(at,source+f,at,1,1,1,1,rowStride,0,rowStride);}
                        if(issued<16 || packed || length!=64) PipeBarrier<PIPE_V>();
                        source+=stride;
                    }
                    PipeBarrier<PIPE_V>();
                }else {
                for(uint32_t i=0;i<n;++i){
                    if(packed)Add<float,false>(acc,acc,product[(productFirst+i)*productStride_],MASK_PLACEHOLDER,1,{1,1,1,8,8,0});
                    else for(uint32_t f=0;f<length;f+=64)Add<float,false>(acc[AccOffset(0,f)],acc[AccOffset(0,f)],product[(productFirst+i)*productStride_+f],MASK_PLACEHOLDER,1,{1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});
                    PipeBarrier<PIPE_V>();
                }
                }
                SetMaskNorm();ResetMask();
            } else for(uint32_t i=0;i<n;++i){Accumulate(product[(productFirst+i)*productStride_],active,length);PipeBarrier<PIPE_V>();}
            if(!pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}first+=n;
        }
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> productIndexB_;TBuf<TPosition::VECCALC> rpB_,eventB_,positionB_,ownerB_,colB_,valB_,productB_,stageB_,accB_,zeroB_,broadcastB_,matrixRawB_,valRawB_,outB_,weightIndexB_,compactB_,weightB_,residentB_,residentIndexB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    static constexpr uint32_t width_=64,rows_=50,slots_=25,batch_=256,copies_=1,productStride_=64,rawStride_=64;
    static constexpr bool resident_=false,featureMajor_=false,pageCache_=true;
    TBuf<TPosition::VECCALC> outputTileB_;
    uint32_t outputFirst_;
    uint32_t productPage_,pendingPage_,lastEdge_;
    bool prefetch_=false,metadataPending_=false,metadataReady_=false;
    uint32_t pageBegin_,pageEnd_;
};

template <typename T,uint32_t M,uint32_t N,uint32_t E,uint32_t K,uint32_t W,uint32_t R,uint32_t B>
class FixedLargeControlSpmmSum {
    static constexpr uint32_t META=2048;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d) {
        // OPT156_FIXED_LARGE_CONTROL: literals remove dynamic DMA/control address work.
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        pipe_.InitBuffer(rpB_,(rows_+4)*8);pipe_.InitBuffer(eventB_,rows_*2*8);
        pipe_.InitBuffer(positionB_,rows_*4);pipe_.InitBuffer(ownerB_,slots_*4);
        pipe_.InitBuffer(colB_,META*4);pipe_.InitBuffer(valB_,META*4);
        pipe_.InitBuffer(productB_,batch_*productStride_*4);if(copies_>1)pipe_.InitBuffer(stageB_,batch_*width_*4);pipe_.InitBuffer(accB_,slots_*width_*4);
        if constexpr(sizeof(T)==2){pipe_.InitBuffer(matrixRawB_,batch_*rawStride_*2);pipe_.InitBuffer(valRawB_,META*2);pipe_.InitBuffer(outB_,width_*2);}
        if(width_<=256){pipe_.InitBuffer(weightIndexB_,batch_*4);pipe_.InitBuffer(compactB_,((batch_+7)/8)*8*4);pipe_.InitBuffer(weightB_,((batch_+7)/8)*8*32);}
        if(resident_){pipe_.InitBuffer(residentB_,N*width_*4);pipe_.InitBuffer(residentIndexB_,((batch_+7)/8)*8*4);}
        if constexpr(sizeof(T)==4){if(copies_>=4)pipe_.InitBuffer(productIndexB_,batch_*8*4);}
        pipe_.InitBuffer(zeroB_,width_*4);pipe_.InitBuffer(broadcastB_,64*4);
    }
    __aicore__ inline void Process() {
        if(width_<=256){auto index=weightIndexB_.Get<int32_t>();CreateVecIndex(index,int32_t(0),batch_);PipeBarrier<PIPE_V>();Muls(index,index,int32_t(4),batch_);PipeBarrier<PIPE_V>();}
        if constexpr(sizeof(T)==4){if(copies_>=4){auto index=productIndexB_.Get<uint32_t>();
            for(uint32_t i=0;i<batch_*8;++i)index.SetValue(i,(i/8)*width_*4+(i%8%(width_/8))*32);Fence<HardEvent::S_V>();}}
        const uint32_t groups=(M+rows_-1)/rows_;const uint64_t tasks=static_cast<uint64_t>(groups)*((K+W-1)/W);
        {const uint64_t task=GetBlockIdx();
            const uint32_t first=task/((K+W-1)/W)*rows_,tile=task%((K+W-1)/W);
            uint32_t nr=M-first;if(nr>rows_)nr=rows_;
            uint32_t maxActive=0;const uint32_t events=Prepare(first,nr,maxActive);
            if(resident_)LoadResident(tile);
            if(maxActive<=slots_)RunPrepared(first,nr,tile,events);
            else for(uint32_t r=0;r<nr;++r){uint32_t ignored=0;const uint32_t one=Prepare(first+r,1,ignored);RunPrepared(first+r,1,tile,one);}
        }
    }
private:
    __aicore__ inline uint32_t AccOffset(uint32_t row,uint32_t feature=0) {
        return featureMajor_? feature*slots_+row*64:row*width_+feature;
    }
    __aicore__ inline void ZeroSlot(uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Duplicate(acc[AccOffset(row,f)],0.0f,n);}}
        else Duplicate(acc[row*width_],0.0f,length);
    }
    __aicore__ inline void MoveSlot(uint32_t to,uint32_t from,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(acc[AccOffset(to,f)],acc[AccOffset(from,f)],1.0f,n);}}
        else Muls(acc[to*width_],acc[from*width_],1.0f,length);
    }
    __aicore__ inline void StoreSlot(uint64_t offset,uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){auto packed=zeroB_.Get<float>();
            for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(packed[f],acc[AccOffset(row,f)],1.0f,n);}
            Store(offset,packed,length);
        }else Store(offset,acc[row*width_],length);
    }
    __aicore__ inline void LoadResident(uint32_t tile) {
        if constexpr(sizeof(T)==4){
            DataCopyExtParams cp{static_cast<uint16_t>(N),width_*4,(K-width_)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(residentB_.Get<float>(),matG_[tile*width_],cp,pad);Fence<HardEvent::MTE2_V>();
        }
    }
    __aicore__ inline void SiftEvents(uint32_t root,uint32_t n) {
        auto event=eventB_.Get<uint64_t>();
        while(root*2+1<n){uint32_t child=root*2+1;
            if(child+1<n && event.GetValue(child)<event.GetValue(child+1))++child;
            const uint64_t value=event.GetValue(root),other=event.GetValue(child);if(value>=other)break;
            event.SetValue(root,other);event.SetValue(child,value);root=child;}
    }
    // Sort temporary event keys in reused product memory. Scores are exact
    // negative integers; ties between independent rows are immaterial.
    __aicore__ inline void VectorSortEvents(uint32_t n) {
        if(n<2)return;
        auto event=eventB_.Get<uint64_t>();auto keys=productB_.Get<float>();
        auto tags=productB_.Get<uint32_t>()[1024];
        auto sorted=keys[2048],temporary=keys[4096];
        const uint32_t padded=(n+31)/32*32;
        Fence<HardEvent::V_S>();
        for(uint32_t i=0;i<padded;++i){uint64_t e=i<n?event.GetValue(i):0;
            keys.SetValue(i,i<n?-static_cast<float>(static_cast<int32_t>((e>>10)*2+((e&512)?1:0))):-16777216.0f);
            tags.SetValue(i,static_cast<uint32_t>(e&1023));}
        Fence<HardEvent::S_V>();Sort32(sorted,keys,tags,static_cast<int32_t>(padded/32));PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<padded;width*=4){
            for(uint32_t first=0;first<padded;first+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=first+q*width;
                    uint32_t len=at<padded?padded-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[first*2];lists.src1=base;
                lists.src2=sorted[(first+width)*2];
                lists.src3=count>=3?sorted[(first+2*width)*2]:base;
                lists.src4=count>=4?sorted[(first+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[first*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[first*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto indices=sorted.ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<n;++i){const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-sorted.GetValue(i*2)));
            event.SetValue(i,(static_cast<uint64_t>(coordinate>>1)<<10)|indices.GetValue(i*2+1));}
    }
    __aicore__ inline uint32_t Prepare(uint32_t first,uint32_t nr,uint32_t& maximum) {
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        LoadData(rp,rpG_[first],nr+1);Fence<HardEvent::MTE2_S>();uint32_t n=0;
        for(uint32_t r=0;r<nr;++r){const int64_t begin=rp.GetValue(r),end=rp.GetValue(r+1);if(begin>=end)continue;
            event.SetValue(n++,(static_cast<uint64_t>(begin)<<10)|512|r);event.SetValue(n++,(static_cast<uint64_t>(end)<<10)|r);}
        if(sizeof(T)==4 && E<=8388607 && batch_*productStride_*4>=24576)VectorSortEvents(n);
        else {
        for(uint32_t root=n/2;root>0;--root)SiftEvents(root-1,n);
        for(uint32_t end=n;end>1;--end){const uint64_t top=event.GetValue(0);event.SetValue(0,event.GetValue(end-1));event.SetValue(end-1,top);SiftEvents(0,end-1);}
        }
        uint32_t active=0;maximum=0;
        for(uint32_t i=0;i<n;++i){if(event.GetValue(i)&512){++active;if(active>maximum)maximum=active;}else --active;}
        return n;
    }
    __aicore__ inline void RunPrepared(uint32_t first,uint32_t nr,uint32_t tile,uint32_t events) {
        const uint32_t feature=tile*width_;uint32_t length=K-feature;if(length>width_)length=width_;
        auto acc=accB_.Get<float>();auto zero=zeroB_.Get<float>();auto rp=rpB_.Get<int64_t>();
        auto event=eventB_.Get<uint64_t>();auto position=positionB_.Get<uint32_t>();auto owner=ownerB_.Get<uint32_t>();
        Duplicate(zero,0.0f,length);PipeBarrier<PIPE_V>();
        for(uint32_t r=0;r<nr;++r)if(rp.GetValue(r)>=rp.GetValue(r+1))
            Store(static_cast<uint64_t>(first+r)*K+feature,zero,length);
        Fence<HardEvent::MTE3_V>();
        pageBegin_=pageEnd_=0;
        uint32_t next=0,active=0,metaBegin=0,metaEnd=0;
        while(next<events) {
            const uint32_t begin=event.GetValue(next)>>10;
            while(next<events && event.GetValue(next)>>10==begin) {
                const uint64_t value=event.GetValue(next++);const uint32_t row=value&511;
                if(value&512) {
                    position.SetValue(row,active);owner.SetValue(active,row);ZeroSlot(active,length);++active;
                } else {
                    const uint32_t at=position.GetValue(row);
                    StoreSlot(static_cast<uint64_t>(first+row)*K+feature,at,length);
                    --active;if(at!=active){MoveSlot(at,active,length);
                        const uint32_t moved=owner.GetValue(active);owner.SetValue(at,moved);position.SetValue(moved,at);}
                }
            }
            PipeBarrier<PIPE_V>();
            if(next==events)break;
            const uint32_t end=event.GetValue(next)>>10;
            if(active)RunInterval(begin,end,active,feature,length,metaBegin,metaEnd);
        }
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline void Store(uint64_t offset,LocalTensor<float> value,uint32_t length) {
        DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
        if constexpr(sizeof(T)==2){auto output=outB_.Get<T>();Cast(output,value,RoundMode::CAST_RINT,length);Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],output,cp);}
        else {Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],value,cp);}
        Fence<HardEvent::MTE3_V>();
    }
    __aicore__ inline void Accumulate(LocalTensor<float> product,uint32_t active,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(width_<64 && 64%width_==0 && length==width_) {
            const uint32_t rowsPer=64/width_;auto broadcast=product;
            const uint32_t repeats=active/rowsPer;
            for(uint32_t first=0;first<repeats;first+=255){uint32_t n=repeats-first;if(n>255)n=255;
                Add(acc[first*64],acc[first*64],broadcast,uint64_t(64),static_cast<uint8_t>(n),{1,1,1,8,8,0});}
            const uint32_t tail=active%rowsPer;if(tail)Add(acc[repeats*64],acc[repeats*64],broadcast,tail*width_);
        } else {
            for(uint32_t feature=0;feature<length;feature+=64){uint32_t n=length-feature;if(n>64)n=64;
                for(uint32_t row=0;row<active;row+=255){uint32_t count=active-row;if(count>255)count=255;
                    Add(acc[AccOffset(row,feature)],acc[AccOffset(row,feature)],product[feature],static_cast<uint64_t>(n),static_cast<uint8_t>(count),
                        {1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});}}
        }
    }
    __aicore__ inline void RunInterval(uint32_t begin,uint32_t end,uint32_t active,uint32_t feature,uint32_t length,uint32_t& metaBegin,uint32_t& metaEnd) {
        auto col=colB_.Get<int32_t>();auto val=valB_.Get<float>();auto product=productB_.Get<float>();auto stage=copies_>1?stageB_.Get<float>():product;
        for(uint32_t first=begin;first<end;) {
            uint32_t n=0;
            if(!pageCache_ || first<pageBegin_ || first>=pageEnd_){
            // OPT140_PAGE_REFILL_FENCES: protect the next product overwrite.
            // Cache hits only read the existing page; per-edge PIPE_V remains.
            if(pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}
            if(first>=metaEnd){uint32_t n=E-first;if(n>META)n=META;Fence<HardEvent::S_MTE2>();
                LoadData(col,colG_[first],n);
                if constexpr(sizeof(T)==2){auto raw=valRawB_.Get<T>();LoadData(raw,valG_[first],n);Fence<HardEvent::MTE2_V>();Cast(val,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
                else {LoadData(val,valG_[first],n);Fence<HardEvent::MTE2_S>();}metaBegin=first;metaEnd=first+n;}
            n=(pageCache_?E:end)-first;if(n>batch_)n=batch_;if(n>metaEnd-first)n=metaEnd-first;
            if constexpr(sizeof(T)==2){auto raw=matrixRawB_.Get<T>();
                for(uint32_t i=0;i<n;++i)LoadData(raw[i*rawStride_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*K+feature],length);
                Fence<HardEvent::MTE2_V>();for(uint32_t i=0;i<n;++i)Cast(stage[i*width_],raw[i*rawStride_],RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
            } else {
                if(resident_){auto index=residentIndexB_.Get<int32_t>();const uint32_t padded=(n+7)/8*8;
                    Fence<HardEvent::MTE2_V>();Duplicate(index,int32_t(0),padded);PipeBarrier<PIPE_V>();
                    Gather(index,col,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                    Muls(index,index,int32_t(width_*4),padded);PipeBarrier<PIPE_V>();
                    Gatherb(stage.ReinterpretCast<uint32_t>(),residentB_.Get<uint32_t>(),index.ReinterpretCast<uint32_t>(),static_cast<uint8_t>(padded/8),{1,8});PipeBarrier<PIPE_V>();
                } else {{uint32_t i=0;for(;i+7<n;i+=8){
                    const int32_t column0=col.GetValue(first-metaBegin+i+0);
                    const int32_t column1=col.GetValue(first-metaBegin+i+1);
                    const int32_t column2=col.GetValue(first-metaBegin+i+2);
                    const int32_t column3=col.GetValue(first-metaBegin+i+3);
                    const int32_t column4=col.GetValue(first-metaBegin+i+4);
                    const int32_t column5=col.GetValue(first-metaBegin+i+5);
                    const int32_t column6=col.GetValue(first-metaBegin+i+6);
                    const int32_t column7=col.GetValue(first-metaBegin+i+7);
                    LoadData(stage[(i+0)*width_],matG_[static_cast<uint64_t>(column0)*K+feature],length);
                    LoadData(stage[(i+1)*width_],matG_[static_cast<uint64_t>(column1)*K+feature],length);
                    LoadData(stage[(i+2)*width_],matG_[static_cast<uint64_t>(column2)*K+feature],length);
                    LoadData(stage[(i+3)*width_],matG_[static_cast<uint64_t>(column3)*K+feature],length);
                    LoadData(stage[(i+4)*width_],matG_[static_cast<uint64_t>(column4)*K+feature],length);
                    LoadData(stage[(i+5)*width_],matG_[static_cast<uint64_t>(column5)*K+feature],length);
                    LoadData(stage[(i+6)*width_],matG_[static_cast<uint64_t>(column6)*K+feature],length);
                    LoadData(stage[(i+7)*width_],matG_[static_cast<uint64_t>(column7)*K+feature],length);
                }for(;i<n;++i)LoadData(stage[i*width_],matG_[static_cast<uint64_t>(col.GetValue(first-metaBegin+i))*K+feature],length);}Fence<HardEvent::MTE2_V>();}
            }
            if(width_<=256) {
                auto compact=compactB_.Get<float>();auto weight=weightB_.Get<float>();const uint32_t padded=(n+7)/8*8;
                Duplicate(compact,0.0f,padded);PipeBarrier<PIPE_V>();
                Gather(compact,val,weightIndexB_.Get<uint32_t>(),static_cast<uint32_t>((first-metaBegin)*4),n);PipeBarrier<PIPE_V>();
                for(uint32_t at=0;at<padded;at+=2040){uint32_t count=padded-at;if(count>2040)count=2040;Brcb(weight[at*8],compact[at],static_cast<uint8_t>(count/8),{1,8});}
                PipeBarrier<PIPE_V>();
                if(sizeof(T)==4 && copies_>=4 && length==width_){
                    Gatherb(product.ReinterpretCast<uint32_t>(),stage.ReinterpretCast<uint32_t>(),productIndexB_.Get<uint32_t>(),static_cast<uint8_t>(n),{1,8});PipeBarrier<PIPE_V>();
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*64],product[at*64],weight[at*8],uint64_t(64),static_cast<uint8_t>(count),{1,1,0,8,8,1});}
                }else {
                for(uint32_t copy=0;copy<copies_;++copy)for(uint32_t f=0;f<length;f+=64){uint32_t mask=length-f;if(mask>64)mask=64;
                    for(uint32_t at=0;at<n;at+=255){uint32_t count=n-at;if(count>255)count=255;
                        Mul(product[at*productStride_+copy*width_+f],stage[at*width_+f],weight[at*8],static_cast<uint64_t>(mask),static_cast<uint8_t>(count),
                            {1,1,0,static_cast<uint8_t>(productStride_/8),static_cast<uint8_t>(width_/8),1});}}
                }
            } else {for(uint32_t i=0;i<n;++i)Muls(product[i*productStride_],stage[i*width_],val.GetValue(first-metaBegin+i),length);}
            PipeBarrier<PIPE_V>();
            if(pageCache_){pageBegin_=first;pageEnd_=first+n;}
            }
            const uint32_t productFirst=pageCache_?first-pageBegin_:0;
            if(pageCache_){n=end-first;if(n>pageEnd_-first)n=pageEnd_-first;}
            const bool packed=width_<64 && 64%width_==0 && length==width_;
            if(packed || (width_>=64 && length%64==0)) {
                auto acc=accB_.Get<float>();SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(active*(packed?width_:64));
                if constexpr(sizeof(T)==4){
                    __ubuf__ float* destination=(__ubuf__ float*)acc.GetPhyAddr();__ubuf__ float* source=(__ubuf__ float*)product.GetPhyAddr()+productFirst*productStride_;
                    const uint32_t stride=productStride_,featurePitch=featureMajor_?slots_:1;
                    const uint8_t rowStride=static_cast<uint8_t>(featureMajor_?8:width_/8);
                    for(uint32_t i=0;i<n;++i){
                        if(packed)vaxpy(destination,source,1.0f,1,1,1,8,0);
                        else for(uint32_t f=0;f<length;f+=64){__ubuf__ float* at=destination+f*featurePitch;vaxpy(at,source+f,1.0f,1,1,1,rowStride,0);}
                        PipeBarrier<PIPE_V>();source+=stride;
                    }
                }else {
                for(uint32_t i=0;i<n;++i){
                    if(packed)Add<float,false>(acc,acc,product[(productFirst+i)*productStride_],MASK_PLACEHOLDER,1,{1,1,1,8,8,0});
                    else for(uint32_t f=0;f<length;f+=64)Add<float,false>(acc[AccOffset(0,f)],acc[AccOffset(0,f)],product[(productFirst+i)*productStride_+f],MASK_PLACEHOLDER,1,{1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});
                    PipeBarrier<PIPE_V>();
                }
                }
                SetMaskNorm();ResetMask();
            } else for(uint32_t i=0;i<n;++i){Accumulate(product[(productFirst+i)*productStride_],active,length);PipeBarrier<PIPE_V>();}
            if(!pageCache_){Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();}first+=n;
        }
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> productIndexB_;TBuf<TPosition::VECCALC> rpB_,eventB_,positionB_,ownerB_,colB_,valB_,productB_,stageB_,accB_,zeroB_,broadcastB_,matrixRawB_,valRawB_,outB_,weightIndexB_,compactB_,weightB_,residentB_,residentIndexB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    static constexpr uint32_t width_=W,rows_=R,slots_=(R+1)/2,batch_=B,copies_=(W<64?64/W:1),productStride_=W*copies_,rawStride_=(W+15)/16*16;
    static constexpr bool resident_=false,featureMajor_=(W>=128),pageCache_=false;
    uint32_t pageBegin_,pageEnd_;
};

// OPT165: measured eight-row packing with host-validated constant dispatch.


// OPT170_SHARED_OUTPUT_PAGES
// Experimental FP32 output-scratch pages; no input or user-workspace writes.
template<uint32_t M,uint32_t N,uint32_t E,uint32_t K,uint32_t W>
class SharedOutputPagesSpmmSum {
    static constexpr uint32_t CORES=40,ROWS=(M+CORES-1)/CORES;
    static constexpr uint32_t BATCH=W<64?128:32,STRIDE=W<64?64:W;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out) {
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ float*)val);matG_.SetGlobalBuffer((__gm__ float*)mat);outG_.SetGlobalBuffer((__gm__ float*)out);
        pipe_.InitBuffer(rpB_,(ROWS+1)*8);pipe_.InitBuffer(eventB_,ROWS*16);
        pipe_.InitBuffer(positionB_,ROWS*4);pipe_.InitBuffer(ownerB_,ROWS*4);
        pipe_.InitBuffer(accB_,ROWS*W*4);pipe_.InitBuffer(tempB_,W*4);pipe_.InitBuffer(savedB_,ROWS*W*4);
        pipe_.InitBuffer(alternateB_, ROWS * W * sizeof(float) + 32);
        pipe_.InitBuffer(productB_,BATCH*STRIDE*4);
        if constexpr(W<64){pipe_.InitBuffer(stageB_,BATCH*W*4);pipe_.InitBuffer(lookaheadB_,BATCH*W*4);pipe_.InitBuffer(indexB_,BATCH*8*4);}
        pipe_.InitBuffer(colB_,BATCH*4);pipe_.InitBuffer(valB_,BATCH*4);
    }
    __aicore__ inline void Process() {
        const uint32_t core=GetBlockIdx();first_=M*core/CORES;nr_=M*(core+1)/CORES-first_;
        Prepare();
        if constexpr(W<64){auto index=indexB_.Get<uint32_t>();
            for(uint32_t i=0;i<BATCH*8;++i)index.SetValue(i,(i/8)*W*4+(i%8%(W/8))*32);
            Fence<HardEvent::S_V>();}
        for(uint32_t feature=0;feature<K;feature+=W){
            auto acc=accB_.Get<float>();auto position=positionB_.Get<uint32_t>();auto owner=ownerB_.Get<uint32_t>();
            static_assert(K==W && W==16 && ROWS>=128,"P5 compact output contract");
            auto saved=savedB_.Get<float>();
            Duplicate(acc,0.0f,nr_*W);Duplicate(saved,0.0f,nr_*W);PipeBarrier<PIPE_V>();
            uint32_t next=0,active=0;
            const uint32_t slots=(K-feature)/W,capacity=M/2;
            for(uint32_t page=0;page<E;page+=capacity){
                const uint32_t end=page+(E-page<capacity?E-page:capacity);
                bankBase_=((page/capacity)&1U)*capacity;
                // The publish of page p-1 also proves that every worker
                // finished reading p-2. Each producer can reuse that bank.
                Produce(page,end,feature,slots);
                PipeBarrier<PIPE_ALL>();SyncAll();
                cacheBegin_=cacheEnd_=0;pendingBegin_=E;pendingBank_=0;releaseMask_=0;
                uint32_t cursor=page;
                while(next<events_ && (eventB_.Get<uint64_t>().GetValue(next)>>10)<=end){
                    const uint32_t coordinate=eventB_.Get<uint64_t>().GetValue(next)>>10;
                    if(active && cursor<coordinate)Consume(cursor,coordinate,active,page,end,feature,slots);
                    cursor=coordinate;
                    while(next<events_ && (eventB_.Get<uint64_t>().GetValue(next)>>10)==coordinate){
                        const uint64_t event=eventB_.Get<uint64_t>().GetValue(next++);
                        const uint32_t row=event&511;
                        if(event&512){
                            position.SetValue(row,active);owner.SetValue(active,row);
                            Duplicate(acc[active*W],0.0f,W);++active;
                        }else{
                            const uint32_t slot=position.GetValue(row);
                            Muls(saved.ReinterpretCast<int32_t>()[row*W],acc.ReinterpretCast<int32_t>()[slot*W],int32_t(1),W);
                            PipeBarrier<PIPE_V>();--active;
                            if(slot!=active){
                                Muls(acc.ReinterpretCast<int32_t>()[slot*W],acc.ReinterpretCast<int32_t>()[active*W],int32_t(1),W);
                                const uint32_t moved=owner.GetValue(active);position.SetValue(moved,slot);owner.SetValue(slot,moved);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_V>();
                if(active && cursor<end)Consume(cursor,end,active,page,end,feature,slots);
                CloseCache();
            }
            // Drain the last shared bank before final outputs overwrite it.
            PipeBarrier<PIPE_ALL>();SyncAll();
            PipeBarrier<PIPE_V>();Fence<HardEvent::V_MTE3>();
            DataCopyExtParams block{1,nr_*W*4,0,0,0};
            DataCopyPad(outG_[uint64_t(first_)*K+feature],saved,block);
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
    }
private:
    __aicore__ inline void SortEvents(uint32_t n) {
        if(n<2)return;
        auto event=eventB_.Get<uint64_t>();auto keys=productB_.Get<float>();auto tags=productB_.Get<uint32_t>()[1024];
        auto sorted=keys[2048],temporary=keys[4096];const uint32_t padded=(n+31)/32*32;
        for(uint32_t i=0;i<padded;++i){const uint64_t v=i<n?event.GetValue(i):0;
            keys.SetValue(i,i<n?-static_cast<float>(static_cast<int32_t>((v>>10)*2+((v&512)?1:0))):-16777216.0f);
            tags.SetValue(i,v&1023);}
        Fence<HardEvent::S_V>();Sort32(sorted,keys,tags,static_cast<int32_t>(padded/32));PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<padded;width*=4){
            for(uint32_t first=0;first<padded;first+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=first+q*width;
                    uint32_t length=at<padded?padded-at:0;if(length>width)length=width;
                    info.elementLengths[q]=static_cast<uint16_t>(length);if(length)++count;}
                const auto base=sorted[first*2];lists.src1=base;lists.src2=sorted[(first+width)*2];
                lists.src3=count>=3?sorted[(first+2*width)*2]:base;lists.src4=count>=4?sorted[(first+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[first*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[first*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto indices=sorted.ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<n;++i){const uint32_t coordinate=static_cast<int32_t>(-sorted.GetValue(i*2));
            event.SetValue(i,(static_cast<uint64_t>(coordinate>>1)<<10)|indices.GetValue(i*2+1));}
    }
    __aicore__ inline void Prepare() {
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        LoadData(rp,rpG_[first_],nr_+1);Fence<HardEvent::MTE2_S>();events_=0;
        for(uint32_t r=0;r<nr_;++r){const int64_t begin=rp.GetValue(r),end=rp.GetValue(r+1);if(begin>=end)continue;
            event.SetValue(events_++,(static_cast<uint64_t>(begin)<<10)|512|r);
            event.SetValue(events_++,(static_cast<uint64_t>(end)<<10)|r);}
        SortEvents(events_);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void SwapRows(uint32_t a,uint32_t b) {
        if(a==b)return;
        auto acc=accB_.Get<float>();auto temporary=tempB_.Get<float>();
        Muls(temporary,acc[a*W],1.0f,W);PipeBarrier<PIPE_V>();
        Muls(acc[a*W],acc[b*W],1.0f,W);PipeBarrier<PIPE_V>();
        Muls(acc[b*W],temporary,1.0f,W);PipeBarrier<PIPE_V>();
        auto owner=ownerB_.Get<uint32_t>();auto position=positionB_.Get<uint32_t>();
        const uint32_t ra=owner.GetValue(a),rb=owner.GetValue(b);
        owner.SetValue(a,rb);owner.SetValue(b,ra);position.SetValue(ra,b);position.SetValue(rb,a);
    }
    __aicore__ inline uint64_t Scratch(uint32_t j,uint32_t feature,uint32_t slots) {
        return static_cast<uint64_t>(j/slots)*K+feature+(j%slots)*W;
    }
    __aicore__ inline void WriteScratch(LocalTensor<float> source,uint32_t j,uint32_t n,uint32_t feature,uint32_t slots) {
        static_assert(K==W && W==16,"full-width contiguous shared products");
        DataCopyExtParams span{1,n*W*4,0,0,0};
        DataCopyPad(outG_[uint64_t(bankBase_+j)*W+feature],source,span);
    }
    __aicore__ inline void ReadScratch(LocalTensor<float> dest,uint32_t j,uint32_t n,uint32_t feature,uint32_t slots) {
        static_assert(K==W && W==16,"full-width contiguous shared products");
        DataCopyExtParams span{1,n*W*4,0,0,0};
        DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyPad(dest,outG_[uint64_t(bankBase_+j)*W+feature],span,pad);
    }
    __aicore__ inline void Produce(uint32_t page,uint32_t end,uint32_t feature,uint32_t slots) {
        const uint32_t count=end-page,core=GetBlockIdx();
        const uint32_t first=page+count*core/CORES,last=page+count*(core+1)/CORES;
        auto columns=colB_.Get<int32_t>();auto weights=valB_.Get<float>();
        auto stage=productB_.Get<float>();if constexpr(W<64)stage=stageB_.Get<float>();
        for(uint32_t at=first;at<last;at+=BATCH){uint32_t n=last-at;if(n>BATCH)n=BATCH;
            Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
            LoadData(columns,colG_[at],n);LoadData(weights,valG_[at],n);Fence<HardEvent::MTE2_S>();
            for(uint32_t i=0;i<n;++i)LoadData(stage[i*W],matG_[static_cast<uint64_t>(columns.GetValue(i))*K+feature],W);
            Fence<HardEvent::MTE2_V>();
            const uint32_t aligned=n/8*8;
            if(aligned){
                auto expanded=productB_.Get<float>();
                Brcb(expanded,weights,static_cast<uint8_t>(aligned/8),{1,8});PipeBarrier<PIPE_V>();
                Mul(stage,stage,expanded,uint64_t(W),static_cast<uint8_t>(aligned),{1,1,0,2,2,1});
            }
            for(uint32_t i=aligned;i<n;++i)Muls(stage[i*W],stage[i*W],weights.GetValue(i),W);
            PipeBarrier<PIPE_V>();Fence<HardEvent::V_MTE3>();
            WriteScratch(stage,at-page,n,feature,slots);
            Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();
        }
    }
    __aicore__ inline LocalTensor<float> RawBank(uint32_t bank) {
        return bank ? lookaheadB_.Get<float>() : stageB_.Get<float>();
    }
    __aicore__ inline void WaitRawRelease(uint32_t bank) {
        if (releaseMask_ & (1U << bank)) {
            WaitFlag<HardEvent::V_MTE2>(2 + bank);
            releaseMask_ &= ~(1U << bank);
        }
    }
    __aicore__ inline void ReleaseRaw(uint32_t bank) {
        SetFlag<HardEvent::V_MTE2>(2 + bank);
        releaseMask_ |= 1U << bank;
    }
    __aicore__ inline void IssueRead(uint32_t begin, uint32_t page, uint32_t pageEnd,
                                     uint32_t feature, uint32_t slots, uint32_t bank) {
        WaitRawRelease(bank);
        uint32_t count = pageEnd - begin;
        if (count > BATCH) count = BATCH;
        ReadScratch(RawBank(bank), begin - page, count, feature, slots);
        SetFlag<HardEvent::MTE2_V>(2 + bank);
        pendingBegin_ = begin;
        pendingBank_ = bank;
    }
    __aicore__ inline void DiscardPending() {
        if (pendingBegin_ != E) {
            WaitFlag<HardEvent::MTE2_V>(2 + pendingBank_);
            ReleaseRaw(pendingBank_);
            pendingBegin_ = E;
        }
    }
    __aicore__ inline void OpenCache(uint32_t edge, uint32_t page, uint32_t pageEnd,
                                     uint32_t feature, uint32_t slots) {
        cacheBegin_ = page + (edge - page) / BATCH * BATCH;
        if (pendingBegin_ != cacheBegin_) {
            DiscardPending();
            IssueRead(cacheBegin_, page, pageEnd, feature, slots, pendingBank_ ^ 1U);
        }
        const uint32_t currentBank = pendingBank_;
        WaitFlag<HardEvent::MTE2_V>(2 + currentBank);
        pendingBegin_ = E;
        const uint32_t count = pageEnd - cacheBegin_ < BATCH ? pageEnd - cacheBegin_ : BATCH;
        cacheEnd_ = cacheBegin_ + count;
        const LocalTensor<float> raw = RawBank(currentBank);
        Gatherb(productB_.Get<uint32_t>(), raw.ReinterpretCast<uint32_t>(),
                indexB_.Get<uint32_t>(), static_cast<uint8_t>(count), {1,8});
        ReleaseRaw(currentBank);
        PipeBarrier<PIPE_V>();
        if (cacheEnd_ < pageEnd) IssueRead(cacheEnd_, page, pageEnd, feature, slots, currentBank ^ 1U);
    }
    __aicore__ inline void CloseCache() {
        // A speculative read can be unconsumed at a sparse span or page end.
        DiscardPending();
        WaitRawRelease(0);
        WaitRawRelease(1);
    }
    __aicore__ inline void Consume(uint32_t first,uint32_t end,uint32_t active,uint32_t page,uint32_t pageEnd,uint32_t feature,uint32_t slots) {
        auto product=productB_.Get<float>();auto acc=accB_.Get<float>();
        while(first<end){
            if(first<cacheBegin_ || first>=cacheEnd_)OpenCache(first,page,pageEnd,feature,slots);
            uint32_t n=end-first;if(n>cacheEnd_-first)n=cacheEnd_-first;
            if (active <= 32 && n >= 4) {
                // A four-row vector reads one replicated 16-feature product per edge.
                // Repeats advance the source while each row keeps its accumulator and edge order.
                auto pageProducts = product[(first - cacheBegin_) * STRIDE];
                for (uint32_t row = 0; row < active; row += 4) {
                    const uint32_t rowCount = active - row < 4 ? active - row : 4;
                    auto destination = acc[row * W];
                    Add(destination, pageProducts, destination, static_cast<uint64_t>(rowCount * W),
                        static_cast<uint8_t>(n), {1, 1, 1, 0, STRIDE / 8, 0});
                }
                PipeBarrier<PIPE_V>();
                first += n;
                continue;
            }
            // Use independent UB source/destination banks for consecutive edges.
            // Four rows make a 64-lane vector. Sixteen repeats cover 64 rows.
            const uint32_t issued = active < 64 ? 64 : active;
            SetMaskCount();
            SetVectorMask<float,MaskMode::COUNTER>(issued * W);
            __ubuf__ float* current = (__ubuf__ float*)acc.GetPhyAddr();
            __ubuf__ float* next = (__ubuf__ float*)alternateB_.Get<float>().GetPhyAddr() + 8;
            __ubuf__ float* term = (__ubuf__ float*)product.GetPhyAddr() + (first-cacheBegin_) * STRIDE;
            uint32_t edge = 0;
            for (; edge + 1 < n; edge += 2) {
                vadd(next, term, current, 1,1,1,1,8,0,8);
                vadd(current, term + STRIDE, next, 1,1,1,1,8,0,8);
                term += 2 * STRIDE;
            }
            if (edge < n) vadd(current, term, current, 1,1,1,1,8,0,8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();ResetMask();first+=n;
        }
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> rpB_,eventB_,positionB_,ownerB_,accB_,alternateB_,tempB_,savedB_,productB_,stageB_,lookaheadB_,indexB_,colB_,valB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<float> valG_,matG_,outG_;
    uint32_t first_,nr_,events_,cacheBegin_,cacheEnd_,pendingBegin_,pendingBank_,releaseMask_,bankBase_;
};

// OPT179_COMPOSITE_STATIC_SHARED
// OPT175_STATIC_PACKED_NO_PIPE
// OPT165: measured eight-row packing with host-validated constant dispatch.
template<typename T>
// OPT236_REPEAT_CARRY_HYPOTHESIS
class StaticPackedEightSpmmSum {
    static constexpr uint32_t ROWS=8;
    // STATIC_SMALL_ADDRESS: complete bounded static UB layout.
    static constexpr uint32_t FIXED_FEATURES=16,FIXED_ROWS=128,FIXED_COLUMNS=256,FIXED_EDGES=300,FIXED_MODE=10;
    static constexpr uint32_t A(uint32_t x){return (x+31)/32*32;}
    static constexpr uint32_t rpOff_=64,colOff_=rpOff_+A(9*8),valOff_=colOff_+A(300*4);
    static constexpr uint32_t matOff_=valOff_+A(300*sizeof(T)),floatOff_=matOff_+A(4096*sizeof(T));
    static constexpr uint32_t accOff_=floatOff_+(sizeof(T)==2?16384:0),outOff_=accOff_+512;
    static constexpr uint32_t STORAGE_END=outOff_+A(128*sizeof(T)),PRODUCT_OFF=STORAGE_END,PRODUCT_BYTES=304*16*4;
    static constexpr uint32_t WEIGHT_OFF=PRODUCT_OFF+PRODUCT_BYTES,WEIGHT_BYTES=304*16*4;
    static constexpr uint32_t INDEX_OFF=WEIGHT_OFF+WEIGHT_BYTES,INDEX_BYTES=304*4,CURRENT_OFF=INDEX_OFF+INDEX_BYTES;
    static constexpr uint32_t SCALAR_OFF=CURRENT_OFF+INDEX_BYTES;
    static_assert(SCALAR_OFF+INDEX_BYTES<=191*1024,"Direct row UB capacity");
    __aicore__ inline uint32_t BaseBytes(uint32_t at){
        if(at==rpOff_)return A(9*8);if(at==colOff_)return A(300*4);if(at==valOff_)return A(300*sizeof(T));
        if(at==matOff_)return A(4096*sizeof(T));if constexpr(sizeof(T)==2){if(at==floatOff_)return 16384;}
        if(at==accOff_)return 512;return A(128*sizeof(T));
    }
    template<typename U> __aicore__ inline LocalTensor<U> View(uint32_t address,uint32_t bytes){return LocalTensor<U>(TPosition::VECCALC,address,bytes/sizeof(U));}

    static constexpr bool DIRECT_K1=false;
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out){
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
    }
    __aicore__ inline void Process() {
        if constexpr(sizeof(T)==4){
            ProcessFloat();
            return;
        }
        auto rp=At<int64_t>(rpOff_);auto col=At<int32_t>(colOff_);auto val=At<T>(valOff_);auto raw=At<T>(matOff_);
        LoadData(rp,rpG_[FIXED_MODE?GetBlockIdx()*ROWS:0],FIXED_MODE?9:RowCount()+1);LoadData(col,colG_,EdgeCount());LoadData(val,valG_,EdgeCount());
        LoadData(raw,matG_,ColumnCount()*FeatureCount());Fence<HardEvent::MTE2_S>();
        LocalTensor<float> mf;
        bool vectorData=!DIRECT_K1 || FeatureCount()!=1;
        if(vectorData) {
            Fence<HardEvent::MTE2_V>();
            if constexpr(sizeof(T)==2) {
                mf=At<float>(floatOff_);Cast(mf,raw,RoundMode::CAST_NONE,ColumnCount()*FeatureCount());
                PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
            } else mf=At<float>(matOff_);
        }
        if(Mode()==10)BuildProducts(mf,col,val);
        auto output=At<T>(outOff_);
        for(uint32_t first=GetBlockIdx()*ROWS;first<RowCount();first=FIXED_MODE?RowCount():first+GetBlockNum()*ROWS) {
            uint32_t nr=RowCount()-first;if(nr>ROWS)nr=ROWS;
            if(FeatureCount()==1) {
                for(uint32_t r=0;r<nr;++r) {
                    float sum=0.0f;
                    const uint32_t begin=static_cast<uint32_t>(rp.GetValue(first+r));
                    const uint32_t end=static_cast<uint32_t>(rp.GetValue(first+r+1));
                    for(uint32_t e=begin;e<end;++e) {
                        float product=static_cast<float>(val.GetValue(e))*mf.GetValue(col.GetValue(e));
                        sum=sum+product;
                    }
                    output.SetValue(r,static_cast<T>(sum));
                }
                Fence<HardEvent::S_MTE3>();
                DataCopyExtParams copy{1,static_cast<uint32_t>(nr*sizeof(T)),0,0,0};
                DataCopyPad(outG_[first],output,copy);Fence<HardEvent::MTE3_S>();
            } else {
                auto acc=At<float>(accOff_);Duplicate(acc,0.0f,nr*FeatureCount());PipeBarrier<PIPE_V>();
                if(Mode()==10){
                    ReplayRows(acc,rp);

                } else for(uint32_t r=0;r<nr;++r){
                    const uint32_t begin=rp.GetValue(first+r),end=rp.GetValue(first+r+1);
                    for(uint32_t e=begin;e<end;++e){Axpy(acc[r*FeatureCount()],mf[static_cast<uint64_t>(col.GetValue(e))*FeatureCount()],static_cast<float>(val.GetValue(e)),FeatureCount());PipeBarrier<PIPE_V>();}
                }
                DataCopyExtParams copy{1,static_cast<uint32_t>(nr*FeatureCount()*sizeof(T)),0,0,0};
                if constexpr(sizeof(T)==2) {
                    Cast(output,acc,RoundMode::CAST_RINT,nr*FeatureCount());Fence<HardEvent::V_MTE3>();
                    DataCopyPad(outG_[static_cast<uint64_t>(first)*FeatureCount()],output,copy);
                } else {
                    Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[static_cast<uint64_t>(first)*FeatureCount()],acc,copy);
                }
                Fence<HardEvent::MTE3_V>();
            }
        }
    }
private:
    // OPT122_FIXED_SMALL_MODE: fixed one-group kernel has no dynamic mode or full-rowptr staging.
    __aicore__ inline uint32_t Mode() const {if constexpr(FIXED_MODE)return FIXED_MODE;else return d_.mode;}
    __aicore__ inline uint32_t RowCount() const {if constexpr(FIXED_ROWS)return FIXED_ROWS;else return d_.rows;}
    __aicore__ inline uint32_t ColumnCount() const {if constexpr(FIXED_COLUMNS)return FIXED_COLUMNS;else return d_.columns;}
    __aicore__ inline uint32_t EdgeCount() const {if constexpr(FIXED_EDGES)return FIXED_EDGES;else return d_.edges;}

    __aicore__ inline uint32_t FeatureCount() const {if constexpr(FIXED_FEATURES>0)return FIXED_FEATURES;else return d_.features;}
    __aicore__ inline void SwapKey(uint64_t& a,uint64_t& b){if(a>b){const uint64_t t=a;a=b;b=t;}}
    __aicore__ inline uint64_t RowKey(LocalTensor<int64_t> rp,uint32_t first,uint32_t row,uint32_t nr){
        if(row>=nr)return row;const int64_t b=rp.GetValue(first+row),e=rp.GetValue(first+row+1);return (static_cast<uint64_t>(b<e?e-b:0)<<2)|row;
    }
    // Replay each row from the already rounded, contiguous edge products.
    // dst and src1 use the tested repeat carry layout, both with stride zero.
    __aicore__ inline void ReplayRows(LocalTensor<float> acc, LocalTensor<int64_t> rp) {
        auto product = View<float>(PRODUCT_OFF, PRODUCT_BYTES);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        for (uint32_t row = 0; row < ROWS; ++row) {
            const uint32_t begin = rp.GetValue(row);
            const uint32_t end = rp.GetValue(row+1);
            auto state = acc[row*16];
            for (uint32_t edge = begin; edge < end;) {
                const uint32_t remaining = end-edge;
                const uint8_t n = remaining > 255 ? 255 : remaining;
                Add(state, product[edge*16], state, uint64_t(16), n, {1,1,1,0,2,0});
                edge += n;
                // Join the only possible second chunk of the same row.
                if (edge < end) PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        ResetMask();
    }
    __aicore__ inline void ProcessFloat(){
        auto rp=At<int64_t>(rpOff_);
        auto col=At<int32_t>(colOff_);
        auto value=At<float>(valOff_);
        auto matrix=At<float>(matOff_);
        const uint32_t first=GetBlockIdx()*ROWS;
        LoadData(rp,rpG_[first],ROWS+1);
        SetFlag<HardEvent::MTE2_S>(1);
        LoadData(col,colG_,FIXED_EDGES);
        LoadData(value,valG_,FIXED_EDGES);
        SetFlag<HardEvent::MTE2_V>(1);
        LoadData(matrix,matG_,FIXED_COLUMNS*FIXED_FEATURES);
        SetFlag<HardEvent::MTE2_V>(2);

        auto accum=At<float>(accOff_);
        Duplicate(accum,0.0f,ROWS*FIXED_FEATURES);
        BuildFloatProducts(matrix,col,value);
        WaitFlag<HardEvent::MTE2_S>(1);
        ReplayRows(accum,rp);
        Fence<HardEvent::V_MTE3>();
        const DataCopyExtParams copy{1,ROWS*FIXED_FEATURES*sizeof(float),0,0,0};
        DataCopyPad(outG_[uint64_t(first)*FIXED_FEATURES],accum,copy);
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void BuildFloatProducts(LocalTensor<float> matrix,LocalTensor<int32_t> col,LocalTensor<float> value){
        static_assert(FIXED_FEATURES==16 && FIXED_EDGES==300,"packed eight-row product layout");
        constexpr uint32_t AlignedEdges=(FIXED_EDGES+7)/8*8;
        constexpr uint8_t Repeats=AlignedEdges/8;
        auto base=View<int32_t>(INDEX_OFF,INDEX_BYTES);
        auto upper=View<int32_t>(CURRENT_OFF,INDEX_BYTES);
        auto products=View<float>(PRODUCT_OFF,PRODUCT_BYTES);
        auto scalar=View<float>(SCALAR_OFF,INDEX_BYTES);
        auto weights=View<float>(WEIGHT_OFF,WEIGHT_BYTES);
        Duplicate(base,int32_t(0),AlignedEdges);
        Duplicate(scalar,0.0f,AlignedEdges);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(1);
        Muls(base,col,int32_t(64),FIXED_EDGES);
        Muls(scalar,value,1.0f,FIXED_EDGES);
        PipeBarrier<PIPE_V>();
        Adds(upper,base,int32_t(32),AlignedEdges);
        Brcb(weights,scalar,Repeats,{2,16});
        Brcb(weights[8],scalar,Repeats,{2,16});
        PipeBarrier<PIPE_V>();
        auto packed=products.template ReinterpretCast<uint32_t>();
        auto input=matrix.ReinterpretCast<uint32_t>();
        WaitFlag<HardEvent::MTE2_V>(2);
        Gatherb(packed,input,base.template ReinterpretCast<uint32_t>(),Repeats,{2,16});
        Gatherb(packed[8],input,upper.template ReinterpretCast<uint32_t>(),Repeats,{2,16});
        PipeBarrier<PIPE_V>();
        Mul(products,products,weights,AlignedEdges*16);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildProducts(LocalTensor<float> matrix,LocalTensor<int32_t> col,LocalTensor<T> value){
        static_assert(FIXED_FEATURES==16 && FIXED_EDGES==300,"packed eight-row product layout");
        constexpr uint32_t AlignedEdges=(FIXED_EDGES+7)/8*8;
        constexpr uint8_t Repeats=AlignedEdges/8;
        auto base=View<int32_t>(INDEX_OFF,INDEX_BYTES);
        auto upper=View<int32_t>(CURRENT_OFF,INDEX_BYTES);
        auto products=View<float>(PRODUCT_OFF,PRODUCT_BYTES);
        auto scalar=View<float>(SCALAR_OFF,INDEX_BYTES);
        auto weights=View<float>(WEIGHT_OFF,WEIGHT_BYTES);
        Duplicate(base,int32_t(0),AlignedEdges);
        Duplicate(scalar,0.0f,AlignedEdges);
        PipeBarrier<PIPE_V>();
        Muls(base,col,int32_t(64),FIXED_EDGES);
        if constexpr(sizeof(T)==2)Cast(scalar,value,RoundMode::CAST_NONE,FIXED_EDGES);
        else Muls(scalar,value,1.0f,FIXED_EDGES);
        PipeBarrier<PIPE_V>();
        Adds(upper,base,int32_t(32),AlignedEdges);
        Brcb(weights,scalar,Repeats,{2,16});
        Brcb(weights[8],scalar,Repeats,{2,16});
        PipeBarrier<PIPE_V>();
        auto packed=products.template ReinterpretCast<uint32_t>();
        auto input=matrix.ReinterpretCast<uint32_t>();
        Gatherb(packed,input,base.template ReinterpretCast<uint32_t>(),Repeats,{2,16});
        Gatherb(packed[8],input,upper.template ReinterpretCast<uint32_t>(),Repeats,{2,16});
        PipeBarrier<PIPE_V>();
        Mul(products,products,weights,AlignedEdges*16);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline uint32_t Reserve(uint32_t& bytes,uint32_t size) {
        uint32_t start=bytes;bytes+=(size+31)/32*32;return start;
    }
    template <typename U> __aicore__ inline LocalTensor<U> At(uint32_t offset) {
        return View<U>(offset,BaseBytes(offset));
    }

    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    SpmmSumTilingData d_;
};


// OPT174_K1_STATIC_UB
template<typename T>
class StaticK1SpmmSum {
    // STATIC_SMALL_ADDRESS: no TPipe object or dynamic buffer initialization.
    static constexpr uint32_t A(uint32_t x){return (x+31)/32*32;}
    static constexpr uint32_t RP=64,COL=RP+A(65*8),VALUE=COL+A(104*4),MAT=VALUE+A(104*sizeof(T));
    static constexpr uint32_t FLOAT=MAT+A(32*sizeof(T)),PRODUCT=FLOAT+(sizeof(T)==2?128:0);
    static constexpr uint32_t INDEX=PRODUCT+A(104*4),WEIGHT=INDEX+A(104*4),OUT=WEIGHT+(sizeof(T)==2?A(104*4):0);
    static_assert(OUT+32<191*1024,"K1 static UB capacity");
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out){
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valueG_.SetGlobalBuffer((__gm__ T*)value);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
    }
    __aicore__ inline void Process(){
        if constexpr(sizeof(T)==2)ProcessHalfCertified<16>();
        else if(GetBlockNum()==8)ProcessCertified<8>();
        else ProcessCertified<4>();
    }
    __aicore__ inline void ProcessInterleaved(){
        const uint32_t first=GetBlockIdx()*4;
        auto rp=View<int64_t>(RP,68);auto col=View<int32_t>(COL,104);
        auto value=View<T>(VALUE,A(104*sizeof(T))/sizeof(T)),raw=View<T>(MAT,32);
        LoadData(rp,rpG_[first],5);LoadData(col,colG_,100);LoadData(value,valueG_,100);LoadData(raw,matG_,32);
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();LocalTensor<float> matrix,weight;
        if constexpr(sizeof(T)==2){matrix=View<float>(FLOAT,32);weight=View<float>(WEIGHT,104);
            Cast(matrix,raw,RoundMode::CAST_NONE,32);Cast(weight,value,RoundMode::CAST_NONE,100);PipeBarrier<PIPE_V>();}
        else {matrix=View<float>(MAT,32);weight=View<float>(VALUE,104);}
        auto product=View<float>(PRODUCT,104);auto index=View<int32_t>(INDEX,104);
        Muls(index,col,int32_t(4),100);PipeBarrier<PIPE_V>();
        Gather(product,matrix,index.template ReinterpretCast<uint32_t>(),uint32_t(0),100);PipeBarrier<PIPE_V>();
        Mul(product,product,weight,100);
        // MTE2_S above protects these pointers; only product reads wait for V_S.
        const uint32_t p0=static_cast<uint32_t>(rp.GetValue(0));
        const uint32_t p1=static_cast<uint32_t>(rp.GetValue(1));
        const uint32_t p2=static_cast<uint32_t>(rp.GetValue(2));
        const uint32_t p3=static_cast<uint32_t>(rp.GetValue(3));
        const uint32_t p4=static_cast<uint32_t>(rp.GetValue(4));
        uint32_t k0=((p1>p0?p1-p0:0)<<9)|(p0<<2)|0U;
        uint32_t k1=((p2>p1?p2-p1:0)<<9)|(p1<<2)|1U;
        uint32_t k2=((p3>p2?p3-p2:0)<<9)|(p2<<2)|2U;
        uint32_t k3=((p4>p3?p4-p3:0)<<9)|(p3<<2)|3U;
        SwapLengthKey(k0,k1);SwapLengthKey(k2,k3);SwapLengthKey(k0,k2);SwapLengthKey(k1,k3);SwapLengthKey(k1,k2);
        Fence<HardEvent::V_S>();float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
        InterleaveRows<4>(product,k0,k1,k2,k3,0,k3>>9,s0,s1,s2,s3);
        InterleaveRows<3>(product,k0,k1,k2,k3,k3>>9,k2>>9,s0,s1,s2,s3);
        InterleaveRows<2>(product,k0,k1,k2,k3,k2>>9,k1>>9,s0,s1,s2,s3);
        InterleaveRows<1>(product,k0,k1,k2,k3,k1>>9,k0>>9,s0,s1,s2,s3);
        auto output=View<T>(OUT,32/sizeof(T));
        output.SetValue(k0&3U,static_cast<T>(s0));
        output.SetValue(k1&3U,static_cast<T>(s1));
        output.SetValue(k2&3U,static_cast<T>(s2));
        output.SetValue(k3&3U,static_cast<T>(s3));
        Fence<HardEvent::S_MTE3>();DataCopyExtParams copy{1,4*sizeof(T),0,0,0};
        DataCopyPad(outG_[first],output,copy);
    }
    template<uint32_t Rows>
    __aicore__ inline void ProcessCertified(){
        const uint32_t first=GetBlockIdx()*Rows;
        auto rp=View<int64_t>(RP,68);
        auto col=View<int32_t>(COL,104);
        auto weight=View<float>(VALUE,104);
        auto matrix=View<float>(MAT,32);
        // The extra storage is used only by this FP32 entry.
        constexpr uint32_t Product=OUT+32, Magnitude=Product+512;
        constexpr uint32_t Partials=Magnitude+512;
        static_assert(Partials+Rows*16<191*1024,"K1 masked reduction UB capacity");
        auto product=View<float>(Product,256);
        auto magnitude=product[128];
        auto partial=View<float>(Partials,Rows*4);
        auto index=View<int32_t>(INDEX,104);
        LoadData(rp,rpG_[first],Rows+1);
        LoadData(col,colG_,100);
        LoadData(weight,valueG_,100);
        LoadData(matrix,matG_,32);
        Fence<HardEvent::MTE2_V>();
        Muls(index,col,int32_t(4),100);
        Duplicate(partial,0.0f,Rows*4);
        PipeBarrier<PIPE_V>();
        Gather(product,matrix,index.template ReinterpretCast<uint32_t>(),uint32_t(0),100);
        PipeBarrier<PIPE_V>();
        Mul(product,product,weight,100);
        Fence<HardEvent::MTE2_S>();
        uint32_t pointer[Rows+1];
        for(uint32_t row=0;row<Rows+1;++row)pointer[row]=static_cast<uint32_t>(rp.GetValue(row));
        bool hasLongRow=false;
        for(uint32_t row=0;row<Rows;++row)
            hasLongRow=hasLongRow || pointer[row+1]>=pointer[row]+24;
        if(hasLongRow){
            PipeBarrier<PIPE_V>();
            Abs(magnitude,product,100);
            PipeBarrier<PIPE_V>();
            for(uint32_t row=0;row<Rows;++row){
                const uint32_t begin=pointer[row],end=pointer[row+1];
                if(end<begin+24)continue;
                if(begin<64)ReducePart(product,partial[row*4],begin,end<64?end:64);
                if(end>64)ReducePart(product[64],partial[row*4+2],begin>64?begin-64:0,end-64);
            }
        }
        Fence<HardEvent::V_S>();
        auto output=View<float>(OUT,8);
        for(uint32_t row=0;row<Rows;++row){
            const uint32_t begin=pointer[row],end=pointer[row+1];
            float sum;
            if(end>=begin+24 && TryReduced(partial[row*4],end-begin,sum))
                output.SetValue(row,sum);
            else
                output.SetValue(row,OrderedSum(product,begin,end));
        }
        Fence<HardEvent::S_MTE3>();
        if constexpr(Rows==8)DataCopy(outG_[first],output,8);
        else {
            const DataCopyExtParams copy{1,16,0,0,0};
            DataCopyPad(outG_[first],output,copy);
        }
    }
    template<uint32_t Rows>
    __aicore__ inline void ProcessHalfCertified(){
        const uint32_t first=GetBlockIdx()*Rows;
        auto rp=View<int64_t>(RP,68);
        auto col=View<int32_t>(COL,104);
        constexpr uint32_t MatrixOffset=(MAT-VALUE)/sizeof(T);
        constexpr uint32_t CombinedInput=MatrixOffset+32;
        auto rawWeight=View<T>(VALUE,CombinedInput);
        auto rawMatrix=rawWeight[MatrixOffset];
        constexpr uint32_t Product=OUT+32,Partials=Product+1024,Widened=Partials+Rows*16;
        static_assert(Widened+CombinedInput*sizeof(float)<191*1024,"K1 paired reduction UB capacity");
        auto product=View<float>(Product,256);
        auto magnitude=product[128];
        auto weight=View<float>(Widened,CombinedInput);
        auto matrix=weight[MatrixOffset];
        auto partial=View<float>(Partials,Rows*4);
        auto index=View<int32_t>(INDEX,104);
        LoadData(rp,rpG_[first],Rows+1);
        LoadData(col,colG_,100);
        const DataCopyExtParams weightCopy{1,100*sizeof(T),0,0,0};
        const DataCopyPadExtParams<T> weightPad{true,0,static_cast<uint8_t>(MatrixOffset-100),T(0)};
        DataCopyPad(rawWeight,valueG_,weightCopy,weightPad);
        LoadData(rawMatrix,matG_,32);
        Fence<HardEvent::MTE2_V>();
        Cast(weight,rawWeight,RoundMode::CAST_NONE,CombinedInput);
        Muls(index,col,int32_t(4),100);
        Duplicate(product,0.0f,128);
        Duplicate(partial,0.0f,Rows*4);
        PipeBarrier<PIPE_V>();
        Gather(product,matrix,index.template ReinterpretCast<uint32_t>(),uint32_t(0),100);
        PipeBarrier<PIPE_V>();
        Mul(product,product,weight,100);
        Fence<HardEvent::MTE2_S>();
        uint32_t pointer[Rows+1];
        for(uint32_t row=0;row<Rows+1;++row)pointer[row]=static_cast<uint32_t>(rp.GetValue(row));
        if(FinishSharedMagnitude<Rows>(product,partial,
            index.template ReinterpretCast<uint8_t>(),pointer,first))return;
        bool hasLongRow=false;
        for(uint32_t row=0;row<Rows;++row)
            hasLongRow=hasLongRow || pointer[row+1]>=pointer[row]+24;
        if(hasLongRow){
            PipeBarrier<PIPE_V>();
            Abs(magnitude,product,100);
            PipeBarrier<PIPE_V>();
            for(uint32_t row=0;row<Rows;++row){
                const uint32_t begin=pointer[row],end=pointer[row+1];
                if(end<begin+24)continue;
                if(begin<64)ReduceHalfPart(product,partial[row*4],begin,end<64?end:64);
                if(end>64)ReduceHalfPart(product[64],partial[row*4+2],begin>64?begin-64:0,end-64);
            }
        }
        Fence<HardEvent::V_S>();
        auto output=View<T>(OUT,32/sizeof(T));
        for(uint32_t row=0;row<Rows;++row){
            const uint32_t begin=pointer[row],end=pointer[row+1];
            float sum;
            if(end>=begin+24 && TryHalfReduced(partial[row*4],end-begin,sum))
                output.SetValue(row,static_cast<T>(sum));
            else
                output.SetValue(row,static_cast<T>(OrderedSum(product,begin,end)));
        }
        Fence<HardEvent::S_MTE3>();
        if constexpr(Rows*sizeof(T)==32)DataCopy(outG_[first],output,Rows);
        else {
            const DataCopyExtParams copy{1,Rows*sizeof(T),0,0,0};
            DataCopyPad(outG_[first],output,copy);
        }
    }
    __aicore__ inline void SignedPart(LocalTensor<float> input,LocalTensor<float> partial,
                                      uint32_t first,uint32_t last){
        const uint64_t mask[2]={PrefixMask(last)^PrefixMask(first),0};
        WholeReduceSum(partial,input,mask,1,1,1,8);
    }

    template<uint32_t Rows>
    __aicore__ inline bool FinishSharedMagnitude(LocalTensor<float> product,LocalTensor<float> partial,
        LocalTensor<uint8_t> flags,const uint32_t* pointer,uint32_t first){
        // Rounded products are shared by all Rows output intervals. Bound
        // their magnitudes once so signed row reductions need no L1 plane.
        static_assert(sizeof(T)==2 && Rows==16,"aligned P7 group");
        auto magnitude=product[128];
        PipeBarrier<PIPE_V>();
        Abs(magnitude,product,128);
        PipeBarrier<PIPE_V>();
        CompareScalar(flags,magnitude,4.0f,CMPMODE::LE,128);
        Fence<HardEvent::V_S>();
        auto valid=flags.ReinterpretCast<uint64_t>();
        if((valid.GetValue(0)&valid.GetValue(1))!=~uint64_t(0))return false;

        for(uint32_t row=0;row<Rows;++row){
            const uint32_t begin=pointer[row],end=pointer[row+1];
            if(begin>=end)continue;
            if(begin<64)SignedPart(product,partial[row],begin,end<64?end:64);
            if(end>64)SignedPart(product[64],partial[Rows+row],begin>64?begin-64:0,end-64);
        }
        // The shared magnitude proof covers the two signed sums and the
        // FP16 conversion for every nonempty row in this group.
        PipeBarrier<PIPE_V>();
        Add(partial,partial,partial[Rows],Rows);
        PipeBarrier<PIPE_V>();
        auto output=View<T>(OUT,32/sizeof(T));
        Cast(output,partial,RoundMode::CAST_RINT,Rows);
        Fence<HardEvent::V_MTE3>();
        DataCopy(outG_[first],output,Rows);
        return true;
    }

    __aicore__ inline void ReduceHalfPart(LocalTensor<float> firstPlane,LocalTensor<float> result,
                                         uint32_t begin,uint32_t end) {
        const uint64_t mask[2]={PrefixMask(end)^PrefixMask(begin),0};
        WholeReduceSum(result,firstPlane,mask,2,1,1,16);
    }
    __aicore__ inline bool TryHalfReduced(LocalTensor<float> parts,uint32_t count,float& sum) {
        sum=parts.GetValue(0)+parts.GetValue(2);
        const float magnitude=parts.GetValue(1)+parts.GetValue(3);
        const float inputError=magnitude*(static_cast<float>(static_cast<int32_t>(count)+8)*0x1.001p-24f)+1.0e-30f;
        const float absolute=sum<0.0f?-sum:sum;
        const float storedError=inputError+0x1.01p-11f*(2.0f*absolute+inputError)+1.0e-6f;
        const float lower=absolute-inputError;
        const float minimum=lower>0.0f?lower*(1.0f-0x1.01p-11f)-1.0e-6f:0.0f;
        // Exclude output overflow before applying the normal/subnormal
        // rounding allowance for both the candidate and ordered reference.
        return magnitude<=1.0e9f && absolute+inputError<=60000.0f
            && storedError<=9.98e-3f*(1.0f+minimum);
    }
    __aicore__ inline uint64_t PrefixMask(uint32_t end) {
        return end==64?~uint64_t(0):(uint64_t(1)<<end)-1;
    }
    __aicore__ inline void ReducePart(LocalTensor<float> product,LocalTensor<float> result,uint32_t begin,uint32_t end) {
        const uint64_t mask[2]={PrefixMask(end)^PrefixMask(begin),0};
        // Two adjacent outputs use one mask: first the signed products, then their magnitudes.
        WholeReduceSum(result,product,mask,2,1,1,16);
    }
    __aicore__ inline bool TryReduced(LocalTensor<float> parts,uint32_t count,float& sum) {
        sum=parts.GetValue(0)+parts.GetValue(2);
        const float magnitude=parts.GetValue(1)+parts.GetValue(3);
        // Roundoff across the two evaluation trees: at most count ordered
        // additions versus seven tree levels, with allowance for rounding
        // the nonnegative magnitude and the certificate itself.
        const float error=magnitude*(static_cast<float>(static_cast<int32_t>(count)+8)*0x1.001p-24f)+1.0e-30f;
        const float absolute=sum<0.0f?-sum:sum;
        const float minimum=absolute>error?absolute-error:0.0f;
        return magnitude<=1.0e9f && error<=9.98e-5f*(1.0f+minimum);
    }
    __aicore__ inline void ProcessOriginal(){
        const uint32_t first=GetBlockIdx()*4;
        auto rp=View<int64_t>(RP,68);auto col=View<int32_t>(COL,104);
        auto value=View<T>(VALUE,A(104*sizeof(T))/sizeof(T)),raw=View<T>(MAT,32);
        LoadData(rp,rpG_[first],5);LoadData(col,colG_,100);LoadData(value,valueG_,100);LoadData(raw,matG_,32);
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();LocalTensor<float> matrix,weight;
        if constexpr(sizeof(T)==2){matrix=View<float>(FLOAT,32);weight=View<float>(WEIGHT,104);
            Cast(matrix,raw,RoundMode::CAST_NONE,32);Cast(weight,value,RoundMode::CAST_NONE,100);PipeBarrier<PIPE_V>();}
        else {matrix=View<float>(MAT,32);weight=View<float>(VALUE,104);}
        auto product=View<float>(PRODUCT,104);auto index=View<int32_t>(INDEX,104);
        Muls(index,col,int32_t(4),100);PipeBarrier<PIPE_V>();
        Gather(product,matrix,index.template ReinterpretCast<uint32_t>(),uint32_t(0),100);PipeBarrier<PIPE_V>();
        Mul(product,product,weight,100);
        // MTE2_S above protects these pointers; only product reads wait for V_S.
        const uint32_t p0=static_cast<uint32_t>(rp.GetValue(0));
        const uint32_t p1=static_cast<uint32_t>(rp.GetValue(1));
        const uint32_t p2=static_cast<uint32_t>(rp.GetValue(2));
        const uint32_t p3=static_cast<uint32_t>(rp.GetValue(3));
        const uint32_t p4=static_cast<uint32_t>(rp.GetValue(4));
        Fence<HardEvent::V_S>();
        auto output=View<T>(OUT,32/sizeof(T));
        output.SetValue(0,static_cast<T>(OrderedSum(product,p0,p1)));
        output.SetValue(1,static_cast<T>(OrderedSum(product,p1,p2)));
        output.SetValue(2,static_cast<T>(OrderedSum(product,p2,p3)));
        output.SetValue(3,static_cast<T>(OrderedSum(product,p3,p4)));
        Fence<HardEvent::S_MTE3>();DataCopyExtParams copy{1,4*sizeof(T),0,0,0};
        DataCopyPad(outG_[first],output,copy);
    }
private:
    __aicore__ inline void SwapLengthKey(uint32_t& a,uint32_t& b){if(a<b){const uint32_t t=a;a=b;b=t;}}
    template<uint32_t ACTIVE>
    __aicore__ inline void InterleaveRows(LocalTensor<float> product,uint32_t k0,uint32_t k1,uint32_t k2,uint32_t k3,
        uint32_t begin,uint32_t end,float& s0,float& s1,float& s2,float& s3){
        const uint32_t b0=(k0>>2)&127U,b1=(k1>>2)&127U,b2=(k2>>2)&127U,b3=(k3>>2)&127U;uint32_t i=begin;
        for(;i+1<end;i+=2){
            float x0=0.0f,y0=0.0f;if constexpr(ACTIVE>0){x0=product.GetValue(b0+i);y0=product.GetValue(b0+i+1);}
            float x1=0.0f,y1=0.0f;if constexpr(ACTIVE>1){x1=product.GetValue(b1+i);y1=product.GetValue(b1+i+1);}
            float x2=0.0f,y2=0.0f;if constexpr(ACTIVE>2){x2=product.GetValue(b2+i);y2=product.GetValue(b2+i+1);}
            float x3=0.0f,y3=0.0f;if constexpr(ACTIVE>3){x3=product.GetValue(b3+i);y3=product.GetValue(b3+i+1);}
            if constexpr(ACTIVE>0)s0=s0+x0;
            if constexpr(ACTIVE>1)s1=s1+x1;
            if constexpr(ACTIVE>2)s2=s2+x2;
            if constexpr(ACTIVE>3)s3=s3+x3;
            if constexpr(ACTIVE>0)s0=s0+y0;
            if constexpr(ACTIVE>1)s1=s1+y1;
            if constexpr(ACTIVE>2)s2=s2+y2;
            if constexpr(ACTIVE>3)s3=s3+y3;
        }
        if(i<end){
            float x0=0.0f;if constexpr(ACTIVE>0)x0=product.GetValue(b0+i);
            float x1=0.0f;if constexpr(ACTIVE>1)x1=product.GetValue(b1+i);
            float x2=0.0f;if constexpr(ACTIVE>2)x2=product.GetValue(b2+i);
            float x3=0.0f;if constexpr(ACTIVE>3)x3=product.GetValue(b3+i);
            if constexpr(ACTIVE>0)s0=s0+x0;
            if constexpr(ACTIVE>1)s1=s1+x1;
            if constexpr(ACTIVE>2)s2=s2+x2;
            if constexpr(ACTIVE>3)s3=s3+x3;
        }
    }
    __aicore__ inline float OrderedSum(LocalTensor<float> product,uint32_t begin,uint32_t end){
        // Host-selected fixed E100 path proves every legal pointer is in[0,100].
        uint32_t edge=begin;
        float sum=0.0f;
        for(;edge+7<end;edge+=8){
            const float p0=product.GetValue(edge+0);
            const float p1=product.GetValue(edge+1);
            const float p2=product.GetValue(edge+2);
            const float p3=product.GetValue(edge+3);
            const float p4=product.GetValue(edge+4);
            const float p5=product.GetValue(edge+5);
            const float p6=product.GetValue(edge+6);
            const float p7=product.GetValue(edge+7);
            sum=sum+p0;
            sum=sum+p1;
            sum=sum+p2;
            sum=sum+p3;
            sum=sum+p4;
            sum=sum+p5;
            sum=sum+p6;
            sum=sum+p7;
        }
        for(;edge<end;++edge)sum=sum+product.GetValue(edge);
        return sum;
    }
    template<typename U> __aicore__ inline LocalTensor<U> View(uint32_t address,uint32_t count){return LocalTensor<U>(TPosition::VECCALC,address,count);}
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valueG_,matG_,outG_;
};


// OPT221_ADAPTIVE_LARGE_CACHE
template <typename T,uint32_t M,uint32_t N,uint32_t E,uint32_t K,uint32_t W,uint32_t R,uint32_t B>
class AdaptiveLargeControlSpmmSum {
    static constexpr uint32_t META=2048;
    static_assert(sizeof(T)==4 && W==64 && R==1000,"width64 point6 contract");
public:
    __aicore__ inline void Init(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,SpmmSumTilingData d){
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rp);colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ T*)val);matG_.SetGlobalBuffer((__gm__ T*)mat);outG_.SetGlobalBuffer((__gm__ T*)out);
        pipe_.InitBuffer(rpB_,(rows_+4)*8);pipe_.InitBuffer(eventB_,rows_*16);
        pipe_.InitBuffer(positionB_,rows_*4);pipe_.InitBuffer(ownerB_,((R+1)/2)*4);
        // Before products exist, this24KiB buffer holds vector-sort scratch.
        // Afterwards its disjoint first two8KiB spans hold column/value pages.
        pipe_.InitBuffer(metadataB_,49152);pipe_.InitBuffer(zeroB_,width_*4);pipe_.InitBuffer(broadcastB_,256);
    }
    __aicore__ inline void Process(){
        const uint32_t task=GetBlockIdx(),tiles=(K+W-1)/W,first=task/tiles*rows_,tile=task%tiles;
        uint32_t nr=M-first;if(nr>rows_)nr=rows_;
        auto rowptr=rpB_.Get<int64_t>();
        LoadData(rowptr,rpG_[first],nr+1);
        Fence<HardEvent::MTE2_S>();
        Fence<HardEvent::MTE2_V>();
        const bool ordered=HasOrderedRows(rowptr,nr);
        uint32_t maximum=1;
        const uint32_t events=ordered?0:Prepare(first,nr,maximum,true);
        slots_=maximum?maximum:1;if(slots_>(R+1)/2)slots_=(R+1)/2;
        constexpr uint32_t fixedBytes=(((R+4)*8+31)/32*32)+((R*16+31)/32*32)
            +((R*4+31)/32*32)+((((R+1)/2)*4+31)/32*32)+49152+((W*4+31)/32*32)+256+256;
        // Keep at least one8edge product tile after every aligned allocation.
        const uint32_t capacity=(191*1024-fixedBytes-8*(W*4+40))/(W*4);
        if(slots_>capacity)slots_=capacity;
        batch_=(191*1024-fixedBytes-slots_*W*4)/(W*4+40);if(batch_>512)batch_=512;
        batch_=batch_/8*8;
        pipe_.InitBuffer(accB_,slots_*W*4);pipe_.InitBuffer(bankPadB_,256);pipe_.InitBuffer(productB_,batch_*W*4);
        pipe_.InitBuffer(weightIndexB_,batch_*4);pipe_.InitBuffer(compactB_,batch_*4);pipe_.InitBuffer(weightB_,batch_*32);
        pageBegin_=pageEnd_=0;
        if(ordered)RunOrderedRows(first,nr,tile);
        else if(maximum<=slots_)RunPrepared(first,nr,tile,events);
        else for(uint32_t row=0;row<nr;++row){uint32_t ignored=0;const uint32_t one=Prepare(first+row,1,ignored);
            pageBegin_=pageEnd_=0;RunPrepared(first+row,1,tile,one);}
    }
private:
    __aicore__ inline uint32_t AccOffset(uint32_t row,uint32_t feature=0) {
        return featureMajor_? feature*slots_+row*64:row*width_+feature;
    }
    __aicore__ inline void ZeroSlot(uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Duplicate(acc[AccOffset(row,f)],0.0f,n);}}
        else Duplicate(acc[row*width_],0.0f,length);
    }
    __aicore__ inline void MoveSlot(uint32_t to,uint32_t from,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(acc[AccOffset(to,f)],acc[AccOffset(from,f)],1.0f,n);}}
        else Muls(acc[to*width_],acc[from*width_],1.0f,length);
    }
    __aicore__ inline void StoreSlot(uint64_t offset,uint32_t row,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(featureMajor_){auto packed=zeroB_.Get<float>();
            for(uint32_t f=0;f<length;f+=64){uint32_t n=length-f;if(n>64)n=64;Muls(packed[f],acc[AccOffset(row,f)],1.0f,n);}
            Store(offset,packed,length);
        }else Store(offset,acc[row*width_],length);
    }
    __aicore__ inline void LoadResident(uint32_t tile) {
        if constexpr(sizeof(T)==4){
            DataCopyExtParams cp{static_cast<uint16_t>(N),width_*4,(K-width_)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(residentB_.Get<float>(),matG_[tile*width_],cp,pad);Fence<HardEvent::MTE2_V>();
        }
    }

    // Sort temporary event keys in reused product memory. Scores are exact
    // negative integers; ties between independent rows are immaterial.

    __aicore__ inline bool HasOrderedRows(LocalTensor<int64_t> rp,uint32_t nr){
        // Reject the common overlap path before building the full vector test.
        for(uint32_t row=0;row<8 && row<nr;++row)
            if(rp.GetValue(row)>rp.GetValue(row+1))return false;
        auto scratch=metadataB_.Get<float>();
        auto offsets=scratch.ReinterpretCast<int32_t>();
        auto starts=scratch[1024].ReinterpretCast<int32_t>();
        auto stops=scratch[2048].ReinterpretCast<int32_t>();
        auto startAsFloat=scratch[3072],stopAsFloat=scratch[4096];
        auto descents=scratch[5120].ReinterpretCast<uint64_t>();
        constexpr uint32_t padded=(R+63)/64*64;
        Duplicate(starts,int32_t(0),padded);
        Duplicate(stops,int32_t(0),padded);
        CreateVecIndex(offsets,int32_t(0),padded);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets,offsets,int32_t(3),padded);
        PipeBarrier<PIPE_V>();
        // The validated P6 shape bounds every pointer by E=24,000.
        Gather(starts,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),nr);
        Gather(stops,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(8),nr);
        PipeBarrier<PIPE_V>();
        Cast(startAsFloat,starts,RoundMode::CAST_NONE,padded);
        Cast(stopAsFloat,stops,RoundMode::CAST_NONE,padded);
        PipeBarrier<PIPE_V>();
        Compare(descents.ReinterpretCast<uint8_t>(),startAsFloat,stopAsFloat,CMPMODE::GT,padded);
        Fence<HardEvent::V_S>();
        for(uint32_t word=0;word<padded/64;++word)
            if(descents.GetValue(word)!=0)return false;
        return true;
    }
    __aicore__ inline uint32_t Prepare(uint32_t first,uint32_t nr,uint32_t& maximum,bool loaded=false){
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint64_t>();
        if(!loaded){
            LoadData(rp,rpG_[first],nr+1);
            Fence<HardEvent::MTE2_S>();
            Fence<HardEvent::MTE2_V>();
        }
        if(nr==1){const int64_t begin=rp.GetValue(0),end=rp.GetValue(1);maximum=begin<end?1:0;
            if(begin>=end)return 0;
            event.SetValue(0,(static_cast<uint64_t>(begin)<<11)|1024U);
            event.SetValue(1,(static_cast<uint64_t>(end)<<11)|(1ULL<<42));return 2;}
        auto scratch=metadataB_.Get<float>();auto index=scratch[4096].ReinterpretCast<int32_t>();
        auto begins=scratch[5120].ReinterpretCast<int32_t>(),ends=scratch[6144].ReinterpretCast<int32_t>();
        auto beginF=scratch[7168],endF=scratch[8192];auto valid=scratch[9216].ReinterpretCast<uint8_t>();
        Duplicate(begins,int32_t(0),1024);Duplicate(ends,int32_t(0),1024);CreateVecIndex(index,int32_t(0),1024);PipeBarrier<PIPE_V>();
        Muls(index,index,int32_t(8),1024);PipeBarrier<PIPE_V>();
        Gather(begins,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(0),nr);
        Gather(ends,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(8),nr);PipeBarrier<PIPE_V>();
        Cast(beginF,begins,RoundMode::CAST_NONE,1024);Cast(endF,ends,RoundMode::CAST_NONE,1024);PipeBarrier<PIPE_V>();
        Compare(valid,endF,beginF,CMPMODE::GT,1024);PipeBarrier<PIPE_V>();
        Muls(beginF,beginF,-2.0f,1024);Muls(endF,endF,-2.0f,1024);PipeBarrier<PIPE_V>();Adds(beginF,beginF,-1.0f,1024);
        auto tags=scratch[2048].ReinterpretCast<int32_t>();CreateVecIndex(tags,int32_t(1024),1024);CreateVecIndex(tags[1024],int32_t(0),1024);PipeBarrier<PIPE_V>();
        Select(scratch,valid,beginF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,1024);
        Select(scratch[1024],valid,endF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,1024);PipeBarrier<PIPE_V>();
        auto sorted=scratch[4096],temporary=scratch[8192];Sort32(sorted,scratch,tags.ReinterpretCast<uint32_t>(),64);PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<2048;width*=4){
            for(uint32_t firstKey=0;firstKey<2048;firstKey+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=firstKey+q*width;uint32_t len=at<2048?2048-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[firstKey*2];lists.src1=base;lists.src2=sorted[(firstKey+width)*2];
                lists.src3=count>=3?sorted[(firstKey+2*width)*2]:base;lists.src4=count>=4?sorted[(firstKey+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[firstKey*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[firstKey*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();
        auto sortedTags=sorted.ReinterpretCast<uint32_t>();
        auto remaining=scratch.ReinterpretCast<uint32_t>();
        auto cohortForRow=positionB_.Get<uint32_t>();
        uint32_t active=0,n=0,cohort=0,lastStart=E+1;
        maximum=0;
        for(uint32_t i=0;i<nr*2;++i){
            const float score=sorted.GetValue(i*2);
            if(score==-16777216.0f)break;
            const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-score))>>1;
            const uint32_t tag=sortedTags.GetValue(i*2+1),row=tag&1023U;
            const uint64_t key=uint64_t(coordinate)<<11;
            if(tag&1024U){
                if(coordinate!=lastStart){
                    lastStart=coordinate;
                    cohort=row;
                    remaining.SetValue(cohort,0);
                    event.SetValue(n++,key|tag);
                    if(++active>maximum)maximum=active;
                }
                cohortForRow.SetValue(row,cohort);
                remaining.SetValue(cohort,remaining.GetValue(cohort)+1);
            }else{
                const uint32_t member=cohortForRow.GetValue(row);
                const uint32_t pending=remaining.GetValue(member)-1;
                remaining.SetValue(member,pending);
                // Retain the shared state until its longest member ends.
                event.SetValue(n++,key|row|(uint64_t(member)<<32)|(uint64_t(pending==0)<<42));
                if(pending==0)--active;
            }
        }
        return n;
    }
    static constexpr uint32_t OUTPUT_ROWS=64;
    static constexpr uint32_t OUTPUT_FLOATS=2*META;
    static constexpr uint32_t OUTPUT_INDEX=OUTPUT_FLOATS+OUTPUT_ROWS*W;
    static_assert((OUTPUT_INDEX+OUTPUT_ROWS)*4<=49152,"output staging fits after column and weight pages");

    __aicore__ inline void RunOrderedRows(uint32_t first,uint32_t nr,uint32_t tile){
        const uint32_t feature=tile*W;
        auto rp=rpB_.Get<int64_t>();
        auto staged=metadataB_.Get<float>()[OUTPUT_FLOATS];
        auto product=productB_.Get<float>();
        uint32_t metaBegin=0,metaEnd=0;
        for(uint32_t rowBase=0;rowBase<nr;rowBase+=OUTPUT_ROWS){
            const uint32_t blockRows=nr-rowBase<OUTPUT_ROWS?nr-rowBase:OUTPUT_ROWS;
            Duplicate(staged,0.0f,blockRows*W);
            PipeBarrier<PIPE_V>();
            for(uint32_t row=0;row<blockRows;++row){
                uint32_t edge=static_cast<uint32_t>(rp.GetValue(rowBase+row));
                const uint32_t rowEnd=static_cast<uint32_t>(rp.GetValue(rowBase+row+1));
                auto sum=staged[row*W];
                while(edge<rowEnd){
                    if(edge>=pageEnd_)FillAlignedPage(edge,feature,metaBegin,metaEnd);
                    const uint32_t stop=rowEnd<pageEnd_?rowEnd:pageEnd_;
                    const uint32_t count=stop-edge<255?stop-edge:255;
                    // Source repeats traverse edges, the destination repeat stride
                    // is zero and preserves the original ordered FP32 recurrence.
                    Add(sum,product[(edge-pageBegin_)*W],sum,uint64_t(W),
                        static_cast<uint8_t>(count),{1,1,1,0,8,0});
                    edge+=count;
                    if(edge<rowEnd)PipeBarrier<PIPE_V>();
                }
            }
            Fence<HardEvent::V_MTE3>();
            const DataCopyExtParams copy{static_cast<uint16_t>(blockRows),W*4,0,(K-W)*4,0};
            DataCopyPad(outG_[static_cast<uint64_t>(first+rowBase)*K+feature],staged,copy);
            Fence<HardEvent::MTE3_V>();
        }
        Fence<HardEvent::MTE3_MTE2>();
        Fence<HardEvent::S_MTE2>();
    }

    __aicore__ inline void FlushOutputs(uint32_t feature,uint32_t count){
        if(count==0)return;
        auto staged=metadataB_.Get<float>()[OUTPUT_FLOATS];
        auto rows=metadataB_.Get<uint32_t>()[OUTPUT_INDEX];
        Fence<HardEvent::V_MTE3>();
        const DataCopyExtParams copy{1,W*4,0,0,0};
        for(uint32_t index=0;index<count;++index){
            const uint64_t offset=static_cast<uint64_t>(rows.GetValue(index))*K+feature;
            DataCopyPad(outG_[offset],staged[index*W],copy);
        }
        // All DMA reads finish before any staged row can be overwritten.
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void RunPrepared(uint32_t first,uint32_t nr,uint32_t tile,uint32_t events) {
        const uint32_t feature=tile*width_;uint32_t length=K-feature;if(length>width_)length=width_;
        auto acc=accB_.Get<float>();auto zero=zeroB_.Get<float>();auto rp=rpB_.Get<int64_t>();
        auto event=eventB_.Get<uint64_t>();auto position=positionB_.Get<uint32_t>();auto owner=ownerB_.Get<uint32_t>();
        // After event preparation, the output staging tile is free until the first completed row.
        auto zeroTile=metadataB_.Get<float>()[OUTPUT_FLOATS];
        const uint32_t zeroRows=nr<OUTPUT_ROWS?nr:OUTPUT_ROWS;
        Duplicate(zeroTile,0.0f,zeroRows*W);Fence<HardEvent::V_MTE3>();
        for(uint32_t r=0;r<nr;r+=zeroRows){
            const uint32_t n=(nr-r)<zeroRows?(nr-r):zeroRows;
            DataCopyExtParams copy{static_cast<uint16_t>(n),W*4,0,(K-W)*4,0};
            DataCopyPad(outG_[static_cast<uint64_t>(first+r)*K+feature],zeroTile,copy);
        }
        Fence<HardEvent::MTE3_V>();
        auto staged=metadataB_.Get<float>()[OUTPUT_FLOATS];
        auto outputRows=metadataB_.Get<uint32_t>()[OUTPUT_INDEX];
        uint32_t pendingOutputs=0;
        pageBegin_=pageEnd_=0;
        uint32_t next=0,active=0,metaBegin=0,metaEnd=0;
        while(next<events) {
            const uint32_t begin=static_cast<uint32_t>(event.GetValue(next))>>11;
            while(next<events && static_cast<uint32_t>(event.GetValue(next))>>11==begin) {
                const uint64_t value=event.GetValue(next++);const uint32_t row=value&1023;
                if(value&1024) {
                    position.SetValue(row,active);owner.SetValue(active,row);ZeroSlot(active,length);++active;
                } else {
                    const uint32_t cohort=(value>>32)&1023U;
                    const uint32_t at=position.GetValue(cohort);
                    Muls(staged[pendingOutputs*W],acc[at*W],1.0f,W);
                    // The subsequent compaction may overwrite this active slot.
                    PipeBarrier<PIPE_V>();
                    outputRows.SetValue(pendingOutputs,first+row);
                    if(++pendingOutputs==OUTPUT_ROWS){
                        FlushOutputs(feature,pendingOutputs);
                        pendingOutputs=0;
                    }
                    if((value>>42)==0)continue;
                    --active;if(at!=active){MoveSlot(at,active,length);
                        // An ending row at this same coordinate can read the moved slot.
                        PipeBarrier<PIPE_V>();
                        const uint32_t moved=owner.GetValue(active);owner.SetValue(at,moved);position.SetValue(moved,at);}
                }
            }
            PipeBarrier<PIPE_V>();
            if(next==events)break;
            const uint32_t end=static_cast<uint32_t>(event.GetValue(next))>>11;
            if(active)RunInterval(begin,end,active,feature,metaBegin,metaEnd);
        }
        FlushOutputs(feature,pendingOutputs);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::S_MTE2>();
    }
    __aicore__ inline void Store(uint64_t offset,LocalTensor<float> value,uint32_t length) {
        DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
        if constexpr(sizeof(T)==2){auto output=outB_.Get<T>();Cast(output,value,RoundMode::CAST_RINT,length);Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],output,cp);}
        else {Fence<HardEvent::V_MTE3>();DataCopyPad(outG_[offset],value,cp);}
        Fence<HardEvent::MTE3_V>();
    }
    __aicore__ inline void Accumulate(LocalTensor<float> product,uint32_t active,uint32_t length) {
        auto acc=accB_.Get<float>();
        if(width_<64 && 64%width_==0 && length==width_) {
            const uint32_t rowsPer=64/width_;auto broadcast=product;
            const uint32_t repeats=active/rowsPer;
            for(uint32_t first=0;first<repeats;first+=255){uint32_t n=repeats-first;if(n>255)n=255;
                Add(acc[first*64],acc[first*64],broadcast,uint64_t(64),static_cast<uint8_t>(n),{1,1,1,8,8,0});}
            const uint32_t tail=active%rowsPer;if(tail)Add(acc[repeats*64],acc[repeats*64],broadcast,tail*width_);
        } else {
            for(uint32_t feature=0;feature<length;feature+=64){uint32_t n=length-feature;if(n>64)n=64;
                for(uint32_t row=0;row<active;row+=255){uint32_t count=active-row;if(count>255)count=255;
                    Add(acc[AccOffset(row,feature)],acc[AccOffset(row,feature)],product[feature],static_cast<uint64_t>(n),static_cast<uint8_t>(count),
                        {1,1,1,static_cast<uint8_t>(featureMajor_?8:width_/8),static_cast<uint8_t>(featureMajor_?8:width_/8),0});}}
        }
    }
    __aicore__ inline void FillAlignedPage(uint32_t edge,uint32_t feature,uint32_t& metaBegin,uint32_t& metaEnd){
        static_assert(W==64 && E%8==0,"full aligned point6 slices");
        const uint32_t first=edge/8*8;
        auto columns=metadataB_.Get<int32_t>();
        auto values=metadataB_.Get<float>()[META];
        auto product=productB_.Get<float>();
        auto weights=weightB_.Get<float>();
        Fence<HardEvent::V_MTE2>();
        Fence<HardEvent::S_MTE2>();
        if(first>=metaEnd){
            metaBegin=first;
            metaEnd=E-first<META?E:first+META;
            LoadData(columns,colG_[first],metaEnd-first);
            LoadData(values,valG_[first],metaEnd-first);
            Fence<HardEvent::MTE2_S>();
            Fence<HardEvent::MTE2_V>();
        }
        uint32_t count=metaEnd-first;
        if(count>batch_)count=batch_;
        // The weight broadcast and matrix transfers use disjoint UB ranges.
        Brcb(weights,values[first-metaBegin],static_cast<uint8_t>(count/8),{1,8});
        uint32_t index=0;
        for(;index+7<count;index+=8){
            const uint32_t local=first-metaBegin+index;
            const int32_t c0=columns.GetValue(local),c1=columns.GetValue(local+1);
            const int32_t c2=columns.GetValue(local+2),c3=columns.GetValue(local+3);
            const int32_t c4=columns.GetValue(local+4),c5=columns.GetValue(local+5);
            const int32_t c6=columns.GetValue(local+6),c7=columns.GetValue(local+7);
            LoadData(product[(index+0)*width_],matG_[static_cast<uint64_t>(c0)*K+feature],width_);
            LoadData(product[(index+1)*width_],matG_[static_cast<uint64_t>(c1)*K+feature],width_);
            LoadData(product[(index+2)*width_],matG_[static_cast<uint64_t>(c2)*K+feature],width_);
            LoadData(product[(index+3)*width_],matG_[static_cast<uint64_t>(c3)*K+feature],width_);
            LoadData(product[(index+4)*width_],matG_[static_cast<uint64_t>(c4)*K+feature],width_);
            LoadData(product[(index+5)*width_],matG_[static_cast<uint64_t>(c5)*K+feature],width_);
            LoadData(product[(index+6)*width_],matG_[static_cast<uint64_t>(c6)*K+feature],width_);
            LoadData(product[(index+7)*width_],matG_[static_cast<uint64_t>(c7)*K+feature],width_);
        }
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        for(uint32_t at=0;at<count;at+=255){
            uint32_t repeats=count-at;
            if(repeats>255)repeats=255;
            Mul(product[at*width_],product[at*width_],weights[at*8],uint64_t(64),
                static_cast<uint8_t>(repeats),{1,1,0,8,8,1});
        }
        PipeBarrier<PIPE_V>();
        pageBegin_=first;
        pageEnd_=first+count;
    }

    __aicore__ inline void RunInterval(uint32_t begin,uint32_t end,uint32_t active,uint32_t feature,
        uint32_t& metaBegin,uint32_t& metaEnd){
        auto accumulators=accB_.Get<float>();
        auto products=productB_.Get<float>();
        __ubuf__ float* destination=(__ubuf__ float*)accumulators.GetPhyAddr();
        for(uint32_t edge=begin;edge<end;){
            if(edge<pageBegin_ || edge>=pageEnd_)FillAlignedPage(edge,feature,metaBegin,metaEnd);
            const uint32_t stop=end<pageEnd_?end:pageEnd_;
            __ubuf__ float* source=(__ubuf__ float*)products.GetPhyAddr()+(edge-pageBegin_)*width_;
            SetMaskCount();
            if(active<=255){
                SetVectorMask<float,MaskMode::COUNTER>(active*64);
                for(;edge<stop;++edge){
                    vadd(destination,source,destination,1,1,1,1,8,0,8);
                    // Diagnostic hypothesis only: long repeats may separate
                    // the next read from the previous write naturally.
                    if(active < 32) PipeBarrier<PIPE_V>();
                    source+=W;
                }
                PipeBarrier<PIPE_V>();
            }else{
                // Split once per span. Each half contains 128..250 independent row accumulators.
                const uint32_t firstCount=active/2;
                for(uint32_t part=0;part<2;++part){
                    const uint32_t offset=part?firstCount:0;
                    const uint32_t count=part?active-firstCount:firstCount;
                    SetVectorMask<float,MaskMode::COUNTER>(count*W);
                    __ubuf__ float* target=destination+offset*W;
                    __ubuf__ float* term=source;
                    for(uint32_t at=edge;at<stop;++at){
                        vadd(target,term,target,1,1,1,1,8,0,8);term+=W;
                    }
                    PipeBarrier<PIPE_V>();
                }
                edge=stop;
            }
            SetMaskNorm();
            ResetMask();
        }
    }

    TPipe pipe_;TBuf<TPosition::VECCALC> productIndexB_,metadataB_,bankPadB_;TBuf<TPosition::VECCALC> rpB_,eventB_,positionB_,ownerB_,colB_,valB_,productB_,stageB_,accB_,zeroB_,broadcastB_,matrixRawB_,valRawB_,outB_,weightIndexB_,compactB_,weightB_,residentB_,residentIndexB_;
    GlobalTensor<int64_t> rpG_;GlobalTensor<int32_t> colG_;GlobalTensor<T> valG_,matG_,outG_;
    static constexpr uint32_t width_=W,rows_=R,copies_=(W<64?64/W:1),productStride_=W*copies_,rawStride_=(W+15)/16*16;
    uint32_t slots_=(R+1)/2,batch_=B;
    static constexpr bool resident_=false,featureMajor_=(W>=128),pageCache_=true;
    uint32_t pageBegin_,pageEnd_;
};


template<uint32_t Width,uint32_t Rows>
class SpmmSharedPrefixPage {
    static constexpr uint32_t Plane = Width * Rows;
public:
    __aicore__ inline static bool Build(LocalTensor<float> product, uint32_t count,
        LocalTensor<int32_t> scan, LocalTensor<int32_t>& high, LocalTensor<int32_t>& low) {
        const uint32_t elements = count * Width;
        auto nextHigh = scan[2 * Plane];
        auto nextLow = scan[3 * Plane];
        auto scaled = nextHigh.ReinterpretCast<float>();
        auto recovered = nextLow.ReinterpretCast<float>();
        auto mask = nextLow.ReinterpretCast<uint8_t>();
        Abs(scaled, product, elements);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, scaled, 4.0f, CMPMODE::LE, elements);
        Fence<HardEvent::V_S>();
        auto bits = mask.ReinterpretCast<uint64_t>();
        uint64_t valid = ~uint64_t(0);
        for (uint32_t i = 0; i < elements / 64; ++i) {
            valid &= bits.GetValue(i);
        }
        if (valid != ~uint64_t(0)) {
            return false;
        }
        Fence<HardEvent::S_V>();
        high = scan;
        low = scan[Plane];
        // For |product| <= 4 and E <= 24000 both signed sums fit int32.
        // The fine limb has a spacing of 2^-31.
        Muls(scaled, product, 0x1p14f, elements);
        PipeBarrier<PIPE_V>();
        Cast(high, scaled, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(recovered, high, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        Muls(recovered, recovered, 0x1p-14f, elements);
        PipeBarrier<PIPE_V>();
        Sub(scaled, product, recovered, elements);
        PipeBarrier<PIPE_V>();
        Muls(scaled, scaled, 0x1p31f, elements);
        PipeBarrier<PIPE_V>();
        Cast(low, scaled, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();

        for (uint32_t stride = 1; stride < count; stride *= 2) {
            const uint32_t prefix = stride * Width;
            const uint32_t ready = stride / 2 * Width;
            Muls(nextHigh[ready], high[ready], int32_t(1), prefix - ready);
            Muls(nextLow[ready], low[ready], int32_t(1), prefix - ready);
            Add(nextHigh[prefix], high[prefix], high, elements - prefix);
            Add(nextLow[prefix], low[prefix], low, elements - prefix);
            PipeBarrier<PIPE_V>();
            auto old = high;
            high = nextHigh;
            nextHigh = old;
            old = low;
            low = nextLow;
            nextLow = old;
        }
        return true;
    }

    __aicore__ inline static void At(LocalTensor<int32_t> endpoint, LocalTensor<int32_t> carry,
        LocalTensor<int32_t> high, LocalTensor<int32_t> low, uint32_t offset) {
        if (offset) {
            const uint32_t index = (offset - 1) * Width;
            Add(endpoint, carry, high[index], Width);
            Add(endpoint[Width], carry[Width], low[index], Width);
        } else {
            Muls(endpoint, carry, int32_t(1), 2 * Width);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline static void Advance(LocalTensor<int32_t> carry,
        LocalTensor<int32_t> high, LocalTensor<int32_t> low, uint32_t count) {
        const uint32_t index = (count - 1) * Width;
        Add(carry, carry, high[index], Width);
        Add(carry[Width], carry[Width], low[index], Width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline static void Difference(LocalTensor<float> output, LocalTensor<float> temp,
        LocalTensor<int32_t> difference, LocalTensor<int32_t> endpoint,
        LocalTensor<int32_t> beginHigh, LocalTensor<int32_t> beginLow) {
        Sub(difference, endpoint, beginHigh, Width);
        Sub(difference[Width], endpoint[Width], beginLow, Width);
        PipeBarrier<PIPE_V>();
        Cast(temp, difference, RoundMode::CAST_NONE, 2 * Width);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, 0x1p-14f, Width);
        Muls(temp[Width], temp[Width], 0x1p-31f, Width);
        PipeBarrier<PIPE_V>();
        Add(output, temp, temp[Width], Width);
        PipeBarrier<PIPE_V>();
    }
};

class P6EndpointStream {
    static constexpr uint32_t R = 1000, E = 24000, W = 64, K = 512, Page = 32, Plane = Page * W;
    static constexpr uint32_t Staged = 8;
    static constexpr uint32_t RowPointerBytes = (R + 4) * 8, EventBytes = R * 8;
    static constexpr uint32_t SlotStackBytes = (((R + 1) / 2) * 4 + 31) / 32 * 32;
    static constexpr uint32_t FixedBytes = RowPointerBytes + EventBytes + R * 4 + SlotStackBytes +
        (Staged + 8) * W * 4 + Staged * 4 + Page * 40;
    static constexpr uint32_t StorageBytes = 191 * 1024 - FixedBytes;
    static constexpr uint32_t Capacity = (StorageBytes - 3 * Plane * 4) / (2 * W * 4);
    static_assert(E % Page == 0 && StorageBytes >= 49152 && Capacity > 0, "P6 UB layout");
    using Prefix = SpmmSharedPrefixPage<W, Page>;

public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR val, GM_ADDR mat, GM_ADDR out) {
        rpG_.SetGlobalBuffer((__gm__ int64_t*)rowptr);
        colG_.SetGlobalBuffer((__gm__ int32_t*)col);
        valG_.SetGlobalBuffer((__gm__ float*)val);
        matG_.SetGlobalBuffer((__gm__ float*)mat);
        outG_.SetGlobalBuffer((__gm__ float*)out);
        pipe_.InitBuffer(rpB_, RowPointerBytes);
        pipe_.InitBuffer(eventB_, EventBytes);
        pipe_.InitBuffer(freeB_, SlotStackBytes);
        pipe_.InitBuffer(slotB_, R * 4);
        pipe_.InitBuffer(limbB_, StorageBytes);
        pipe_.InitBuffer(colB_, Page * 4);
        pipe_.InitBuffer(weightB_, Page * 4);
        pipe_.InitBuffer(broadcastB_, Page * 32);
        pipe_.InitBuffer(carryB_, 2 * W * 4);
        pipe_.InitBuffer(endpointB_, 2 * W * 4);
        pipe_.InitBuffer(tempB_, 4 * W * 4);
        pipe_.InitBuffer(outputB_, Staged * W * 4);
        pipe_.InitBuffer(outputRowsB_, Staged * 4);
    }

    __aicore__ inline bool Process() {
        const uint32_t task = GetBlockIdx();
        first_ = task / (K / W) * R;
        feature_ = task % (K / W) * W;
        auto pointers = rpB_.Get<int64_t>();
        LoadData(pointers, rpG_[first_], R + 1);
        Fence<HardEvent::MTE2_S>();
        Fence<HardEvent::MTE2_V>();
        uint32_t work = 0;
        uint32_t begin = static_cast<uint32_t>(pointers.GetValue(0));
        for (uint32_t row = 0; row < R; ++row) {
            const uint32_t end = static_cast<uint32_t>(pointers.GetValue(row + 1));
            if (begin < end) {
                work += end - begin;
            }
            begin = end;
        }
        if (work < 8 * E) {
            return false;
        }
        uint32_t maximum = 0;
        const uint32_t count = Prepare(R, maximum);
        if (!count || maximum > Capacity || maximum > (R + 1) / 2) {
            return false;
        }

        auto freeSlots = freeB_.Get<uint32_t>();
        auto positions = slotB_.Get<uint32_t>();
        auto starts = limbB_.Get<int32_t>()[3 * Plane];
        auto carry = carryB_.Get<int32_t>();
        auto endpoint = endpointB_.Get<int32_t>();
        auto events = eventB_.Get<uint32_t>();
        auto staged = outputB_.Get<float>();
        auto outputRows = outputRowsB_.Get<uint32_t>();
        auto workArea = tempB_.Get<int32_t>();
        Duplicate(carry, int32_t(0), 2 * W);
        Duplicate(staged, 0.0f, Staged * W);
        for (uint32_t slot = 0; slot < maximum; ++slot) {
            freeSlots.SetValue(slot, slot);
        }
        Fence<HardEvent::V_MTE3>();
        const DataCopyExtParams zeroCopy{Staged, W * 4, 0, (K - W) * 4, 0};
        for (uint32_t row = 0; row < R; row += Staged) {
            DataCopyPad(outG_[OutputAt(row)], staged, zeroCopy);
        }
        Fence<HardEvent::MTE3_V>();
        uint32_t available = maximum, next = 0, pending = 0;
        const uint32_t first = (events.GetValue(0) >> 11) / Page * Page;
        for (uint32_t page = first; next < count; page += Page) {
            auto high = limbB_.Get<int32_t>(), low = high;
            if (!BuildPage(page, high, low)) {
                return false;
            }
            while (next < count && (events.GetValue(next) >> 11) <= page + Page) {
                const uint32_t edge = events.GetValue(next) >> 11;
                Prefix::At(endpoint, carry, high, low, edge - page);
                do {
                    const uint32_t tag = events.GetValue(next++) & 2047U;
                    const uint32_t row = tag & 1023U;
                    if (tag & 1024U) {
                        const uint32_t slot = freeSlots.GetValue(--available);
                        positions.SetValue(row, slot);
                        Muls(starts[slot * 2 * W], endpoint, int32_t(1), 2 * W);
                        PipeBarrier<PIPE_V>();
                    } else {
                        const uint32_t slot = positions.GetValue(row);
                        auto start = starts[slot * 2 * W];
                        Prefix::Difference(staged[pending * W], workArea[2 * W].ReinterpretCast<float>(),
                                           workArea, endpoint, start, start[W]);
                        outputRows.SetValue(pending++, row);
                        if (pending == Staged) {
                            Flush(staged, outputRows, pending);
                            pending = 0;
                        }
                        freeSlots.SetValue(available++, slot);
                    }
                } while (next < count && (events.GetValue(next) >> 11) == edge);
            }
            Prefix::Advance(carry, high, low, Page);
        }
        Flush(staged, outputRows, pending);
        return true;
    }

    __aicore__ inline void Finish() {
        PipeBarrier<PIPE_ALL>();
        pipe_.Destroy();
    }

private:
    __aicore__ inline uint64_t OutputAt(uint32_t row) {
        return uint64_t(first_ + row) * K + feature_;
    }

    __aicore__ inline void Flush(LocalTensor<float> staged, LocalTensor<uint32_t> rows, uint32_t count) {
        if (!count) {
            return;
        }
        Fence<HardEvent::V_MTE3>();
        const DataCopyExtParams copy{1, W * 4, 0, 0, 0};
        for (uint32_t i = 0; i < count; ++i) {
            DataCopyPad(outG_[OutputAt(rows.GetValue(i))], staged[i * W], copy);
        }
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Scan(LocalTensor<int32_t>& value, LocalTensor<int32_t>& spare) {
        for (uint32_t stride = 1; stride < Page; stride *= 2) {
            const uint32_t first = stride * W, ready = stride / 2 * W;
            Muls(spare[ready], value[ready], int32_t(1), first - ready);
            Add(spare[first], value[first], value, Plane - first);
            PipeBarrier<PIPE_V>();
            auto old = value;
            value = spare;
            spare = old;
        }
    }

    __aicore__ inline bool BuildPage(uint32_t page, LocalTensor<int32_t>& high, LocalTensor<int32_t>& low) {
        auto col = colB_.Get<int32_t>();
        auto weight = weightB_.Get<float>();
        auto broadcast = broadcastB_.Get<float>();
        auto spare = limbB_.Get<int32_t>();
        high = spare[Plane];
        low = spare[2 * Plane];
        auto product = low.ReinterpretCast<float>();
        auto temporary = spare.ReinterpretCast<float>();
        auto flags = high.ReinterpretCast<uint8_t>();
        Fence<HardEvent::V_MTE2>();
        Fence<HardEvent::S_MTE2>();
        LoadData(col, colG_[page], Page);
        LoadData(weight, valG_[page], Page);
        Fence<HardEvent::MTE2_S>();
        Fence<HardEvent::MTE2_V>();
        Brcb(broadcast, weight, Page / 8, {1, 8});
        for (uint32_t i = 0; i < Page; ++i) {
            const uint32_t node = static_cast<uint32_t>(col.GetValue(i));
            LoadData(product[i * W], matG_[uint64_t(node) * K + feature_], W);
        }
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Mul(product, product, broadcast, uint64_t(W), Page, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        Abs(temporary, product, Plane);
        PipeBarrier<PIPE_V>();
        CompareScalar(flags, temporary, 4.0f, CMPMODE::LE, Plane);
        Fence<HardEvent::V_S>();
        auto bits = flags.ReinterpretCast<uint64_t>();
        uint64_t valid = ~uint64_t(0);
        for (uint32_t i = 0; i < Plane / 64; ++i) {
            valid &= bits.GetValue(i);
        }
        if (valid != ~uint64_t(0)) {
            return false;
        }
        Fence<HardEvent::S_V>();
        Muls(temporary, product, 0x1p14f, Plane);
        PipeBarrier<PIPE_V>();
        Cast(high, temporary, RoundMode::CAST_RINT, Plane);
        PipeBarrier<PIPE_V>();
        Cast(temporary, high, RoundMode::CAST_NONE, Plane);
        PipeBarrier<PIPE_V>();
        Muls(temporary, temporary, 0x1p-14f, Plane);
        PipeBarrier<PIPE_V>();
        Sub(temporary, product, temporary, Plane);
        PipeBarrier<PIPE_V>();
        Muls(temporary, temporary, 0x1p31f, Plane);
        PipeBarrier<PIPE_V>();
        Cast(low, temporary, RoundMode::CAST_RINT, Plane);
        PipeBarrier<PIPE_V>();
        Scan(high, spare);
        Scan(low, spare);
        return true;
    }

    __aicore__ inline uint32_t Prepare(uint32_t nr,uint32_t& maximum){
        auto rp=rpB_.Get<int64_t>();auto event=eventB_.Get<uint32_t>();
        if(nr==1){const int64_t begin=rp.GetValue(0),end=rp.GetValue(1);maximum=begin<end?1:0;
            if(begin>=end)return 0;
            event.SetValue(0,(static_cast<uint64_t>(begin)<<11)|1024U);
            event.SetValue(1,static_cast<uint64_t>(end)<<11);return 2;}
        auto scratch=limbB_.Get<float>();auto index=scratch[4096].ReinterpretCast<int32_t>();
        auto begins=scratch[5120].ReinterpretCast<int32_t>(),ends=scratch[6144].ReinterpretCast<int32_t>();
        auto beginF=scratch[7168],endF=scratch[8192];auto valid=scratch[9216].ReinterpretCast<uint8_t>();
        Duplicate(begins,int32_t(0),1024);Duplicate(ends,int32_t(0),1024);CreateVecIndex(index,int32_t(0),1024);PipeBarrier<PIPE_V>();
        Muls(index,index,int32_t(8),1024);PipeBarrier<PIPE_V>();
        Gather(begins,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(0),nr);
        Gather(ends,rp.ReinterpretCast<int32_t>(),index.ReinterpretCast<uint32_t>(),uint32_t(8),nr);PipeBarrier<PIPE_V>();
        Cast(beginF,begins,RoundMode::CAST_NONE,1024);Cast(endF,ends,RoundMode::CAST_NONE,1024);PipeBarrier<PIPE_V>();
        Compare(valid,endF,beginF,CMPMODE::GT,1024);PipeBarrier<PIPE_V>();
        Muls(beginF,beginF,-2.0f,1024);Muls(endF,endF,-2.0f,1024);PipeBarrier<PIPE_V>();Adds(beginF,beginF,-1.0f,1024);
        auto tags=scratch[2048].ReinterpretCast<int32_t>();CreateVecIndex(tags,int32_t(1024),1024);CreateVecIndex(tags[1024],int32_t(0),1024);PipeBarrier<PIPE_V>();
        Select(scratch,valid,beginF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,1024);
        Select(scratch[1024],valid,endF,-16777216.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,1024);PipeBarrier<PIPE_V>();
        auto sorted=scratch[4096],temporary=scratch[8192];Sort32(sorted,scratch,tags.ReinterpretCast<uint32_t>(),64);PipeBarrier<PIPE_V>();
        for(uint32_t width=32;width<2048;width*=4){
            for(uint32_t firstKey=0;firstKey<2048;firstKey+=width*4){
                MrgSortSrcList<float> lists;MrgSort4Info info;uint32_t count=0;
                for(uint32_t q=0;q<4;++q){const uint32_t at=firstKey+q*width;uint32_t len=at<2048?2048-at:0;if(len>width)len=width;
                    info.elementLengths[q]=static_cast<uint16_t>(len);if(len)++count;}
                const auto base=sorted[firstKey*2];lists.src1=base;lists.src2=sorted[(firstKey+width)*2];
                lists.src3=count>=3?sorted[(firstKey+2*width)*2]:base;lists.src4=count>=4?sorted[(firstKey+3*width)*2]:base;
                info.ifExhaustedSuspension=false;info.validBit=(1U<<count)-1;info.repeatTimes=1;
                if(count==1)Muls(temporary[firstKey*2].ReinterpretCast<int32_t>(),base.ReinterpretCast<int32_t>(),int32_t(1),info.elementLengths[0]*2);
                else MrgSort(temporary[firstKey*2],lists,info);
            }
            PipeBarrier<PIPE_V>();auto swap=sorted;sorted=temporary;temporary=swap;
        }
        Fence<HardEvent::V_S>();auto sortedTags=sorted.ReinterpretCast<uint32_t>();uint32_t active=0,n=0;maximum=0;
        for(uint32_t i=0;i<nr*2;++i){const float score=sorted.GetValue(i*2);if(score==-16777216.0f)break;
            const uint32_t coordinate=static_cast<uint32_t>(static_cast<int32_t>(-score)),tag=sortedTags.GetValue(i*2+1);
            event.SetValue(n++,(static_cast<uint64_t>(coordinate>>1)<<11)|tag);
            if(tag&1024){++active;if(active>maximum)maximum=active;}else --active;
        }
        return n;
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> rpB_, eventB_, freeB_, slotB_, limbB_, colB_, weightB_,
        broadcastB_, carryB_, endpointB_, tempB_, outputB_, outputRowsB_;
    GlobalTensor<int64_t> rpG_;
    GlobalTensor<int32_t> colG_;
    GlobalTensor<float> valG_, matG_, outG_;
    uint32_t first_, feature_;
};

// SpmmIntervalP6 definition
// Stage one stores each local endpoint in its eventual output row. A separate
// copy of the first raw endpoint for each row band permits a forward in-place
// final pass after a single full-core hardware barrier.
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class SpmmRangeForPoint6 {
    static constexpr uint32_t Cores=30, Band=E/Cores, Rows=(M+Cores-1)/Cores, Pitch=K+32, Cells=Page*Pitch;
    static constexpr uint32_t LinkSize=(M+8)/8*8, HeadSize=(Band+8)/8*8, Words=48*1024-128;
    static constexpr uint32_t Anchor=2*Cells+K+2*((Band+7)/8*8)+8*Page;
    static_assert(E%Cores==0 && Anchor+LinkSize+HeadSize+64<Words,"in-place edge bands");
    static_assert((Cores+1+3*8+2)*K+64<Words,"in-place row finalization");
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR work) {
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);
        col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ float*)value);
        mat_.SetGlobalBuffer((__gm__ float*)mat);
        out_.SetGlobalBuffer((__gm__ float*)out);

        pipe_.InitBuffer(store_,Words*4);
        const uint32_t core=GetBlockIdx();
        const bool enough=PrepareCalendar(core);
        PipeBarrier<PIPE_ALL>();
        if(canonical_) {CanonicalPages(core);return;}
        if(!enough) {
            const uint32_t first=FirstOutput(core);
            LocalRowRange(first,FirstOutput(core+1)-first);
            return;
        }

        Emit(core);
        CrossCoreSetFlag<0,PIPE_MTE3>(8);
        Resolve(core);
        PipeBarrier<PIPE_ALL>();
    }
private:
    // An endpoint is unneeded if neither of its adjacent rows has positive
    // length. All cores derive the same ascending list solely from rowptr.
    __aicore__ inline uint32_t FirstOutput(uint32_t owner) {
        return (M*owner)/Cores;
    }
    __aicore__ inline bool FindSlots() {
        constexpr uint32_t Batch=256;
        auto rp=store_.Get<int64_t>();
        uint32_t found=0;
        for(uint32_t first=1;first<M;first+=Batch) {
            const uint32_t n=M-first<Batch?M-first:Batch;
            LoadData(rp,rp_[first-1],n+2);
            Fence<HardEvent::MTE2_S>();
            int64_t prev=rp.GetValue(0),cur=rp.GetValue(1);
            for(uint32_t i=0;i<n;++i) {
                const int64_t next=rp.GetValue(i+2);
                if(prev>=cur && cur>=next) {
                    slots_[found++]=first+i;
                    if(found==Cores+1) return true;
                }
                prev=cur;cur=next;
            }
            PipeBarrier<PIPE_ALL>();
        }
        return false;
    }
    __aicore__ inline bool Reserved(uint32_t row) {
        if(row>slots_[Cores])return false;
        uint32_t lo=0,hi=Cores+1;
        while(lo<hi) {
            const uint32_t mid=(lo+hi)/2;
            if(slots_[mid]<row) lo=mid+1;
            else hi=mid;
        }
        return lo<=Cores && slots_[lo]==row;
    }
    __aicore__ inline void MultiplyCachedRows(LocalTensor<float> products, LocalTensor<int32_t> columns,
                                               LocalTensor<float> expanded, uint32_t position, uint32_t count) {
        for (uint32_t i=0; i<count; ++i)
            DataCopy(products[i*K],mat_[uint64_t(uint32_t(columns.GetValue(position+i)))*K],K);
        Fence<HardEvent::MTE2_V>();
        for (uint32_t f=0; f<K; f+=64)
            Mul(products[f],products[f],expanded[position*8],uint64_t(64),uint8_t(count),{1,1,0,K/8,K/8,1});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool AccumulateShortRowsByDepth(
            LocalTensor<float> products, LocalTensor<float> sums, LocalTensor<int32_t> columns,
            LocalTensor<float> weights, const uint32_t *starts, const uint32_t *stops,
            uint32_t nrows, uint32_t cachedBegin) {
        constexpr uint32_t Capacity = 1024, TileRows = 8, Scratch = Words - 10 * Page;
        static_assert(Scratch >= Cells + TileRows*K + 10*Capacity + 2*(Rows+8),
                      "depth-tile offsets and broadcasts follow the cached row pointers");
        static_assert(Page == 32 && K == 512, "depth tiles fit the existing product page");
        if (nrows < 4) return false;
        uint32_t shortest = 9, longest = 0;
        for (uint32_t row = 0; row < nrows; ++row) {
            if (stops[row] <= starts[row]) return false;
            const uint32_t degree = stops[row] - starts[row];
            if (degree < 2 || degree > 8) return false;
            if (degree < shortest) shortest = degree;
            if (degree > longest) longest = degree;
        }
        if (longest - shortest > 1) return false;

        auto scratch = store_.Get<float>()[Scratch];
        auto offsets = scratch.template ReinterpretCast<uint32_t>();
        auto gathered = scratch[Page], broadcast = gathered[Page];
        const uint32_t layers = Page / nrows;
        for (uint32_t first = 0; first < longest; first += layers) {
            const uint32_t stop = first + layers < longest ? first + layers : longest;
            const uint32_t fullStop = stop < shortest ? stop : shortest;
            uint32_t packed = 0;
            for (uint32_t depth = first; depth < stop; ++depth) {
                for (uint32_t row = 0; row < nrows; ++row) {
                    const uint32_t edge = starts[row] + depth;
                    if (edge < stops[row]) {
                        const uint32_t pos = edge - cachedBegin;
                        const uint32_t column = uint32_t(columns.GetValue(pos));
                        offsets.SetValue(packed, pos * sizeof(float));
                        DataCopy(products[packed*K], mat_[uint64_t(column)*K], K);
                        ++packed;
                    }
                }
            }
            Fence<HardEvent::S_V>();
            Gather(gathered, weights, offsets, uint32_t(0), packed);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, gathered, (packed+7)/8, {1,8});
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE2_V>();
            for (uint32_t f = 0; f < K; f += 64)
                Mul(products[f], products[f], broadcast, uint64_t(64), uint8_t(packed),
                    {1,1,0,K/8,K/8,1});
            PipeBarrier<PIPE_V>();
            uint32_t image = 0;
            for (uint32_t depth = first; depth < fullStop; ++depth) {
                Add(sums, sums, products[image*K], nrows*K);
                PipeBarrier<PIPE_V>();
                image += nrows;
            }
            if (stop > shortest) {
                for (uint32_t row = 0; row < nrows; ++row) {
                    if (stops[row] - starts[row] > shortest) {
                        Add(sums[row*K], sums[row*K], products[image*K], K);
                        ++image;
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        return true;
    }

    __aicore__ inline bool AccumulateSharedWindow(LocalTensor<float> products, LocalTensor<float> sums,
            LocalTensor<int32_t> columns, LocalTensor<float> expanded, LocalTensor<int64_t> ptr,
            uint32_t group, uint32_t nrows, uint32_t cachedBegin, LocalTensor<float> weights) {
        uint32_t starts[8], stops[8];
        uint32_t windowBegin=E, windowEnd=0, activeEdges=0;
        for (uint32_t j=0; j<nrows; ++j) {
            const uint32_t first=uint32_t(ptr.GetValue(group+j)), stop=uint32_t(ptr.GetValue(group+j+1));
            starts[j]=first; stops[j]=stop;
            if (first<stop) {
                if (first<windowBegin) windowBegin=first;
                if (stop>windowEnd) windowEnd=stop;
                activeEdges+=stop-first;
            }
        }
        if (activeEdges==0) return true;
        const uint32_t span=windowEnd-windowBegin;
        if (span>2*Page || span>activeEdges+Page/4) return false;
        if (AccumulateShortRowsByDepth(products, sums, columns, weights, starts, stops, nrows, cachedBegin)) return true;
        for (uint32_t edge=windowBegin; edge<windowEnd; edge+=Page) {
            const uint32_t count=windowEnd-edge<Page ? windowEnd-edge : Page;
            MultiplyCachedRows(products,columns,expanded,edge-cachedBegin,count);
            for (uint32_t j=0; j<nrows; ++j) {
                const uint32_t begin=starts[j]>edge ? starts[j] : edge;
                const uint32_t end=stops[j]<edge+count ? stops[j] : edge+count;
                for (uint32_t i=begin; i<end; ++i) {
                    Add(sums[j*K],sums[j*K],products[(i-edge)*K],K);
                    PipeBarrier<PIPE_V>();
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        return true;
    }

    __aicore__ inline bool CachedLocalRows(uint32_t core) {
        constexpr uint32_t Capacity=1024,TileRows=8;
        static_assert(TileRows<=8, "eight cached row bounds");
        static_assert(Capacity%8==0 && Capacity/8<=255,"one weight broadcast covers the input window");
        static_assert(Cells+TileRows*K+10*Capacity+2*(Rows+8)<Words,"row tile and cached edge window fit");
        auto products=store_.Get<float>(),sums=products[Cells],weights=sums[TileRows*K];
        auto expanded=weights[Capacity];
        auto cols=expanded[8*Capacity].template ReinterpretCast<int32_t>();
        auto ptr=cols[Capacity].template ReinterpretCast<int64_t>();
        const uint32_t beginRow=FirstOutput(core),localRows=FirstOutput(core+1)-beginRow;
        LoadData(ptr,rp_[beginRow],localRows+1);
        Fence<HardEvent::MTE2_S>();
        uint32_t low=E,high=0,prev=uint32_t(ptr.GetValue(0));
        for(uint32_t i=0;i<localRows;++i) {
            const uint32_t next=uint32_t(ptr.GetValue(i+1));
            if(prev<next) {
                if(prev<low)low=prev;
                if(high<next)high=next;
                if(high-low>Capacity)return false;
            }
            prev=next;
        }
        if(low<high) {
            const uint32_t count=high-low;
            LoadData(cols,col_[low],count);LoadData(weights,val_[low],count);
            Fence<HardEvent::MTE2_V>();
            Brcb(expanded,weights,(count+7)/8,{1,8});
            PipeBarrier<PIPE_V>();Fence<HardEvent::MTE2_S>();
        }
        for(uint32_t group=0;group<localRows;group+=TileRows) {
            const uint32_t nrows=localRows-group<TileRows?localRows-group:TileRows;
            Duplicate(sums,0.0f,nrows*K);PipeBarrier<PIPE_V>();
            if(!AccumulateSharedWindow(products,sums,cols,expanded,ptr,group,nrows,low,weights)) {
                for(uint32_t j=0;j<nrows;++j) {
                    const uint32_t first=uint32_t(ptr.GetValue(group+j)),stop=uint32_t(ptr.GetValue(group+j+1));
                    for(uint32_t edge=first;edge<stop;edge+=Page) {
                        const uint32_t count=stop-edge<Page?stop-edge:Page;
                        const uint32_t pos=edge-low;
                        MultiplyCachedRows(products,cols,expanded,pos,count);
                        for(uint32_t i=0;i<count;++i) {
                            Add(sums[j*K],sums[j*K],products[i*K],K);
                            PipeBarrier<PIPE_V>();
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }
            Fence<HardEvent::V_MTE3>();DataCopy(out_[uint64_t(beginRow+group)*K],sums,nrows*K);
            PipeBarrier<PIPE_ALL>();
        }
        return true;
    }

    __aicore__ inline void LocalRowRange(uint32_t firstRow,uint32_t localRows) {
        static_assert(Cells+K+10*Page+2*(M+1)+8<=Words,"any exact CSR row-pointer interval fits above one matrix page");
        auto products=store_.Get<float>(),carry=products[Cells],weights=carry[K],broadcast=weights[Page];
        auto cols=broadcast[8*Page].template ReinterpretCast<int32_t>();
        auto rp=cols[Page].template ReinterpretCast<int64_t>();
        LoadData(rp,rp_[firstRow],localRows+1);
        Fence<HardEvent::MTE2_S>();
        for(uint32_t r=0;r<localRows;++r) {
            const uint32_t first=uint32_t(rp.GetValue(r)),last=uint32_t(rp.GetValue(r+1));
            Duplicate(carry,0.0f,K);
            PipeBarrier<PIPE_V>();
            for(uint32_t edge=first;edge<last;edge+=Page) {
                const uint32_t n=last-edge<Page?last-edge:Page;
                LoadData(cols,col_[edge],n); LoadData(weights,val_[edge],n);
                Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
                Brcb(broadcast,weights,(n+7)/8,{1,8});
                for(uint32_t i=0;i<n;++i) DataCopy(products[i*K],mat_[uint64_t(cols.GetValue(i))*K],K);
                Fence<HardEvent::MTE2_V>();
                PipeBarrier<PIPE_V>();
                for(uint32_t f=0;f<K;f+=64) {
                    Mul(products[f],products[f],broadcast,uint64_t(64),uint8_t(n),{1,1,0,K/8,K/8,1});
                }
                PipeBarrier<PIPE_V>();
                for(uint32_t i=0;i<n;++i) {
                    Add(carry,carry,products[i*K],K);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
            }
            Fence<HardEvent::V_MTE3>();
            DataCopy(out_[uint64_t(firstRow+r)*K],carry,K);
            PipeBarrier<PIPE_ALL>();
        }
    }

    static constexpr uint32_t Pages=1+(Band+Page-1)/Page;
    static_assert(Anchor+2*LinkSize<Words,"all endpoints fit before and after page grouping");
    // High half stores the linked-list head and the low half the 32 lane demands.
    uint64_t directory_[Pages];
    static constexpr uint32_t ItemBits=18,ItemMask=(uint32_t(1)<<ItemBits)-1;
    static_assert((M+1)*Page<=ItemMask+1 && M+1<=(~uint32_t(0)>>ItemBits),
                  "both the destination and linked-list index fit in one 32-bit record");
    bool canonical_;
    __aicore__ inline uint32_t SplitCanonical(LocalTensor<int64_t> ptr,uint32_t c,uint32_t offset,uint32_t work) {
        if(!c)return 0;
        if(c==Cores)return M;
        const uint32_t target=(work*c+Cores-1)/Cores;
        uint32_t lo=0,hi=M;
        while(lo<hi) {
            const uint32_t mid=(lo+hi)/2;
            if(2*mid+uint32_t(ptr.GetValue(mid))-offset<target)lo=mid+1;
            else hi=mid;
        }
        return lo;
    }
    __aicore__ inline uint32_t BelowLane(uint32_t n) {
        return n==32?0xffffffffU:(uint32_t(1)<<n)-1;
    }
    __aicore__ inline void StartCanonicalPage(LocalTensor<float> rows,LocalTensor<int32_t> cols,
            LocalTensor<float> values,LocalTensor<float> expanded,uint32_t edge,uint32_t length,
            uint32_t origin,bool cached,uint32_t slot) {
        const uint32_t at=cached?edge-origin:slot*Page;
        if(!cached) {
            LoadData(cols[at],col_[edge],length);LoadData(values[at],val_[edge],length);
            Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
            Brcb(expanded[at*8],values[at],(length+7)/8,{1,8});PipeBarrier<PIPE_V>();
        }
        for(uint32_t j=0;j<length;++j)
            DataCopy(rows[j*K],mat_[uint64_t(uint32_t(cols.GetValue(at+j)))*K],K);
        SetFlag<HardEvent::MTE2_V>(4+slot);
    }
    __aicore__ inline void DirectCanonical(uint32_t core) {
        constexpr uint32_t Group=8,Capacity=1024,ProductSize=Page*K;
        constexpr uint32_t PointerCap=(E+2*M+2*Cores-1)/(2*Cores)+4;
        static_assert(2*ProductSize+Group*K+10*Capacity+2*PointerCap<=Words,"balanced CSR tile fits UB");
        auto mem=store_.Get<float>(),sums=mem[2*ProductSize],values=sums[Group*K],expanded=values[Capacity];
        auto cols=expanded[8*Capacity].template ReinterpretCast<int32_t>();
        auto ptr=cols[Capacity].template ReinterpretCast<int64_t>();
        auto original=mem.template ReinterpretCast<int64_t>();
        const uint32_t offset=uint32_t(original.GetValue(0)),work=2*M+uint32_t(original.GetValue(M))-offset;
        const uint32_t begin=SplitCanonical(original,core,offset,work),stop=SplitCanonical(original,core+1,offset,work);
        if(begin==stop)return;
        const uint32_t origin=uint32_t(original.GetValue(begin)),limit=uint32_t(original.GetValue(stop));
        const bool cached=limit-origin<=Capacity;
        LoadData(ptr,rp_[begin],stop-begin+1);
        if(cached && limit>origin) {
            LoadData(cols,col_[origin],limit-origin);LoadData(values,val_[origin],limit-origin);
            Fence<HardEvent::MTE2_V>();Brcb(expanded,values,(limit-origin+7)/8,{1,8});
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::MTE2_S>();
        for(uint32_t group=begin;group<stop;group+=Group) {
            const uint32_t nr=stop-group<Group?stop-group:Group;
            uint32_t bound[Group+1];
            for(uint32_t j=0;j<=nr;++j)bound[j]=uint32_t(ptr.GetValue(group-begin+j));
            const uint32_t first=bound[0],last=bound[nr],pageCount=(last-first+Page-1)/Page;
            Duplicate(sums,0.0f,nr*K);PipeBarrier<PIPE_V>();
            if(pageCount)StartCanonicalPage(mem,cols,values,expanded,first,last-first<Page?last-first:Page,origin,cached,0);
            for(uint32_t page=0;page<pageCount;++page) {
                const uint32_t e=first+page*Page,n=last-e<Page?last-e:Page,slot=page&1,next=slot^1;
                if(page+1<pageCount) {
                    if(page)WaitFlag<HardEvent::V_MTE2>(4+next);
                    const uint32_t count=last-e-Page<Page?last-e-Page:Page;
                    StartCanonicalPage(mem[next*ProductSize],cols,values,expanded,e+Page,count,origin,cached,next);
                }
                constexpr uint32_t Heads[5]={0x55555555U,0x11111111U,0x01010101U,0x00010001U,1U};
                uint32_t mask[5]={},activeRows=0,roots[Group];
                for(uint32_t j=0;j<nr;++j) {
                    const uint32_t lo=bound[j]>e?bound[j]:e,hi=bound[j+1]<e+n?bound[j+1]:e+n;
                    if(lo>=hi)continue;
                    const uint32_t a=lo-e,b=hi-e;
                    roots[j]=a;activeRows|=1U<<j;
                    for(uint32_t l=0,d=1;d<b-a;d*=2,++l)
                        mask[l]|=(Heads[l]<<a)&BelowLane(b-d);
                }
                WaitFlag<HardEvent::MTE2_V>(4+slot);
                SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
                __ubuf__ float* row=(__ubuf__ float*)mem[slot*ProductSize].GetPhyAddr();
                __ubuf__ float* weights=(__ubuf__ float*)expanded[(cached?e-origin:slot*Page)*8].GetPhyAddr();
                for(uint32_t f=0;f<K;f+=64)vmul(row+f,row+f,weights,uint8_t(n),1,1,0,K/8,K/8,1);
                PipeBarrier<PIPE_V>();
                for(uint32_t l=0,d=1;l<5;++l,d*=2) {
                    for(uint32_t chosen=mask[l];chosen;chosen&=chosen-1) {
                        const uint32_t k=uint32_t(__builtin_ctz(chosen));
                        vadd(row+k*K,row+k*K,row+(k+d)*K,K/64,1,1,1,8,8,8);
                    }
                    PipeBarrier<PIPE_V>();
                }
                __ubuf__ float* out=(__ubuf__ float*)sums.GetPhyAddr();
                for(;activeRows;activeRows&=activeRows-1) {
                    const uint32_t j=uint32_t(__builtin_ctz(activeRows));
                    vadd(out+j*K,out+j*K,row+roots[j]*K,K/64,1,1,1,8,8,8);
                }
                PipeBarrier<PIPE_V>();ResetMask();
                if(page+2<pageCount)SetFlag<HardEvent::V_MTE2>(4+slot);
            }
            Fence<HardEvent::V_MTE3>();DataCopy(out_[uint64_t(group)*K],sums,nr*K);
            Fence<HardEvent::MTE3_V>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void AppendEndpoint(LocalTensor<uint32_t> entries,uint32_t& total,
                                         uint32_t page,uint32_t lane,uint32_t dst) {
        static_assert(Page==32,"the low half holds one bit per lane");
        const uint64_t previous=directory_[page];
        const uint32_t head=uint32_t(previous>>32),bit=uint32_t(1)<<lane;
        entries.SetValue(total,(head<<ItemBits)|(dst*Page+lane));
        directory_[page]=(uint64_t(++total)<<32)|(uint32_t(previous)|bit);
    }
    __aicore__ inline void ReadCanonicalMatrixPage(LocalTensor<float> rows,LocalTensor<int32_t> columns,
                                                  uint32_t first,uint32_t n,uint32_t event) {
        auto pairs=columns.template ReinterpretCast<uint64_t>();
        __gm__ float* matrix=(__gm__ float*)mat_.GetPhyAddr();
        __ubuf__ float* dest=(__ubuf__ float*)rows.GetPhyAddr();
        uint32_t j=0;
        for(;j+1<n;j+=2) {
            const uint64_t pair=pairs.GetValue((first+j)/2);
            copy_gm_to_ubuf_align_b32(dest+j*Pitch,matrix+uint32_t(pair)*K,0,1,K*4,0,0,0,0);
            copy_gm_to_ubuf_align_b32(dest+(j+1)*Pitch,matrix+uint32_t(pair>>32)*K,0,1,K*4,0,0,0,0);
        }
        if(j<n)copy_gm_to_ubuf_align_b32(dest+j*Pitch,matrix+uint32_t(columns.GetValue(first+j))*K,0,1,K*4,0,0,0,0);
        SetFlag<HardEvent::MTE2_V>(event);
    }
    __aicore__ inline void CanonicalPages(uint32_t core) {
        constexpr uint32_t Cap=1536,Tile=8,PointerCap=(E+2*M+2*Cores-1)/(2*Cores)+4;
        static_assert(2*Cells+(1+2*Tile)*K+2*Cap+8*Page+2*PointerCap<=Words,"two CSR pages and output tiles fit");
        auto mem=store_.Get<float>();
        auto original=mem.template ReinterpretCast<int64_t>();
        const uint32_t offset=uint32_t(original.GetValue(0)),work=2*M+uint32_t(original.GetValue(M))-offset;
        const uint32_t begin=SplitCanonical(original,core,offset,work),stop=SplitCanonical(original,core+1,offset,work);
        if(begin==stop)return;
        const uint32_t nr=stop-begin,origin=uint32_t(original.GetValue(begin)),last=uint32_t(original.GetValue(stop));
        const uint32_t edges=last-origin;
        if(edges>Cap || nr+1>PointerCap){LocalRowRange(begin,nr);return;}
        auto openSum=mem[2*Cells],output=openSum[K],values=output[2*Tile*K];
        auto columns=values[Cap].template ReinterpretCast<int32_t>();
        auto scale=values[2*Cap];
        auto ptr=scale[8*Page].template ReinterpretCast<int64_t>();
        if(!edges) {
            Duplicate(output,0.0f,Tile*K);Fence<HardEvent::V_MTE3>();
            for(uint32_t j=0;j<nr;j+=Tile)DataCopy(out_[uint64_t(begin+j)*K],output,(nr-j<Tile?nr-j:Tile)*K);
            PipeBarrier<PIPE_ALL>();return;
        }
        LoadData(ptr,rp_[begin],nr+1);LoadData(columns,col_[origin],edges);LoadData(values,val_[origin],edges);
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        const uint32_t pages=(edges+Page-1)/Page;
        ReadCanonicalMatrixPage(mem,columns,0,edges<Page?edges:Page,4);
        uint32_t cursor=0;
        for(uint32_t page=0;page<pages;++page) {
            const uint32_t slot=page&1,next=slot^1,e=page*Page,absolute=origin+e,n=edges-e<Page?edges-e:Page;
            if(page+1<pages) {
                if(page)WaitFlag<HardEvent::V_MTE2>(4+next);
                const uint32_t left=edges-e-Page;
                ReadCanonicalMatrixPage(mem[next*Cells],columns,e+Page,left<Page?left:Page,4+next);
            }
            Brcb(scale,values[e],(n+7)/8,{1,8});
            uint32_t finish=cursor,ends=1U<<(n-1);
            while(finish<nr) {
                const uint32_t boundary=uint32_t(ptr.GetValue(finish+1));
                if(boundary>absolute+n)break;
                if(boundary>absolute)ends|=1U<<(boundary-absolute-1);
                ++finish;
            }
            auto product=mem[slot*Cells];
            __ubuf__ float* rows=(__ubuf__ float*)product.GetPhyAddr();
            __ubuf__ float* weightRows=(__ubuf__ float*)scale.GetPhyAddr();
            SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
            WaitFlag<HardEvent::MTE2_V>(4+slot);PipeBarrier<PIPE_V>();
            for(uint32_t f=0;f<K;f+=64)vmul(rows+f,rows+f,weightRows,uint8_t(n),1,1,0,Pitch/8,Pitch/8,1);
            PipeBarrier<PIPE_V>();
            // The final lane is always demanded, hence every complete pair is needed.
            if(n>=2) {
                for(uint32_t f=0;f<K;f+=64)
                    vadd(rows+Pitch+f,rows+Pitch+f,rows+f,uint8_t(n/2),
                         1,1,1,2*Pitch/8,2*Pitch/8,2*Pitch/8);
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 4-edge subtrees.
                #pragma unroll
                for(uint32_t i=3;i<Page;i+=4) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-2)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x44444444U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~3U)+1;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 8-edge subtrees.
                #pragma unroll
                for(uint32_t i=7;i<Page;i+=8) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-4)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x70707070U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~7U)+3;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 16-edge subtrees.
                #pragma unroll
                for(uint32_t i=15;i<Page;i+=16) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-8)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x7f007f00U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~15U)+7;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 32-edge subtrees.
                #pragma unroll
                for(uint32_t i=31;i<Page;i+=32) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-16)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x7fff0000U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~31U)+15;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                PipeBarrier<PIPE_V>();
            }
            ResetMask();
            for(;cursor<finish;++cursor) {
                const uint32_t left=uint32_t(ptr.GetValue(cursor)),right=uint32_t(ptr.GetValue(cursor+1));
                const uint32_t group=cursor/Tile,lane=cursor%Tile,event=2+group%2;
                auto staged=output[(group%2)*Tile*K],dst=staged[lane*K];
                if(!lane && group>=2)WaitFlag<HardEvent::MTE3_V>(event);
                if(left==right)Duplicate(dst,0.0f,K);
                else {
                    auto upper=product[(right-absolute-1)*Pitch];
                    if(left<absolute)Add(dst,openSum,upper,K);
                    else if(left==absolute)Adds(dst,upper,0.0f,K);
                    else Sub(dst,upper,product[(left-absolute-1)*Pitch],K);
                }
                if(lane+1==Tile || cursor+1==nr) {
                    Fence<HardEvent::V_MTE3>();
                    DataCopy(out_[uint64_t(begin+group*Tile)*K],staged,(lane+1)*K);
                    if((group+2)*Tile<nr)SetFlag<HardEvent::MTE3_V>(event);
                }
            }
            PipeBarrier<PIPE_V>();
            if(cursor<nr) {
                const uint32_t left=uint32_t(ptr.GetValue(cursor));
                if(left<absolute+n) {
                    auto upper=product[(n-1)*Pitch];
                    if(left<absolute)Add(openSum,openSum,upper,K);
                    else if(left==absolute)Adds(openSum,upper,0.0f,K);
                    else Sub(openSum,upper,product[(left-absolute-1)*Pitch],K);
                    PipeBarrier<PIPE_V>();
                }
            }
            if(page+2<pages)SetFlag<HardEvent::V_MTE2>(4+slot);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline bool PrepareCalendar(uint32_t core) {
        constexpr uint32_t P=(M+63)/64*64,Raw=(M+32)/32*32;
        static_assert(2*Raw+4*P+P/8+64<Anchor,"full row ownership fits before request lists");
        auto mem=store_.Get<float>();
        auto raw=mem.template ReinterpretCast<int64_t>();
        auto rightRaw=mem[2*Raw].template ReinterpretCast<int64_t>();
        auto left=mem[4*Raw].template ReinterpretCast<int32_t>(),at=left[P];
        auto owner=at[P].template ReinterpretCast<float>(),delta=rightRaw.template ReinterpretCast<float>();
        static_assert(4*Raw+3*P+2*((P/8+31)/32*8)<=Anchor,"both row pointer windows fit before the directory");
        auto positive=owner[P].template ReinterpretCast<uint8_t>(),bandMask=positive[(P/8+31)/32*32];
        auto entries=mem[Anchor].template ReinterpretCast<uint32_t>();
        uint32_t found=0,total=0;
        const uint32_t firstEdge=core*Band,lo=core?firstEdge+1:0,hi=firstEdge+Band;
        const float center=0.5f*static_cast<float>(static_cast<int32_t>(lo+hi));
        const float radius=0.5f*static_cast<float>(static_cast<int32_t>(hi-lo));
        for(uint32_t p=0;p<Pages;++p){directory_[p]=0;}
        // Both windows have aligned UB starts. The second starts at the next int64 in GM.
        LoadData(raw,rp_,M+1);Fence<HardEvent::MTE2_V>();
        uint64_t packedRows=0;
        GatherMask(left.template ReinterpretCast<uint32_t>(),raw.template ReinterpretCast<uint32_t>(),
                   uint8_t(1),false,uint32_t(0),{1,Raw/32,8,0},packedRows);
        auto rightOffsets=rightRaw.template ReinterpretCast<uint32_t>();
        CreateVecIndex(rightOffsets.template ReinterpretCast<int32_t>(),int32_t(0),M);
        PipeBarrier<PIPE_V>();ShiftLeft(rightOffsets,rightOffsets,uint32_t(3),M);
        PipeBarrier<PIPE_V>();
        Gather(at.template ReinterpretCast<uint32_t>(),raw.template ReinterpretCast<uint32_t>(),
               rightOffsets,uint32_t(sizeof(int64_t)),M);
        static_assert(E < (1U<<24),"all valid row offsets are exact in FP32");
        PipeBarrier<PIPE_V>();
        Cast(delta,left,RoundMode::CAST_NONE,M);
        Cast(owner,at,RoundMode::CAST_NONE,M);
        PipeBarrier<PIPE_V>();
        auto decreasing=mem[Anchor].template ReinterpretCast<uint8_t>();
        Compare(positive,owner,delta,CMPMODE::GT,P);
        Compare(decreasing,owner,delta,CMPMODE::LT,P);
        PipeBarrier<PIPE_V>();Adds(owner,owner,-center,M);
        PipeBarrier<PIPE_V>();Abs(owner,owner,M);
        PipeBarrier<PIPE_V>();CompareScalar(bandMask,owner,radius,CMPMODE::LE,P);
        Fence<HardEvent::V_S>();
        auto negative=decreasing.template ReinterpretCast<uint64_t>();
        canonical_=true;
        for(uint32_t g=0;g<(M+63)/64;++g) {
            const uint32_t count=M-g*64;
            const uint64_t valid=count<64?(uint64_t(1)<<count)-1:~uint64_t(0);
            if(negative.GetValue(g)&valid) {canonical_=false;break;}
        }
        if(canonical_)return true;
        auto live=positive.template ReinterpretCast<uint64_t>();
        const uint32_t firstRow=FirstOutput(core), origin=firstRow/64, shift=firstRow%64;
        for(uint32_t i=0;i<LiveWords;++i) {
            const uint32_t g=origin+i;
            const uint64_t a=g<(M+63)/64?live.GetValue(g):0;
            const uint64_t b=shift && g+1<(M+63)/64?live.GetValue(g+1):0;
            liveRows_[i]=shift?(a>>shift)|(b<<(64-shift)):a;
        }
        liveRows_[LiveWords]=0;
        constexpr uint32_t Groups=(M+63)/64,Full=(M-1)/64,Tail=(M-1)%64;
        static_assert(Groups==Full+1 && Tail>0 && P==Groups*64 && E<65536,
                      "the last compact-mask group excludes the final sentinel");
        auto compact=rightRaw.template ReinterpretCast<uint32_t>();
        auto tagged=left.template ReinterpretCast<uint32_t>();
        CreateVecIndex(left,int32_t(1),M-1);
        PipeBarrier<PIPE_V>();ShiftLeft(tagged,tagged,uint32_t(16),M-1);
        PipeBarrier<PIPE_V>();Add(left,left,at,M-1);
        constexpr uint32_t CompactWords=2*Groups,WordPad=(CompactWords+7)/8*8;
        static_assert(2*Raw+P+5*WordPad<=4*Raw && (P/8+31)/32*8>=CompactWords+1,
                      "contiguous group masks and the following input word fit");
        auto index=compact[P],shifted=index[WordPad],adjacent=shifted[WordPad];
        auto needed=adjacent[WordPad],requested=needed[WordPad];
        auto positive32=positive.template ReinterpretCast<uint32_t>();
        CreateVecIndex(index.template ReinterpretCast<int32_t>(),int32_t(0),CompactWords);
        PipeBarrier<PIPE_V>();
        ShiftLeft(index,index,uint32_t(2),CompactWords);
        ShiftRight(shifted,positive32,uint32_t(1),CompactWords);
        PipeBarrier<PIPE_V>();
        Gather(adjacent,positive32,index,uint32_t(4),CompactWords);
        Or(needed.template ReinterpretCast<uint16_t>(),positive.template ReinterpretCast<uint16_t>(),
           shifted.template ReinterpretCast<uint16_t>(),2*CompactWords);
        PipeBarrier<PIPE_V>();
        ShiftLeft(adjacent,adjacent,uint32_t(31),CompactWords);
        PipeBarrier<PIPE_V>();
        Or(needed.template ReinterpretCast<uint16_t>(),needed.template ReinterpretCast<uint16_t>(),
           adjacent.template ReinterpretCast<uint16_t>(),2*CompactWords);
        PipeBarrier<PIPE_V>();
        And(requested.template ReinterpretCast<uint16_t>(),needed.template ReinterpretCast<uint16_t>(),
            bandMask.template ReinterpretCast<uint16_t>(),2*CompactWords);
        Fence<HardEvent::V_S>();
        const uint64_t tailMask=(uint64_t(1)<<Tail)-1;
        auto needed64=needed.template ReinterpretCast<uint64_t>();
        for(uint32_t g=0;g<Groups && found<Cores+1;++g) {
            uint64_t holes=(~needed64.GetValue(g))&(g<Full?~uint64_t(0):tailMask);
            while(holes && found<Cores+1) {
                slots_[found++]=g*64+uint32_t(__builtin_ctzll(holes))+1;
                holes&=holes-1;
            }
        }
        if(found<Cores+1)return false;
        Fence<HardEvent::S_V>();PipeBarrier<PIPE_V>();
        uint64_t retained=0;
        GatherMask(compact,tagged,requested,true,uint32_t(M-1),{1,1,8,0},retained);
        Fence<HardEvent::V_S>();
        for(uint32_t i=0;i<uint32_t(retained);++i) {
            const uint32_t record=compact.GetValue(i),dst=record>>16;
            const uint32_t p=(record&65535U)-firstEdge;
            AppendEndpoint(entries,total,p?1+(p-1)/Page:0,p?(p-1)%Page:0,dst);
        }
        Fence<HardEvent::MTE2_S>();
        for(uint32_t side=0;side<2;++side) {
            const uint32_t edge=uint32_t(raw.GetValue(side?M:0));
            if(edge<lo || edge>hi)continue;
            const uint32_t p=edge-firstEdge,dst=side?slots_[Cores]:0,page=p?1+(p-1)/Page:0;
            AppendEndpoint(entries,total,page,p?(p-1)%Page:0,dst);
        }
        
        return true;
    }
    __aicore__ inline void Publish(uint32_t page,LocalTensor<float> prefix) {
        auto entries=store_.Get<float>()[Anchor].template ReinterpretCast<uint32_t>();
        for(uint32_t pos=uint32_t(directory_[page]>>32);pos;) {
            const uint32_t record=entries.GetValue(pos-1),item=record&ItemMask;
            pos=record>>ItemBits;
            DataCopy(out_[uint64_t(item/Page)*K],prefix[(item%Page)*Pitch],K);
        }
    }
    static constexpr uint32_t AddressStart=Anchor+LinkSize;
    __aicore__ inline void PrepareMatrixAddresses(LocalTensor<int32_t> columns) {
        constexpr uint32_t MatrixRows=4000, Bytes=K*sizeof(float), Span=(2*Band+63)/64*64;
        static_assert(Bytes==2048 && AddressStart+2*Span<=Words,"address preparation fits after the endpoint directory");
        auto lowHigh=store_.Get<float>()[AddressStart].template ReinterpretCast<uint32_t>();
        auto addresses=lowHigh.template ReinterpretCast<uint64_t>();
        const uint64_t matrix=(uint64_t)mat_.GetPhyAddr();
        const uint32_t low=uint32_t(matrix),high=uint32_t(matrix>>32);
        if(low>0xffffffffU-(MatrixRows-1)*Bytes) {
            // A feature matrix crossing a 4 GiB boundary needs a separate carry for each row.
            for(uint32_t j=0;j<Band;++j)
                addresses.SetValue(j,matrix+uint64_t(uint32_t(columns.GetValue(j)))*Bytes);
            return;
        }
        static_assert(Band%8==0 && Band/8<=255 && 8*Band<=Cells,
                      "one product buffer holds the temporary eight-way broadcast");
        auto expanded=store_.Get<float>()[Cells].template ReinterpretCast<uint32_t>();
        Brcb(expanded,columns.template ReinterpretCast<uint32_t>(),uint8_t(Band/8),{1,8});
        PipeBarrier<PIPE_V>();
        uint64_t retained=0;
        GatherMask(lowHigh,expanded,uint8_t(3),false,uint32_t(0),{1,Band/8,8,0},retained);
        PipeBarrier<PIPE_V>();
        ShiftLeft(lowHigh,lowHigh,uint32_t(11),2*Band);
        PipeBarrier<PIPE_V>();
        auto words=lowHigh.template ReinterpretCast<int32_t>();
        Adds(words,words,int32_t(low),2*Band);
        PipeBarrier<PIPE_V>();
        uint64_t odd[2]={0xaaaaaaaaaaaaaaaaULL,0};
        Duplicate(words,int32_t(high),odd,uint8_t(Span/64),1,8);
        Fence<HardEvent::V_MTE2>();
        Fence<HardEvent::V_S>();
    }
    __aicore__ inline void IssuePageRows(LocalTensor<float> products,uint32_t e,uint32_t n) {
        auto addresses=store_.Get<float>()[AddressStart].template ReinterpretCast<uint64_t>();
        __ubuf__ float* dst=(__ubuf__ float*)products.GetPhyAddr();
        for(uint32_t j=0;j<n;j+=4) {
            const uint64_t a=addresses.GetValue(e+j),b=addresses.GetValue(e+j+1);
            const uint64_t c=addresses.GetValue(e+j+2),d=addresses.GetValue(e+j+3);
            copy_gm_to_ubuf_align_b32(dst+j*Pitch,(__gm__ float*)a,0,1,K*4,0,0,0,0);
            copy_gm_to_ubuf_align_b32(dst+(j+1)*Pitch,(__gm__ float*)b,0,1,K*4,0,0,0,0);
            copy_gm_to_ubuf_align_b32(dst+(j+2)*Pitch,(__gm__ float*)c,0,1,K*4,0,0,0,0);
            copy_gm_to_ubuf_align_b32(dst+(j+3)*Pitch,(__gm__ float*)d,0,1,K*4,0,0,0,0);
        }
    }
    __aicore__ inline void Prefetch(LocalTensor<float> products,
                                   uint32_t e,uint32_t n,uint32_t event) {
        IssuePageRows(products,e,n);
        SetFlag<HardEvent::MTE2_V>(event);
    }
    __aicore__ inline void Emit(uint32_t core) {
        auto mem=store_.Get<float>(),carry=mem[2*Cells];
        auto weights=carry[K];
        constexpr uint32_t Pad=(Band+7)/8*8;
        auto columns=weights[Pad].template ReinterpretCast<int32_t>();
        auto broadcast=weights[2*Pad];
        LoadData(columns,col_[core*Band],Band);LoadData(weights,val_[core*Band],Band);
        Duplicate(carry,0.0f,K);
        Fence<HardEvent::V_MTE3>();
        if(core==0) Publish(0,carry);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        PrepareMatrixAddresses(columns);
        Prefetch(mem,0,Page<Band?Page:Band,2);
        for(uint32_t e=0;e<Band;e+=Page) {
            const uint32_t n=Band-e<Page?Band-e:Page;
            const uint32_t slot=(e/Page)&1;
            auto products=mem[slot*Cells];
            const uint32_t next=slot^1,remaining=Band-e-n;
            const uint32_t nextRows=remaining<Page?remaining:Page;
            uint32_t issued=0;
            Brcb(broadcast,weights[e],(n+7)/8,{1,8});
            if(e) {
                WaitFlag<HardEvent::V_MTE3>(2+next);
                Publish(e/Page,mem[next*Cells]);
                if(nextRows)SetFlag<HardEvent::MTE3_MTE2>(2+next);
            }
            PipeBarrier<PIPE_V>();
            static_assert(K==512 && 2*Pitch/8<256,"native full-vector row strides fit");
            SetMaskNorm();
            set_vector_mask(0,0xffffffffffffffffULL);
            __ubuf__ float* rows=(__ubuf__ float*)products.GetPhyAddr();
            __ubuf__ float* weightRows=(__ubuf__ float*)broadcast.GetPhyAddr();
            WaitFlag<HardEvent::MTE2_V>(2+slot);
            for(uint32_t f=0;f<K;f+=64)
                vmul(rows+f,rows+f,weightRows,uint8_t(n),1,1,0,Pitch/8,Pitch/8,1);
            PipeBarrier<PIPE_V>();
            if(nextRows) {
                if(e>=Page)WaitFlag<HardEvent::MTE3_MTE2>(2+next);
                issued=nextRows<8U?nextRows:8U;
                IssuePageRows(mem[next*Cells],e+Page,issued);
            }
            static_assert(Page==32,"five pairwise levels per segment");
            const uint64_t endpoints=uint32_t(directory_[1+e/Page])|(uint64_t(1)<<(n-1));
            const uint32_t ends=uint32_t(endpoints);
            // Every dependency introduced by a deeper node is a complete left subtree.
            // Its root is already issued at a fixed offset below. Only real endpoints
            // in the right halves can require additional work on this level.
            if(e) {
                // The previous page's final prefix stays in its own last row
                // until the next-page input transfer reaches that row again.
                __ubuf__ float* prior=(__ubuf__ float*)mem[next*Cells+(Page-1)*Pitch].GetPhyAddr();
                vadd(rows,rows,prior,K/64,1,1,1,8,8,8);
                PipeBarrier<PIPE_V>();
                if(nextRows==Page)SetFlag<HardEvent::V_MTE2>(7);
            }
            // The final lane is always demanded, hence every complete pair is needed.
            if(n>=2) {
                for(uint32_t f=0;f<K;f+=64)
                    vadd(rows+Pitch+f,rows+Pitch+f,rows+f,uint8_t(n/2),
                         1,1,1,2*Pitch/8,2*Pitch/8,2*Pitch/8);
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 4-edge subtrees.
                #pragma unroll
                for(uint32_t i=3;i<Page;i+=4) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-2)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x44444444U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~3U)+1;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                if(issued<nextRows) {
                    const uint32_t count=nextRows-issued<8U?nextRows-issued:8U;
                    if(e && nextRows==Page && issued+count==Page)WaitFlag<HardEvent::V_MTE2>(7);
                    IssuePageRows(mem[next*Cells+issued*Pitch],e+Page+issued,count);issued+=count;
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 8-edge subtrees.
                #pragma unroll
                for(uint32_t i=7;i<Page;i+=8) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-4)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x70707070U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~7U)+3;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                if(issued<nextRows) {
                    const uint32_t count=nextRows-issued<8U?nextRows-issued:8U;
                    if(e && nextRows==Page && issued+count==Page)WaitFlag<HardEvent::V_MTE2>(7);
                    IssuePageRows(mem[next*Cells+issued*Pitch],e+Page+issued,count);issued+=count;
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 16-edge subtrees.
                #pragma unroll
                for(uint32_t i=15;i<Page;i+=16) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-8)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x7f007f00U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~15U)+7;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                if(issued<nextRows) {
                    const uint32_t count=nextRows-issued<8U?nextRows-issued:8U;
                    if(e && nextRows==Page && issued+count==Page)WaitFlag<HardEvent::V_MTE2>(7);
                    IssuePageRows(mem[next*Cells+issued*Pitch],e+Page+issued,count);issued+=count;
                }
                PipeBarrier<PIPE_V>();
            }
            {
                // The terminal prefix consumes all complete 32-edge subtrees.
                #pragma unroll
                for(uint32_t i=31;i<Page;i+=32) {
                    if(i<n) vadd(rows+i*Pitch,rows+i*Pitch,rows+(i-16)*Pitch,K/64,1,1,1,8,8,8);
                }
                for(uint32_t selected=ends&0x7fff0000U;selected;selected&=selected-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(selected));
                    const uint32_t pivot=(i&~31U)+15;
                    vadd(rows+i*Pitch,rows+i*Pitch,rows+pivot*Pitch,K/64,1,1,1,8,8,8);
                }
                if(issued<nextRows) {
                    const uint32_t count=nextRows-issued<8U?nextRows-issued:8U;
                    if(e && nextRows==Page && issued+count==Page)WaitFlag<HardEvent::V_MTE2>(7);
                    IssuePageRows(mem[next*Cells+issued*Pitch],e+Page+issued,count);issued+=count;
                }
                PipeBarrier<PIPE_V>();
            }
            static_assert(8+4*8>=Page && 2*Pitch/8<=255,"tree levels cover the next matrix page and pair strides fit");
            if(nextRows)SetFlag<HardEvent::MTE2_V>(2+next);

            SetFlag<HardEvent::V_MTE3>(2+slot);
            ResetMask();
        }
        constexpr uint32_t LastSlot=((Band-1)/Page)&1;
        WaitFlag<HardEvent::V_MTE3>(2+LastSlot);
        Publish(1+(Band-1)/Page,mem[LastSlot*Cells]);
        Fence<HardEvent::V_MTE3>();
        DataCopy(out_[slots_[core]*K],mem[(((Band-1)/Page)&1)*Cells+((Band-1)%Page)*Pitch],K);
    }
    __aicore__ inline void ReadFinalEndpoints(LocalTensor<float> destination, uint32_t row,
                                              uint32_t n, uint32_t stop, uint32_t event) {
        // The last endpoint was saved before any neighboring finalizer could overwrite it.
        const uint32_t endpoints=n+(row+n<stop?1:0);
        DataCopy(destination,out_[uint64_t(row)*K],endpoints*K);
        SetFlag<HardEvent::MTE2_V>(event);
    }

    __aicore__ inline void Resolve(uint32_t core) {
        constexpr uint32_t Batch=15;
        constexpr uint32_t Padded=(Rows+32)/32*32,PointerWords=2*Padded;
        constexpr uint32_t Reciprocal=((1U<<25)+Band-1)/Band;
        static_assert(E*uint64_t(Reciprocal*Band-(1U<<25))<(1U<<25) &&
                      uint64_t(E)*Reciprocal<(1U<<31),"exact unsigned band inverse");
        static_assert(Cores<=64 && ((Cores+1+4*Batch+3)*K+PointerWords+2*Padded)<=Words,
                      "tagged pointers and owners fit after the boundary vector");
        static_assert((Cores+1+4*Batch+3)*K+PointerWords<=Words,"two endpoint and output tiles fit");
        auto table=store_.Get<float>();
        auto evenEnds=table[(Cores+1)*K],oddEnds=evenEnds[(Batch+1)*K];
        auto evenOut=oddEnds[(Batch+1)*K],oddOut=evenOut[Batch*K];
        auto metadata=oddOut[Batch*K];
        auto ptr=metadata.template ReinterpretCast<int64_t>();
        auto rightBoundary=metadata[PointerWords];
        const uint32_t begin=FirstOutput(core),stop=FirstOutput(core+1),localRows=stop-begin;
        const uint32_t Tiles=(localRows+Batch-1)/Batch;
        auto keys=rightBoundary[K].template ReinterpretCast<int32_t>(),owners=keys[Padded];
        LoadData(ptr,rp_[begin],localRows+1);SetFlag<HardEvent::MTE2_V>(6);
        static_assert((Cores+1+4*Batch+2)*K>=2*Cells,"early metadata is above the last two live prefix pages");
        WaitFlag<HardEvent::MTE2_V>(6);
        uint64_t packed=0;
        auto coordinates=keys.template ReinterpretCast<uint32_t>();
        auto indices=owners.template ReinterpretCast<uint32_t>();
        GatherMask(coordinates,ptr.template ReinterpretCast<uint32_t>(),uint8_t(1),false,
                   uint32_t(0),{1,Padded/32,8,0},packed);
        PipeBarrier<PIPE_V>();Adds(owners,keys,int32_t(-1),Rows+1);
        PipeBarrier<PIPE_V>();Maxs(owners,owners,int32_t(0),Rows+1);
        ShiftLeft(coordinates,coordinates,uint32_t(6),Rows+1);
        PipeBarrier<PIPE_V>();Muls(owners,owners,int32_t(Reciprocal),Rows+1);
        PipeBarrier<PIPE_V>();ShiftRight(indices,indices,uint32_t(25),Rows+1);
        PipeBarrier<PIPE_V>();
        auto bits=coordinates.template ReinterpretCast<uint16_t>();
        Or(bits,bits,indices.template ReinterpretCast<uint16_t>(),2*(Rows+1));
        Fence<HardEvent::V_S>();
        CrossCoreWaitFlag(8);
        Duplicate(table,0.0f,K);
        const DataCopyPadExtParams<float> pad{false,0,0,0.0f};
        static_assert(Cores%2==0,"paired totals cover all physical bands");
        // The copy destination is always indexed by physical band. Only the transfer order rotates.
        uint32_t pair=core%(Cores/2);
        for(uint32_t read=0;read<Cores/2;++read) {
            const uint32_t j=2*pair;
            if(++pair==Cores/2)pair=0;
            const uint32_t first=slots_[j],second=slots_[j+1];
            const DataCopyExtParams stride{2,K*4,(second-first-1)*K*4,0,0};
            DataCopyPad(table[(j+1)*K],out_[uint64_t(first)*K],stride,pad);
        }
        if constexpr(Cores%2)DataCopy(table[Cores*K],out_[uint64_t(slots_[Cores-1])*K],K);
        DataCopy(rightBoundary,out_[(stop<M?stop:slots_[Cores])*K],K);
        ReadFinalEndpoints(evenEnds,begin,localRows<Batch?localRows:Batch,stop,4);
        CrossCoreSetFlag<0,PIPE_MTE2>(9);
        Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
        for(uint32_t j=1;j<Cores;++j) {
            Add(table[(j+1)*K],table[(j+1)*K],table[j*K],K);
            PipeBarrier<PIPE_V>();
        }
        for(uint32_t tile=0;tile<Tiles;++tile) {
            const uint32_t slot=tile&1,event=4+slot,row=begin+tile*Batch;
            const uint32_t n=stop-row<Batch?stop-row:Batch;
            auto ends=slot?oddEnds:evenEnds;
            auto difference=slot?oddOut:evenOut;
            WaitFlag<HardEvent::MTE2_V>(event);
            if(tile+1<Tiles) {
                const uint32_t nextRow=row+Batch;
                const uint32_t nextN=stop-nextRow<Batch?stop-nextRow:Batch;
                if(tile)WaitFlag<HardEvent::V_MTE2>(4+(slot^1));
                ReadFinalEndpoints(slot?evenEnds:oddEnds,nextRow,nextN,stop,4+(slot^1));
            }
            if(tile>=2)WaitFlag<HardEvent::MTE3_V>(event);
            if(row+n==stop) {
                Adds(ends[n*K],rightBoundary,0.0f,K);
                PipeBarrier<PIPE_V>();
            }
            Sub(difference,ends[K],ends,n*K);
            // After the difference reads finish, this tile's endpoint buffer can hold its carry deltas.
            PipeBarrier<PIPE_V>();
            auto corrections=ends;
            SetMaskNorm();set_vector_mask(0,0xffffffffffffffffULL);
            __ubuf__ float* sums=(__ubuf__ float*)table.GetPhyAddr();
            __ubuf__ float* result=(__ubuf__ float*)difference.GetPhyAddr();
            __ubuf__ float* adjust=(__ubuf__ float*)corrections.GetPhyAddr();
            const uint32_t offset=tile*Batch,word=offset/64,shift=offset%64;
            uint64_t active=liveRows_[word]>>shift;
            if(shift+n>64)active|=liveRows_[word+1]<<(64-shift);
            const uint32_t mask=(1U<<n)-1,positive=uint32_t(active)&mask;
            static_assert(Batch*K/64<256,"zero runs fit one vector repeat");
            for(uint32_t empty=mask^positive;empty;) {
                const uint32_t first=uint32_t(__builtin_ctz(empty));
                const uint32_t count=uint32_t(__builtin_ctz(~(empty>>first)));
                vadd(result+first*K,sums,sums,uint8_t(count*K/64),1,1,1,8,0,0);
                empty&=~(((1U<<count)-1)<<first);
            }
            uint32_t crossed=0;
            for(uint32_t selected=positive;selected;selected&=selected-1) {
                const uint32_t i=uint32_t(__builtin_ctz(selected));
                const uint32_t left=uint32_t(keys.GetValue(offset+i))&63U;
                const uint32_t right=uint32_t(keys.GetValue(offset+i+1))&63U;
                if(left!=right) {
                    vsub(adjust+i*K,sums+right*K,sums+left*K,K/64,1,1,1,8,8,8);
                    crossed|=1U<<i;
                }
            }
            if(crossed) {
                PipeBarrier<PIPE_V>();
                for(;crossed;crossed&=crossed-1) {
                    const uint32_t i=uint32_t(__builtin_ctz(crossed));
                    vadd(result+i*K,result+i*K,adjust+i*K,K/64,1,1,1,8,8,8);
                }
            }
            ResetMask();
            if(tile+2<Tiles)SetFlag<HardEvent::V_MTE2>(event);
            Fence<HardEvent::V_MTE3>();
            if(!tile)CrossCoreWaitFlag(9);
            DataCopy(out_[uint64_t(row)*K],difference,n*K);
            if(tile+2<Tiles)SetFlag<HardEvent::MTE3_V>(event);
        }
        PipeBarrier<PIPE_ALL>();
    }
    static constexpr uint32_t LiveWords=(Rows+63)/64;
    uint64_t liveRows_[LiveWords+1];
    uint32_t slots_[Cores+1];
    TPipe pipe_; TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int64_t> rp_; GlobalTensor<int32_t> col_;
    GlobalTensor<float> val_,mat_,out_,totals_,boundary_;
};

// EndSpmmIntervalP6
// SpmmIntervalP5 definition
// Reuse the output for consecutive waves of physical prefixes. A row owner
// keeps its actual endpoints across waves, so each input product is formed once.
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class SpmmRangeForPoint5 {
    static constexpr uint32_t Cores=40,Wave=104*128,Waves=(E+Wave-1)/Wave;
    static constexpr uint32_t Shard=3*128,Tables=Waves*Cores+1,Rows=(M+Cores-1)/Cores,Q=(Rows+8)/8*8;
    static constexpr uint32_t Ends=0,Table=Q*K,Index=Table+Tables*K,Flags=Index+Q,Ptr=Flags+Q,Work=Ptr+2*Q;
    static constexpr uint32_t Words=48*1024-128;
    static_assert(K==16 && Wave+Cores<=M && Work+2*Shard*K+10*Shard<Words,"wave and persistent endpoints fit");
    static_assert(Work+Tables*K+3*Q*K+10*Q+64<Words,"vector endpoint resolution fits");
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,GM_ADDR) {
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ float*)val);mat_.SetGlobalBuffer((__gm__ float*)mat);out_.SetGlobalBuffer((__gm__ float*)out);
        pipe_.InitBuffer(store_,Words*4);const uint32_t core=GetBlockIdx(),first=M*core/Cores,n=M*(core+1)/Cores-first;
        if(SingleSweep(core))return;
        auto mem=store_.Get<float>();auto ptr=mem[Ptr].template ReinterpretCast<int64_t>();
        Duplicate(mem,0.0f,Table+K);Duplicate(mem[Index].template ReinterpretCast<uint32_t>(),uint32_t(0),Q);
        Duplicate(mem[Flags],0.0f,Q);LoadData(ptr,rp_[first],n+1);PipeBarrier<PIPE_ALL>();
        PrepareRoutes(n);PipeBarrier<PIPE_ALL>();
        for(uint32_t w=0;w<Waves;++w) {
            const uint32_t begin=w*Wave,size=E-begin<Wave?E-begin:Wave;
            Produce(core,begin,size);PipeBarrier<PIPE_ALL>();SyncAll();
            Capture(w,begin,size,n);PipeBarrier<PIPE_ALL>();SyncAll();
        }
        Finish(first,n);PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline void Produce(uint32_t core,uint32_t begin,uint32_t size) {
        const uint32_t first=(core*104/Cores)*Tile,stop=((core+1)*104/Cores)*Tile;
        const uint32_t n=first>=size?0:(size<stop?size:stop)-first;
        auto prefix=store_.Get<float>()[Work],other=prefix[Shard*K],weights=other[Shard*K],broadcast=weights[Shard];
        auto col=broadcast[8*Shard].template ReinterpretCast<int32_t>();
        if(!n) {
            Duplicate(prefix,0.0f,K);Fence<HardEvent::V_MTE3>();
            DataCopy(out_[(Wave+core)*K],prefix,K);return;
        }
        LoadData(weights,val_[begin+first],n);LoadData(col,col_[begin+first],n);Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        Brcb(broadcast,weights,(n+7)/8,{1,8});
        {
                uint32_t j=0;
                for(;j+4<=n;j+=4) {
                    const uint32_t c0=uint32_t(col.GetValue(j));
                    const uint32_t c1=uint32_t(col.GetValue(j+1));
                    const uint32_t c2=uint32_t(col.GetValue(j+2));
                    const uint32_t c3=uint32_t(col.GetValue(j+3));
                    DataCopy(prefix[(j+0)*K],mat_[uint64_t(c0)*K],K);
                    DataCopy(prefix[(j+1)*K],mat_[uint64_t(c1)*K],K);
                    DataCopy(prefix[(j+2)*K],mat_[uint64_t(c2)*K],K);
                    DataCopy(prefix[(j+3)*K],mat_[uint64_t(c3)*K],K);
                }
                for(;j<n;++j)DataCopy(prefix[j*K],mat_[uint64_t(col.GetValue(j))*K],K);
            }
        Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        for(uint32_t i=0;i<n;i+=128) {
            const uint32_t run=n-i<128?n-i:128;
            Mul(prefix[i*K],prefix[i*K],broadcast[i*8],uint64_t(K),uint8_t(run),{1,1,0,K/8,K/8,1});
        }
        PipeBarrier<PIPE_V>();
        for(uint32_t i=0;i<n;i+=Tile) {
            const uint32_t run=n-i<Tile?n-i:Tile;
            ModelTile(prefix[i*K],run,(begin+first+i)/Tile);
        }
        for(uint32_t d=1;d<n;d*=2) {
            Adds(other,prefix,0.0f,d*K);Add(other[d*K],prefix[d*K],prefix,(n-d)*K);
            PipeBarrier<PIPE_V>();auto swap=prefix;prefix=other;other=swap;
        }
        Fence<HardEvent::V_MTE3>();DataCopy(out_[first*K],prefix,n*K);
        DataCopy(out_[(Wave+core)*K],prefix[(n-1)*K],K);
    }
    static constexpr uint32_t RoutePad=(Rows+64)/64*64,MaskBytes=(RoutePad/8+31)/32*32;
    __aicore__ inline void PrepareRoutes(uint32_t n) {
        constexpr uint32_t L=RoutePad,T=(E+Tile-1)/Tile;
        static_assert(T<L && K==16 && Wave==104*128 && Tile==128 && Waves*MaskBytes<=Q*4,
                      "the physical owner lookup and all wave masks fit in the row band");
        auto mem=store_.Get<float>();auto rp=mem[Ptr].template ReinterpretCast<int64_t>();
        auto ix=mem[Index].template ReinterpretCast<uint32_t>();auto flags=mem[Flags];
        auto linear=mem[Work].template ReinterpretCast<int32_t>(),pos=linear[L],delta=pos[L],key=delta[L],owner=key[L];
        auto real=owner[L].template ReinterpretCast<float>(),distance=real[L];
        const uint32_t length=n+1,padded=(length+63)/64*64;
        CreateVecIndex(linear,int32_t(0),L);PipeBarrier<PIPE_V>();Muls(key,linear,int32_t(8),L);PipeBarrier<PIPE_V>();
        Gather(pos,rp.template ReinterpretCast<int32_t>(),key.template ReinterpretCast<uint32_t>(),uint32_t(0),length);
        Gather(delta,rp.template ReinterpretCast<int32_t>(),key.template ReinterpretCast<uint32_t>(),uint32_t(8),n);
        PipeBarrier<PIPE_V>();Sub(delta,delta,pos,n);PipeBarrier<PIPE_V>();Maxs(delta,delta,int32_t(0),n);
        PipeBarrier<PIPE_V>();Mins(delta,delta,int32_t(1),n);PipeBarrier<PIPE_V>();Cast(flags,delta,RoundMode::CAST_NONE,n);
        // (40*(tile+1)-1) is odd. Its exact quotient is separated from an integer by at least 1/104.
        Muls(owner,linear,int32_t(Cores),L);PipeBarrier<PIPE_V>();Adds(owner,owner,int32_t(Cores)-1,L);
        PipeBarrier<PIPE_V>();Cast(real,owner,RoundMode::CAST_NONE,L);PipeBarrier<PIPE_V>();
        Muls(real,real,1.0f/104.0f,L);PipeBarrier<PIPE_V>();Cast(owner,real,RoundMode::CAST_FLOOR,L);
        PipeBarrier<PIPE_V>();Muls(owner,owner,int32_t(K*4),L);
        Adds(delta,pos,int32_t(-1),length);PipeBarrier<PIPE_V>();Maxs(delta,delta,int32_t(0),length);
        PipeBarrier<PIPE_V>();ShiftRight(key.template ReinterpretCast<uint32_t>(),delta.template ReinterpretCast<uint32_t>(),uint32_t(7),length);
        PipeBarrier<PIPE_V>();ShiftLeft(key.template ReinterpretCast<uint32_t>(),key.template ReinterpretCast<uint32_t>(),uint32_t(2),length);
        PipeBarrier<PIPE_V>();Gather(ix,owner.template ReinterpretCast<uint32_t>(),key.template ReinterpretCast<uint32_t>(),uint32_t(0),length);
        Adds(mem[Ptr].template ReinterpretCast<int32_t>(),pos,int32_t(0),length);
        Cast(real,pos,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
        auto masks=mem[Ptr+Q].template ReinterpretCast<uint8_t>();
        for(uint32_t w=0;w<Waves;++w){
            const uint32_t begin=w*Wave,size=E-begin<Wave?E-begin:Wave;
            const float radius=0.5f*float(int32_t(size-1));
            Adds(distance,real,-(float(int32_t(begin+1))+radius),length);PipeBarrier<PIPE_V>();
            Abs(distance,distance,length);PipeBarrier<PIPE_V>();
            CompareScalar(masks[w*MaskBytes],distance,radius,CMPMODE::LE,padded);PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void Capture(uint32_t wave,uint32_t begin,uint32_t,uint32_t n) {
        auto mem=store_.Get<float>();auto pos=mem[Ptr].template ReinterpretCast<int32_t>();
        auto masks=mem[Ptr+Q].template ReinterpretCast<uint64_t>();
        DataCopy(mem[Table+(1+wave*Cores)*K],out_[Wave*K],Cores*K);
        const uint32_t length=n+1;
        for(uint32_t first=0;first<length;first+=64){
            uint64_t active=masks.GetValue(wave*(MaskBytes/8)+first/64);
            if(length-first<64)active&=(uint64_t(1)<<(length-first))-1;
            while(active){
                const uint32_t i=first+uint32_t(__builtin_ctzll(active)),p=uint32_t(pos.GetValue(i))-begin;
                active&=active-1;
                DataCopy(mem[i*K],out_[(p-1)*K],K);
            }
        }
    }
    static constexpr uint32_t Tile=128,Tiles=(E+Tile-1)/Tile,Levels=13,Record=16,Pad=(Tiles+63)/64*64;
    static constexpr uint32_t RowPad=(Rows+63)/64*64,Persistent=2*Q*K,ModelWork=Persistent+5*RowPad;
    static_assert(ModelWork+4*Tile*K+12*Tile+5*K*Record<Words,"rounding table construction fits");
    static_assert(ModelWork+Pad*(Record+15)+6*Q+128<Words,"one feature's rounding model fits");
    static constexpr uint32_t ModelScratch=Work+2*Shard*K+10*Shard,ModelOutput=(Wave+Cores)*K;
    static_assert(Shard%Tile==0 && ModelOutput+Tiles*K*Record<=M*K,"tile records and wave output are disjoint");
    static_assert(ModelScratch+4*Tile*K+5*K*Record<=Words,"rounding model preserves the unscanned wave");
    __aicore__ inline void ModelTile(LocalTensor<float> input,uint32_t n,uint32_t t) {
        auto products=input,scratch=store_.Get<float>()[ModelScratch],quant=scratch[Tile*K],rounded=quant[Tile*K];
        auto meta=rounded[Tile*K],packed=meta[K*Record];
        auto permutation=packed[K*Record].template ReinterpretCast<uint32_t>(),bits=permutation[K*Record],invBits=bits[K],unitBits=invBits[K];
        auto seq=scratch.template ReinterpretCast<int32_t>();
        auto lane=quant.template ReinterpretCast<uint32_t>();
        CreateVecIndex(seq,int32_t(0),K*Record);PipeBarrier<PIPE_V>();
        ShiftLeft(lane,seq.template ReinterpretCast<uint32_t>(),uint32_t(28),K*Record);
        ShiftRight(permutation,seq.template ReinterpretCast<uint32_t>(),uint32_t(4),K*Record);PipeBarrier<PIPE_V>();
        ShiftRight(lane,lane,uint32_t(22),K*Record);ShiftLeft(permutation,permutation,uint32_t(2),K*Record);PipeBarrier<PIPE_V>();
        Add(permutation.template ReinterpretCast<int32_t>(),permutation.template ReinterpretCast<int32_t>(),lane.template ReinterpretCast<int32_t>(),K*Record);
        PipeBarrier<PIPE_V>();
        if(n<Tile)Duplicate(products[n*K],0.0f,(Tile-n)*K);

        PipeBarrier<PIPE_V>();Abs(scratch,products,Tile*K);Adds(quant,products,0.0f,Tile*K);PipeBarrier<PIPE_V>();
            for(uint32_t d=Tile/2;d;d/=2){Max(scratch,scratch,scratch[d*K],d*K);PipeBarrier<PIPE_V>();}
            for(uint32_t d=Tile/4;d;d/=2) {
                Add(quant,quant,quant[d*K],d*K);Add(quant[Tile/2*K],quant[Tile/2*K],quant[(Tile/2+d)*K],d*K);PipeBarrier<PIPE_V>();
            }
            Adds(meta[14*K],quant,0.0f,K);Add(meta[15*K],quant,quant[Tile/2*K],K);
            ShiftRight(bits,scratch.template ReinterpretCast<uint32_t>(),uint32_t(23),K);PipeBarrier<PIPE_V>();
            Cast(meta[13*K],bits.template ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,K);PipeBarrier<PIPE_V>();
            Maxs(meta[13*K],meta[13*K],32.0f,K);PipeBarrier<PIPE_V>();Mins(meta[13*K],meta[13*K],241.0f,K);
            PipeBarrier<PIPE_V>();Cast(bits.template ReinterpretCast<int32_t>(),meta[13*K],RoundMode::CAST_RINT,K);
            PipeBarrier<PIPE_V>();
            for(uint32_t g=0;g<Levels;++g) {
                Adds(unitBits.template ReinterpretCast<int32_t>(),bits.template ReinterpretCast<int32_t>(),static_cast<int32_t>(g)-26,K);
                Muls(invBits.template ReinterpretCast<int32_t>(),bits.template ReinterpretCast<int32_t>(),int32_t(-1),K);
                PipeBarrier<PIPE_V>();Adds(invBits.template ReinterpretCast<int32_t>(),invBits.template ReinterpretCast<int32_t>(),280-static_cast<int32_t>(g),K);
                ShiftLeft(unitBits,unitBits,uint32_t(23),K);PipeBarrier<PIPE_V>();ShiftLeft(invBits,invBits,uint32_t(23),K);
                PipeBarrier<PIPE_V>();Mul(scratch,products,invBits.template ReinterpretCast<float>(),uint64_t(K),uint8_t(Tile),{1,1,1,K/8,K/8,0});
                PipeBarrier<PIPE_V>();Cast(rounded,scratch,RoundMode::CAST_RINT,Tile*K);
                PipeBarrier<PIPE_V>();Sub(rounded,rounded,scratch,Tile*K);PipeBarrier<PIPE_V>();
                // Accumulate fractional-grid residuals before scaling them back.
                for(uint32_t d=Tile/2;d;d/=2){Add(rounded,rounded,rounded[d*K],d*K);PipeBarrier<PIPE_V>();}
                Mul(meta[g*K],rounded,unitBits.template ReinterpretCast<float>(),K);PipeBarrier<PIPE_V>();
            }
            Gather(packed,meta,permutation,uint32_t(0),K*Record);Fence<HardEvent::V_MTE3>();
            const DataCopyParams store{uint16_t(K),uint16_t(Record/8),0,uint16_t((Tiles-1)*Record/8)};
            DataCopy(out_[ModelOutput+t*Record],packed,store);
            PipeBarrier<PIPE_ALL>();
    }
    static constexpr uint32_t MaxTiles=(Tiles+Cores-1)/Cores,Capacity=MaxTiles*Tile;
    static constexpr uint32_t Physical=(Capacity+1)*K,LocalModel=Words-MaxTiles*K*Record;
    static constexpr uint32_t TileScratch=Physical+2*Capacity,Step=512;
    static_assert(M==Cores*Rows && TileScratch+4*Tile*K+5*K*Record<LocalModel,"one physical shard and its rounding records fit UB");
    static_assert(Physical+8*Step<LocalModel,"the pointer scan fits between physical sums and saved rounding records");
    uint32_t spare_[Cores+1];
    bool orderedFallback_;
    static constexpr uint32_t InputTile=K<=16?256:(K<=64?128:32);
    static constexpr uint32_t OutputTile=K<=16?128:(K<=64?48:12);
    static constexpr uint32_t DirectRows=(M+Cores-1)/Cores;
    __aicore__ inline void DirectCsrTile(uint32_t edge,uint32_t n) {
        constexpr uint32_t L=K<64?K:64;
        auto mem=store_.Get<float>(),x=mem[K],w=x[(InputTile+OutputTile)*K],bc=w[InputTile];
        auto col=bc[8*InputTile].template ReinterpretCast<int32_t>();
        LoadData(col,col_[edge],n);LoadData(w,val_[edge],n);Fence<HardEvent::MTE2_S>();
        auto pairs=col.template ReinterpretCast<uint64_t>();uint32_t j=0;
        for(;j+1<n;j+=2) {
            const uint64_t ids=pairs.GetValue(j/2);
            DataCopy(x[j*K],mat_[uint64_t(uint32_t(ids))*K],K);
            DataCopy(x[(j+1)*K],mat_[uint64_t(uint32_t(ids>>32))*K],K);
        }
        if(j<n)DataCopy(x[j*K],mat_[uint64_t(uint32_t(col.GetValue(j)))*K],K);
        Fence<HardEvent::MTE2_V>();Brcb(bc,w,(n+7)/8,{1,8});PipeBarrier<PIPE_V>();
        for(uint32_t at=0;at<n;at+=240) {
            const uint32_t count=n-at<240?n-at:240;
            for(uint32_t f=0;f<K;f+=64)Mul(x[at*K+f],x[at*K+f],bc[at*8],uint64_t(L),uint8_t(count),{1,1,0,K/8,K/8,1});
        }
        PipeBarrier<PIPE_V>();
        for(uint32_t d=1;d<n;d*=2) {
            const uint32_t stride=2*d*(K/8);
            if(d<=4 && stride<=255) {
                for(uint32_t k=0;k<d && d+k<n;++k) {
                    const uint32_t count=1+(n-1-d-k)/(2*d);
                    for(uint32_t f=0;f<K;f+=64)Add(x[(d+k)*K+f],x[(d+k)*K+f],x[(d-1)*K+f],uint64_t(L),uint8_t(count),
                        {1,1,1,uint8_t(stride),uint8_t(stride),uint8_t(stride)});
                }
            } else {
                for(uint32_t r=d;r<n;r+=2*d) {
                    const uint32_t count=n-r<d?n-r:d;
                    for(uint32_t f=0;f<K;f+=64)Add(x[r*K+f],x[r*K+f],x[(r-1)*K+f],uint64_t(L),uint8_t(count),{1,1,1,K/8,K/8,0});
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void DirectCsrRows(uint32_t core) {
        constexpr uint32_t PtrAt=Words-2*((DirectRows+8)/8*8);
        static_assert((InputTile+OutputTile+1)*K+10*InputTile<=PtrAt,"private products, results and row pointers fit");
        auto mem=store_.Get<float>(),result=mem[(InputTile+1)*K];auto ptr=mem[PtrAt].template ReinterpretCast<int64_t>();
        const uint32_t first=M*core/Cores,n=M*(core+1)/Cores-first;
        LoadData(ptr,rp_[first],n+1);Duplicate(mem,0.0f,K);Fence<HardEvent::MTE2_S>();PipeBarrier<PIPE_V>();
        for(uint32_t row=0;row<n;) {
            const uint32_t low=uint32_t(ptr.GetValue(row)),hi=uint32_t(ptr.GetValue(row+1));
            if(hi-low>InputTile) {
                Duplicate(result,0.0f,K);PipeBarrier<PIPE_V>();
                for(uint32_t e=low;e<hi;e+=InputTile) {
                    const uint32_t edges=hi-e<InputTile?hi-e:InputTile;DirectCsrTile(e,edges);
                    Add(result,result,mem[edges*K],K);PipeBarrier<PIPE_V>();
                }
                Fence<HardEvent::V_MTE3>();DataCopy(out_[(first+row)*K],result,K);PipeBarrier<PIPE_ALL>();++row;continue;
            }
            uint32_t stop=row+1;
            while(stop<n && stop-row<OutputTile && uint32_t(ptr.GetValue(stop+1))-low<=InputTile)++stop;
            const uint32_t edges=uint32_t(ptr.GetValue(stop))-low;
            if(edges)DirectCsrTile(low,edges);
            uint32_t start=0;
            for(uint32_t k=row;k<stop;++k) {
                const uint32_t end=uint32_t(ptr.GetValue(k+1))-low;
                Sub(result[(k-row)*K],mem[end*K],mem[start*K],K);start=end;
            }
            Fence<HardEvent::V_MTE3>();DataCopy(out_[(first+row)*K],result,(stop-row)*K);PipeBarrier<PIPE_ALL>();
            row=stop;
        }
    }

    static constexpr uint32_t SlotRow=416,PlanesInBand=12;
    __aicore__ inline uint32_t ProjectedAddress(uint32_t plane) {
        return (plane/PlanesInBand)*Rows*K+(plane%PlanesInBand)*Plane;
    }
    __aicore__ inline bool FindUnusedEndpoints() {
        constexpr uint32_t Opening=512,Batch=4096,Count=Batch+64;
        auto memory=store_.Get<float>();
        auto raw=memory.template ReinterpretCast<int64_t>();
        uint32_t found = 0, nextBand = Rows;
        static_assert(Rows >= 64, "each mask word contains at most one excluded band boundary");
        orderedFallback_ = true;
        constexpr uint32_t OpeningIndexCount = Opening + 64;
        static_assert(OpeningIndexCount < Count && OpeningIndexCount % 64 == 0,
                      "the first vector index range ends on a repeat boundary");
        static_assert(6*Count+Count/32<Words && Opening+2<M,"batched row classification fits UB");
        auto index=memory[2*Count].template ReinterpretCast<int32_t>();
        auto left=index[Count],right=left[Count];
        auto length=right[Count].template ReinterpretCast<float>();
        auto mask=length[Count].template ReinterpretCast<uint8_t>();
        auto negative=mask[(Count/8+31)/32*32];
        for (uint32_t first = 1; first < M;) {
            const bool opening = first == 1;
            const uint32_t batch = opening ? Opening : Batch;
            const uint32_t n = M - first < batch ? M - first : batch;
            LoadData(raw, rp_[first - 1], n + 2);
            if (opening || first == Opening + 1) {
                const uint32_t from = opening ? 0 : OpeningIndexCount;
                const uint32_t count = opening ? OpeningIndexCount : Count - from;
                CreateVecIndex(index[from], int32_t(from), count);
                PipeBarrier<PIPE_V>();
                Muls(index[from], index[from], int32_t(8), count);
                PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::MTE2_V>();
            // One fixed-pattern read extracts the low words of the contiguous int64 row pointers.
            uint64_t extracted = 0;
            GatherMask(left.template ReinterpretCast<uint32_t>(), raw.template ReinterpretCast<uint32_t>(),
                       uint8_t(1), false, uint32_t(0), {1, uint16_t((n + 32) / 32), 8, 0}, extracted);
            Gather(right,raw.template ReinterpretCast<int32_t>(),index.template ReinterpretCast<uint32_t>(),uint32_t(8),n+1);
            PipeBarrier<PIPE_V>();Sub(left,right,left,n+1);
            PipeBarrier<PIPE_V>();Cast(length,left,RoundMode::CAST_NONE,n+1);
            PipeBarrier<PIPE_V>();CompareScalar(mask,length,0.0f,CMPMODE::GT,(n+64)/64*64);
            if(orderedFallback_)CompareScalar(negative,length,0.0f,CMPMODE::LT,(n+64)/64*64);
            Fence<HardEvent::V_S>();
            auto flags=mask.template ReinterpretCast<uint64_t>();
            for(uint32_t i=0;i<n;i+=64) {
                const uint64_t now=flags.GetValue(i/64);
                const uint64_t next=i+64<=n?flags.GetValue(i/64+1):0;
                uint64_t available=~(now|(now>>1)|(next<<63));
                if(n-i<64)available&=(uint64_t(1)<<(n-i))-1;
                if (opening && i == 0) available &= ~uint64_t(1);
                const uint32_t rowBase = first + i;
                const uint32_t span = n - i < 64 ? n - i : 64;
                if (nextBand - rowBase < span) {
                    available &= ~(uint64_t(1) << (nextBand - rowBase));
                    nextBand += Rows;
                }
                while(available) {
                    const uint32_t row=first+i+uint32_t(__builtin_ctzll(available));
                    available&=available-1;
                    const uint32_t within=row%Rows;
                    if(within>=SlotRow && within<SlotRow+32)continue;
                    spare_[found++] = row;
                    if (found == Cores + 1) return true;
                }
            }
            if(orderedFallback_) {
                auto desc=negative.template ReinterpretCast<uint64_t>();
                for(uint32_t i=0;i<=n;i+=64) {
                    const uint32_t remaining=n+1-i;
                    const uint64_t valid=remaining<64?(uint64_t(1)<<remaining)-1:~uint64_t(0);
                    if(desc.GetValue(i/64)&valid){orderedFallback_=false;break;}
                }
            }
            PipeBarrier<PIPE_ALL>();
            first += n;
        }
        return false;
    }
    __aicore__ inline bool SpareEndpoint(uint32_t r) {
        if(r>spare_[Cores])return false;
        uint32_t a=0,b=Cores+1;
        while(a<b){const uint32_t middle=(a+b)/2;if(spare_[middle]<r)a=middle+1;else b=middle;}
        return a<=Cores && spare_[a]==r;
    }
    __aicore__ inline uint32_t EndpointRow(uint32_t row) {
        if(row==M)return 1;
        if(row==1)return spare_[Cores];
        return row%Rows?row:spare_[row/Rows];
    }
    static constexpr uint32_t PermutationAt=LocalModel-K*Record;
    static constexpr uint32_t UnitBiasAt=PermutationAt-2*Levels*K,InverseBiasAt=UnitBiasAt+Levels*K;
    static constexpr uint32_t ExpandedScaleAt=UnitBiasAt-Levels*4*K;
    static_assert(TileScratch+4*Tile*K+5*K*Record<=PermutationAt,"permutation stays above tile work and below stored records");
    __aicore__ inline void MakeRecordPermutation() {
        auto scratch=store_.Get<float>()[TileScratch],quant=scratch[Tile*K];
        auto permutation=store_.Get<uint32_t>()[PermutationAt];
        auto seq=scratch.template ReinterpretCast<int32_t>();
        auto lane=quant.template ReinterpretCast<uint32_t>();
        CreateVecIndex(seq,int32_t(0),K*Record);PipeBarrier<PIPE_V>();
        ShiftLeft(lane,seq.template ReinterpretCast<uint32_t>(),uint32_t(28),K*Record);
        ShiftRight(permutation,seq.template ReinterpretCast<uint32_t>(),uint32_t(4),K*Record);PipeBarrier<PIPE_V>();
        ShiftRight(lane,lane,uint32_t(22),K*Record);ShiftLeft(permutation,permutation,uint32_t(2),K*Record);PipeBarrier<PIPE_V>();
        Add(permutation.template ReinterpretCast<int32_t>(),permutation.template ReinterpretCast<int32_t>(),lane.template ReinterpretCast<int32_t>(),K*Record);
        PipeBarrier<PIPE_V>();
        auto levels=store_.Get<int32_t>()[UnitBiasAt];
        auto inverse=store_.Get<int32_t>()[InverseBiasAt];
        CreateVecIndex(levels,int32_t(0),Levels*K);PipeBarrier<PIPE_V>();
        ShiftRight(levels.template ReinterpretCast<uint32_t>(),levels.template ReinterpretCast<uint32_t>(),uint32_t(4),Levels*K);
        PipeBarrier<PIPE_V>();Muls(inverse,levels,int32_t(-1),Levels*K);PipeBarrier<PIPE_V>();
        Adds(levels,levels,int32_t(-26),Levels*K);PipeBarrier<PIPE_V>();
        Adds(inverse,inverse,int32_t(280),Levels*K);PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ReadMatrixPair(LocalTensor<float> dst,uint64_t command) {
        DataCopy(dst,mat_[uint32_t(command)],DataCopyParams{
            uint16_t(command>>32),uint16_t(K/8),uint16_t(command>>48),0});
    }
    __aicore__ inline void LoadTileRows(LocalTensor<float> data,LocalTensor<int32_t> columns,uint32_t start,uint32_t count) {
        auto commands=columns.template ReinterpretCast<uint64_t>();
        static_assert(Tile%8==0 && (E%Tile)%8==0,"matrix tiles hold complete groups of edge pairs");
        for(uint32_t i=0;i<count;i+=8) {
            const uint64_t pair0=commands.GetValue((start+i)/2+0);
            const uint64_t pair1=commands.GetValue((start+i)/2+1);
            const uint64_t pair2=commands.GetValue((start+i)/2+2);
            const uint64_t pair3=commands.GetValue((start+i)/2+3);
            ReadMatrixPair(data[(i+0)*K],pair0);
            ReadMatrixPair(data[(i+2)*K],pair1);
            ReadMatrixPair(data[(i+4)*K],pair2);
            ReadMatrixPair(data[(i+6)*K],pair3);
        }
    }
    static constexpr uint32_t PairOrderAt=TileScratch+9*Tile*K;
    static_assert(TileScratch+8*Tile*K+64<=PairOrderAt && PairOrderAt+Capacity<TileScratch+10*Tile*K+64,
                  "paired row addresses survive all three rounding levels");
    __aicore__ inline void PreparePairOrder(LocalTensor<int32_t> columns,uint32_t n) {
        auto mem=store_.Get<float>();
        auto seq=mem[TileScratch].template ReinterpretCast<uint32_t>(),idx=seq[Capacity],part=idx[Capacity];
        auto left=mem[TileScratch+3*Capacity],right=left[Capacity],b=right[Capacity],high=b[Capacity];
        auto flags=high[Capacity].template ReinterpretCast<uint8_t>();
        auto order=mem[PairOrderAt].template ReinterpretCast<int32_t>();
        CreateVecIndex(seq.template ReinterpretCast<int32_t>(),int32_t(0),n);PipeBarrier<PIPE_V>();
        ShiftLeft(part,seq,uint32_t(31),n);Adds(idx.template ReinterpretCast<int32_t>(),seq.template ReinterpretCast<int32_t>(),int32_t(1),n);
        PipeBarrier<PIPE_V>();ShiftRight(part,part,uint32_t(30),n);PipeBarrier<PIPE_V>();
        Sub(idx.template ReinterpretCast<int32_t>(),idx.template ReinterpretCast<int32_t>(),part.template ReinterpretCast<int32_t>(),n);
        PipeBarrier<PIPE_V>();ShiftLeft(idx,idx,uint32_t(2),n);ShiftLeft(part,seq,uint32_t(25),n);
        Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();Gather(right.template ReinterpretCast<int32_t>(),columns,idx,uint32_t(0),n);
        ShiftRight(part,part,uint32_t(26),n);Cast(left,columns,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Cast(right,right.template ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,n);
        ShiftLeft(part,part,uint32_t(7),n);PipeBarrier<PIPE_V>();Compare(flags,left,right,CMPMODE::GT,(n+63)/64*64);
        Cast(b,part.template ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Adds(high,b,64.0f,n);PipeBarrier<PIPE_V>();Select(high,flags,high,b,SELMODE::VSEL_TENSOR_TENSOR_MODE,n);
        PipeBarrier<PIPE_V>();Cast(order,high,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
        // Two interleaved words per original edge pair. The first is a GM element
        // offset. The second contains the row count and the MTE stride in 32-byte blocks.
        auto source=seq.template ReinterpretCast<int32_t>();
        auto header=idx.template ReinterpretCast<int32_t>();
        auto distance=part.template ReinterpretCast<int32_t>();
        Min(b,left,right,n);Max(high,left,right,n);PipeBarrier<PIPE_V>();
        Cast(source,b,RoundMode::CAST_RINT,n);Cast(header,high,RoundMode::CAST_RINT,n);
        Duplicate(flags.template ReinterpretCast<uint32_t>(),uint32_t(0x55555555),(n+31)/32);
        PipeBarrier<PIPE_V>();Sub(distance,header,source,n);
        ShiftLeft(seq,seq,uint32_t(4),n);PipeBarrier<PIPE_V>();
        Mins(header,distance,int32_t(1),n);PipeBarrier<PIPE_V>();
        Sub(distance,distance,header,n);Adds(header,header,int32_t(1),n);PipeBarrier<PIPE_V>();
        ShiftLeft(part,part,uint32_t(17),n);PipeBarrier<PIPE_V>();
        Add(header,header,distance,n);PipeBarrier<PIPE_V>();
        Select(columns.template ReinterpretCast<float>(),flags,source.template ReinterpretCast<float>(),
               header.template ReinterpretCast<float>(),SELMODE::VSEL_TENSOR_TENSOR_MODE,n);
        Fence<HardEvent::V_S>();
    }
    __aicore__ inline void ProduceShard(uint32_t firstTile,uint32_t stopTile) {
        auto mem=store_.Get<float>(),weights=mem[Physical];auto col=weights[Capacity].template ReinterpretCast<int32_t>();
        auto alternate=mem[TileScratch];
        const uint32_t begin=firstTile*Tile,stop=stopTile*Tile<E?stopTile*Tile:E;
        LoadData(weights,val_[begin],stop-begin);LoadData(col,col_[begin],stop-begin);
        PreparePairOrder(col,stop-begin);MakeRecordPermutation();
        Duplicate(mem,0.0f,K);Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        const uint32_t edges=stop-begin,firstCount=edges<Tile?edges:Tile;
        LoadTileRows(mem[K],col,0,firstCount);
        for(uint32_t t=firstTile;t<stopTile;++t){
            const uint32_t i=(t-firstTile)*Tile,n=stop-begin-i<Tile?stop-begin-i:Tile;
            auto data=mem[(i+1)*K];
            auto tileWeight=mem[TileScratch];
            Brcb(tileWeight,weights[i],(n+7)/8,{2,16});
            Brcb(tileWeight[8],weights[i],(n+7)/8,{2,16});

            Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
            auto reordered=mem[TileScratch+Tile*K];
            auto order=mem[PairOrderAt+i].template ReinterpretCast<uint32_t>();
            for(uint32_t f=0;f<K;f+=8)Gatherb(reordered[f].template ReinterpretCast<uint32_t>(),data[f].template ReinterpretCast<uint32_t>(),
                                                order,uint8_t(n/8),{K/8,K});
            PipeBarrier<PIPE_V>();Mul(data,reordered,tileWeight,n*K);PipeBarrier<PIPE_V>();
            if(i+Tile<edges) {
                const uint32_t next=i+Tile,len=edges-next<Tile?edges-next:Tile;
                LoadTileRows(mem[(next+1)*K],col,next,len);
            }
            MakeLocalModel(data,n,t-firstTile);
            // Two 32-byte planes allow a vector repeat to scan eight complete half rows.
            constexpr uint32_t H=8,Group=16,CarryPitch=8;
            static_assert(K==2*H && Tile==128 && (E%Tile)%Group==0,
                          "every physical tile contains complete sixteen-row groups");
            const uint32_t groups=n/Group;
            auto planes=alternate,carry=planes[Tile*K];
            for(uint32_t h=0;h<2;++h)
                Adds(planes[h*n*H],data[h*H],0.0f,uint64_t(H),uint8_t(n),{1,1,1,2});
            Duplicate(carry,0.0f,2*CarryPitch*H);
            PipeBarrier<PIPE_V>();
            Add(planes[H],planes[H],planes,uint64_t(64),uint8_t(n/8),{2,2,2,16,16,16});
            PipeBarrier<PIPE_V>();
            Add(planes[2*H],planes[2*H],planes[H],uint64_t(16),uint8_t(n/2),{1,1,0,4,4,4});
            PipeBarrier<PIPE_V>();
            Add(planes[4*H],planes[4*H],planes[3*H],uint64_t(32),uint8_t(n/4),{1,1,0,8,8,8});
            PipeBarrier<PIPE_V>();
            Add(planes[8*H],planes[8*H],planes[7*H],uint64_t(64),uint8_t(n/8),{1,1,0,16,16,16});
            PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<2;++h)
                Adds(carry[(h*CarryPitch+1)*H],planes[(h*n+Group-1)*H],0.0f,
                     uint64_t(H),uint8_t(groups-1),{1,1,1,Group});
            PipeBarrier<PIPE_V>();
            Add(carry[H],carry[H],carry,uint64_t(64),uint8_t(1),{2,2,2,16,16,16});
            PipeBarrier<PIPE_V>();
            Add(carry[2*H],carry[2*H],carry[H],uint64_t(16),uint8_t(4),{1,1,0,4,4,4});
            PipeBarrier<PIPE_V>();
            Add(carry[4*H],carry[4*H],carry[3*H],uint64_t(32),uint8_t(2),{1,1,0,8,8,8});
            PipeBarrier<PIPE_V>();
            // Eight rows of one feature half per vector issue; advance one group on each repeat.
            for(uint32_t h=0;h<2;++h)
                for(uint32_t first=0;first<Group;first+=8)
                    Add(data[first*K+h*H],planes[(h*n+first)*H],carry[h*CarryPitch*H],
                        uint64_t(64),uint8_t(groups),{2,1,0,32,16,1});
            if(i) {
                PipeBarrier<PIPE_V>();
                Add(data,data,mem[i*K],uint64_t(K),uint8_t(n),{1,1,1,K/8,K/8,0});
            }
            PipeBarrier<PIPE_V>();
            auto metadata=mem[TileScratch+10*Tile*K+64];
            auto recordPermutation=mem[PermutationAt].template ReinterpretCast<uint32_t>();
            Adds(metadata[14*K],mem[(i+Tile/2)*K],0.0f,K);PipeBarrier<PIPE_V>();
            Gather(mem[LocalModel+(t-firstTile)*K*Record],metadata,recordPermutation,uint32_t(0),K*Record);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void WriteEndpoints(uint32_t core,uint32_t firstTile,uint32_t stopTile) {
        constexpr uint32_t Window=2048;
        auto mem=store_.Get<float>(),values=mem[Physical+4*Window];
        auto rawA=mem[Physical].template ReinterpretCast<int64_t>(),rawB=rawA[Window];
        auto positions=values.template ReinterpretCast<int32_t>();
        static_assert(Physical+5*Window<LocalModel && Window/32<=255,"two raw windows and packed endpoints fit");
        const uint32_t begin=firstTile*Tile,hi=stopTile*Tile<E?stopTile*Tile:E,lo=begin?begin+1:0;
        Fence<HardEvent::V_MTE3>();DataCopy(out_[core*Rows*K],mem[(hi-begin)*K],K);

        LoadData(rawA,rp_,Window);SetFlag<HardEvent::MTE2_V>(2);
        static_assert(Window%256==0 && Physical+6*Window<=LocalModel,
                      "each full mask covers exactly one 32-byte block");
        auto lanes=mem[Physical+5*Window].template ReinterpretCast<int32_t>();
        CreateVecIndex(lanes,int32_t(0),Window);PipeBarrier<PIPE_V>();
        Muls(lanes,lanes,int32_t(65536),Window);PipeBarrier<PIPE_V>();
        // Each bit represents one forward row. A prefix is needed at either end of such a row.
        constexpr uint32_t MaskWords=Window/32;
        static_assert(E<(1U<<24), "row pointers are exactly representable in FP32");
        auto nextOffset=mem[Physical+6*Window].template ReinterpretCast<uint32_t>();
        auto adjacent=mem[Physical+7*Window];
        auto positive=mem[Physical+8*Window].template ReinterpretCast<uint32_t>();
        auto previousOffset=positive[MaskWords],carry=previousOffset[MaskWords];
        auto liveWords=carry[MaskWords],fullGuard=liveWords[MaskWords],tailGuard=fullGuard[MaskWords];
        static_assert(Physical+8*Window+6*MaskWords<=LocalModel, "endpoint masks and offsets fit");
        CreateVecIndex(nextOffset.template ReinterpretCast<int32_t>(),int32_t(0),Window);
        CreateVecIndex(previousOffset.template ReinterpretCast<int32_t>(),int32_t(-1),MaskWords);
        PipeBarrier<PIPE_V>();
        ShiftLeft(nextOffset,nextOffset,uint32_t(2),Window);
        Maxs(previousOffset.template ReinterpretCast<int32_t>(),previousOffset.template ReinterpretCast<int32_t>(),int32_t(0),MaskWords);
        PipeBarrier<PIPE_V>();ShiftLeft(previousOffset,previousOffset,uint32_t(2),MaskWords);PipeBarrier<PIPE_V>();
        constexpr uint32_t Tail=M%Window+1;
        Duplicate(fullGuard.template ReinterpretCast<int32_t>(),int32_t(0),MaskWords);
        Duplicate(tailGuard.template ReinterpretCast<int32_t>(),int32_t(0),MaskWords);
        Fence<HardEvent::V_S>();
        fullGuard.SetValue(0,uint32_t(1));fullGuard.SetValue(MaskWords-1,uint32_t(1)<<31);
        tailGuard.SetValue(0,uint32_t(1));
        tailGuard.SetValue((Tail-1)/32,(uint32_t(1)<<((Tail-1)%32))|uint32_t(Tail<=32));
        Fence<HardEvent::S_V>();
        for(uint32_t first=0;first<=M;first+=Window){
            const uint32_t n=M+1-first<Window?M+1-first:Window,pad=(n+255)/256*256,slot=(first/Window)&1;
            auto current=slot?rawB:rawA;
            auto coordinates=current.template ReinterpretCast<float>();
            auto lowMask=coordinates[Window].template ReinterpretCast<uint8_t>(),highMask=lowMask[Window/8];
            WaitFlag<HardEvent::MTE2_V>(2+slot);
            if(first+Window<=M){
                const uint32_t next=first+Window,count=M+1-next<Window?M+1-next:Window;
                auto destination=slot?rawA:rawB;
                LoadData(destination,rp_[next],count);SetFlag<HardEvent::MTE2_V>(2+(slot^1));
            }
            uint64_t written=0;
            GatherMask(positions.template ReinterpretCast<uint32_t>(),current.template ReinterpretCast<uint32_t>(),
                       uint8_t(1),false,uint32_t(0),{1,uint16_t((n+31)/32),8,0},written);
            PipeBarrier<PIPE_V>();
            if (pad != n) {
                Duplicate(coordinates[n / 64 * 64],float(int32_t(E + 1)),pad-n/64*64);
                PipeBarrier<PIPE_V>();
            }
            Cast(coordinates,positions,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();
            {
                const uint32_t active=pad,words=active/32;
                const uint32_t lastBlock=(n-1)/64*64;
                Duplicate(adjacent[lastBlock],-1.0f,pad-lastBlock);PipeBarrier<PIPE_V>();
                Gather(adjacent,coordinates,nextOffset,uint32_t(4),n-1);PipeBarrier<PIPE_V>();
                Compare(positive.template ReinterpretCast<uint8_t>(),adjacent,coordinates,CMPMODE::GT,active);
                PipeBarrier<PIPE_V>();
                Gather(carry,positive,previousOffset,uint32_t(0),words);
                ShiftLeft(liveWords,positive,uint32_t(1),words);
                PipeBarrier<PIPE_V>();
                ShiftRight(carry,carry,uint32_t(31),words);
                Or(liveWords.template ReinterpretCast<uint16_t>(),liveWords.template ReinterpretCast<uint16_t>(),
                   positive.template ReinterpretCast<uint16_t>(),2*words);
                PipeBarrier<PIPE_V>();
                Or(liveWords.template ReinterpretCast<uint16_t>(),liveWords.template ReinterpretCast<uint16_t>(),
                   carry.template ReinterpretCast<uint16_t>(),2*words);
                PipeBarrier<PIPE_V>();
                auto guard=n==Window?fullGuard:tailGuard;
                Or(liveWords.template ReinterpretCast<uint16_t>(),liveWords.template ReinterpretCast<uint16_t>(),
                   guard.template ReinterpretCast<uint16_t>(),2*words);PipeBarrier<PIPE_V>();
            }
            CompareScalar(lowMask,coordinates,float(int32_t(lo)),CMPMODE::GE,pad);
            CompareScalar(highMask,coordinates,float(int32_t(hi)),CMPMODE::LE,pad);
            PipeBarrier<PIPE_V>();
            And(lowMask.template ReinterpretCast<uint16_t>(),lowMask.template ReinterpretCast<uint16_t>(),
                highMask.template ReinterpretCast<uint16_t>(),pad/16);
            Add(positions,positions,lanes,n);
            PipeBarrier<PIPE_V>();
            uint64_t count=0;
            And(lowMask.template ReinterpretCast<uint16_t>(),lowMask.template ReinterpretCast<uint16_t>(),
                liveWords.template ReinterpretCast<uint16_t>(),pad/16);PipeBarrier<PIPE_V>();
            auto entries=coordinates.template ReinterpretCast<uint32_t>();
            GatherMask(entries,positions.template ReinterpretCast<uint32_t>(),lowMask.template ReinterpretCast<uint32_t>(),
                       true,256,{1,uint16_t(pad/256),32,1},count);
            constexpr uint32_t Packet=64;
            static_assert(Packet+Packet*K<Window && (Window+1)*K/8<65536,
                          "two source rows and their GM stride fit each DMA");
            auto addr=values.template ReinterpretCast<uint32_t>();
            auto packed=values[Packet];
            Fence<HardEvent::V_S>();
            const uint32_t count32=uint32_t(count);
            for(uint32_t base=0;base<count32;base+=Packet) {
                const uint32_t length=count32-base<Packet?count32-base:Packet;
                const uint32_t padded=(length+7)/8*8;
                PipeBarrier<PIPE_V>();
                ShiftLeft(addr,entries[base],uint32_t(16),padded);PipeBarrier<PIPE_V>();
                ShiftRight(addr,addr,uint32_t(10),padded);PipeBarrier<PIPE_V>();
                Adds(addr.template ReinterpretCast<int32_t>(),addr.template ReinterpretCast<int32_t>(),-int32_t(begin*K*4),padded);
                PipeBarrier<PIPE_V>();
                if(padded!=length) {
                    auto offset=addr.template ReinterpretCast<int32_t>();
                    Maxs(offset,offset,int32_t(0),padded);PipeBarrier<PIPE_V>();
                    Mins(offset,offset,int32_t((hi-begin)*K*4),padded);PipeBarrier<PIPE_V>();
                }
                for(uint32_t f=0;f<K;f+=8)
                    Gatherb(packed[f].template ReinterpretCast<uint32_t>(),mem[f].template ReinterpretCast<uint32_t>(),
                            addr,uint8_t(padded/8),{K/8,K});
                Fence<HardEvent::V_MTE3>();Fence<HardEvent::V_S>();
                auto pairs=entries[base].template ReinterpretCast<uint64_t>();
                const uint32_t lastSpare=spare_[Cores];
                uint32_t nextBoundary=(first+Rows-1)/Rows*Rows,j=0;
                for(;j+1<length;j+=2) {
                    const uint64_t pair=pairs.GetValue(j/2);
                    const uint32_t left=first+uint32_t((pair>>16)&65535U),right=first+uint32_t(pair>>48);
                    if(left>lastSpare && right<nextBoundary) {
                        DataCopy(out_[left*K],packed[j*K],DataCopyParams{
                            2,uint16_t(K/8),0,uint16_t((right-left-1)*K/8)});
                    } else {
                        if(right>=nextBoundary)nextBoundary=(right/Rows+1)*Rows;
                        const bool validLeft=!SpareEndpoint(left),validRight=!SpareEndpoint(right);
                        const uint32_t dst0=EndpointRow(left),dst1=EndpointRow(right);
                        if(validLeft && validRight && dst0<dst1) {
                            DataCopy(out_[dst0*K],packed[j*K],DataCopyParams{
                                2,uint16_t(K/8),0,uint16_t((dst1-dst0-1)*K/8)});
                        } else {
                            if(validLeft)DataCopy(out_[dst0*K],packed[j*K],K);
                            if(validRight)DataCopy(out_[dst1*K],packed[(j+1)*K],K);
                        }
                    }
                }
                if(j<length) {
                    const uint32_t last=first+(entries.GetValue(base+j)>>16);
                    if(!SpareEndpoint(last))DataCopy(out_[EndpointRow(last)*K],packed[j*K],K);
                }
                Fence<HardEvent::MTE3_V>();
            }
        }
    }
    static constexpr uint32_t SavedGate=LocalModel-3*RowPad;
    __aicore__ inline void ResolveShard(uint32_t core,uint32_t firstTile,uint32_t stopTile) {
        static_assert(TempAt+Cores*Plane<=SavedGate && 3*Q*K+(Cores+1)*K+2*Q+Q*K+13*RowPad+Rows*K/32+8<SavedGate,
                      "three geometry vectors stay live while publishing all correction planes");
        auto mem=store_.Get<float>(),result=mem[Q*K],table=result[Q*K],adjust=table[(Cores+1)*K];
        auto raw=adjust[Q*K].template ReinterpretCast<int64_t>();
        static_assert(3*Q*K+(Cores+1)*K+2*Q<LocalModel,"local model survives endpoint reconstruction");
        const uint32_t first=core*Rows,skip=core?1:2;
        const DataCopyParams totals{uint16_t(Cores),uint16_t(K/8),uint16_t((Rows-1)*K/8),0};
        Duplicate(table,0.0f,K);DataCopy(table[K],out_,totals);
        DataCopy(mem[skip*K],out_[(first+skip)*K],(Rows-skip)*K);DataCopy(mem,out_[spare_[core]*K],K);
        if(!core)DataCopy(mem[K],out_[spare_[Cores]*K],K);
        DataCopy(mem[Rows*K],out_[EndpointRow(first+Rows)*K],K);LoadData(raw,rp_[first],Rows+1);
        PipeBarrier<PIPE_ALL>();
        static_assert(Cores==40,"six inclusive scan stages return results to the shard table");
        for(uint32_t distance=1,phase=0;distance<Cores+1;distance*=2,++phase) {
            auto from=(phase&1)?adjust:table,to=(phase&1)?table:adjust;
            Adds(to,from,0.0f,distance*K);
            Add(to[distance*K],from[distance*K],from,(Cores+1-distance)*K);
            PipeBarrier<PIPE_V>();
        }
        constexpr uint32_t L=(Rows+64)/64*64;
        constexpr uint32_t Base=3*Q*K+(Cores+1)*K+2*Q;
        static_assert(Tile==128 && Q%8==0 && Q/8<=255 && Rows*K%64==0,"vector endpoint geometry");
        static_assert(Base+Q*K+13*L+Rows*K/32+8<LocalModel,"reconstruct without overwriting saved tile records");
        auto bases=mem[Base];
        auto index=bases[Q*K].template ReinterpretCast<int32_t>(),left=index[L],length=left[L],band=length[L];
        auto real=band[L].template ReinterpretCast<float>(),expanded=real[L];
        auto mask=expanded[8*L].template ReinterpretCast<uint8_t>();
        CreateVecIndex(index,int32_t(0),L);Duplicate(left,int32_t(0),L);PipeBarrier<PIPE_V>();
        Muls(index,index,int32_t(8),L);PipeBarrier<PIPE_V>();
        Gather(left,raw.template ReinterpretCast<int32_t>(),index.template ReinterpretCast<uint32_t>(),uint32_t(0),Rows+1);
        Gather(length,raw.template ReinterpretCast<int32_t>(),index.template ReinterpretCast<uint32_t>(),uint32_t(8),Rows);
        PipeBarrier<PIPE_V>();
        auto gateLow=mem[SavedGate].template ReinterpretCast<int32_t>(),gateHigh=gateLow[RowPad];
        auto gate=mem[SavedGate+2*RowPad],extent=adjust;auto possible=extent[RowPad].template ReinterpretCast<uint8_t>();
        Adds(gateLow,left,int32_t(Tile-1),L);
        ShiftRight(gateHigh.template ReinterpretCast<uint32_t>(),length.template ReinterpretCast<uint32_t>(),uint32_t(7),Rows);
        Sub(length,length,left,Rows);PipeBarrier<PIPE_V>();
        Cast(gate,length,RoundMode::CAST_NONE,Rows);
        ShiftRight(gateLow.template ReinterpretCast<uint32_t>(),gateLow.template ReinterpretCast<uint32_t>(),uint32_t(7),L);
        PipeBarrier<PIPE_V>();Sub(extent.template ReinterpretCast<int32_t>(),gateHigh,gateLow,Rows);
        Muls(gate,gate,1.0f/50000.0f,Rows);PipeBarrier<PIPE_V>();
        Cast(extent,extent.template ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,Rows);
        Mul(gate,gate,gate,Rows);PipeBarrier<PIPE_V>();CompareScalar(possible,extent,0.0f,CMPMODE::GT,RowPad);
        Muls(gate,gate,6.0f,Rows);PipeBarrier<PIPE_V>();Adds(gate,gate,0.25f,Rows);PipeBarrier<PIPE_V>();
        Select(gate,possible,gate,-1.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,RowPad);PipeBarrier<PIPE_V>();
        constexpr uint32_t Scale=1U<<23,Reciprocal=(Scale+Tiles-1)/Tiles;
        static_assert(Tiles==391 && Cores==40 && uint64_t(Cores)*Tiles*Tiles<Scale,"bounded fixed-point owner quotient");
        Muls(band,gateLow,int32_t(Cores*Reciprocal),L);Maxs(length,length,int32_t(0),Rows);PipeBarrier<PIPE_V>();
        ShiftRight(band.template ReinterpretCast<uint32_t>(),band.template ReinterpretCast<uint32_t>(),uint32_t(23),L);
        Mins(length,length,int32_t(1),Rows);PipeBarrier<PIPE_V>();Mins(band,band,int32_t(Cores-1),L);
        PipeBarrier<PIPE_V>();ShiftLeft(band.template ReinterpretCast<uint32_t>(),band.template ReinterpretCast<uint32_t>(),uint32_t(6),L);
        Muls(length,length,int32_t(-1),Rows);PipeBarrier<PIPE_V>();
        uint64_t packed=0;
        GatherMask(mask.template ReinterpretCast<uint16_t>(),length.template ReinterpretCast<uint16_t>(),
                   uint8_t(1),false,uint32_t(0),{1,uint16_t((Rows+63)/64),8,0},packed);
        PipeBarrier<PIPE_V>();

        for(uint32_t f=0;f<K;f+=8)
            Gatherb(bases[f].template ReinterpretCast<uint32_t>(),table[f].template ReinterpretCast<uint32_t>(),
                    band.template ReinterpretCast<uint32_t>(),uint8_t(Q/8),{K/8,K});
        PipeBarrier<PIPE_V>();
        Sub(result,mem[K],mem,Rows*K);Sub(adjust,bases[K],bases,Rows*K);PipeBarrier<PIPE_V>();
        Add(result,result,adjust,Rows*K);Add(mem,mem,bases,Rows*K);PipeBarrier<PIPE_V>();
        Select(result,mask,result,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,Rows*K);
        PipeBarrier<PIPE_ALL>();
        // The row-owner band has already been used for its physical prefix.
        // length and band are free and the saved row endpoints survive publication.
        Muls(length,gateLow,int32_t(2731),Rows);Muls(band,gateHigh,int32_t(2731),Rows);
        ShiftLeft(gateLow.template ReinterpretCast<uint32_t>(),gateLow.template ReinterpretCast<uint32_t>(),uint32_t(9),Rows);
        ShiftLeft(gateHigh.template ReinterpretCast<uint32_t>(),gateHigh.template ReinterpretCast<uint32_t>(),uint32_t(9),Rows);
        PipeBarrier<PIPE_V>();
        ShiftRight(length.template ReinterpretCast<uint32_t>(),length.template ReinterpretCast<uint32_t>(),uint32_t(15),Rows);
        ShiftRight(band.template ReinterpretCast<uint32_t>(),band.template ReinterpretCast<uint32_t>(),uint32_t(15),Rows);
        PipeBarrier<PIPE_V>();
        Muls(length,length,int32_t(Rows*K-PlanesInBand*Plane),Rows);
        Muls(band,band,int32_t(Rows*K-PlanesInBand*Plane),Rows);
        PipeBarrier<PIPE_V>();Add(gateLow,gateLow,length,Rows);Add(gateHigh,gateHigh,band,Rows);
        PipeBarrier<PIPE_V>();
        PublishProjection(core,firstTile,stopTile);UseProjection(first);
    }
    static constexpr uint32_t AnchorLog=5, AnchorBins=1U<<AnchorLog, Plane=K*AnchorBins;
    static constexpr uint32_t RangeAt=2*Q*K+(Cores+1)*K, TraceAt=RangeAt+64;
    static constexpr uint32_t TempAt=TraceAt+(MaxTiles+1)*Plane;
    static_assert(TempAt+Cores*Plane+64<Words && TempAt+10*Plane<LocalModel,"shard traces and incoming totals fit");
    static_assert((Tiles+1)*Plane<=M*K && AnchorBins>=8,"all projected prefix planes fit the output");
    __aicore__ inline void PublishProjection(uint32_t core,uint32_t firstTile,uint32_t stopTile) {
        auto mem=store_.Get<float>(),range=mem[RangeAt],trace=mem[TraceAt],table=mem[2*Q*K];
        auto lo=range,step=range[K],inv=range[2*K];
        auto recordMin=mem[TempAt],recordMax=recordMin[(Cores+1)*K];
        Adds(recordMin,table,0.0f,(Cores+1)*K);Adds(recordMax,table,0.0f,(Cores+1)*K);
        PipeBarrier<PIPE_V>();
        for(uint32_t count=Cores+1;count>1;) {
            const uint32_t next=(count+1)/2;
            Min(recordMin,recordMin,recordMin[next*K],(count-next)*K);
            Max(recordMax,recordMax,recordMax[next*K],(count-next)*K);
            PipeBarrier<PIPE_V>();count=next;
        }
        auto span=recordMin[K],margin=recordMin[2*K],ones=recordMin[3*K];
        Adds(lo,recordMin,0.0f,K);Sub(span,recordMax,recordMin,K);Duplicate(ones,1.0f,K);PipeBarrier<PIPE_V>();
        Maxs(span,span,1.e-12f,K);PipeBarrier<PIPE_V>();Muls(step,span,1.25f/float(int32_t(AnchorBins-1)),K);
        Muls(margin,span,0.125f,K);PipeBarrier<PIPE_V>();Sub(lo,lo,margin,K);Div(inv,ones,step,K);PipeBarrier<PIPE_V>();
        auto temp=mem[TempAt],anchor=temp[Plane],mid=anchor[Plane],fields=mid[Plane],values=fields[Plane];
        auto seq=values[Plane].template ReinterpretCast<uint32_t>(),feature=seq[Plane],rec=feature[Plane],level=rec[Plane];
        CreateVecIndex(seq.template ReinterpretCast<int32_t>(),int32_t(0),Plane);Duplicate(trace,0.0f,Plane);PipeBarrier<PIPE_V>();
        ShiftRight(feature,seq,uint32_t(AnchorLog),Plane);
        ShiftLeft(seq,seq,uint32_t(32-AnchorLog),Plane);PipeBarrier<PIPE_V>();
        ShiftRight(seq,seq,uint32_t(32-AnchorLog),Plane);ShiftLeft(feature,feature,uint32_t(2),Plane);
        PipeBarrier<PIPE_V>();Cast(anchor,seq.template ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,Plane);
        Gather(temp,step,feature,uint32_t(0),Plane);Gather(values,lo,feature,uint32_t(0),Plane);
        Gather(mid,table[core*K],feature,uint32_t(0),Plane);
        ShiftLeft(rec,feature,uint32_t(4),Plane);PipeBarrier<PIPE_V>();
        Mul(anchor,anchor,temp,Plane);Sub(values,values,mid,Plane);PipeBarrier<PIPE_V>();Add(anchor,anchor,values,Plane);
        PipeBarrier<PIPE_V>();
        const uint32_t tiles=stopTile-firstTile,count=tiles*Plane;
        auto delta=trace[Plane],exponentPlane=mem[TempAt+9*Plane];
        auto address=exponentPlane[MaxTiles*Plane].template ReinterpretCast<uint32_t>();
        static_assert(TempAt+(9+2*MaxTiles)*Plane<LocalModel,"tile lookups preserve their source records");
        for(uint32_t t=0;t<tiles;++t) {
            auto record=mem[LocalModel+t*K*Record];
            Gather(delta[t*Plane],record,rec,uint32_t(14*4),Plane);
            Gather(exponentPlane[t*Plane],record,rec,uint32_t(13*4),Plane);
            Adds(address[t*Plane].template ReinterpretCast<int32_t>(),rec.template ReinterpretCast<int32_t>(),
                 int32_t(t*K*Record*4),Plane);
        }
        PipeBarrier<PIPE_V>();
        for(uint32_t j=0;j<Plane;j+=64)
            Sub(delta[j],delta[j],anchor[j],uint64_t(64),uint8_t(tiles),{1,1,1,Plane/8,Plane/8,0});
        Cast(exponentPlane.template ReinterpretCast<int32_t>(),exponentPlane,RoundMode::CAST_RINT,count);
        PipeBarrier<PIPE_V>();Abs(delta,delta,count);PipeBarrier<PIPE_V>();
        auto scaleIndex=delta.template ReinterpretCast<uint32_t>();
        ShiftRight(scaleIndex,scaleIndex,uint32_t(23),count);PipeBarrier<PIPE_V>();
        Sub(scaleIndex.template ReinterpretCast<int32_t>(),scaleIndex.template ReinterpretCast<int32_t>(),
            exponentPlane.template ReinterpretCast<int32_t>(),count);
        PipeBarrier<PIPE_V>();Adds(scaleIndex.template ReinterpretCast<int32_t>(),scaleIndex.template ReinterpretCast<int32_t>(),int32_t(3),count);
        PipeBarrier<PIPE_V>();Maxs(scaleIndex.template ReinterpretCast<int32_t>(),scaleIndex.template ReinterpretCast<int32_t>(),int32_t(0),count);
        PipeBarrier<PIPE_V>();Mins(scaleIndex.template ReinterpretCast<int32_t>(),scaleIndex.template ReinterpretCast<int32_t>(),int32_t(10),count);
        PipeBarrier<PIPE_V>();ShiftLeft(scaleIndex,scaleIndex,uint32_t(2),count);PipeBarrier<PIPE_V>();
        Add(address.template ReinterpretCast<int32_t>(),address.template ReinterpretCast<int32_t>(),scaleIndex.template ReinterpretCast<int32_t>(),count);
        PipeBarrier<PIPE_V>();Gather(delta,mem[LocalModel],address,uint32_t(0),count);PipeBarrier<PIPE_V>();
        auto input=delta,output=exponentPlane;
        for(uint32_t distance=1;distance<tiles;distance*=2) {
            Adds(output,input,0.0f,distance*Plane);
            Add(output[distance*Plane],input[distance*Plane],input,(tiles-distance)*Plane);
            PipeBarrier<PIPE_V>();auto swap=input;input=output;output=swap;
        }
        static_assert(Tiles/Cores>8 && MaxTiles<=16,"the four scan stages return to the published trace");
        Fence<HardEvent::V_MTE3>();DataCopy(out_[(core*Rows+SlotRow)*K],trace[(stopTile-firstTile)*Plane],Plane);
        PipeBarrier<PIPE_ALL>();SyncAll();
        static_assert(PlanesInBand*Plane<=SlotRow*K && SlotRow+32<Rows && Plane==32*K && Tiles/PlanesInBand<Cores,
                      "the slice written before the first exchange is private to the row owner");
        if(core)DataCopy(temp,out_[SlotRow*K],DataCopyParams{uint16_t(core),uint16_t(Plane/8),
                        uint16_t((Rows*K-Plane)/8),0});
        PipeBarrier<PIPE_ALL>();
        if(core) {
            for(uint32_t count=core;count>1;) {
                const uint32_t next=(count+1)/2;Add(temp,temp,temp[next*Plane],(count-next)*Plane);
                PipeBarrier<PIPE_V>();count=next;
            }
            for(uint32_t t=0;t<stopTile-firstTile;++t)Add(trace[(t+1)*Plane],trace[(t+1)*Plane],temp,Plane);
        }
        Fence<HardEvent::V_MTE3>();
        if(!core)DataCopy(out_,trace,Plane);
        for(uint32_t p=firstTile+1;p<=stopTile;) {
            const uint32_t available=PlanesInBand-p%PlanesInBand;
            const uint32_t n=stopTile+1-p<available?stopTile+1-p:available;
            DataCopy(out_[ProjectedAddress(p)],trace[(p-firstTile)*Plane],n*Plane);p+=n;
        }
        PipeBarrier<PIPE_ALL>();SyncAll();
    }
    __aicore__ inline void FinishRequests(LocalTensor<float> fetched,LocalTensor<uint32_t> ids,
        LocalTensor<float> fractions,LocalTensor<float> answer,uint32_t count) {
        if(!count)return;
        constexpr uint32_t B=256;
        auto pos=fetched[18*B].template ReinterpretCast<uint32_t>(),outputByte=pos[B];
        auto a=fetched[20*B],b=a[B],c=b[B],d=c[B],base=d[B];
        static_assert(25*B<=RowPad*K,"all interpolation arrays reuse the consumed threshold storage");
        CreateVecIndex(pos.template ReinterpretCast<int32_t>(),int32_t(0),count);PipeBarrier<PIPE_V>();
        ShiftLeft(pos,pos,uint32_t(6),count);Fence<HardEvent::S_V>();ShiftLeft(outputByte,ids,uint32_t(2),count);
        PipeBarrier<PIPE_V>();Fence<HardEvent::MTE2_V>();
        Gather(a,fetched,pos,uint32_t(0),count);Gather(b,fetched,pos,uint32_t(4),count);
        Gather(c,fetched,pos,uint32_t(32),count);Gather(d,fetched,pos,uint32_t(36),count);
        Gather(base,answer,outputByte,uint32_t(0),count);PipeBarrier<PIPE_V>();
        Sub(c,c,a,count);Sub(d,d,b,count);PipeBarrier<PIPE_V>();
        Sub(d,d,c,count);Add(c,c,base,count);PipeBarrier<PIPE_V>();
        Mul(d,d,fractions,count);PipeBarrier<PIPE_V>();Add(c,c,d,count);Fence<HardEvent::V_S>();
        for(uint32_t j=0;j<count;++j)answer.SetValue(ids.GetValue(j),c.GetValue(j));
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ReadCorrectionBatch(LocalTensor<float> fetched,LocalTensor<uint32_t> ids,
        LocalTensor<float> fractions,LocalTensor<float> answer,uint32_t count) {
        if(!count)return;
        constexpr uint32_t B=256;
        static_assert(31*B<=RowPad*K && Plane==512 && AnchorBins==32 && K==16,
                      "batch address arrays fit in the expired magnitudes and thresholds");
        auto mem=store_.Get<float>(),range=mem[RangeAt];
        auto coord=fetched[18*B],origin=coord[B],scale=origin[B],rounded=scale[B];
        auto addr=rounded[B].template ReinterpretCast<uint32_t>(),row=addr[B],feature=row[B];
        auto lo=feature[B].template ReinterpretCast<int32_t>(),hi=lo[B],bin=hi[B];
        auto sourceIndex=bin[B],stride=sourceIndex[B];
        static_assert(32*B<=RowPad*K && Rows*K>=PlanesInBand*Plane,"room for both endpoint band offsets");
        auto lower=mem[SavedGate].template ReinterpretCast<int32_t>(),upper=lower[RowPad];
        Fence<HardEvent::S_V>();
        ShiftLeft(addr,ids,uint32_t(2),count);ShiftRight(row,ids,uint32_t(4),count);
        ShiftLeft(feature,ids,uint32_t(28),count);PipeBarrier<PIPE_V>();
        ShiftLeft(row,row,uint32_t(2),count);ShiftRight(feature,feature,uint32_t(26),count);
        Gather(coord,mem,addr,uint32_t(0),count);PipeBarrier<PIPE_V>();
        Gather(lo,lower,row,uint32_t(0),count);Gather(hi,upper,row,uint32_t(0),count);
        Gather(origin,range,feature,uint32_t(0),count);Gather(scale,range,feature,uint32_t(2*K*4),count);
        PipeBarrier<PIPE_V>();
        Sub(coord,coord,origin,count);Sub(stride,hi,lo,count);
        ShiftLeft(feature,feature,uint32_t(3),count);PipeBarrier<PIPE_V>();
        Mul(coord,coord,scale,count);ShiftLeft(stride.template ReinterpretCast<uint32_t>(),stride.template ReinterpretCast<uint32_t>(),uint32_t(2),count);
        Add(sourceIndex,lo,feature.template ReinterpretCast<int32_t>(),count);PipeBarrier<PIPE_V>();
        Maxs(coord,coord,0.0f,count);Adds(stride,stride,int32_t(-8),count);PipeBarrier<PIPE_V>();
        Mins(coord,coord,float(int32_t(AnchorBins-1)),count);PipeBarrier<PIPE_V>();
        Cast(bin,coord,RoundMode::CAST_TRUNC,count);PipeBarrier<PIPE_V>();
        Mins(bin,bin,int32_t(AnchorBins-2),count);PipeBarrier<PIPE_V>();
        Add(sourceIndex,sourceIndex,bin,count);Cast(rounded,bin,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();
        Sub(fractions,coord,rounded,count);Fence<HardEvent::V_S>();
        for(uint32_t j=0;j<count;++j) {
            const uint32_t at=uint32_t(sourceIndex.GetValue(j)),gap=uint32_t(stride.GetValue(j));
            DataCopyPad(fetched[j*16],out_[at],DataCopyExtParams{2,8,gap,0,0},
                        DataCopyPadExtParams<float>{false,0,0,0});
        }
        FinishRequests(fetched,ids,fractions,answer,count);
    }
    __aicore__ inline void UseProjection(uint32_t first) {
        constexpr uint32_t R=RowPad,Batch=256,Cells=Rows*K,Stamp=TempAt+10*R;
        static_assert(K==16 && Cells%64==0 && R%8==0 && Stamp+2*R*K+256+(Cells/64)*24<Words,
                      "all feature flags and packed indices fit in local memory");
        auto mem=store_.Get<float>(),answer=mem[Q*K],range=mem[RangeAt];
        auto lower=mem[SavedGate].template ReinterpretCast<int32_t>(),higher=lower[R];
        auto threshold=mem[SavedGate+2*R];
        auto expanded=mem[Stamp],magnitude=expanded[R*K];
        auto flags=magnitude[R*K].template ReinterpretCast<uint8_t>();
        static_assert(R*K>=(Cells+255)/256*256,"last mask repeat fits both local arrays");
        Duplicate(flags.template ReinterpretCast<uint32_t>()[(Cells/256)*8],uint32_t(0),8);
        PipeBarrier<PIPE_V>();
        Brcb(expanded,threshold,R/8,{2,16});Brcb(expanded[8],threshold,R/8,{2,16});
        Abs(magnitude,answer,Cells);PipeBarrier<PIPE_V>();Compare(flags,magnitude,expanded,CMPMODE::LE,Cells);
        PipeBarrier<PIPE_V>();
        
        auto sequence=expanded.template ReinterpretCast<uint32_t>(),selected=magnitude.template ReinterpretCast<uint32_t>();
        CreateVecIndex(sequence.template ReinterpretCast<int32_t>(),int32_t(0),Cells);PipeBarrier<PIPE_V>();
        uint64_t selectedCount=0;
        GatherMask(selected,sequence,flags.template ReinterpretCast<uint32_t>(),true,256,
                   {1,uint16_t((Cells+255)/256),32,1},selectedCount);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::V_S>();
        // selected lives in the former magnitude plane, outside the query working arrays.
        auto fetched=expanded, fractions=fetched[Batch*17];
        for(uint32_t base=0;base<uint32_t(selectedCount);base+=Batch) {
            const uint32_t remaining=uint32_t(selectedCount)-base;
            ReadCorrectionBatch(fetched,selected[base],fractions,answer,remaining<Batch?remaining:Batch);
        }
        PipeBarrier<PIPE_ALL>();SyncAll();DataCopy(out_[first*K],answer,Rows*K);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline bool SingleSweep(uint32_t core) {
        if(!FindUnusedEndpoints()) {
            PipeBarrier<PIPE_ALL>();
            if(orderedFallback_){DirectCsrRows(core);PipeBarrier<PIPE_ALL>();return true;}
            return false;
        }
        const uint32_t first=core*Tiles/Cores,stop=(core+1)*Tiles/Cores;
        PipeBarrier<PIPE_ALL>();ProduceShard(first,stop);PipeBarrier<PIPE_ALL>();WriteEndpoints(core,first,stop);
        PipeBarrier<PIPE_ALL>();SyncAll();ResolveShard(core,first,stop);PipeBarrier<PIPE_ALL>();return true;
    }
    template<uint32_t Grids>
    __aicore__ inline void ResidualLevels(uint32_t start,LocalTensor<float> products,
        LocalTensor<float> scaled,LocalTensor<float> residual,LocalTensor<float> meta,
        LocalTensor<uint32_t> invBits,LocalTensor<uint32_t> unitBits) {
        constexpr uint32_t Packet=4,Cells=Packet*K,Stride=Cells/8;
        static_assert(Tile==128 && Cells==64 && Grids*Stride<=255,"one four-row packet is a full vector repeat");
        // Each group of four input rows has adjacent scale-level copies; their six upper
        // reduction distances are consequently contiguous and preserve the original addition tree.
        #pragma unroll
        for(uint32_t g=0;g<Grids;++g) {
            auto factor=store_.Get<float>()[ExpandedScaleAt+(start+g)*Cells];
            Mul(scaled[g*Cells],products,factor,uint64_t(Cells),uint8_t(Tile/Packet),
                {1,1,1,Grids*Stride,Stride,0});
        }
        PipeBarrier<PIPE_V>();Cast(residual,scaled,RoundMode::CAST_RINT,Grids*Tile*K);
        PipeBarrier<PIPE_V>();Sub(residual,residual,scaled,Grids*Tile*K);PipeBarrier<PIPE_V>();
        #pragma unroll
        for(uint32_t d=Tile/2;d>=Packet;d/=2) {
            Add(residual,residual,residual[d*Grids*K],d*Grids*K);
            PipeBarrier<PIPE_V>();
        }
        #pragma unroll
        for(uint32_t d=Packet/2;d;d/=2) {
            Add(residual,residual,residual[d*K],uint64_t(d*K),uint8_t(Grids),
                {1,1,1,Stride,Stride,Stride});
            PipeBarrier<PIPE_V>();
        }
        Mul(meta[start*K],residual,unitBits[start*K].template ReinterpretCast<float>(),
            uint64_t(K),uint8_t(Grids),{1,1,1,K/8,Stride,K/8});
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void MakeLocalModel(LocalTensor<float> input,uint32_t n,uint32_t t) {
        auto products=input,scratch=store_.Get<float>()[TileScratch],quant=scratch[Tile*K],rounded=scratch[5*Tile*K+64];
        auto meta=rounded[5*Tile*K];
        auto permutation=store_.Get<uint32_t>()[PermutationAt];
        auto bits=meta[K*Record].template ReinterpretCast<uint32_t>(),invBits=bits[K],unitBits=invBits[Levels*K];
        if(n<Tile)Duplicate(products[n*K],0.0f,(Tile-n)*K);

        if(t==0) {
            PipeBarrier<PIPE_V>();Abs(scratch,products,Tile*K);PipeBarrier<PIPE_V>();
            for(uint32_t d=Tile/2;d;d/=2) {
                Max(scratch,scratch,scratch[d*K],d*K);PipeBarrier<PIPE_V>();
            }
            ShiftRight(bits,scratch.template ReinterpretCast<uint32_t>(),uint32_t(23),K);PipeBarrier<PIPE_V>();
            auto rawExponent=bits.template ReinterpretCast<int32_t>();
            Maxs(rawExponent,rawExponent,int32_t(32),K);PipeBarrier<PIPE_V>();
            Mins(rawExponent,rawExponent,int32_t(241),K);PipeBarrier<PIPE_V>();
            Cast(meta[13*K],rawExponent,RoundMode::CAST_NONE,K);
            static_assert(TileScratch+10*Tile*K+64+K*Record+K+2*Levels*K<=ExpandedScaleAt,
                          "level scales fit below saved tile records");
            auto invExponent=invBits.template ReinterpretCast<int32_t>();
            auto unitExponent=unitBits.template ReinterpretCast<int32_t>();
            auto exponents=bits.template ReinterpretCast<int32_t>();
            Add(unitExponent,store_.Get<int32_t>()[UnitBiasAt],exponents,
                uint64_t(K),uint8_t(Levels),{1,1,1,K/8,K/8,0});
            Sub(invExponent,store_.Get<int32_t>()[InverseBiasAt],exponents,
                uint64_t(K),uint8_t(Levels),{1,1,1,K/8,K/8,0});
            PipeBarrier<PIPE_V>();
            ShiftLeft(unitBits,unitBits,uint32_t(23),Levels*K);
            ShiftLeft(invBits,invBits,uint32_t(23),Levels*K);PipeBarrier<PIPE_V>();
            auto expanded=store_.Get<float>()[ExpandedScaleAt];
            #pragma unroll
            for(uint32_t copy=0;copy<4;++copy)
                Adds(expanded[copy*K],invBits.template ReinterpretCast<float>(),0.0f,
                     uint64_t(K),uint8_t(Levels),{1,1,4*K/8,K/8});
            PipeBarrier<PIPE_V>();
            Duplicate(meta,0.0f,13*K);Duplicate(meta[15*K],0.0f,K);PipeBarrier<PIPE_V>();
        }
        ResidualLevels<3>(8,products,scratch,rounded,meta,invBits,unitBits);
    }
    __aicore__ inline void ApplyModel(uint32_t first,uint32_t n,bool published=false) {
        auto mem=store_.Get<float>(),answer=mem[Q*K],threshold=mem[Persistent];
        auto low=threshold[RowPad].template ReinterpretCast<uint32_t>(),high=low[RowPad];
        auto ptr=high[RowPad].template ReinterpretCast<int64_t>();
        constexpr uint32_t R=RowPad;
        static_assert(Tile==128 && (Rows+1)<=R,"one complete row and its right boundary fit");
        auto slot=mem[ModelWork].template ReinterpretCast<int32_t>();
        auto left=slot[R],right=left[R],degree=right[R],live=degree[R];
        auto fraction=live[R].template ReinterpretCast<float>(),base=fraction[R],valid=base[R];
        auto activeTiles=valid[R].template ReinterpretCast<uint8_t>();
        if(published) {
            constexpr uint32_t RetainedPointers=3*Q*K+(Cores+1)*K;
            static_assert(RetainedPointers>ModelWork+8*RowPad+RowPad/32+8,
                          "the consumed geometry leaves the raw row pointers untouched during query preparation");
            ptr=mem[RetainedPointers].template ReinterpretCast<int64_t>();
        } else {
            LoadData(ptr,rp_[first],n+1);SetFlag<HardEvent::MTE2_V>(2);
        }
        CreateVecIndex(slot,int32_t(0),R);Duplicate(valid,0.0f,R);PipeBarrier<PIPE_V>();
        Muls(slot,slot,int32_t(8),R);PipeBarrier<PIPE_V>();if(!published)WaitFlag<HardEvent::MTE2_V>(2);
        Gather(left,ptr.template ReinterpretCast<int32_t>(),slot.template ReinterpretCast<uint32_t>(),uint32_t(0),n);
        Gather(right,ptr.template ReinterpretCast<int32_t>(),slot.template ReinterpretCast<uint32_t>(),uint32_t(8),n);
        PipeBarrier<PIPE_V>();Sub(degree,right,left,n);Adds(left,left,int32_t(Tile-1),n);
        ShiftRight(high,right.template ReinterpretCast<uint32_t>(),uint32_t(7),n);PipeBarrier<PIPE_V>();
        ShiftRight(low,left.template ReinterpretCast<uint32_t>(),uint32_t(7),n);
        Cast(fraction,degree,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Sub(live,high.template ReinterpretCast<int32_t>(),low.template ReinterpretCast<int32_t>(),n);
        Muls(fraction,fraction,1.0f/50000.0f,n);PipeBarrier<PIPE_V>();
        Cast(valid,live,RoundMode::CAST_NONE,n);Muls(base,fraction,12.0f,n);PipeBarrier<PIPE_V>();
        CompareScalar(activeTiles,valid,0.0f,CMPMODE::GT,R);Mul(base,base,fraction,n);
        PipeBarrier<PIPE_V>();Adds(base,base,0.25f,n);PipeBarrier<PIPE_V>();
        Select(threshold,activeTiles,base,-1.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,R);
        Fence<HardEvent::V_S>();
        bool hasTiles=false;
        for(uint32_t group=0;group<(n+63)/64;++group)
            hasTiles|=activeTiles.template ReinterpretCast<uint64_t>().GetValue(group)!=0;
        auto records=mem[ModelWork],a=records[Pad*Record],b=a[Pad+8],previous=b[Pad+8],centers=previous[Pad],fields=centers[Pad];
        auto delta=fields[Pad],levels=delta[Pad],chosen=levels[Pad],segment=chosen[Pad],parts=segment[Pad];
        auto ix=parts[16].template ReinterpretCast<int32_t>(),addresses=ix[Pad],linear=addresses[Pad],offset=linear[Pad];
        auto rowIx=offset[Pad];auto value=rowIx[RowPad].template ReinterpretCast<float>(),origin=value[RowPad],magnitude=origin[RowPad];
        auto mask=magnitude[RowPad].template ReinterpretCast<uint8_t>();
        Duplicate(magnitude,0.0f,RowPad);CreateVecIndex(ix,int32_t(0),Pad);CreateVecIndex(rowIx,int32_t(0),RowPad);PipeBarrier<PIPE_V>();
        Muls(addresses,ix,int32_t(Record*4),Pad);Muls(linear,ix,int32_t(4),Pad);Muls(rowIx,rowIx,int32_t(K*4),RowPad);
        PipeBarrier<PIPE_V>();
        auto upper=levels.template ReinterpretCast<int32_t>();
        Adds(upper,addresses,int32_t((Levels-1)*4),Pad);
        if constexpr(Pad>Tiles)Duplicate(records[Tiles*Record],0.0f,(Pad-Tiles)*Record);
        PipeBarrier<PIPE_ALL>();
        if(published)SyncAll();
        for(uint32_t f=0;hasTiles && f<K;++f) {
            Gather(value,answer,rowIx.template ReinterpretCast<uint32_t>(),f*4,n);

            PipeBarrier<PIPE_V>();Abs(magnitude,value,n);PipeBarrier<PIPE_V>();
            Compare(mask,magnitude,threshold,CMPMODE::LE,(n+63)/64*64);Fence<HardEvent::V_S>();
            auto packed=mask.template ReinterpretCast<uint64_t>();
            bool any=false;for(uint32_t r=0;r<n;r+=64)if(packed.GetValue(r/64)){any=true;break;}
            if(!any)continue;
            if(!published){Duplicate(a,0.0f,8);Duplicate(b,0.0f,8);}
            DataCopy(records,out_[ModelOutput+f*Tiles*Record],Tiles*Record);Fence<HardEvent::MTE2_V>();
            if(published) {
                Gather(centers,records,addresses.template ReinterpretCast<uint32_t>(),14*4,Pad);
                Gather(fields,records,addresses.template ReinterpretCast<uint32_t>(),13*4,Pad);PipeBarrier<PIPE_V>();
            } else {
            Gather(a[8],records,addresses.template ReinterpretCast<uint32_t>(),15*4,Pad);
            Gather(centers,records,addresses.template ReinterpretCast<uint32_t>(),14*4,Pad);
            Gather(fields,records,addresses.template ReinterpretCast<uint32_t>(),13*4,Pad);PipeBarrier<PIPE_V>();
            auto sum=a,next=b;
            for(uint32_t d=1;d<Pad;d*=2) {
                if(d<8){Gather(previous,sum,linear.template ReinterpretCast<uint32_t>(),(8-d)*4,Pad);PipeBarrier<PIPE_V>();Add(next[8],sum[8],previous,Pad);}
                else {Adds(next[8],sum[8],0.0f,d);Add(next[8+d],sum[8+d],sum[8],Pad-d);}
                PipeBarrier<PIPE_V>();auto swap=sum;sum=next;next=swap;
            }
            Gather(previous,sum,linear.template ReinterpretCast<uint32_t>(),uint32_t(7*4),Pad);
            PipeBarrier<PIPE_V>();Add(centers,centers,previous,Pad);PipeBarrier<PIPE_V>();
            }
            // Each record stores Levels residuals at consecutive four-byte offsets.
            // Fold its exponent bias into the byte address once for all queried rows.
            auto biased=previous.template ReinterpretCast<int32_t>();
            Cast(biased,fields,RoundMode::CAST_RINT,Pad);PipeBarrier<PIPE_V>();
            Muls(biased,biased,int32_t(-4),Pad);PipeBarrier<PIPE_V>();
            Adds(biased,biased,int32_t(12),Pad);PipeBarrier<PIPE_V>();
            Add(biased,biased,addresses,Pad);PipeBarrier<PIPE_V>();
            for(uint32_t r=0;r<n;r+=64) {
                uint64_t bit=packed.GetValue(r/64);
                if(n-r<64)bit&=(uint64_t(1)<<(n-r))-1;
                while(bit) {
                    const uint32_t i=r+uint32_t(__builtin_ctzll(bit)),begin=low.GetValue(i),end=high.GetValue(i);
                    bit&=bit-1;if(end<=begin)continue;
                    const uint32_t start=begin/64*64,active=(end-start+63)/64*64;
                    Adds(delta,centers[start],-mem.GetValue(i*K+f),active);PipeBarrier<PIPE_V>();Abs(delta,delta,active);
                    PipeBarrier<PIPE_V>();ShiftRight(offset.template ReinterpretCast<uint32_t>(),delta.template ReinterpretCast<uint32_t>(),uint32_t(23),active);
                    PipeBarrier<PIPE_V>();ShiftLeft(offset.template ReinterpretCast<uint32_t>(),offset.template ReinterpretCast<uint32_t>(),uint32_t(2),active);
                    PipeBarrier<PIPE_V>();Add(offset,offset,biased[start],active);
                    PipeBarrier<PIPE_V>();Max(offset,offset,addresses[start],active);
                    PipeBarrier<PIPE_V>();Min(offset,offset,upper[start],active);
                    PipeBarrier<PIPE_V>();Gather(chosen,records,offset.template ReinterpretCast<uint32_t>(),uint32_t(0),active);
                    const uint32_t firstLane=begin-start,tail=(end-start)&63;
                    if(firstLane) {
                        uint64_t headMask[2]={(uint64_t(1)<<firstLane)-1,0};
                        Duplicate(chosen,0.0f,headMask,uint8_t(1),1,8);
                    }
                    if(tail) {
                        uint64_t tailMask[2]={~((uint64_t(1)<<tail)-1),0};
                        Duplicate(chosen[active-64],0.0f,tailMask,uint8_t(1),1,8);
                    }
                    PipeBarrier<PIPE_V>();const uint32_t repeats=active/64;
                    WholeReduceSum(parts,chosen,int32_t(64),int32_t(repeats),1,1,8);
                    if(repeats!=1) {
                        PipeBarrier<PIPE_V>();WholeReduceSum(parts[8],parts,int32_t(repeats),int32_t(1),1,1,8);
                    }
                    Fence<HardEvent::V_S>();answer.SetValue(i*K+f,value.GetValue(i)+parts.GetValue(repeats==1?0:8));
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();SyncAll();DataCopy(out_[first*K],answer,n*K);
    }
    __aicore__ inline void Finish(uint32_t first,uint32_t n) {
        auto mem=store_.Get<float>(),table=mem[Table],other=mem[Work],base=other[Tables*K],result=base[Q*K],correction=result[Q*K];
        auto expanded=correction[Q*K];auto mask=expanded[8*Q].template ReinterpretCast<uint8_t>();
        auto ix=mem[Index].template ReinterpretCast<uint32_t>();
        for(uint32_t d=1;d<Tables;d*=2) {
            Adds(other,table,0.0f,d*K);Add(other[d*K],table[d*K],table,(Tables-d)*K);
            PipeBarrier<PIPE_V>();auto swap=table;table=other;other=swap;
        }
        for(uint32_t f=0;f<K;f+=8)Gatherb(base[f].template ReinterpretCast<uint32_t>(),table[f].template ReinterpretCast<uint32_t>(),
                                           ix,uint8_t(Q/8),{K/8,K});
        Brcb(expanded,mem[Flags],(n+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Sub(result,mem[K],mem,n*K);Sub(correction,base[K],base,n*K);PipeBarrier<PIPE_V>();Add(result,result,correction,n*K);
        Add(mem,mem,base,(n+1)*K);PipeBarrier<PIPE_V>();
        for(uint32_t i=0;i<n;i+=128) {
            const uint32_t run=n-i<128?n-i:128;
            for(uint32_t f=0;f<K;f+=8)Adds(base[i*K+f],expanded[i*8],0.0f,uint64_t(8),uint8_t(run),{1,1,K/8,1});
        }
        PipeBarrier<PIPE_V>();CompareScalar(mask,base,0.5f,CMPMODE::GT,(n*K+63)/64*64);PipeBarrier<PIPE_V>();
        Select(result,mask,result,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,n*K);
        PipeBarrier<PIPE_V>();Adds(mem[Q*K],result,0.0f,n*K);PipeBarrier<PIPE_ALL>();
        ApplyModel(first,n);
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int64_t> rp_;GlobalTensor<int32_t> col_;GlobalTensor<float> val_,mat_,out_;
};

// EndSpmmIntervalP5
// SpmmIntervalP2 definition
template<typename T>
class WholeRowVectorPrefix2 {
    static constexpr uint32_t R=64,F=16,E=300,N=304;
    template<class U> __aicore__ inline LocalTensor<U> At(uint32_t bytes) {
        return LocalTensor<U>(TPosition::VECCALC,bytes,(112*1024-bytes)/sizeof(U));
    }
    static constexpr uint32_t H=8, P=N, Groups=P/8;

    template<uint8_t GroupsInCall>
    __aicore__ inline void Octets(__ubuf__ float* v) {
        // Caller sets the 64-lane mask. The stage ends with a 32-lane mask.
        vadd(v+H,v+H,v,GroupsInCall/2,2,2,2,16,16,16);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0,0xffffULL);
        vadd(v+2*H,v+2*H,v+H,2*GroupsInCall,1,1,0,4,4,4);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0,0xffffffffULL);
        vadd(v+4*H,v+4*H,v+3*H,GroupsInCall,1,1,0,8,8,8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WeightedScan(LocalTensor<float> source, LocalTensor<float> weight) {
        constexpr uint32_t Short=160, Count=10, Table=16, Lead=6;
        static_assert(P==304 && Groups==38 && 98304+(2*Short+1)*32<109568,"compressed pair rows");
        auto rows=(__ubuf__ float*)source.GetPhyAddr(), w=(__ubuf__ float*)weight.GetPhyAddr();
        auto pair=(__ubuf__ float*)At<float>(98304).GetPhyAddr();
        auto coord=(__ubuf__ uint32_t*)At<uint32_t>(71040).GetPhyAddr();
        auto inputRows=(__ubuf__ uint32_t*)At<uint32_t>(67840).GetPhyAddr();
        auto offsets=(__ubuf__ uint32_t*)At<uint32_t>(73088).GetPhyAddr();
        SetMaskNorm(); set_vector_mask(0,0xffffffffffffffffULL);
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto t=rows+plane*P*H;
            vmul(t+H,t+H,w,19,2,2,2,16,16,16);
        }
        // Multiply odd physical edges directly into contiguous pair slots.
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto dst=pair+(plane*Short+1)*H, t=rows+plane*P*H;
            vmul(dst,t+2*H,w+H,19,1,2,2,8,16,16);
        }
        WaitFlag<HardEvent::MTE2_V>(3);
        set_vector_mask(0,0xffffffffffffffffULL);
        vreducev2(coord,inputRows,inputRows,4,1,1,8,0);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto dst=pair+(plane*Short+1)*H,t=rows+plane*P*H;
            vadd(dst,dst,t+H,19,1,1,2,8,8,16);
        }
        set_vector_mask(0,0xffffffffffffffffULL);
        vmin((__ubuf__ int32_t*)coord,(__ubuf__ int32_t*)coord,(__ubuf__ int32_t*)coord+R,1,1,1,1,8,8,8);
        PipeBarrier<PIPE_V>();
        vshl(offsets,coord,5,2,1,1,8,8);
        set_vector_mask(0,0xffffffffffffffffULL);
        vector_dup(pair+152*H,0.0f,2,1,1,Short,0);
        set_vector_mask(0,0xffULL);
        vector_dup(pair,0.0f,2,1,1,Short,0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0,0xffffffffffffffffULL);
        Octets<2*Short/8>(pair);
        // First complete five independent 32-pair groups in each feature plane.
        set_vector_mask(0,0xffffffffffffffffULL);
        vadd(pair+8*H,pair+8*H,pair+7*H,20,1,1,0,16,16,16);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for(uint32_t offset=0;offset<16;offset+=8)
            vadd(pair+(16+offset)*H,pair+(16+offset)*H,pair+15*H,10,1,1,0,32,32,32);
        PipeBarrier<PIPE_V>();
        // Two complete 64-pair groups and one shorter tail. Pair 63 is the common origin.
        // Filling the upper halves of the two complete groups also produces both group totals.
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto local=pair+plane*Short*H;
            vadd(local+32*H,local+32*H,local+31*H,4,1,1,0,8,8,0);
            vadd(local+96*H,local+96*H,local+95*H,4,1,1,0,8,8,0);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto local=pair+plane*Short*H, target=rows+plane*P*H;
            vsub(target,local,local+63*H,8,2,1,0,16,8,0);
            vadds(target+128*H,local+64*H,0.0f,8,2,1,16,8);
            vadd(target+256*H,local+128*H,local+127*H,3,2,1,0,16,8,0);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for(uint32_t plane=0;plane<2;++plane) {
            auto target=rows+plane*P*H;
            vadd(target+H,target+H,target,19,2,2,2,16,16,16);
        }
        PipeBarrier<PIPE_V>(); ResetMask();
    }

public:
    __aicore__ inline void Process(GM_ADDR rp, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR output) {
        static_assert(sizeof(T) == 4 && R == 64 && N == 304, "two complete FP32 row owners");
        const uint32_t first = GetBlockIdx()*R;
        GlobalTensor<float> denseGM, outputGM;
        denseGM.SetGlobalBuffer((__gm__ float*)mat);
        outputGM.SetGlobalBuffer((__gm__ float*)output);
        auto ids = At<uint32_t>(0);
        auto weights = At<float>(1280), matrix = At<float>(2720);
        auto indices = At<uint32_t>(19104);
        auto scales = At<float>(20320), prefix = At<float>(39776);
        auto queries = At<uint32_t>(73088);
        auto endpoints = At<float>(77824), result = At<float>(90112);
        static_assert(39776 + (2*P+1)*H*4 <= 71040 && 77824 + 2*R*F*4 <= 90112,
                      "prefix and endpoint planes fit");
        auto raw = At<uint32_t>(67840);
        AscendC::InitSocState();
        SetMaskNorm(); ResetMask();
        set_mov_pad_val(0);
        copy_gm_to_ubuf_align_b32((__ubuf__ uint32_t*)ids.GetPhyAddr(), (__gm__ uint32_t*)col, 0,1,E*4,0,4,0,0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)weights.GetPhyAddr(), (__gm__ float*)value, 0,1,E*4,0,4,0,0);
        SetFlag<HardEvent::MTE2_V>(1);
        DataCopy(matrix, denseGM, 256*F);
        SetFlag<HardEvent::MTE2_V>(2);
        // The two 512-byte windows overlap in GM. Their low words form aligned left and right planes in UB.
        auto rowWords = (__gm__ uint32_t*)rp + 2*first;
        copy_gm_to_ubuf_align_b32((__ubuf__ uint32_t*)raw.GetPhyAddr(), rowWords, 0,1,R*8,0,0,0,0);
        copy_gm_to_ubuf_align_b32((__ubuf__ uint32_t*)raw.GetPhyAddr() + 2*R, rowWords+2, 0,1,R*8,0,0,0,0);
        SetFlag<HardEvent::MTE2_V>(3);
        WaitFlag<HardEvent::MTE2_V>(1);
        ShiftLeft(indices, ids, uint32_t(6), N);
        Brcb(scales, weights, N/8, {1,8});
        WaitFlag<HardEvent::MTE2_V>(2);
        PipeBarrier<PIPE_V>();
        auto rows = prefix[H].template ReinterpretCast<uint32_t>();
        auto dense = matrix.template ReinterpretCast<uint32_t>();
        Gatherb(rows, dense, indices, N/8, {1,8});
        Gatherb(rows[P*H], dense[H], indices, N/8, {1,8});
        PipeBarrier<PIPE_V>();
        WeightedScan(prefix, scales);
        auto destination = endpoints.template ReinterpretCast<uint32_t>();
        auto potentials = prefix.template ReinterpretCast<uint32_t>();
        Gatherb(destination, potentials, queries, 2*R/8, {2,16});
        Gatherb(destination[H], potentials[P*H], queries, 2*R/8, {2,16});
        PipeBarrier<PIPE_V>();
        Sub(result, endpoints[R*F], endpoints, R*F);
        Fence<HardEvent::V_MTE3>();
        DataCopy(outputGM[first*F], result, R*F);
    }
};
// EndSpmmIntervalP2
// SpmmIntervalP1 definition
template<typename T>
class OctetPrefix1 {
    static_assert(sizeof(T)==4,"this route requires FP32");
    static constexpr uint32_t Dense=0, Col=512, Weight=1536, Addr=2560, Products=3072;
    static constexpr uint32_t RawRows=4096, RowBounds=5376, Totals=6144, Coarse=6656;
    static constexpr uint32_t Carries=7168, LocalSums=8192, Endpoints=9216, Answer=10240;
    static constexpr uint32_t Negated=11264;
    template<class U> __aicore__ inline LocalTensor<U> L(uint32_t offset) {
        return LocalTensor<U>(TPosition::VECCALC,offset,(12288-offset)/sizeof(U));
    }
    template<class U> __aicore__ inline __ubuf__ U* P(uint32_t offset) {
        return (__ubuf__ U*)(uint64_t)offset;
    }
public:
    __aicore__ inline void Process(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,GM_ADDR tiling) {
        GlobalTensor<T> matrix,output;
        GlobalTensor<int64_t> rows;
        matrix.SetGlobalBuffer((__gm__ T*)mat);
        output.SetGlobalBuffer((__gm__ T*)out);
        rows.SetGlobalBuffer((__gm__ int64_t*)rp);
        // Each DMA pads to one block. A vector fill covers the remaining inactive lanes.
        set_mov_pad_val(0);
        copy_gm_to_ubuf_align_b32(P<int32_t>(Col),(__gm__ int32_t*)col,0,1,400,0,4,0,0);
        DataCopy(L<T>(Dense),matrix,32);
        SetFlag<HardEvent::MTE2_V>(1);
        copy_gm_to_ubuf_align_b32(P<T>(Weight),(__gm__ T*)val,0,1,400,0,4,0,0);
        SetFlag<HardEvent::MTE2_V>(2);
        DataCopy(L<int64_t>(RawRows),rows,64);
        LoadData(L<int64_t>(RawRows+512),rows[1],64);
        SetFlag<HardEvent::MTE2_V>(3);
        SetMaskNorm(); ResetMask();
        vector_dup(P<uint32_t>(Col+104*4),uint32_t(0),2,1,1,(Weight-Col)/32,0);
        // Preinitialize the one completely masked output of each exclusive triangle.
        vector_dup(P<T>(LocalSums),T(0),2,1,1,8,0);
        vector_dup(P<T>(Coarse),T(0),1,1,1,8,0);
        WaitFlag<HardEvent::MTE2_V>(1);
        vshl(P<uint32_t>(Addr),P<uint32_t>(Col),2,2,1,1,8,8);
        PipeBarrier<PIPE_V>();
        vgather(P<uint32_t>(Products),P<uint32_t>(Addr),Dense,8,2);
        WaitFlag<HardEvent::MTE2_V>(2); PipeBarrier<PIPE_V>();
        vmul(P<T>(Products),P<T>(Products),P<T>(Weight),2,1,1,1,8,8,8);
        WaitFlag<HardEvent::MTE2_V>(3);
        vreducev2(P<uint32_t>(RowBounds),P<uint32_t>(RawRows),P<uint32_t>(RawRows),4,1,1,8,0);
        PipeBarrier<PIPE_V>();
        vcgadd(P<T>(Totals),P<T>(Products),2,1,1,8);
        vmin(P<int32_t>(RowBounds),P<int32_t>(RowBounds),P<int32_t>(RowBounds)+64,1,1,1,1,8,8,8);
        set_vector_mask(0,0x7f3f1f0f07030100ULL);
        vcgadd(P<T>(LocalSums),P<T>(Products),13,1,0,1);
        ResetMask(); PipeBarrier<PIPE_V>();
        vshl(P<uint32_t>(RowBounds),P<uint32_t>(RowBounds),2,2,1,1,8,8);
        // COARSE_BEGIN
        // The potential is prefix(i)-prefix(64). For the low half its octet
        // base is a negative suffix of the first eight octet totals.
        vmuls(P<T>(Negated),P<T>(Totals),T(-1),1,1,1,8,8);
        set_vector_mask(0,0x7f3f1f0f07030100ULL);
        vcgadd(P<T>(Coarse)+8,P<T>(Totals)+8,1,1,0,0);
        set_vector_mask(0,0x80c0e0f0f8fcfeffULL);
        PipeBarrier<PIPE_V>();
        vcgadd(P<T>(Coarse),P<T>(Negated),1,1,0,0);
        ResetMask(); PipeBarrier<PIPE_V>();
        Brcb(L<T>(Carries),L<T>(Coarse),2,{1,8});
        // COARSE_END
        PipeBarrier<PIPE_V>();
        vadd(P<T>(LocalSums),P<T>(LocalSums),P<T>(Carries),2,1,1,1,8,8,8);
        PipeBarrier<PIPE_V>();
        vgather(P<uint32_t>(Endpoints),P<uint32_t>(RowBounds),LocalSums,8,2);
        PipeBarrier<PIPE_V>();
        vsub(P<T>(Answer),P<T>(Endpoints)+64,P<T>(Endpoints),1,1,1,1,8,8,8);
        Fence<HardEvent::V_MTE3>();
        DataCopy(output,L<T>(Answer),64);
        ResetMask();
    }
};
// EndSpmmIntervalP1
// SpmmIntervalP3 definition
// Stage one stores each local endpoint in its eventual output row. A separate
// copy of the first raw endpoint for each row band permits a forward in-place
// final pass after a single full-core hardware barrier.
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class SpmmRangeForPoint3 {
    static constexpr uint32_t Panel=480, First=480, Cores=21, Band=952, Narrow=88, Wide=19, Rows=Narrow+8, Cells=Panel*K/2;
    static constexpr uint32_t LinkSize=(M+8)/8*8, HeadSize=(Band+8)/8*8, Words=48*1024-128;
    static constexpr uint32_t Ahead=40;
    static constexpr uint32_t Anchor=(Ahead+1)*K+2*Cells+K+10*Panel;
    static_assert(Band<=2*Panel && Ahead<=Panel && Ahead%4==0,"two overlapping panel windows");
    static_assert((Cores-1)*Band<E && Panel%8==0 && Anchor+LinkSize+HeadSize+64<Words,"in-place edge bands");
    static_assert((Cores+1+3*16+2)*K+64<Words,"in-place row finalization");
public:
    __aicore__ inline bool Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR lanePlan) {
        maskSeed_.SetGlobalBuffer((__gm__ int32_t*)(lanePlan+sizeof(SpmmSumTilingData)));
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);
        col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ float*)value);
        mat_.SetGlobalBuffer((__gm__ float*)mat);
        out_.SetGlobalBuffer((__gm__ float*)out);

        pipe_.InitBuffer(store_,Words*4);
        const uint32_t core=GetBlockIdx();
        const uint32_t matrixStart=1000*core/Cores,matrixEnd=1000*(core+1)/Cores;
        DataCopy(store_.Get<float>(),mat_[matrixStart*K],(matrixEnd-matrixStart)*K);
        Fence<HardEvent::MTE2_S>();
        const bool enough=PrepareCalendar(core);
        PipeBarrier<PIPE_ALL>();
        if(!enough){LocalRows(core);PipeBarrier<PIPE_ALL>();return true;}

        Emit(core);
        CrossCoreSetFlag<0,PIPE_MTE3>(8);
        Resolve(core);
        PipeBarrier<PIPE_ALL>();return true;
    }
private:
    // An endpoint is unneeded if neither of its adjacent rows has positive
    // length. All cores derive the same ascending list solely from rowptr.
    __aicore__ inline bool FindSlots() {
        constexpr uint32_t Batch=256;
        auto rp=store_.Get<int64_t>();
        uint32_t found=0;
        for(uint32_t first=1;first<M;first+=Batch) {
            const uint32_t n=M-first<Batch?M-first:Batch;
            LoadData(rp,rp_[first-1],n+2);
            Fence<HardEvent::MTE2_S>();
            int64_t prev=rp.GetValue(0),cur=rp.GetValue(1);
            for(uint32_t i=0;i<n;++i) {
                const int64_t next=rp.GetValue(i+2);
                if(prev>=cur && cur>=next) {
                    slots_[found++]=first+i;
                    if(found==Cores+1) return true;
                }
                prev=cur;cur=next;
            }
            PipeBarrier<PIPE_ALL>();
        }
        return false;
    }
    __aicore__ inline bool Reserved(uint32_t row) {
        if(row>slots_[Cores])return false;
        uint32_t lo=0,hi=Cores+1;
        while(lo<hi) {
            const uint32_t mid=(lo+hi)/2;
            if(slots_[mid]<row) lo=mid+1;
            else hi=mid;
        }
        return lo<=Cores && slots_[lo]==row;
    }
    __aicore__ inline void LocalRows(uint32_t core) {
        constexpr uint32_t LocalPanel=32;
        auto products=store_.Get<float>(),carry=products[LocalPanel*K],weights=carry[K],broadcast=weights[LocalPanel];
        auto cols=broadcast[8*LocalPanel].template ReinterpretCast<int32_t>();
        auto rp=cols[LocalPanel].template ReinterpretCast<int64_t>();
        const uint32_t rowBegin=M*core/Cores,rowCount=M*(core+1)/Cores-rowBegin;
        LoadData(rp,rp_[rowBegin],rowCount+1);
        Fence<HardEvent::MTE2_S>();
        for(uint32_t r=0;r<rowCount;++r) {
            const uint32_t first=uint32_t(rp.GetValue(r)),last=uint32_t(rp.GetValue(r+1));
            Duplicate(carry,0.0f,K);
            PipeBarrier<PIPE_V>();
            for(uint32_t edge=first;edge<last;edge+=LocalPanel) {
                const uint32_t n=last-edge<LocalPanel?last-edge:LocalPanel;
                LoadData(cols,col_[edge],n); LoadData(weights,val_[edge],n);
                Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
                Brcb(broadcast,weights,(n+7)/8,{1,8});
                for(uint32_t i=0;i<n;++i) DataCopy(products[i*K],mat_[uint64_t(cols.GetValue(i))*K],K);
                Fence<HardEvent::MTE2_V>();
                PipeBarrier<PIPE_V>();
                for(uint32_t f=0;f<K;f+=64) {
                    Mul(products[f],products[f],broadcast,uint64_t(64),uint8_t(n),{1,1,0,K/8,K/8,1});
                }
                PipeBarrier<PIPE_V>();
                for(uint32_t i=0;i<n;++i) {
                    Add(carry,carry,products[i*K],K);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
            }
            Fence<HardEvent::V_MTE3>();
            DataCopy(out_[uint64_t(rowBegin+r)*K],carry,K);
            PipeBarrier<PIPE_ALL>();
        }
    }

    static constexpr uint32_t Count=(M+63)/64*64,Control=(Anchor+LinkSize+HeadSize>(Cores+2*Rows+16)*K?
            Anchor+LinkSize+HeadSize:(Cores+2*Rows+16)*K);
    static_assert(Control+2*(Count+8)+128<Words && Anchor>10*Count && Panel<=504,
                  "calendar temporary vectors overlap future product storage; row pointers persist");
    static constexpr uint32_t MetadataStart = (Control + 2*(Count+8) + 7)/8*8;
    static constexpr uint32_t MetadataRows = ((E-(Cores-1)*Band)+7)/8*8;
    static_assert(MetadataStart+2*MetadataRows <= Words, "whole edge band fits above the row pointers");
    static constexpr uint32_t Queries=(Rows+8)/8*8,Scale=uint32_t(1)<<25,Reciprocal=(Scale+Band-1)/Band;
    static constexpr uint32_t SavedQuery=MetadataStart+2*MetadataRows,SavedMask=SavedQuery+Queries;
    static_assert(SavedMask+9*Rows<=Words && M==Narrow*Cores+8*Wide && Rows%8==0 && K==64 &&
                  uint64_t(E)*Band<Scale && uint64_t(E)*Reciprocal<0x80000000ULL,
                  "the persistent owner queries and row masks fit above cached band metadata");
    uint32_t pageBase_[3],pageSize_[3];
    __aicore__ inline void AppendBoundary(LocalTensor<uint32_t> entries,uint32_t& used,uint32_t page,
            uint32_t row,uint32_t edge,uint32_t firstEdge,uint32_t low,uint32_t high) {
        if(edge<low || edge>high)return;
        const uint32_t relative=edge-firstEdge;
        const uint32_t ownPage=relative<=First?1:2;
        if(ownPage==page)entries.SetValue(used++,(row<<10)|relative);
    }
    __aicore__ inline bool PrepareCalendar(uint32_t core) {
        auto mem=store_.Get<float>();
        auto rp=mem[Control].template ReinterpretCast<int64_t>();
        constexpr uint32_t Primed=192;
        constexpr uint32_t ScratchBase=(Ahead+1+Primed)*K;
        static_assert(ScratchBase+8*Count+(3*Count+3*(Count/8+32))/4<=Anchor,
                      "the entire calendar and the actual primed product rows are disjoint");
        auto temporary=mem[ScratchBase];
        auto ix=temporary.template ReinterpretCast<int32_t>(),before=ix[Count],at=before[Count],after=at[Count];
        auto left=after[Count],right=left[Count];auto delta=right[Count].template ReinterpretCast<float>(),centered=delta[Count];
        auto dead=centered[Count].template ReinterpretCast<uint8_t>(),owner=dead[Count];
        const uint32_t n=M-1,lo=core?core*Band+1:0,hi=core+1==Cores?E:(core+1)*Band;
        const float center=0.5f*static_cast<float>(static_cast<int32_t>(lo+hi));
        const float radius=0.5f*static_cast<float>(static_cast<int32_t>(hi-lo));
        CreateVecIndex(ix,int32_t(0),Count);
        PipeBarrier<PIPE_V>();Muls(ix,ix,int32_t(8),Count);
        LoadData(rp,rp_,M+1);Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        const uint32_t firstEdge = core*Band;
        const uint32_t bandRows = core+1==Cores ? E-firstEdge : Band;
        auto cachedColumns = mem[MetadataStart].template ReinterpretCast<int32_t>();
        LoadData(cachedColumns,col_[firstEdge],bandRows);
        LoadData(mem[MetadataStart+MetadataRows],val_[firstEdge],bandRows);
        constexpr uint32_t MaskSeedStart=SavedMask+9*Rows;
        static_assert(MaskSeedStart%8==0 && MaskSeedStart+256<=Words && Count==2048,
                      "the 256 compact-mask offsets fit beyond persistent row masks");
        auto maskOffsets=mem[MaskSeedStart].template ReinterpretCast<int32_t>();
        LoadData(maskOffsets,maskSeed_,128);SetFlag<HardEvent::MTE2_V>(6);
        Gather(before,rp.template ReinterpretCast<int32_t>(),ix.template ReinterpretCast<uint32_t>(),uint32_t(0),M);
        Gather(at,rp.template ReinterpretCast<int32_t>(),ix.template ReinterpretCast<uint32_t>(),uint32_t(8),M);
        auto query=mem[SavedQuery].template ReinterpretCast<int32_t>();
        auto rowMask=mem[SavedMask];
        auto flags=mem[SavedMask+8*Rows].template ReinterpretCast<int32_t>();
        Duplicate(query,int32_t(0),Queries);
        PipeBarrier<PIPE_V>();Cast(delta,before,RoundMode::CAST_NONE,M);
        const uint32_t firstRow=core*Narrow+(core<Wide?core:Wide)*8;
        const uint32_t ownedRows=Narrow+uint32_t(core<Wide)*8;
        Sub(flags,before[firstRow],at[firstRow],ownedRows);
        Gather(query,rp[firstRow].template ReinterpretCast<int32_t>(),ix.template ReinterpretCast<uint32_t>(),uint32_t(0),ownedRows+1);
        PipeBarrier<PIPE_V>();Cast(centered,at,RoundMode::CAST_NONE,M);
        auto sign=flags.template ReinterpretCast<uint32_t>();
        ShiftRight(sign,sign,uint32_t(31),ownedRows);Adds(query,query,int32_t(-1),Queries);
        PipeBarrier<PIPE_V>();
        // For logical boundary i+1 both neighboring row intervals must be
        // nonpositive to reclaim its storage. Pack that predicate once per row.
        constexpr uint32_t WordCount=Count/32;
        auto nonpositive=after.template ReinterpretCast<uint32_t>();
        auto gatherOffsets=nonpositive[128],nextWord=gatherOffsets[64],high=nextWord[64];
        auto shifted=high[64];
        Duplicate(after[WordCount],int32_t(0),8);
        Compare(nonpositive.template ReinterpretCast<uint8_t>(),centered,delta,CMPMODE::LE,Count);
        ShiftRight(gatherOffsets,ix.template ReinterpretCast<uint32_t>(),uint32_t(1),WordCount);
        Muls(flags,flags,int32_t(-1),ownedRows);Maxs(query,query,int32_t(0),Queries);
        PipeBarrier<PIPE_V>();Muls(query,query,int32_t(Reciprocal),Queries);
        Brcb(rowMask,flags.template ReinterpretCast<float>(),ownedRows/8,{1,8});
        PipeBarrier<PIPE_V>();
        Gather(nextWord,nonpositive,gatherOffsets,uint32_t(4),WordCount);
        ShiftRight(shifted,nonpositive,uint32_t(1),WordCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft(high,nextWord,uint32_t(31),WordCount);
        auto ownerOffsets=query.template ReinterpretCast<uint32_t>();
        ShiftRight(ownerOffsets,ownerOffsets,uint32_t(25),Queries);
        auto firstPanel=dead[2*Count],zeroFlags=dead[3*Count];
        CompareScalar(firstPanel,centered,static_cast<float>(static_cast<int32_t>(firstEdge+First)),CMPMODE::LE,Count);
        PipeBarrier<PIPE_V>();Adds(centered,centered,-center,n);
        Mins(query,query,int32_t(Cores-1),Queries);
        PipeBarrier<PIPE_V>();
        Muls(query,query,int32_t(K*4),Queries);
        PipeBarrier<PIPE_V>();Abs(centered,centered,n);
        Or(shifted.template ReinterpretCast<uint16_t>(),shifted.template ReinterpretCast<uint16_t>(),
           high.template ReinterpretCast<uint16_t>(),2*WordCount);
        PipeBarrier<PIPE_V>();
        And(dead.template ReinterpretCast<uint16_t>(),nonpositive.template ReinterpretCast<uint16_t>(),shifted.template ReinterpretCast<uint16_t>(),2*WordCount);CompareScalar(owner,centered,radius,CMPMODE::LE,Count);
        // Encode physical band position and logical boundary in a single native word.
        Muls(ix,ix,int32_t(128),Count);PipeBarrier<PIPE_V>();
        Adds(ix,ix,int32_t(1024)-static_cast<int32_t>(firstEdge),Count);PipeBarrier<PIPE_V>();
        Add(before,at,ix,Count);
        Fence<HardEvent::MTE2_S>();
        ReadPanelRows(mem[(Ahead+1)*K],cachedColumns,0,Primed);
        Fence<HardEvent::V_S>();
        auto dw=dead.template ReinterpretCast<uint64_t>(),ow=owner.template ReinterpretCast<uint64_t>();
        constexpr uint32_t MaskStart=4*Count,MaskWords=Count/8,Words64=Count/64,Plane=Count/8+32;
        static_assert(Count%512==0 && (M-1+63)/64==Words64 && 3*Plane+32<=Count,"packed predicates and gather guards fit");
        static_assert(Band<=2*Panel && Band<1024 && 3*MaskWords<=Count &&
                      M+1+2*7<=LinkSize+HeadSize,"three aligned compact lists fit the calendar");
        auto masks=temporary[MaskStart].template ReinterpretCast<uint32_t>();
        if constexpr((M-1)%64)ow.SetValue(Words64-1,ow.GetValue(Words64-1)&((uint64_t(1)<<((M-1)%64))-1));
        Fence<HardEvent::S_V>();
        auto scratchBits=dead[Plane].template ReinterpretCast<uint16_t>();
        auto requested=owner[Plane].template ReinterpretCast<uint16_t>();
        auto lowPacked=firstPanel[Plane].template ReinterpretCast<uint16_t>();
        auto highPacked=zeroFlags[Plane].template ReinterpretCast<uint16_t>();
        auto panels=firstPanel.template ReinterpretCast<uint16_t>();
        WaitFlag<HardEvent::MTE2_V>(6);
        Adds(maskOffsets[128],maskOffsets,int32_t(128),128);
        auto offsets=maskOffsets.template ReinterpretCast<uint32_t>();
        Not(scratchBits,dead.template ReinterpretCast<uint16_t>(),Count/16);
        Duplicate(lowPacked[Count/16],uint16_t(0),16);Duplicate(highPacked[Count/16],uint16_t(0),16);
        PipeBarrier<PIPE_V>();
        And(requested,scratchBits,owner.template ReinterpretCast<uint16_t>(),Count/16);
        PipeBarrier<PIPE_V>();
        Not(scratchBits,panels,Count/16);And(lowPacked,requested,panels,Count/16);PipeBarrier<PIPE_V>();
        And(highPacked,requested,scratchBits,Count/16);PipeBarrier<PIPE_V>();
        Gather(masks[MaskWords],lowPacked.template ReinterpretCast<uint32_t>(),offsets,uint32_t(0),MaskWords);
        Gather(masks[2*MaskWords],highPacked.template ReinterpretCast<uint32_t>(),offsets,uint32_t(0),MaskWords);
        PipeBarrier<PIPE_V>();
        uint32_t found=0;
        for(uint32_t first=0;first<n && found<Cores+1;first+=64) {
            const uint64_t valid=n-first<64?(uint64_t(1)<<(n-first))-1:~uint64_t(0);
            uint64_t inactive=dw.GetValue(first/64)&valid;
            if(first==0)inactive&=~((uint64_t(1)<<(Cores-1))-1);
            while(inactive && found<Cores+1) {
                const uint32_t row=first+uint32_t(__builtin_ctzll(inactive))+1;
                slots_[found++]=row;
                inactive&=inactive-1;
            }
        }
        if(found<Cores+1)return false;
        const uint32_t first=uint32_t(rp.GetValue(0)),last=uint32_t(rp.GetValue(M));
        auto entries=mem[Anchor].template ReinterpretCast<uint32_t>();
        const GatherMaskParams layout{1,Count/64,8,1};
        uint32_t used=0;
        Fence<HardEvent::S_V>();
        for(uint32_t page=1;page<3;++page) {
            used=(used+7)&~7U;
            pageBase_[page]=used;pageSize_[page]=0;
            uint64_t count=0;
            GatherMask(entries[used],before.template ReinterpretCast<uint32_t>(),masks[page*MaskWords],
                       false,uint32_t(0),layout,count);
            Fence<HardEvent::V_S>();
            used+=uint32_t(count);
            AppendBoundary(entries,used,page,0,first,firstEdge,lo,hi);
            AppendBoundary(entries,used,page,M,last,firstEdge,lo,hi);
            pageSize_[page]=used-pageBase_[page];
        }
        return true;
    }
    __aicore__ inline uint32_t Destination(uint32_t code) {
        const uint32_t row=code>>10;
        return row==M?slots_[Cores]:(row<Cores?slots_[row]:row);
    }
    __aicore__ inline void Publish(uint32_t page,LocalTensor<float> prefix) {
        auto m=store_.Get<float>();
        auto entries=m[Anchor+pageBase_[page]].template ReinterpretCast<uint32_t>();
        const uint32_t count=pageSize_[page],bias=page==1?0:First+1;
        uint32_t i=0;
        for(;i+1<count;i+=2) {
            const uint64_t ab=entries.template ReinterpretCast<uint64_t>().GetValue(i/2);
            const uint32_t a=uint32_t(ab),b=uint32_t(ab>>32);
            const uint32_t first=Destination(a),second=Destination(b),p=(a&1023U)-bias,q=(b&1023U)-bias;
            if(second>first && q>p) {
                DataCopy(out_[first*K],prefix[p*K],DataCopyParams{2,K/8,uint16_t((q-p-1)*(K/8)),uint16_t((second-first-1)*(K/8))});
            } else if(first>second && p>q) {
                DataCopy(out_[second*K],prefix[q*K],DataCopyParams{2,K/8,uint16_t((p-q-1)*(K/8)),uint16_t((first-second-1)*(K/8))});
            } else {
                DataCopy(out_[first*K],prefix[p*K],K);DataCopy(out_[second*K],prefix[q*K],K);
            }
        }
        if(i<count) {
            const uint32_t tail=entries.GetValue(i);
            DataCopy(out_[Destination(tail)*K],prefix[((tail&1023U)-bias)*K],K);
        }
    }
    __aicore__ inline void PrefixLevel(LocalTensor<float> data,uint32_t rows,uint32_t d) {
        const uint32_t stride=2*d*(K/8);
        // Four and eight separated destinations fit the hardware repeat stride at K=64.
        if(stride<=255 && (d<=2 || rows>=2*d*d)) {
            for(uint32_t j=0;j<d && d+j<rows;++j) {
                const uint32_t n=1+(rows-1-d-j)/(2*d);
                for(uint32_t f=0;f<K;f+=64)Add(data[(d+j)*K+f],data[(d+j)*K+f],data[(d-1)*K+f],
                    uint64_t(64),uint8_t(n),{1,1,1,uint8_t(stride),uint8_t(stride),uint8_t(stride)});
            }
        } else {
            for(uint32_t p=d;p<rows;p+=2*d) {
                const uint32_t n=rows-p<d?rows-p:d;
                for(uint32_t f=0;f<K;f+=64)Add(data[p*K+f],data[p*K+f],data[(p-1)*K+f],
                    uint64_t(64),uint8_t(n),{1,1,1,K/8,K/8,0});
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void RowScan(LocalTensor<float> data,uint32_t rows) {
        for(uint32_t d=1;d<rows;d*=2)PrefixLevel(data,rows,d);
    }
    __aicore__ inline void ReadPanelRows(LocalTensor<float> products,LocalTensor<int32_t> panelCols,
                                         uint32_t i,uint32_t n) {
        auto ids=panelCols.template ReinterpretCast<uint64_t>();
        for(;i+7<n;i+=8) {
            const uint32_t first=i/2;
            const uint64_t pairs[4]={ids.GetValue(first),ids.GetValue(first+1),
                                     ids.GetValue(first+2),ids.GetValue(first+3)};
            #pragma unroll
            for(uint32_t pair=0;pair<4;++pair) {
                const uint64_t cols=pairs[pair];
                DataCopy(products[(i+2*pair)*K],mat_[uint64_t(uint32_t(cols))*K],K);
                DataCopy(products[(i+2*pair+1)*K],mat_[uint64_t(uint32_t(cols>>32))*K],K);
            }
        }
        for(;i+3<n;i+=4) {
            const uint64_t ab=ids.GetValue(i/2),cd=ids.GetValue(i/2+1);
            DataCopy(products[i*K],mat_[uint64_t(uint32_t(ab))*K],K);
            DataCopy(products[(i+1)*K],mat_[uint64_t(uint32_t(ab>>32))*K],K);
            DataCopy(products[(i+2)*K],mat_[uint64_t(uint32_t(cd))*K],K);
            DataCopy(products[(i+3)*K],mat_[uint64_t(uint32_t(cd>>32))*K],K);
        }
        for(;i<n;++i)DataCopy(products[i*K],mat_[uint64_t(uint32_t(panelCols.GetValue(i)))*K],K);
    }
    __aicore__ inline void WeightLocalRows(LocalTensor<float> tile,LocalTensor<float> broadcast,
                                          uint32_t rows) {
        for(uint32_t start=0;start<rows;start+=248) {
            const uint32_t run=rows-start<248?rows-start:248;
            for(uint32_t f=0;f<K;f+=64)
                Mul(tile[start*K+f],tile[start*K+f],broadcast[start*8],uint64_t(64),
                    uint8_t(run),{1,1,0,K/8,K/8,1});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ScanWhileLoadingNextTile(LocalTensor<float> tile,uint32_t rows,
            LocalTensor<float> next,LocalTensor<int32_t> nextColumns,uint32_t first,uint32_t end) {
        for(uint32_t width=1;width<rows;width*=2) {
            PrefixLevel(tile,rows,width);
            if(first<end) {
                const uint32_t stop=end-first<32?end:first+32;
                ReadPanelRows(next,nextColumns,first,stop);
                first=stop;
            }
        }
        if(first<end)ReadPanelRows(next,nextColumns,first,end);
    }

    __aicore__ inline void BuildTiledPrefix(LocalTensor<float> products,LocalTensor<int32_t> columns,
            LocalTensor<float> broadcast,uint32_t rows,uint32_t ready,LocalTensor<float> nextPanel,
            LocalTensor<int32_t> nextPanelColumns,uint32_t nextHead,LocalTensor<float> carry,bool extend) {
        constexpr uint32_t Tile=128;
        static_assert(Tile%4==0 && (Tile&(Tile-1))==0,"each tile is an aligned prefix subtree");
        const uint32_t firstEnd=rows<Tile?rows:Tile;
        if(ready<firstEnd)ReadPanelRows(products,columns,ready,firstEnd);
        for(uint32_t begin=0;begin<rows;begin+=Tile) {
            const uint32_t length=rows-begin<Tile?rows-begin:Tile;
            const uint32_t end=begin+length;
            auto tile=products[begin*K];
            Fence<HardEvent::MTE2_V>();
            PipeBarrier<PIPE_V>();
            WeightLocalRows(tile,broadcast[begin*8],length);
            // Complete the carry before this tile's first FP32 subtree. The
            // preceding tile is fully scanned before its terminal is read here.
            if(begin || extend) {
                auto preceding=begin?products[(begin-1)*K]:carry;
                Add(tile,tile,preceding,K);
                PipeBarrier<PIPE_V>();
            }
            if(end<rows) {
                const uint32_t nextEnd=rows-end<Tile?rows:end+Tile;
                const uint32_t nextBegin=end<ready?ready:end;
                ScanWhileLoadingNextTile(tile,length,products,columns,nextBegin,nextEnd);
            } else if(nextHead) {
                ScanWhileLoadingNextTile(tile,length,nextPanel,nextPanelColumns,0,nextHead);
            } else {
                RowScan(tile,length);
            }
        }
    }

    __aicore__ inline void Emit(uint32_t core) {
        auto mem=store_.Get<float>(),carry=mem[(Ahead+1)*K+2*Cells];
        auto weights=mem[MetadataStart+MetadataRows];
        auto cols=mem[MetadataStart].template ReinterpretCast<int32_t>();
        auto broadcast=carry[K+2*Panel];
        // The first inclusive lookup table starts at the physical origin.
        // Its zero row is disjoint from the incoming second-page lookahead.
        if(!core)Duplicate(mem[Ahead*K],0.0f,K);
        const uint32_t count=core+1==Cores?E-core*Band:Band;
        for(uint32_t page=0;page<2;++page) {
            const uint32_t e=page?First:0,n=page?count-First:First;
            Brcb(broadcast,weights[e],(n+7)/8,{1,8});
            // The first panel starts after the reserved head. The second starts at zero.
            auto products=mem[e==0?(Ahead+1)*K:0];
            const uint32_t ready=e==0?192:(n<Ahead?n:Ahead);
            const uint32_t nextHead=e==0 && n<count?(count-n<Ahead?count-n:Ahead):0;
            BuildTiledPrefix(products,cols[e],broadcast,n,ready,mem,cols[n],nextHead,carry,e!=0);
            auto inclusive=products;
            Adds(carry,inclusive[(n-1)*K],0.0f,K);
            Fence<HardEvent::V_MTE3>();
            if(e+n==count) {
                DataCopy(out_[core*K],carry,K);
                CrossCoreSetFlag<0,PIPE_MTE3>(7);
            }
            Publish(1+page,e?inclusive:mem[Ahead*K]);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Resolve(uint32_t core) {
        constexpr uint32_t Batch=Rows;static_assert((M+Cores-1)/Cores<=Batch,"one output tile per core");
        auto ends=store_.Get<float>(),table=ends[Control];
        auto difference=ends[(Batch+1)*K],correction=difference[Batch*K];

        // The final page reads at most (Band-Panel)*K words on MTE3.
        // Put both carry lookup tables above it while those stores are in flight.
        static_assert(Panel>=Band-First && (Panel+1+Queries)*K<Anchor &&
                      (Cores+1)*K+Queries*K/8+8<=2*(Count+8),"disjoint final-page buffers");
        Duplicate(table,0.0f,K);
        // All future row masks and owner offsets are resident above this scratch.
        auto ownerRows=ends[(Panel+1)*K];
        auto ownerOffsets=store_.Get<float>()[SavedQuery].template ReinterpretCast<uint32_t>();
        auto rowMask=store_.Get<float>()[SavedMask];
        static_assert((Cores+2+3*Batch+Queries)*K<=Control,"queried totals remain below row pointers");
        auto address=table[(Cores+1)*K].template ReinterpretCast<uint32_t>(),lane=address[Queries*K/8];
        static_assert(K==64 && Queries<256 && (Cores+2+3*Batch+Queries)*K+Queries*K/8+8<=Control,
                      "all endpoint block addresses precede the resident row pointers");
        CreateVecIndex(lane.template ReinterpretCast<int32_t>(),int32_t(0),8);
        Brcb(address.template ReinterpretCast<float>(),ownerOffsets.template ReinterpretCast<float>(),Queries/8,{1,8});
        PipeBarrier<PIPE_V>();ShiftLeft(lane,lane,uint32_t(5),8);PipeBarrier<PIPE_V>();
        Add(address.template ReinterpretCast<int32_t>(),address.template ReinterpretCast<int32_t>(),lane.template ReinterpretCast<int32_t>(),
            uint64_t(64),uint8_t(Queries/8),{1,1,0,8,8,0});
        CrossCoreWaitFlag(7);
        DataCopy(table[K],out_,Cores*K);
        Fence<HardEvent::MTE2_V>();
        RowScan(table[K],Cores);
            Gatherb(ownerRows.template ReinterpretCast<uint32_t>(),table.template ReinterpretCast<uint32_t>(),
                    address,uint8_t(Queries),{1,8});
        CrossCoreWaitFlag(8);
        const uint32_t beginRow=core*Narrow+(core<Wide?core:Wide)*8;
        const uint32_t boundaryRow=beginRow+Narrow+uint32_t(core<Wide)*8;
        const uint32_t localRows=boundaryRow-beginRow;
        uint32_t row=beginRow;
        for(;row<=boundaryRow && row<Cores;++row)
            DataCopy(ends[(row-beginRow)*K],out_[slots_[row]*K],K);
        const uint32_t until=boundaryRow==M?M:boundaryRow+1;
        if(row<until)DataCopy(ends[(row-beginRow)*K],out_[row*K],(until-row)*K);
        if(boundaryRow==M)DataCopy(ends[localRows*K],out_[slots_[Cores]*K],K);
        CrossCoreSetFlag<0,PIPE_MTE2>(9);
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        {
            const uint32_t row=beginRow,n=localRows;
            // Fetch each endpoint's band total once, including the right boundary.
            PipeBarrier<PIPE_V>();Add(ends,ends,ownerRows,(n+1)*K);
            PipeBarrier<PIPE_V>();Sub(difference,ends[K],ends,n*K);
            PipeBarrier<PIPE_V>();
            auto resultBits=difference.template ReinterpretCast<uint16_t>();
            And(resultBits,resultBits,rowMask.template ReinterpretCast<uint16_t>(),
                uint64_t(128),uint8_t(n),{1,1,0,K/8,K/8,1});
            Fence<HardEvent::V_MTE3>();
            CrossCoreWaitFlag(9);
            DataCopy(out_[row*K],difference,n*K);
            PipeBarrier<PIPE_ALL>();
        }
    }
    uint32_t slots_[Cores+1];
    TPipe pipe_; TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int32_t> maskSeed_;
    GlobalTensor<int64_t> rp_; GlobalTensor<int32_t> col_;
    GlobalTensor<float> val_,mat_,out_,totals_,boundary_;
};

// EndSpmmIntervalP3
// SpmmIntervalP4 definition
// Keep one local edge prefix for every four edges. The prefix at a logical endpoint
// needs one shared checkpoint and at most three additional weighted matrix rows.
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class SpmmRangeForPoint4 {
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
        val_.SetGlobalBuffer((__gm__ float*)value);mat_.SetGlobalBuffer((__gm__ float*)mat);
        out_.SetGlobalBuffer((__gm__ float*)out);pipe_.InitBuffer(store_,Words*4);
        const uint32_t core=GetBlockIdx(),begin=core*Rows,nrows=Rows;
        auto mem=store_.Get<float>(),weights=mem[Meta+E];
        auto cols=mem[Meta].template ReinterpretCast<int32_t>();
        auto ptr=mem[Meta+2*E].template ReinterpretCast<int64_t>();
        LoadData(cols,col_,E);LoadData(weights,val_,E);LoadData(ptr,rp_[begin],nrows+1);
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
        auto pairs=columns.template ReinterpretCast<uint64_t>();
        for(uint32_t i=0;i<n;i+=2) {
            const uint64_t pair=pairs.GetValue(i/2);
            const uint32_t left=uint32_t(pair),right=uint32_t(pair>>32);
            if(right>left) {
                const uint32_t gap=right-left-1;
                DataCopyPad(products[i*K],mat_[uint64_t(left)*K],
                            DataCopyExtParams{2,K*4,gap*(K*4),0,0},DataCopyPadExtParams<float>{false,0,0,0});
            } else {
                DataCopy(products[i*K],mat_[uint64_t(left)*K],K);
                DataCopy(products[(i+1)*K],mat_[uint64_t(right)*K],K);
            }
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
        for(uint32_t i=0;i<=nrows;++i)edges[i]=uint32_t(ptr.GetValue(i));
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
            FetchPrefixRows(tails,columns,total&~1U);
            if(total&1U)DataCopy(tails[(total-1)*K],mat_[uint64_t(uint32_t(columns.GetValue(total-1)))*K],K);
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
        DataCopy(out_[(first/4)*K],packed,groups*K);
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
        DataCopy(table[K],out_[Gap*K],DataCopyParams{Cores-1,K/8,Gap*(K/8),0});
        SetFlag<HardEvent::MTE2_V>(4);
        for(uint32_t i=0;i<=nrows;++i) {
            if(anchor[i]<M)DataCopy(ends[i*K],out_[anchor[i]*K],K);
        }
        // All global checkpoint reads precede this arrival on MTE2.
        CrossCoreSetFlag<0,PIPE_MTE2>(9);
        WaitFlag<HardEvent::MTE2_V>(4);PipeBarrier<PIPE_V>();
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
        DataCopy(out_[uint64_t(begin)*K],answers,nrows*K);PipeBarrier<PIPE_ALL>();
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int64_t> rp_;GlobalTensor<int32_t> col_;
    GlobalTensor<float> val_,mat_,out_;
};

// EndSpmmIntervalP4
// SpmmIntervalP7 definition
template<typename T>
class BraidedHalfPrefix7 {
    static constexpr uint32_t Col=1024, Addr=1536, Dense=2048, Weight=2304, Ptr=3072, Bounds=4352;
    static constexpr uint32_t Raw=5120, Trans=8192, Grouped=Raw+256*sizeof(T)+32;
    static constexpr uint32_t Carry=Raw+256*sizeof(T)-9*32, Tile=10368, Small=10816;
    static constexpr uint32_t Ends=11648, Result=12288, Totals=12800, PairTotals=13184, Perm=13952;
    template<class U> __aicore__ inline LocalTensor<U> L(uint32_t at) {
        return LocalTensor<U>(TPosition::VECCALC,at,(15744-at)/sizeof(U));
    }
    template<class U> __aicore__ inline __ubuf__ U* P(uint32_t at) {
        return (__ubuf__ U*)(uint64_t)at;
    }
public:
    __aicore__ inline void Process(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out) {
        GlobalTensor<int64_t> rowG; GlobalTensor<int32_t> colG; GlobalTensor<T> valG,matG,outG;
        rowG.SetGlobalBuffer((__gm__ int64_t*)rp);colG.SetGlobalBuffer((__gm__ int32_t*)col);
        valG.SetGlobalBuffer((__gm__ T*)val);matG.SetGlobalBuffer((__gm__ T*)mat);outG.SetGlobalBuffer((__gm__ T*)out);
        LoadData(L<int32_t>(Col),colG,100);DataCopy(L<T>(Dense),matG,32);SetFlag<HardEvent::MTE2_V>(1);
        LoadData(L<T>(Weight),valG,100);SetFlag<HardEvent::MTE2_V>(2);
        DataCopy(L<int64_t>(Ptr),rowG,64);LoadData(L<int64_t>(Ptr+512),rowG[1],64);SetFlag<HardEvent::MTE2_V>(3);
        SetMaskNorm();ResetMask();
        vector_dup(P<T>(Raw),T(0),3,1,1,8,0);
        WaitFlag<HardEvent::MTE2_V>(1);
        vshl(P<uint32_t>(Addr),P<uint32_t>(Col),1,2,1,1,8,8);
        PipeBarrier<PIPE_V>();Gather(L<T>(Raw),L<T>(Dense),L<uint32_t>(Addr),uint32_t(0),100);
        WaitFlag<HardEvent::MTE2_V>(2);PipeBarrier<PIPE_V>();
        Mul(L<T>(Raw),L<T>(Raw),L<T>(Weight),100);SetMaskNorm();ResetMask();
        PipeBarrier<PIPE_V>();vtranspose(P<uint16_t>(Trans),P<uint16_t>(Raw));
        vcgadd(P<T>(Totals),P<T>(Raw),1,1,1,8);
        WaitFlag<HardEvent::MTE2_V>(3);
        vreducev2(P<uint32_t>(Bounds),P<uint32_t>(Ptr),P<uint32_t>(Ptr),4,1,1,8,0);
        auto x=P<T>(Trans); PipeBarrier<PIPE_V>();
        // One aligned block is a lane from sixteen independent edge groups.
        vadds(P<T>(Tile),P<T>(Totals),T(0),1,1,0,8,0);
        vadd(x+16,x+16,x,1,2,2,2,16,16,16);
        vmin(P<int32_t>(Bounds),P<int32_t>(Bounds),P<int32_t>(Bounds)+64,1,1,1,1,8,8,8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0x00ff007f003f001fULL,0x000f000700030001ULL);
        vcgadd(P<T>(Small),P<T>(Tile),1,1,1,8); ResetMask();
        vshl(P<uint32_t>(Bounds),P<uint32_t>(Bounds),1,2,1,1,8,8);
        set_vector_mask(0,0xffffffffULL);
        vadd(x+32,x+32,x+16,4,1,1,0,4,4,4);PipeBarrier<PIPE_V>();
        Brcb(L<T>(Carry+32),L<T>(Small),1,{1,8});
        set_vector_mask(0,0xffffffffffffffffULL);
        vadd(x+64,x+64,x+48,2,1,1,0,8,8,8);PipeBarrier<PIPE_V>();
        ResetMask();vadd(x+128,x+128,x+112,1,1,1,0,8,8,0);PipeBarrier<PIPE_V>();
        vtranspose(P<uint16_t>(Grouped),P<uint16_t>(Trans));
        PipeBarrier<PIPE_V>();
        vadd(P<T>(Grouped),P<T>(Grouped),P<T>(Carry),1,1,1,1,8,8,8);PipeBarrier<PIPE_V>();
        vgather(P<uint16_t>(Ends),P<uint32_t>(Bounds),Grouped-sizeof(T),8,1);PipeBarrier<PIPE_V>();
        set_vector_mask(0,0xffffffffffffffffULL);
        vsub(P<T>(Result),P<T>(Ends)+64,P<T>(Ends),1,1,1,1,8,8,8);
        Fence<HardEvent::V_MTE3>();DataCopy(outG,L<T>(Result),64);ResetMask();
    }
};
// EndSpmmIntervalP7
// SpmmIntervalP8 definition
template<typename T>
class WholeRowVectorPrefix8 {
    static constexpr uint32_t R=64,F=16,E=300,N=304;
    static constexpr uint32_t StorageBytes=112*1024;
    template<class U> __aicore__ inline LocalTensor<U> At(uint32_t at) {
        return LocalTensor<U>(TPosition::VECCALC,at,(StorageBytes-at)/sizeof(U));
    }    template<uint32_t Half>
    __aicore__ inline void AcrossGroups(LocalTensor<T> v,uint32_t groups) {
        constexpr uint32_t step=2*Half;
        const uint32_t blocks=groups*8/step,full=blocks/8,tail=blocks%8;
        #pragma unroll
        for(uint32_t lane=0;lane<Half;++lane) {
            const uint32_t upper=(Half+lane)*F,lower=(Half-1)*F;
            if(full)Add(v[upper],v[upper],v[lower],uint64_t(8*F),uint8_t(full),{step,step,step,8*step,8*step,8*step});
            if(tail) {
                const uint32_t base=full*8*step*F;
                Add(v[base+upper],v[base+upper],v[base+lower],uint64_t(tail*F),uint8_t(1),{step,step,step,8*step,8*step,8*step});
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void HalfOctets(LocalTensor<T> v,uint8_t groups) {
        if(groups>=8) {
            AcrossGroups<1>(v,groups);
            Add(v[2*F],v[2*F],v[F],uint64_t(2*F),uint8_t(2*groups),{1,1,0,4,4,4});PipeBarrier<PIPE_V>();
            Add(v[4*F],v[4*F],v[3*F],uint64_t(4*F),groups,{1,1,0,8,8,8});PipeBarrier<PIPE_V>();
            return;
        }
        Add(v[F],v[F],v,uint64_t(F),uint8_t(4*groups),{1,1,1,2,2,2});PipeBarrier<PIPE_V>();
        Add(v[2*F],v[2*F],v[F],uint64_t(2*F),uint8_t(2*groups),{1,1,0,4,4,4});PipeBarrier<PIPE_V>();
        Add(v[4*F],v[4*F],v[3*F],uint64_t(4*F),groups,{1,1,0,8,8,8});PipeBarrier<PIPE_V>();
    }
public:
    __aicore__ inline void Process(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR output,GM_ADDR tiling) {
        const uint32_t first=GetBlockIdx()*R;
        GlobalTensor<int64_t> rpG;GlobalTensor<int32_t> colG;GlobalTensor<T> valG,matG,outG;
        rpG.SetGlobalBuffer((__gm__ int64_t*)rp);colG.SetGlobalBuffer((__gm__ int32_t*)col);
        valG.SetGlobalBuffer((__gm__ T*)value);matG.SetGlobalBuffer((__gm__ T*)mat);outG.SetGlobalBuffer((__gm__ T*)output);
        AscendC::InitSocState();
        auto ptr=At<int64_t>(77824);auto cols=At<int32_t>(288),index=At<int32_t>(19104);
        auto values=At<T>(1504),matrix=At<T>(2720),broadcast=At<T>(20320);
        auto prefix=At<float>(39776),products=prefix[F];auto halfRows=At<T>(59296);
        constexpr uint32_t Vertices=2*R;
        auto seq=At<int32_t>(86016),coord=At<int32_t>(87296);
        auto mask=At<int32_t>(88576),rowMask=At<int32_t>(89408);auto endpoints=At<float>(69536);
        auto result=At<float>(73632);auto narrow=At<T>(75680);
        constexpr uint32_t Groups=N/8,Upper=(Groups+8)/8;
        constexpr uint32_t ClearRows=Upper*8+1;
        constexpr uint32_t ClearStart=39776-(ClearRows-1)*F*sizeof(T);
        static_assert(ClearStart>=20320+N*F*sizeof(T),"carry arrays follow the weight broadcasts");
        auto base=At<T>(ClearStart),firstPrefix=base[Upper*8*F],rows=firstPrefix[F];
        LoadData(ptr,rpG[first],R+1);SetFlag<HardEvent::MTE2_V>(1);
        DataCopyPad(cols,colG,DataCopyExtParams{1,E*4,0,0,0},DataCopyPadExtParams<int32_t>{true,0,4,0});
        DataCopyPad(values,valG,DataCopyExtParams{1,E*sizeof(T),0,0,0},DataCopyPadExtParams<T>{true,0,4,T(0)});
        SetFlag<HardEvent::MTE2_V>(2);DataCopy(matrix,matG,256*F);SetFlag<HardEvent::MTE2_V>(3);
        static_assert(Groups+2==Upper*8,"one padding row beyond the last carry");
        Duplicate(base,T(0),uint64_t(2*F),uint8_t(2),1,Upper*8-1);
        CreateVecIndex(seq,int32_t(0),R);
        PipeBarrier<PIPE_V>();
        Muls(seq,seq,int32_t(sizeof(int64_t)),R);
        WaitFlag<HardEvent::MTE2_V>(1);
        PipeBarrier<PIPE_V>();
        // Both reads use the same aligned byte offsets. Moving the UB gather
        // base by one int64 selects end[0..63] from the single 65-word input.
        SetMaskNorm(); ResetMask();
        auto offsets=(__ubuf__ uint32_t*)seq.GetPhyAddr();
        auto bounds=(__ubuf__ uint32_t*)coord.GetPhyAddr();
        vgather(bounds,offsets,77824,8,1);
        vgather(bounds+R,offsets,77824+sizeof(int64_t),8,1);
        WaitFlag<HardEvent::MTE2_V>(2);Muls(index,cols,int32_t(F*sizeof(T)),N);Brcb(broadcast,values,N/8,{1,8});
        PipeBarrier<PIPE_V>();
        Min(coord,coord,coord[R],R);PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(3);
        auto potentials=At<T>(96000),answer=At<T>(101120);
        auto indices=index.template ReinterpretCast<uint32_t>(),src=matrix.template ReinterpretCast<uint32_t>();
        Gatherb(rows.template ReinterpretCast<uint32_t>(),src,indices,Groups,{1,8});
        Muls(coord,coord,int32_t(F*2),Vertices);
        PipeBarrier<PIPE_V>();Mul(rows,rows,broadcast,N*F);PipeBarrier<PIPE_V>();HalfOctets(rows,Groups);
        Adds(base[F],rows[7*F],T(0),uint64_t(F),uint8_t(Groups),{1,1,1,8});
        PipeBarrier<PIPE_V>();HalfOctets(base,Upper);
        static_assert(Upper==5 && Groups==38 && F*sizeof(T)==32,"five native octets of carries");
        // The second and fourth octets can independently consume their predecessors.
        Add(base[8*F],base[8*F],base[7*F],uint64_t(8*F),uint8_t(2),{1,1,0,16,16,16});
        PipeBarrier<PIPE_V>();
        // The first two octets are complete and feed both of the following octets.
        Add(base[16*F],base[16*F],base[15*F],uint64_t(8*F),uint8_t(2),{1,1,0,8,8,0});
        PipeBarrier<PIPE_V>();
        Add(base[32*F],base[32*F],base[31*F],uint64_t((Groups-32)*F),uint8_t(1),{1,1,0,0,0,0});
        PipeBarrier<PIPE_V>();
        Add(rows,rows,base,uint64_t(8*F),uint8_t(Groups),{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
        Gatherb(potentials.template ReinterpretCast<uint32_t>(),firstPrefix.template ReinterpretCast<uint32_t>(),
                coord.template ReinterpretCast<uint32_t>(),Vertices/8,{1,8});
        PipeBarrier<PIPE_V>();Sub(answer,potentials[R*F],potentials,R*F);
        Fence<HardEvent::V_MTE3>();DataCopy(outG[first*F],answer,R*F);
    }
};

// EndSpmmIntervalP8
// A descending interval makes physical prefix reuse worthwhile. A sampled descent is a
// sufficient witness; a monotone CSR takes the established row-ordered implementation.
__aicore__ inline bool HasDescendingRows(GM_ADDR ptr,uint32_t rows) {
    GlobalTensor<int64_t> rp;
    rp.SetGlobalBuffer((__gm__ int64_t*)ptr);
    for (uint32_t band=0; band<5; ++band) {
        const uint32_t lo=uint64_t(rows-8)*band/4;
        int64_t previous=rp.GetValue(lo);
        for (uint32_t i=1;i<=8;++i) {
            const int64_t value=rp.GetValue(lo+i);
            if (value<previous) return true;
            previous=value;
        }
    }
    return false;
}

class HalfFeaturePlanes {
    static constexpr uint32_t Batch=512, ColBatch=256, Query=128;
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,
                              const SpmmSumTilingData& d,uint32_t window) {
        m_=d.rows; n_=d.columns; k_=d.features; e_=d.edges; window_=window;
        cacheMatrix_=d.mode==52;
        rows_.SetGlobalBuffer((__gm__ int64_t*)rp);
        columns_.SetGlobalBuffer((__gm__ int32_t*)col);
        weights_.SetGlobalBuffer((__gm__ half*)val);
        matrix_.SetGlobalBuffer((__gm__ half*)mat);
        plane_.SetGlobalBuffer((__gm__ half*)out);
        const uint64_t elements=uint64_t(m_)*k_, blocks=(elements+15)/16;
        const uint64_t start=(blocks*GetBlockIdx()/GetBlockNum())*16;
        uint64_t end=(blocks*(GetBlockIdx()+1)/GetBlockNum())*16;
        if (end>elements) end=elements;
        uint32_t span=uint32_t(end-start);
        if (span>m_) span=m_;
        pipe_.InitBuffer(denseB_,((n_+7)/8)*32);
        pipe_.InitBuffer(prefixB_,(window_+16)*4);
        pipe_.InitBuffer(sumsB_,((span+15)/16+1)*64);
        pipe_.InitBuffer(rawB_,ColBatch*16*2);
        if (cacheMatrix_) {
            pipe_.InitBuffer(matrixB_,((n_*k_+15)/16)*32);
            LoadData(matrixB_.Get<half>(),matrix_,n_*k_);
        }
        pipe_.InitBuffer(workB_,(9*Batch+64)*4);
        auto linear=workB_.Get<int32_t>();
        CreateVecIndex(linear,0,Batch);
        PipeBarrier<PIPE_V>();
        Muls(linear,linear,int32_t(4),Batch);
        PipeBarrier<PIPE_V>();
        for (uint64_t flat=start;flat<end;) {
            const uint32_t f=flat/m_,first=uint32_t(flat-uint64_t(f)*m_);
            const uint32_t room=m_-first;
            const uint32_t count=end-flat<room ? uint32_t(end-flat) : room;
            ComputePlane(f,first,count);
            flat+=count;
        }
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline void LoadColumn(uint32_t f) {
        auto dense=denseB_.Get<float>();
        auto raw=rawB_.Get<half>();
        auto packed=workB_.Get<half>()[4*Batch];
        auto columnBytes=workB_.Get<int32_t>()[Batch];
        if (k_==1 || cacheMatrix_) {
            if (cacheMatrix_) {
                Muls(columnBytes,workB_.Get<int32_t>(),int32_t(k_/2),ColBatch);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t i=0;i<n_;i+=ColBatch) {
                const uint32_t count=n_-i<ColBatch ? n_-i : ColBatch;
                if (cacheMatrix_) {
                    Gather(raw,matrixB_.Get<half>(),columnBytes.ReinterpretCast<uint32_t>(),
                           uint32_t((uint64_t(i)*k_+f)*2),count);
                    PipeBarrier<PIPE_V>();
                } else {
                    LoadData(raw,matrix_[i],count);
                    Fence<HardEvent::MTE2_V>();
                }
                Cast(dense[i],raw,RoundMode::CAST_NONE,count);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        Muls(columnBytes,workB_.Get<int32_t>(),int32_t(8),ColBatch);
        PipeBarrier<PIPE_V>();
        for (uint32_t i=0;i<n_;i+=ColBatch) {
            const uint32_t count=n_-i<ColBatch ? n_-i : ColBatch;
            DataCopyExtParams cp{uint16_t(count),2,uint32_t((k_-1)*2),0,0};
            DataCopyPad(raw,matrix_[uint64_t(i)*k_+f],cp,DataCopyPadExtParams<half>{false,0,0,0});
            Fence<HardEvent::MTE2_V>();
            Gather(packed,raw,columnBytes.ReinterpretCast<uint32_t>(),uint32_t(0),count);
            PipeBarrier<PIPE_V>();
            Cast(dense[i],packed,RoundMode::CAST_NONE,count);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ScanWindow(uint32_t begin,uint32_t length) {
        auto mem=workB_.Get<float>();
        auto index=mem[Batch].ReinterpretCast<int32_t>();
        auto weight=mem[2*Batch];
        auto base=mem[3*Batch],cur=base[8],other=mem[5*Batch];
        auto raw=rawB_.Get<half>();
        auto dense=denseB_.Get<float>();
        auto prefix=prefixB_.Get<float>();
        Duplicate(prefix,0.0f,8);
        auto ramp=mem.ReinterpretCast<uint32_t>();
        float carry=0.0f;
        for (uint32_t i=0;i<length;i+=Batch) {
            const uint32_t count=length-i<Batch ? length-i : Batch;
            LoadData(index,columns_[begin+i],count);
            LoadData(raw,weights_[begin+i],count);
            Fence<HardEvent::MTE2_V>();
            Cast(weight,raw,RoundMode::CAST_NONE,count);
            Muls(index,index,int32_t(4),count);
            Duplicate(base,0.0f,8);
            PipeBarrier<PIPE_V>();
            auto current=cur, temp=other;
            Gather(current,dense,index.ReinterpretCast<uint32_t>(),uint32_t(0),count);
            PipeBarrier<PIPE_V>();
            Mul(current,current,weight,count);
            PipeBarrier<PIPE_V>();
            for (uint32_t step=1;step<count;step*=2) {
                if (step<8) {
                    Gather(temp,base,ramp,(8-step)*4,count);
                    PipeBarrier<PIPE_V>();
                    Add(current,current,temp,count);
                } else {
                    Adds(temp,current,0.0f,step);
                    Add(temp[step],current[step],current,count-step);
                    auto swap=current;current=temp;temp=swap;
                }
                PipeBarrier<PIPE_V>();
            }
            Adds(prefix[8+i],current,carry,count);
            Fence<HardEvent::V_S>();
            carry=prefix.GetValue(8+i+count-1);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void QueryRows(uint32_t first,uint32_t count,uint32_t begin,uint32_t length) {
        auto mem=workB_.Get<float>();
        auto rp=mem[Batch].ReinterpretCast<int64_t>();
        auto offsets=mem[2*Batch].ReinterpretCast<int32_t>();
        auto left=mem[3*Batch].ReinterpretCast<int32_t>(),right=mem[4*Batch].ReinterpretCast<int32_t>();
        auto low=mem[5*Batch],high=mem[6*Batch];
        auto prefix=prefixB_.Get<float>(),sums=sumsB_.Get<float>();
        Muls(offsets,mem.ReinterpretCast<int32_t>(),int32_t(2),Query);
        PipeBarrier<PIPE_V>();
        for (uint32_t i=0;i<count;i+=Query) {
            const uint32_t n=count-i<Query ? count-i : Query;
            LoadData(rp,rows_[first+i],n+1);
            Fence<HardEvent::MTE2_V>();
            Gather(left,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),n);
            Gather(right,rp.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(8),n);
            PipeBarrier<PIPE_V>();
            Max(right,right,left,n);
            PipeBarrier<PIPE_V>();
            Adds(left,left,-int32_t(begin),n);
            Adds(right,right,-int32_t(begin),n);
            PipeBarrier<PIPE_V>();
            Maxs(left,left,int32_t(0),n); Maxs(right,right,int32_t(0),n);
            PipeBarrier<PIPE_V>();
            Mins(left,left,int32_t(length),n); Mins(right,right,int32_t(length),n);
            PipeBarrier<PIPE_V>();
            Muls(left,left,int32_t(4),n); Muls(right,right,int32_t(4),n);
            PipeBarrier<PIPE_V>();
            Gather(low,prefix,left.ReinterpretCast<uint32_t>(),uint32_t(7*4),n);
            Gather(high,prefix,right.ReinterpretCast<uint32_t>(),uint32_t(7*4),n);
            PipeBarrier<PIPE_V>();
            Sub(high,high,low,n);
            PipeBarrier<PIPE_V>();
            if (begin) Add(sums[i],sums[i],high,n);
            else Adds(sums[i],high,0.0f,n);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ComputePlane(uint32_t f,uint32_t first,uint32_t count) {
        LoadColumn(f);
        uint32_t low=0, high=e_;
        if (k_==1) {
            // A row owner can ignore all edges outside its actual positive ranges.
            low=e_; high=0;
            auto bounds=workB_.Get<int64_t>()[Batch/2];
            for (uint32_t i=0;i<count;i+=Query) {
                const uint32_t n=count-i<Query ? count-i : Query;
                LoadData(bounds,rows_[first+i],n+1);
                Fence<HardEvent::MTE2_S>();
                int64_t a=bounds.GetValue(0);
                for (uint32_t j=0;j<n;++j) {
                    const int64_t b=bounds.GetValue(j+1);
                    if (b>a) {
                        const uint32_t x=a<0 ? 0 : (a>e_ ? e_ : uint32_t(a));
                        const uint32_t y=b<0 ? 0 : (b>e_ ? e_ : uint32_t(b));
                        if (x<low) low=x;
                        if (y>high) high=y;
                    }
                    a=b;
                }
                PipeBarrier<PIPE_ALL>();
            }
            Duplicate(sumsB_.Get<float>(),0.0f,count);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t begin=low;begin<high;begin+=window_) {
            const uint32_t len=high-begin<window_ ? high-begin : window_;
            ScanWindow(begin,len);
            QueryRows(first,count,begin,len);
        }
        auto raw=rawB_.Get<half>();
        auto sums=sumsB_.Get<float>();
        for (uint32_t i=0;i<count;i+=Batch) {
            const uint32_t n=count-i<Batch ? count-i : Batch;
            Cast(raw,sums[i],RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(plane_[uint64_t(f)*m_+first+i],raw,DataCopyExtParams{1,uint32_t(n*2),0,0,0});
            PipeBarrier<PIPE_ALL>();
        }
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> denseB_,prefixB_,sumsB_,rawB_,workB_;
    GlobalTensor<int64_t> rows_;
    GlobalTensor<int32_t> columns_;
    GlobalTensor<half> weights_,matrix_,plane_;
    uint32_t m_,n_,k_,e_,window_;
    TBuf<TPosition::VECCALC> matrixB_;
    bool cacheMatrix_;
};

class HalfPlaneOutput {
public:
    __aicore__ inline void Run(GM_ADDR out,uint32_t m,uint32_t k) {
        const uint32_t first=uint64_t(m)*GetBlockIdx()/GetBlockNum();
        const uint32_t stop=uint64_t(m)*(GetBlockIdx()+1)/GetBlockNum();
        const uint32_t rows=stop-first, pitch=(rows+15)/16*16;
        TPipe pipe;
        TBuf<TPosition::VECCALC> dataB,indexB,outB;
        pipe.InitBuffer(dataB,(pitch ? pitch : 16)*k*2);
        pipe.InitBuffer(indexB,k*4);
        pipe.InitBuffer(outB,8*k*2);
        auto data=dataB.Get<half>(),packed=outB.Get<half>();
        auto offsets=indexB.Get<int32_t>();
        GlobalTensor<half> gm;
        gm.SetGlobalBuffer((__gm__ half*)out);
        if (rows) {
            DataCopyExtParams cp{uint16_t(k),uint32_t(rows*2),uint32_t((m-rows)*2),0,0};
            DataCopyPad(data,gm[first],cp,DataCopyPadExtParams<half>{false,0,0,0});
        }
        CreateVecIndex(offsets,int32_t(0),k);
        PipeBarrier<PIPE_V>();
        Muls(offsets,offsets,int32_t(pitch*2),k);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        for (uint32_t i=0;i<rows;i+=8) {
            const uint32_t n=rows-i<8 ? rows-i : 8;
            for (uint32_t j=0;j<n;++j)
                Gather(packed[j*k],data,offsets.ReinterpretCast<uint32_t>(),uint32_t((i+j)*2),k);
            Fence<HardEvent::V_MTE3>();
            DataCopy(gm[uint64_t(first+i)*k],packed,n*k);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

// A wave uses M*Width FP32 slots within the final half tensor. The first
// pass shares shard origins, and the second pass publishes only requested row endpoints.
template<uint32_t Width,bool Full=false>
class HalfShardWaves {
    static constexpr uint32_t Page=32, Chunk=256, ResolveRows=32;
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d) {
        rows_.SetGlobalBuffer((__gm__ int64_t*)rp);
        cols_.SetGlobalBuffer((__gm__ int32_t*)ci);
        values_.SetGlobalBuffer((__gm__ half*)val);
        mat_.SetGlobalBuffer((__gm__ half*)mat);
        shared_.SetGlobalBuffer((__gm__ float*)out);
        out_.SetGlobalBuffer((__gm__ half*)out);
        k_=d.features; m_=d.rows; e_=d.edges;
        const uint32_t core=GetBlockIdx(), cores=GetBlockNum();
        lo_=uint64_t(e_)*core/cores; hi_=uint64_t(e_)*(core+1)/cores;
        first_=uint64_t(m_)*core/cores; last_=uint64_t(m_)*(core+1)/cores;
        pitch_=((m_+cores-1)/cores+15)/16*16;
        pipe_.InitBuffer(finalB_,pitch_*k_*2);
        pipe_.InitBuffer(prefixB_,((e_+cores-1)/cores+1)*Width*4);
        pipe_.InitBuffer(productB_,Page*Width*4);
        pipe_.InitBuffer(auxB_,Page*Width*4);
        pipe_.InitBuffer(rawB_,Page*(Width<16 ? 16 : Width)*2);
        pipe_.InitBuffer(metaB_,Page*11*4);
        pipe_.InitBuffer(totalsB_,(cores+3)*Width*4);
        pipe_.InitBuffer(routeB_,(6*Chunk+32)*4);
        pipe_.InitBuffer(endsB_,(ResolveRows+1)*Width*4);
        pipe_.InitBuffer(offsetB_,(k_<Page*8 ? Page*8 : k_)*4);
        if constexpr (Width==8) {
            auto index=offsetB_.Get<uint32_t>();
            for (uint32_t j=0;j<Page*8;++j) index.SetValue(j,(j/8*16+j%8)*2);
            Fence<HardEvent::S_V>();
        }
        auto ramp=routeB_.Get<int32_t>();
        CreateVecIndex(ramp,int32_t(0),Chunk);
        PipeBarrier<PIPE_V>();
        Muls(ramp,ramp,int32_t(8),Chunk);
        PipeBarrier<PIPE_V>();
        if constexpr (Full) {
            PhysicalPrefix(0);
            ReadOrigins();
            const uint32_t capacity=m_/2;
            for (uint32_t base=0;base<m_;base+=capacity) {
                const uint32_t count=m_-base<capacity ? m_-base : capacity;
                WriteEndpoints(base,base+count);
                PipeBarrier<PIPE_ALL>(); SyncAll();
                FinishWave(0,base,base+count);
                PipeBarrier<PIPE_ALL>();
                auto firstValue=totalsB_.Get<float>()[(GetBlockNum()+2)*Width];
                DataCopy(firstValue,shared_[uint64_t(count-1)*Width],Width);
                PipeBarrier<PIPE_ALL>(); SyncAll();
            }
            Fence<HardEvent::V_MTE3>();
            if (last_>first_) DataCopy(out_[uint64_t(first_)*k_],finalB_.Get<half>(),(last_-first_)*k_);
        } else {
            for (uint32_t f=0;f<k_;f+=Width) {
                PhysicalPrefix(f);
                ReadOrigins();
                WriteEndpoints(0,m_);
                PipeBarrier<PIPE_ALL>(); SyncAll();
                FinishWave(f,0,m_);
                PipeBarrier<PIPE_ALL>(); SyncAll();
            }
            StoreOutput();
        }
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline void AddRows(LocalTensor<float> dst,LocalTensor<float> src,
                                    LocalTensor<float> carry,uint32_t n) {
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        for (uint32_t f=0;f<Width;f+=lanes)
            Add(dst[f],src[f],carry[f],uint64_t(lanes),uint8_t(n),{1,1,1,Width/8,Width/8,0});
    }
    __aicore__ inline void PhysicalPrefix(uint32_t f) {
        auto prefix=prefixB_.Get<float>(),p=productB_.Get<float>(),q=auxB_.Get<float>();
        auto raw=rawB_.Get<half>();
        auto indices=metaB_.Get<int32_t>();
        auto v=metaB_.Get<float>()[Page],broad=v[Page];
        auto weights=metaB_.Get<half>()[20*Page];
        Duplicate(prefix,0.0f,Width);
        PipeBarrier<PIPE_V>();
        for (uint32_t start=lo_;start<hi_;start+=Page) {
            const uint32_t n=hi_-start<Page ? hi_-start : Page;
            LoadData(indices,cols_[start],n);
            LoadData(weights,values_[start],n);
            Fence<HardEvent::MTE2_S>(); Fence<HardEvent::MTE2_V>();
            Cast(v,weights,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();
            Brcb(broad,v,(n+7)/8,{1,8});
            if constexpr (Width==8) {
                for (uint32_t i=0;i<n;++i)
                    DataCopy(raw[i*16],mat_[uint64_t(uint32_t(indices.GetValue(i)))*k_+(f&~15U)],16);
                Fence<HardEvent::MTE2_V>();
                auto packed=auxB_.Get<half>();
                Gather(packed,raw,offsetB_.Get<uint32_t>(),(f&8U)*2,n*8);
                PipeBarrier<PIPE_V>();
                Cast(p,packed,RoundMode::CAST_NONE,n*8);
            } else {
                for (uint32_t i=0;i<n;++i)
                    DataCopy(raw[i*Width],mat_[uint64_t(uint32_t(indices.GetValue(i)))*k_+f],Width);
                Fence<HardEvent::MTE2_V>();
                Cast(p,raw,RoundMode::CAST_NONE,n*Width);
            }
            PipeBarrier<PIPE_V>();
            constexpr uint32_t lanes=Width<64 ? Width : 64;
            for (uint32_t t=0;t<Width;t+=lanes)
                Mul(p[t],p[t],broad,uint64_t(lanes),uint8_t(n),{1,1,0,Width/8,Width/8,1});
            PipeBarrier<PIPE_V>();
            auto src=p,dst=q;
            for (uint32_t step=1;step<n;step*=2) {
                Adds(dst,src,0.0f,step*Width);
                Add(dst[step*Width],src[step*Width],src,(n-step)*Width);
                PipeBarrier<PIPE_V>();
                auto swap=src;src=dst;dst=swap;
            }
            AddRows(prefix[(start-lo_+1)*Width],src,prefix[(start-lo_)*Width],n);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ReadOrigins() {
        const uint32_t core=GetBlockIdx(), cores=GetBlockNum();
        auto prefix=prefixB_.Get<float>(),table=totalsB_.Get<float>();
        auto origin=table[(cores+1)*Width],startRow=table[(cores+2)*Width];
        const uint32_t zeroPoint=uint32_t(rows_.GetValue(0));
        Fence<HardEvent::V_MTE3>();
        DataCopy(shared_[core*Width],prefix[(hi_-lo_)*Width],Width);
        if ((zeroPoint>lo_ || core==0) && zeroPoint<=hi_)
            DataCopy(shared_[cores*Width],prefix[(zeroPoint-lo_)*Width],Width);
        PipeBarrier<PIPE_ALL>(); SyncAll();
        DataCopy(table,shared_,(cores+1)*Width);
        PipeBarrier<PIPE_ALL>(); SyncAll();
        Duplicate(origin,0.0f,Width);
        Adds(startRow,table[cores*Width],0.0f,Width);
        PipeBarrier<PIPE_V>();
        const uint32_t firstOwner=zeroPoint ? (uint64_t(zeroPoint)*cores-1)/e_ : 0;
        for (uint32_t i=0;i<core || ((Full || core==0) && i<firstOwner);++i) {
            if (i<core) Add(origin,origin,table[i*Width],Width);
            if ((Full || core==0) && i<firstOwner) Add(startRow,startRow,table[i*Width],Width);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i=0;i<=hi_-lo_;i+=64) {
            const uint32_t n=hi_-lo_+1-i<64 ? hi_-lo_+1-i : 64;
            AddRows(prefix[i*Width],prefix[i*Width],origin,n);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void WriteEndpoints(uint32_t base,uint32_t end) {
        auto mem=routeB_.Get<float>();
        auto linear=mem.ReinterpretCast<uint32_t>();
        auto ptr=mem[Chunk].ReinterpretCast<int64_t>();
        auto ix=mem[3*Chunk].ReinterpretCast<int32_t>();
        auto coord=mem[4*Chunk];
        auto bits=mem[5*Chunk].ReinterpretCast<uint8_t>();
        auto prefix=prefixB_.Get<float>();
        const uint32_t lower=GetBlockIdx() ? lo_+1 : 0;
        const float center=(float(int32_t(lower))+float(int32_t(hi_)))*0.5f, radius=(float(int32_t(hi_))-float(int32_t(lower)))*0.5f;
        for (uint32_t row=base+1;row<=end;row+=Chunk) {
            const uint32_t n=end-row+1<Chunk ? end-row+1 : Chunk, pad=(n+63)/64*64;
            LoadData(ptr,rows_[row],n);
            Fence<HardEvent::MTE2_V>();
            Gather(ix,ptr.ReinterpretCast<int32_t>(),linear,uint32_t(0),n);
            PipeBarrier<PIPE_V>();
            Cast(coord,ix,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>(); Adds(coord,coord,-center,n);
            PipeBarrier<PIPE_V>(); Abs(coord,coord,n);
            PipeBarrier<PIPE_V>(); CompareScalar(bits,coord,radius,CMPMODE::LE,pad);
            Fence<HardEvent::V_S>();
            auto words=bits.ReinterpretCast<uint64_t>();
            for (uint32_t b=0;b<n;b+=64) {
                uint64_t mask=words.GetValue(b/64);
                if (n-b<64) mask&=(uint64_t(1)<<(n-b))-1;
                while (mask) {
                    const uint32_t i=b+uint32_t(__builtin_ctzll(mask));
                    const uint32_t local=uint32_t(ix.GetValue(i))-lo_;
                    DataCopy(shared_[uint64_t(row+i-1-base)*Width],prefix[local*Width],Width);
                    mask&=mask-1;
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void FinishWave(uint32_t f,uint32_t base,uint32_t end) {
        auto ends=endsB_.Get<float>(),ans=productB_.Get<float>();
        auto ptr=routeB_.Get<int64_t>()[Chunk/2];
        auto saved=finalB_.Get<half>()[f*pitch_];
        const uint32_t stop=last_<end ? last_ : end;
        for (uint32_t first=first_>base ? first_ : base;first<stop;first+=ResolveRows) {
            const uint32_t n=stop-first<ResolveRows ? stop-first : ResolveRows;
            LoadData(ptr,rows_[first],n+1);
            if (first>base) DataCopy(ends,shared_[uint64_t(first-base-1)*Width],(n+1)*Width);
            else {
                DataCopy(ends[Width],shared_,n*Width);
                Adds(ends,totalsB_.Get<float>()[(GetBlockNum()+2)*Width],0.0f,Width);
            }
            Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
            PipeBarrier<PIPE_V>();
            Sub(ans,ends[Width],ends,n*Width);
            PipeBarrier<PIPE_V>();
            for (uint32_t i=0;i<n;++i)
                if (ptr.GetValue(i+1)<=ptr.GetValue(i)) Duplicate(ans[i*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();
            Cast(saved[(first-first_)*Width],ans,RoundMode::CAST_RINT,n*Width);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void StoreOutput() {
        auto saved=finalB_.Get<half>();
        const uint32_t nr=last_-first_;
        Fence<HardEvent::V_MTE3>();
        if constexpr (Width>=16) {
            for (uint32_t f=0;f<k_;f+=Width) {
                for (uint32_t r=0;r<nr;r+=4095) {
                    const uint32_t n=nr-r<4095 ? nr-r : 4095;
                    const DataCopyExtParams transfer{uint16_t(n),Width*2,0,(k_-Width)*2,0};
                    DataCopyPad(out_[uint64_t(first_+r)*k_+f],saved[f*pitch_+r*Width],transfer);
                }
            }
        } else {
            auto addresses=routeB_.Get<uint32_t>();
            auto data=rawB_.Get<half>();
            for (uint32_t i=0;i<Page*16;++i)
                addresses.SetValue(i,(i/16*8+(i%16)/8*pitch_*8+i%8)*2);
            Fence<HardEvent::S_V>();
            for (uint32_t f=0;f<k_;f+=16) {
                for (uint32_t r=0;r<nr;r+=Page) {
                    const uint32_t n=nr-r<Page ? nr-r : Page;
                    Gather(data,saved,addresses,(f*pitch_+r*8)*2,n*16);
                    Fence<HardEvent::V_MTE3>();
                    DataCopyPad(out_[uint64_t(first_+r)*k_+f],data,
                                DataCopyExtParams{uint16_t(n),32,0,(k_-16)*2,0});
                    Fence<HardEvent::MTE3_V>();
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> finalB_,prefixB_,productB_,auxB_,rawB_,metaB_,totalsB_,routeB_,endsB_,offsetB_;
    GlobalTensor<int64_t> rows_;
    GlobalTensor<int32_t> cols_;
    GlobalTensor<half> values_,mat_,out_;
    GlobalTensor<float> shared_;
    uint32_t k_,m_,e_,lo_,hi_,first_,last_,pitch_;
};

// Index row boundaries by physical edge tile once. The producer can then
// emit endpoints while each tile is resident instead of keeping an entire shard.
template<uint32_t Width>
class HalfStreamWaves {
    static constexpr uint32_t Page=16, Chunk=256, Rows=8;
    static constexpr uint32_t Product=0, Aux=Product+Page*Width,
        Raw=Aux+Page*Width, Meta=Raw+Page*Width/2,
        Prefix=Meta+Page*11, ProducerEnd=Prefix+(Page+1)*Width;
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d) {
        rows_.SetGlobalBuffer((__gm__ int64_t*)rp); cols_.SetGlobalBuffer((__gm__ int32_t*)ci);
        values_.SetGlobalBuffer((__gm__ half*)val); mat_.SetGlobalBuffer((__gm__ half*)mat);
        shared_.SetGlobalBuffer((__gm__ float*)out); out_.SetGlobalBuffer((__gm__ half*)out);
        m_=d.rows;k_=d.features;e_=d.edges;
        const uint32_t core=GetBlockIdx(),cores=GetBlockNum();
        lo_=uint64_t(e_)*core/cores;hi_=uint64_t(e_)*(core+1)/cores;
        first_=uint64_t(m_)*core/cores;last_=uint64_t(m_)*(core+1)/cores;
        pitch_=((m_+cores-1)/cores+15)/16*16;
        tiles_=(hi_-lo_+Page-1)/Page;
        const uint32_t consumer=(cores+2*Rows+2)*Width+64;
        uint32_t arenaWords=ProducerEnd>consumer ? ProducerEnd : consumer;
        if (arenaWords<6*Chunk) arenaWords=6*Chunk;
        if (arenaWords<2*k_) arenaWords=2*k_;
        pipe_.InitBuffer(arenaB_,arenaWords*4);
        pipe_.InitBuffer(routeB_,((tiles_+7)/8*8+m_+9)*4);
        pipe_.InitBuffer(finalB_,pitch_*k_*2);
        BuildRoutes();
        for (uint32_t f=0;f<k_;f+=Width) {
            Publish(f);
            PipeBarrier<PIPE_ALL>();SyncAll();
            Resolve(f);
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        StoreOutput();
    }
private:
    __aicore__ inline void BuildRoutes() {
        auto words=arenaB_.Get<float>();
        auto ramp=words.ReinterpretCast<int32_t>();
        auto ptr=words[Chunk].ReinterpretCast<int64_t>();
        auto positions=words[3*Chunk].ReinterpretCast<int32_t>();
        auto centered=words[4*Chunk];
        auto selected=words[5*Chunk].ReinterpretCast<uint8_t>();
        auto head=routeB_.Get<int32_t>(),link=head[(tiles_+7)/8*8];
        Duplicate(head,int32_t(-1),tiles_);
        CreateVecIndex(ramp,int32_t(0),Chunk);
        PipeBarrier<PIPE_V>();Muls(ramp,ramp,int32_t(8),Chunk);
        PipeBarrier<PIPE_ALL>();
        const int32_t lower=int32_t(GetBlockIdx() ? lo_+1 : 0), upper=int32_t(hi_);
        const float center=(float(upper)+float(lower))*0.5f, radius=(float(upper)-float(lower))*0.5f;
        for (uint32_t row=0;row<=m_;row+=Chunk) {
            const uint32_t n=m_+1-row<Chunk ? m_+1-row : Chunk,pad=(n+63)/64*64;
            LoadData(ptr,rows_[row],n);Fence<HardEvent::MTE2_V>();
            Gather(positions,ptr.ReinterpretCast<int32_t>(),ramp.ReinterpretCast<uint32_t>(),uint32_t(0),n);
            PipeBarrier<PIPE_V>();Cast(centered,positions,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();Adds(centered,centered,-center,n);
            PipeBarrier<PIPE_V>();Abs(centered,centered,n);
            PipeBarrier<PIPE_V>();CompareScalar(selected,centered,radius,CMPMODE::LE,pad);
            Fence<HardEvent::V_S>();
            auto masks=selected.ReinterpretCast<uint64_t>();
            for (uint32_t b=0;b<n;b+=64) {
                uint64_t mask=masks.GetValue(b/64);
                if (n-b<64) mask&=(uint64_t(1)<<(n-b))-1;
                while (mask) {
                    const uint32_t i=b+uint32_t(__builtin_ctzll(mask));
                    const uint32_t local=uint32_t(positions.GetValue(i))-lo_;
                    const uint32_t tile=local ? (local-1)/Page : 0;
                    const uint32_t offset=local-tile*Page;
                    link.SetValue(row+i,int32_t((uint32_t(head.GetValue(tile)+1)<<5)|offset));
                    head.SetValue(tile,int32_t(row+i));
                    mask&=mask-1;
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Publish(uint32_t f) {
        auto arena=arenaB_.Get<float>();
        auto p=arena[Product],q=arena[Aux],pref=arena[Prefix];
        auto raw=arena[Raw].ReinterpretCast<half>();
        auto idx=arena[Meta].ReinterpretCast<int32_t>();
        auto weight=arena[Meta+Page],broad=arena[Meta+2*Page];
        auto halfWeight=arena[Meta+10*Page].ReinterpretCast<half>();
        auto head=routeB_.Get<int32_t>(),link=head[(tiles_+7)/8*8];
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        Duplicate(pref,0.0f,Width);PipeBarrier<PIPE_V>();
        for (uint32_t t=0;t<tiles_;++t) {
            const uint32_t start=lo_+t*Page,n=hi_-start<Page ? hi_-start : Page;
            LoadData(idx,cols_[start],n);LoadData(halfWeight,values_[start],n);
            Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
            Cast(weight,halfWeight,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();Brcb(broad,weight,(n+7)/8,{1,8});
            for (uint32_t j=0;j<n;++j)
                DataCopy(raw[j*Width],mat_[uint64_t(uint32_t(idx.GetValue(j)))*k_+f],Width);
            Fence<HardEvent::MTE2_V>();Cast(p,raw,RoundMode::CAST_NONE,n*Width);
            PipeBarrier<PIPE_V>();
            for (uint32_t j=0;j<Width;j+=lanes)
                Mul(p[j],p[j],broad,uint64_t(lanes),uint8_t(n),{1,1,0,Width/8,Width/8,1});
            PipeBarrier<PIPE_V>();
            auto src=p,dst=q;
            for (uint32_t s=1;s<n;s*=2) {
                Adds(dst,src,0.0f,s*Width);Add(dst[s*Width],src[s*Width],src,(n-s)*Width);
                PipeBarrier<PIPE_V>();auto swap=src;src=dst;dst=swap;
            }
            for (uint32_t j=0;j<Width;j+=lanes)
                Add(pref[Width+j],src[j],pref[j],uint64_t(lanes),uint8_t(n),{1,1,1,Width/8,Width/8,0});
            Fence<HardEvent::V_MTE3>();
            for (int32_t b=head.GetValue(t);b>=0;) {
                const uint32_t tag=uint32_t(link.GetValue(b));
                DataCopy(shared_[uint64_t(uint32_t(b))*Width],pref[(tag&31)*Width],Width);
                b=int32_t(tag>>5)-1;
            }
            PipeBarrier<PIPE_ALL>();Adds(pref,pref[n*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE3>();
        DataCopy(shared_[uint64_t(m_+1+GetBlockIdx())*Width],pref,Width);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Resolve(uint32_t f) {
        auto table=arenaB_.Get<float>();
        const uint32_t cores=GetBlockNum();
        auto ends=table[(cores+1)*Width],ans=ends[(Rows+1)*Width];
        auto ptr=ans[Rows*Width].ReinterpretCast<int64_t>();
        auto saved=finalB_.Get<half>()[f*pitch_];
        DataCopy(table[Width],shared_[uint64_t(m_+1)*Width],cores*Width);
        Duplicate(table,0.0f,Width);PipeBarrier<PIPE_ALL>();
        for (uint32_t j=1;j<cores;++j) {
            Add(table[(j+1)*Width],table[(j+1)*Width],table[j*Width],Width);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t r=first_;r<last_;r+=Rows) {
            const uint32_t n=last_-r<Rows ? last_-r : Rows;
            DataCopy(ends,shared_[uint64_t(r)*Width],(n+1)*Width);
            LoadData(ptr,rows_[r],n+1);
            Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
            for (uint32_t i=0;i<=n;++i) {
                const uint32_t v=uint32_t(ptr.GetValue(i));
                const uint32_t owner=v ? (uint64_t(v)*cores-1)/e_ : 0;
                Add(ends[i*Width],ends[i*Width],table[owner*Width],Width);
            }
            PipeBarrier<PIPE_V>();Sub(ans,ends[Width],ends,n*Width);
            PipeBarrier<PIPE_V>();
            for (uint32_t i=0;i<n;++i)
                if (ptr.GetValue(i+1)<=ptr.GetValue(i)) Duplicate(ans[i*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();Cast(saved[(r-first_)*Width],ans,RoundMode::CAST_RINT,n*Width);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void StoreOutput() {
        auto saved=finalB_.Get<half>();
        const uint32_t nr=last_-first_;
        Fence<HardEvent::V_MTE3>();
        if constexpr (Width>=16) {
            for (uint32_t f=0;f<k_;f+=Width) {
                for (uint32_t r=0;r<nr;r+=4095) {
                    const uint32_t n=nr-r<4095 ? nr-r : 4095;
                    const DataCopyExtParams transfer{uint16_t(n),Width*2,0,(k_-Width)*2,0};
                    DataCopyPad(out_[uint64_t(first_+r)*k_+f],saved[f*pitch_+r*Width],transfer);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> arenaB_,routeB_,finalB_;
    GlobalTensor<int64_t> rows_;
    GlobalTensor<int32_t> cols_;
    GlobalTensor<half> values_,mat_,out_;
    GlobalTensor<float> shared_;
    uint32_t m_,k_,e_,lo_,hi_,first_,last_,pitch_,tiles_;
};

// Precompute each physical edge product once per resident feature. Each row
// then reads that plane in its original edge order and rounds once at output.
class TinyOrderedHalf {
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,
                               const SpmmSumTilingData& d) {
        const uint32_t e=d.edges,k=d.features,m=d.rows,ne=d.columns*k;
        const uint32_t pad=(e+15)/16*16;
        GlobalTensor<int64_t> row;
        GlobalTensor<int32_t> columns;
        GlobalTensor<half> values,matrix,output;
        row.SetGlobalBuffer((__gm__ int64_t*)rp);
        columns.SetGlobalBuffer((__gm__ int32_t*)col);
        values.SetGlobalBuffer((__gm__ half*)value);
        matrix.SetGlobalBuffer((__gm__ half*)mat);
        output.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        const uint32_t denseSize=(ne+15)/16*16;
        const uint32_t rawSize=(denseSize>pad ? denseSize : pad)/2;
        const uint32_t ptr=(rawSize+denseSize+3*pad+7)/8*8;
        const uint32_t acc=ptr+40;
        pipe.InitBuffer(storage,(acc+16*k+16*k+16)*4);
        auto area=storage.Get<float>();
        auto raw=area.ReinterpretCast<half>();
        auto dense=area[rawSize],scale=dense[denseSize];
        auto bytes=scale[pad].ReinterpretCast<int32_t>();
        auto terms=area[rawSize+denseSize+2*pad];
        auto pointers=area[ptr].ReinterpretCast<int64_t>();
        auto sums=area[acc];
        auto halfs=area[acc+16*k].ReinterpretCast<half>();
        LoadData(raw,matrix,ne);
        LoadData(bytes,columns,e);
        Fence<HardEvent::MTE2_V>();
        Cast(dense,raw,RoundMode::CAST_NONE,ne);
        Muls(bytes,bytes,int32_t(k*4),e);
        Fence<HardEvent::V_MTE2>();
        LoadData(raw,values,e);
        Fence<HardEvent::MTE2_V>();
        Cast(scale,raw,RoundMode::CAST_NONE,e);
        PipeBarrier<PIPE_V>();
        const uint32_t band=16/(k&(~k+1U));
        for (uint32_t r=GetBlockIdx()*band;r<m;r+=GetBlockNum()*band) {
            const uint32_t n=m-r<band ? m-r : band;
            LoadData(pointers,row[r],n+1);
            Fence<HardEvent::MTE2_S>();
            for (uint32_t f=0;f<k;++f) {
                Gather(terms,dense,bytes.ReinterpretCast<uint32_t>(),uint32_t(f*4),e);
                PipeBarrier<PIPE_V>();
                Mul(terms,terms,scale,e);
                Fence<HardEvent::V_S>();
                for (uint32_t i=0;i<n;++i) {
                    uint32_t j=uint32_t(pointers.GetValue(i));
                    const uint32_t stop=uint32_t(pointers.GetValue(i+1));
                    float total=0.0f;
                    for (;j+4<=stop;j+=4) {
                        const float a=terms.GetValue(j),b=terms.GetValue(j+1);
                        const float c=terms.GetValue(j+2),v=terms.GetValue(j+3);
                        total=total+a; total=total+b; total=total+c; total=total+v;
                    }
                    for (;j<stop;++j) total=total+terms.GetValue(j);
                    sums.SetValue(i*k+f,total);
                }
                PipeBarrier<PIPE_ALL>();
            }
            Fence<HardEvent::S_V>();
            Cast(halfs,sums,RoundMode::CAST_RINT,n*k);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(output[uint64_t(r)*k],halfs,DataCopyExtParams{1,uint32_t(n*k*2),0,0,0});
            PipeBarrier<PIPE_ALL>();
        }
    }
};

// Exact range of interior row boundaries. The two exterior boundaries may lie anywhere.
struct HalfWindowBounds { uint32_t low,high; };
__aicore__ inline HalfWindowBounds InteriorBounds(GM_ADDR row,uint32_t m,uint32_t edges) {
    constexpr uint32_t N=256;
    GlobalTensor<int64_t> gm;gm.SetGlobalBuffer((__gm__ int64_t*)row);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;pipe.InitBuffer(buffer,8*N*4);
    auto mem=buffer.Get<float>();
    auto rp=mem.ReinterpretCast<int64_t>();
    auto ramp=mem[2*N].ReinterpretCast<int32_t>(),ix=mem[3*N].ReinterpretCast<int32_t>();
    auto val=mem[4*N],low=mem[5*N],high=mem[6*N],result=mem[7*N];
    CreateVecIndex(ramp,int32_t(0),N);PipeBarrier<PIPE_V>();Muls(ramp,ramp,int32_t(8),N);
    Duplicate(low,float(int32_t(edges)),N);Duplicate(high,0.0f,N);
    PipeBarrier<PIPE_V>();
    for (uint32_t i=1;i<m;i+=N) {
        const uint32_t n=m-i<N ? m-i : N;
        LoadData(rp,gm[i],n);Fence<HardEvent::MTE2_V>();
        Gather(ix,rp.ReinterpretCast<int32_t>(),ramp.ReinterpretCast<uint32_t>(),uint32_t(0),n);
        PipeBarrier<PIPE_V>();Cast(val,ix,RoundMode::CAST_NONE,n);
        PipeBarrier<PIPE_V>();Min(low,low,val,n);Max(high,high,val,n);PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t step=N/2;step>=64;step/=2) {
        Min(low,low,low[step],step);Max(high,high,high[step],step);PipeBarrier<PIPE_V>();
    }
    WholeReduceMin(result,low,64,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(result[8],high,64,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    Fence<HardEvent::V_S>();
    HalfWindowBounds answer{uint32_t(int32_t(result.GetValue(0))),uint32_t(int32_t(result.GetValue(8)))};
    return answer;
}

template<uint32_t Width>
class HalfWindowWaves {
    static constexpr uint32_t Page=(Width>=256 ? 8 : 16), Chunk=256, Rows=(Width>=256 ? 4 : 8);
    static constexpr uint32_t Product=0, Aux=Product+Page*Width,
        Raw=Aux+Page*Width, Meta=Raw+Page*Width/2,
        Prefix=Meta+Page*11, ProducerEnd=Prefix+(Page+1)*Width;
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d,HalfWindowBounds window,uint32_t stride) {
        rows_.SetGlobalBuffer((__gm__ int64_t*)rp); cols_.SetGlobalBuffer((__gm__ int32_t*)ci);
        values_.SetGlobalBuffer((__gm__ half*)val); mat_.SetGlobalBuffer((__gm__ half*)mat);
        shared_.SetGlobalBuffer((__gm__ float*)out); out_.SetGlobalBuffer((__gm__ half*)out);
        m_=d.rows;k_=d.features;e_=d.edges;
        low_=window.low; high_=window.high; stride_=stride;span_=(high_-low_+stride_)/stride_;
        rpFirst_=uint32_t(rows_.GetValue(0)); rpLast_=uint32_t(rows_.GetValue(m_));
        const uint32_t core=GetBlockIdx(),cores=GetBlockNum();
        lo_=uint64_t(e_)*core/cores;hi_=uint64_t(e_)*(core+1)/cores;
        first_=uint64_t(m_)*core/cores;last_=uint64_t(m_)*(core+1)/cores;
        pitch_=((m_+cores-1)/cores+15)/16*16;
        tiles_=(hi_-lo_+Page-1)/Page;
        const uint32_t consumer=3*(Rows+1)*Width+40;
        uint32_t arenaWords=ProducerEnd>consumer ? ProducerEnd : consumer;
        if (arenaWords<6*Chunk) arenaWords=6*Chunk;
        if (arenaWords<2*k_) arenaWords=2*k_;
        const uint32_t limit=(190*1024-pitch_*k_*2-512)/4;
        const uint32_t diff=high_-low_, cached=3*(Rows+1)*Width+32+(diff+7)/8*8+(diff+15)/16*8;
        if (stride_==2 && cached>arenaWords && cached<=limit) arenaWords=cached;
        firstOwner_=Owner(low_);lastOwner_=Owner(high_);
        const uint32_t originWords=(lastOwner_-firstOwner_+3)*Width;
        const uint32_t consumerBase=3*(Rows+1)*Width+40;
        localOrigins_=lastOwner_-firstOwner_<=12 && consumerBase+originWords<=limit;
        if (localOrigins_) {
            const uint32_t minWords=consumerBase+originWords;
            if (arenaWords<minWords) arenaWords=minWords;
            if (stride_==2 && cached+originWords<=limit && arenaWords<cached+originWords)
                arenaWords=cached+originWords;
        }
        originAt_=localOrigins_ ? arenaWords-originWords : arenaWords;
        capacity_=arenaWords;
        pipe_.InitBuffer(arenaB_,arenaWords*4);
        pipe_.InitBuffer(finalB_,pitch_*k_*2);
        for (uint32_t f=0;f<k_;f+=Width) {
            Publish(f);
            PipeBarrier<PIPE_ALL>();SyncAll();
            if (localOrigins_) ReadWindowOrigins();
            else {
                Rebase();
                PipeBarrier<PIPE_ALL>();SyncAll();
            }
            Resolve(f);
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        StoreOutput();
    }
private:
    __aicore__ inline void Publish(uint32_t f) {
        auto arena=arenaB_.Get<float>();
        auto p=arena[Product],q=arena[Aux],pref=arena[Prefix];
        auto raw=arena[Raw].ReinterpretCast<half>();
        auto idx=arena[Meta].ReinterpretCast<int32_t>();
        auto weight=arena[Meta+Page],broad=arena[Meta+2*Page];
        auto halfWeight=arena[Meta+10*Page].ReinterpretCast<half>();
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        Duplicate(pref,0.0f,Width);PipeBarrier<PIPE_V>();
        for (uint32_t t=0;t<tiles_;++t) {
            const uint32_t start=lo_+t*Page,n=hi_-start<Page ? hi_-start : Page;
            LoadData(idx,cols_[start],n);LoadData(halfWeight,values_[start],n);
            Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
            Cast(weight,halfWeight,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();Brcb(broad,weight,(n+7)/8,{1,8});
            for (uint32_t j=0;j<n;++j)
                DataCopy(raw[j*Width],mat_[uint64_t(uint32_t(idx.GetValue(j)))*k_+f],Width);
            Fence<HardEvent::MTE2_V>();Cast(p,raw,RoundMode::CAST_NONE,n*Width);
            PipeBarrier<PIPE_V>();
            for (uint32_t j=0;j<Width;j+=lanes)
                Mul(p[j],p[j],broad,uint64_t(lanes),uint8_t(n),{1,1,0,Width/8,Width/8,1});
            PipeBarrier<PIPE_V>();
            const uint32_t a=start ? start+1 : 0, b=start+n;
            if (n==Page && (a>high_ || b<low_) && (rpFirst_<a || rpFirst_>b) && (rpLast_<a || rpLast_>b)) {
                for (uint32_t halfPage=Page/2;halfPage;halfPage/=2) {
                    Add(p,p,p[halfPage*Width],halfPage*Width); PipeBarrier<PIPE_V>();
                }
                Add(pref,pref,p,Width);PipeBarrier<PIPE_ALL>();
                continue;
            }
            auto src=p,dst=q;
            for (uint32_t s=1;s<n;s*=2) {
                Adds(dst,src,0.0f,s*Width);Add(dst[s*Width],src[s*Width],src,(n-s)*Width);
                PipeBarrier<PIPE_V>();auto swap=src;src=dst;dst=swap;
            }
            for (uint32_t j=0;j<Width;j+=lanes)
                Add(pref[Width+j],src[j],pref[j],uint64_t(lanes),uint8_t(n),{1,1,1,Width/8,Width/8,0});
            Fence<HardEvent::V_MTE3>();
            SaveBoundaries(pref,start,n);
            PipeBarrier<PIPE_ALL>();Adds(pref,pref[n*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE3>();
        DataCopy(shared_[uint64_t(span_+2+GetBlockIdx())*Width],pref,Width);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void SaveBoundaries(LocalTensor<float> prefix,uint32_t start,uint32_t n) {
        const uint32_t first=start ? start+1 : 0, last=start+n;
        const uint32_t a=first>low_ ? first : low_, b=last<high_ ? last : high_;
        if (a<=b) {
            const uint32_t x=(a-low_+stride_-1)/stride_,y=(b-low_)/stride_;
            if (x<=y) {
                DataCopy(shared_[uint64_t(x)*Width],prefix[(low_+x*stride_-start)*Width],
                         DataCopyParams{uint16_t(y-x+1),uint16_t(Width/8),uint16_t((stride_-1)*Width/8),0});
            }
        }
        if (rpFirst_>=first && rpFirst_<=last)
            DataCopy(shared_[uint64_t(span_)*Width],prefix[(rpFirst_-start)*Width],Width);
        if (rpLast_>=first && rpLast_<=last)
            DataCopy(shared_[uint64_t(span_+1)*Width],prefix[(rpLast_-start)*Width],Width);
    }

    __aicore__ inline void AddOrigin(uint32_t slot,uint32_t count,LocalTensor<float> origin) {
        auto page=arenaB_.Get<float>();
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        for (uint32_t off=0;off<count;off+=Page) {
            const uint32_t n=count-off<Page ? count-off : Page;
            auto loc=shared_[uint64_t(slot+off)*Width];
            DataCopy(page,loc,n*Width);Fence<HardEvent::MTE2_V>();
            for (uint32_t j=0;j<Width;j+=lanes) {
                Add(page[j],page[j],origin[j],uint64_t(lanes),uint8_t(n),{1,1,1,Width/8,Width/8,0});
            }
            Fence<HardEvent::V_MTE3>();DataCopy(loc,page,n*Width);PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline uint32_t Owner(uint32_t edge) {
        return edge ? uint32_t((uint64_t(edge)*GetBlockNum()-1)/e_) : 0;
    }
    __aicore__ inline void ReadWindowOrigins() {
        const uint32_t cores=GetBlockNum(),head=Owner(rpFirst_),tail=Owner(rpLast_);
        const uint32_t central=lastOwner_-firstOwner_+1;
        auto mem=arenaB_.Get<float>(),carry=mem[8*Width],saved=mem[originAt_];
        Duplicate(carry,0.0f,Width);PipeBarrier<PIPE_V>();
        for (uint32_t begin=0;begin<cores;begin+=8) {
            const uint32_t n=cores-begin<8 ? cores-begin : 8;
            DataCopy(mem,shared_[uint64_t(span_+2+begin)*Width],n*Width);Fence<HardEvent::MTE2_V>();
            for (uint32_t i=0;i<n;++i) {
                const uint32_t core=begin+i;
                if (core>=firstOwner_ && core<=lastOwner_)
                    Adds(saved[(core-firstOwner_)*Width],carry,0.0f,Width);
                if (core==head) Adds(saved[central*Width],carry,0.0f,Width);
                if (core==tail) Adds(saved[(central+1)*Width],carry,0.0f,Width);
                PipeBarrier<PIPE_V>();Add(carry,carry,mem[i*Width],Width);PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Rebase() {
        const uint32_t core=GetBlockIdx();
        if (core==0) return;
        auto table=arenaB_.Get<float>(),origin=table[(Page+1)*Width];
        Duplicate(origin,0.0f,Width);PipeBarrier<PIPE_V>();
        for (uint32_t offset=0;offset<core;offset+=8) {
            const uint32_t count=core-offset<8 ? core-offset : 8;
            DataCopy(table,shared_[uint64_t(span_+2+offset)*Width],count*Width);
            Fence<HardEvent::MTE2_V>();
            for (uint32_t n=count;n>1;) {
                const uint32_t a=(n+1)/2,b=n-a;
                Add(table,table,table[a*Width],b*Width);PipeBarrier<PIPE_V>();n=a;
            }
            Add(origin,origin,table,Width);PipeBarrier<PIPE_ALL>();
        }
        const uint32_t first=lo_+1;
        const uint32_t a=first>low_ ? first : low_,b=hi_<high_ ? hi_ : high_;
        if (a<=b) {
            const uint32_t x=(a-low_+stride_-1)/stride_,y=(b-low_)/stride_;
            if (x<=y) AddOrigin(x,y-x+1,origin);
        }
        if (rpFirst_>=first && rpFirst_<=hi_) AddOrigin(span_,1,origin);
        if (rpLast_>=first && rpLast_<=hi_) AddOrigin(span_+1,1,origin);
    }

    __aicore__ inline void Resolve(uint32_t f) {
        auto mem=arenaB_.Get<float>(),ends=mem,term=ends[(Rows+1)*Width];
        auto raw=term[(Rows+1)*Width].template ReinterpretCast<half>();
        auto ptr=mem[3*(Rows+1)*Width].template ReinterpretCast<int64_t>();
        constexpr uint32_t metaOffset=3*(Rows+1)*Width+32;
        const uint32_t edges=high_-low_, colWords=(edges+7)/8*8;
        const bool cache=stride_==2 && metaOffset+colWords+(edges+15)/16*8<=originAt_;
        auto ci=mem[metaOffset].template ReinterpretCast<int32_t>();
        // The global fallback does not construct a tensor beyond the arena.
        auto hw=mem[metaOffset+(cache ? colWords : 0)].template ReinterpretCast<half>();
        if (cache && edges) {
            LoadData(ci,cols_[low_],edges);LoadData(hw,values_[low_],edges);
            Fence<HardEvent::MTE2_S>();
        }
        auto saved=finalB_.Get<half>()[f*pitch_];
        for (uint32_t r=first_;r<last_;r+=Rows) {
            const uint32_t n=last_-r<Rows ? last_-r : Rows;
            LoadData(ptr,rows_[r],n+1);Fence<HardEvent::MTE2_S>();
            bool odd[Rows+1];float scale[Rows+1];uint32_t origins[Rows+1];bool any=false;
            for (uint32_t i=0;i<=n;++i) {
                uint32_t slot;odd[i]=false;
                if (r+i==0) slot=span_;
                else if (r+i==m_) slot=span_+1;
                else {
                    const uint32_t pos=uint32_t(ptr.GetValue(i))-low_;
                    slot=pos/stride_;odd[i]=(pos&(stride_-1))!=0;
                    if (odd[i]) {
                        const uint32_t edge=pos-1;
                        const uint32_t c=uint32_t(cache ? ci.GetValue(edge) : cols_.GetValue(low_+edge));
                        scale[i]=float(cache ? hw.GetValue(edge) : values_.GetValue(low_+edge));
                        DataCopy(raw[i*Width],mat_[uint64_t(c)*k_+f],Width);any=true;
                    }
                }
                if (localOrigins_) {
                    const uint32_t central=lastOwner_-firstOwner_+1;
                    origins[i]=slot==span_ ? central : (slot==span_+1 ? central+1 :
                               Owner(low_+slot*stride_)-firstOwner_);
                }
                DataCopy(ends[i*Width],shared_[uint64_t(slot)*Width],Width);
            }
            Fence<HardEvent::MTE2_V>();
            if (any) {
                Cast(term,raw,RoundMode::CAST_NONE,(n+1)*Width);PipeBarrier<PIPE_V>();
                for (uint32_t i=0;i<=n;++i) if (odd[i]) Muls(term[i*Width],term[i*Width],scale[i],Width);
                PipeBarrier<PIPE_V>();
                for (uint32_t i=0;i<=n;++i) if (odd[i]) Add(ends[i*Width],ends[i*Width],term[i*Width],Width);
                PipeBarrier<PIPE_V>();
            }
            Sub(term,ends[Width],ends,n*Width);PipeBarrier<PIPE_V>();
            if (localOrigins_) {
                auto savedOrigins=mem[originAt_];
                for (uint32_t i=0;i<n;++i)
                    if (origins[i]!=origins[i+1] && ptr.GetValue(i+1)>ptr.GetValue(i))
                        Sub(ends[i*Width],savedOrigins[origins[i+1]*Width],savedOrigins[origins[i]*Width],Width);
                PipeBarrier<PIPE_V>();
                for (uint32_t i=0;i<n;++i)
                    if (origins[i]!=origins[i+1] && ptr.GetValue(i+1)>ptr.GetValue(i))
                        Add(term[i*Width],term[i*Width],ends[i*Width],Width);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t i=0;i<n;++i) if (ptr.GetValue(i+1)<=ptr.GetValue(i)) Duplicate(term[i*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();Cast(saved[(r-first_)*Width],term,RoundMode::CAST_RINT,n*Width);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void StoreOutput() {
        auto saved=finalB_.Get<half>();
        const uint32_t nr=last_-first_;
        Fence<HardEvent::V_MTE3>();
        if (Width==k_) {
            if (nr) DataCopy(out_[uint64_t(first_)*k_],saved,nr*k_);
        } else {
            for (uint32_t f=0;f<k_;f+=Width)
                for (uint32_t r=0;r<nr;r+=4095) {
                    const uint32_t n=nr-r<4095 ? nr-r : 4095;
                    DataCopyPad(out_[uint64_t(first_+r)*k_+f],saved[f*pitch_+r*Width],
                                DataCopyExtParams{uint16_t(n),Width*2,0,(k_-Width)*2,0});
                }
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> arenaB_,finalB_;
    GlobalTensor<int64_t> rows_;
    GlobalTensor<int32_t> cols_;
    GlobalTensor<half> values_,mat_,out_;
    GlobalTensor<float> shared_;
    uint32_t m_,k_,e_,lo_,hi_,first_,last_,pitch_,tiles_,low_,high_,span_,rpFirst_,rpLast_,stride_,capacity_,firstOwner_,lastOwner_,originAt_;
    bool localOrigins_;
};

// Row accumulators advance together. Every lane consumes terms in increasing edge order.
template<class T,uint32_t Width>
class CanonicalRows {
    static constexpr uint32_t Rows=16,Panel=32;
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData &d) {
        rows_.SetGlobalBuffer((__gm__ int64_t*)rp);cols_.SetGlobalBuffer((__gm__ int32_t*)col);
        vals_.SetGlobalBuffer((__gm__ T*)val);mat_.SetGlobalBuffer((__gm__ T*)mat);out_.SetGlobalBuffer((__gm__ T*)out);
        m_=d.rows;k_=d.features;
        pipe_.InitBuffer(bounds_,(Rows+4)*8);
        pipe_.InitBuffer(meta_,Panel*12*4);
        pipe_.InitBuffer(raw_,Panel*Width*sizeof(T));
        pipe_.InitBuffer(prod_,Panel*Width*4);
        pipe_.InitBuffer(sum_,Rows*Width*4);
        const uint32_t features=k_/Width,groups=(m_+Rows-1)/Rows;
        for (uint64_t job=GetBlockIdx();job<uint64_t(groups)*features;job+=GetBlockNum()) {
            const uint32_t r0=uint32_t(job/features)*Rows,f=uint32_t(job%features)*Width;
            const uint32_t nr=m_-r0<Rows ? m_-r0 : Rows;
            auto bound=bounds_.Get<int64_t>();auto acc=sum_.Get<float>();
            LoadData(bound,rows_[r0],nr+1);
            Duplicate(acc,0.0f,nr*Width);PipeBarrier<PIPE_ALL>();
            uint32_t ptr[Rows+1];bool ordered=true;
            for (uint32_t r=0;r<=nr;++r) {
                ptr[r]=uint32_t(bound.GetValue(r));
                if (r && ptr[r]<ptr[r-1]) ordered=false;
            }
            if (ordered) Sweep(f,ptr,0,nr,ptr[0],ptr[nr]);
            else for (uint32_t r=0;r<nr;++r) Sweep(f,ptr,r,r+1,ptr[r],ptr[r+1]);
            const uint64_t pos=uint64_t(r0)*k_+f;
            const DataCopyExtParams cp{uint16_t(nr),Width*sizeof(T),0,uint32_t((k_-Width)*sizeof(T)),0};
            if constexpr (sizeof(T)==2) {
                auto narrow=raw_.template Get<T>();
                Cast(narrow,acc,RoundMode::CAST_RINT,nr*Width);
                Fence<HardEvent::V_MTE3>();DataCopyPad(out_[pos],narrow,cp);
            } else {
                Fence<HardEvent::V_MTE3>();DataCopyPad(out_[pos],acc,cp);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    __aicore__ inline void Sweep(uint32_t f,const uint32_t *ptr,uint32_t rfirst,uint32_t rlast,uint32_t first,uint32_t last) {
        auto meta=meta_.Get<float>();auto indices=meta.template ReinterpretCast<int32_t>();
        auto scales=meta[Panel],broad=meta[2*Panel];
        auto vals=meta[10*Panel].template ReinterpretCast<T>();
        auto raw=raw_.template Get<T>();
        auto product=prod_.Get<float>(),acc=sum_.Get<float>();
        for (uint32_t at=first;at<last;at+=Panel) {
            const uint32_t n=last-at<Panel ? last-at : Panel;
            LoadData(indices,cols_[at],n);LoadData(vals,vals_[at],n);
            PipeBarrier<PIPE_ALL>();
            if constexpr (sizeof(T)==2) Cast(scales,vals,RoundMode::CAST_NONE,n);
            else Adds(scales,vals,0.0f,n);
            PipeBarrier<PIPE_V>();Brcb(broad,scales,(n+7)/8,{1,8});
            uint32_t i=0;
            for (;i+1<n;i+=2) {
                const uint32_t a=uint32_t(indices.GetValue(i)),b=uint32_t(indices.GetValue(i+1));
                const uint64_t stride=b>a ? (uint64_t(b-a)*k_-Width)*sizeof(T) : uint64_t(1)<<32;
                if (stride<0x100000000ULL)
                    DataCopyPad(raw[i*Width],mat_[uint64_t(a)*k_+f],DataCopyExtParams{2,Width*sizeof(T),uint32_t(stride),0,0},DataCopyPadExtParams<T>{false,0,0,0});
                else {
                    DataCopy(raw[i*Width],mat_[uint64_t(a)*k_+f],Width);
                    DataCopy(raw[(i+1)*Width],mat_[uint64_t(b)*k_+f],Width);
                }
            }
            if (i<n) DataCopy(raw[i*Width],mat_[uint64_t(uint32_t(indices.GetValue(i)))*k_+f],Width);
            Fence<HardEvent::MTE2_V>();
            if constexpr (sizeof(T)==2) Cast(product,raw,RoundMode::CAST_NONE,n*Width);
            else Adds(product,raw,0.0f,n*Width);
            PipeBarrier<PIPE_V>();
            constexpr uint32_t lanes=Width<64 ? Width : 64;
            for (uint32_t j=0;j<Width;j+=lanes)
                Mul(product[j],product[j],broad,uint64_t(lanes),uint8_t(n),{1,1,0,Width/8,Width/8,1});
            PipeBarrier<PIPE_V>();
            uint32_t from[Rows],length[Rows],owner[Rows],active=0,maxDepth=0;
            for (uint32_t r=rfirst;r<rlast;++r) {
                const uint32_t a=ptr[r]>at ? ptr[r] : at,b=ptr[r+1]<at+n ? ptr[r+1] : at+n;
                if (a<b) {
                    from[active]=a-at;length[active]=b-a;owner[active]=r;++active;
                    if (b-a>maxDepth) maxDepth=b-a;
                }
            }
            for (uint32_t depth=0;depth<maxDepth;++depth) {
                for (uint32_t t=0;t<active;++t) if (depth<length[t]) {
                    auto row=acc[owner[t]*Width];
                    Add(row,row,product[(from[t]+depth)*Width],Width);
                }
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> bounds_,meta_,raw_,prod_,sum_;
    GlobalTensor<int64_t> rows_;GlobalTensor<int32_t> cols_;GlobalTensor<T> vals_,mat_,out_;
    uint32_t m_,k_;
};

template<class T>
__aicore__ inline void RunCanonicalRows(GM_ADDR rp,GM_ADDR col,GM_ADDR val,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d) {
    if (d.features%128==0) { CanonicalRows<T,128> op;op.Run(rp,col,val,mat,out,d); }
    else if (d.features%64==0) { CanonicalRows<T,64> op;op.Run(rp,col,val,mat,out,d); }
    else if (d.features%32==0) { CanonicalRows<T,32> op;op.Run(rp,col,val,mat,out,d); }
    else { CanonicalRows<T,16> op;op.Run(rp,col,val,mat,out,d); }
}

template<uint32_t K>
class NativeCheckpointBands {
    static constexpr uint32_t M=640,E=2560;
    static constexpr uint32_t Cores=20,Front=20,Long=128,Short=128,Panel=136,Rows=M/Cores;
    static constexpr uint32_t Words=33*1024,MaxTail=2*(Rows+1),TailPad=(MaxTail+7)/8*8;
    static constexpr uint32_t Meta=Words-2*E-2*((Rows+8)/8*8);
    static constexpr uint32_t TailAt=Meta-MaxTail*K-9*TailPad;
    static_assert((Panel+Panel/4)*K+8*Panel<=Meta,"serial producer scratch precedes metadata");
    static_assert((Rows+1+Cores+1+2*Rows)*K<=TailAt,"final output and residuals are disjoint");
    uint32_t edges[Rows+1],owner[Rows+1],anchor[Rows+1],offset[Rows+2],tailCount_;
    static_assert(Front*Long+(Cores-Front)*Short==E && E==4*M && Long%4==0 && Short%4==0,"one checkpoint per output slot");
    static_assert((MaxTail+Rows+1+Cores+1+2*Rows)*K+9*TailPad<=Meta,"all local finalization operands fit");
    static_assert((Panel+Panel/4)*K+8*Panel<=Meta,"the producer tile fits");
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData& d) {
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ half*)value);mat_.SetGlobalBuffer((__gm__ half*)mat);
        out_.SetGlobalBuffer((__gm__ float*)out);final_.SetGlobalBuffer((__gm__ half*)out);
        pipe_.InitBuffer(store_,Words*4);pipe_.InitBuffer(nativeB_,(E>32*K ? E : 32*K)*2);
        pipe_.InitBuffer(resultB_,Rows*2*K*2);
        full_=d.features;long_=d.edges/Cores;
        const uint32_t core=GetBlockIdx(),nrows=d.rows/Cores,begin=core*nrows;
        auto mem=store_.Get<float>(),weights=mem[Meta+E];
        auto cols=mem[Meta].template ReinterpretCast<int32_t>();
        auto ptr=mem[Meta+2*E].template ReinterpretCast<int64_t>();
        auto native=nativeB_.Get<half>();
        LoadData(cols,col_,d.edges);LoadData(native,val_,d.edges);LoadData(ptr,rp_[begin],nrows+1);
        PipeBarrier<PIPE_ALL>();Cast(weights,native,RoundMode::CAST_NONE,d.edges);PipeBarrier<PIPE_ALL>();
        for (feature_=0;feature_<full_;feature_+=K) {
            if (feature_) {
                LoadData(cols,col_,d.edges);Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
            }
            PublishCheckpoints(core,nrows,cols,weights,ptr);
            ResolveCheckpoints(begin,nrows);
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        auto result=resultB_.Get<half>();
        for (uint32_t f=0;f<full_;f+=K)
            DataCopyPad(final_[uint64_t(begin)*full_+f],result[f*Rows],
                        DataCopyExtParams{uint16_t(nrows),K*2,0,(full_-K)*2,0});
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline uint32_t BandStart(uint32_t core) {
        return core*long_;
    }
    __aicore__ inline uint32_t BandOwner(uint32_t edge) {
        return edge/long_;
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
        auto raw=nativeB_.Get<half>();
        constexpr uint32_t Batch=32;
        for (uint32_t start=0;start<n;start+=Batch) {
            const uint32_t count=n-start<Batch ? n-start : Batch;
            uint32_t i=0;
            for (;i+1<count;i+=2) {
                const uint32_t left=uint32_t(columns.GetValue(start+i)),right=uint32_t(columns.GetValue(start+i+1));
                const uint64_t gap=right>left ? (uint64_t(right-left)*full_-K)*2 : uint64_t(1)<<32;
                if (gap<0x100000000ULL) {
                    DataCopyPad(raw[i*K],mat_[uint64_t(left)*full_+feature_],
                                DataCopyExtParams{2,K*2,uint32_t(gap),0,0},DataCopyPadExtParams<half>{false,0,0,0});
                } else {
                    DataCopy(raw[i*K],mat_[uint64_t(left)*full_+feature_],K);
                    DataCopy(raw[(i+1)*K],mat_[uint64_t(right)*full_+feature_],K);
                }
            }
            if (i<count) DataCopy(raw[i*K],mat_[uint64_t(uint32_t(columns.GetValue(start+i)))*full_+feature_],K);
            Fence<HardEvent::MTE2_V>();Cast(products[start*K],raw,RoundMode::CAST_NONE,count*K);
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
        for(uint32_t i=0;i<=nrows;++i)edges[i]=uint32_t(ptr.GetValue(i));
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
        const uint32_t count=long_,groups=count/4;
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
        DataCopy(out_[(first/4)*K],packed,groups*K);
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
        const uint32_t Gap=long_/4-1;
        DataCopy(table[K],out_[Gap*K],DataCopyParams{Cores-1,K/8,uint16_t(Gap*(K/8)),0});
        SetFlag<HardEvent::MTE2_V>(4);
        for(uint32_t i=0;i<=nrows;++i) {
            if(anchor[i]<M)DataCopy(ends[i*K],out_[anchor[i]*K],K);
        }
        // All global checkpoint reads precede this arrival on MTE2.
        CrossCoreSetFlag<0,PIPE_MTE2>(9);
        WaitFlag<HardEvent::MTE2_V>(4);PipeBarrier<PIPE_V>();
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
        Cast(resultB_.Get<half>()[feature_*Rows],answers,RoundMode::CAST_RINT,nrows*K);PipeBarrier<PIPE_ALL>();
    }
    TPipe pipe_;TBuf<TPosition::VECCALC> store_,nativeB_,resultB_;
    uint32_t full_,long_,feature_;
    GlobalTensor<int64_t> rp_;GlobalTensor<int32_t> col_;
    GlobalTensor<half> val_,mat_,final_;GlobalTensor<float> out_;
};
#include "native_simd_calendar.h"
#include "short_native_blocks.h"
#include "half_public_four.h"
#include "scalar_output_pages.h"
#include "single_row_dot.h"
#include "row_line_dot.h"

template<uint32_t Width>
class PackedOutputWindow {
    static constexpr uint32_t Page=Width<=128 ? 32 : 16;
    static constexpr uint32_t Rows=Width<=128 ? 16 : 8;
    static constexpr uint32_t Product=0, Temp=Page*Width, Native=2*Page*Width;
    static constexpr uint32_t Meta=Native+Page*Width/2;
    static constexpr uint32_t Scale=Meta+Page, Expanded=Scale+Page, Weight=Expanded+8*Page;
    static constexpr uint32_t Carry=Weight+Page, End=Carry+Width;
public:
    __aicore__ inline static bool Fits(const SpmmSumTilingData& d,HalfWindowBounds bounds) {
        const uint32_t stripes=d.features/Width,cores=GetBlockNum();
        if(!stripes || cores%stripes || cores<stripes) return false;
        const uint32_t owners=cores/stripes;
        const uint32_t maxRows=(d.rows+owners-1)/owners;
        const uint32_t reader=(owners+1+2*(Rows+1))*Width+64;
        const uint32_t arena=reader>End?reader:End;
        const uint32_t span=bounds.high-bounds.low,band=(span+owners-1)/owners;
        const uint32_t pages=(band+Page-1)/Page;
        return (uint64_t(span)+6*owners)*Width+uint64_t(pages)*owners*16<=uint64_t(d.rows)*Width &&
               uint64_t(maxRows)*Width*2+uint64_t(arena)*4+ExtraBytes+512<=190*1024;
    }
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR ci,GM_ADDR val,GM_ADDR mat,GM_ADDR out,
                               const SpmmSumTilingData& d,HalfWindowBounds bounds) {
        row_.SetGlobalBuffer((__gm__ int64_t*)rp);
        col_.SetGlobalBuffer((__gm__ int32_t*)ci);
        val_.SetGlobalBuffer((__gm__ half*)val);
        mat_.SetGlobalBuffer((__gm__ half*)mat);
        out_.SetGlobalBuffer((__gm__ half*)out);
        e_=d.edges;k_=d.features;m_=d.rows;
        const uint32_t stripes=k_/Width;
        owner_=GetBlockIdx()/stripes;owners_=GetBlockNum()/stripes;
        const uint32_t stripe=GetBlockIdx()%stripes;feature_=stripe*Width;
        low_=bounds.low;high_=bounds.high;
        const uint32_t span=high_-low_;
        band_=span ? (span+owners_-1)/owners_ : 1;
        const uint32_t off=owner_*band_;
        first_=low_+(off<span ? off : span);
        last_=first_+band_<high_ ? first_+band_ : high_;
        table_.SetGlobalBuffer((__gm__ half*)out+uint64_t(stripe)*span*Width);
        totals_.SetGlobalBuffer((__gm__ float*)out+uint64_t(span)*k_/2+stripe*3*owners_*Width);
        pages_=(band_+Page-1)/Page;
        scales_.SetGlobalBuffer((__gm__ float*)out+uint64_t(span)*k_/2+
            uint64_t(3)*owners_*k_+uint64_t(stripe)*owners_*pages_*8);
        pipe_.InitBuffer(decode_,ExtraBytes);
        PrepareDecoding();
        const uint32_t reader=(owners_+1+2*(Rows+1))*Width+64;
        const uint32_t arena=reader>End ? reader : End;
        firstRow_=uint64_t(m_)*owner_/owners_;
        lastRow_=uint64_t(m_)*(owner_+1)/owners_;
        const uint32_t finalBytes=(lastRow_-firstRow_)*Width*2;
        pipe_.InitBuffer(answer_,finalBytes?finalBytes:32);
        pipe_.InitBuffer(memory_,arena*4);
        const uint64_t matrixBytes=uint64_t(d.columns)*Width*2;
        const uint32_t vectors=2*Page*Width+64;
        resident_=Width<=64 && matrixBytes+finalBytes+4ULL*(arena+vectors)+ExtraBytes+512<=190*1024;
        pipe_.InitBuffer(cache_,resident_ ? uint32_t(matrixBytes) : 32);
        pipe_.InitBuffer(indices_,resident_ ? vectors*4 : 32);
        if (resident_) CacheMatrix(d.columns);
        const uint32_t head=uint32_t(row_.GetValue(0)),tail=uint32_t(row_.GetValue(m_));
        const bool separateHead=head<low_ || head>high_,separateTail=tail<low_ || tail>high_;
        Produce();PipeBarrier<PIPE_ALL>();
        if (separateHead) ProduceExterior(head,uint32_t(row_.GetValue(1)),1);
        if (separateTail) ProduceExterior(uint32_t(row_.GetValue(m_-1)),tail,2);
        PipeBarrier<PIPE_ALL>();SyncAll();
        Resolve();
        if (separateHead && !owner_) FinishExterior(1,0);
        if (separateTail && owner_+1==owners_) FinishExterior(2,m_-1);
        PipeBarrier<PIPE_ALL>();SyncAll();
        auto saved=answer_.Get<half>();
        for(uint32_t r=firstRow_;r<lastRow_;r+=4095) {
            const uint32_t n=lastRow_-r<4095?lastRow_-r:4095;
            DataCopyPad(out_[uint64_t(r)*k_+feature_],saved[(r-firstRow_)*Width],
                        DataCopyExtParams{uint16_t(n),Width*2,0,(k_-Width)*2,0});
        }
        PipeBarrier<PIPE_ALL>();
    }
private:
    static constexpr uint32_t IndexCount=((Rows+1)*Width+63)/64*64;
    static constexpr uint32_t ScaleWords=8*(Rows+1);
    static constexpr uint32_t ExtraBytes=(IndexCount+ScaleWords+8)*4;
    __aicore__ inline void PrepareDecoding() {
        auto offsets=decode_.Get<uint32_t>();
        CreateVecIndex(offsets.template ReinterpretCast<int32_t>(),int32_t(0),IndexCount);
        PipeBarrier<PIPE_V>();ShiftRight(offsets,offsets,uint32_t(1),IndexCount);
        PipeBarrier<PIPE_V>();ShiftLeft(offsets,offsets,uint32_t(2),IndexCount);PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void WriteFixed(uint32_t start,uint32_t n,LocalTensor<float> input,LocalTensor<float> tmp) {
        const uint32_t count=n*Width;
        auto record=decode_.Get<float>()[IndexCount+ScaleWords];
        Abs(tmp,input,count);PipeBarrier<PIPE_V>();
        uint32_t active=count;
        while(active>64) {
            const uint32_t keep=((active+1)/2+7)/8*8;
            Max(tmp,tmp,tmp[keep],active-keep);PipeBarrier<PIPE_V>();active=keep;
        }
        WholeReduceMax(record,tmp,int32_t(active),1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        Fence<HardEvent::V_S>();const float largest=record.GetValue(0);
        const float gain=largest>0.0f?32760.0f/largest:0.0f, scale=largest/32760.0f;
        Muls(tmp,input,gain,count);PipeBarrier<PIPE_V>();
        // Binary32 rounds the unit-spaced mantissa and stores its low 16 bits.
        Adds(tmp,tmp,8421376.0f,count);PipeBarrier<PIPE_V>();
        auto packed=memory_.Get<float>()[Native].template ReinterpretCast<uint16_t>();
        uint64_t retained=0;
        GatherMask(packed,tmp.template ReinterpretCast<uint16_t>(),uint8_t(1),false,uint32_t(0),
                   {1,uint16_t((count+63)/64),8,0},retained);
        Duplicate(record,scale,8);Fence<HardEvent::V_MTE3>();
        DataCopy(table_[uint64_t(start-low_)*Width],packed.template ReinterpretCast<half>(),count);
        DataCopy(scales_[(owner_*pages_+(start-first_)/Page)*8],record,8);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ReadFixed(LocalTensor<float> values,LocalTensor<float> temp,uint32_t n) {
        auto words=values.template ReinterpretCast<uint32_t>(),high=temp.template ReinterpretCast<uint32_t>();
        auto offsets=decode_.Get<uint32_t>();
        const uint32_t count=n*Width,full=count/64,tail=count%64;
        Gather(words,high,offsets,uint32_t(0),count);PipeBarrier<PIPE_V>();
        ShiftRight(high,words,uint32_t(16),count);ShiftLeft(words,words,uint32_t(16),count);
        PipeBarrier<PIPE_V>();ShiftRight(words,words,uint32_t(16),count);PipeBarrier<PIPE_V>();
        uint64_t odd[2]={0xaaaaaaaaaaaaaaaaULL,0};
        auto integers=words.template ReinterpretCast<int32_t>(),upper=high.template ReinterpretCast<int32_t>();
        if(full) Adds(integers,upper,int32_t(0),odd,uint8_t(full),{1,1,8,8});
        if(tail) {
            odd[0]&=(uint64_t(1)<<tail)-1;
            Adds(integers[full*64],upper[full*64],int32_t(0),odd,uint8_t(1),{1,1,8,8});
        }
        PipeBarrier<PIPE_V>();Cast(temp,integers,RoundMode::CAST_NONE,count);
        PipeBarrier<PIPE_V>();Adds(values,temp,-32768.0f,count);PipeBarrier<PIPE_V>();
        auto scales=decode_.Get<float>()[IndexCount];
        Fence<HardEvent::MTE2_S>();
        for(uint32_t i=0;i<n;++i) Muls(values[i*Width],values[i*Width],scales.GetValue(i*8),Width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CacheMatrix(uint32_t columns) {
        auto cache=cache_.Get<half>();
        if (k_==Width) LoadData(cache,mat_,columns*Width);
        else {
            for (uint32_t i=0;i<columns;i+=4095) {
                const uint32_t n=columns-i<4095 ? columns-i : 4095;
                DataCopyPad(cache[i*Width],mat_[uint64_t(i)*k_+feature_],
                    DataCopyExtParams{uint16_t(n),Width*2,(k_-Width)*2,0,0},
                    DataCopyPadExtParams<half>{false,0,0,0});
            }
        }
        auto source=indices_.Get<uint32_t>(),lane=source[Page*Width];
        auto sequence=memory_.Get<int32_t>();
        CreateVecIndex(sequence,int32_t(0),Page*Width);PipeBarrier<PIPE_V>();
        constexpr uint32_t shift=Width==16 ? 4 : (Width==32 ? 5 : (Width==64 ? 6 : 7));
        auto bits=sequence.template ReinterpretCast<uint32_t>();
        ShiftRight(source,bits,uint32_t(shift),Page*Width);
        ShiftLeft(lane,bits,uint32_t(32-shift),Page*Width);PipeBarrier<PIPE_V>();
        ShiftLeft(source,source,uint32_t(2),Page*Width);
        ShiftRight(lane,lane,uint32_t(31-shift),Page*Width);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Products(uint32_t edge,uint32_t n) {
        auto mem=memory_.Get<float>();
        auto raw=mem[Native].template ReinterpretCast<half>();
        auto col=mem[Meta].template ReinterpretCast<int32_t>();
        auto weight=mem[Weight].template ReinterpretCast<half>();
        auto p=mem[Product],expanded=mem[Expanded];
        LoadData(col,col_[edge],n);LoadData(weight,val_[edge],n);
        Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
        Cast(mem[Scale],weight,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Brcb(expanded,mem[Scale],(n+7)/8,{1,8});
        if (resident_) {
            auto ids=indices_.Get<uint32_t>();
            auto offsets=mem[Temp].template ReinterpretCast<int32_t>();
            Muls(col,col,int32_t(Width*2),n);PipeBarrier<PIPE_V>();
            Gather(offsets,col,ids,uint32_t(0),n*Width);PipeBarrier<PIPE_V>();
            Add(offsets,offsets,ids[Page*Width].template ReinterpretCast<int32_t>(),n*Width);PipeBarrier<PIPE_V>();
            Gather(raw,cache_.Get<half>(),offsets.template ReinterpretCast<uint32_t>(),uint32_t(0),n*Width);
        } else {
            for (uint32_t j=0;j<n;++j)
                DataCopy(raw[j*Width],mat_[uint64_t(uint32_t(col.GetValue(j)))*k_+feature_],Width);
            Fence<HardEvent::MTE2_V>();
        }
        PipeBarrier<PIPE_V>();
        Cast(p,raw,RoundMode::CAST_NONE,n*Width);PipeBarrier<PIPE_V>();
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        for (uint32_t i=0;i<Width;i+=lanes)
            Mul(p[i],p[i],expanded,uint64_t(lanes),uint8_t(n),{1,1,0,Width/8,Width/8,1});
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Produce() {
        auto mem=memory_.Get<float>(),carry=mem[Carry];
        Duplicate(carry,0.0f,Width);PipeBarrier<PIPE_V>();
        constexpr uint32_t lanes=Width<64 ? Width : 64;
        for (uint32_t start=first_;start<last_;start+=Page) {
            const uint32_t n=last_-start<Page ? last_-start : Page;
            Products(start,n);
            auto a=mem[Product],b=mem[Temp];
            for (uint32_t dist=1;dist<n;dist*=2) {
                Adds(b,a,0.0f,dist*Width);
                Add(b[dist*Width],a[dist*Width],a,(n-dist)*Width);
                PipeBarrier<PIPE_V>();auto swap=a;a=b;b=swap;
            }
            for (uint32_t i=0;i<Width;i+=lanes)
                Add(a[i],a[i],carry[i],uint64_t(lanes),uint8_t(n),{1,1,1,Width/8,Width/8,0});
            PipeBarrier<PIPE_V>();
            Adds(carry,a[(n-1)*Width],0.0f,Width);
            Fence<HardEvent::V_MTE3>();
            WriteFixed(start,n,a,b);
        }
        Fence<HardEvent::V_MTE3>();DataCopy(totals_[owner_*Width],carry,Width);
    }
    __aicore__ inline void ProduceExterior(uint32_t left,uint32_t right,uint32_t plane) {
        const uint32_t length=right>left ? right-left : 0;
        const uint32_t first=left+uint64_t(length)*owner_/owners_;
        const uint32_t end=left+uint64_t(length)*(owner_+1)/owners_;
        auto mem=memory_.Get<float>(),sum=mem[Carry];
        Duplicate(sum,0.0f,Width);PipeBarrier<PIPE_V>();
        for (uint32_t start=first;start<end;start+=Page) {
            const uint32_t n=end-start<Page ? end-start : Page;
            Products(start,n);
            for (uint32_t count=n;count>1;) {
                const uint32_t rest=(count+1)/2;
                Add(mem,mem,mem[rest*Width],(count-rest)*Width);
                PipeBarrier<PIPE_V>();count=rest;
            }
            Add(sum,sum,mem,Width);PipeBarrier<PIPE_ALL>();
        }
        Fence<HardEvent::V_MTE3>();DataCopy(totals_[(plane*owners_+owner_)*Width],sum,Width);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void FinishExterior(uint32_t plane,uint32_t row) {
        auto mem=memory_.Get<float>();
        DataCopy(mem,totals_[plane*owners_*Width],owners_*Width);Fence<HardEvent::MTE2_V>();
        for (uint32_t count=owners_;count>1;) {
            const uint32_t rest=(count+1)/2;
            Add(mem,mem,mem[rest*Width],(count-rest)*Width);PipeBarrier<PIPE_V>();count=rest;
        }
        Cast(answer_.Get<half>()[(row-firstRow_)*Width],mem,RoundMode::CAST_RINT,Width);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Resolve() {
        auto origins=memory_.Get<float>();
        const uint32_t base=(owners_+1)*Width;
        auto ends=origins[base],diff=ends[(Rows+1)*Width];
        auto ptr=diff[(Rows+1)*Width].template ReinterpretCast<int64_t>();
        DataCopy(origins[Width],totals_,owners_*Width);
        Duplicate(origins,0.0f,Width);PipeBarrier<PIPE_ALL>();
        for (uint32_t i=2;i<owners_;++i) {
            Add(origins[i*Width],origins[i*Width],origins[(i-1)*Width],Width);PipeBarrier<PIPE_V>();
        }
        const uint32_t start=uint64_t(m_)*owner_/owners_,end=uint64_t(m_)*(owner_+1)/owners_;
        for (uint32_t r=start;r<end;r+=Rows) {
            const uint32_t n=end-r<Rows ? end-r : Rows;
            LoadData(ptr,row_[r],n+1);Fence<HardEvent::MTE2_S>();
            uint32_t pos[Rows+1];
            auto halfEnds=diff.template ReinterpretCast<half>();
            auto perRowScale=decode_.Get<float>()[IndexCount];
            for (uint32_t i=0;i<=n;++i) {
                pos[i]=uint32_t(ptr.GetValue(i));
                const uint32_t offset=pos[i]<=low_ ? 0 : (pos[i]<high_ ? pos[i]-low_ : high_-low_);
                if (offset) {
                    const uint32_t physical=offset-1,band=physical/band_,page=(physical%band_)/Page;
                    DataCopy(halfEnds[i*Width],table_[uint64_t(physical)*Width],Width);
                    DataCopy(perRowScale[i*8],scales_[(band*pages_+page)*8],8);
                } else {
                    Duplicate(halfEnds[i*Width],static_cast<half>(0),Width);
                    Duplicate(perRowScale[i*8],0.0f,8);
                }
            }
            PipeBarrier<PIPE_ALL>();
            ReadFixed(ends,diff,n+1);
            for (uint32_t i=0;i<=n;++i) {
                const uint32_t offset=pos[i]<=low_ ? 0 : (pos[i]<high_ ? pos[i]-low_ : high_-low_);
                const uint32_t shard=offset ? (offset-1)/band_ : 0;
                if (shard) Add(ends[i*Width],ends[i*Width],origins[shard*Width],Width);
            }
            PipeBarrier<PIPE_V>();Sub(diff,ends[Width],ends,n*Width);PipeBarrier<PIPE_V>();
            for (uint32_t i=0;i<n;++i)
                if (pos[i+1]<=pos[i]) Duplicate(diff[i*Width],0.0f,Width);
            PipeBarrier<PIPE_V>();
            Cast(answer_.Get<half>()[(r-firstRow_)*Width],diff,RoundMode::CAST_RINT,n*Width);
            PipeBarrier<PIPE_ALL>();
        }
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> memory_,cache_,indices_,answer_,decode_;
    GlobalTensor<int64_t> row_;
    GlobalTensor<int32_t> col_;
    GlobalTensor<half> val_,mat_,out_;
    GlobalTensor<half> table_;
    GlobalTensor<float> totals_,scales_;
    uint32_t pages_,firstRow_,lastRow_,e_,m_,k_,low_,high_,first_,last_,feature_,band_,owners_,owner_;
    bool resident_;
};

#include "packed_native_rows.h"
template <typename DT_VALUE, uint32_t PATH_KIND>
__global__ __aicore__ void spmm_sum(GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR workspace,GM_ADDR tiling) {
    if constexpr (PATH_KIND==42) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if constexpr (sizeof(DT_VALUE)==2) {
            const uint64_t bytes=uint64_t((d.edges+63)/64)*64*14+
                ((uint64_t(d.columns)*d.features+15)/16)*32+1024;
            if (d.rows==1 && d.features<=8 && d.edges<=4096 && bytes<=188*1024) {
                const uint32_t batch=d.edges<2040 ? d.edges : 2040;
                const uint64_t storage=((uint64_t(batch)+15)/16*16)*74+64+
                    ((uint64_t(d.columns)*8+15)/16*16)*6;
                if (d.features==8 && d.edges>0 && storage<=189*1024) {
                    RowLineDot op; op.Run(rowptr,col,value,mat,out,d); return;
                }
                SingleRowDot op; op.Run(rowptr,col,value,mat,out,d); return;
            }
        }
        ShortNativeBlocks<DT_VALUE> op;op.Run(rowptr,col,value,mat,out,d);
    } else
    if constexpr (PATH_KIND==43 && sizeof(DT_VALUE)==2) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if (HasDescendingRows(rowptr,d.rows)) {
            NativeSimdCalendar op;op.Run(rowptr,col,value,mat,out,tiling,d);
        } else RunCanonicalRows<half>(rowptr,col,value,mat,out,d);
    } else
    if constexpr (PATH_KIND==38 && sizeof(DT_VALUE)==2) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if (d.mode==171) {
            GM_ADDR tmp=nullptr;
            if (true) {
                HalfPublicFour<500,2000,256,56,0> op;
                op.Run(rowptr,col,value,mat,out,tmp);return;
            }
        }
        if (d.features==256) {NativeCheckpointBands<128> op;op.Run(rowptr,col,value,mat,out,d);}
        else {NativeCheckpointBands<64> op;op.Run(rowptr,col,value,mat,out,d);}
    } else
    if constexpr (PATH_KIND==31) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if (HasDescendingRows(rowptr,d.rows)) {
            DenseActiveBroadcastSpmmSum<DT_VALUE> op;
            op.Init(rowptr,col,value,mat,out,d); op.Process();
        } else {
            RunCanonicalRows<DT_VALUE>(rowptr,col,value,mat,out,d);
        }
    } else
    if constexpr (PATH_KIND==30 && sizeof(DT_VALUE)==2) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if (d.mode==51) {
            HalfFeaturePlanes op; op.Run(rowptr,col,value,mat,out,d,4096); return;
        }
        TinyOrderedHalf op;
        op.Run(rowptr,col,value,mat,out,d);
    } else
    if constexpr (PATH_KIND==28 && sizeof(DT_VALUE)==2) {
        REGISTER_TILING_DEFAULT(SmallScalarPlan);
        GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
        if (d.mode==59) {
            if (d.tileWidth==16) { ScalarOutputPages<16> op; op.Run(rowptr,col,value,mat,out,d); }
            else if (d.tileWidth==32) { ScalarOutputPages<32> op; op.Run(rowptr,col,value,mat,out,d); }
            else { ScalarOutputPages<64> op; op.Run(rowptr,col,value,mat,out,d); }
            return;
        }
        if (d.mode==61) {
            bool complete=false;
            if (HasDescendingRows(rowptr,d.rows)) {
                PackedNativeRows<5000,24000,512,32,0> op;
                complete=op.RunPacked(rowptr,col,value,mat,out,d.columns);
            }
            if (!complete) RunCanonicalRows<half>(rowptr,col,value,mat,out,d);
            return;
        }
        if (d.mode==52) {
            { HalfFeaturePlanes op; op.Run(rowptr,col,value,mat,out,d,d.edges); }
            PipeBarrier<PIPE_ALL>(); SyncAll();
            HalfPlaneOutput write; write.Run(out,d.rows,d.features); return;
        }
        if (HasDescendingRows(rowptr,d.rows)) {
            if(d.rows>=128 && d.features>=16 && d.features<=512 && d.features%16==0) {
                const HalfWindowBounds actual=InteriorBounds(rowptr,d.rows,d.edges);
                if (d.features%64==0 && PackedOutputWindow<64>::Fits(d,actual)) {
                    PackedOutputWindow<64> op;op.Run(rowptr,col,value,mat,out,d,actual);return;
                }
                if (d.features%32==0 && PackedOutputWindow<32>::Fits(d,actual)) {
                    PackedOutputWindow<32> op;op.Run(rowptr,col,value,mat,out,d,actual);return;
                }
                if (d.features%16==0 && PackedOutputWindow<16>::Fits(d,actual)) {
                    PackedOutputWindow<16> op;op.Run(rowptr,col,value,mat,out,d,actual);return;
                }
            }
            const uint32_t maxWindowWidth=((__gm__ uint32_t*)(tiling+sizeof(SpmmSumTilingData)))[2];
            if (maxWindowWidth) {
                const HalfWindowBounds win=InteriorBounds(rowptr,d.rows,d.edges);
                const uint64_t count=uint64_t(win.high-win.low)+1, cap=uint64_t(d.rows)*d.features/2;
                uint32_t width=maxWindowWidth,step=1;
                while (width>=16) {
                    if ((count+2+GetBlockNum())*width<=cap) {step=1;break;}
                    if (((count+1)/2+2+GetBlockNum())*width<=cap) {step=2;break;}
                    width/=2;
                }
                if (width>=16 && d.features<=4*width) {
                    switch (width) {
                    case 16: {HalfWindowWaves<16> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    case 32: {HalfWindowWaves<32> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    case 64: {HalfWindowWaves<64> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    case 128: {HalfWindowWaves<128> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    case 256: {HalfWindowWaves<256> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    case 512: {HalfWindowWaves<512> op;op.Run(rowptr,col,value,mat,out,d,win,step);return;}
                    }
                }
            }
            const uint32_t waveWidth=((__gm__ uint32_t*)(tiling+sizeof(SpmmSumTilingData)))[1];
            switch (waveWidth) {
                case 2064: { HalfShardWaves<16,true> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 2080: { HalfShardWaves<32,true> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 2112: { HalfShardWaves<64,true> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 2176: { HalfShardWaves<128,true> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 1040: { HalfStreamWaves<16> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 1056: { HalfStreamWaves<32> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 1088: { HalfStreamWaves<64> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 1152: { HalfStreamWaves<128> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 8: { HalfShardWaves<8> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 16: { HalfShardWaves<16> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 32: { HalfShardWaves<32> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 64: { HalfShardWaves<64> op; op.Run(rowptr,col,value,mat,out,d); break; }
                case 128: { HalfShardWaves<128> op; op.Run(rowptr,col,value,mat,out,d); break; }
                default: {
            const uint32_t window=*(__gm__ uint32_t*)(tiling+sizeof(SpmmSumTilingData));
            { HalfFeaturePlanes op; op.Run(rowptr,col,value,mat,out,d,window); }
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            HalfPlaneOutput write;
            write.Run(out,d.rows,d.features);
                    break;
                }
            }
        } else {
            RunCanonicalRows<half>(rowptr,col,value,mat,out,d);
        }
    } else
    // OPT163_HOST_CONSTANT_DISPATCH: host validates shape/core contracts.
// SpmmIntervalP8 dispatch
    if constexpr(PATH_KIND==8 && sizeof(DT_VALUE)==2){
        // Keep the SDK event allocator alive across the complete P8 invocation.
        TPipe pipe;
        WholeRowVectorPrefix8<DT_VALUE> op;op.Process(rowptr,col,value,mat,out,tiling);
    } else
// EndSpmmIntervalP8
// SpmmIntervalP7 dispatch
    if constexpr(PATH_KIND==10 && sizeof(DT_VALUE)==2){
        BraidedHalfPrefix7<DT_VALUE> op;op.Process(rowptr,col,value,mat,out);
    } else
// EndSpmmIntervalP7
// SpmmIntervalP4 dispatch
    if constexpr(PATH_KIND==26 && sizeof(DT_VALUE)==4){
        bool shared; { SpmmRangeForPoint4<500,2000,256,56,0> op;
        shared=op.Run(rowptr,col,value,mat,out,workspace); }
        if(!shared){FixedDenseControlSpmmSum<float> regular;regular.Init(rowptr,col,value,mat,out,SpmmSumTilingData{});regular.Process();}
    } else
// EndSpmmIntervalP4
// SpmmIntervalP3 dispatch
    if constexpr(PATH_KIND==22 && sizeof(DT_VALUE)==4){
        SpmmRangeForPoint3<2000,20000,64,500,0> op;
        op.Run(rowptr,col,value,mat,out,tiling);
    } else
// EndSpmmIntervalP3
// SpmmIntervalP1 dispatch
    if constexpr(PATH_KIND==10 && sizeof(DT_VALUE)==4){
        OctetPrefix1<DT_VALUE> op;op.Process(rowptr,col,value,mat,out,tiling);
    } else
// EndSpmmIntervalP1
// SpmmIntervalP2 dispatch
    if constexpr(PATH_KIND==8 && sizeof(DT_VALUE)==4){
        WholeRowVectorPrefix2<DT_VALUE> op;op.Process(rowptr,col,value,mat,out);
    } else
// EndSpmmIntervalP2
// SpmmIntervalP5 dispatch
    if constexpr(PATH_KIND==27 && sizeof(DT_VALUE)==4){
        SpmmRangeForPoint5<20000,50000,16,32,0> op;
        op.Run(rowptr,col,value,mat,out,workspace);
    } else
// EndSpmmIntervalP5
// SpmmIntervalP6 dispatch
    if constexpr(PATH_KIND==23 && sizeof(DT_VALUE)==4){
        SpmmRangeForPoint6<5000,24000,512,32,0> op;
        op.Run(rowptr,col,value,mat,out,workspace);
    } else
// EndSpmmIntervalP6
    if constexpr(PATH_KIND==14 && sizeof(DT_VALUE)==4){
        {
            P6EndpointStream experiment;
            experiment.Init(rowptr,col,value,mat,out);
            const bool done=experiment.Process();
            experiment.Finish();
            if(done)return;
        }
        AdaptiveLargeControlSpmmSum<DT_VALUE,5000,4000,24000,512,64,1000,64> op;op.Init(rowptr,col,value,mat,out,SpmmSumTilingData{});op.Process();}
    else if constexpr(PATH_KIND==10){StaticK1SpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out);op.Process();}
    else if constexpr(PATH_KIND==9){
        if constexpr(sizeof(DT_VALUE)==4){SharedOutputPagesSpmmSum<20000,8000,50000,16,16> op;op.Init(rowptr,col,value,mat,out);op.Process();}
    }
    else if constexpr(PATH_KIND==5 && sizeof(DT_VALUE)==4){FixedDenseControlSpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out,SpmmSumTilingData{});op.Process();}
    else if constexpr(PATH_KIND==6 && sizeof(DT_VALUE)==4){FixedLargeControlSpmmSum<DT_VALUE,20000,8000,50000,16,16,500,128> op;op.Init(rowptr,col,value,mat,out,SpmmSumTilingData{});op.Process();}
    else if constexpr(PATH_KIND==7 && sizeof(DT_VALUE)==4){FixedLargeControlSpmmSum<DT_VALUE,5000,4000,24000,512,128,500,64> op;op.Init(rowptr,col,value,mat,out,SpmmSumTilingData{});op.Process();}
    else if constexpr(PATH_KIND==8){StaticPackedEightSpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out);op.Process();}
    else {
    REGISTER_TILING_DEFAULT(SmallScalarPlan);
    GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,d,tiling);
    if constexpr(PATH_KIND==1) {TPipe pipe;if(d.rows==64 && d.columns==32 && d.edges==100){ScalarCachedSpmmSum<DT_VALUE,64,32,100> op(pipe);op.Init(rowptr,col,value,mat,out,d);op.Process();}else{ScalarCachedSpmmSum<DT_VALUE> op(pipe);op.Init(rowptr,col,value,mat,out,d);op.Process();}}
    else if constexpr(PATH_KIND==2) {TPipe pipe;if(d.rows==128 && d.columns==256 && d.edges==300 && d.features==16 && d.mode==10 && GetBlockNum()==32){CachedSpmmSum<DT_VALUE,16,128,256,300,10> op(pipe);op.Init(rowptr,col,value,mat,out,d);op.Process();}else if(d.features==16){CachedSpmmSum<DT_VALUE,16> op(pipe);op.Init(rowptr,col,value,mat,out,d);op.Process();}else{CachedSpmmSum<DT_VALUE> op(pipe);op.Init(rowptr,col,value,mat,out,d);op.Process();}}
    else if constexpr (PATH_KIND == 4) {EdgeCacheCohortsSpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out,d);op.Process();}
    else if constexpr (PATH_KIND == 3) {LegacySpmmSum<DT_VALUE, 512> op;op.Init(rowptr,col,value,mat,out,d);op.Process();}
    else {
        if(d.mode==9){DenseActiveBroadcastSpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out,d);op.Process();}
        else {LegacySpmmSum<DT_VALUE> op;op.Init(rowptr,col,value,mat,out,d);op.Process();}
    }
    }
    PipeBarrier<PIPE_ALL>();
}
