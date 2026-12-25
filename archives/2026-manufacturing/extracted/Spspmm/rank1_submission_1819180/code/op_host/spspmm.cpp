// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/spspmm_tiling.h"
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

#include "../op_kernel/tiling_key_spspmm.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto *a = context->GetRequiredInputTensor(1);
        auto *b = context->GetRequiredInputTensor(3);
        const auto *attrs = context->GetAttrs();
        int64_t m = *attrs->GetInt(0), k = *attrs->GetInt(1), n = *attrs->GetInt(2);
        if (m < 1 || k < 1 || n < 1 || m > 10000000 || k > 10000000 || n > 10000000 || m*n > SpspmmPolicy::MaxOutput || a->GetDataType() != b->GetDataType()) return ge::GRAPH_FAILED;
        auto *t = context->GetTilingData<SpspmmTilingData>();
        t->m=m; t->k=k; t->n=n; t->e1=a->GetShapeSize(); t->e2=b->GetShapeSize(); t->u=m*n;
        using namespace SpspmmPolicy;
        if(t->e1>INT32_MAX || t->e2>INT32_MAX ||
           (a->GetDataType()!=ge::DT_FLOAT && a->GetDataType()!=ge::DT_FLOAT16))return ge::GRAPH_FAILED;
        const bool fp32=a->GetDataType()==ge::DT_FLOAT;
        const uint64_t rowScratch=(8*n+4*(m+k+t->e1+t->e2)+31)&~31ULL;
        const bool residentLayout=m<=RowCapacity && k<=InnerCapacity && n<=ColumnStride;
        uint32_t ALGORITHM=Generic,blocks=1;
        const uint64_t outputBytes=t->u*2*sizeof(int64_t);
        if(!fp32 && m<=16 && k<=16 && n<=16 && t->e1>=1 && t->e1<=16 && t->e2>=1 && t->e2<=16){
            ALGORITHM=TinyElementwiseFp16; blocks=1;
        }else if(m<=SmallExtent && k<=SmallExtent && n<=SmallExtent && t->e1<=256 && t->e2<=256){
            if(t->e1>=1 && t->e2>=1 && t->u>=2144){
                ALGORITHM=fp32?ResidentSparseDirect:SmallOwnerJoin; blocks=4;
            }else{
                ALGORITHM=fp32?SmallRowsGather:SmallHalfCounted; blocks=16;
            }
        }else if(m<=SetExtent && k<=SetExtent && n<=SetExtent && t->e1<=1024 && t->e2<=1024 && t->u<=65536 && rowScratch<=UbBytes){
            if(t->e1>=1 && t->e2>=1 && t->u>=4096 && (t->u&15)==0){
                ALGORITHM=fp32?ParallelQuantileSet:HalfSparsePacketSet; blocks=5;
            }else{
                ALGORITHM=PartialSet; blocks=8;
            }
        }else if(residentLayout && t->e1>0 && t->e2>0){
            const uint64_t aGroups=(m+RowsPerTask-1)/RowsPerTask,bGroups=(k+RowsPerTask-1)/RowsPerTask;
            if(!fp32 && t->e1<=512 && t->e2<=512 && t->u>=16384){
                ALGORITHM=SingleJoinSparseFp16; blocks=20;
            }else if(!fp32 && t->e1<=128 && t->e2<=32768 && outputBytes>=BitmapWorkspace){
                ALGORITHM=SkewedVecJoinFp16; blocks=20;
            }else if(t->e1<=BitmapEntries && t->e2<=BitmapEntries && outputBytes>=BitmapWorkspace){
                ALGORITHM=fp32?ResidentBitmap:BalancedShortRowFp16; blocks=20;
            }else if(t->e1<=SparseEntriesA && t->e2<=SparseEntriesB && outputBytes>=SparseWorkspace){
                ALGORITHM=fp32?ResidentSparse:AsymmetricShortRowFp16; blocks=20;
            }else if(t->e1<=aGroups*CompactEntriesPerTask && t->e2<=bGroups*CompactEntriesPerTask &&
                     outputBytes>=OutputLayout<CompactEntriesPerTask>::bytes){
                ALGORITHM=fp32?CompactGroupedSpGEMM:DenseGroupedFp16; blocks=36;
            }else if(t->e1<=aGroups*WideEntriesPerTask && t->e2<=bGroups*WideEntriesPerTask &&
                     t->e1%8==0 && t->e2%8==0 && outputBytes>=OutputLayout<WideEntriesPerTask>::bytes){
                ALGORITHM=fp32?VectorWideUniquePreparation:WideAsymmetricGroupedFp16; blocks=36;
            }
        }
        uint32_t DT_VALUEA=static_cast<uint32_t>(a->GetDataType());
        ASCENDC_TPL_SEL_PARAM(context,DT_VALUEA,ALGORITHM);
        context->SetBlockDim(blocks);
        if (ALGORITHM == ParallelQuantileSet || ALGORITHM == HalfSparsePacketSet || ALGORITHM == TinyElementwiseFp16 || (ALGORITHM >= BalancedShortRowFp16 && ALGORITHM <= SkewedVecJoinFp16 && ALGORITHM != SingleJoinSparseFp16)) { context->SetScheduleMode(1); context->SetNeedAtomic(false); } else if (ALGORITHM == SingleJoinSparseFp16) { context->SetNeedAtomic(false); }
        context->GetWorkspaceSizes(1)[0]=0;
        return ge::GRAPH_SUCCESS;
    }

}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        auto *attrs=context->GetAttrs();
        int64_t m=*attrs->GetInt(0), n=*attrs->GetInt(2);
        if(m<1 || n<1 || m>10000000 || n>10000000 || m*n>SpspmmPolicy::MaxOutput) return GRAPH_FAILED;
        auto *index=context->GetOutputShape(0); index->SetDimNum(2); index->SetDim(0,2); index->SetDim(1,m*n);
        auto *value=context->GetOutputShape(1); value->SetDimNum(1); value->SetDim(0,m*n);
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, DT_INT64);
        context->SetOutputDataType(1, context->GetInputDataType(1));
        return GRAPH_SUCCESS;
    }

}  // namespace ge

namespace ops {
    class Spspmm : public OpDef {
    public:
        explicit Spspmm(const char *name) : OpDef(name) {
            this->Input("indexA")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("valueA")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("indexB")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("valueB")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("indexC")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("valueC")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("m").AttrType(OPTIONAL).Int(64);
            this->Attr("k").AttrType(OPTIONAL).Int(64);
            this->Attr("n").AttrType(OPTIONAL).Int(64);
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            OpAICoreConfig aicCfg;
            aicCfg.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(false).DynamicFormatFlag(false);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b", aicCfg);
        }
    };
    OP_ADD(Spspmm);
}  // namespace ops
