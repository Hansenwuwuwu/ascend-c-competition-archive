#undef L2_CACHE_HINT
#include "kernel_operator.h"
#include "segment_min_csr_tiling.h"
#include "tiling_key_segment_min_csr.h"
using namespace AscendC;
#include "sm_common.h"
#include "p1_a0008.h"
#include "p2_a0014.h"
#include "p7_a0025.h"
#include "p8_a0033.h"
#include "b21_fp16_small.h"
#include "p3_ub_st.h"
#include "ub_rmq_32.h"
#include "ub_rmq_8.h"
#undef S8B
#include "ub_rmq_8_fp16.h"
#undef S8U
#include "p6_wide64.h"
#include "fallback_buckets.h"
#include "fp16_k1_zero_ws.h"
#include "b25_fp16_small_ub.h"
#include "b25_fp16_ub_st.h"
#include "sm_mono_fp16.h"
#include "b28_fp16_zero_ws.h"
AI U32 OrderedFloat(U32 bits){KE sign=0x80000000U;CU magnitude=bits&(sign-1);R(bits&sign)!=0?sign-magnitude:sign+magnitude;}AIN V RunScalarFallback(GA src,GA indptr,GA out,GA argOut,K_ TD_&t){GT_<U32>input,output;GT_<I64>ptr,argument;input.SGB(GW(src),U64(t.edges)*t.width);output.SGB(GW(out),U64(t.rows)*t.width);ptr.SGB(RG(I64,indptr),t.rows+1);argument.SGB(RG(I64,argOut),U64(t.rows)*t.width);CU block=BI();CU first=U64(t.rows)*block/BN();CU last=U64(t.rows)*(block+1)/BN();KE magnitudeMask=0x7fffffffU;KE infinity=0x7f800000U;FU row=first;row<last;++row){CL begin=ptr.GetValue(row);CL end=ptr.GetValue(row+1);FU col=0;col<t.width;++col){I64 winner=t.edges;U32 best=0;if(begin<end){winner=begin;best=input.GetValue(U64(begin)*t.width+col);if((best&magnitudeMask)<=infinity){for(I64 edge=begin+1;edge<end;++edge){CU value=input.GetValue(U64(edge)*t.width+col);if((value&magnitudeMask)<=infinity&&OrderedFloat(value)<OrderedFloat(best)){winner=edge;best=value;}}}}CQ index=U64(row)*t.width+col;output.SetValue(index,best);argument.SetValue(index,winner);}}}template <typename DT_SRC, uint32_t SPLIT>
__global__ __aicore__ void segment_min_csr(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR arg_out, GM_ADDR workspace, GM_ADDR tiling)
{
IC((SPLIT==12||SPLIT==14)&&!IsSameType<DT_SRC,F16>::value){ICP(8);}E_ IC(SPLIT==15||((SPLIT==12||SPLIT==13||SPLIT==14)&&IsSameType<DT_SRC,F16>::value)){ICP(7);}E_ IC(SPLIT==13&&!IsSameType<DT_SRC,F16>::value){ICP(6);}REGISTER_TILING_DEFAULT(SegmentMinCsrTilingData);IC(SPLIT==10){IC(IsSameType<DT_SRC,F16>::value){sm_b25_small::RunSmallUb(src,indptr,out,arg_out,tiling);}E_{sm_p1::ProcessSmallCol1(src,indptr,out,arg_out,tiling);}}E_ IC(SPLIT==11){sm_p2::ProcessSingleEdgeFp32(src,indptr,out,arg_out,tiling);}E_ IC(SPLIT==8){ISS();sm_p7::RunHalf8PackedFold(src,indptr,out,arg_out,tiling);}E_ IC(SPLIT==9){ISS();sm_p8::RunHalf16CleanVcmin(src,indptr,out,arg_out,tiling);}E_ IC(SPLIT==7){sm_b21::RunHalfSmall(src,indptr,out,arg_out,tiling);}E_{GET_TILING_DATA_WITH_STRUCT(SegmentMinCsrTilingData,tiling_data,tiling);IC(SPLIT==0){segment_min_fallback::RunTiny<DT_SRC>(src,indptr,out,arg_out,tiling_data);}E_ IC(SPLIT<=5){AscendC::SetSysWorkspaceForce(workspace);GA userWs=AscendC::GetUserWorkspace(workspace);segment_min_fallback::RunMixed<DT_SRC,SPLIT>(src,indptr,out,arg_out,userWs,tiling_data);}E_ IC(SPLIT==6){ICP(2);ISS();sm_fp16_k1::RunFp16K1ZeroWs(src,indptr,out,arg_out,tiling_data);}E_ IC(SPLIT==15&&IsSameType<DT_SRC,F16>::value){b28::RunBucket28(src,indptr,out,arg_out,workspace,tiling_data);}E_ IC(SPLIT==14&&IsSameType<DT_SRC,F16>::value){SegmentMinUbRmq8Fp16 op;if(!op.Run(src,indptr,out,arg_out,workspace,tiling_data)){SegmentMinUbRmq8Fp16::RunExactFallback(src,indptr,out,arg_out,tiling_data);}}E_{B_ completed;IC(SPLIT==12){IC(IsSameType<DT_SRC,F16>::value){if(tiling_data.rows>=40U&&sm_mono_fp16::CMZS_(RC<K_ GMP I64*>(indptr),tiling_data.rows,tiling_data.edges,(tiling_data.edges/10U>2048U)?(tiling_data.edges/10U):2048U)){ISS();sm_mono_fp16::RunMonotoneAligned<16U>(src,indptr,out,arg_out,tiling_data.rows,tiling_data.edges);completed=T_;}E_{sm_b25::SegmentMinB25Fp16<T_>op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}}E_{SegmentMinP3UbSparseTable op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}}E_ IC(SPLIT==13){IC(IsSameType<DT_SRC,F16>::value){
sm_b25::SegmentMinB25Fp16<F_>op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}E_{SegmentMinUbRmq32 op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}}E_ IC(SPLIT==14){SegmentMinUbRmq8<512,16,T_,64,2>op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}E_{SA(SPLIT==15);SegmentMinP6Wide64 op;completed=op.Run(src,indptr,out,arg_out,tiling_data);}if(!completed){IC(IsSameType<DT_SRC,F16>::value){sm_b25::RunExactFp16Fallback(src,indptr,out,arg_out,tiling_data);}E_{RunScalarFallback(src,indptr,out,arg_out,tiling_data);}}}}}
#if !defined(ASCENDC_CPU_DEBUG)
namespace AscendC{AAI V NoOpSysWorkspace(){}AAI GA NoOpUserWorkspace(GA ws){R ws;}AAI V NoOpClearWorkspace(){}}
#define SetSysWorkspaceForce(...) NoOpSysWorkspace()
#define GetUserWorkspace(ws) NoOpUserWorkspace(ws)
#define clearWorkspace(...) NoOpClearWorkspace()
#endif
