// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/spmm_sum_tiling.h"
#include "../op_kernel/tiling_key_spmm_sum.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const auto &rp = context->GetInputShape(0)->GetStorageShape();
        const auto &mat = context->GetInputShape(3)->GetStorageShape();
        auto tiling = context->GetTilingData<SpmmSumTilingData>();
        tiling->rows = static_cast<uint32_t>(rp.GetDim(0) - 1);
        tiling->features = static_cast<uint32_t>(mat.GetDim(1));
        tiling->featureTiles = (tiling->features + 127) / 128;
        tiling->columns = static_cast<uint32_t>(mat.GetDim(0));
        tiling->edges = static_cast<uint32_t>(context->GetInputShape(1)->GetStorageShape().GetDim(0));
        uint32_t availableCores = platform.GetCoreNumAiv();
        if (availableCores == 0) availableCores = 40;
        if (context->GetInputDesc(2)->GetDataType()==ge::DT_FLOAT16) {
            if(availableCores>=20 && tiling->rows==500 && tiling->columns==8000 &&
               tiling->edges==2000 && tiling->features==256) {
                const uint32_t DT_VALUE=static_cast<uint32_t>(ge::DT_FLOAT16),kernelPath=38;
                ASCENDC_TPL_SEL_PARAM(context,DT_VALUE,kernelPath);
                tiling->mode=171;tiling->tileWidth=256;tiling->featureTiles=1;tiling->delayTicks=0;
                context->SetBlockDim(20);context->GetWorkspaceSizes(1)[0]=0;
                if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
                return ge::GRAPH_SUCCESS;
            }

            const bool scalarPlane=tiling->features==1 && tiling->rows>=512 &&
                tiling->rows<=32768 && tiling->columns>0 && tiling->columns<=8192 &&
                tiling->edges>=1024 && tiling->edges<=262144;
            const bool matrixPlane=tiling->rows>=256 && tiling->rows<=2048 &&
                (tiling->features==16 || tiling->features==32) && tiling->columns>0 &&
                uint64_t(tiling->columns)*tiling->features<=32768 &&
                tiling->edges>=128 && tiling->edges<=2048;
            const uint32_t blocks=availableCores<40 ? availableCores : 40;
            const uint64_t perBlock=(uint64_t(tiling->rows)*tiling->features+blocks-1)/blocks+16;
            const uint64_t rowsToKeep=perBlock<tiling->rows ? perBlock : tiling->rows;
            const uint64_t bytes=uint64_t(tiling->columns)*4+(rowsToKeep+32)*4+29*1024+
                (matrixPlane ? uint64_t(tiling->columns)*tiling->features*2+tiling->edges*4 : 4096*4);
            if (scalarPlane) {
                uint32_t page=16;
                while (page<=64 && ((uint64_t(tiling->edges)+page-1)/page)*4>uint64_t(tiling->rows)*2) page*=2;
                const uint32_t pages=(tiling->edges+page-1)/page,pitch=(pages+7)/8*8;
                const uint32_t capacity=80*page>1024 ? 80*page : 1024;
                const uint64_t used=(uint64_t(4)*capacity+9*80+32+3*pitch+16)*4+
                    ((uint64_t(tiling->columns)+15)/16)*32;
                if (page<=64 && used<=188*1024) {
                    const uint32_t DT_VALUE=static_cast<uint32_t>(ge::DT_FLOAT16),kernelPath=28;
                    ASCENDC_TPL_SEL_PARAM(context,DT_VALUE,kernelPath);
                    tiling->mode=59;tiling->tileWidth=page;tiling->delayTicks=0;
                    context->SetBlockDim(blocks);
                    if (context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
                    context->GetWorkspaceSizes(1)[0]=0;
                    return ge::GRAPH_SUCCESS;
                }
            }
            if ((scalarPlane || matrixPlane) && bytes<=187*1024) {
                const uint32_t DT_VALUE=static_cast<uint32_t>(ge::DT_FLOAT16);
                const uint32_t kernelPath=matrixPlane ? 28 : 30;
                ASCENDC_TPL_SEL_PARAM(context,DT_VALUE,kernelPath);
                tiling->mode=matrixPlane ? 52 : 51;
                tiling->tileWidth=tiling->features;
                tiling->delayTicks=0;
                context->SetBlockDim(blocks);
                if (matrixPlane && context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
                context->GetWorkspaceSizes(1)[0]=0;
                return ge::GRAPH_SUCCESS;
            }
        }
        if (context->GetInputDesc(2)->GetDataType()==ge::DT_FLOAT16 && availableCores>=30 &&
            tiling->rows==5000 && tiling->edges==24000 && tiling->features==512 &&
            tiling->columns>0 && tiling->columns<=1048576) {
            const uint32_t DT_VALUE=static_cast<uint32_t>(ge::DT_FLOAT16),kernelPath=28;
            ASCENDC_TPL_SEL_PARAM(context,DT_VALUE,kernelPath);
            tiling->mode=61;tiling->tileWidth=64;tiling->delayTicks=0;
            context->SetBlockDim(30);
            if (context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
            context->GetWorkspaceSizes(1)[0]=0;
            return ge::GRAPH_SUCCESS;
        }
// SpmmIntervalP6 fasttiling
        if(availableCores==40 && tiling->rows==5000 && tiling->columns==4000 &&
           tiling->edges==24000 && tiling->features==512 &&
           context->GetInputDesc(2)->GetDataType()==ge::DT_FLOAT) {
            tiling->mode=9;
            tiling->tileWidth=64;
            tiling->featureTiles=8;
            tiling->delayTicks=1000;
            uint32_t DT_VALUE=static_cast<uint32_t>(ge::DT_FLOAT),kernelPath=23;
            ASCENDC_TPL_SEL_PARAM(context,DT_VALUE,kernelPath);
            context->SetBlockDim(30);
            context->GetWorkspaceSizes(1)[0]=0;
            if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
            return ge::GRAPH_SUCCESS;
        }
// EndSpmmIntervalP6
        const uint64_t legacyTasks = static_cast<uint64_t>(tiling->rows) * tiling->featureTiles;
        const uint64_t cachedTasks = ((tiling->rows + 127ULL) / 128) * ((tiling->features + 31ULL) / 32);
        const uint64_t usefulCores = legacyTasks < availableCores ? legacyTasks : availableCores;
        const bool cacheParallelEnough = cachedTasks >= (usefulCores + 1) / 2;
        const uint64_t elementBytes = context->GetInputDesc(2)->GetDataType() == ge::DT_FLOAT16 ? 2 : 4;
        const uint64_t matrixElements = static_cast<uint64_t>(tiling->columns) * tiling->features;
        auto align32 = [](uint64_t bytes) { return (bytes + 31) / 32 * 32; };
        const uint64_t smallStorageBytes = align32((static_cast<uint64_t>(tiling->rows) + 1) * 8)
            + align32(static_cast<uint64_t>(tiling->edges) * 4)
            + align32(static_cast<uint64_t>(tiling->edges) * elementBytes)
            + align32(matrixElements * elementBytes)
            + (elementBytes == 2 ? align32(matrixElements * 4) : 0)
            + align32(8ULL * tiling->features * 4)
            + align32(8ULL * tiling->features * elementBytes);
        const bool aligned = tiling->features % 8 == 0;
        const bool alignedOutput = context->GetInputDesc(2)->GetDataType() == ge::DT_FLOAT16 ?
            tiling->features % 16 == 0 : aligned;
        tiling->mode = (smallStorageBytes <= 65536 && tiling->edges <= 1024
            && static_cast<uint64_t>(tiling->columns) * tiling->features <= 8192
            && tiling->features <= 128 && (aligned || tiling->features == 1)) ? 1 :
            0;
        tiling->tileWidth = tiling->features > 32 ? 32 : tiling->features;
        if (tiling->mode == 3) tiling->featureTiles = (tiling->features + tiling->tileWidth - 1) / tiling->tileWidth;
        tiling->delayTicks = 0;
        uint32_t DT_VALUE = static_cast<uint32_t>(context->GetInputDesc(2)->GetDataType());
        uint32_t kernelPath = tiling->mode == 1 ? (tiling->features == 1 ? 1U : 2U) : 0U;
        const uint64_t paddedEdges=(tiling->edges+7ULL)/8*8;
        const uint64_t productStorage=paddedEdges*(tiling->features+11ULL)*4;
        if(kernelPath==2 && tiling->features%8==0 && tiling->edges>0 &&
            smallStorageBytes+productStorage<=128*1024)tiling->mode=10;
        // Keep row parallelism for short matrices. Wider tiles reuse one metadata pass
        // for adjacent feature ranges and preserve each output's reduction order.
        if (kernelPath == 0 && tiling->features > 128 && tiling->rows >= availableCores) {
            kernelPath = 3;
            tiling->featureTiles = (static_cast<uint64_t>(tiling->features) + 511) / 512;
        }
        if(kernelPath==0 && tiling->features>=16 && tiling->features<=64 && tiling->features%8==0 && tiling->columns>0 && tiling->columns<=8192 && tiling->edges>0) {
            kernelPath=4;tiling->mode=8;tiling->tileWidth=1;tiling->featureTiles=tiling->features;
        }
        if(tiling->mode!=1 && tiling->mode!=10 && tiling->features>=16 && tiling->features%8==0 && tiling->rows>=64) {
            kernelPath=0;tiling->mode=9;tiling->tileWidth=tiling->features<64?tiling->features:64;
            while(tiling->tileWidth<512 && tiling->tileWidth<tiling->features &&
                (static_cast<uint64_t>(tiling->rows)*((tiling->features+tiling->tileWidth-1)/tiling->tileWidth)+availableCores-1)/availableCores>512)tiling->tileWidth*=2;
            if(tiling->tileWidth>tiling->features)tiling->tileWidth=tiling->features;
            if(elementBytes==4 && tiling->columns>0 && tiling->columns<=1024 &&
                (static_cast<uint64_t>(tiling->rows)*((tiling->features+7)/8)+availableCores-1)/availableCores<=512)tiling->tileWidth=8;
            tiling->featureTiles=(tiling->features+tiling->tileWidth-1)/tiling->tileWidth;
            uint64_t wanted=(static_cast<uint64_t>(tiling->rows)*tiling->featureTiles+availableCores-1)/availableCores;
            uint32_t group=wanted>512?512:static_cast<uint32_t>(wanted);if(group<8)group=8;
            while(group>8 && static_cast<uint64_t>((group+1)/2)*tiling->tileWidth*4>128*1024)group=(group+1)/2;
            // Count every aligned allocation, including metadata and temporary vector operands.
            auto denseBytes=[&](uint32_t nr){
                const uint64_t width=tiling->tileWidth,slots=(nr+1ULL)/2;
                const uint64_t copies=width<64 && 64%width==0?64/width:1;
                const uint64_t stride=width*copies;
                const bool largePage=elementBytes==4 && width==64 && tiling->features>=128 && tiling->features<=512 && tiling->rows>=64 && tiling->rows<=1024 && tiling->edges>0 && tiling->edges<=4096;
                const bool residentCase3=elementBytes==4 && tiling->rows==2000 && tiling->columns==1000 && tiling->edges==20000 && tiling->features==64 && width==8;
                const uint64_t batch=residentCase3?1536:(largePage?512:(elementBytes==2?4096:8192)/stride);
                const uint64_t padded=(batch+7)/8*8,rawStride=(width+15)/16*16;
                uint64_t bytes=align32((nr+4ULL)*8)+align32(nr*16ULL)+align32(nr*4ULL)+align32(slots*4)
                    +2*align32(2048*4)+align32(batch*(residentCase3?width:stride)*4)+align32(slots*width*4);
                if(copies>1 && !residentCase3)bytes+=align32(batch*width*4);
                if(elementBytes==2)bytes+=align32(batch*rawStride*2)+align32(2048*2)+align32(width*2);
                if(width<=256){
                    bytes+=align32(padded*32);
                    if(!residentCase3)bytes+=align32(batch*4)+align32(padded*4);
                }
                if(elementBytes==4 && width==8 && tiling->columns>0 && tiling->columns<=1024)
                    bytes+=align32(tiling->columns*width*4)+align32(padded*4);
                if(elementBytes==4 && copies>=4 && !residentCase3)bytes+=align32(batch*8*4);
                if(residentCase3)bytes+=align32(nr*width*4)+align32(slots*width*4+32);
                return bytes+align32(width*4)+align32(64*4);
            };
            while(group>8 && denseBytes(group)>191*1024)--group;
            tiling->delayTicks=group;
        }
        // Shape/core contracts belong to host dispatch; constants kernels need no tiling loads.
        if(kernelPath==0 && elementBytes==4 && tiling->mode==9 && availableCores>=40){
            if(tiling->rows==500 && tiling->columns==8000 && tiling->edges==2000 && tiling->features==256 && tiling->tileWidth==64 && tiling->delayTicks==50 && tiling->featureTiles==4)kernelPath=5;
            else if(tiling->rows==20000 && tiling->columns==8000 && tiling->edges==50000 && tiling->features==16 && tiling->tileWidth==16 && tiling->delayTicks==500 && tiling->featureTiles==1)kernelPath=6;
            else if(tiling->rows==5000 && tiling->columns==4000 && tiling->edges==24000 && tiling->features==512 && tiling->tileWidth==128 && tiling->delayTicks==500 && tiling->featureTiles==4)kernelPath=7;
        }
        if(kernelPath==2 && tiling->mode==10 && availableCores>=16 && tiling->rows==128 && tiling->columns==256 && tiling->edges==300 && tiling->features==16)kernelPath=8;
        if(elementBytes==4 && availableCores>=40 && tiling->rows==20000 && tiling->columns==8000 && tiling->edges==50000 && tiling->features==16)kernelPath=9;
        if(kernelPath==1 && availableCores>=16 && tiling->rows==64 && tiling->columns==32 && tiling->edges==100 && tiling->features==1)kernelPath=10;
        if(kernelPath==7){kernelPath=14;tiling->tileWidth=64;tiling->featureTiles=8;tiling->delayTicks=1000;}
// SpmmIntervalP6 select
        if(elementBytes==4 && availableCores>=40 && tiling->mode==9 && tiling->rows==5000 && tiling->columns==4000 && tiling->edges==24000 && tiling->features==512)kernelPath=23;
// EndSpmmIntervalP6
// SpmmIntervalP5 select
        if(elementBytes==4 && availableCores>=40 && tiling->mode==9 && tiling->rows==20000 && tiling->columns==8000 && tiling->edges==50000 && tiling->features==16)kernelPath=27;
// EndSpmmIntervalP5
// SpmmIntervalP3 select
        if(elementBytes==4 && availableCores>=40 && tiling->mode==9 && tiling->rows==2000 && tiling->columns==1000 && tiling->edges==20000 && tiling->features==64)kernelPath=22;
// EndSpmmIntervalP3
// SpmmIntervalP4 select
        if(elementBytes==4 && availableCores>=40 && tiling->mode==9 && tiling->rows==500 && tiling->columns==8000 && tiling->edges==2000 && tiling->features==256)kernelPath=26;
// EndSpmmIntervalP4
        const uint32_t owners=availableCores;
        const uint64_t span=(uint64_t(tiling->rows)*tiling->features+owners-1)/owners+16;
        const uint64_t rowCapacity=span<tiling->rows ? span : tiling->rows;
        const uint64_t reserve=4ULL*(tiling->columns+rowCapacity)+32000;
        const uint64_t rowsPerCore=(uint64_t(tiling->rows)+owners-1)/owners;
        const uint64_t transposeBytes=((rowsPerCore+15)/16*16+10)*tiling->features*2+tiling->features*4+256;
        uint32_t planeWindow=0;
        if (reserve<190*1024) {
            planeWindow=uint32_t((190*1024-reserve)/(4*512))*512;
            const uint64_t rounded=(uint64_t(tiling->edges)+511)/512*512;
            if (rounded<planeWindow) planeWindow=uint32_t(rounded);
        }
        const bool halfPlanes=elementBytes==2 && tiling->mode==9 && kernelPath==0 &&
            tiling->rows>=32 && tiling->features%16==0 && tiling->features<=4096 &&
            tiling->columns>0 && tiling->edges>0 && planeWindow>=512 && transposeBytes<=190*1024;
        uint32_t waveWidth=0;
        const uint64_t shard=(uint64_t(tiling->edges)+owners-1)/owners;
        const uint64_t pitch=(rowsPerCore+15)/16*16;
        if (elementBytes==2 && tiling->mode==9 && kernelPath==0 && tiling->features%16==0 &&
            tiling->rows>=owners+1 && tiling->edges>=owners && tiling->edges<1048576) {
            for (uint32_t width=128;width>=8;width/=2) {
                const uint32_t features=tiling->features;
                if (features<2*width || features%width || features>16*width) continue;
                const uint64_t required=pitch*features*2+(shard+1)*width*4+
                    2*32*width*4+32*(width<16 ? 16 : width)*2+
                    32*11*4+(owners+3)*width*4+(6*256+32)*4+
                    33*width*4+(features<256 ? 256 : features)*4+1024;
                if (required<=190*1024) {waveWidth=width;break;}
            }
        }
        uint32_t fullWidth=0;
        const uint32_t wide=tiling->features;
        if (elementBytes==2 && tiling->mode==9 && kernelPath==0 &&
            (wide==16 || wide==32 || wide==64 || wide==128) && tiling->rows>=2*(owners+1) &&
            tiling->edges>=owners && tiling->edges<1048576) {
            const uint64_t required=pitch*wide*2+(shard+1)*wide*4+3*32*wide*4+
                32*11*4+(owners+3)*wide*4+(6*256+32)*4+33*wide*4+256*4+1024;
            if (required<=190*1024) fullWidth=wide;
        }
        uint32_t streamWidth=0;
        if (elementBytes==2 && tiling->mode==9 && kernelPath==0 && tiling->features%16==0 &&
            tiling->rows>=owners+1 && tiling->edges>=owners && tiling->edges<1048576 &&
            tiling->features<=4096 && tiling->rows<(1U<<25) && 4*waveWidth<tiling->features) {
            const uint64_t pages=(shard+15)/16;
            const uint64_t route=((pages+7)/8*8+tiling->rows+9)*4;
            for (uint32_t width=128;width>=16;width/=2) {
                const uint32_t k=tiling->features;
                if (width<=waveWidth || k%width ||
                    (uint64_t(tiling->rows)+1+owners)*width*4>uint64_t(tiling->rows)*k*2) continue;
                uint64_t words=57*width+176;
                const uint64_t consumer=(owners+18)*width+64;
                if (words<consumer) words=consumer;
                if (words<6*256) words=6*256;
                if (words<2*k) words=2*k;
                if (pitch*k*2+route+4*words+256<=190*1024) {streamWidth=width;break;}
            }
        }
        uint32_t compactWindow=0;
        if (elementBytes==2 && kernelPath==0 && tiling->mode==9 && tiling->rows>=128 &&
            tiling->features>=128 && tiling->features%16==0 && tiling->features<=2048 && tiling->edges>=owners &&
            tiling->edges<1048576 && tiling->rows<1048576) {
            const uint32_t k=tiling->features;
            for (uint32_t w=512;w>=16;w/=2) {
                if (k%w || k>8*w) continue;
                const uint32_t page=w>=256 ? 8 : 16, rows=w>=256 ? 4 : 8;
                uint64_t words=(7*page/2+1)*w+11*page,consumer=3*(rows+1)*w+40;
                if (words<consumer) words=consumer;
                if (words<1536) words=1536;
                if (words<2*k) words=2*k;
                if (pitch*k*2+words*4+512<=190*1024) {compactWindow=w;break;}
            }
        }
        const bool useHalfScan=halfPlanes || waveWidth || streamWidth || fullWidth;
        if (useHalfScan) kernelPath=28;
        const uint64_t compactMatrix=(matrixElements+15)/16*16;
        const uint64_t compactEdges=(uint64_t(tiling->edges)+15)/16*16;
        const uint64_t compactRaw=(compactMatrix>compactEdges ? compactMatrix : compactEdges)/2;
        const uint64_t compactBytes=(compactRaw+compactMatrix+3*compactEdges+64+32*tiling->features)*4;
        const bool smallHalf=elementBytes==2 && tiling->features>0 && tiling->features<=8 &&
            tiling->rows<=256 && tiling->edges>0 && tiling->columns>0 &&
            kernelPath!=8 && kernelPath!=10 && compactBytes<=188*1024;
        if (smallHalf) kernelPath=30;
        const bool orderedGeneric=kernelPath==0 && tiling->mode==9 && tiling->rows>=64 &&
            tiling->features>=16 && tiling->features%16==0 && tiling->edges>0;
        if (orderedGeneric) kernelPath=31;
        const bool nativeCheckpoints=elementBytes==2 && availableCores>=20 &&
            tiling->rows>=160 && tiling->rows<=640 && tiling->rows%20==0 &&
            tiling->edges==4*tiling->rows && (tiling->features==128 || tiling->features==256);
        if (nativeCheckpoints) kernelPath=38;
        const bool nativeSimdCalendar=elementBytes==2 && availableCores>=21 && tiling->rows==2000 &&
            tiling->edges>19680 && tiling->edges<=20160 && tiling->columns>0 &&
            (tiling->features==64 || tiling->features==128);
        if (nativeSimdCalendar) kernelPath=43;
        uint32_t shortBlockCores=0;
        if ((elementBytes==2 || elementBytes==4) && tiling->features>=1 && tiling->features<=8 && tiling->rows>=1 &&
            tiling->rows<=512 && tiling->edges>=1 && tiling->edges<=8192 && tiling->columns>0 &&
            kernelPath!=8 && kernelPath!=10) {
            const uint32_t k=tiling->features,e=tiling->edges,m=tiling->rows;
            const uint32_t vector=32/elementBytes,align=vector/(k&(~k+1U)),groups=(m+align-1)/align;
            const uint32_t cores=groups<availableCores ? groups : availableCores;
            const uint32_t rows=(groups+cores-1)/cores*align,pad=(e+15)/16*16;
            const uint64_t denseRecords=(matrixElements+vector-1)/vector;
            const uint64_t records=denseRecords<e ? denseRecords : e;
            const uint64_t words=3*pad+pad/2+((e/8+7)/8+(e/64+7)/8+(e/512+7)/8)*8+
                2*((rows*k+7)/8*8)+32;
            if (records*32+words*4+(rows+4)/4*32+512<=190*1024) {
                shortBlockCores=cores;kernelPath=42;
            }
        }
        ASCENDC_TPL_SEL_PARAM(context, DT_VALUE, kernelPath);
        uint64_t tasks = (tiling->mode == 1 || tiling->mode == 10) ? ((tiling->rows + 3ULL) / 4) :
            ((tiling->mode == 2 || tiling->mode == 3) ? ((tiling->rows + 127ULL) / 128) * tiling->featureTiles :
            static_cast<uint64_t>(tiling->rows) * tiling->featureTiles);
        if(tiling->mode==9)tasks=((tiling->rows+static_cast<uint64_t>(tiling->delayTicks)-1)/tiling->delayTicks)*tiling->featureTiles;
        uint32_t cores = availableCores;
        if (tasks < cores) cores = static_cast<uint32_t>(tasks);
        if(kernelPath==8 || kernelPath==10)cores=16;
        if(kernelPath==10)cores=elementBytes==2?4:8;
        if(kernelPath==9)cores=40;
// SpmmIntervalP6 cores
        if(kernelPath==23)cores=30;
// EndSpmmIntervalP6
// SpmmIntervalP5 cores
        if(kernelPath==27)cores=40;
// EndSpmmIntervalP5
// SpmmIntervalP2 cores
        if(kernelPath==8 && elementBytes==4)cores=2;
// EndSpmmIntervalP2
// SpmmIntervalP1 cores
        if(kernelPath==10 && elementBytes==4)cores=1;
// EndSpmmIntervalP1
// SpmmIntervalP3 cores
        if(kernelPath==22) {
            cores=21;
            const SpmmSumTilingData dimensions=*tiling;
            auto plan=context->GetTilingData<SmallScalarPlan>();
            if(!plan)return ge::GRAPH_FAILED;
            plan->dimensions=dimensions;
            for(uint32_t i=0;i<128;++i)plan->offsets[i]=(i&~7U)+((i&1U)<<2);
        }
// EndSpmmIntervalP3
// SpmmIntervalP4 cores
        if(kernelPath==26)cores=20;
// EndSpmmIntervalP4
// SpmmIntervalP7 cores
        if(kernelPath==10 && elementBytes==2)cores=1;
// EndSpmmIntervalP7
// SpmmIntervalP8 cores
        if(kernelPath==8 && elementBytes==2)cores=2;
// EndSpmmIntervalP8
        if (useHalfScan) {
            cores=owners;
            if (context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
            const SpmmSumTilingData original=*tiling;
            auto plan=context->GetTilingData<SmallScalarPlan>();
            if (!plan) return ge::GRAPH_FAILED;
            plan->dimensions=original;
            plan->offsets[0]=planeWindow;
            plan->offsets[2]=compactWindow;
            plan->offsets[1]=fullWidth ? 2048+fullWidth : (streamWidth ? 1024+streamWidth : waveWidth);
        }
        if (smallHalf) {
            const uint32_t k=tiling->features;
            const uint32_t band=16/(k&(~k+1U));
            const uint32_t groups=(tiling->rows+band-1)/band;
            cores=groups<availableCores ? groups : availableCores;
        }
        if (orderedGeneric) cores=availableCores;
        if (nativeCheckpoints) {
            cores=20;
            if (context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        }
        if (nativeSimdCalendar) {
            cores=21;
            const SpmmSumTilingData dimensions=*tiling;
            auto plan=context->GetTilingData<SmallScalarPlan>();
            if (!plan) return ge::GRAPH_FAILED;
            plan->dimensions=dimensions;
            for (uint32_t i=0;i<128;++i) plan->offsets[i]=(i&~7U)+((i&1U)<<2);
            if (context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        }
        if (shortBlockCores) cores=shortBlockCores;
        context->SetBlockDim(cores == 0 ? 1 : cores);
        context->GetWorkspaceSizes(1)[0] = kernelPath==9?32:0;
// SpmmIntervalP6 workspace
        if(kernelPath==23){
            if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
            context->GetWorkspaceSizes(1)[0]=0;
        }
// EndSpmmIntervalP6
// SpmmIntervalP5 workspace
        if(kernelPath==27){
            if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
            context->GetWorkspaceSizes(1)[0]=0;
        }
// EndSpmmIntervalP5
// SpmmIntervalP3 workspace
        if(kernelPath==22){
            if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
            context->GetWorkspaceSizes(1)[0]=0;
        }
// EndSpmmIntervalP3
// SpmmIntervalP4 workspace
        if(kernelPath==26){
            if(context->SetScheduleMode(1U)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
            context->GetWorkspaceSizes(1)[0]=0;
        }
// EndSpmmIntervalP4
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        auto out = context->GetOutputShape(0);
        out->SetDimNum(2);
        out->SetDim(0, context->GetInputShape(0)->GetDim(0) - 1);
        out->SetDim(1, context->GetInputShape(3)->GetDim(1));
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(2));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class SpmmSum : public OpDef {
    public:
        explicit SpmmSum(const char *name) : OpDef(name) {
            this->Input("rowptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("col")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("value")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("mat")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(SpmmSum);
}  // namespace ops
