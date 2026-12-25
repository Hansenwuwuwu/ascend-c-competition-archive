#pragma once
class NativeSimdCalendar {
    static constexpr uint32_t M=2000,E=20160,K=32;
    static constexpr uint32_t Panel=480, First=480, Cores=21, Band=960, Narrow=88, Wide=19, Rows=Narrow+8, Cells=Panel*K/2;
    static constexpr uint32_t LinkSize=(M+8)/8*8, HeadSize=(Band+8)/8*8, Words=40*1024;
    static constexpr uint32_t Ahead=40;
    static constexpr uint32_t Anchor=(Ahead+1)*K+2*Cells+K+10*Panel+8192;
    static_assert(Band<=2*Panel && Ahead<=Panel && Ahead%4==0,"two overlapping panel windows");
    static_assert((Cores-1)*Band<E && Panel%8==0 && Anchor+LinkSize+HeadSize+64<Words,"in-place edge bands");
    static_assert((Cores+1+3*16+2)*K+64<Words,"in-place row finalization");
public:
    __aicore__ inline void Run(GM_ADDR rp,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,
                               GM_ADDR plan,const SpmmSumTilingData& d) {
        full_=d.features;edges_=d.edges;feature_=0;
        maskSeed_.SetGlobalBuffer((__gm__ int32_t*)(plan+sizeof(SpmmSumTilingData)));
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);col_.SetGlobalBuffer((__gm__ int32_t*)col);
        val_.SetGlobalBuffer((__gm__ half*)value);mat_.SetGlobalBuffer((__gm__ half*)mat);
        out_.SetGlobalBuffer((__gm__ float*)out);result_.SetGlobalBuffer((__gm__ half*)out);
        pipe_.InitBuffer(store_,Words*4);pipe_.InitBuffer(nativeB_,64*K*2);
        pipe_.InitBuffer(resultB_,Rows*full_*2);
        const uint32_t core=GetBlockIdx();
        const bool ready=PrepareCalendar(core);PipeBarrier<PIPE_ALL>();
        const uint32_t begin=ready ? core*Narrow+(core<Wide?core:Wide)*8 : M*core/Cores;
        const uint32_t n=ready ? Narrow+uint32_t(core<Wide)*8 : M*(core+1)/Cores-begin;
        for (feature_=0;feature_<full_;feature_+=K) {
            if (ready) {
                if (feature_) {
                    auto mem=store_.Get<float>();
                    ReadPanelRows(mem[(Ahead+1)*K],mem[MetadataStart].ReinterpretCast<int32_t>(),0,192);
                }
                Emit(core);CrossCoreSetFlag<0,PIPE_MTE3>(8);Resolve(core);
            } else LocalRows(core);
            PipeBarrier<PIPE_ALL>();SyncAll();
        }
        auto saved=resultB_.Get<half>();
        for (uint32_t f=0;f<full_;f+=K)
            DataCopyPad(result_[uint64_t(begin)*full_+f],saved[f*Rows],
                        DataCopyExtParams{uint16_t(n),K*2,0,(full_-K)*2,0});
        PipeBarrier<PIPE_ALL>();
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
                LoadData(cols,col_[edge],n); ReadWeights(weights,edge,n);
                Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
                Brcb(broadcast,weights,(n+7)/8,{1,8});
                ReadPanelRows(products,cols,0,n);
                Fence<HardEvent::MTE2_V>();
                PipeBarrier<PIPE_V>();
                for(uint32_t f=0;f<K;f+=64) {
                    Mul(products[f],products[f],broadcast,uint64_t(K),uint8_t(n),{1,1,0,K/8,K/8,1});
                }
                PipeBarrier<PIPE_V>();
                for(uint32_t i=0;i<n;++i) {
                    Add(carry,carry,products[i*K],K);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
            }
            Fence<HardEvent::V_MTE3>();
            Cast(resultB_.Get<half>()[feature_*Rows+r*K],carry,RoundMode::CAST_RINT,K);
            PipeBarrier<PIPE_ALL>();
        }
    }

    static constexpr uint32_t Count=(M+63)/64*64,Control=(Anchor+LinkSize+HeadSize>(Cores+2*Rows+16)*K?
            Anchor+LinkSize+HeadSize:(Cores+2*Rows+16)*K);
    static_assert(Control+2*(Count+8)+128<Words && Anchor>10*Count && Panel<=504,
                  "calendar temporary vectors overlap future product storage; row pointers persist");
    static constexpr uint32_t MetadataStart = (Control + 2*(Count+8) + 7)/8*8;
    static constexpr uint32_t MetadataRows = (Band+7)/8*8;
    static_assert(MetadataStart+2*MetadataRows <= Words, "whole edge band fits above the row pointers");
    static constexpr uint32_t Queries=(Rows+8)/8*8,Scale=uint32_t(1)<<25,Reciprocal=(Scale+Band-1)/Band;
    static constexpr uint32_t SavedQuery=MetadataStart+2*MetadataRows,SavedMask=SavedQuery+Queries;
    static_assert(SavedMask+9*Rows<=Words && M==Narrow*Cores+8*Wide && Rows%8==0 && K==32 &&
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
        const uint32_t n=M-1,lo=core?core*Band+1:0,hi=(core+1)*Band;
        const float center=0.5f*static_cast<float>(static_cast<int32_t>(lo+hi));
        const float radius=0.5f*static_cast<float>(static_cast<int32_t>(hi-lo));
        CreateVecIndex(ix,int32_t(0),Count);
        PipeBarrier<PIPE_V>();Muls(ix,ix,int32_t(8),Count);
        LoadData(rp,rp_,M+1);Fence<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        const uint32_t firstEdge = core*Band;
        const uint32_t bandRows = edges_-firstEdge < Band ? edges_-firstEdge : Band;
        auto cachedColumns = mem[MetadataStart].template ReinterpretCast<int32_t>();
        LoadData(cachedColumns,col_[firstEdge],bandRows);
        ReadWeights(mem[MetadataStart+MetadataRows],firstEdge,bandRows);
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
        PipeBarrier<PIPE_V>();Sub(left,at,before,M);
        const uint32_t firstRow=core*Narrow+(core<Wide?core:Wide)*8;
        const uint32_t ownedRows=Narrow+uint32_t(core<Wide)*8;
        Sub(flags,before[firstRow],at[firstRow],ownedRows);
        Gather(query,rp[firstRow].template ReinterpretCast<int32_t>(),ix.template ReinterpretCast<uint32_t>(),uint32_t(0),ownedRows+1);
        PipeBarrier<PIPE_V>();Cast(delta,left,RoundMode::CAST_NONE,M);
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
        CompareScalar(nonpositive.template ReinterpretCast<uint8_t>(),delta,0.0f,CMPMODE::LE,Count);
        ShiftRight(gatherOffsets,ix.template ReinterpretCast<uint32_t>(),uint32_t(1),WordCount);
        Muls(flags,flags,int32_t(-1),ownedRows);Maxs(query,query,int32_t(0),Queries);
        PipeBarrier<PIPE_V>();Muls(query,query,int32_t(Reciprocal),Queries);
        Brcb(rowMask,flags.template ReinterpretCast<float>(),ownedRows/8,{1,8});
        Cast(centered,at,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Gather(nextWord,nonpositive,gatherOffsets,uint32_t(4),WordCount);
        ShiftRight(shifted,nonpositive,uint32_t(1),WordCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft(high,nextWord,uint32_t(31),WordCount);
        auto ownerOffsets=query.template ReinterpretCast<uint32_t>();
        ShiftRight(ownerOffsets,ownerOffsets,uint32_t(25),Queries);
        auto firstPanel=dead[2*Count],zeroFlags=dead[3*Count];
        CompareScalar(firstPanel,centered,static_cast<float>(static_cast<int32_t>(firstEdge+First)),CMPMODE::LE,Count);
        PipeBarrier<PIPE_V>();Adds(centered,centered,-center,n);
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
            while(inactive && found<Cores+1) {
                const uint32_t row=first+uint32_t(__builtin_ctzll(inactive))+1;
                if(row>=Cores)slots_[found++]=row;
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
            const uint32_t a=entries.GetValue(i),b=entries.GetValue(i+1);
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
                    uint64_t(K),uint8_t(n),{1,1,1,uint8_t(stride),uint8_t(stride),uint8_t(stride)});
            }
        } else {
            for(uint32_t p=d;p<rows;p+=2*d) {
                const uint32_t n=rows-p<d?rows-p:d;
                for(uint32_t f=0;f<K;f+=64)Add(data[p*K+f],data[p*K+f],data[(p-1)*K+f],
                    uint64_t(K),uint8_t(n),{1,1,1,K/8,K/8,0});
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void RowScan(LocalTensor<float> data,uint32_t rows) {
        for(uint32_t d=1;d<rows;d*=2)PrefixLevel(data,rows,d);
    }
    __aicore__ inline void ReadWeights(LocalTensor<float> target,uint32_t first,uint32_t n) {
        auto raw=nativeB_.Get<half>();
        LoadData(raw,val_[first],n);Fence<HardEvent::MTE2_V>();
        Cast(target,raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ReadPanelRows(LocalTensor<float> output,LocalTensor<int32_t> columns,
                                         uint32_t first,uint32_t end) {
        auto raw=nativeB_.Get<half>();
        for (uint32_t i=first;i<end;i+=64) {
            const uint32_t n=end-i<64 ? end-i : 64;
            for (uint32_t j=0;j<n;++j)
                DataCopy(raw[j*K],mat_[uint64_t(uint32_t(columns.GetValue(i+j)))*full_+feature_],K);
            Fence<HardEvent::MTE2_V>();
            Cast(output[i*K],raw,RoundMode::CAST_NONE,n*K);PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void WeightLocalRows(LocalTensor<float> tile,LocalTensor<float> broadcast,
                                          uint32_t rows) {
        for(uint32_t start=0;start<rows;start+=248) {
            const uint32_t run=rows-start<248?rows-start:248;
            for(uint32_t f=0;f<K;f+=64)
                Mul(tile[start*K+f],tile[start*K+f],broadcast[start*8],uint64_t(K),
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
        const uint32_t count=edges_-core*Band<Band?edges_-core*Band:Band;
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
        constexpr uint32_t Slots=Queries*(K/8);
        auto address=table[(Cores+1)*K].ReinterpretCast<int32_t>();
        auto ordinal=address[Slots].ReinterpretCast<uint32_t>();
        auto index=address[2*Slots].ReinterpretCast<uint32_t>();
        static_assert((Cores+1)*K+3*Slots<=2*(Count+8),"block-gather offsets fit");
        CreateVecIndex(ordinal.ReinterpretCast<int32_t>(),int32_t(0),Slots);PipeBarrier<PIPE_V>();
        ShiftRight(index,ordinal,uint32_t(2),Slots);PipeBarrier<PIPE_V>();
        ShiftLeft(index,index,uint32_t(2),Slots);
        ShiftLeft(ordinal,ordinal,uint32_t(30),Slots);PipeBarrier<PIPE_V>();
        ShiftRight(ordinal,ordinal,uint32_t(25),Slots);
        Gather(address,ownerOffsets.ReinterpretCast<int32_t>(),index,uint32_t(0),Slots);PipeBarrier<PIPE_V>();
        Add(address,address,ordinal.ReinterpretCast<int32_t>(),Slots);PipeBarrier<PIPE_V>();
        CrossCoreWaitFlag(7);
        DataCopy(table[K],out_,Cores*K);
        Fence<HardEvent::MTE2_V>();
        RowScan(table[K],Cores);
            Gatherb(ownerRows.template ReinterpretCast<uint32_t>(),table.template ReinterpretCast<uint32_t>(),
                    address.ReinterpretCast<uint32_t>(),uint8_t(Slots/8),{1,8});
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
                uint64_t(2*K),uint8_t(n),{1,1,0,K/8,K/8,1});
            Fence<HardEvent::V_MTE3>();
            CrossCoreWaitFlag(9);
            Cast(resultB_.Get<half>()[feature_*Rows],difference,RoundMode::CAST_RINT,n*K);
            PipeBarrier<PIPE_ALL>();
        }
    }
    uint32_t slots_[Cores+1];
    TPipe pipe_; TBuf<TPosition::VECCALC> store_,nativeB_,resultB_;
    uint32_t full_,feature_,edges_;
    GlobalTensor<int32_t> maskSeed_;
    GlobalTensor<int64_t> rp_; GlobalTensor<int32_t> col_;
    GlobalTensor<half> val_,mat_,result_;GlobalTensor<float> out_;
};
