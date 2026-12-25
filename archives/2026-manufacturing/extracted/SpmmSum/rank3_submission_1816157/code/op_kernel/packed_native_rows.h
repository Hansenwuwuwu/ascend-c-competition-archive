#pragma once
template<uint32_t M,uint32_t E,uint32_t K,uint32_t Page,uint32_t Algorithm>
class PackedNativeRows {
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
    __aicore__ inline bool RunPacked(GM_ADDR rp, GM_ADDR col, GM_ADDR value, GM_ADDR matrix,
                                     GM_ADDR output, uint32_t columns) {
        rp_.SetGlobalBuffer((__gm__ int64_t*)rp);
        col_.SetGlobalBuffer((__gm__ int32_t*)col);
        nativeVal_.SetGlobalBuffer((__gm__ half*)value);
        nativeMat_.SetGlobalBuffer((__gm__ half*)matrix);
        nativeOut_.SetGlobalBuffer((__gm__ half*)output);
        out_.SetGlobalBuffer((__gm__ float*)output);
        columnCount_=columns;
        pipe_.InitBuffer(store_,Words*4);
        const uint32_t core=GetBlockIdx();
        const bool prepared=PrepareCalendar(core);
        PipeBarrier<PIPE_ALL>();
        if (canonical_ || !prepared) return false;
        EmitNative(core);
        PipeBarrier<PIPE_ALL>(); SyncAll();
        FinishPacked(core);
        PipeBarrier<PIPE_ALL>();
        return true;
    }
private:
    __aicore__ inline void EmitNative(uint32_t core) {
        constexpr uint32_t Group=8, Pad=(Band+7)/8*8, RawStart=Anchor+LinkSize;
        static_assert(RawStart+Group*K/2+Pad/2+16<=Words, "native matrix and weights follow the row directory");
        static_assert(Page==32 && K==512 && Band%Page==0, "full physical pages");
        auto mem=store_.Get<float>(), products=mem, carry=mem[2*Cells], weight=carry[K];
        auto cols=weight[Pad].template ReinterpretCast<int32_t>();
        auto broadcast=weight[2*Pad];
        auto raw=mem[RawStart].template ReinterpretCast<half>(), rawWeights=raw[Group*K];
        LoadData(cols,col_[core*Band],Band);LoadData(rawWeights,nativeVal_[core*Band],Band);
        Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
        Maxs(cols,cols,int32_t(0),Band);PipeBarrier<PIPE_V>();
        Mins(cols,cols,int32_t(columnCount_-1),Band);PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();
        Cast(weight,rawWeights,RoundMode::CAST_NONE,Band);
        Duplicate(carry,0.0f,K);Fence<HardEvent::V_MTE3>();
        if (!core) PublishPacked(0,carry);
        PipeBarrier<PIPE_ALL>();
        for(uint32_t edge=0;edge<Band;edge+=Page) {
            Brcb(broadcast,weight[edge],Page/8,{1,8});
            for(uint32_t q=0;q<Page;q+=Group) {
                for(uint32_t j=0;j<Group;++j)
                    DataCopy(raw[j*K],nativeMat_[uint64_t(uint32_t(cols.GetValue(edge+q+j)))*K],K);
                Fence<HardEvent::MTE2_V>();
                for(uint32_t j=0;j<Group;++j)
                    Cast(products[(q+j)*Pitch],raw[j*K],RoundMode::CAST_NONE,K);
                Fence<HardEvent::V_MTE2>();
            }
            PipeBarrier<PIPE_V>();
            for(uint32_t f=0;f<K;f+=64)
                Mul(products[f],products[f],broadcast,uint64_t(64),uint8_t(Page),{1,1,0,Pitch/8,Pitch/8,1});
            PipeBarrier<PIPE_V>();
            const uint32_t ends=uint32_t(directory_[1+edge/Page])|0x80000000U;
            // For every requested prefix, complete its left subtrees first.
            for(uint32_t step=1;step<Page;step*=2) {
                const uint32_t members=(1U<<step)-1;
                for(uint32_t base=0;base<Page;base+=2*step) {
                    const uint32_t pivot=base+step-1;
                    uint32_t active=((ends>>(base+step))&members)|(1U<<(step-1));
                    for(;active;active&=active-1) {
                        const uint32_t i=base+step+uint32_t(__builtin_ctz(active));
                        Add(products[i*Pitch],products[i*Pitch],products[pivot*Pitch],K);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            for(uint32_t wanted=ends;wanted;wanted&=wanted-1) {
                const uint32_t i=uint32_t(__builtin_ctz(wanted));
                Add(products[i*Pitch],products[i*Pitch],carry,K);
            }
            PipeBarrier<PIPE_V>();
            Adds(carry,products[(Page-1)*Pitch],0.0f,K);
            Fence<HardEvent::V_MTE3>();PublishPacked(1+edge/Page,products);PipeBarrier<PIPE_ALL>();
        }
        Fence<HardEvent::V_MTE3>();DataCopy(out_[uint64_t(slots_[2*core])*K/2],carry,K/2);
        DataCopy(out_[uint64_t(slots_[2*core+1])*K/2],carry[K/2],K/2);PipeBarrier<PIPE_ALL>();
    }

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
        for(uint32_t g=0;g<Groups && found<2*Cores+1;++g) {
            uint64_t holes=(~needed64.GetValue(g))&(g<Full?~uint64_t(0):tailMask);
            while(holes && found<2*Cores+1) {
                slots_[found++]=g*64+uint32_t(__builtin_ctzll(holes))+1;
                holes&=holes-1;
            }
        }
        if(found<2*Cores+1)return false;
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
            const uint32_t p=edge-firstEdge,dst=side?slots_[2*Cores]:0,page=p?1+(p-1)/Page:0;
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

    template<bool Native = false>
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
            if constexpr (Native) {
                auto halfResult=ends.template ReinterpretCast<half>();
                PipeBarrier<PIPE_V>();Cast(halfResult,difference,RoundMode::CAST_RINT,n*K);
                Fence<HardEvent::V_MTE3>();
                if (!tile) CrossCoreWaitFlag(9);
                DataCopy(nativeOut_[uint64_t(row)*K],halfResult,n*K);
                PipeBarrier<PIPE_ALL>();
                if(tile+2<Tiles)SetFlag<HardEvent::V_MTE2>(event);
            } else {
            if(tile+2<Tiles)SetFlag<HardEvent::V_MTE2>(event);
            Fence<HardEvent::V_MTE3>();
            if(!tile)CrossCoreWaitFlag(9);
            DataCopy(out_[uint64_t(row)*K],difference,n*K);
            }
            if(tile+2<Tiles)SetFlag<HardEvent::MTE3_V>(event);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void PublishPacked(uint32_t page,LocalTensor<float> prefix) {
        auto mem=store_.Get<float>();
        auto entries=mem[Anchor].template ReinterpretCast<uint32_t>();
        auto native=mem[Cells].template ReinterpretCast<half>();
        Cast(native,prefix,RoundMode::CAST_RINT,page ? Page*Pitch : K);
        Fence<HardEvent::V_MTE3>();
        for (uint32_t pos=uint32_t(directory_[page]>>32);pos;) {
            const uint32_t record=entries.GetValue(pos-1),item=record&ItemMask;
            pos=record>>ItemBits;
            DataCopy(nativeOut_[uint64_t(item/Page)*K],native[(item%Page)*Pitch],K);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FinishPacked(uint32_t core) {
        constexpr uint32_t Batch=8;
        auto table=store_.Get<float>(),ends=table[(Cores+1)*K];
        auto diff=ends[(Batch+1)*K],right=diff[Batch*K];
        auto raw=right[K].template ReinterpretCast<half>();
        auto ptr=raw[(Batch+1)*K].template ReinterpretCast<int64_t>();
        const uint32_t first=FirstOutput(core),stop=FirstOutput(core+1);
        Duplicate(table,0.0f,K);
        for (uint32_t j=0;j<Cores;++j) {
            DataCopy(table[(j+1)*K],out_[uint64_t(slots_[2*j])*K/2],K/2);
            DataCopy(table[(j+1)*K+K/2],out_[uint64_t(slots_[2*j+1])*K/2],K/2);
        }
        DataCopy(raw,nativeOut_[uint64_t(stop<M ? stop : slots_[2*Cores])*K],K);
        Fence<HardEvent::MTE2_V>();Cast(right,raw,RoundMode::CAST_NONE,K);
        PipeBarrier<PIPE_ALL>();SyncAll();
        for (uint32_t c=1;c<Cores;++c) {
            Add(table[(c+1)*K],table[(c+1)*K],table[c*K],K);PipeBarrier<PIPE_V>();
        }
        for (uint32_t row=first;row<stop;row+=Batch) {
            const uint32_t n=stop-row<Batch ? stop-row : Batch;
            const uint32_t count=n+uint32_t(row+n<stop);
            DataCopy(raw,nativeOut_[uint64_t(row)*K],count*K);
            LoadData(ptr,rp_[row],n+1);Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
            Cast(ends,raw,RoundMode::CAST_NONE,count*K);
            if (row+n==stop) Adds(ends[n*K],right,0.0f,K);
            PipeBarrier<PIPE_V>();Sub(diff,ends[K],ends,n*K);PipeBarrier<PIPE_V>();
            uint32_t crossing=0;
            for (uint32_t i=0;i<n;++i) {
                const int64_t x=ptr.GetValue(i),y=ptr.GetValue(i+1);
                const uint32_t a=x<0 ? 0 : (x>E ? E : uint32_t(x)), b=y<0 ? 0 : (y>E ? E : uint32_t(y));
                const uint32_t l=a ? (a-1)/Band : 0,r=b ? (b-1)/Band : 0;
                if (b<=a) Duplicate(diff[i*K],0.0f,K);
                else if (l!=r) { Sub(ends[i*K],table[r*K],table[l*K],K);crossing|=1U<<i; }
            }
            PipeBarrier<PIPE_V>();
            for (;crossing;crossing&=crossing-1) {
                const uint32_t i=uint32_t(__builtin_ctz(crossing));
                Add(diff[i*K],diff[i*K],ends[i*K],K);
            }
            PipeBarrier<PIPE_V>();Cast(raw,diff,RoundMode::CAST_RINT,n*K);
            Fence<HardEvent::V_MTE3>();DataCopy(nativeOut_[uint64_t(row)*K],raw,n*K);
            PipeBarrier<PIPE_ALL>();
        }
    }
    static constexpr uint32_t LiveWords=(Rows+63)/64;
    uint64_t liveRows_[LiveWords+1];
    uint32_t columnCount_,slots_[2*Cores+1];
    TPipe pipe_; TBuf<TPosition::VECCALC> store_;
    GlobalTensor<int64_t> rp_; GlobalTensor<int32_t> col_;
    GlobalTensor<half> nativeVal_,nativeMat_,nativeOut_;
    GlobalTensor<float> val_,mat_,out_,totals_,boundary_;
};
