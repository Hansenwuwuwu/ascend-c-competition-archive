// SLIM12 General Biased Fallback (KernelRandomWalkBiasedGeneral: TC9/TC11/TC13/TC14 + N>1M GM_BITSET)
// MODE 3: Biased General Kernel (N > 16384: 128KB UB Bitset / GM Bitset + Exact SoftF64)
// ============================================================================
template <typename DT_RAND>
class KernelRandomWalkBiasedGeneral {
public:
    __aicore__ inline KernelRandomWalkBiasedGeneral() {}

    __aicore__ inline void Init(
        GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
        GM_ADDR workspace, const __gm__ RandomWalkTilingData *td) {
        numNodes = td->numNodes;
        numEdges = td->numEdges;
        uNumNodes = (numNodes > 0) ? static_cast<uint64_t>(numNodes) : 0ULL;
        uNumEdges = (numEdges > 0) ? static_cast<uint64_t>(numEdges) : 0ULL;
        batchSize = td->batchSize;
        walkLength = td->walkLength;
        outStride = walkLength + 1u;
        invPBits = td->invPBits;
        invQBits = td->invQBits;
        intWP = td->intWP;
        intW1 = td->intW1;
        intWQ = td->intWQ;
        const uint32_t flags = td->flags;
        qIsOne = (flags & RW_FLAG_Q_IS_ONE) != 0u;
        dyadicWeights = (flags & RW_FLAG_DYADIC_WEIGHTS) != 0u;
        useUbBitset = (numNodes <= UB_BITSET_MAX_NODES);
        gmBitsetWords = td->gmBitsetWords;
        hasGmBitset = ((flags & RW_FLAG_GM_BITSET) != 0u) && (gmBitsetWords > 0u);
        if (useUbBitset && numNodes > 0) {
            uint32_t rawWords = static_cast<uint32_t>((numNodes + 31LL) >> 5);
            ubBitsetClearWords = AlignUp64(rawWords);
        } else {
            ubBitsetClearWords = LOOKUP_U32_WORDS;
        }

        uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
        ComputeCoreRange1Walker(batchSize, coreIdx, numCores, coreStart, coreCount);
        if (coreCount == 0u) return;

        rpGmPtr = reinterpret_cast<const __gm__ int64_t *>(rowptr);
        colGmPtr = reinterpret_cast<const __gm__ int64_t *>(col);
        if (numEdges > 0) {
            colGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(col), static_cast<uint64_t>(numEdges));
        }
        seedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(seed), static_cast<uint64_t>(batchSize));
        randGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_RAND *>(rand),
                               static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(walkLength));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(out),
                              static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(outStride));
        if (hasGmBitset && workspace != nullptr) {
            uint64_t coreWordOffset = static_cast<uint64_t>(coreIdx) * static_cast<uint64_t>(gmBitsetWords);
            gmBitsetGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint32_t *>(workspace) + coreWordOffset,
                static_cast<uint64_t>(gmBitsetWords));
        }

        uint32_t maxTileB = (coreCount < BIASED_TILE_B) ? coreCount : BIASED_TILE_B;
        pipe.InitBuffer(seedBuf, AlignUp32(maxTileB * static_cast<uint32_t>(sizeof(int64_t))));
        pipe.InitBuffer(randBuf, AlignUp32(maxTileB * walkLength * static_cast<uint32_t>(sizeof(DT_RAND))));
        pipe.InitBuffer(outBuf, AlignUp32(maxTileB * outStride * static_cast<uint32_t>(sizeof(int64_t))));
        pipe.InitBuffer(curNbrBuf, CUR_CHUNK * static_cast<uint32_t>(sizeof(int64_t)));
        pipe.InitBuffer(tagBuf, TAG_CACHE_BYTES);
        pipe.InitBuffer(blkSummaryBuf, MAX_BLOCKS * static_cast<uint32_t>(sizeof(uint64_t)));
        if (!qIsOne) {
            pipe.InitBuffer(prevNbrBuf, PREV_CHUNK * static_cast<uint32_t>(sizeof(int64_t)));
            pipe.InitBuffer(lookupBuf, LOOKUP_BYTES);
        }
    }

    __aicore__ inline void Process() {
        if (coreCount == 0u) return;

        seedUb = seedBuf.Get<int64_t>();
        randUb = randBuf.Get<DT_RAND>();
        outUb = outBuf.Get<int64_t>();
        curNbrUb = curNbrBuf.Get<int64_t>();
        tagUb = tagBuf.Get<uint8_t>();
        blkAccUb = blkSummaryBuf.Get<uint64_t>();

        seedUbPtr = reinterpret_cast<const __ubuf__ int64_t *>(seedUb.GetPhyAddr());
        randUbPtr = reinterpret_cast<const __ubuf__ DT_RAND *>(randUb.GetPhyAddr());
        outUbPtr = reinterpret_cast<__ubuf__ int64_t *>(outUb.GetPhyAddr());
        curNbrPtr = reinterpret_cast<const __ubuf__ int64_t *>(curNbrUb.GetPhyAddr());
        tagPtr = reinterpret_cast<__ubuf__ uint8_t *>(tagUb.GetPhyAddr());
        blkAccPtr = reinterpret_cast<__ubuf__ uint64_t *>(blkAccUb.GetPhyAddr());

        if (!qIsOne) {
            prevNbrUb = prevNbrBuf.Get<int64_t>();
            prevNbrPtr = reinterpret_cast<const __ubuf__ int64_t *>(prevNbrUb.GetPhyAddr());
            lookupU32Ub = lookupBuf.Get<uint32_t>();
            lookupU32Ptr = reinterpret_cast<__ubuf__ uint32_t *>(lookupU32Ub.GetPhyAddr());
            LocalTensor<uint16_t> lookupU16Base = lookupBuf.Get<uint16_t>();
            hashStampsUb = lookupU16Base[HASH_STAMPS_U16_OFF];
            hashStampsPtr = reinterpret_cast<__ubuf__ uint16_t *>(hashStampsUb.GetPhyAddr());
        }

        lookupContent = LOOKUP_UNINIT;
        bitsetDirty = false;
        bitsetCanSparseClear = false;
        gmBitsetUsed = false;
        hashInited = false;
        curStamp = 0u;
        cachedPrev = -1;
        cachedPrevMode = 0u;
        cachedPrevDeg = 0u;

        RawMaskFull();
        DataCopyPadExtParams<int64_t> padParamsI64{false, 0, 0, 0};
        DataCopyPadExtParams<DT_RAND> padParamsRand{false, 0, 0, 0};

        for (uint32_t localOff = 0u; localOff < coreCount; localOff += BIASED_TILE_B) {
            uint32_t curB = coreCount - localOff;
            if (curB > BIASED_TILE_B) curB = BIASED_TILE_B;
            uint32_t globalOff = coreStart + localOff;
            bool hasPrevTile = (localOff > 0u);
            bool hasNextTile = (localOff + curB < coreCount);

            if (hasPrevTile) {
                SetFlag<HardEvent::S_MTE2>(EV_S_MTE2);
                WaitFlag<HardEvent::S_MTE2>(EV_S_MTE2);
            }
            DataCopyExtParams seedCopyParams{1, curB * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(seedUb, seedGm[globalOff], seedCopyParams, padParamsI64);
            DataCopyExtParams randCopyParams{1, curB * walkLength * static_cast<uint32_t>(sizeof(DT_RAND)), 0, 0, 0};
            DataCopyPad(randUb, randGm[static_cast<uint64_t>(globalOff) * walkLength], randCopyParams, padParamsRand);
            SetFlag<HardEvent::MTE2_S>(EV_MTE2_S);
            WaitFlag<HardEvent::MTE2_S>(EV_MTE2_S);
            if (hasPrevTile) WaitFlag<HardEvent::MTE3_S>(EV_MTE3_S);

            for (uint32_t w = 0u; w < curB; ++w) {
                int64_t v = seedUbPtr[w];
                int64_t prev = v;
                __ubuf__ int64_t *oRow = outUbPtr + w * outStride;
                const __ubuf__ DT_RAND *rRow = randUbPtr + w * walkLength;
                oRow[0] = v;

                for (uint32_t step = 0u; step < walkLength; ++step) {
                    int64_t start = 0;
                    int64_t deg = GetValidRange(v, start);
                    if (deg <= 0) {
                        for (uint32_t k = step + 1u; k <= walkLength; ++k) oRow[k] = v;
                        break;
                    }
                    int64_t nextV = v;
                    if (deg == 1) {
                        nextV = colGmPtr[start];
                    } else if (step == 0u) {
                        nextV = colGmPtr[start + FloorRandMulDegFast<DT_RAND>(rRow[0], deg)];
                    } else {
                        nextV = SampleBiasedStep(start, deg, prev, rRow[step]);
                    }
                    prev = v;
                    v = nextV;
                    oRow[step + 1u] = v;
                }
            }

            SetFlag<HardEvent::S_MTE3>(EV_S_MTE3);
            WaitFlag<HardEvent::S_MTE3>(EV_S_MTE3);
            DataCopyExtParams outCopyParams{1, curB * outStride * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(outGm[static_cast<uint64_t>(globalOff) * outStride], outUb, outCopyParams);
            if (hasNextTile) SetFlag<HardEvent::MTE3_S>(EV_MTE3_S);
        }
    }

private:
    static constexpr event_t EV_MTE2_S = EVENT_ID0;
    static constexpr event_t EV_S_MTE2 = EVENT_ID1;
    static constexpr event_t EV_S_MTE3 = EVENT_ID2;
    static constexpr event_t EV_MTE3_S = EVENT_ID3;
    static constexpr event_t EV_S_V = EVENT_ID0;
    static constexpr event_t EV_V_S = EVENT_ID1;
    static constexpr event_t EV_V_MTE3 = EVENT_ID0;

    __aicore__ inline int64_t GetValidRange(int64_t node, int64_t &outStart) const {
        if (numEdges <= 0 || static_cast<uint64_t>(node) >= uNumNodes) {
            outStart = 0;
            return 0;
        }
        int64_t start = rpGmPtr[node];
        int64_t end = rpGmPtr[node + 1];
        if (static_cast<uint64_t>(start) >= uNumEdges) {
            outStart = 0;
            return 0;
        }
        if (end > numEdges) end = numEdges;
        outStart = start;
        return end - start;
    }

    __aicore__ inline void LoadColChunk(const LocalTensor<int64_t> &dstUb, int64_t gmOffset, uint32_t count) {
        SetFlag<HardEvent::S_MTE2>(EV_S_MTE2);
        WaitFlag<HardEvent::S_MTE2>(EV_S_MTE2);
        DataCopyExtParams copyParams{1, count * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
        DataCopyPad(dstUb, colGm[static_cast<uint64_t>(gmOffset)], copyParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EV_MTE2_S);
        WaitFlag<HardEvent::MTE2_S>(EV_MTE2_S);
    }

    __aicore__ inline void LoadPrevAndCurChunks(
        int64_t prevGmOff, uint32_t prevCnt, int64_t curGmOff, uint32_t curCnt) {
        SetFlag<HardEvent::S_MTE2>(EV_S_MTE2);
        WaitFlag<HardEvent::S_MTE2>(EV_S_MTE2);
        DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
        DataCopyExtParams prevParams{1, prevCnt * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(prevNbrUb, colGm[static_cast<uint64_t>(prevGmOff)], prevParams, padParams);
        DataCopyExtParams curParams{1, curCnt * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(curNbrUb, colGm[static_cast<uint64_t>(curGmOff)], curParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EV_MTE2_S);
        WaitFlag<HardEvent::MTE2_S>(EV_MTE2_S);
    }

    __aicore__ inline void ZeroU32UbVec(uint32_t wordsAligned64) {
        SetFlag<HardEvent::S_V>(EV_S_V);
        WaitFlag<HardEvent::S_V>(EV_S_V);
        Duplicate<uint32_t>(lookupU32Ub, 0u, static_cast<int32_t>(wordsAligned64));
        SetFlag<HardEvent::V_S>(EV_V_S);
        WaitFlag<HardEvent::V_S>(EV_V_S);
    }

    __aicore__ inline void TrySparseClearUbBitsetBeforeOverwritingPrevNbr() {
        if (bitsetDirty && bitsetCanSparseClear && cachedPrevDeg <= 256u) {
            const uint64_t uN = uNumNodes;
            __ubuf__ uint32_t *bs = lookupU32Ptr;
            const __ubuf__ int64_t *p = prevNbrPtr;
            for (uint32_t i = 0u; i < cachedPrevDeg; ++i) {
                uint64_t u = static_cast<uint64_t>(p[i]);
                if (u < uN) bs[static_cast<uint32_t>(u) >> 5] = 0u;
            }
            bitsetDirty = false;
        }
        bitsetCanSparseClear = false;
    }

    __aicore__ inline void EnsureCleanUbBitset() {
        if (lookupContent != LOOKUP_UB_BITSET) {
            ZeroU32UbVec(ubBitsetClearWords);
            lookupContent = LOOKUP_UB_BITSET;
            bitsetDirty = false;
            bitsetCanSparseClear = false;
            return;
        }
        if (bitsetDirty) {
            if (bitsetCanSparseClear && cachedPrevDeg <= 256u) {
                const uint64_t uN = uNumNodes;
                __ubuf__ uint32_t *bs = lookupU32Ptr;
                const __ubuf__ int64_t *p = prevNbrPtr;
                for (uint32_t i = 0u; i < cachedPrevDeg; ++i) {
                    uint64_t u = static_cast<uint64_t>(p[i]);
                    if (u < uN) bs[static_cast<uint32_t>(u) >> 5] = 0u;
                }
            } else {
                ZeroU32UbVec(ubBitsetClearWords);
            }
            bitsetDirty = false;
            bitsetCanSparseClear = false;
        }
    }

    __aicore__ inline void ZeroHashStamps() {
        SetFlag<HardEvent::S_V>(EV_S_V);
        WaitFlag<HardEvent::S_V>(EV_S_V);
        Duplicate<uint16_t>(hashStampsUb, static_cast<uint16_t>(0), static_cast<int32_t>(HASH_SIZE));
        SetFlag<HardEvent::V_S>(EV_V_S);
        WaitFlag<HardEvent::V_S>(EV_V_S);
        lookupContent = LOOKUP_UB_HASH;
        hashInited = true;
        curStamp = 0u;
    }

    __aicore__ inline void AdvanceStamp() {
        if (lookupContent != LOOKUP_UB_HASH || !hashInited || curStamp >= 65534u) ZeroHashStamps();
        curStamp = static_cast<uint16_t>(curStamp + 1u);
    }

    __aicore__ inline void HashInsertU32(uint32_t key, uint16_t stamp) {
        uint32_t slot = HashU32(key);
        __ubuf__ uint16_t *stamps = hashStampsPtr;
        __ubuf__ uint32_t *keys = lookupU32Ptr;
        while (stamps[slot] == stamp) {
            if (keys[slot] == key) return;
            slot = (slot + 1u) & HASH_MASK;
        }
        stamps[slot] = stamp;
        keys[slot] = key;
    }

    __aicore__ inline bool HashContainsU32(uint32_t key, uint16_t stamp) const {
        uint32_t slot = HashU32(key);
        const __ubuf__ uint16_t *stamps = hashStampsPtr;
        const __ubuf__ uint32_t *keys = lookupU32Ptr;
        while (stamps[slot] == stamp) {
            if (keys[slot] == key) return true;
            slot = (slot + 1u) & HASH_MASK;
        }
        return false;
    }

    __aicore__ inline void ClearGmBitset() {
        if (lookupContent != LOOKUP_ALL_ZEROS) {
            SetFlag<HardEvent::S_V>(EV_S_V);
            WaitFlag<HardEvent::S_V>(EV_S_V);
            Duplicate<uint32_t>(lookupU32Ub, 0u, static_cast<int32_t>(LOOKUP_U32_WORDS));
            SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            lookupContent = LOOKUP_ALL_ZEROS;
            hashInited = false;
        }
        if (gmBitsetUsed) {
            DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(gmBitsetGm);
            SetFlag<HardEvent::S_MTE3>(EV_S_MTE3);
            WaitFlag<HardEvent::S_MTE3>(EV_S_MTE3);
        }
        uint32_t wOff = 0u;
        while (wOff < gmBitsetWords) {
            uint32_t chunkW = gmBitsetWords - wOff;
            if (chunkW > LOOKUP_U32_WORDS) chunkW = LOOKUP_U32_WORDS;
            DataCopy(gmBitsetGm[wOff], lookupU32Ub, chunkW);
            wOff += chunkW;
        }
        SetFlag<HardEvent::MTE3_S>(EV_MTE3_S);
        WaitFlag<HardEvent::MTE3_S>(EV_MTE3_S);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(gmBitsetGm);
        gmBitsetUsed = true;
    }

    __aicore__ inline void InsertUbBitsetChunk(uint32_t cnt) {
        const __ubuf__ int64_t *p = prevNbrPtr;
        __ubuf__ uint32_t *bs = lookupU32Ptr;
        const uint64_t uN = uNumNodes;
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint64_t u = static_cast<uint64_t>(p[i]);
            if (u < uN) {
                uint32_t uu = static_cast<uint32_t>(u);
                bs[uu >> 5] |= (1u << (uu & 31u));
            }
        }
    }

    __aicore__ inline uint32_t PreparePrevLookup(
        int64_t prev, int64_t curStart, int64_t curDeg,
        int64_t &outOvL, int64_t &outOvR, bool &curAlreadyLoaded) {
        curAlreadyLoaded = false;
        outOvL = 0;
        outOvR = 0;
        if (qIsOne) return PREV_MODE_ALL_IN;
        int64_t pStart = 0;
        int64_t pDeg = GetValidRange(prev, pStart);
        if (pDeg <= 0) return PREV_MODE_EMPTY;
        int64_t curEnd = curStart + curDeg;
        int64_t pEnd = pStart + pDeg;
        if (curStart >= pStart && curEnd <= pEnd) return PREV_MODE_ALL_IN;
        int64_t ovL = (curStart > pStart) ? curStart : pStart;
        int64_t ovR = (curEnd < pEnd) ? curEnd : pEnd;
        if (ovL < ovR) { outOvL = ovL; outOvR = ovR; }
        if (prev == cachedPrev && cachedPrevMode != 0u) return cachedPrevMode;

        const bool batchCurWithPrev = (curDeg <= static_cast<int64_t>(CUR_CHUNK));
        if (pDeg <= static_cast<int64_t>(SMALL_PREV_LIMIT)) {
            if (useUbBitset) TrySparseClearUbBitsetBeforeOverwritingPrevNbr();
            uint32_t cnt = static_cast<uint32_t>(pDeg);
            if (batchCurWithPrev) {
                LoadPrevAndCurChunks(pStart, cnt, curStart, static_cast<uint32_t>(curDeg));
                curAlreadyLoaded = true;
            } else {
                LoadColChunk(prevNbrUb, pStart, cnt);
            }
            cachedPrev = prev;
            cachedPrevMode = PREV_MODE_SMALL_SCAN;
            cachedPrevDeg = cnt;
            return PREV_MODE_SMALL_SCAN;
        }
        if (useUbBitset) {
            EnsureCleanUbBitset();
            if (pDeg <= static_cast<int64_t>(PREV_CHUNK)) {
                uint32_t cnt = static_cast<uint32_t>(pDeg);
                if (batchCurWithPrev) {
                    LoadPrevAndCurChunks(pStart, cnt, curStart, static_cast<uint32_t>(curDeg));
                    curAlreadyLoaded = true;
                } else {
                    LoadColChunk(prevNbrUb, pStart, cnt);
                }
                InsertUbBitsetChunk(cnt);
                bitsetCanSparseClear = true;
            } else {
                bitsetCanSparseClear = false;
                for (int64_t off = 0; off < pDeg; off += static_cast<int64_t>(PREV_CHUNK)) {
                    int64_t rem = pDeg - off;
                    uint32_t cnt = (rem > static_cast<int64_t>(PREV_CHUNK)) ? PREV_CHUNK : static_cast<uint32_t>(rem);
                    LoadColChunk(prevNbrUb, pStart + off, cnt);
                    InsertUbBitsetChunk(cnt);
                }
            }
            bitsetDirty = true;
            cachedPrev = prev;
            cachedPrevMode = PREV_MODE_UB_BITSET;
            cachedPrevDeg = (pDeg <= static_cast<int64_t>(PREV_CHUNK)) ? static_cast<uint32_t>(pDeg) : 0u;
            return PREV_MODE_UB_BITSET;
        }
        if (pDeg <= static_cast<int64_t>(HASH_PREV_LIMIT)) {
            AdvanceStamp();
            uint16_t stamp = curStamp;
            if (pDeg <= static_cast<int64_t>(PREV_CHUNK)) {
                uint32_t cnt = static_cast<uint32_t>(pDeg);
                if (batchCurWithPrev) {
                    LoadPrevAndCurChunks(pStart, cnt, curStart, static_cast<uint32_t>(curDeg));
                    curAlreadyLoaded = true;
                } else {
                    LoadColChunk(prevNbrUb, pStart, cnt);
                }
                for (uint32_t i = 0u; i < cnt; ++i) {
                    uint64_t u = static_cast<uint64_t>(prevNbrPtr[i]);
                    if (u < uNumNodes) HashInsertU32(static_cast<uint32_t>(u), stamp);
                }
            } else {
                for (int64_t off = 0; off < pDeg; off += static_cast<int64_t>(PREV_CHUNK)) {
                    int64_t rem = pDeg - off;
                    uint32_t cnt = (rem > static_cast<int64_t>(PREV_CHUNK)) ? PREV_CHUNK : static_cast<uint32_t>(rem);
                    LoadColChunk(prevNbrUb, pStart + off, cnt);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        uint64_t u = static_cast<uint64_t>(prevNbrPtr[i]);
                        if (u < uNumNodes) HashInsertU32(static_cast<uint32_t>(u), stamp);
                    }
                }
            }
            cachedPrev = prev;
            cachedPrevMode = PREV_MODE_UB_HASH;
            cachedPrevDeg = static_cast<uint32_t>(pDeg);
            return PREV_MODE_UB_HASH;
        }
        ClearGmBitset();
        for (int64_t off = 0; off < pDeg; off += static_cast<int64_t>(PREV_CHUNK)) {
            int64_t rem = pDeg - off;
            uint32_t cnt = (rem > static_cast<int64_t>(PREV_CHUNK)) ? PREV_CHUNK : static_cast<uint32_t>(rem);
            LoadColChunk(prevNbrUb, pStart + off, cnt);
            for (uint32_t i = 0u; i < cnt; ++i) {
                uint64_t u = static_cast<uint64_t>(prevNbrPtr[i]);
                if (u < uNumNodes) {
                    uint32_t uu = static_cast<uint32_t>(u);
                    uint32_t wi = uu >> 5;
                    uint32_t mask = 1u << (uu & 31u);
                    uint32_t oldVal = gmBitsetGm.GetValue(wi);
                    if ((oldVal & mask) == 0u) gmBitsetGm.SetValue(wi, oldVal | mask);
                }
            }
        }
        cachedPrev = prev;
        cachedPrevMode = PREV_MODE_GM_BITSET;
        cachedPrevDeg = 0u;
        return PREV_MODE_GM_BITSET;
    }

    __aicore__ inline uint8_t LookupPrevTag(int64_t x, uint32_t prevMode) const {
        if (prevMode == PREV_MODE_UB_BITSET) {
            uint64_t xu = static_cast<uint64_t>(x);
            if (xu < uNumNodes) {
                uint32_t u32 = static_cast<uint32_t>(xu);
                if ((lookupU32Ptr[u32 >> 5] >> (u32 & 31u)) & 1u) return 1u;
            }
            return 2u;
        }
        if (prevMode == PREV_MODE_SMALL_SCAN) {
            const __ubuf__ int64_t *p = prevNbrPtr;
            for (uint32_t i = 0u; i < cachedPrevDeg; ++i) {
                if (p[i] == x) return 1u;
            }
            return 2u;
        }
        if (prevMode == PREV_MODE_UB_HASH) {
            uint64_t xu = static_cast<uint64_t>(x);
            if (xu < uNumNodes && HashContainsU32(static_cast<uint32_t>(xu), curStamp)) return 1u;
            return 2u;
        }
        if (prevMode == PREV_MODE_GM_BITSET) {
            uint64_t xu = static_cast<uint64_t>(x);
            if (xu < uNumNodes) {
                uint32_t u32 = static_cast<uint32_t>(xu);
                if ((gmBitsetGm.GetValue(u32 >> 5) >> (u32 & 31u)) & 1u) return 1u;
            }
            return 2u;
        }
        return 2u;
    }

    __aicore__ inline uint8_t EvalSingleTag(
        int64_t x, int64_t globalK, int64_t prev, uint32_t prevMode, int64_t ovL, int64_t ovR) const {
        if (x == prev) return 0u;
        if (prevMode == PREV_MODE_ALL_IN) return 1u;
        if (prevMode == PREV_MODE_EMPTY) return 2u;
        if (globalK >= ovL && globalK < ovR) return 1u;
        return LookupPrevTag(x, prevMode);
    }

    __aicore__ inline void EvalAndPackChunk(
        uint32_t off, uint32_t cnt, int64_t chunkStart, int64_t prev, uint32_t prevMode,
        int64_t ovL, int64_t ovR, uint32_t &cP, uint32_t &c1, uint32_t &cQ) {
        const __ubuf__ int64_t *cPtr = curNbrPtr;
        __ubuf__ uint8_t *tPtr = tagPtr + (off >> 2);
        int64_t chunkEnd = chunkStart + static_cast<int64_t>(cnt);
        bool fullOv = (prevMode == PREV_MODE_ALL_IN) || (ovL < ovR && chunkStart >= ovL && chunkEnd <= ovR);
        bool noOv = (!fullOv) && (ovL >= ovR || chunkEnd <= ovL || chunkStart >= ovR);
        uint32_t full4 = cnt & ~3u;

        if (fullOv) {
            for (uint32_t i = 0u; i < full4; i += 4u) {
                uint8_t t0 = (cPtr[i] == prev) ? 0u : 1u;
                uint8_t t1 = (cPtr[i + 1u] == prev) ? 0u : 1u;
                uint8_t t2 = (cPtr[i + 2u] == prev) ? 0u : 1u;
                uint8_t t3 = (cPtr[i + 3u] == prev) ? 0u : 1u;
                tPtr[i >> 2] = static_cast<uint8_t>(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
                uint32_t add1 = static_cast<uint32_t>(t0 + t1 + t2 + t3);
                c1 += add1;
                cP += (4u - add1);
            }
            if (full4 < cnt) {
                uint8_t tail = 0u;
                for (uint32_t j = 0u; full4 + j < cnt; ++j) {
                    uint8_t t = (cPtr[full4 + j] == prev) ? 0u : 1u;
                    tail |= static_cast<uint8_t>(t << (j << 1));
                    if (t == 0u) ++cP; else ++c1;
                }
                tPtr[full4 >> 2] = tail;
            }
            return;
        }
        if (prevMode == PREV_MODE_EMPTY) {
            for (uint32_t i = 0u; i < full4; i += 4u) {
                uint8_t t0 = (cPtr[i] == prev) ? 0u : 2u;
                uint8_t t1 = (cPtr[i + 1u] == prev) ? 0u : 2u;
                uint8_t t2 = (cPtr[i + 2u] == prev) ? 0u : 2u;
                uint8_t t3 = (cPtr[i + 3u] == prev) ? 0u : 2u;
                tPtr[i >> 2] = static_cast<uint8_t>(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
                uint32_t addQ = static_cast<uint32_t>((t0 + t1 + t2 + t3) >> 1);
                cQ += addQ;
                cP += (4u - addQ);
            }
            if (full4 < cnt) {
                uint8_t tail = 0u;
                for (uint32_t j = 0u; full4 + j < cnt; ++j) {
                    uint8_t t = (cPtr[full4 + j] == prev) ? 0u : 2u;
                    tail |= static_cast<uint8_t>(t << (j << 1));
                    if (t == 0u) ++cP; else ++cQ;
                }
                tPtr[full4 >> 2] = tail;
            }
            return;
        }
        if (noOv && prevMode == PREV_MODE_UB_BITSET) {
            const __ubuf__ uint32_t *bs = lookupU32Ptr;
            const uint64_t uN = uNumNodes;
            for (uint32_t i = 0u; i < full4; i += 4u) {
                uint8_t packed = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int64_t x = cPtr[i + j];
                    uint8_t t = 2u;
                    if (x == prev) { t = 0u; ++cP; }
                    else if (static_cast<uint64_t>(x) < uN &&
                             (((bs[static_cast<uint32_t>(x) >> 5] >> (static_cast<uint32_t>(x) & 31u)) & 1u) != 0u)) {
                        t = 1u; ++c1;
                    } else { ++cQ; }
                    packed |= static_cast<uint8_t>(t << (j << 1));
                }
                tPtr[i >> 2] = packed;
            }
            if (full4 < cnt) {
                uint8_t tail = 0u;
                for (uint32_t j = 0u; full4 + j < cnt; ++j) {
                    int64_t x = cPtr[full4 + j];
                    uint8_t t = 2u;
                    if (x == prev) { t = 0u; ++cP; }
                    else if (static_cast<uint64_t>(x) < uN &&
                             (((bs[static_cast<uint32_t>(x) >> 5] >> (static_cast<uint32_t>(x) & 31u)) & 1u) != 0u)) {
                        t = 1u; ++c1;
                    } else { ++cQ; }
                    tail |= static_cast<uint8_t>(t << (j << 1));
                }
                tPtr[full4 >> 2] = tail;
            }
            return;
        }
        for (uint32_t i = 0u; i < full4; i += 4u) {
            uint8_t packed = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                int64_t x = cPtr[i + j];
                uint8_t t = noOv ? ((x == prev) ? 0u : LookupPrevTag(x, prevMode))
                                 : EvalSingleTag(x, chunkStart + static_cast<int64_t>(i + j), prev, prevMode, ovL, ovR);
                packed |= static_cast<uint8_t>(t << (j << 1));
                if (t == 0u) ++cP; else if (t == 1u) ++c1; else ++cQ;
            }
            tPtr[i >> 2] = packed;
        }
        if (full4 < cnt) {
            uint8_t tail = 0u;
            for (uint32_t j = 0u; full4 + j < cnt; ++j) {
                int64_t x = cPtr[full4 + j];
                uint8_t t = noOv ? ((x == prev) ? 0u : LookupPrevTag(x, prevMode))
                                 : EvalSingleTag(x, chunkStart + static_cast<int64_t>(full4 + j), prev, prevMode, ovL, ovR);
                tail |= static_cast<uint8_t>(t << (j << 1));
                if (t == 0u) ++cP; else if (t == 1u) ++c1; else ++cQ;
            }
            tPtr[full4 >> 2] = tail;
        }
    }

    __aicore__ inline int64_t SampleBiasedStep(int64_t start, int64_t deg, int64_t prev, DT_RAND rRaw) {
        int64_t ovL = 0;
        int64_t ovR = 0;
        bool curAlreadyLoaded = false;
        uint32_t prevMode = PreparePrevLookup(prev, start, deg, ovL, ovR, curAlreadyLoaded);

        if (deg <= static_cast<int64_t>(TAG_CACHE_LIMIT)) {
            uint32_t cP = 0u, c1 = 0u, cQ = 0u;
            uint32_t degU32 = static_cast<uint32_t>(deg);
            for (uint32_t off = 0u; off < degU32; off += CUR_CHUNK) {
                uint32_t cnt = degU32 - off;
                if (cnt > CUR_CHUNK) cnt = CUR_CHUNK;
                if (!(off == 0u && curAlreadyLoaded)) {
                    LoadColChunk(curNbrUb, start + static_cast<int64_t>(off), cnt);
                }
                EvalAndPackChunk(off, cnt, start + static_cast<int64_t>(off), prev, prevMode, ovL, ovR, cP, c1, cQ);
            }

            uint32_t picked = degU32 - 1u;
            uint32_t numBytes = (degU32 + 3u) >> 2;
            const __ubuf__ uint8_t *tPtr = tagPtr;

            uint64_t totalW64 = dyadicWeights
                                    ? (static_cast<uint64_t>(cP) * static_cast<uint64_t>(intWP) +
                                       static_cast<uint64_t>(c1) * static_cast<uint64_t>(intW1) +
                                       static_cast<uint64_t>(cQ) * static_cast<uint64_t>(intWQ))
                                    : (1ULL << 29);
            if (dyadicWeights && totalW64 < (1ULL << 29)) {
                uint32_t targetInt = static_cast<uint32_t>(
                    FloorRandMulDegFast<DT_RAND>(rRaw, static_cast<int64_t>(totalW64))) + 1u;
                uint32_t acc = 0u;
                bool found = false;
                for (uint32_t b = 0u; b < numBytes && !found; ++b) {
                    uint8_t packed = tPtr[b];
                    uint32_t baseK = b << 2;
                    uint32_t lim = degU32 - baseK;
                    if (lim > 4u) lim = 4u;
                    for (uint32_t j = 0u; j < lim; ++j) {
                        uint8_t tag = static_cast<uint8_t>((packed >> (j << 1)) & 3u);
                        acc += (tag == 0u) ? intWP : ((tag == 1u) ? intW1 : intWQ);
                        if (acc >= targetInt) {
                            picked = baseK + j;
                            found = true;
                            break;
                        }
                    }
                }
            } else {
                // Exact sequential IEEE 754 binary64 scan over packed tags
                uint64_t totalW = 0ULL;
                for (uint32_t b = 0u; b < numBytes; ++b) {
                    uint8_t packed = tPtr[b];
                    uint32_t baseK = b << 2;
                    uint32_t lim = degU32 - baseK;
                    if (lim > 4u) lim = 4u;
                    for (uint32_t j = 0u; j < lim; ++j) {
                        uint8_t tag = static_cast<uint8_t>((packed >> (j << 1)) & 3u);
                        uint64_t wBits = (tag == 0u) ? invPBits : ((tag == 1u) ? F64_ONE_BITS : invQBits);
                        totalW = SoftF64Add(totalW, wBits);
                    }
                }
                uint64_t target = SoftF64Mul(SoftF64FromFloat(RandToFloat(rRaw)), totalW);
                uint64_t acc = 0ULL;
                bool found = false;
                for (uint32_t b = 0u; b < numBytes && !found; ++b) {
                    uint8_t packed = tPtr[b];
                    uint32_t baseK = b << 2;
                    uint32_t lim = degU32 - baseK;
                    if (lim > 4u) lim = 4u;
                    for (uint32_t j = 0u; j < lim; ++j) {
                        uint8_t tag = static_cast<uint8_t>((packed >> (j << 1)) & 3u);
                        uint64_t wBits = (tag == 0u) ? invPBits : ((tag == 1u) ? F64_ONE_BITS : invQBits);
                        acc = SoftF64Add(acc, wBits);
                        if (SoftF64Gt(acc, target)) {
                            picked = baseK + j;
                            found = true;
                            break;
                        }
                    }
                }
            }

            if (degU32 <= CUR_CHUNK) return curNbrPtr[picked];
            return colGmPtr[start + static_cast<int64_t>(picked)];
        }

        // Huge-degree path (> 65536) with exact 4096-edge block checkpoints!
        if (dyadicWeights) {
            uint64_t totalW = 0ULL;
            int64_t lastX = 0;
            for (int64_t off = 0; off < deg; off += static_cast<int64_t>(CUR_CHUNK)) {
                int64_t rem = deg - off;
                uint32_t cnt = (rem > static_cast<int64_t>(CUR_CHUNK)) ? CUR_CHUNK : static_cast<uint32_t>(rem);
                LoadColChunk(curNbrUb, start + off, cnt);
                int64_t chunkStart = start + off;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    int64_t x = curNbrPtr[i];
                    uint8_t tag = EvalSingleTag(x, chunkStart + static_cast<int64_t>(i), prev, prevMode, ovL, ovR);
                    totalW += static_cast<uint64_t>((tag == 0u) ? intWP : ((tag == 1u) ? intW1 : intWQ));
                    lastX = x;
                }
                int64_t nextOff = off + static_cast<int64_t>(cnt);
                if (nextOff == deg || (nextOff & static_cast<int64_t>(BLK_SIZE - 1u)) == 0) {
                    uint32_t blkIdx = static_cast<uint32_t>(off >> BLK_SHIFT);
                    if (blkIdx < MAX_BLOCKS) blkAccPtr[blkIdx] = totalW;
                }
            }
            if (totalW < (1ULL << 38)) {
                uint64_t target = static_cast<uint64_t>(
                    FloorRandMulDegFast<DT_RAND>(rRaw, static_cast<int64_t>(totalW)));
                uint32_t totalBlocks = static_cast<uint32_t>((deg + static_cast<int64_t>(BLK_SIZE - 1u)) >> BLK_SHIFT);
                uint32_t recBlocks = (totalBlocks < MAX_BLOCKS) ? totalBlocks : MAX_BLOCKS;
                uint64_t acc = 0ULL;
                int64_t jumpOff = 0;
                for (uint32_t b = 0u; b < recBlocks; ++b) {
                    if (blkAccPtr[b] > target) {
                        jumpOff = static_cast<int64_t>(b) << BLK_SHIFT;
                        break;
                    }
                    acc = blkAccPtr[b];
                    int64_t bStart = static_cast<int64_t>(b) << BLK_SHIFT;
                    int64_t bRem = deg - bStart;
                    uint32_t bLen = (bRem > static_cast<int64_t>(BLK_SIZE)) ? BLK_SIZE : static_cast<uint32_t>(bRem);
                    jumpOff = bStart + static_cast<int64_t>(bLen);
                }
                for (int64_t off = jumpOff; off < deg; off += static_cast<int64_t>(CUR_CHUNK)) {
                    int64_t rem = deg - off;
                    uint32_t cnt = (rem > static_cast<int64_t>(CUR_CHUNK)) ? CUR_CHUNK : static_cast<uint32_t>(rem);
                    LoadColChunk(curNbrUb, start + off, cnt);
                    int64_t chunkStart = start + off;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        int64_t x = curNbrPtr[i];
                        uint8_t tag = EvalSingleTag(x, chunkStart + static_cast<int64_t>(i), prev, prevMode, ovL, ovR);
                        acc += static_cast<uint64_t>((tag == 0u) ? intWP : ((tag == 1u) ? intW1 : intWQ));
                        if (acc > target) return x;
                    }
                }
                return lastX;
            }
        }
        uint64_t totalW = 0ULL;
        int64_t lastX = 0;
        for (int64_t off = 0; off < deg; off += static_cast<int64_t>(CUR_CHUNK)) {
            int64_t rem = deg - off;
            uint32_t cnt = (rem > static_cast<int64_t>(CUR_CHUNK)) ? CUR_CHUNK : static_cast<uint32_t>(rem);
            LoadColChunk(curNbrUb, start + off, cnt);
            int64_t chunkStart = start + off;
            for (uint32_t i = 0u; i < cnt; ++i) {
                int64_t x = curNbrPtr[i];
                uint8_t tag = EvalSingleTag(x, chunkStart + static_cast<int64_t>(i), prev, prevMode, ovL, ovR);
                uint64_t wBits = (tag == 0u) ? invPBits : ((tag == 1u) ? F64_ONE_BITS : invQBits);
                totalW = SoftF64Add(totalW, wBits);
                lastX = x;
            }
            int64_t nextOff = off + static_cast<int64_t>(cnt);
            if (nextOff == deg || (nextOff & static_cast<int64_t>(BLK_SIZE - 1u)) == 0) {
                uint32_t blkIdx = static_cast<uint32_t>(off >> BLK_SHIFT);
                if (blkIdx < MAX_BLOCKS) blkAccPtr[blkIdx] = totalW;
            }
        }

        uint64_t target = SoftF64Mul(SoftF64FromFloat(RandToFloat(rRaw)), totalW);
        uint32_t totalBlocks = static_cast<uint32_t>((deg + static_cast<int64_t>(BLK_SIZE - 1u)) >> BLK_SHIFT);
        uint32_t recBlocks = (totalBlocks < MAX_BLOCKS) ? totalBlocks : MAX_BLOCKS;
        uint64_t acc = 0ULL;
        int64_t jumpOff = 0;
        for (uint32_t b = 0u; b < recBlocks; ++b) {
            if (SoftF64Gt(blkAccPtr[b], target)) {
                jumpOff = static_cast<int64_t>(b) << BLK_SHIFT;
                break;
            }
            acc = blkAccPtr[b];
            int64_t bStart = static_cast<int64_t>(b) << BLK_SHIFT;
            int64_t bRem = deg - bStart;
            uint32_t bLen = (bRem > static_cast<int64_t>(BLK_SIZE)) ? BLK_SIZE : static_cast<uint32_t>(bRem);
            jumpOff = bStart + static_cast<int64_t>(bLen);
        }

        for (int64_t off = jumpOff; off < deg; off += static_cast<int64_t>(CUR_CHUNK)) {
            int64_t rem = deg - off;
            uint32_t cnt = (rem > static_cast<int64_t>(CUR_CHUNK)) ? CUR_CHUNK : static_cast<uint32_t>(rem);
            LoadColChunk(curNbrUb, start + off, cnt);
            int64_t chunkStart = start + off;
            for (uint32_t i = 0u; i < cnt; ++i) {
                int64_t x = curNbrPtr[i];
                uint8_t tag = EvalSingleTag(x, chunkStart + static_cast<int64_t>(i), prev, prevMode, ovL, ovR);
                uint64_t wBits = (tag == 0u) ? invPBits : ((tag == 1u) ? F64_ONE_BITS : invQBits);
                acc = SoftF64Add(acc, wBits);
                if (SoftF64Gt(acc, target)) return x;
            }
        }
        return lastX;
    }

    TPipe pipe;
    const __gm__ int64_t *rpGmPtr = nullptr;
    const __gm__ int64_t *colGmPtr = nullptr;
    GlobalTensor<int64_t> colGm;
    GlobalTensor<int64_t> seedGm;
    GlobalTensor<DT_RAND> randGm;
    GlobalTensor<int64_t> outGm;
    GlobalTensor<uint32_t> gmBitsetGm;

    TBuf<TPosition::VECIN> seedBuf;
    TBuf<TPosition::VECIN> randBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECIN> curNbrBuf;
    TBuf<TPosition::VECIN> prevNbrBuf;
    TBuf<TPosition::VECCALC> tagBuf;
    TBuf<TPosition::VECCALC> blkSummaryBuf;
    TBuf<TPosition::VECCALC> lookupBuf;

    LocalTensor<int64_t> seedUb;
    LocalTensor<DT_RAND> randUb;
    LocalTensor<int64_t> outUb;
    LocalTensor<int64_t> curNbrUb;
    LocalTensor<int64_t> prevNbrUb;
    LocalTensor<uint8_t> tagUb;
    LocalTensor<uint64_t> blkAccUb;
    LocalTensor<uint32_t> lookupU32Ub;
    LocalTensor<uint16_t> hashStampsUb;

    const __ubuf__ int64_t *seedUbPtr = nullptr;
    const __ubuf__ DT_RAND *randUbPtr = nullptr;
    __ubuf__ int64_t *outUbPtr = nullptr;
    const __ubuf__ int64_t *curNbrPtr = nullptr;
    const __ubuf__ int64_t *prevNbrPtr = nullptr;
    __ubuf__ uint8_t *tagPtr = nullptr;
    __ubuf__ uint64_t *blkAccPtr = nullptr;
    __ubuf__ uint32_t *lookupU32Ptr = nullptr;
    __ubuf__ uint16_t *hashStampsPtr = nullptr;

    int64_t numNodes = 0;
    int64_t numEdges = 0;
    uint64_t uNumNodes = 0;
    uint64_t uNumEdges = 0;
    uint32_t batchSize = 0;
    uint32_t walkLength = 0;
    uint32_t outStride = 0;
    uint32_t coreStart = 0;
    uint32_t coreCount = 0;
    uint32_t gmBitsetWords = 0;
    uint32_t ubBitsetClearWords = 0;

    uint64_t invPBits = F64_ONE_BITS;
    uint64_t invQBits = F64_ONE_BITS;
    uint32_t intWP = 1u;
    uint32_t intW1 = 1u;
    uint32_t intWQ = 1u;
    bool qIsOne = true;
    bool dyadicWeights = false;
    bool useUbBitset = true;
    bool hasGmBitset = false;

    uint32_t lookupContent = LOOKUP_UNINIT;
    bool bitsetDirty = false;
    bool bitsetCanSparseClear = false;
    bool gmBitsetUsed = false;
    bool hashInited = false;
    uint16_t curStamp = 0u;
    int64_t cachedPrev = -1;
    uint32_t cachedPrevMode = 0u;
    uint32_t cachedPrevDeg = 0u;
};

