#pragma once

#include "radius_resident.h"

template <typename T, uint32_t FixedK, bool Cert = false> class StagedRadius : public ResidentRadius<T, 2> {
    using Base = ResidentRadius<T, 2>;
    static constexpr uint32_t D = 2;
    using Base::arena;
    using Base::AxisKeys;
    using Base::Boundary;
    using Base::Buf;
    using Base::Compact;
    using Base::Deinterleave;
    using Base::gridPlane;
    using Base::gridPrefix;
    using Base::gridReady;
    using Base::HitCount;
    using Base::InitComponentMask;
    using Base::k;
    using Base::listWidth;
    using Base::Load;
    using Base::loaded;
    using Base::LoadX;
    using Base::MAP;
    using Base::Min;
    using Base::NX;
    using Base::origin;
    using Base::outGM;
    using Base::pipe;
    using Base::PREFIX;
    using Base::Q;
    using Base::scale;
    using Base::Scan2DWave;
    using Base::Scan3D;
    using Base::side;
    using Base::sideShift;
    using Base::SLOTS;
    using Base::stride;
    using Base::TILE;
    using Base::WAVE;
    using Base::xBegin;
    using Base::xEnd;
    using Base::xGM;
    using Base::yF;
    using Base::yGM;
    using typename Base::Buffers;
    static constexpr uint32_t FIRST = FixedK == 4 ? 3072 : 2048, NEXT = 2048, SMALL = 16;
    static constexpr uint32_t MAX_STAGE = 3072;
    uint32_t stageBegin, stageStop, stageMaskPitch, indexed;
    float stageLo[D], stageHi[D];
    int orderedAxis = -1;
    bool staged, edited;

    __aicore__ inline uint32_t K() const { return FixedK ? FixedK : k; }

    // Cooperative prefix grid (G=32, 64 KiB split SoA [tblXY(32K) + tblID(32K)], 4-copy L2 slice replication):
    // - Dual-prefix: P_BUILD=1024 (zero pitch=512 build skew) + P_UB=1664 (zero GM spill)
    // - fp16: exact native half[16] XY0 -> fp32 (0 shell); fp32: cell-local int16[16] XY0 (~27 shell across chip!)
    // - int16 IDs throughout table & whole-core resident int16 allOut (13.4 KiB)
    // - 4-copy replicated table inside 4 group-owner out slices + async per-group reader-done flags (1x SyncAll!)
    class CertifiedCells {
        static constexpr int G = RADIUS_CERT_GRID, P_UB = RADIUS_CERT_PREFIX, P_BUILD = 1024,
                             W = RADIUS_CERT_PAGE, W1 = 8, R = RADIUS_CERT_QUERIES, QGROUP = 512,
                             CELLS = G * G, SUPER_CAP = 1680, TAIL_CAP = 320, TAIL_CHUNK = 256;
        static constexpr int P_STRIDE = 1696; // 6,784 B = 13*512 + 128 B (staggers coord[0] vs coord[1])
        static_assert(G == 32 && P_BUILD == 1024 && P_UB == 1664 && W == 16 && R == 256 && QGROUP == 512);
        static constexpr uint32_t XY_BYTES = static_cast<uint32_t>(CELLS) * 32u; // 32,768 B (32 KiB)
        static constexpr uint32_t ID_BYTES = static_cast<uint32_t>(CELLS) * 32u; // 32,768 B (32 KiB)
        static constexpr uint32_t SCR_BYTES = 66560u; // 65 KiB -> exact 191.00 KiB total UB!
        static_assert(XY_BYTES + ID_BYTES + 1280u <= static_cast<uint32_t>(RADIUS_CERT_BYTES));

        struct alignas(512) Memory {
            uint8_t tblXY[XY_BYTES];          // 0 .. 32,768 B (32 KiB, mod512=0; [X0[8], Y0[8]] int16/half)
            uint8_t tblID[ID_BYTES];          // 32,768 .. 65,536 B (32 KiB, mod512=0; ID[16] int16)
            float coord[2][P_STRIDE];         // 65,536 .. 79,104 B (13,568 B)
            uint8_t _padCoord[256];           // 79,104 .. 79,360 B (mod512=0!)
            uint32_t lut[7 * 256];            // 79,360 .. 86,528 B (7,168 B, mod512=0)
            int32_t ramp512[QGROUP];          // 86,528 .. 88,576 B (2,048 B: [0..511])
            int32_t q4Ramp[256];              // 88,576 .. 89,600 B (1,024 B)
            uint16_t mask3f3f[128];           // 89,600 .. 89,856 B (256 B)
            uint16_t pat0f0f[256];            // 89,856 .. 90,368 B (512 B: 0x0f0f)
            uint16_t patHi[128];              // 90,368 .. 90,624 B (256 B: 0xf0f0)
            uint8_t full8Mask[128];           // 90,624 .. 90,752 B
            uint8_t short8Mask[128];          // 90,752 .. 90,880 B
            uint8_t shBit[128];               // 90,880 .. 91,008 B
            uint32_t one32B[32];              // 91,008 .. 91,136 B (mod512=0!)
            float queries[2][QGROUP];         // 91,136 .. 95,232 B (4,096 B, mod512=0)
            float qLoc[2][QGROUP];            // 95,232 .. 99,328 B (4,096 B, mod512=0)
            float oobF[QGROUP];               // 99,328 .. 101,376 B (2,048 B, mod512=0)
            uint32_t cells[QGROUP];           // 101,376 .. 103,424 B (2,048 B, mod512=0; cellIdx * 32)
            uint8_t raw[2 * QGROUP * 4];      // 103,424 .. 107,520 B (4,096 B, mod512=0)
            int32_t tailQ[TAIL_CAP];          // 107,520 .. 108,800 B (1,280 B)
            float tailQx[TAIL_CAP];           // 108,800 .. 110,080 B (1,280 B)
            float tailQy[TAIL_CAP];           // 110,080 .. 111,360 B (1,280 B)
            uint32_t tailCell[TAIL_CAP];      // 111,360 .. 112,640 B (1,280 B)
            int32_t tailLoIx[TAIL_CAP];       // 112,640 .. 113,920 B (1,280 B)
            float tailSh[TAIL_CAP];           // 113,920 .. 115,200 B (1,280 B, mod512=0!)
            int16_t allOut[4 * (SUPER_CAP + 1)];    // +1 dummy slot for branchless FlushTail patch!
            uint8_t _padOut[376];                   // 128,648 .. 129,024 B (mod512=0!)
            uint8_t scratch[SCR_BYTES];       // 129,024 .. 195,584 B (65 KiB -> exact 191.00 KiB!)
        };
        static_assert(sizeof(Memory) == 191 * 1024);
        static_assert(offsetof(Memory, tblID) == 32768u);
        static_assert(offsetof(Memory, lut) % 512 == 0);
        static_assert(offsetof(Memory, queries) % 512 == 0);
        static_assert(offsetof(Memory, allOut) % 512 == 0);
        static_assert(offsetof(Memory, scratch) % 512 == 0);

        static constexpr uint32_t TBLXY_OFF = offsetof(Memory, tblXY);
        static constexpr uint32_t TBLID_OFF = offsetof(Memory, tblID);
        static constexpr uint32_t ALLOUT_BASE = offsetof(Memory, allOut);
        static constexpr uint32_t SCR_BASE = offsetof(Memory, scratch);

        // FlushTail workspace inside SCR_BASE[0..67584) for TAIL_CHUNK = 256 (2048 pairs = 8,192 B/array)
        static constexpr uint32_t FT_PAGE_ALL = SCR_BASE + 0u;      // 8,192 B (256 x 32B, mod512=0)
        static constexpr uint32_t FT_PAGE8    = SCR_BASE + 8192u;   // 4,096 B (256 x 16B, mod512=0)
        static constexpr uint32_t FT_OFF_F    = SCR_BASE + 12544u;  // 8,192 B (2048 floats, mod512=256)
        static constexpr uint32_t FT_OFFSETS  = SCR_BASE + 20992u;  // 8,192 B (2048 int32, mod512=0)
        static constexpr uint32_t FT_DX       = SCR_BASE + 29184u;  // 8,192 B (mod512=0)
        static constexpr uint32_t FT_DY       = SCR_BASE + 37632u;  // 8,192 B (mod512=256, ends @ 45,824)
        static constexpr uint32_t FT_BX       = SCR_BASE + 8448u;   // 8,192 B (mod512=256 vs DX@0; reuses PAGE8+OFF_F!)
        static constexpr uint32_t FT_BY       = SCR_BASE + 16896u;  // 8,192 B (mod512=0   vs DY@256; reuses OFF_F+OFF!)
        static constexpr uint32_t FT_HIMASK8  = SCR_BASE + 46080u;  //   512 B (mod512=0, ends @ 46,592)
        // FlushTail decode & spill buffers inside SCR_BASE[8192..46080) after hiMask8 is ready
        static constexpr uint32_t FT_HI_MH    = SCR_BASE + 8448u;   //   512 B (mod512=256)
        static constexpr uint32_t FT_HIIX     = SCR_BASE + 9216u;   // 1,024 B (mod512=0)
        static constexpr uint32_t FT_PKT0     = SCR_BASE + 10240u;  // 1,024 B (mod512=0)
        static constexpr uint32_t FT_CNT      = SCR_BASE + 11264u;  // 1,024 B (mod512=0)
        static constexpr uint32_t FT_PKT1     = SCR_BASE + 12544u;  // 1,024 B (mod512=256)
        static constexpr uint32_t FT_CLEAN    = SCR_BASE + 13568u;  // 1,024 B (mod512=256)
        static constexpr uint32_t FT_HF       = SCR_BASE + 14848u;  // 2,048 B (mod512=0)
        static constexpr uint32_t FT_DECOFF   = SCR_BASE + 17152u;  // 4,096 B (mod512=256)
        static constexpr uint32_t FT_ROWBASE  = SCR_BASE + 21504u;  // 4,096 B (mod512=0)
        static constexpr uint32_t FT_OUTID16  = SCR_BASE + 25600u;  // 2,048 B (1024 int16, mod512=0)
        static constexpr uint32_t FT_SHMASK   = SCR_BASE + 27648u;  //   256 B
        static constexpr uint32_t FT_SHMASK2  = SCR_BASE + 27904u;  //   256 B
        static constexpr uint32_t FT_SHIDX    = SCR_BASE + 28160u;  // 1,024 B
        static constexpr uint32_t FT_FULL16   = SCR_BASE + 29184u;  //   512 B (ends @ 29,696 < 30,720)

        __gm__ T *xGm, *yGm;
        __gm__ int64_t *outGm;
        __gm__ uint8_t *copyXyGm[4], *copyIdGm[4];
        int nCopies;
        float gridLo[2], gridHi[2], pad[2], step, inv;
        float locLim, qScale, stepQScale, r2LoQ, r2HiQ;
        int tailTotal;
        bool batchMissing;

        template <typename U> __aicore__ static inline __ubuf__ U *UB(uint32_t byteOff) {
            return reinterpret_cast<__ubuf__ U *>(static_cast<uintptr_t>(byteOff));
        }
        __aicore__ static inline uint32_t UBAddr(const __ubuf__ void *p) {
            return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
        }
        __aicore__ static inline int IMin(int a, int b) { return a < b ? a : b; }
        __aicore__ static inline float MaxAbs(float a, float b) {
            a = a < 0.f ? -a : a;
            b = b < 0.f ? -b : b;
            return a > b ? a : b;
        }
        __aicore__ static inline void Deinterleave2D(__ubuf__ float *dst, int pitch, __ubuf__ float *src, int pairs) {
            auto *s = reinterpret_cast<__ubuf__ uint32_t *>(src);
            auto *d = reinterpret_cast<__ubuf__ uint32_t *>(dst);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(pairs));
            vreducev2(d, s, s, 1, 1, 1, 8, 0);
            vreducev2(d + pitch, s, s, 1, 1, 2, 8, 0);
            set_mask_norm();
        }
        __attribute__((noinline, section(".radius_cert_cold"))) __aicore__ static void FetchPad(
            uint32_t ubOff, __gm__ T *gm, uint32_t elemCount) {
            GlobalTensor<T> src;
            src.SetGlobalBuffer(gm);
            LocalTensor<T> dst(TPosition::VECCALC, ubOff, (elemCount + 31u) & ~31u);
            DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(elemCount * sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
        }
        __aicore__ static inline void Fetch(uint32_t ubOff, __gm__ T *gm, uint32_t elemOff, uint32_t elemCount) {
            const uint32_t offBytes = elemOff * static_cast<uint32_t>(sizeof(T));
            const uint32_t lenBytes = elemCount * static_cast<uint32_t>(sizeof(T));
            if (((offBytes | lenBytes) & 31u) == 0u) {
                copy_gm_to_ubuf(UB<void>(ubOff), gm + elemOff, 0, 1, static_cast<uint16_t>(lenBytes >> 5), 0, 0);
            } else {
                FetchPad(ubOff, gm + elemOff, elemCount);
            }
        }

        // Inline polling helper for group-owner cores before overwriting their replicated table copy (~184 B).
        __aicore__ static inline void WaitGroupReadersDone(__gm__ uint8_t *flagPtr, int readers) {
            auto *buf = UB<uint32_t>(SCR_BASE);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            for (;;) {
                copy_gm_to_ubuf(buf, flagPtr, 0, 1, static_cast<uint16_t>(readers), 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                uint32_t acc = 1u;
                for (int c = 0; c < readers; ++c) acc &= buf[c * 8];
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID3);
                if (acc) break;
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }

        // Cold Pass-2 GM tile scan ONLY when queries still have < 4 hits after resident UB prefix [0..P_UB).
        // Reads gmLocal @ SCR+29184, gmK @ SCR+29696; uses SCR+[30720..45568), disjoint from all live buffers.
        __attribute__((noinline, aligned(4096), section(".radius_cert_cold"))) __aicore__ static void SpillCertGM(
            __gm__ T *xGmPtr, int gmLive, int tailOff, int nTotal, float r2, bool &hasMissing) {
            auto *tailQx = UB<float>(offsetof(Memory, tailQx)) + tailOff;
            auto *tailQy = UB<float>(offsetof(Memory, tailQy)) + tailOff;
            auto *hiOutId16 = UB<int16_t>(FT_OUTID16);
            auto *gmLocal = UB<int16_t>(SCR_BASE + 29184u);
            auto *gmK = UB<int8_t>(SCR_BASE + 29696u);

            auto *gx = UB<float>(SCR_BASE + 30720u);           // 2 KiB
            auto *gy = UB<float>(SCR_BASE + 32768u);           // 2 KiB
            auto *dx = UB<float>(SCR_BASE + 34816u);           // 2 KiB
            auto *dy = UB<float>(SCR_BASE + 36864u);           // 2 KiB
            auto *spRawF = UB<float>(SCR_BASE + 38912u);       // 4 KiB
            constexpr uint32_t spRawOff = SCR_BASE + 38912u;
            constexpr uint32_t spRawHOff = SCR_BASE + 43008u;  // 2 KiB
            auto *spMask = UB<uint8_t>(SCR_BASE + 45056u);     // 512 B (ends @ 45,568 < 46,080)
            auto *spBits = reinterpret_cast<__ubuf__ uint64_t *>(spMask);

            for (int base = P_UB; base < nTotal && gmLive > 0; base += 512) {
                const int len = IMin(512, nTotal - base);
                const uint8_t rep = static_cast<uint8_t>((len + 63) >> 6);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                if constexpr (sizeof(T) == 2) {
                    Fetch(spRawHOff, xGmPtr, static_cast<uint32_t>(2 * base), static_cast<uint32_t>(2 * len));
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                    set_vector_mask(0, ~0ull);
                    vconv_f162f32(spRawF, UB<half>(spRawHOff), static_cast<uint8_t>((2 * len + 63) >> 6), 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                } else {
                    Fetch(spRawOff, xGmPtr, static_cast<uint32_t>(2 * base), static_cast<uint32_t>(2 * len));
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                }
                Deinterleave2D(gx, 512, spRawF, 2 * len);
                pipe_barrier(PIPE_V);

                int nextLive = 0;
                for (int g0 = 0; g0 < gmLive; g0 += 8) {
                    const int batch = IMin(8, gmLive - g0);
                    set_vector_mask(0, ~0ull);
                    for (int bi = 0; bi < batch; ++bi) {
                        const int kLocal = gmLocal[g0 + bi];
                        const float qx = tailQx[kLocal];
                        const float qy = tailQy[kLocal];
                        vadds(dx, gx, -qx, rep, 1, 1, 8, 8);
                        vadds(dy, gy, -qy, rep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmul(dx, dx, dx, rep, 1, 1, 1, 8, 8, 8);
                        vmul(dy, dy, dy, rep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vadd(dx, dx, dy, rep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vcmpvs_le(spMask + bi * 64, dx, r2, rep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    for (int bi = 0; bi < batch; ++bi) {
                        const int kLocal = gmLocal[g0 + bi];
                        int k = gmK[g0 + bi];
                        for (int w = 0; w < static_cast<int>(rep) && k < 4; ++w) {
                            uint64_t b = spBits[bi * 8 + w];
                            while (b && k < 4) {
                                const int j = base + (w << 6) + __builtin_ctzll(b);
                                b &= b - 1;
                                if (j < base + len) hiOutId16[4 * kLocal + k++] = static_cast<int16_t>(j);
                            }
                        }
                        if (k < 4) {
                            gmLocal[nextLive] = static_cast<int16_t>(kLocal);
                            gmK[nextLive] = static_cast<int8_t>(k);
                            ++nextLive;
                        }
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                }
                gmLive = nextLive;
            }
            if (gmLive > 0) {
                hasMissing = true;
                for (int g = 0; g < gmLive; ++g) {
                    const int kLocal = gmLocal[g];
                    for (int k = gmK[g]; k < 4; ++k) hiOutId16[4 * kLocal + k] = static_cast<int16_t>(-1);
                }
            }
        }

        __aicore__ inline void Build(int from, int end, const RadiusTilingData &t) {
            if (from >= end) return;
            constexpr int Capacity = 8192;
            constexpr uint32_t stOff = TBLID_OFF; // 32 KiB staging inside tblID[0..32768)
            auto *coord = UB<float>(offsetof(Memory, coord));
            auto *ramp512 = UB<int32_t>(offsetof(Memory, ramp512));

            // Fixed staging inside tblID[0..32768) for P_BUILD = 1024 (4 KiB/float plane, 2 KiB/i16 plane)
            auto *rowYNear   = UB<float>(stOff + 0u);       // 4,096 B
            auto *stripX     = UB<float>(stOff + 4096u);    // 4,096 B
            auto *yNearC     = UB<float>(stOff + 8192u);    // 4,096 B
            auto *rankedIds  = UB<int16_t>(stOff + 12288u); // 2,048 B
            auto *seq        = UB<int16_t>(stOff + 14336u); // 2,048 B
            auto *rowMask    = UB<uint8_t>(stOff + 16384u); //   256 B
            auto *centers    = UB<float>(stOff + 16640u);   //   256 B
            auto *repCenters = UB<float>(stOff + 16896u);   // 1,024 B
            auto *maskMay    = UB<uint8_t>(stOff + 17920u); // 1,024 B
            auto *outId16_0  = UB<int16_t>(stOff + 18944u); // 1,024 B (slot 0)
            auto *outId16_1  = UB<int16_t>(stOff + 19968u); // 1,024 B (slot 1)
            auto *first8_16  = UB<int16_t>(stOff + 20992u); //   512 B
            auto *idF        = UB<float>(stOff + 21504u);   // 1,024 B
            auto *id32       = UB<int32_t>(stOff + 22528u); // 1,024 B
            auto *outX0      = UB<float>(stOff + 23552u);   // 1,024 B
            auto *outY0      = UB<float>(stOff + 24576u);   // 1,024 B
            auto *inter      = UB<float>(stOff + 25600u);   // 2,048 B
            auto *packXY0    = UB<uint8_t>(stOff + 27648u); // 1,024 B (slot 0)
            auto *packXY1    = UB<uint8_t>(stOff + 28672u); // 1,024 B (slot 1, ends @ 29,696 <= 32,768)

            // Large 32+32 KiB scratch: near @ tblXY[0..32768) (mod512=0), thresh @ SCR_BASE+256 (mod512=256).
            auto *near   = UB<float>(TBLXY_OFF);
            auto *thresh = UB<float>(SCR_BASE + 256u);
            auto *mayId  = UB<int16_t>(TBLXY_OFF);

            set_vector_mask(0, (1ull << G) - 1ull);
            vconv_s322f32(centers, ramp512, 1, 1, 1, 8, 8);
            set_mask_count();
            set_vector_mask(0, 2 * QGROUP);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(seq),
                      reinterpret_cast<__ubuf__ uint16_t *>(ramp512),
                      reinterpret_cast<__ubuf__ uint16_t *>(ramp512), 1, 1, 1, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vadds(seq + 512, seq, int16_t(512), 4, 1, 1, 8, 8);
            vector_dup(UB<uint16_t>(offsetof(Memory, pat0f0f)), static_cast<uint16_t>(0x0f0fu), 2, 1, 1, 8, 0);
            set_vector_mask(0, (1ull << G) - 1ull);
            vadds(centers, centers, 0.5f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(centers, centers, step, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(centers, centers, gridLo[0], 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(repCenters),
                  reinterpret_cast<__ubuf__ uint32_t *>(centers), 1, 8, static_cast<uint8_t>(G >> 3));
            pipe_barrier(PIPE_V);

            float marginY = 0.5f * step + pad[1];
            float marginX = 0.5f * step + pad[0];
            float r2Hi = t.r2 * 1.000004f;
            int mteIter = 0;

            for (int c = from; c < end;) {
                const int row = c / G;
                const int stop = IMin(end, (row + 1) * G);
                const float cy = gridLo[1] + (static_cast<float>(row) + 0.5f) * step;
                set_vector_mask(0, ~0ull);
                vadds(rowYNear, coord + P_STRIDE, -cy, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vabs(rowYNear, rowYNear, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(rowYNear, rowYNear, -marginY, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmaxs(rowYNear, rowYNear, 0.f, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmul(rowYNear, rowYNear, rowYNear, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcmpvs_le(rowMask, rowYNear, r2Hi, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 8);
                vector_dup(stripX, 3.40282346e38f, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 0);
                vector_dup(yNearC, 3.40282346e38f, static_cast<uint8_t>(P_BUILD >> 6), 1, 1, 8, 0);
                pipe_barrier(PIPE_V);

                auto *rm32 = reinterpret_cast<__ubuf__ uint32_t *>(rowMask);
                auto *rm16 = reinterpret_cast<__ubuf__ uint16_t *>(rowMask);
                set_mask_count();
                set_vector_mask(0, P_BUILD);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(stripX),
                          reinterpret_cast<__ubuf__ uint32_t *>(coord), rm32, 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(yNearC),
                          reinterpret_cast<__ubuf__ uint32_t *>(rowYNear), rm32, 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(rankedIds),
                          reinterpret_cast<__ubuf__ uint16_t *>(seq), rm16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                const int kept = static_cast<int>(get_rsvd_cnt());
                const int pitch = kept ? ((kept + 255) & ~255) : 256;
                const uint8_t repP = static_cast<uint8_t>(pitch >> 6);

                if (kept > 0) {
                    set_vector_mask(0, ~0ull);
                    vmuls(yNearC, yNearC, -1.f, repP, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(yNearC, yNearC, r2Hi, repP, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmaxs(yNearC, yNearC, 0.f, repP, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vsqrt(yNearC, yNearC, repP, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(yNearC, yNearC, marginX, repP, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                const int maxCols = kept ? ((Capacity / pitch) & ~7) : G;
                const uint8_t rStride = static_cast<uint8_t>(pitch >> 3);
                while (c < stop) {
                    const int cols = IMin(stop - c, maxCols);
                    const int slot = mteIter & 1;
                    if (mteIter >= 2) wait_flag(PIPE_MTE3, PIPE_V, slot ? EVENT_ID1 : EVENT_ID0);
                    auto *outId16 = slot ? outId16_1 : outId16_0;
                    auto *packXY = slot ? packXY1 : packXY0;

                    if (kept > 0) {
                        const int size = cols * pitch;
                        const uint8_t repS = static_cast<uint8_t>(size >> 6);
                        set_vector_mask(0, ~0ull);
                        for (int x = 0; x < pitch; x += 64) {
                            vsub(near + x, stripX + x, repCenters + (c % G) * 8,
                                 static_cast<uint8_t>(cols), 1, 1, 0, rStride, 0, 1);
                            vadds(thresh + x, yNearC + x, 0.f, static_cast<uint8_t>(cols), 1, 1, rStride, 0);
                        }
                        pipe_barrier(PIPE_V);
                        vabs(near, near, repS, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vcmpv_le(maskMay, near, thresh, repS, 1, 1, 1, 8, 8, 8);
                        const uint8_t s16 = static_cast<uint8_t>(pitch >> 4);
                        set_vector_mask(0, 0xffffull);
                        vector_dup(mayId, static_cast<int16_t>(P_UB), static_cast<uint8_t>(cols), 1, 1, s16, 0);
                        pipe_barrier(PIPE_V);

                        auto *mMay16 = reinterpret_cast<__ubuf__ uint16_t *>(maskMay);
                        auto *rk16 = reinterpret_cast<__ubuf__ uint16_t *>(rankedIds);
                        const int step16 = pitch >> 4;
                        set_mask_count();
                        set_vector_mask(0, kept);
                        for (int k = 0; k < cols; ++k) {
                            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(mayId + k * pitch),
                                      rk16, mMay16 + k * step16, 1, 1, 0, 8, 0);
                        }
                        set_mask_norm();
                        pipe_barrier(PIPE_V);

                        const uint16_t gap16 = static_cast<uint16_t>((pitch >> 4) - 1);
                        copy_ubuf_to_ubuf(outId16, mayId, 0, static_cast<uint16_t>(cols), 1, gap16, 0);
                    } else {
                        set_vector_mask(~0ull, ~0ull);
                        vector_dup(outId16, static_cast<int16_t>(P_UB),
                                   static_cast<uint8_t>((cols * 16 + 127) >> 7), 1, 1, 8, 0);
                    }
                    pipe_barrier(PIPE_V);

                    // Extract first 8 int16 IDs per cell -> gather exact coords!
                    set_mask_count();
                    set_vector_mask(0, static_cast<uint64_t>(cols * 8));
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(first8_16),
                              reinterpret_cast<__ubuf__ uint32_t *>(outId16),
                              UB<uint32_t>(offsetof(Memory, pat0f0f)), 1, 1, 0, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);

                    const uint8_t repC8 = static_cast<uint8_t>(cols >> 3);
                    set_vector_mask(0, ~0ull);
                    vconv_s162f32(idF, first8_16, repC8, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vconv_f322s32a(id32, idF, repC8, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vshl(reinterpret_cast<__ubuf__ uint32_t *>(id32),
                         reinterpret_cast<__ubuf__ uint32_t *>(id32), 2u, repC8, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(outX0),
                            reinterpret_cast<__ubuf__ uint32_t *>(id32), UBAddr(coord), 8, repC8);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(outY0),
                            reinterpret_cast<__ubuf__ uint32_t *>(id32), UBAddr(coord + P_STRIDE), 8, repC8);
                    pipe_barrier(PIPE_V);

                    if constexpr (sizeof(T) == 4) {
                        vsub(outX0, outX0, repCenters + (c % G) * 8, repC8, 1, 1, 1, 8, 8, 8);
                        vadds(outY0, outY0, -cy, repC8, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    copy_ubuf_to_ubuf(inter + 0u, outX0, 0, static_cast<uint16_t>(cols), 1, 0, 1);
                    copy_ubuf_to_ubuf(inter + 8u, outY0, 0, static_cast<uint16_t>(cols), 1, 0, 1);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0, ~0ull);
                    if constexpr (sizeof(T) == 4) {
                        vmuls(inter, inter, qScale, static_cast<uint8_t>(2 * repC8), 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmins(inter, inter, 32767.0f, static_cast<uint8_t>(2 * repC8), 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vconv_f322s16r(reinterpret_cast<__ubuf__ int16_t *>(packXY), inter,
                                       static_cast<uint8_t>(2 * repC8), 1, 1, 4, 8);
                    } else {
                        vconv_f322f16r(reinterpret_cast<__ubuf__ half *>(packXY), inter,
                                       static_cast<uint8_t>(2 * repC8), 1, 1, 4, 8);
                    }

                    const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    const uint16_t cBlks = static_cast<uint16_t>(cols); // 32 B/cell!
                    const uint32_t cOff = static_cast<uint32_t>(c) * 32u;
                    for (int g = 0; g < nCopies; ++g) {
                        copy_ubuf_to_gm(copyXyGm[g] + cOff, packXY, 0, 1, cBlks, 0, 0);
                        copy_ubuf_to_gm(copyIdGm[g] + cOff, outId16, 0, 1, cBlks, 0, 0);
                    }
                    set_flag(PIPE_MTE3, PIPE_V, ev);
                    ++mteIter;
                    c += cols;
                }
            }
            if (mteIter >= 1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if (mteIter >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        // Prime uses ONLY scratch[0..17152), 100% disjoint from tail[] and allOut[]!
        __aicore__ inline void Prime(int n) {
            auto *queries = UB<float>(offsetof(Memory, queries));
            auto *cells   = UB<uint32_t>(offsetof(Memory, cells));
            auto *v  = UB<float>(SCR_BASE + 0u);         // 4,096 B (mod512=0)
            auto *vc = UB<float>(SCR_BASE + 4352u);      // 4,096 B (mod512=256)
            auto *k  = UB<int32_t>(SCR_BASE + 8704u);    // 4,096 B (mod512=0)
            auto *srcF = UB<float>(offsetof(Memory, raw));
            if constexpr (sizeof(T) == 2) {
                srcF = UB<float>(SCR_BASE + 12800u);     // 4,096 B
                set_vector_mask(0, ~0ull);
                vconv_f162f32(srcF, UB<half>(offsetof(Memory, raw)), static_cast<uint8_t>((2 * n + 63) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            Deinterleave2D(queries, QGROUP, srcF, 2 * n);
            pipe_barrier(PIPE_V);
            const uint8_t repQ = static_cast<uint8_t>((n + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vadds(v, queries, -gridLo[0], repQ, 1, 1, 8, 8);
            vadds(v + QGROUP, queries + QGROUP, -gridLo[1], repQ, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(v, v, inv, repQ, 1, 1, 8, 8);
            vmuls(v + QGROUP, v + QGROUP, inv, repQ, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (sizeof(T) == 4) {
                auto *absX = UB<float>(SCR_BASE + 12800u);  // 2,048 B
                auto *absY = UB<float>(SCR_BASE + 15104u);  // 2,048 B
                auto *oobF = UB<float>(offsetof(Memory, oobF));
                auto *qLoc = UB<float>(offsetof(Memory, qLoc));
                vmaxs(vc, v, 0.f, repQ, 1, 1, 8, 8);
                vmaxs(vc + QGROUP, v + QGROUP, 0.f, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmins(vc, vc, static_cast<float>(G - 1), repQ, 1, 1, 8, 8);
                vmins(vc + QGROUP, vc + QGROUP, static_cast<float>(G - 1), repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f322s32f(k, vc, repQ, 1, 1, 8, 8);
                vconv_f322s32f(k + QGROUP, vc + QGROUP, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_s322f32(vc, k, repQ, 1, 1, 8, 8);
                vconv_s322f32(vc + QGROUP, k + QGROUP, repQ, 1, 1, 8, 8);
                vshl(cells, reinterpret_cast<__ubuf__ uint32_t *>(k + QGROUP), 5u, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vsub(qLoc, v, vc, repQ, 1, 1, 1, 8, 8, 8);
                vsub(qLoc + QGROUP, v + QGROUP, vc + QGROUP, repQ, 1, 1, 1, 8, 8, 8);
                auto *cellsS = reinterpret_cast<__ubuf__ int32_t *>(cells);
                vadd(cellsS, cellsS, k, repQ, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(qLoc, qLoc, -0.5f, repQ, 1, 1, 8, 8);
                vadds(qLoc + QGROUP, qLoc + QGROUP, -0.5f, repQ, 1, 1, 8, 8);
                vshl(cells, cells, 5u, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vabs(absX, qLoc, repQ, 1, 1, 8, 8);
                vabs(absY, qLoc + QGROUP, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmuls(qLoc, qLoc, stepQScale, repQ, 1, 1, 8, 8);
                vmuls(qLoc + QGROUP, qLoc + QGROUP, stepQScale, repQ, 1, 1, 8, 8);
                vmax(absX, absX, absY, repQ, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(absX, absX, -0.5f, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmaxs(oobF, absX, 0.0f, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmaxs(v, v, 0.f, repQ, 1, 1, 8, 8);
                vmaxs(v + QGROUP, v + QGROUP, 0.f, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmins(v, v, static_cast<float>(G - 1), repQ, 1, 1, 8, 8);
                vmins(v + QGROUP, v + QGROUP, static_cast<float>(G - 1), repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f322s32f(k, v, repQ, 1, 1, 8, 8);
                vconv_f322s32f(k + QGROUP, v + QGROUP, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vshl(cells, reinterpret_cast<__ubuf__ uint32_t *>(k + QGROUP), 5u, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                auto *cellsS = reinterpret_cast<__ubuf__ int32_t *>(cells);
                vadd(cellsS, cellsS, k, repQ, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vshl(cells, cells, 5u, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        // Single-shot 512-query Stage-1 scoring using ONLY tblXY (overlaps 100% with tblID DMA!).
        // Outputs mask0 @ SCR_BASE+0; for fp32 also outputs shF @ SCR_BASE+42240 & shBit (ZERO V->S sync!).
        __aicore__ inline void ScoreStage1Group(int count, float r2) {
            const int rows = (count + 7) & ~7;
            const uint8_t repR8 = static_cast<uint8_t>(rows >> 3);    // <= 64
            const uint8_t rep16 = static_cast<uint8_t>(repR8 << 1);   // <= 128
            auto *cells = UB<uint32_t>(offsetof(Memory, cells));
            auto *qSrc = UB<float>(sizeof(T) == 4 ? offsetof(Memory, qLoc) : offsetof(Memory, queries));

            auto *mask0 = UB<uint8_t>(SCR_BASE + 0u);
            auto *rawXY = UB<uint32_t>(SCR_BASE + 512u);   // 16 KiB (mod512=0)
            auto *bxy   = UB<float>(SCR_BASE + 512u);      // 32 KiB (mod512=0; ends @ 33,280)
            auto *dxy   = UB<float>(SCR_BASE + 33536u);    // 32 KiB (mod512=256 vs bxy@0; ends @ 66,304 <= 66,560!)

            set_vector_mask(~0ull, ~0ull);
            vgatherb(rawXY, cells, TBLXY_OFF, 8, 1, repR8);
            pipe_barrier(PIPE_V);

            set_vector_mask(0, ~0ull);
            if constexpr (sizeof(T) == 4) {
                vconv_s162f32(dxy, reinterpret_cast<__ubuf__ int16_t *>(rawXY), rep16, 1, 1, 8, 4);
            } else {
                vconv_f162f32(dxy, reinterpret_cast<__ubuf__ half *>(rawXY), rep16, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);

            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bxy),
                  reinterpret_cast<__ubuf__ uint32_t *>(qSrc), 2, 16, repR8);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bxy + 8),
                  reinterpret_cast<__ubuf__ uint32_t *>(qSrc + QGROUP), 2, 16, repR8);
            pipe_barrier(PIPE_V);

            set_vector_mask(0, ~0ull);
            vsub(dxy, dxy, bxy, rep16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(dxy, dxy, dxy, rep16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(bxy, dxy, dxy + 8, repR8, 1, 2, 2, 8, 16, 16);
            pipe_barrier(PIPE_V);

            if constexpr (sizeof(T) == 4) {
                auto *maskHi = UB<uint8_t>(SCR_BASE + 33280u);
                auto *maskShell = UB<uint8_t>(SCR_BASE + 33792u);
                auto *shH = UB<half>(SCR_BASE + 34304u);
                auto *shF = UB<float>(SCR_BASE + 42240u); // Survives Stage1DecodeAndQueue (disjoint from [0..42000)!)
                auto *shBit = UB<uint8_t>(offsetof(Memory, shBit));
                const uint8_t qRep16 = static_cast<uint8_t>((count + 127) >> 7);
                const uint8_t qRep32 = static_cast<uint8_t>(qRep16 << 1);

                vcmpvs_le(mask0, bxy, r2LoQ, repR8, 1, 1, 8, 8);
                vcmpvs_le(maskHi, bxy, r2HiQ, repR8, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(~0ull, ~0ull);
                vsub(reinterpret_cast<__ubuf__ int16_t *>(maskShell),
                     reinterpret_cast<__ubuf__ int16_t *>(maskHi),
                     reinterpret_cast<__ubuf__ int16_t *>(mask0), 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_u82f16(shH, maskShell, qRep16, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                vconv_f162f32(shF, shH, qRep32, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vadd(shF, shF, UB<float>(offsetof(Memory, oobF)), qRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcmpvs_gt(shBit, shF, 0.0f, qRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vcmpvs_le(mask0, bxy, r2, repR8, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        // Dense batched Stage-2 tail flush directly into resident int16 allOut[]!
        __aicore__ inline void FlushTailToAllOut(const RadiusTilingData &t) {
            if (tailTotal <= 0) return;
            constexpr uint32_t lutOff = offsetof(Memory, lut);
            constexpr uint32_t coordOff = offsetof(Memory, coord);
            auto *tailQ    = UB<int32_t>(offsetof(Memory, tailQ));
            auto *tailQx   = UB<float>(offsetof(Memory, tailQx));
            auto *tailQy   = UB<float>(offsetof(Memory, tailQy));
            auto *tailCell = UB<uint32_t>(offsetof(Memory, tailCell));
            auto *tailLoIx = UB<int32_t>(offsetof(Memory, tailLoIx));
            auto *tailSh   = UB<float>(offsetof(Memory, tailSh));
            auto *allOut   = UB<int16_t>(ALLOUT_BASE);
            auto *ramp512  = UB<int32_t>(offsetof(Memory, ramp512));
            auto *q4Ramp   = UB<int32_t>(offsetof(Memory, q4Ramp));
            auto *mask3f3f = UB<uint16_t>(offsetof(Memory, mask3f3f));
            auto *patHi    = UB<uint32_t>(offsetof(Memory, patHi));

            auto *hiPageAll = UB<int16_t>(FT_PAGE_ALL);
            auto *hiPage8   = UB<int16_t>(FT_PAGE8);
            auto *hiOffF    = UB<float>(FT_OFF_F);
            auto *hiOff     = UB<int32_t>(FT_OFFSETS);
            auto *hiDx      = UB<float>(FT_DX);
            auto *hiDy      = UB<float>(FT_DY);
            auto *hiBx      = UB<float>(FT_BX);
            auto *hiBy      = UB<float>(FT_BY);
            auto *hiMask8   = UB<uint8_t>(FT_HIMASK8);
            auto *hiMH      = UB<half>(FT_HI_MH);
            auto *hiIx      = UB<int32_t>(FT_HIIX);
            auto *hiPkt0    = UB<uint32_t>(FT_PKT0);
            auto *hiCnt     = UB<int32_t>(FT_CNT);
            auto *hiPkt1    = UB<uint32_t>(FT_PKT1);
            auto *hiClean   = UB<uint16_t>(FT_CLEAN);
            auto *hiHf      = UB<half>(FT_HF);
            auto *hiDecOff  = UB<int32_t>(FT_DECOFF);
            auto *hiRowBase = UB<int32_t>(FT_ROWBASE);
            auto *hiOutId16 = UB<int16_t>(FT_OUTID16);
            auto *hiShMask  = UB<uint8_t>(FT_SHMASK);
            auto *hiShMask2 = UB<uint8_t>(FT_SHMASK2);
            auto *hiShIdx   = UB<int32_t>(FT_SHIDX);
            float r2 = t.r2;

            for (int off = 0; off < tailTotal; off += TAIL_CHUNK) {
                const int cn = IMin(TAIL_CHUNK, tailTotal - off); // Multiple of 8, <= 256
                const uint8_t hGroups = static_cast<uint8_t>(cn >> 3);         // <= 32
                const uint8_t hRep32  = static_cast<uint8_t>(cn >> 3);         // <= 32
                const uint8_t cRep16  = static_cast<uint8_t>((cn + 127) >> 7); // 1 or 2
                const uint8_t cRep32  = static_cast<uint8_t>((cn + 63) >> 6);  // 1..4
                const uint8_t hsRep16 = static_cast<uint8_t>((4 * cn + 127) >> 7); // <= 8
                const uint8_t hsRep32 = static_cast<uint8_t>(hsRep16 << 1);        // <= 16

                // 1) Dense vgatherb of 16 int16 IDs -> extract upper 8 -> gather exact FP32 coords!
                set_vector_mask(~0ull, ~0ull);
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(hiPageAll), tailCell + off, TBLID_OFF, 8, 1, hGroups);
                pipe_barrier(PIPE_V);

                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(cn * 8));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hiPage8),
                          reinterpret_cast<__ubuf__ uint32_t *>(hiPageAll), patHi, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                set_vector_mask(0, ~0ull);
                vconv_s162f32(hiOffF, hiPage8, hRep32, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vconv_f322s32a(hiOff, hiOffF, hRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vshl(reinterpret_cast<__ubuf__ uint32_t *>(hiOff),
                     reinterpret_cast<__ubuf__ uint32_t *>(hiOff), 2u, hRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(hiDx),
                        reinterpret_cast<__ubuf__ uint32_t *>(hiOff), coordOff, 8, hRep32);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(hiDy),
                        reinterpret_cast<__ubuf__ uint32_t *>(hiOff), coordOff + P_STRIDE * 4u, 8, hRep32);
                set_vector_mask(~0ull, ~0ull);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(hiBx),
                      reinterpret_cast<__ubuf__ uint32_t *>(tailQx + off), 1, 8, hGroups);
                pipe_barrier(PIPE_V);

                // 2) Exact FP32 distance on upper 8 candidates (ZERO bank conflicts!).
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(hiBy),
                      reinterpret_cast<__ubuf__ uint32_t *>(tailQy + off), 1, 8, hGroups);
                set_vector_mask(0, ~0ull);
                vsub(hiDx, hiDx, hiBx, hRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsub(hiDy, hiDy, hiBy, hRep32, 1, 1, 1, 8, 8, 8);
                vmul(hiDx, hiDx, hiDx, hRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmul(hiDy, hiDy, hiDy, hRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(hiDx, hiDx, hiDy, hRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcmpvs_le(hiMask8, hiDx, r2, hRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);

                // 3) Dense 16-bit LUT decode directly into int16 hiOutId16!
                set_vector_mask(~0ull, ~0ull);
                vconv_u82f16(hiMH, hiMask8, cRep16, 1, 1, 8, 4);
                set_vector_mask(0, ~0ull);
                vgather(hiPkt0, reinterpret_cast<__ubuf__ uint32_t *>(tailLoIx + off), lutOff, 8, cRep32);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(hiCnt),
                        reinterpret_cast<__ubuf__ uint32_t *>(tailLoIx + off), lutOff + 1024u, 8, cRep32);
                vshl(reinterpret_cast<__ubuf__ uint32_t *>(hiRowBase),
                     reinterpret_cast<__ubuf__ uint32_t *>(q4Ramp), 5u,
                     static_cast<uint8_t>(IMin(4, static_cast<int>(hsRep32))), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);

                for (int r0 = 4; r0 < static_cast<int>(hsRep32); r0 += 4) {
                    const uint8_t rLen = static_cast<uint8_t>(IMin(4, static_cast<int>(hsRep32) - r0));
                    vadds(hiRowBase + r0 * 64, hiRowBase, (r0 * 16) * 32, rLen, 1, 1, 8, 8);
                }
                vconv_f162s32a(hiIx, hiMH, cRep32, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vshl(reinterpret_cast<__ubuf__ uint32_t *>(hiIx),
                     reinterpret_cast<__ubuf__ uint32_t *>(hiIx), 2u, cRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(hiIx, hiIx, hiCnt, cRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vgather(hiPkt1, reinterpret_cast<__ubuf__ uint32_t *>(hiIx), lutOff + 2048u, 8, cRep32);
                pipe_barrier(PIPE_V);

                set_vector_mask(~0ull, ~0ull);
                vor(reinterpret_cast<__ubuf__ uint16_t *>(hiPkt0),
                    reinterpret_cast<__ubuf__ uint16_t *>(hiPkt0),
                    reinterpret_cast<__ubuf__ uint16_t *>(hiPkt1), cRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                set_vector_mask(0, ~0ull);
                vcmpvs_lt(hiShMask, reinterpret_cast<__ubuf__ float *>(hiPkt0), 0.f, cRep32, 1, 1, 8, 8);
                if constexpr (sizeof(T) == 4) {
                    vcmpvs_gt(hiShMask2, tailSh + off, 0.0f, cRep32, 1, 1, 8, 8);
                }
                set_vector_mask(~0ull, ~0ull);
                vand(hiClean, reinterpret_cast<__ubuf__ uint16_t *>(hiPkt0), mask3f3f, cRep32, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                if constexpr (sizeof(T) == 4) {
                    set_vector_mask(0, 0xffffull);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(hiShMask),
                        reinterpret_cast<__ubuf__ uint16_t *>(hiShMask),
                        reinterpret_cast<__ubuf__ uint16_t *>(hiShMask2), 1, 1, 1, 1, 8, 8, 8);
                    set_vector_mask(~0ull, ~0ull);
                }

                vconv_u82f16(hiHf, reinterpret_cast<__ubuf__ uint8_t *>(hiClean), hsRep16, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                vconv_f162s32a(hiDecOff, hiHf, hsRep32, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vadd(hiDecOff, hiDecOff, hiRowBase, hsRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                set_vector_mask(~0ull, ~0ull);
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(hiOutId16),
                        reinterpret_cast<__ubuf__ uint32_t *>(hiDecOff), FT_PAGE_ALL, 8, hsRep16);
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(cn));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hiShIdx),
                          reinterpret_cast<__ubuf__ uint32_t *>(ramp512),
                          reinterpret_cast<__ubuf__ uint32_t *>(hiShMask), 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                const int totalShort = static_cast<int>(get_rsvd_cnt());
                if (totalShort > 0) {
                    auto *coord = UB<float>(offsetof(Memory, coord));
                    auto *dx = UB<float>(SCR_BASE + 34816u);
                    auto *dy = UB<float>(SCR_BASE + 36864u);
                    auto *spMask = UB<uint8_t>(SCR_BASE + 45056u);
                    auto *spBits = reinterpret_cast<__ubuf__ uint64_t *>(spMask);
                    auto *gmLocal = UB<int16_t>(SCR_BASE + 29184u);
                    auto *gmK = UB<int8_t>(SCR_BASE + 29696u);
                    int gmLive = 0;

                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                    const int ubEnd = IMin(P_UB, static_cast<int>(t.n));
                    for (int h = 0; h < totalShort; ++h) {
                        const int kLocal = hiShIdx[h];
                        const float qx = tailQx[off + kLocal];
                        const float qy = tailQy[off + kLocal];
                        int k, next;
                        if constexpr (sizeof(T) == 4) {
                            if (tailSh[off + kLocal] > 0.f) {
                                if (qx >= gridLo[0] && qx <= gridHi[0] && qy >= gridLo[1] && qy <= gridHi[1]) {
                                    k = 0;
                                    for (int s = 0; s < W && k < 4; ++s) {
                                        const int j = static_cast<int>(hiPageAll[kLocal * W + s]);
                                        if (j >= P_BUILD) break;
                                        const float ex = coord[j] - qx;
                                        const float ey = coord[P_STRIDE + j] - qy;
                                        const float ex2 = ex * ex;
                                        const float ey2 = ey * ey;
                                        if (ex2 + ey2 <= r2) hiOutId16[4 * kLocal + k++] = static_cast<int16_t>(j);
                                    }
                                    const int lastId = static_cast<int>(hiPageAll[kLocal * W + (W - 1)]);
                                    next = (lastId >= P_BUILD) ? P_BUILD : (lastId + 1);
                                } else {
                                    k = 0;
                                    next = 0;
                                }
                            } else {
                                const uint16_t m16 = static_cast<uint16_t>(
                                    (static_cast<uint32_t>(tailLoIx[off + kLocal]) >> 2) |
                                    (static_cast<uint32_t>(hiMask8[kLocal]) << 8));
                                k = static_cast<int>(ScalarGetCountOfValue<1>(m16));
                                const int lastId = static_cast<int>(hiPageAll[kLocal * W + (W - 1)]);
                                next = (lastId >= P_BUILD) ? P_BUILD : (lastId + 1);
                            }
                        } else {
                            const uint16_t m16 = static_cast<uint16_t>(
                                (static_cast<uint32_t>(tailLoIx[off + kLocal]) >> 2) |
                                (static_cast<uint32_t>(hiMask8[kLocal]) << 8));
                            k = static_cast<int>(ScalarGetCountOfValue<1>(m16));
                            const int lastId = static_cast<int>(hiPageAll[kLocal * W + (W - 1)]);
                            next = (lastId >= P_BUILD) ? P_BUILD : (lastId + 1);
                        }

                        for (int base = next & ~63; base < ubEnd && k < 4; base += 256) {
                            const int len = IMin(256, ubEnd - base);
                            const uint8_t rep = static_cast<uint8_t>((len + 63) >> 6);
                            set_vector_mask(0, ~0ull);
                            vadds(dx, coord + base, -qx, rep, 1, 1, 8, 8);
                            vadds(dy, coord + P_STRIDE + base, -qy, rep, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                            vmul(dx, dx, dx, rep, 1, 1, 1, 8, 8, 8);
                            vmul(dy, dy, dy, rep, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vadd(dx, dx, dy, rep, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vcmpvs_le(spMask, dx, r2, rep, 1, 1, 8, 8);
                            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                            for (int w = 0; w < static_cast<int>(rep) && k < 4; ++w) {
                                uint64_t b = spBits[w];
                                while (b && k < 4) {
                                    const int j = base + (w << 6) + __builtin_ctzll(b);
                                    b &= b - 1;
                                    if (j >= next && j < ubEnd) hiOutId16[4 * kLocal + k++] = static_cast<int16_t>(j);
                                }
                            }
                            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        }
                        if (k < 4) {
                            gmLocal[gmLive] = static_cast<int16_t>(kLocal);
                            gmK[gmLive] = static_cast<int8_t>(k);
                            ++gmLive;
                        }
                    }
                    if (gmLive > 0) {
                        SpillCertGM(xGm, gmLive, off, static_cast<int>(t.n), r2, batchMissing);
                    }
                } else {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                }

                // 4) Branchless 4x unrolled 64-bit patch directly into int16 allOut[] (dummy tailQ == SUPER_CAP)!
                auto * __restrict__ out64 = reinterpret_cast<__ubuf__ uint64_t *>(allOut);
                auto * __restrict__ hi64 = reinterpret_cast<const __ubuf__ uint64_t *>(hiOutId16);
                auto * __restrict__ tq64 = reinterpret_cast<const __ubuf__ uint64_t *>(tailQ + off);
                for (int i = 0; i < cn; i += 4) {
                    const uint64_t p01 = tq64[i >> 1];
                    const uint64_t p23 = tq64[(i >> 1) + 1];
                    const uint64_t a0 = hi64[i],     a1 = hi64[i + 1];
                    const uint64_t a2 = hi64[i + 2], a3 = hi64[i + 3];
                    out64[static_cast<uint32_t>(p01)]       = a0;
                    out64[static_cast<uint32_t>(p01 >> 32)] = a1;
                    out64[static_cast<uint32_t>(p23)]       = a2;
                    out64[static_cast<uint32_t>(p23 >> 32)] = a3;
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            tailTotal = 0;
        }

        // Cold overflow handler so FlushTailToAllOut is never duplicated inside TryCertificate.
        __attribute__((noinline, section(".radius_cert_cold"))) __aicore__ void HandleTailOverflowCold(
            int localBase, uint8_t qRep32, const RadiusTilingData &t) {
            auto *ix      = UB<int32_t>(SCR_BASE + 0u);
            auto *gRamp   = UB<int32_t>(SCR_BASE + 37888u);
            auto *shF     = UB<float>(SCR_BASE + 42240u);
            auto *ramp512 = UB<int32_t>(offsetof(Memory, ramp512));
            copy_ubuf_to_ubuf(UB<void>(SCR_BASE + 64512u), ix, 0, 1, 64, 0, 0);
            if constexpr (sizeof(T) == 4) {
                copy_ubuf_to_ubuf(UB<void>(SCR_BASE + 62464u), shF, 0, 1, 64, 0, 0);
            }
            pipe_barrier(PIPE_V);
            FlushTailToAllOut(t);
            copy_ubuf_to_ubuf(ix, UB<void>(SCR_BASE + 64512u), 0, 1, 64, 0, 0);
            if constexpr (sizeof(T) == 4) {
                copy_ubuf_to_ubuf(shF, UB<void>(SCR_BASE + 62464u), 0, 1, 64, 0, 0);
            }
            set_vector_mask(0, ~0ull);
            vector_dup(UB<int32_t>(offsetof(Memory, tailQ)), int32_t(SUPER_CAP), TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<int32_t>(offsetof(Memory, tailCell)), int32_t(0), TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<int32_t>(offsetof(Memory, tailLoIx)), int32_t(1020), TAIL_CAP >> 6, 1, 1, 8, 0);
            if constexpr (sizeof(T) == 4) {
                vector_dup(UB<float>(offsetof(Memory, tailSh)), 0.f, TAIL_CAP >> 6, 1, 1, 8, 0);
            }
            vadds(gRamp, ramp512, static_cast<int32_t>(localBase), qRep32, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        // Decode Stage-1 mask0 directly into int16 allOut[4*localBase..] and append short (+ shell) queries!
        __aicore__ inline void Stage1DecodeAndQueue(int localBase, int count, const RadiusTilingData &t) {
            constexpr uint32_t lutOff = offsetof(Memory, lut);
            auto *queries = UB<float>(offsetof(Memory, queries));
            auto *cells = UB<uint32_t>(offsetof(Memory, cells));
            auto *dstOut16 = UB<int16_t>(ALLOUT_BASE) + 4 * localBase;
            auto *ramp512 = UB<int32_t>(offsetof(Memory, ramp512));
            auto *pat0f0f = UB<uint32_t>(offsetof(Memory, pat0f0f));
            auto *full8Mask = UB<uint8_t>(offsetof(Memory, full8Mask));
            auto *short8Mask = UB<uint8_t>(offsetof(Memory, short8Mask));

            auto *mask0   = UB<uint8_t>(SCR_BASE + 0u);       //   512 B (dead after mH)
            auto *ix      = UB<int32_t>(SCR_BASE + 0u);       // 2,048 B (mod512=0; reuses mask0)
            auto *mH      = UB<half>(SCR_BASE + 2304u);       // 1,024 B (mod512=256)
            auto *pkt     = UB<uint32_t>(SCR_BASE + 3584u);   // 2,048 B (mod512=0)
            auto *cntB    = UB<int32_t>(SCR_BASE + 5888u);    // 2,048 B (mod512=256)
            auto *hf      = UB<half>(SCR_BASE + 8448u);       // 4,096 B (mod512=256)
            auto *bCell   = UB<uint32_t>(SCR_BASE + 12800u);  // 16,384 B (mod512=0, full 512 queries!)
            auto *cell4   = UB<uint32_t>(SCR_BASE + 29440u);  //  8,192 B (mod512=256 vs bCell@0!)
            auto *off     = UB<int32_t>(SCR_BASE + 12800u);   //  8,192 B (mod512=0 vs cell4@256; reuses bCell)
            auto *gRamp   = UB<int32_t>(SCR_BASE + 37888u);   //  2,048 B (mod512=0)
            auto *tmpQ    = UB<int32_t>(SCR_BASE + 39936u);   //  2,048 B (ends @ 41,984 < shF@42,240!)
            auto *shF     = UB<float>(SCR_BASE + 42240u);     //  2,048 B (fp32 only, from ScoreStage1Group!)

            const int rows32 = (count + 31) & ~31;
            const uint8_t qRep16 = static_cast<uint8_t>((count + 127) >> 7); // <= 4
            const uint8_t qRep32 = static_cast<uint8_t>(qRep16 << 1);        // <= 8
            const uint8_t slotRep16 = static_cast<uint8_t>((4 * count + 127) >> 7); // <= 16
            const uint8_t slotRep32 = static_cast<uint8_t>(slotRep16 << 1);         // <= 32

            set_vector_mask(~0ull, ~0ull);
            vconv_u82f16(mH, mask0, qRep16, 1, 1, 8, 4);
            vbrcb(bCell, cells, 1, 8, static_cast<uint8_t>(rows32 >> 3));
            pipe_barrier(PIPE_V);

            set_vector_mask(0, ~0ull);
            vconv_f162s32a(ix, mH, qRep32, 1, 1, 8, 4);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(8 * rows32));
            vreducev2(cell4, bCell, pat0f0f, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);

            set_vector_mask(0, ~0ull);
            vshl(reinterpret_cast<__ubuf__ uint32_t *>(ix),
                 reinterpret_cast<__ubuf__ uint32_t *>(ix), 2u, qRep32, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            vgather(pkt, reinterpret_cast<__ubuf__ uint32_t *>(ix), lutOff, 8, qRep32);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(cntB),
                    reinterpret_cast<__ubuf__ uint32_t *>(ix), lutOff + 1024u, 8, qRep32);
            pipe_barrier(PIPE_V);

            vcmpvs_eq(full8Mask, cntB, int32_t(4096), qRep32, 1, 1, 8, 8);
            set_vector_mask(~0ull, ~0ull);
            vconv_u82f16(hf, reinterpret_cast<__ubuf__ uint8_t *>(pkt), slotRep16, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);

            set_vector_mask(0, 0xffffffffull);
            vnot(reinterpret_cast<__ubuf__ uint16_t *>(short8Mask),
                 reinterpret_cast<__ubuf__ uint16_t *>(full8Mask), 1, 1, 1, 8, 8);
            set_vector_mask(0, ~0ull);
            vconv_f162s32a(off, hf, slotRep32, 1, 1, 8, 4);
            vadds(gRamp, ramp512, static_cast<int32_t>(localBase), qRep32, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            if constexpr (sizeof(T) == 4) {
                set_vector_mask(0, 0xffffffffull);
                vor(reinterpret_cast<__ubuf__ uint16_t *>(short8Mask),
                    reinterpret_cast<__ubuf__ uint16_t *>(short8Mask),
                    UB<uint16_t>(offsetof(Memory, shBit)), 1, 1, 1, 1, 8, 8, 8);
                set_vector_mask(0, ~0ull);
            }
            vadd(off, off, reinterpret_cast<__ubuf__ int32_t *>(cell4), slotRep32, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Direct int16 winner gather straight into allOut[] — ZERO vconv!
            set_vector_mask(~0ull, ~0ull);
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(dstOut16),
                    reinterpret_cast<__ubuf__ uint32_t *>(off), TBLID_OFF, 8, slotRep16);
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(count));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpQ),
                      reinterpret_cast<__ubuf__ uint32_t *>(gRamp),
                      reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            const int nHi = static_cast<int>(get_rsvd_cnt());

            if (nHi > 0) {
                const int step8 = (nHi + 7) & ~7;
                if (tailTotal + step8 > TAIL_CAP) {
                    HandleTailOverflowCold(localBase, qRep32, t);
                }
                auto *tailQ    = UB<int32_t>(offsetof(Memory, tailQ)) + tailTotal;
                auto *tailQx   = UB<float>(offsetof(Memory, tailQx)) + tailTotal;
                auto *tailQy   = UB<float>(offsetof(Memory, tailQy)) + tailTotal;
                auto *tailCell = UB<uint32_t>(offsetof(Memory, tailCell)) + tailTotal;
                auto *tailLoIx = UB<int32_t>(offsetof(Memory, tailLoIx)) + tailTotal;
                auto *tailSh   = UB<float>(offsetof(Memory, tailSh)) + tailTotal;

                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(count));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tailQ),
                          reinterpret_cast<__ubuf__ uint32_t *>(gRamp),
                          reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tailQx),
                          reinterpret_cast<__ubuf__ uint32_t *>(queries),
                          reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tailQy),
                          reinterpret_cast<__ubuf__ uint32_t *>(queries + QGROUP),
                          reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                vreducev2(tailCell, cells, reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tailLoIx),
                          reinterpret_cast<__ubuf__ uint32_t *>(ix),
                          reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                if constexpr (sizeof(T) == 4) {
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tailSh),
                              reinterpret_cast<__ubuf__ uint32_t *>(shF),
                              reinterpret_cast<__ubuf__ uint32_t *>(short8Mask), 1, 1, 0, 8, 0);
                }
                set_mask_norm();
                pipe_barrier(PIPE_V);
                tailTotal += step8;
            }
        }

        // Cold multi-superbatch flush (only when per-core queries > SUPER_CAP = 1680).
        __attribute__((noinline, section(".radius_cert_cold"))) __aicore__ void FlushAllOutKeepTableCold(
            int batchStart, int batchCnt, const RadiusTilingData &t) {
            auto *allOut = UB<int16_t>(ALLOUT_BASE);
            auto *q4Ramp = UB<int32_t>(offsetof(Memory, q4Ramp));
            auto *q32  = UB<int32_t>(SCR_BASE + 33024u);
            auto *jF   = UB<float>(SCR_BASE + 37376u);
            auto *j32  = UB<int32_t>(SCR_BASE + 41472u);
            auto *sign = UB<int32_t>(SCR_BASE + 45568u);
            int wIdx = 0;
            for (int off = 0; off < batchCnt; off += R, ++wIdx) {
                const int n = IMin(R, batchCnt - off);
                const int slots = 4 * n;
                const uint8_t rep32 = static_cast<uint8_t>((slots + 63) >> 6);
                const uint8_t rep64 = static_cast<uint8_t>((slots + 31) >> 5);
                const int slot = wIdx & 1;
                const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
                if (wIdx >= 2) wait_flag(PIPE_MTE3, PIPE_V, ev);
                const uint32_t bankOff = SCR_BASE + static_cast<uint32_t>(slot) * 16384u;
                auto *wb0 = UB<int64_t>(bankOff + 0u);
                auto *wb1 = UB<int64_t>(bankOff + 8192u);
                auto *srcJ16 = allOut + 4 * off;

                set_vector_mask(0, ~0ull);
                vconv_s162f32(jF, srcJ16, rep32, 1, 1, 8, 4);
                for (int q = 0; q < n; q += 64) {
                    const int chunk = IMin(64, n - q);
                    vadds(q32 + 4 * q, q4Ramp, batchStart + off + q,
                          static_cast<uint8_t>((4 * chunk + 63) >> 6), 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vconv_f322s32a(j32, jF, rep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (batchMissing) {
                    vmins(sign, j32, int32_t(0), rep32, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ull, ~0ull);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
                        reinterpret_cast<__ubuf__ uint16_t *>(q32),
                        reinterpret_cast<__ubuf__ uint16_t *>(sign), rep32, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0, 0xffffffffull);
                vconv_s322s64(wb0, q32, rep64, 1, 1, 8, 4);
                vconv_s322s64(wb1, j32, rep64, 1, 1, 8, 4);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                const uint16_t blks = static_cast<uint16_t>(n);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(batchStart + off) * 4, wb0, 0, 1, blks, 0, 0);
                copy_ubuf_to_gm(outGm + (static_cast<int64_t>(t.m) + batchStart + off) * 4, wb1, 0, 1, blks, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if (wIdx >= 1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if (wIdx >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        // Contiguous zero-write-amp MTE3 flush of int16 allOut[0..4*batchCnt) -> int64 outGm!
        __aicore__ inline void FlushAllOut(int batchStart, int batchCnt, bool tableIsDead, const RadiusTilingData &t) {
            if (!tableIsDead) {
                FlushAllOutKeepTableCold(batchStart, batchCnt, t);
                return;
            }
            auto *allOut = UB<int16_t>(ALLOUT_BASE);
            auto *q4Ramp = UB<int32_t>(offsetof(Memory, q4Ramp));
            // 3 x 32 KiB (512-query) write banks: tblXY@0, tblID@32768, SCR+25600 (ends @ 58,368 <= 64,000)!
            auto *q32  = UB<int32_t>(SCR_BASE + 256u);   // 8 KiB (mod512=256)
            auto *jF   = UB<float>(SCR_BASE + 8704u);    // 8 KiB (mod512=0; reused by sign after j32!)
            auto *sign = UB<int32_t>(SCR_BASE + 8704u);  // 8 KiB (mod512=0 vs q32@256!)
            auto *j32  = UB<int32_t>(SCR_BASE + 17152u); // 8 KiB (mod512=256, ends @ 25,344)
            int wIdx = 0;
            for (int off = 0; off < batchCnt; off += QGROUP, ++wIdx) {
                const int n = IMin(QGROUP, batchCnt - off);
                const int slots = 4 * n;
                const uint8_t rep32 = static_cast<uint8_t>((slots + 63) >> 6);
                const uint8_t rep64 = static_cast<uint8_t>((slots + 31) >> 5);
                const int slot = wIdx % 3;
                const auto ev = slot == 0 ? EVENT_ID0 : (slot == 1 ? EVENT_ID1 : EVENT_ID2);
                if (wIdx >= 3) wait_flag(PIPE_MTE3, PIPE_V, ev);
                const uint32_t bankOff = slot == 0 ? 0u : (slot == 1 ? 32768u : (SCR_BASE + 25600u));
                auto *wb0 = UB<int64_t>(bankOff + 0u);
                auto *wb1 = UB<int64_t>(bankOff + 16384u);
                auto *srcJ16 = allOut + 4 * off;

                set_vector_mask(0, ~0ull);
                vconv_s162f32(jF, srcJ16, rep32, 1, 1, 8, 4);
                if (off == 0 || batchMissing) {
                    for (int q = 0; q < n; q += 64) {
                        const int chunk = IMin(64, n - q);
                        vadds(q32 + 4 * q, q4Ramp, batchStart + off + q,
                              static_cast<uint8_t>((4 * chunk + 63) >> 6), 1, 1, 8, 8);
                    }
                } else {
                    vadds(q32, q32, QGROUP, rep32, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vconv_f322s32a(j32, jF, rep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (batchMissing) {
                    vmins(sign, j32, int32_t(0), rep32, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ull, ~0ull);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
                        reinterpret_cast<__ubuf__ uint16_t *>(q32),
                        reinterpret_cast<__ubuf__ uint16_t *>(sign), rep32, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask(0, 0xffffffffull);
                vconv_s322s64(wb0, q32, rep64, 1, 1, 8, 4);
                vconv_s322s64(wb1, j32, rep64, 1, 1, 8, 4);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                const uint16_t blks = static_cast<uint16_t>(n);
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(batchStart + off) * 4, wb0, 0, 1, blks, 0, 0);
                copy_ubuf_to_gm(outGm + (static_cast<int64_t>(t.m) + batchStart + off) * 4, wb1, 0, 1, blks, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if (wIdx >= 1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if (wIdx >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            if (wIdx >= 3) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }

    public:
        __aicore__ inline bool Run(GM_ADDR x, GM_ADDR y, GM_ADDR dst, const RadiusTilingData &t, GM_ADDR tiling) {
            set_mask_norm();
            xGm = reinterpret_cast<__gm__ T *>(x);
            yGm = reinterpret_cast<__gm__ T *>(y);
            outGm = reinterpret_cast<__gm__ int64_t *>(dst);

            auto *coord = UB<float>(offsetof(Memory, coord));
            auto *rawF = UB<float>(TBLXY_OFF);
            auto *ramp512 = UB<int32_t>(offsetof(Memory, ramp512));

            // 1) Launch prefix x, LUT, and first 512-query Y concurrently right at kernel entry!
            const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
            const int core = static_cast<int>(coreId);
            const int cores = static_cast<int>(t.used_cores);
            const int groups8 = static_cast<int>(t.m) >> 3;
            const int first = (groups8 * core / cores) << 3;
            const int end = (core + 1 == cores) ? static_cast<int>(t.m) : ((groups8 * (core + 1) / cores) << 3);
            const int firstCount = IMin(QGROUP, end - first);

            constexpr uint32_t xBlks = static_cast<uint32_t>((2 * P_UB * sizeof(T)) >> 5);
            const uint32_t xRot = (coreId & 7u) * (xBlks >> 3);
            const uint32_t xUb = (sizeof(T) == 2) ? (TBLXY_OFF + 16384u) : TBLXY_OFF;
            copy_gm_to_ubuf(UB<void>(xUb + (xRot << 5)), xGm + ((xRot << 5) / sizeof(T)),
                            0, 1, static_cast<uint16_t>(xBlks - xRot), 0, 0);
            if (xRot) {
                copy_gm_to_ubuf(UB<void>(xUb), xGm, 0, 1, static_cast<uint16_t>(xRot), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            auto *lutGm = reinterpret_cast<__gm__ uint32_t *>(tiling) + offsetof(RadiusCertTiling, firstFour) / 4;
            copy_gm_to_ubuf(UB<void>(offsetof(Memory, lut)), lutGm, 0, 1, (3 * 256 * 4) >> 5, 0, 0);
            if (firstCount > 0) {
                Fetch(offsetof(Memory, raw), yGm, static_cast<uint32_t>(2 * first), static_cast<uint32_t>(2 * firstCount));
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

            {
                auto *pairs = reinterpret_cast<__ubuf__ uint64_t *>(ramp512);
                pairs[0] = 0x0000000100000000ULL;
                pairs[1] = 0x0000000300000002ULL;
                pairs[2] = 0x0000000500000004ULL;
                pairs[3] = 0x0000000700000006ULL;
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                for (int span = 8; span < 512; span <<= 1) {
                    if (span < 64) {
                        set_vector_mask(0, (1ull << span) - 1ull);
                        vadds(ramp512 + span, ramp512, span, 1, 1, 1, 8, 8);
                    } else {
                        set_vector_mask(0, ~0ull);
                        vadds(ramp512 + span, ramp512, span, static_cast<uint8_t>(span >> 6), 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
            }

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0, ~0ull);
                vconv_f162f32(rawF, UB<half>(xUb), static_cast<uint8_t>((2 * P_UB) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            Deinterleave2D(coord, P_STRIDE, rawF, 2 * P_UB);
            pipe_barrier(PIPE_V);

            // Fast tree min/max reduction across P_BUILD = 1024 prefix points.
            auto *rMin0 = rawF;
            auto *rMax0 = rawF + 512;
            auto *rMin1 = rawF + 1024;
            auto *rMax1 = rawF + 1536;
            set_vector_mask(0, ~0ull);
            vmin(rMin0, coord, coord + 512, 8, 1, 1, 1, 8, 8, 8);
            vmax(rMax0, coord, coord + 512, 8, 1, 1, 1, 8, 8, 8);
            vmin(rMin1, coord + P_STRIDE, coord + P_STRIDE + 512, 8, 1, 1, 1, 8, 8, 8);
            vmax(rMax1, coord + P_STRIDE, coord + P_STRIDE + 512, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            for (int h = 256; h >= 64; h >>= 1) {
                const uint8_t rep = static_cast<uint8_t>(h >> 6);
                vmin(rMin0, rMin0, rMin0 + h, rep, 1, 1, 1, 8, 8, 8);
                vmax(rMax0, rMax0, rMax0 + h, rep, 1, 1, 1, 8, 8, 8);
                vmin(rMin1, rMin1, rMin1 + h, rep, 1, 1, 1, 8, 8, 8);
                vmax(rMax1, rMax1, rMax1 + h, rep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            auto *ext = rawF + 2048;
            vcmin(ext + 0, rMin0, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(ext + 8, rMax0, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmin(ext + 16, rMin1, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(ext + 24, rMax1, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

            float lo[2], hi[2], width[2];
            for (int d = 0; d < 2; ++d) {
                lo[d] = ext[d * 16];
                hi[d] = ext[d * 16 + 8];
                width[d] = hi[d] - lo[d];
            }
            const float span = width[0] > width[1] ? width[0] : width[1];
            bool ok = (span >= 1e-16f && span <= 1e16f && width[0] >= 0.25f * span && width[1] >= 0.25f * span &&
                       t.r2 * 3216.9909f >= 10.f * width[0] * width[1]);
            if (ok) {
                // Expand grid slightly on both edges (0.15*step) so uniform Y queries stay 100% in-grid!
                step = span / (static_cast<float>(G) - 0.30f);
                inv = 1.f / step;
                for (int d = 0; d < 2; ++d) {
                    gridLo[d] = lo[d] - 0.15f * step;
                    gridHi[d] = gridLo[d] + static_cast<float>(G) * step;
                    pad[d] = 0.000004f * (MaxAbs(gridLo[d], gridHi[d]) + static_cast<float>(G) * step + t.r);
                    if (!(lo[d] >= gridLo[d] && hi[d] <= gridHi[d] && pad[d] < 0.5f * step)) ok = false;
                }
                const float maxPad = pad[0] > pad[1] ? pad[0] : pad[1];
                locLim = t.r + 0.55f * step + maxPad;
                qScale = 24000.0f / locLim;
                stepQScale = step * qScale;
                const float rQ = t.r * qScale;
                const float rLoQ = rQ > 0.75f ? (rQ - 0.75f) : 0.0f;
                const float rHiQ = rQ + 0.75f;
                r2LoQ = rLoQ * rLoQ;
                r2HiQ = rHiQ * rHiQ;
                if (!(locLim > 0.f && qScale > 0.f && rHiQ < 30000.f)) ok = false;
            }
            if (!ok) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                set_mask_norm();
                set_vector_mask(~0ull, ~0ull);
                pipe_barrier(PIPE_ALL);
                return false;
            }
            // Use volatile UB writes so LLVM DSE never eliminates the pre-Build finite sentinel store!
            auto *volCoord = reinterpret_cast<volatile __ubuf__ float *>(coord);
            if constexpr (sizeof(T) == 4) {
                volCoord[P_UB] = gridLo[0] + static_cast<float>(G) * step + 10.0f * locLim;
                volCoord[P_STRIDE + P_UB] = gridLo[1] + static_cast<float>(G) * step + 10.0f * locLim;
            } else {
                volCoord[P_UB] = __builtin_nanf("");
                volCoord[P_STRIDE + P_UB] = __builtin_nanf("");
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            // Replicate 64 KiB table across 4 distant group-owner outGm slices to eliminate L2 slice hotspot!
            const int minPerCore = (groups8 / cores) << 3;
            const int lastFirst = (groups8 * (cores - 1) / cores) << 3;
            const int lastQueries = static_cast<int>(t.m) - lastFirst;
            const bool use4Copy = (cores >= 8) && ((cores & 3) == 0) && (minPerCore >= 1036);
            const bool use1Owner = !use4Copy && (cores > 1) && (lastQueries >= 1064);
            const bool asyncFlagSync = use4Copy || use1Owner;
            auto *dstBytes = reinterpret_cast<__gm__ uint8_t *>(dst);

            int myGrp = 0, grpSize = cores, localRank = core;
            __gm__ uint8_t *myFlagGm = dstBytes;
            if (use4Copy) {
                nCopies = 4;
                grpSize = cores / 4;
                myGrp = core / grpSize;
                localRank = core - myGrp * grpSize;
                for (int g = 0; g < nCopies; ++g) {
                    const int owner = (g + 1) * grpSize - 1;
                    const int ownerEnd = (owner + 1 == cores) ? static_cast<int>(t.m)
                                                              : ((groups8 * (owner + 1) / cores) << 3);
                    copyXyGm[g] = dstBytes + (static_cast<int64_t>(ownerEnd) - 1024) * 32;
                    copyIdGm[g] = dstBytes + (static_cast<int64_t>(t.m) + ownerEnd - 1024) * 32;
                }
                const int myOwner = (myGrp + 1) * grpSize - 1;
                const int myOwnerEnd = (myOwner + 1 == cores) ? static_cast<int>(t.m)
                                                              : ((groups8 * (myOwner + 1) / cores) << 3);
                myFlagGm = dstBytes + (static_cast<int64_t>(myOwnerEnd) - 1024 - grpSize) * 32;
            } else if (use1Owner) {
                nCopies = 1;
                copyXyGm[0] = dstBytes + (static_cast<int64_t>(t.m) - 1024) * 32;
                copyIdGm[0] = dstBytes + (static_cast<int64_t>(2 * t.m) - 1024) * 32;
                myFlagGm = dstBytes + (static_cast<int64_t>(t.m) - 1064) * 32;
            } else {
                nCopies = 1;
                copyXyGm[0] = dstBytes;
                copyIdGm[0] = dstBytes + XY_BYTES;
            }
            const bool isOwner = asyncFlagSync && (localRank == grpSize - 1);
            const bool isReader = asyncFlagSync && (localRank < grpSize - 1);

            // Group owners zero their tiny flag slots before SyncAll #1 (immune to --poison!).
            bool zeroFlagBusy = false;
            if (isOwner) {
                set_vector_mask(0, ~0ull);
                vector_dup(UB<uint32_t>(SCR_BASE + 36864u), 0u, 5, 1, 1, 8, 0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                copy_ubuf_to_gm(myFlagGm, UB<void>(SCR_BASE + 36864u), 0, 1, static_cast<uint16_t>(grpSize - 1), 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                zeroFlagBusy = true;
            }

            constexpr int totalChunks = CELLS / 8;
            const int builders = IMin(cores, totalChunks);
            int a = CELLS, b = CELLS;
            if (core < builders) {
                if (builders == 24 && totalChunks == 128) {
                    auto chunkOff = [](int idx) -> int {
                        if (idx <= 4) return idx * 6;
                        if (idx <= 20) return 24 + (idx - 4) * 5;
                        return 104 + (idx - 20) * 6;
                    };
                    a = chunkOff(core) * 8;
                    b = chunkOff(core + 1) * 8;
                } else {
                    a = (totalChunks * core / builders) * 8;
                    b = (totalChunks * (core + 1) / builders) * 8;
                }
            }
            Build(a, b, t);
            if (zeroFlagBusy) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

            if constexpr (sizeof(T) == 4) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                volCoord[P_UB] = __builtin_nanf("");
                volCoord[P_STRIDE + P_UB] = __builtin_nanf("");
            }
            pipe_barrier(PIPE_ALL);
            SyncAll<true>();

            // Read this core's replicated 32K tblXY (EVENT_ID0) + 32K tblID (EVENT_ID1) with group-rotated phase!
            constexpr uint32_t planeBlks = XY_BYTES >> 5; // 1024 blocks
            const uint32_t rotBlks = use4Copy
                ? (static_cast<uint32_t>(localRank) * ((planeBlks / static_cast<uint32_t>(grpSize)) & ~15u))
                : ((coreId & 15u) * (planeBlks / 16u));
            __gm__ uint8_t *myXyGm = copyXyGm[myGrp];
            __gm__ uint8_t *myIdGm = copyIdGm[myGrp];
            copy_gm_to_ubuf(UB<void>(TBLXY_OFF + (rotBlks << 5)), myXyGm + (rotBlks << 5),
                            0, 1, static_cast<uint16_t>(planeBlks - rotBlks), 0, 0);
            if (rotBlks) {
                copy_gm_to_ubuf(UB<void>(TBLXY_OFF), myXyGm, 0, 1, static_cast<uint16_t>(rotBlks), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            copy_gm_to_ubuf(UB<void>(TBLID_OFF + (rotBlks << 5)), myIdGm + (rotBlks << 5),
                            0, 1, static_cast<uint16_t>(planeBlks - rotBlks), 0, 0);
            if (rotBlks) {
                copy_gm_to_ubuf(UB<void>(TBLID_OFF), myIdGm, 0, 1, static_cast<uint16_t>(rotBlks), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            // Overlap LUT shifts, q4Ramp, constants, tail pre-init, and Prime(firstCount) with tblXY DMA!
            auto *lut = UB<uint32_t>(offsetof(Memory, lut));
            auto *q4Ramp = UB<int32_t>(offsetof(Memory, q4Ramp));
            set_vector_mask(~0ull, ~0ull);
            vector_dup(UB<uint16_t>(offsetof(Memory, mask3f3f)), static_cast<uint16_t>(0x3f3fu), 1, 1, 1, 8, 0);
            vector_dup(UB<uint16_t>(offsetof(Memory, patHi)), static_cast<uint16_t>(0xf0f0u), 1, 1, 1, 8, 0);
            set_vector_mask(0, ~0ull);
            vshr(q4Ramp, ramp512, int32_t(2), 4, 1, 1, 8, 8, false);
            vector_dup(UB<int32_t>(offsetof(Memory, tailQ)), int32_t(SUPER_CAP), TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<float>(offsetof(Memory, tailQx)), 0.f, TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<float>(offsetof(Memory, tailQy)), 0.f, TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<int32_t>(offsetof(Memory, tailCell)), int32_t(0), TAIL_CAP >> 6, 1, 1, 8, 0);
            vector_dup(UB<int32_t>(offsetof(Memory, tailLoIx)), int32_t(1020), TAIL_CAP >> 6, 1, 1, 8, 0);
            if constexpr (sizeof(T) == 4) {
                vector_dup(UB<float>(offsetof(Memory, tailSh)), 0.f, TAIL_CAP >> 6, 1, 1, 8, 0);
            }
            if (isReader) {
                set_vector_mask(0, 0xffull);
                vector_dup(UB<uint32_t>(offsetof(Memory, one32B)), 1u, 1, 1, 1, 8, 0);
                set_vector_mask(0, ~0ull);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            for (int k = 1; k < 4; ++k) vshl(lut + (2 + k) * 256, lut + 2 * 256, static_cast<uint32_t>(8 * k), 4, 1, 1, 8, 8);
            vector_dup(lut + 6 * 256, 0u, 4, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);

            if (firstCount > 0) {
                Prime(firstCount);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            bool tblIdReady = false;
            bool ownerWaited = false;

            // Process in super-batches of up to SUPER_CAP (1680) queries.
            for (int batchStart = first; batchStart < end; batchStart += SUPER_CAP) {
                const int batchCnt = IMin(SUPER_CAP, end - batchStart);
                tailTotal = 0;
                batchMissing = false;
                if (batchStart != first) {
                    set_vector_mask(0, ~0ull);
                    vector_dup(UB<int32_t>(offsetof(Memory, tailQ)), int32_t(SUPER_CAP), TAIL_CAP >> 6, 1, 1, 8, 0);
                    vector_dup(UB<int32_t>(offsetof(Memory, tailCell)), int32_t(0), TAIL_CAP >> 6, 1, 1, 8, 0);
                    vector_dup(UB<int32_t>(offsetof(Memory, tailLoIx)), int32_t(1020), TAIL_CAP >> 6, 1, 1, 8, 0);
                    if constexpr (sizeof(T) == 4) {
                        vector_dup(UB<float>(offsetof(Memory, tailSh)), 0.f, TAIL_CAP >> 6, 1, 1, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                }

                for (int localOff = 0; localOff < batchCnt; localOff += QGROUP) {
                    const int group = batchStart + localOff;
                    const int count = IMin(QGROUP, batchCnt - localOff);
                    if (group != first) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                        Prime(count);
                    }
                    // Prefetch next group overlapped with Stage 1!
                    const int nextGroup = group + count;
                    if (nextGroup < end) {
                        const int nextBatchRem = (localOff + count < batchCnt)
                            ? (batchCnt - localOff - count)
                            : IMin(SUPER_CAP, end - nextGroup);
                        const int nextCnt = IMin(QGROUP, nextBatchRem);
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                        Fetch(offsetof(Memory, raw), yGm, static_cast<uint32_t>(2 * nextGroup),
                              static_cast<uint32_t>(2 * nextCnt));
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    }
                    ScoreStage1Group(count, t.r2);
                    if (!tblIdReady) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                        tblIdReady = true;
                        if (isReader) {
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                            copy_ubuf_to_gm(myFlagGm + static_cast<uint32_t>(localRank) * 32u,
                                            UB<void>(offsetof(Memory, one32B)), 0, 1, 1, 0, 0);
                        } else if (!asyncFlagSync) {
                            pipe_barrier(PIPE_ALL);
                            SyncAll<true>();
                        }
                    }
                    Stage1DecodeAndQueue(localOff, count, t);
                }

                FlushTailToAllOut(t);

                if (isOwner && !ownerWaited) {
                    WaitGroupReadersDone(myFlagGm, grpSize - 1);
                    ownerWaited = true;
                }
                const bool tableIsDead = (batchStart + batchCnt >= end);
                FlushAllOut(batchStart, batchCnt, tableIsDead, t);
            }
            if (!tblIdReady) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                if (isReader) {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                    copy_ubuf_to_gm(myFlagGm + static_cast<uint32_t>(localRank) * 32u,
                                    UB<void>(offsetof(Memory, one32B)), 0, 1, 1, 0, 0);
                } else if (!asyncFlagSync) {
                    pipe_barrier(PIPE_ALL);
                    SyncAll<true>();
                }
            }
            pipe_barrier(PIPE_ALL);
            return true;
        }
    };

    // A narrow ordered prefix can crowd the open edge of a prefix grid.
    // Build stable full-batch lists and share contiguous pages across each cell.
    class OrderedCells {
        static constexpr int GRID = 12, PAGE = 128, ROWS = 16, MAX_N = 6144, MAX_Q = 1024, MAX_SLOTS = 4096;
        // Scratch starts with the per-cell mask and both query broadcasts.
        // The query ID ramp must survive until the next cell is selected.
        static constexpr int QUERY_MAP = 2 * ROWS * 8;
        static constexpr int QUERY_X = QUERY_MAP + MAX_Q, PAGE_X = QUERY_X + 2 * MAX_Q;
        static constexpr int WORK = PAGE_X + 4 * PAGE;
        static_assert(WORK + 2 * ROWS * PAGE + ROWS * 8 <= 2 * MAX_SLOTS);
        static constexpr int MASK_PITCH = MAX_N / 16;
        struct Storage {
            float x[2 * MAX_N], y[2 * MAX_Q];
            int16_t seq[MAX_N], candidates[MAX_N];
            uint16_t axis[2 * GRID * MASK_PITCH];
            int32_t cell[MAX_Q], order[MAX_Q], hits[MAX_SLOTS];
            float scratch[2 * MAX_SLOTS];
        };
        static_assert(sizeof(Storage) <= 191 * 1024, "cell search exceeds UB");
        LocalTensor<float> x, y, tmp;
        LocalTensor<int16_t> seq, list;
        LocalTensor<int32_t> cells, order, hits;
        LocalTensor<uint16_t> axis;
        static constexpr int k = 4;
        int xBase, n, pitch, boundedAxis;
        int firstRef[GRID], endRef[GRID];
        StagedRadius &owner;
        template <HardEvent E> __aicore__ inline void Fence() {
            SetFlag<E>(EVENT_ID0);
            WaitFlag<E>(EVENT_ID0);
        }
        __aicore__ inline void ReadPoints(LocalTensor<float> dest, int stride, GlobalTensor<T> src, int count) {
            for (int first = 0; first < count; first += 2048) {
                int len = Min(2048, count - first);
                auto raw = tmp.template ReinterpretCast<T>();
                if constexpr (sizeof(T) == 2)
                    raw = tmp[4096].template ReinterpretCast<T>();
                Fence<HardEvent::V_MTE2>();
                owner.Load(raw, src[first * 2], len * 2);
                Fence<HardEvent::MTE2_V>();
                if constexpr (sizeof(T) == 2) {
                    Cast(tmp, raw, RoundMode::CAST_NONE, len * 2);
                    PipeBarrier<PIPE_V>();
                }
                owner.Deinterleave(dest[first], stride, tmp, len * 2);
                PipeBarrier<PIPE_V>();
            }
        }
        __aicore__ inline void Index(int qCount, float r) {
            const int sample = Min(qCount, 64);
            for (int d = 0; d < 2; ++d) {
                WholeReduceMin(tmp[16 * d], y[d * MAX_Q], sample, 1, 1, 1, 8);
                WholeReduceMax(tmp[16 * d + 8], y[d * MAX_Q], sample, 1, 1, 1, 8);
            }
            Fence<HardEvent::V_S>();
            for (int d = 0; d < 2; ++d) {
                const float lo = tmp.GetValue(d * 16), hi = tmp.GetValue(d * 16 + 8), span = hi - lo;
                owner.origin[d] = span > 1e-20f && span < 3.4e38f ? lo : 0.f;
                owner.scale[d] = span > 1e-20f && span < 3.4e38f ? float(GRID) / span : 1.f;
            }
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::V_S>();
            CreateVecIndex(seq, static_cast<int16_t>(0), n);
            pitch = ((n + 255) / 256) * 16;
            const float margin = r * 1.000002f;
            auto low = tmp, high = tmp[2048];
            auto mask = tmp[4096].template ReinterpretCast<uint16_t>();
            for (int d = 0; d < 2; ++d) {
                for (int s = 0; s < n; s += 2048) {
                    int len = Min(2048, n - s), rounded = (len + 63) & ~63;
                    auto src = x[d * MAX_N + s];
                    Adds(low, src, -margin, len);
                    Adds(high, src, margin, len);
                    PipeBarrier<PIPE_V>();
                    Adds(low, low, -owner.origin[d], len);
                    Adds(high, high, -owner.origin[d], len);
                    PipeBarrier<PIPE_V>();
                    Muls(low, low, owner.scale[d], len);
                    Muls(high, high, owner.scale[d], len);
                    PipeBarrier<PIPE_V>();
                    for (int b = 0; b < GRID; ++b) {
                        auto dst = axis[(d * GRID + b) * pitch + s / 16];
                        if (b + 1 < GRID)
                            CompareScalar(dst.template ReinterpretCast<uint8_t>(), low, float(b + 1), CMPMODE::LT,
                                          rounded);
                        if (b > 0) {
                            auto lower = b + 1 == GRID ? dst : mask;
                            CompareScalar(lower.template ReinterpretCast<uint8_t>(), high, float(b), CMPMODE::GE,
                                          rounded);
                            if (b + 1 < GRID) {
                                PipeBarrier<PIPE_V>();
                                And(dst, dst, mask, rounded / 16);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        }
        // The witness selects an axis, but only its actual nonzero bitmap words
        // determine the range. Disordered references and ties are safe here too.
        __aicore__ inline void BoundSlabs() {
            Fence<HardEvent::V_S>();
            for (int b = 0; b < GRID; ++b) {
                auto words = axis[(boundedAxis * GRID + b) * pitch].template ReinterpretCast<uint64_t>();
                int first = 0, last = (n + 63) / 64;
                while (first < last && !words.GetValue(first))
                    ++first;
                while (first < last && !words.GetValue(last - 1))
                    --last;
                firstRef[b] = (first / 4) * 256;
                endRef[b] = Min(n, ((last + 3) / 4) * 256);
            }
        }
        __aicore__ inline void Assign(int count) {
            auto keys = tmp[MAX_Q].template ReinterpretCast<int32_t>();
            owner.AxisKeys(y[MAX_Q], tmp, keys, 1, count);
            Muls(cells, keys, GRID, count);
            PipeBarrier<PIPE_V>();
            owner.AxisKeys(y, tmp, keys, 0, count);
            Add(cells, cells, keys, count);
            PipeBarrier<PIPE_V>();
        }
        __attribute__((noinline)) __aicore__ void ScoreCell(int c, int count, float r2) {
            auto bits = tmp.template ReinterpretCast<uint16_t>();
            auto qSeq = tmp[QUERY_MAP].template ReinterpretCast<int32_t>();
            auto qx = tmp[QUERY_X], qy = qx[MAX_Q];
            CompareScalar(bits.template ReinterpretCast<uint8_t>(), cells, c, CMPMODE::EQ, (count + 63) & ~63);
            PipeBarrier<PIPE_V>();
            uint64_t qc = 0, nc = 0;
            GatherMask(order, qSeq, bits.template ReinterpretCast<uint32_t>(), true, count, {1, 1, 8, 0}, qc);
            if (!qc)
                return;
            int bin = boundedAxis == 0 ? c % GRID : c / GRID;
            int start = firstRef[bin], end = endRef[bin];
            if (end <= start)
                return;
            int words = ((end - start + 255) / 256) * 16;
            And(bits, axis[(c % GRID) * pitch + start / 16], axis[(GRID + c / GRID) * pitch + start / 16], words);
            PipeBarrier<PIPE_V>();
            GatherMask(list, seq[start], bits, true, end - start, {1, 1, 8, 0}, nc);
            if (!nc)
                return;
            auto px = tmp[PAGE_X], py = px[PAGE];
            auto ids = py[PAGE].template ReinterpretCast<int32_t>();
            auto ix = ids[PAGE].template ReinterpretCast<uint32_t>();
            auto work = tmp[WORK];
            auto masks = work[2 * ROWS * PAGE].template ReinterpretCast<uint32_t>();
            auto out = work[ROWS * PAGE].template ReinterpretCast<int32_t>();
            int live = qc;
            for (int pos = 0; pos < nc && live; pos += PAGE) {
                const int len = Min(PAGE, nc - pos);
                Cast(px, list[pos], RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Cast(ids, px, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_V>();
                ShiftLeft(ix, ids.template ReinterpretCast<uint32_t>(), 2u, len);
                if (xBase)
                    Adds(ids, ids, xBase, len);
                PipeBarrier<PIPE_V>();
                Gather(px, x, ix, 0u, len);
                Gather(py, x[MAX_N], ix, 0u, len);
                Gather(qx, y, order.template ReinterpretCast<uint32_t>(), 0u, live);
                Gather(qy, y[MAX_Q], order.template ReinterpretCast<uint32_t>(), 0u, live);
                PipeBarrier<PIPE_V>();
                int remaining = 0;
                for (int f = 0; f < live; f += ROWS) {
                    const int nr = Min(ROWS, live - f), plane = nr * PAGE;
                    auto bx = tmp, by = bx[ROWS * 8];
                    Brcb(bx, qx[f], (nr + 7) / 8, {1, 8});
                    Brcb(by, qy[f], (nr + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (int h = 0; h < PAGE; h += 64) {
                        const int lanes = Min(64, PAGE - h);
                        Sub(work[h], px[h], bx, lanes, nr, {1, 1, 0, PAGE / 8, 0, 1});
                        Sub(work[plane + h], py[h], by, lanes, nr, {1, 1, 0, PAGE / 8, 0, 1});
                    }
                    PipeBarrier<PIPE_V>();
                    Mul(work, work, work, 2 * plane);
                    PipeBarrier<PIPE_V>();
                    Add(work, work, work[plane], plane);
                    PipeBarrier<PIPE_V>();
                    for (int i = 0; i < nr; ++i)
                        CompareScalar(masks[i * 8].template ReinterpretCast<uint8_t>(), work[i * PAGE], r2, CMPMODE::LE,
                                      (PAGE + 63) & ~63);
                    Duplicate(out, -1, k, nr, 1, PAGE / 8);
                    PipeBarrier<PIPE_V>();
                    auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(out.GetPhyAddr());
                    auto *src = reinterpret_cast<__ubuf__ uint32_t *>(ids.GetPhyAddr());
                    auto *mask = reinterpret_cast<__ubuf__ uint32_t *>(masks.GetPhyAddr());
                    SetMaskCount();
                    set_vector_mask(0, len);
                    for (int i = 0; i < nr; ++i)
                        vreducev2(dst + i * PAGE, src, mask + i * 8, 1, 1, 0, 8, 0);
                    SetMaskNorm();
                    Fence<HardEvent::V_S>();
                    for (int i = 0; i < nr; ++i) {
                        const int q = order.GetValue(f + i) / 4;
                        auto row = hits[q * k];
                        int filled = 0;
                        if (pos == 0) {
                            auto src64 = out[i * PAGE].template ReinterpretCast<uint64_t>();
                            auto dst64 = row.template ReinterpretCast<uint64_t>();
                            dst64.SetValue(0, src64.GetValue(0));
                            const uint64_t last = src64.GetValue(1);
                            dst64.SetValue(1, last);
                            if (int32_t(last >> 32) >= 0)
                                continue;
                        } else {
                            while (filled < k && row.GetValue(filled) >= 0)
                                ++filled;
                            for (int j = 0; filled < k && j < len; ++j) {
                                const int id = out.GetValue(i * PAGE + j);
                                if (id < 0)
                                    break;
                                row.SetValue(filled++, id);
                            }
                            if (filled == k)
                                continue;
                        }
                        order.SetValue(remaining++, q * 4);
                    }
                    Fence<HardEvent::S_V>();
                }
                live = remaining;
            }
        }
        __aicore__ inline void Write(int begin, int count, const RadiusTilingData &t) {
            const int slots = count * k;
            auto out = tmp.template ReinterpretCast<int64_t>();
            auto q = cells;
            auto sign = order;
            for (int at = 0; at < slots; at += MAX_Q) {
                const int len = Min(MAX_Q, slots - at);
                Fence<HardEvent::V_S>();
                CreateVecIndex(q, at, len);
                PipeBarrier<PIPE_V>();
                ShiftRight(q, q, 2, len);
                Mins(sign, hits[at], 0, len);
                PipeBarrier<PIPE_V>();
                Adds(q, q, begin, len);
                PipeBarrier<PIPE_V>();
                auto u = q.template ReinterpretCast<uint16_t>();
                Or(u, u, sign.template ReinterpretCast<uint16_t>(), 2 * len);
                PipeBarrier<PIPE_V>();
                Cast(out[at], q, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
            }
            const DataCopyExtParams cp{1, static_cast<uint32_t>(slots * 8), 0, 0, 0};
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(owner.outGM[2 * begin * k], out.template ReinterpretCast<int32_t>(), cp);
            Fence<HardEvent::MTE3_V>();
            Cast(out, hits, RoundMode::CAST_NONE, slots);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(owner.outGM[2 * (t.m + begin) * k], out.template ReinterpretCast<int32_t>(), cp);
            Fence<HardEvent::MTE3_V>();
        }

      public:
        static constexpr uint32_t UbBytes = sizeof(Storage);
        __aicore__ inline explicit OrderedCells(StagedRadius &op) : owner(op) {}
        __aicore__ inline void Run(int q, int stop, int axisHint, const RadiusTilingData &t) {
            x = owner.template Buf<float>(offsetof(Storage, x));
            y = owner.template Buf<float>(offsetof(Storage, y));
            seq = owner.template Buf<int16_t>(offsetof(Storage, seq));
            list = owner.template Buf<int16_t>(offsetof(Storage, candidates));
            axis = owner.template Buf<uint16_t>(offsetof(Storage, axis));
            cells = owner.template Buf<int32_t>(offsetof(Storage, cell));
            order = owner.template Buf<int32_t>(offsetof(Storage, order));
            hits = owner.template Buf<int32_t>(offsetof(Storage, hits));
            tmp = owner.template Buf<float>(offsetof(Storage, scratch));
            xBase = owner.xBegin;
            n = owner.xEnd - owner.xBegin;
            boundedAxis = axisHint;
            owner.side = GRID;
            ReadPoints(x, MAX_N, owner.xGM[xBase * 2], n);
            constexpr int limit = MAX_Q;
            for (bool fresh = true; q < stop; q += limit, fresh = false) {
                const int count = Min(limit, stop - q);
                ReadPoints(y, MAX_Q, owner.yGM[q * 2], count);
                if (fresh) {
                    Index(count, t.r);
                    BoundSlabs();
                }
                Duplicate(hits, -1, count * k);
                {
                    Assign(count);
                    auto qSeq = tmp[QUERY_MAP].template ReinterpretCast<int32_t>();
                    Fence<HardEvent::V_S>();
                    CreateVecIndex(qSeq, 0, count);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(qSeq, qSeq, 2, count);
                    PipeBarrier<PIPE_V>();
                    for (int c = 0; c < GRID * GRID; ++c)
                        ScoreCell(c, count, t.r2);
                }
                Write(q, count, t);
            }
        }
    };

    // A block is skippable only when its true coordinate extrema certify it.
    // This accepts disorder inside 64-point blocks.
    __aicore__ inline void CheckOrder() {
        orderedAxis = -1;
        uint32_t size = xEnd - xBegin;
        if (size < 256 || !(scale[0] > 2.5f * scale[1] || scale[1] > 2.5f * scale[0])) return;
        const uint32_t axis = scale[0] > scale[1] ? 0 : 1;
        LoadThrough(size);
        auto extrema = this->template Buf<float>(offsetof(Buffers, points))[Buffers::POINT_WORDS - Q - 256];
        auto lo = extrema, hi = extrema[128];
        auto xs = this->template Buf<float>(offsetof(Buffers, points))[axis * stride];
        const uint32_t reps = size / 64, tail = size % 64;
        WholeReduceMin(lo, xs, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(hi, xs, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        if (tail) {
            auto t = this->template Buf<float>(offsetof(Buffers, temp));
            WholeReduceMin(t, xs[reps * 64], tail, 1, 1, 1, 8);
            WholeReduceMax(t[8], xs[reps * 64], tail, 1, 1, 1, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            lo.SetValue(reps, t.GetValue(0));
            hi.SetValue(reps, t.GetValue(8));
        } else {
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        const uint32_t blocks = (size + 63) / 64;
        float previous = lo.GetValue(0);
        for (uint32_t i = 0; i < blocks; ++i) {
            const float l = lo.GetValue(i), u = hi.GetValue(i);
            if (!(previous <= l && l <= u)) return;
            previous = u;
        }
        orderedAxis = static_cast<int>(axis);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }

    __aicore__ inline void OrderedTail(uint32_t begin, uint32_t &live, uint16_t *todo, uint16_t *found,
                                       uint32_t *resume, uint32_t &firstRef, const RadiusTilingData &t) {
        constexpr uint32_t WIDTH = 128, ROWS = 8;
        auto ranges = this->template Buf<float>(offsetof(Buffers, points))[Buffers::POINT_WORDS - Q - 256];
        auto points = this->template Buf<float>(offsetof(Buffers, points));
        auto work = this->template Buf<float>(offsetof(Buffers, temp));
        auto masks = this->template Buf<uint8_t>(offsetof(Buffers, out));
        auto packed = this->template Buf<int32_t>(offsetof(Buffers, packed));
        const uint32_t size = xEnd - xBegin, blocks = (size + 63) / 64;
        uint16_t todo2[Q], endAt[Q];
        uint32_t active = 0;
        for (uint32_t i = 0; i < live; ++i) {
            const uint32_t q = todo[i];
            const float y = yF.GetValue(q * 2 + orderedAxis), margin = t.r * 1.000002f;
            uint32_t a = 0, b = blocks;
            while (a < b) {
                uint32_t mid = (a + b) / 2;
                if (ranges.GetValue(128 + mid) < y - margin)
                    a = mid + 1;
                else
                    b = mid;
            }
            if (resume[q] < a * 64) resume[q] = a * 64;
            b = blocks;
            while (a < b) {
                uint32_t mid = (a + b) / 2;
                if (ranges.GetValue(mid) > y + margin)
                    b = mid;
                else
                    a = mid + 1;
            }
            endAt[q] = Min(size, a * 64);
            if (resume[q] < endAt[q]) todo2[active++] = q;
        }
        while (active) {
            for (uint32_t first = 0; first < active; first += ROWS) {
                const uint32_t n = Min(ROWS, active - first), plane = n * WIDTH;
                SetMaskNorm();
                SetVectorMask<float>(64);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t q = todo2[first + i], base = Min(resume[q] & ~63u, ((size + 63) & ~63u) - WIDTH);
                    Adds<float, false>(work[i * WIDTH], points[base], -yF.GetValue(q * 2), 64, 2, {1, 1, 8, 8});
                    Adds<float, false>(work[plane + i * WIDTH], points[stride + base], -yF.GetValue(q * 2 + 1), 64, 2,
                                       {1, 1, 8, 8});
                }
                PipeBarrier<PIPE_V>();
                Mul<float, false>(work, work, work, 64, 2 * plane / 64, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Add<float, false>(work, work, work[plane], 64, plane / 64, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                CompareScalar<float, uint8_t, false>(masks[first * 16], work, t.r2, CMPMODE::LE, 64, plane / 64, {});
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            uint32_t left = 0;
            auto u = masks.template ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < active; ++i) {
                const uint32_t q = todo2[i], start = resume[q], base = Min(start & ~63u, ((size + 63) & ~63u) - WIDTH),
                               end = Min(endAt[q], base + WIDTH);
                uint32_t hits = found[q];
                for (uint32_t h = 0; h < 2 && hits < K(); ++h) {
                    const uint32_t j0 = base + h * 64;
                    if (j0 + 64 <= start || j0 >= end) continue;
                    uint64_t bits = u.GetValue(2 * i + h);
                    if (j0 < start) bits &= ~0ull << (start - j0);
                    while (bits && hits < K()) {
                        const uint32_t j = j0 + __builtin_ctzll(bits);
                        if (j >= end) break;
                        if (!t.ignore_same_index || xBegin + j != begin + q)
                            packed.SetValue(q * K() + hits++, xBegin + j);
                        bits &= bits - 1;
                    }
                }
                found[q] = hits;
                resume[q] = end;
                if (hits < K() && end < endAt[q]) todo2[left++] = q;
            }
            active = left;
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
        uint32_t left = 0;
        for (uint32_t i = 0; i < live; ++i)
            if (found[todo[i]] < K()) todo[left++] = todo[i];
        live = left;
        firstRef = size;
    }
    __aicore__ inline LocalTensor<uint16_t> StageMasks() {
        return this->template Buf<float>(offsetof(Buffers, points))[2 * stride + 3 * gridPlane]
            .template ReinterpretCast<uint16_t>();
    }

    __aicore__ inline LocalTensor<uint32_t> QueryCells() {
        return this->template Buf<uint32_t>(offsetof(Buffers, points))[Buffers::POINT_WORDS - Q];
    }

    __aicore__ inline void GridShape() {
        auto seq = this->template Buf<int32_t>(offsetof(Buffers, temp));
        const uint32_t available = Buffers::POINT_WORDS - D * stride;
        const bool fine = D == 2 && (K() <= 8 || available >= (D + 1) * 8192);
        sideShift = D == 2 ? (fine ? 3 : 2) : 1;
        side = 1u << sideShift;
        listWidth = K() <= 8 ? (D == 2 ? 64 : 128) : (fine ? 128 : 256);
        gridPlane = (D == 2 ? side * side : side * side * side) * listWidth;
        const int32_t logBlocks = __builtin_ctz(listWidth / 8);
        auto blockRow = this->template Buf<int32_t>(offsetof(Buffers, blockRow));
        auto blockInRow = this->template Buf<int32_t>(offsetof(Buffers, blockInRow));
        CreateVecIndex(seq, 0, 256);
        PipeBarrier<PIPE_V>();
        ShiftRight(blockRow, seq, logBlocks, 256);
        PipeBarrier<PIPE_V>();
        ShiftLeft(blockInRow, blockRow, logBlocks, 256);
        PipeBarrier<PIPE_V>();
        Sub(blockInRow, seq, blockInRow, 256);
        PipeBarrier<PIPE_V>();
        ShiftLeft(blockRow, blockRow, 2, 256);
        ShiftLeft(blockInRow, blockInRow, 5, 256);
        PipeBarrier<PIPE_V>();
        if (staged) {
            ShiftRight(blockRow, seq, 2, 128);
            PipeBarrier<PIPE_V>();
            ShiftLeft(blockRow[128], blockRow, 2, 128);
            PipeBarrier<PIPE_V>();
            Sub(blockRow[128], seq, blockRow[128], 128);
            PipeBarrier<PIPE_V>();
            ShiftLeft(blockRow, blockRow, 2, 128);
            ShiftLeft(blockRow[128], blockRow[128], 5, 128);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadThrough(uint32_t limit) {
        for (uint32_t j = loaded; j < limit;) {
            const uint32_t count = Min(2048, limit - j);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            auto src = this->template Buf<float>(offsetof(Buffers, temp));
            if constexpr (sizeof(T) == 2) {
                auto halfSrc = src[2 * PREFIX].template ReinterpretCast<half>();
                Load(halfSrc, xGM[(xBegin + j) * D], count * D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(src, halfSrc, RoundMode::CAST_NONE, count * D);
                PipeBarrier<PIPE_V>();
            } else {
                Load(src, xGM[(xBegin + j) * D], count * D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            Deinterleave(this->template Buf<float>(offsetof(Buffers, points))[j], stride, src, count * D);
            PipeBarrier<PIPE_V>();
            j += count;
        }
        if (loaded < limit) loaded = limit;
    }

    // The first grid has already measured the prefix. A far endpoint is a
    // cheap witness that this prefix would crowd an open-ended boundary cell.
    __aicore__ inline bool NeedsFullRange(uint32_t size) {
        if (size <= FIRST) return false;
        const uint32_t axis = scale[0] > scale[1] ? 0 : 1;
        if (!(scale[axis] > 2.5f * scale[1 - axis])) return false;
        const float last = static_cast<float>(xGM.GetValue((xEnd - 1) * 2 + axis));
        const float offset = (last - origin[axis]) * scale[axis];
        const float bins = static_cast<float>(static_cast<int32_t>(side));
        return offset > 2.f * bins || offset < -bins;
    }

    __aicore__ inline void BuildGrid(const RadiusTilingData &t, uint32_t start, uint32_t stop, bool fullRange) {
        const uint32_t n = staged ? stop - start : Min(K() <= 8 ? 1024u : 1536u, xEnd - xBegin);
        stageBegin = start;
        stageStop = start + n;
        gridPrefix = stageStop;
        if constexpr (D == 2) {
            LoadThrough(stageStop);
        } else {
            for (uint32_t j = 0; j < n; j += TILE) LoadX(j, Min(TILE, xEnd - xBegin - j), j);
            loaded = Min((n + TILE - 1) / TILE * TILE, xEnd - xBegin);
        }
        auto soa = this->template Buf<float>(offsetof(Buffers, points));
        auto low = this->template Buf<float>(offsetof(Buffers, build.ax));
        auto high = staged ? low[MAX_STAGE] : this->template Buf<float>(offsetof(Buffers, build.dist));
        auto seq = this->template Buf<int32_t>(offsetof(Buffers, out));
        auto flags = this->template Buf<uint16_t>(offsetof(Buffers, masks));
        auto bins = staged ? StageMasks() : this->template Buf<uint16_t>(offsetof(Buffers, diff));
        const uint32_t U16 = staged ? ((xEnd - xBegin + 255) / 256) * 16 : (PREFIX + 255) / 256 * 16;
        stageMaskPitch = U16;
        const uint32_t words = ((n + 255) / 256) * 16;
        // For normal finite r^2, this expands the rounded-difference/square
        // decision by more than its FP32 rounding error. A hit's y lies
        // between these representable endpoints; monotone binning preserves it.
        const float radius = t.r * 1.000002f;
        // Low and high grid edges are open-ended. The extrema only set bin resolution.
        auto extrema = this->template Buf<float>(offsetof(Buffers, out));
        // Reduce full vector repeats on V and fold the unaligned tail separately.
        const uint32_t bounds = n;
        const uint32_t reps = bounds / 64, tail = bounds % 64;
        for (uint32_t d = 0; d < D; ++d) {
            auto x = soa[d * stride + start];
            if (D == 2 && (staged || K() > 8)) {
                auto partial = low[d * 256];
                WholeReduceMin(partial, x, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(partial[128], x, 64, reps, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                if (tail) {
                    WholeReduceMin(extrema[64 + d * 16], x[reps * 64], tail, 1, 1, 1, 8);
                    WholeReduceMax(extrema[72 + d * 16], x[reps * 64], tail, 1, 1, 1, 8);
                }
            } else {
                WholeReduceMin(extrema[16 * d], x, D == 2 ? 64 : 32, 1, 1, 1, 8);
                WholeReduceMax(extrema[16 * d + 8], x, D == 2 ? 64 : 32, 1, 1, 1, 8);
            }
        }
        if (D == 2 && (staged || K() > 8)) {
            PipeBarrier<PIPE_V>();
            for (uint32_t d = 0; d < D; ++d) {
                auto partial = low[d * 256];
                WholeReduceMin(extrema[16 * d], partial, Min(64, reps), 1, 1, 1, 8);
                WholeReduceMax(extrema[16 * d + 8], partial[128], Min(64, reps), 1, 1, 1, 8);
                if (reps > 64) {
                    WholeReduceMin(extrema[128 + 16 * d], partial[64], reps - 64, 1, 1, 1, 8);
                    WholeReduceMax(extrema[136 + 16 * d], partial[192], reps - 64, 1, 1, 1, 8);
                }
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t d = 0; d < D; ++d) {
            auto x = soa[d * stride + start];
            float lo = extrema.GetValue(16 * d), hi = extrema.GetValue(16 * d + 8);
            if (D == 2 && (staged || K() > 8) && tail) {
                const float tlo = extrema.GetValue(64 + 16 * d), thi = extrema.GetValue(72 + 16 * d);
                lo = tlo < lo ? tlo : lo;
                hi = thi > hi ? thi : hi;
            }
            if (staged && reps > 64) {
                const float l = extrema.GetValue(128 + 16 * d), h = extrema.GetValue(136 + 16 * d);
                lo = l < lo ? l : lo;
                hi = h > hi ? h : hi;
            }
            if (!(lo >= -3.4e38f && hi <= 3.4e38f)) {
                gridReady = false;
                return;
            }
            stageLo[d] = lo - radius;
            stageHi[d] = hi + radius;
            origin[d] = lo;
            const float span = hi - lo;
            if (!(span <= 3.4e38f)) {
                gridReady = false;
                return;
            }
            scale[d] = span > 1e-20f ? static_cast<float>(static_cast<int32_t>(side)) / span : 1.f;
            if (!(scale[d] >= 1.17549435e-38f)) {
                gridReady = false;
                return;
            }
            soa.SetValue((d + 1) * stride - 1, __builtin_nanf(""));
            if (fullRange) continue;
            Adds(low, x, -radius, n);
            Adds(high, x, radius, n);
            PipeBarrier<PIPE_V>();
            Adds(low, low, -origin[d], n);
            Adds(high, high, -origin[d], n);
            PipeBarrier<PIPE_V>();
            Muls(low, low, scale[d], n);
            Muls(high, high, scale[d], n);
            PipeBarrier<PIPE_V>();
            for (uint32_t b = 0; b < side; ++b) {
                const float key = static_cast<float>(static_cast<int32_t>(b));
                auto target = bins[(d * side + b) * U16];
                auto loMask = flags.template ReinterpretCast<uint8_t>();
                auto hiMask = loMask[U16 * 2];
                if (b == 0) {
                    CompareScalar(target.template ReinterpretCast<uint8_t>(), low, 1.f, CMPMODE::LT, (n + 63) & ~63u);
                } else if (b + 1 == side) {
                    CompareScalar(target.template ReinterpretCast<uint8_t>(), high, key, CMPMODE::GE, (n + 63) & ~63u);
                } else {
                    CompareScalar(loMask, low, key + 1.f, CMPMODE::LT, (n + 63) & ~63u);
                    CompareScalar(hiMask, high, key, CMPMODE::GE, (n + 63) & ~63u);
                    PipeBarrier<PIPE_V>();
                    And(target, flags, flags[U16], words);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        if (fullRange) {
            // The full batch can exceed the build scratch. ExtendMasks uses
            // bounded tiles and writes the same per-axis bitmaps.
            ExtendMasks(stageStop, radius);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Append a full row of dummy candidates. Every reduction now overwrites
        // the entire usable row, including tails left by the preceding cell.
        const uint32_t padded = words * 16;
        const uint32_t page = staged ? 128 : listWidth;
        const uint32_t pitch = ((padded + page + 255) / 256) * 16;
        const uint32_t cells = gridPlane / listWidth;
        auto cellMasks = this->template Buf<uint16_t>(offsetof(Buffers, temp));
        if (staged) {
            auto halfSeq = seq.template ReinterpretCast<int16_t>();
            Duplicate(halfSeq, static_cast<int16_t>((stride - 1) * 4), padded + 128);
            PipeBarrier<PIPE_V>();
            CreateVecIndex(halfSeq, static_cast<int16_t>(start), n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(halfSeq, halfSeq, static_cast<int16_t>(2), n);
        } else {
            Duplicate(seq, static_cast<int32_t>((stride - 1) * 4), padded + listWidth);
            PipeBarrier<PIPE_V>();
            CreateVecIndex(seq, static_cast<int32_t>(start), n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(seq, seq, 2, n);
        }
        PipeBarrier<PIPE_V>();
        const uint8_t maskStep = static_cast<uint8_t>(pitch / 16);
        const uint8_t binStep = static_cast<uint8_t>(U16 / 16);
        auto table = this->template Buf<int32_t>(offsetof(Buffers, points))[D * stride];
        auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(table.GetPhyAddr());
        auto *src = reinterpret_cast<__ubuf__ uint32_t *>(seq.GetPhyAddr());
        auto *bits = reinterpret_cast<__ubuf__ uint32_t *>(cellMasks.GetPhyAddr());
        const uint32_t lines = cells / side;
        const uint32_t maxLines = Min(lines, 12288 / (pitch * side));
        for (uint32_t line0 = 0; line0 < lines; line0 += maxLines) {
            const uint32_t span = Min(maxLines, lines - line0);
            Duplicate(cellMasks, static_cast<uint16_t>(0xffff), span * side * pitch);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < span; ++i) {
                const uint32_t line = line0 + i;
                auto row = cellMasks[i * side * pitch];
                for (uint32_t word = 0; word < words; word += 128) {
                    const uint32_t width = Min(128, words - word);
                    And(row[word], bins[word], bins[(side + line) * U16 + word], static_cast<uint64_t>(width), side,
                        {1, 1, 1, maskStep, binStep, 0});
                }
                if constexpr (D == 3) {
                    PipeBarrier<PIPE_V>();
                    And(row, row, bins[(2 * side + (line >> sideShift)) * U16], static_cast<uint64_t>(words), side,
                        {1, 1, 1, maskStep, maskStep, 0});
                }
            }
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, padded + page);
            for (uint32_t c = 0; c < span * side; ++c) {
                if (staged) {
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dst) + (line0 * side + c) * 128,
                              reinterpret_cast<__ubuf__ uint16_t *>(src),
                              reinterpret_cast<__ubuf__ uint16_t *>(bits) + c * pitch, 1, 1, 0, 8, 0);
                } else
                    vreducev2(dst + (line0 * side + c) * listWidth, src, bits + c * (pitch / 2), 1, 1, 0, 8, 0);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
        }
        if (staged) {
            auto halfTable = table.template ReinterpretCast<int16_t>();
            auto front = this->template Buf<int16_t>(offsetof(Buffers, temp));
            auto back = this->template Buf<int16_t>(offsetof(Buffers, out));
            DataCopy(front, halfTable, DataCopyParams{64, 4, 4, 0});
            DataCopy(back, halfTable[64], DataCopyParams{64, 4, 4, 0});
            PipeBarrier<PIPE_V>();
            auto wide = this->template Buf<float>(offsetof(Buffers, temp))[2048];
            Cast(wide, front, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            Cast(table, wide, RoundMode::CAST_RINT, 4096);
            PipeBarrier<PIPE_V>();
        }
        uint32_t entries = cells * listWidth;
        for (uint32_t d = 0; d < D; ++d)
            Gather(table[(1 + d) * gridPlane].template ReinterpretCast<float>(), soa[d * stride],
                   table.template ReinterpretCast<uint32_t>(), 0, entries);
        PipeBarrier<PIPE_V>();
        ShiftRight(table, table, 2, entries);
        PipeBarrier<PIPE_V>();
        if (staged) {
            auto upper = this->template Buf<int32_t>(offsetof(Buffers, temp));
            auto wide = upper.template ReinterpretCast<float>();
            Cast(wide, this->template Buf<int16_t>(offsetof(Buffers, out)), RoundMode::CAST_NONE, entries);
            PipeBarrier<PIPE_V>();
            Cast(upper, wide, RoundMode::CAST_RINT, entries);
            PipeBarrier<PIPE_V>();
            ShiftLeft(upper, upper, 16, entries);
            PipeBarrier<PIPE_V>();
            Add(table, table, upper, entries);
        } else
            Adds(table, table, static_cast<int32_t>(xBegin), entries);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CellOffsets(uint32_t count) {
        auto ys = this->template Buf<float>(offsetof(Buffers, diff));
        auto normalized = this->template Buf<float>(offsetof(Buffers, temp)), step = normalized[Q];
        const uint32_t rounded = (count + 63) & ~63u;
        auto indices = this->template Buf<int32_t>(offsetof(Buffers, cellBytes));
        auto keys = step.template ReinterpretCast<int32_t>();
        Duplicate(indices, 0, rounded);
        for (uint32_t d = 0; d < D; ++d) {
            AxisKeys(ys[d * Q], normalized, keys, d, count);
            ShiftLeft(keys, keys, static_cast<int32_t>(d * sideShift), count);
            PipeBarrier<PIPE_V>();
            Add(indices, indices, keys, count);
            PipeBarrier<PIPE_V>();
        }
        Muls(indices, indices, static_cast<int32_t>(4 * listWidth), count);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L, bool Indirect = false>
    __aicore__ inline void ScoreWave(uint32_t begin, uint32_t first, uint32_t num, uint32_t slot,
                                     const RadiusTilingData &t) {
        constexpr uint32_t PAIRS = 2048, ROWS = PAIRS / L, BLOCKS = PAIRS / 8;
        auto table = this->template Buf<uint32_t>(offsetof(Buffers, points))[D * stride];
        auto temp = this->template Buf<float>(offsetof(Buffers, temp));
        auto sum = temp;
        auto dx = temp[PAIRS];
        auto j = temp[2 * PAIRS].template ReinterpretCast<int32_t>();
        auto scratch = this->template Buf<int32_t>(offsetof(Buffers, diff))[D * Q];
        auto blk = scratch;
        auto yBroadcast = scratch[BLOCKS].template ReinterpretCast<float>();
        auto rowStarts = scratch[BLOCKS + D * ROWS * 8];
        auto y = this->template Buf<float>(offsetof(Buffers, diff));
        auto qForBlock = this->template Buf<uint32_t>(offsetof(Buffers, blockRow));
        auto blockInRow = this->template Buf<int32_t>(offsetof(Buffers, blockInRow));
        auto cells = this->template Buf<int32_t>(offsetof(Buffers, cellBytes));
        const uint32_t pairs = num * L;
        auto mask = this->template Buf<uint8_t>(offsetof(Buffers, masks))[slot * 1024];
        if constexpr (L == 64)
            Brcb(blk, cells[first], (num + 7) / 8, {1, 8});
        else
            Gather(blk, cells[first], qForBlock, 0, num * L / 8);
        PipeBarrier<PIPE_V>();
        Add(blk, blk, blockInRow, num * L / 8);
        PipeBarrier<PIPE_V>();
        auto addresses = blk.template ReinterpretCast<uint32_t>();
        for (uint32_t d = 0; d < D; ++d) {
            auto v = temp[d * pairs].template ReinterpretCast<uint32_t>();
            Gatherb(v, table[(1 + d) * gridPlane], addresses, pairs / 64, {1, 8});
            Brcb(yBroadcast[d * ROWS * 8], y[d * Q + first], (num + 7) / 8, {1, 8});
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(64);
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t h = 0; h < L; h += 64) {
                auto v = temp[d * pairs + h];
                Sub<float, false>(v, v, yBroadcast[d * ROWS * 8], 64, num, {1, 1, 0, L / 8, L / 8, 1});
            }
        }
        PipeBarrier<PIPE_V>();
        Mul<float, false>(temp, temp, temp, 64, D * pairs / 64, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(sum, sum, temp[pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        if constexpr (D == 3) {
            PipeBarrier<PIPE_V>();
            Add<float, false>(sum, sum, temp[2 * pairs], 64, pairs / 64, {1, 1, 1, 8, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        CompareScalar<float, uint8_t, false>(mask, sum, t.r2, CMPMODE::LE, 64, pairs / 64, {});
        Gatherb(j.template ReinterpretCast<uint32_t>(), table, addresses, pairs / 64, {1, 8});
        PipeBarrier<PIPE_V>();
        if (!Indirect && t.ignore_same_index && begin + first + num > xBegin && begin + first < xEnd) {
            auto qSeq = yBroadcast.template ReinterpretCast<int32_t>();
            CreateVecIndex(rowStarts[2 * ROWS], static_cast<int32_t>(begin + first), (num + 7) & ~7u);
            PipeBarrier<PIPE_V>();
            Brcb(qSeq, rowStarts[2 * ROWS], (num + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            auto relative = sum.template ReinterpretCast<int32_t>();
            ShiftLeft(relative, j, 16, pairs);
            PipeBarrier<PIPE_V>();
            auto u = relative.template ReinterpretCast<uint32_t>();
            ShiftRight(u, u, 16u, pairs);
            PipeBarrier<PIPE_V>();
            Adds(relative, relative, static_cast<int32_t>(xBegin), pairs);
            PipeBarrier<PIPE_V>();
            Cast(sum, relative, RoundMode::CAST_RINT, pairs);
            Cast(yBroadcast, qSeq, RoundMode::CAST_RINT, ((num + 7) & ~7u) * 8);
            PipeBarrier<PIPE_V>();
            for (uint32_t h = 0; h < L; h += 64) Sub(dx[h], sum[h], yBroadcast, 64, num, {1, 1, 0, L / 8, L / 8, 1});
            PipeBarrier<PIPE_V>();
            CompareScalar(mask[512], dx, 0.f, CMPMODE::NE, pairs);
            PipeBarrier<PIPE_V>();
            auto m16 = mask.template ReinterpretCast<uint16_t>();
            And(m16, m16, m16[256], (pairs + 15) / 16);
            PipeBarrier<PIPE_V>();
        }
        auto hits = this->template Buf<int32_t>(offsetof(Buffers, out))[slot * PAIRS];
        Compact(hits, j, mask, pairs);
        SetFlag<HardEvent::V_S>(static_cast<event_t>(slot));
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L>
    __aicore__ inline void CollectWave(uint32_t first, uint32_t num, uint32_t slot, uint16_t *active, uint16_t *found,
                                       uint32_t *resume, uint32_t &firstRef, uint32_t &live) {
        constexpr uint32_t PAIRS = 2048, ROWS = PAIRS / L, BLOCKS = PAIRS / 8;
        auto table = this->template Buf<uint32_t>(offsetof(Buffers, points))[D * stride];
        auto temp = this->template Buf<float>(offsetof(Buffers, temp));
        auto dx = temp[PAIRS];
        auto scratch = this->template Buf<int32_t>(offsetof(Buffers, diff))[D * Q];
        auto rowStarts = scratch[BLOCKS + D * ROWS * 8];
        auto outIx = dx.template ReinterpretCast<int32_t>();
        auto packed = this->template Buf<int32_t>(offsetof(Buffers, packed));
        auto pattern = this->template Buf<uint32_t>(offsetof(Buffers, queryPattern));
        auto lane = this->template Buf<int32_t>(offsetof(Buffers, lane));
        auto cells = this->template Buf<int32_t>(offsetof(Buffers, cellBytes));
        auto mask = this->template Buf<uint8_t>(offsetof(Buffers, masks))[slot * 1024];
        auto hits = this->template Buf<int32_t>(offsetof(Buffers, out))[slot * PAIRS];
        WaitFlag<HardEvent::V_S>(static_cast<event_t>(slot));
        uint32_t prefix = 0;
        auto bits = mask.template ReinterpretCast<uint64_t>();
        auto starts = rowStarts[slot * ROWS];
        // Keep the four independent population counts on the fast path. One
        // 64-bit UB store supplies two consecutive 32-bit byte offsets.
        auto offsetPairs = starts.template ReinterpretCast<uint64_t>();
        uint32_t badGroups = 0, i = 0;
        for (; i + 4 <= num; i += 4) {
            const uint32_t a = this->template HitCount<L>(bits, i), b = this->template HitCount<L>(bits, i + 1);
            const uint32_t c = this->template HitCount<L>(bits, i + 2), d = this->template HitCount<L>(bits, i + 3);
            const uint32_t mid = prefix + a + b;
            offsetPairs.SetValue(i / 2, (static_cast<uint64_t>((prefix + a) * 4) << 32) | (prefix * 4));
            offsetPairs.SetValue(i / 2 + 1, (static_cast<uint64_t>((mid + c) * 4) << 32) | (mid * 4));
            prefix = mid + c + d;
            if (Min(Min(a, b), Min(c, d)) < K()) badGroups |= 1u << (i / 4);
        }
        for (; i < num; ++i) {
            const uint32_t n = this->template HitCount<L>(bits, i);
            starts.SetValue(i, prefix * 4);
            prefix += n;
            if (n < K()) badGroups |= 1u << (i / 4);
        }
        // A short row resumes the original ordered scan. Consecutive offsets
        // also give its hit count, so rescanning its bitmap is unnecessary.
        while (badGroups) {
            const uint32_t g = __builtin_ctz(badGroups) * 4, last = Min(g + 4, num);
            uint32_t start = starts.GetValue(g) >> 2;
            for (uint32_t i = g; i < last; ++i) {
                const uint32_t end = i + 1 < num ? starts.GetValue(i + 1) >> 2 : prefix;
                const uint32_t n = end - start;
                if (n < K()) {
                    const uint32_t q = first + i, next = QueryCells().GetValue(q);
                    found[q] = n;
                    resume[q] = next;
                    firstRef = Min(firstRef, next);
                    active[live++] = q;
                }
                start = end;
            }
            badGroups &= badGroups - 1;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Gather(outIx, rowStarts[slot * ROWS], pattern, 0, num * K());
        PipeBarrier<PIPE_V>();
        Add(outIx, outIx, lane, num * K());
        PipeBarrier<PIPE_V>();
        Gather(packed[first * K()], hits, outIx.template ReinterpretCast<uint32_t>(), 0, num * K());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t L>
    __aicore__ inline uint32_t GridQueries(uint32_t begin, uint32_t count, uint16_t *active, uint16_t *found,
                                           uint32_t *resume, uint32_t &firstRef, const RadiusTilingData &t) {
        constexpr uint32_t ROWS = 2048 / L;
        Deinterleave(this->template Buf<float>(offsetof(Buffers, diff)), Q, yF, count * D);
        PipeBarrier<PIPE_V>();
        CellOffsets(count);
        auto limits = QueryCells().template ReinterpretCast<int32_t>();
        auto keys = this->template Buf<uint32_t>(offsetof(Buffers, cellBytes));
        auto lut = this->template Buf<int32_t>(offsetof(Buffers, points))[D * stride];
        Gather(limits, lut, keys, (L - 1) * 4, count);
        PipeBarrier<PIPE_V>();
        ShiftLeft(limits, limits, 16, count);
        PipeBarrier<PIPE_V>();
        auto ul = limits.template ReinterpretCast<uint32_t>();
        ShiftRight(ul, ul, 16u, count);
        PipeBarrier<PIPE_V>();
        Adds(limits, limits, 1, count);
        PipeBarrier<PIPE_V>();
        Mins(limits, limits, static_cast<int32_t>(gridPrefix), count);
        PipeBarrier<PIPE_V>();
        uint32_t live = 0;
        const uint32_t waves = (count + ROWS - 1) / ROWS;
        // The query output plane temporarily holds both packets of compacted j values. Score wave i
        // on V while S reads the previous wave's masks and finds its row offsets.
        for (uint32_t wave = 0; wave <= waves; ++wave) {
            if (wave < waves) {
                const uint32_t first = wave * ROWS;
                ScoreWave<L>(begin, first, Min(ROWS, count - first), wave & 1, t);
            }
            if (wave) {
                const uint32_t first = (wave - 1) * ROWS;
                CollectWave<L>(first, Min(ROWS, count - first), (wave - 1) & 1, active, found, resume, firstRef, live);
            }
        }
        return live;
    }

    __aicore__ inline void ExtendMasks(uint32_t limit, float radius) {
        LoadThrough(limit);
        auto soa = this->template Buf<float>(offsetof(Buffers, points));
        auto tmp = this->template Buf<float>(offsetof(Buffers, temp));
        auto lo = tmp, hi = tmp[PREFIX];
        auto flags = this->template Buf<uint16_t>(offsetof(Buffers, masks));
        auto bins = StageMasks();
        for (uint32_t base = indexed; base < limit;) {
            const uint32_t n = Min(PREFIX, limit - base), rounded = (n + 63) & ~63u;
            for (uint32_t d = 0; d < 2; ++d) {
                auto x = soa[d * stride + base];
                Adds(lo, x, -radius, n);
                Adds(hi, x, radius, n);
                PipeBarrier<PIPE_V>();
                Adds(lo, lo, -origin[d], n);
                Adds(hi, hi, -origin[d], n);
                PipeBarrier<PIPE_V>();
                Muls(lo, lo, scale[d], n);
                Muls(hi, hi, scale[d], n);
                PipeBarrier<PIPE_V>();
                for (uint32_t b = 0; b < 8; ++b) {
                    auto target = bins[(d * 8 + b) * stageMaskPitch + base / 16];
                    const float v = static_cast<float>(static_cast<int32_t>(b));
                    if (!b)
                        CompareScalar(target.template ReinterpretCast<uint8_t>(), lo, 1.f, CMPMODE::LT, rounded);
                    else if (b == 7)
                        CompareScalar(target.template ReinterpretCast<uint8_t>(), hi, 7.f, CMPMODE::GE, rounded);
                    else {
                        CompareScalar(flags.template ReinterpretCast<uint8_t>(), lo, v + 1, CMPMODE::LT, rounded);
                        CompareScalar(flags[128].template ReinterpretCast<uint8_t>(), hi, v, CMPMODE::GE, rounded);
                        PipeBarrier<PIPE_V>();
                        And(target, flags, flags[128], (rounded + 15) / 16);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            base += n;
        }
        if (indexed < limit) indexed = limit;
    }

    __aicore__ inline void TailPages(uint64_t wanted, uint32_t *cursor, uint32_t limit) {
        auto tmp = this->template Buf<int16_t>(offsetof(Buffers, temp));
        auto bin = StageMasks();
        auto flags = this->template Buf<uint16_t>(offsetof(Buffers, masks));
        auto head = flags[512].template ReinterpretCast<uint8_t>();
        auto ramp = this->template Buf<float>(offsetof(Buffers, temp))[4096];
        auto page = this->template Buf<int16_t>(offsetof(Buffers, out));
        auto scratch = page[4096];
        CreateVecIndex(tmp, static_cast<int16_t>(0), limit);
        CreateVecIndex(ramp, 0.f, 256);
        PipeBarrier<PIPE_V>();
        ShiftLeft(tmp, tmp, static_cast<int16_t>(2), limit);
        PipeBarrier<PIPE_V>();
        while (wanted) {
            const uint32_t c = __builtin_ctzll(wanted), start = cursor[c], base = start & ~255u;
            const uint32_t n = Min(MAX_STAGE, limit - base), words = ((n + 255) / 256) * 16;
            Duplicate(scratch, static_cast<int16_t>((stride - 1) * 4), 64);
            And(flags, bin[(c & 7) * stageMaskPitch + base / 16], bin[(8 + (c >> 3)) * stageMaskPitch + base / 16],
                words);
            CompareScalar(head, ramp, static_cast<float>(static_cast<int32_t>(start - base)), CMPMODE::GE, 256);
            PipeBarrier<PIPE_V>();
            And(flags, flags, head.template ReinterpretCast<uint16_t>(), 16);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, n);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(scratch.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(tmp[base].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(flags.GetPhyAddr()), 1, 1, 0, 8, 0);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
            DataCopy(page[c * 64], scratch, 64);
            PipeBarrier<PIPE_V>();
            cursor[c] = base + n;
            wanted &= wanted - 1;
        }
    }

    template <bool Cached>
    __aicore__ inline void ScoreTail(uint32_t begin, uint32_t count, const uint16_t *todo, uint16_t *found,
                                     uint32_t *resume, const uint32_t *limits, const RadiusTilingData &t) {
        auto map = this->template Buf<uint32_t>(offsetof(Buffers, raw));
        auto ys = this->template Buf<float>(offsetof(Buffers, diff));
        auto dense = this->template Buf<float>(offsetof(Buffers, out))[2048];
        auto key = dense[2 * Q].template ReinterpretCast<int32_t>();
        auto mask = dense[3 * Q].template ReinterpretCast<uint8_t>();
        auto page = this->template Buf<uint16_t>(offsetof(Buffers, out));
        auto bmap = this->template Buf<uint32_t>(offsetof(Buffers, blockRow));
        auto blk = ys[2 * Q].template ReinterpretCast<int32_t>();
        auto yc = ys[2 * Q + 256];
        auto temp = this->template Buf<float>(offsetof(Buffers, temp));
        auto ix = temp[4096].template ReinterpretCast<int32_t>();
        auto packed = this->template Buf<int32_t>(offsetof(Buffers, packed));
        auto soa = this->template Buf<float>(offsetof(Buffers, points));
        for (uint32_t i = 0; i < count; ++i) map.SetValue(i, todo[i] * 4);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Gather(dense, ys, map, 0, count);
        Gather(dense[Q], ys[Q], map, 0, count);
        Gather(key, this->template Buf<int32_t>(offsetof(Buffers, cellBytes)), map, 0, count);
        PipeBarrier<PIPE_V>();
        if constexpr (!Cached) {
            ShiftRight(key, key, 1, count);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t first = 0; first < count; first += 32) {
            const uint32_t n = Min(32, count - first), nr = (n + 1) & ~1u, pairs = n * 64;
            // Duplicate the last valid cell for a possible unconsumed Gatherb half-repeat.
            if (nr != n) {
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                key.SetValue(first + n, key.GetValue(first + n - 1));
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
            }
            if constexpr (Cached) {
                Brcb(blk, key[first], (n + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Add(blk, blk, this->template Buf<int32_t>(offsetof(Buffers, blockInRow)), n * 8);
                PipeBarrier<PIPE_V>();
                auto table = this->template Buf<uint32_t>(offsetof(Buffers, points))[2 * stride];
                auto offsets = ix.template ReinterpretCast<uint32_t>();
                Gatherb(offsets, table, blk.template ReinterpretCast<uint32_t>(), n, {1, 8});
                PipeBarrier<PIPE_V>();
                ShiftRight(offsets, offsets, 16u, pairs);
            } else {
                Gather(blk, key[first], bmap, 0, nr * 4);
                PipeBarrier<PIPE_V>();
                Add(blk, blk, bmap[128].template ReinterpretCast<int32_t>(), nr * 4);
                PipeBarrier<PIPE_V>();
                Gatherb(temp.template ReinterpretCast<uint16_t>(), page, blk.template ReinterpretCast<uint32_t>(),
                        nr / 2, {1, 8});
            }
            Brcb(yc, dense[first], (n + 7) / 8, {1, 8});
            Brcb(yc[256], dense[Q + first], (n + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            if constexpr (!Cached) {
                Cast(temp[2048], temp.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, pairs);
                PipeBarrier<PIPE_V>();
                Cast(ix, temp[2048], RoundMode::CAST_RINT, pairs);
                PipeBarrier<PIPE_V>();
            }
            Gather(temp, soa, ix.template ReinterpretCast<uint32_t>(), 0, pairs);
            Gather(temp[pairs], soa[stride], ix.template ReinterpretCast<uint32_t>(), 0, pairs);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(64);
            Sub<float, false>(temp, temp, yc, 64, n, {1, 1, 0, 8, 8, 1});
            Sub<float, false>(temp[pairs], temp[pairs], yc[256], 64, n, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Mul<float, false>(temp, temp, temp, 64, 2 * n, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Add<float, false>(temp, temp, temp[pairs], 64, n, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            CompareScalar<float, uint8_t, false>(mask, temp, t.r2, CMPMODE::LE, 64, n, {});
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t q = todo[first + i],
                               c = (static_cast<uint32_t>(
                                        this->template Buf<int32_t>(offsetof(Buffers, cellBytes)).GetValue(q)) >>
                                    8);
                uint32_t hits = found[q];
                uint64_t m = mask.template ReinterpretCast<uint64_t>().GetValue(i);
                while (m && hits < K()) {
                    const uint32_t j = xBegin + static_cast<uint32_t>(ix.GetValue(i * 64 + __builtin_ctzll(m))) / 4;
                    if (!t.ignore_same_index || j != begin + q) packed.SetValue(q * K() + hits++, j);
                    m &= m - 1;
                }
                found[q] = hits;
                if (hits < K())
                    resume[q] =
                        Min(Cached ? stageStop : limits[c], static_cast<uint32_t>(ix.GetValue(i * 64 + 63)) / 4 + 1);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void StageTodo(uint32_t begin, uint32_t &live, uint16_t *todo, uint16_t *found, uint32_t *resume,
                                     uint32_t &firstRef, const RadiusTilingData &t) {
        uint32_t cursor[64];
        uint16_t selected[Q];
        const uint32_t size = xEnd - xBegin;
        uint32_t limit = Min(size, stageStop + NEXT);
        uint32_t spill = 0;
        for (uint32_t i = 0; i < live; ++i)
            if (resume[todo[i]] < stageStop) selected[spill++] = todo[i];
        if (spill) {
            ScoreTail<true>(begin, spill, selected, found, resume, cursor, t);
            uint32_t left = 0;
            for (uint32_t i = 0; i < live; ++i)
                if (found[todo[i]] < K()) todo[left++] = todo[i];
            live = left;
        }
        while (live > SMALL) {
            uint32_t num = 0;
            uint64_t wanted = 0;
            for (uint32_t i = 0; i < live; ++i) {
                const uint32_t q = todo[i], pos = resume[q];
                if (pos >= size) continue;
                const uint32_t c =
                    (static_cast<uint32_t>(this->template Buf<int32_t>(offsetof(Buffers, cellBytes)).GetValue(q)) >> 8);
                cursor[c] = pos;
                wanted |= 1ull << c;
                selected[num++] = q;
            }
            if (num <= SMALL) break;
            ExtendMasks(limit, t.r * 1.000002f);
            TailPages(wanted, cursor, limit);
            ScoreTail<false>(begin, num, selected, found, resume, cursor, t);
            uint32_t left = 0;
            for (uint32_t i = 0; i < live; ++i)
                if (found[todo[i]] < K()) todo[left++] = todo[i];
            live = left;
            limit = size;
        }
        firstRef = size;
        for (uint32_t i = 0; i < live; ++i) firstRef = Min(firstRef, resume[todo[i]]);
    }

    __aicore__ inline void DirectTail(uint32_t begin, uint32_t &live, uint16_t *todo, uint16_t *found, uint32_t *resume,
                                      uint32_t start, const RadiusTilingData &t) {
        auto soa = this->template Buf<float>(offsetof(Buffers, points));
        auto dx = this->template Buf<float>(offsetof(Buffers, temp)), dy = dx[2048];
        auto bits = this->template Buf<uint8_t>(offsetof(Buffers, masks));
        auto packed = this->template Buf<int32_t>(offsetof(Buffers, packed));
        uint32_t left = 0;
        for (uint32_t i = 0; i < live; ++i) {
            const uint32_t q = todo[i];
            uint32_t hits = found[q];
            const float y0 = yF.GetValue(q * 2), y1 = yF.GetValue(q * 2 + 1);
            for (uint32_t pos = resume[q] & ~63u; pos < xEnd - xBegin && hits < K(); pos += 1024) {
                const uint32_t n = Min(1024, xEnd - xBegin - pos), len = (n + 63) & ~63u;
                if (loaded < pos + n) LoadThrough(Min(xEnd - xBegin, (pos + n + 255) & ~255u));
                Adds(dx, soa[pos], -y0, len);
                Adds(dy, soa[stride + pos], -y1, len);
                PipeBarrier<PIPE_V>();
                Mul(dx, dx, dx, len);
                Mul(dy, dy, dy, len);
                PipeBarrier<PIPE_V>();
                Add(dx, dx, dy, len);
                PipeBarrier<PIPE_V>();
                CompareScalar(bits, dx, t.r2, CMPMODE::LE, len);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t w = 0; w < len / 64 && hits < K(); ++w) {
                    uint64_t m = bits.template ReinterpretCast<uint64_t>().GetValue(w);
                    const uint32_t base = pos + 64 * w;
                    if (base < resume[q]) m &= ~0ull << (resume[q] - base);
                    while (m && hits < K()) {
                        uint32_t j = base + __builtin_ctzll(m);
                        if (j >= pos + n) break;
                        if (!t.ignore_same_index || j + xBegin != begin + q)
                            packed.SetValue(q * K() + hits++, xBegin + j);
                        m &= m - 1;
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
            found[q] = hits;
            if (hits < K()) {
                resume[q] = xEnd - xBegin;
                todo[left++] = q;
            }
        }
        live = left;
    }

    __aicore__ inline void Group(uint32_t begin, uint32_t count, const RadiusTilingData &t) {
        auto raw = this->template Buf<T>(offsetof(Buffers, yRaw));
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        Load(raw, yGM[begin * D], count * D);
        auto out = this->template Buf<int32_t>(offsetof(Buffers, out));
        auto oq = out.template ReinterpretCast<int64_t>();
        auto oj = this->template Buf<int64_t>(offsetof(Buffers, temp));
        if (!gridReady) Duplicate(this->template Buf<int32_t>(offsetof(Buffers, packed)), -1, count * K());
        if constexpr (sizeof(T) == 2) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            yF = this->template Buf<float>(offsetof(Buffers, yCast));
            Cast(yF, raw, RoundMode::CAST_NONE, count * D);
            // Deinterleave reads the widened values on the vector pipe.
            PipeBarrier<PIPE_V>();
        } else {
            yF = raw.template ReinterpretCast<float>();
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        // The previous group's DMA can drain while this group's y is loaded.
        // ScoreWave reuses the query output plane for its two result packets.
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        if (!gridReady) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        uint16_t active[Q], found[Q];
        uint32_t resume[Q];
        const uint32_t size = xEnd - xBegin;
        uint32_t live = count, firstRef = 0;
        if (gridReady) {
            firstRef = size;
            if constexpr (FixedK)
                live = GridQueries<64>(begin, count, active, found, resume, firstRef, t);
            else if (listWidth == 64)
                live = GridQueries<64>(begin, count, active, found, resume, firstRef, t);
            else if (listWidth == 128)
                live = GridQueries<128>(begin, count, active, found, resume, firstRef, t);
            else
                live = GridQueries<256>(begin, count, active, found, resume, firstRef, t);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                active[i] = i;
                found[i] = 0;
                resume[i] = 0;
            }
        }
        if constexpr (D == 2) {
            if (staged && gridReady) {
                auto pk = this->template Buf<uint32_t>(offsetof(Buffers, packed));
                ShiftLeft(pk, pk, 16u, count * K());
                PipeBarrier<PIPE_V>();
                ShiftRight(pk, pk, 16u, count * K());
                PipeBarrier<PIPE_V>();
                if (xBegin) {
                    auto pi = pk.template ReinterpretCast<int32_t>();
                    Adds(pi, pi, static_cast<int32_t>(xBegin), count * K());
                    PipeBarrier<PIPE_V>();
                }
            }
            if (staged && gridReady && live) {
                if (orderedAxis >= 0)
                    OrderedTail(begin, live, active, found, resume, firstRef, t);
                else
                    StageTodo(begin, live, active, found, resume, firstRef, t);
            }
        }
        if constexpr (D == 2) {
            if (staged && live && firstRef < size) {
                DirectTail(begin, live, active, found, resume, firstRef, t);
                firstRef = size;
            }
        }
        for (uint32_t pos = firstRef & ~(TILE - 1); pos < size && firstRef < size && live && t.r > 0; pos += TILE) {
            // A skewed batch can exceed the host's average size bound. Keep its
            // prefix resident and stream successive overflow tiles in the final slot.
            const uint32_t lastSlot = (NX - 1) / TILE * TILE;
            const uint32_t slot = Min(pos, lastSlot);
            const uint32_t len = Min(TILE, size - pos);
            if (pos >= loaded || (pos >= lastSlot && size > NX)) {
                LoadX(pos, len, slot);
                loaded = pos + len;
            }
            SetMaskNorm();
            SetVectorMask<float>(64);
            if constexpr (D == 3) {
                Scan3D(live, count, active, slot, t.r2);
            } else {
                for (uint32_t first = 0; first < live; first += WAVE)
                    Scan2DWave(first, Min(WAVE, live - first), active, slot, t.r2);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const auto bits = this->template Buf<uint64_t>(offsetof(Buffers, out));
            uint32_t remaining = 0;
            for (uint32_t i = 0; i < live; ++i) {
                const uint32_t qi = active[i], q = begin + qi, base = xBegin + pos, row = qi * K();
                if constexpr (D == 3) {
                    // One tile produces exactly four mask words. Sparse 3D
                    // queries often skip a whole tile without changing their row.
                    const uint32_t maskBase = i * (TILE / 64);
                    const uint64_t any = bits.GetValue(maskBase) | bits.GetValue(maskBase + 1) |
                                         bits.GetValue(maskBase + 2) | bits.GetValue(maskBase + 3);
                    if (!any) {
                        active[remaining++] = qi;
                        continue;
                    }
                }
                uint32_t hits = found[qi];
                for (uint32_t w = 0; w * 64 < len && hits < K(); ++w) {
                    uint64_t mask = bits.GetValue(i * (TILE / 64) + w);
                    const uint32_t wordStart = pos + 64 * w;
                    if (wordStart + 64 <= resume[qi]) continue;
                    if (wordStart < resume[qi]) mask &= ~0ull << (resume[qi] - wordStart);
                    const uint32_t left = len - w * 64;
                    if (left < 64) mask &= (1ull << left) - 1;
                    if (t.ignore_same_index && q - base - 64 * w < 64) mask &= ~(1ull << ((q - base) & 63));
                    while (mask && hits < K()) {
                        this->template Buf<int32_t>(offsetof(Buffers, packed))
                            .SetValue(row + hits, base + 64 * w + __builtin_ctzll(mask));
                        ++hits;
                        mask &= mask - 1;
                    }
                }
                found[qi] = hits;
                if (hits < K()) active[remaining++] = qi;
            }
            live = remaining;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if (live && (gridReady || staged)) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < live; ++i) {
                const uint32_t q = active[i];
                for (uint32_t h = found[q]; h < K(); ++h)
                    this->template Buf<int32_t>(offsetof(Buffers, packed)).SetValue(q * K() + h, -1);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        auto packed = this->template Buf<int32_t>(offsetof(Buffers, packed));
        auto tmp = this->template Buf<int32_t>(offsetof(Buffers, temp));
        const uint32_t slots = count * K();
        // Expand in bounded spans using the same row map as CollectWave.  The
        // distance tile is now dead and provides the second int64 output plane.
        auto q32 = tmp[2 * SLOTS];
        const uint32_t span = (MAP / K()) & ~7u;
        for (uint32_t i = 0; i < count; i += span) {
            const uint32_t n = Min(span, count - i) * K();
            ShiftRight(q32[i * K()], this->template Buf<int32_t>(offsetof(Buffers, queryPattern)), 2, n);
            PipeBarrier<PIPE_V>();
            Adds(q32[i * K()], q32[i * K()], static_cast<int32_t>(begin + i), n);
        }
        if (live) {
            ShiftRight(tmp, packed, 31, slots);
            PipeBarrier<PIPE_V>();
            auto q16 = q32.template ReinterpretCast<uint16_t>();
            Or(q16, q16, tmp.template ReinterpretCast<uint16_t>(), slots * 2);
        }
        PipeBarrier<PIPE_V>();
        Cast(oq, q32, RoundMode::CAST_NONE, slots);
        Cast(oj, packed, RoundMode::CAST_NONE, slots);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const DataCopyExtParams cp{1, count * K() * 8, 0, 0, 0};
        DataCopyPad(outGM[2 * begin * K()], out, cp);
        DataCopyPad(outGM[2 * (static_cast<uint32_t>(t.m) + begin) * K()], tmp, cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

public:
    __attribute__((noinline, aligned(16384))) __aicore__ static bool TryCertificate(GM_ADDR x, GM_ADDR y, GM_ADDR dst,
            const RadiusTilingData &t, GM_ADDR tiling) {
        ICachePreLoad(6);
        CertifiedCells cells;
        return cells.Run(x, y, dst, t, tiling);
    }
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR px, GM_ADDR py, GM_ADDR dst, const RadiusTilingData &t) {
        const uint32_t m = t.m, core = GetBlockIdx(), cores = t.used_cores;
        const uint32_t begin = m * core / cores, end = m * (core + 1) / cores;
        this->k = t.max_num_neighbors;
        xGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(dst));
        GlobalTensor<int64_t> ptrX, ptrY;
        ptrX.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(px));
        ptrY.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(py));
        constexpr uint32_t legacyBytes = FixedK == 4 && sizeof(Buffers) < OrderedCells::UbBytes
                                           ? OrderedCells::UbBytes : sizeof(Buffers);
        pipe.InitBuffer(arena, legacyBytes);
        InitComponentMask();
        auto row = this->template Buf<int32_t>(offsetof(Buffers, queryPattern));
        auto lane = this->template Buf<int32_t>(offsetof(Buffers, lane));
        auto seq = this->template Buf<int32_t>(offsetof(Buffers, temp));
        if ((K() & (K() - 1)) == 0) {
            const int32_t shift = __builtin_ctz(K());
            CreateVecIndex(seq, 0, MAP);
            PipeBarrier<PIPE_V>();
            ShiftRight(row, seq, shift, MAP);
            PipeBarrier<PIPE_V>();
            ShiftLeft(lane, row, shift, MAP);
            PipeBarrier<PIPE_V>();
            Sub(lane, seq, lane, MAP);
            PipeBarrier<PIPE_V>();
            ShiftLeft(row, row, 2, MAP);
            ShiftLeft(lane, lane, 2, MAP);
        } else {
            uint32_t col = 0, q = 0;
            for (uint32_t i = 0; i < MAP; ++i) {
                row.SetValue(i, q * 4);
                lane.SetValue(i, col * 4);
                if (++col == K()) {
                    col = 0;
                    ++q;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        uint32_t batchStart = 0;
        for (uint32_t b = 0; b + 1 < t.ry && batchStart < end; ++b) {
            const uint32_t batchEnd = Boundary(ptrY, b + 1, t.ry, m);
            const uint32_t start = begin > batchStart ? begin : batchStart;
            const uint32_t stop = Min(batchEnd, end);
            if (start < stop) {
                xBegin = Boundary(ptrX, b, t.rx, t.n);
                xEnd = Boundary(ptrX, b + 1, t.rx, t.n);
                loaded = indexed = 0;
                stride = ((Min(xEnd - xBegin, NX) + TILE - 1) / TILE) * TILE + 8;
                gridReady = t.r2 >= 1.17549435e-38f && t.r2 <= 3.40282346e38f && t.r > 0 && xEnd - xBegin >= TILE &&
                            stop - start >= 32;
                edited = false;
                staged = D == 2 && K() <= 8 && xEnd - xBegin <= 6144 && gridReady;
                bool useStages = staged;
                if (gridReady) {
                    Base::GridShape();
                    if (staged)
                        Base::template BuildGrid<true>(t, &useStages);
                    else
                        Base::template BuildGrid<false>(t);
                }
                if (!gridReady || !useStages) {
                    const uint32_t step = Min(Q, SLOTS / K());
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    for (uint32_t q = start; q < stop; q += step) Base::Group(q, Min(step, stop - q), t);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                } else {
                    if (gridReady) {
                        GridShape();
                        const uint32_t size = xEnd - xBegin;
                        const bool fullRange = NeedsFullRange(size);
                        uint32_t prefix = Min(FIRST, size);
                        if constexpr (FixedK == 4) {
                            if (fullRange && t.rx == 2 && t.ry == 2 && !t.ignore_same_index) {
                                OrderedCells cells(*this);
                                cells.Run(start, stop, scale[0] > scale[1] ? 0 : 1, t);
                                return;
                            }
                            // Expected neighbors in 1024 references under the
                            // prefix bounding box. Sparse batches amortize a longer index.
                            float width = 8.f / scale[0], height = 8.f / scale[1];
                            if (t.r2 * 3216.9909f < 4.f * width * height)
                                prefix = Min(4096u, size);
                        }
                        BuildGrid(t, 0, fullRange ? size : prefix, fullRange || prefix > MAX_STAGE);
                        indexed = stageStop;
                        if (gridReady && !fullRange)
                            CheckOrder();
                        else
                            orderedAxis = -1;
                    }
                    const uint32_t step = Min(Q, SLOTS / K());
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    for (uint32_t q = start; q < stop; q += step) Group(q, Min(step, stop - q), t);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
            }
            batchStart = batchEnd;
        }
    }
};
