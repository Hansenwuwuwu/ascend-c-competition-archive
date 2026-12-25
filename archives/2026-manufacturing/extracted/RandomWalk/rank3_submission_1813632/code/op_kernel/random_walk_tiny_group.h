// GOD-MODE Round 4 Tiny Uniform entries:
//   - TC2 (MODE 12, blk=1): Exact winning 4-way unrolled 2-tensor MTE2 + scalar seeds/rand,
//     UPGRADED with plain 128B copy_gm_to_ubuf (ZERO align_b32!) + lazy rows[16] ONLY if u==15!
//   - TC1 (MODE 13, blk=4): Exact winning blk=4 3-tensor MTE2 + scalar seeds[w],
//     UPGRADED with plain 128B copy_gm_to_ubuf (ZERO align_b32 on input!) + lazy rows[16] ONLY if u==15!
constexpr uint32_t TINY_ROW_OFF   = 0u;
constexpr uint32_t TINY_COL_OFF   = 256u;
constexpr uint32_t TINY_RAND_OFF  = 512u;
constexpr uint32_t TINY_TRACE_OFF = 768u;

__aicore__ __attribute__((always_inline)) int64_t LoadTinyRpEnd16(
    const __ubuf__ int64_t *rpUb, const __gm__ int64_t *rows, uint32_t u) {
    if (__builtin_expect(u < 15u, 1)) return rpUb[u + 1u];
    return rows[16];
}

// ============================================================================
// MODE 12 (TC2 FP32 N=16, E=32, B=4, L=1, blk=1):
//   Plain copy_gm_to_ubuf (128B rows[0..15] + 256B col) -> ZERO align_b32 MTE2!
//   Overlapped scalar seeds[0..3] + rand[0..3] + unrolled 4-way + plain 64B MTE3!
// ============================================================================
__aicore__ inline void RunTinyFirstHopF32_16_32_4(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    const auto rows = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const auto columns = reinterpret_cast<const __gm__ int64_t *>(col);
    const auto seeds = reinterpret_cast<const __gm__ int64_t *>(seed);
    const auto random = reinterpret_cast<const __gm__ uint32_t *>(rand);

    if (__builtin_expect(((reinterpret_cast<uint64_t>(rows) | reinterpret_cast<uint64_t>(columns)) & 31ULL) == 0ULL, 1)) {
        copy_gm_to_ubuf(UbPtr<void>(TINY_ROW_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rows)), 0, 1, 4u, 0, 0);
        copy_gm_to_ubuf(UbPtr<void>(TINY_COL_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(columns)), 0, 1, 8u, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(TINY_ROW_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(rows)), 0, 1, 128u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(TINY_COL_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(columns)), 0, 1, 256u, 0, 0, 0, 0);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ int64_t *trace = UbPtr<int64_t>(TINY_TRACE_OFF);
    const int64_t v0 = seeds[0], v1 = seeds[1], v2 = seeds[2], v3 = seeds[3];
    const uint32_t r0 = random[0], r1 = random[1], r2 = random[2], r3 = random[3];
    trace[0] = v0; trace[2] = v1; trace[4] = v2; trace[6] = v3;

    __ubuf__ int64_t *rpUb = UbPtr<int64_t>(TINY_ROW_OFF);
    const __ubuf__ int64_t *clUb = UbPtr<int64_t>(TINY_COL_OFF);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t ok0 = static_cast<uint32_t>(static_cast<uint64_t>(v0) < 16ULL);
    const uint32_t ok1 = static_cast<uint32_t>(static_cast<uint64_t>(v1) < 16ULL);
    const uint32_t ok2 = static_cast<uint32_t>(static_cast<uint64_t>(v2) < 16ULL);
    const uint32_t ok3 = static_cast<uint32_t>(static_cast<uint64_t>(v3) < 16ULL);
    const uint32_t u0 = ok0 ? static_cast<uint32_t>(v0) : 0u;
    const uint32_t u1 = ok1 ? static_cast<uint32_t>(v1) : 0u;
    const uint32_t u2 = ok2 ? static_cast<uint32_t>(v2) : 0u;
    const uint32_t u3 = ok3 ? static_cast<uint32_t>(v3) : 0u;
    if (__builtin_expect((u0 == 15u) | (u1 == 15u) | (u2 == 15u) | (u3 == 15u), 0)) {
        rpUb[16] = rows[16];
    }
    const int64_t st0 = rpUb[u0]; int64_t en0 = rpUb[u0 + 1u];
    const int64_t st1 = rpUb[u1]; int64_t en1 = rpUb[u1 + 1u];
    const int64_t st2 = rpUb[u2]; int64_t en2 = rpUb[u2 + 1u];
    const int64_t st3 = rpUb[u3]; int64_t en3 = rpUb[u3 + 1u];
    if (en0 > 32) en0 = 32;
    if (en1 > 32) en1 = 32;
    if (en2 > 32) en2 = 32;
    if (en3 > 32) en3 = 32;
    const bool a0 = (ok0 != 0u) && (static_cast<uint64_t>(st0) < 32ULL) && (en0 > st0);
    const bool a1 = (ok1 != 0u) && (static_cast<uint64_t>(st1) < 32ULL) && (en1 > st1);
    const bool a2 = (ok2 != 0u) && (static_cast<uint64_t>(st2) < 32ULL) && (en2 > st2);
    const bool a3 = (ok3 != 0u) && (static_cast<uint64_t>(st3) < 32ULL) && (en3 > st3);
    trace[1] = a0 ? clUb[static_cast<uint32_t>(st0) + FastIdxU32V15(r0, static_cast<uint32_t>(en0 - st0), true)] : v0;
    trace[3] = a1 ? clUb[static_cast<uint32_t>(st1) + FastIdxU32V15(r1, static_cast<uint32_t>(en1 - st1), true)] : v1;
    trace[5] = a2 ? clUb[static_cast<uint32_t>(st2) + FastIdxU32V15(r2, static_cast<uint32_t>(en2 - st2), true)] : v2;
    trace[7] = a3 ? clUb[static_cast<uint32_t>(st3) + FastIdxU32V15(r3, static_cast<uint32_t>(en3 - st3), true)] : v3;

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    if (__builtin_expect((reinterpret_cast<uint64_t>(out) & 31ULL) == 0ULL, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(out), UbPtr<void>(TINY_TRACE_OFF), 0, 1, 2u, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t *>(out), UbPtr<uint32_t>(TINY_TRACE_OFF), 0, 1, 64u, 0, 0, 0, 0);
    }
}

// ============================================================================
// MODE 13 (TC1 FP32 N=16, E=32, B=4, L=8, blk=4):
//   Plain copy_gm_to_ubuf (128B rows[0..15] + 256B col + 32B rand) -> ZERO input align_b32!
// ============================================================================
__aicore__ inline void RunTinyShortTraceF32_16_32_4_8(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    const uint32_t w = static_cast<uint32_t>(GetBlockIdx());
    const auto rows = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const auto columns = reinterpret_cast<const __gm__ int64_t *>(col);
    const auto seeds = reinterpret_cast<const __gm__ int64_t *>(seed);
    const auto random = reinterpret_cast<const __gm__ float *>(rand) + (w << 3u);

    if (__builtin_expect(((reinterpret_cast<uint64_t>(rows) | reinterpret_cast<uint64_t>(columns) |
                           reinterpret_cast<uint64_t>(random)) & 31ULL) == 0ULL, 1)) {
        copy_gm_to_ubuf(UbPtr<void>(TINY_ROW_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(rows)), 0, 1, 4u, 0, 0);
        copy_gm_to_ubuf(UbPtr<void>(TINY_COL_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(columns)), 0, 1, 8u, 0, 0);
        copy_gm_to_ubuf(UbPtr<void>(TINY_RAND_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(random)), 0, 1, 1u, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(TINY_ROW_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(rows)), 0, 1, 128u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(TINY_COL_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(columns)), 0, 1, 256u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(UbPtr<uint32_t>(TINY_RAND_OFF),
            const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(random)), 0, 1, 32u, 0, 0, 0, 0);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ int64_t *trace = UbPtr<int64_t>(TINY_TRACE_OFF);
    int64_t v = seeds[w];
    trace[0] = v;

    const __ubuf__ int64_t *rpUb = UbPtr<int64_t>(TINY_ROW_OFF);
    const __ubuf__ int64_t *clUb = UbPtr<int64_t>(TINY_COL_OFF);
    const __ubuf__ uint32_t *rdUb = UbPtr<uint32_t>(TINY_RAND_OFF);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    uint32_t step = 0u;
    #pragma clang loop unroll(disable)
    for (; step < 8u; ++step) {
        if (static_cast<uint64_t>(v) >= 16ULL) break;
        const uint32_t u = static_cast<uint32_t>(v);
        const int64_t st = rpUb[u];
        int64_t en = LoadTinyRpEnd16(rpUb, rows, u);
        if (en > 32) en = 32;
        if (static_cast<uint64_t>(st) >= 32ULL || en <= st) break;
        v = clUb[static_cast<uint32_t>(st) + FastIdxU32V15(rdUb[step], static_cast<uint32_t>(en - st), true)];
        trace[step + 1u] = v;
    }
    for (uint32_t k = step + 1u; k <= 8u; ++k) trace[k] = v;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ uint32_t *>(reinterpret_cast<__gm__ int64_t *>(out) + w * 9u),
        UbPtr<uint32_t>(TINY_TRACE_OFF), 0, 1, 72u, 0, 0, 0, 0);
}
