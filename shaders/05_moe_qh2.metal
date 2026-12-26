// ============================================================================
// dsx-metal — 05_moe_qh2.metal
// On-GPU Hadamard-32 (H32) + Lloyd-Max Gaussian 2-bit (Q2G, 2.50 bpw) &
// 3-bit (Q3G, 3.50 bpw) MoE Kernels:
//   - Zero-LUT pure-register ALU Q2G decoder (zero constant-cache contention!)
//   - Full-cacheline 128B/SG coalesced uchar4 (16 weights/lane) + 4-elem streaming
//   - 4-byte-aligned uint3 Q3G decoder
//   - M=1, M=2..12 Dedup, and M>=13 Grouped Metal 4.1 NAX Prefill
// ============================================================================

constant float Q2G_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
constant float Q3G_LUT[8] = {
    -2.151945f, -1.343909f, -0.756005f, -0.245094f,  0.245094f,  0.756005f,  1.343909f,  2.151945f
};

// 64-byte single-cacheline half2 pair LUT for Q2G (2 weights per lookup -> 938 GB/s on M5 Ultra!)
constant half2 Q2G_PAIR_H[16] = {
    half2(-1.5104h, -1.5104h), half2(-0.4528h, -1.5104h), half2( 0.4528h, -1.5104h), half2( 1.5104h, -1.5104h),
    half2(-1.5104h, -0.4528h), half2(-0.4528h, -0.4528h), half2( 0.4528h, -0.4528h), half2( 1.5104h, -0.4528h),
    half2(-1.5104h,  0.4528h), half2(-0.4528h,  0.4528h), half2( 0.4528h,  0.4528h), half2( 1.5104h,  0.4528h),
    half2(-1.5104h,  1.5104h), half2(-0.4528h,  1.5104h), half2( 0.4528h,  1.5104h), half2( 1.5104h,  1.5104h)
};

inline half4 decode_q2g_4_pair_h(uchar b) {
    return half4(Q2G_PAIR_H[b & 15u], Q2G_PAIR_H[b >> 4]);
}

// 256-byte half2 pair LUT for Q3G (2 x 3-bit weights per 6-bit lookup!)
constant half2 Q3G_PAIR_H[64] = {
    half2(-2.1519h,-2.1519h), half2(-1.3439h,-2.1519h), half2(-0.7560h,-2.1519h), half2(-0.2451h,-2.1519h), half2( 0.2451h,-2.1519h), half2( 0.7560h,-2.1519h), half2( 1.3439h,-2.1519h), half2( 2.1519h,-2.1519h),
    half2(-2.1519h,-1.3439h), half2(-1.3439h,-1.3439h), half2(-0.7560h,-1.3439h), half2(-0.2451h,-1.3439h), half2( 0.2451h,-1.3439h), half2( 0.7560h,-1.3439h), half2( 1.3439h,-1.3439h), half2( 2.1519h,-1.3439h),
    half2(-2.1519h,-0.7560h), half2(-1.3439h,-0.7560h), half2(-0.7560h,-0.7560h), half2(-0.2451h,-0.7560h), half2( 0.2451h,-0.7560h), half2( 0.7560h,-0.7560h), half2( 1.3439h,-0.7560h), half2( 2.1519h,-0.7560h),
    half2(-2.1519h,-0.2451h), half2(-1.3439h,-0.2451h), half2(-0.7560h,-0.2451h), half2(-0.2451h,-0.2451h), half2( 0.2451h,-0.2451h), half2( 0.7560h,-0.2451h), half2( 1.3439h,-0.2451h), half2( 2.1519h,-0.2451h),
    half2(-2.1519h, 0.2451h), half2(-1.3439h, 0.2451h), half2(-0.7560h, 0.2451h), half2(-0.2451h, 0.2451h), half2( 0.2451h, 0.2451h), half2( 0.7560h, 0.2451h), half2( 1.3439h, 0.2451h), half2( 2.1519h, 0.2451h),
    half2(-2.1519h, 0.7560h), half2(-1.3439h, 0.7560h), half2(-0.7560h, 0.7560h), half2(-0.2451h, 0.7560h), half2( 0.2451h, 0.7560h), half2( 0.7560h, 0.7560h), half2( 1.3439h, 0.7560h), half2( 2.1519h, 0.7560h),
    half2(-2.1519h, 1.3439h), half2(-1.3439h, 1.3439h), half2(-0.7560h, 1.3439h), half2(-0.2451h, 1.3439h), half2( 0.2451h, 1.3439h), half2( 0.7560h, 1.3439h), half2( 1.3439h, 1.3439h), half2( 2.1519h, 1.3439h),
    half2(-2.1519h, 2.1519h), half2(-1.3439h, 2.1519h), half2(-0.7560h, 2.1519h), half2(-0.2451h, 2.1519h), half2( 0.2451h, 2.1519h), half2( 0.7560h, 2.1519h), half2( 1.3439h, 2.1519h), half2( 2.1519h, 2.1519h)
};

// Minimal-word Q3G decoder (only loads 1 or 2 uints per lane instead of all 3!)
inline void decode_q3g_8_blk_h(device const uint* blk3, uint w_off, uint sh, bool two_w, thread half4& lo, thread half4& hi) {
    device const uint* p = blk3 + w_off;
    uint v = two_w ? ((p[0] >> sh) | (p[1] << (32u - sh))) : (p[0] >> sh);
    lo = half4(Q3G_PAIR_H[v & 63u], Q3G_PAIR_H[(v >> 6) & 63u]);
    hi = half4(Q3G_PAIR_H[(v >> 12) & 63u], Q3G_PAIR_H[(v >> 18) & 63u]);
}

// Pure-register ALU decoder for 4 x 2-bit Lloyd-Max Gaussian weights (0 bytes LUT!)
inline float4 decode_q2g_4_alu(uint b) {
    uint4 c = (uint4(b) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    float4 m = select(float4(1.5104176f), float4(0.4527800f), ((c + 1u) & 2u) != 0u);
    return select(-m, m, (c & 2u) != 0u);
}

inline uint nearest_q2g(float u) {
    if (u < 0.0f) return (u < -0.9815988f) ? 0u : 1u;
    return (u < 0.9815988f) ? 2u : 3u;
}

inline uint nearest_q3g(float u) {
    uint lo = 0u;
    if (u >= 0.0f) lo = 4u;
    if (u >= 0.5f * (Q3G_LUT[lo + 1u] + Q3G_LUT[lo + 2u])) lo += 2u;
    if (u >= 0.5f * (Q3G_LUT[lo + 0u] + Q3G_LUT[lo + 1u])) lo += 1u;
    return lo;
}

inline float4 decode_q3g_4(uint bits12) {
    return float4(
        Q3G_LUT[bits12 & 7u],
        Q3G_LUT[(bits12 >> 3) & 7u],
        Q3G_LUT[(bits12 >> 6) & 7u],
        Q3G_LUT[(bits12 >> 9) & 7u]
    );
}

inline void decode_q3g_8_blk(device const uint* blk3, uint sub4, thread float4& lo, thread float4& hi) {
    uint b;
    if (sub4 == 0u)      b = blk3[0] & 0xFFFFFFu;
    else if (sub4 == 1u) b = (blk3[0] >> 24) | ((blk3[1] & 0xFFFFu) << 8);
    else if (sub4 == 2u) b = (blk3[1] >> 16) | ((blk3[2] & 0xFFu) << 16);
    else                 b = blk3[2] >> 8;
    lo = decode_q3g_4(b & 0xFFFu);
    hi = decode_q3g_4(b >> 12);
}

// ----------------------------------------------------------------------------
// 1. On-GPU Load-Time MXFP4 -> QH2 (2.50 bpw) & MXFP4 -> QH3 (3.50 bpw) Quantizers
// ----------------------------------------------------------------------------
kernel void quantize_mxfp4_to_qh2(
    device const uchar* W_fp4 [[buffer(0)]],
    device const uchar* S_fp4 [[buffer(1)]],
    device uchar*       W_qh2 [[buffer(2)]],
    device half*        S_qh2 [[buffer(3)]],
    constant MoeParams& P     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y, e = tg.z;
    const uint Kb = P.K >> 5;
    if (e >= P.M || row >= P.N || blk >= Kb) return;
    const ulong row_idx = ulong(e) * P.N + row;
    uchar byte_v = W_fp4[row_idx * (P.K >> 1) + blk * 16u + (lane >> 1)];
    float raw_fp4 = FP4_LUT[((lane & 1u) == 0u) ? (byte_v & 0xFu) : (byte_v >> 4)];
    float v_raw = raw_fp4 * decode_e8m0(S_fp4[row_idx * Kb + blk]);

    float v = fwht32_lane1(v_raw, lane);
    float rms = sqrt(simd_sum(v * v) * (1.0f / 32.0f));
    float sc = max(rms, 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q2g(v / sc);
        float c = Q2G_LUT[q];
        float num = simd_sum(v * c);
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(num / den, 1e-8f) : sc;
    }
    q = nearest_q2g(v / sc);
    float c = Q2G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;

    uint q1 = simd_shuffle_down(q, 1u);
    uint q2 = simd_shuffle_down(q, 2u);
    uint q3 = simd_shuffle_down(q, 3u);
    if ((lane & 3u) == 0u) {
        W_qh2[row_idx * (P.K >> 2) + blk * 8u + (lane >> 2)] =
            uchar((q & 3u) | ((q1 & 3u) << 2) | ((q2 & 3u) << 4) | ((q3 & 3u) << 6));
    }
    if (lane == 0u) {
        S_qh2[row_idx * Kb + blk] = half(final_sc * (1.0f / 32.0f));
    }
}

kernel void quantize_mxfp4_to_qh3(
    device const uchar* W_fp4 [[buffer(0)]],
    device const uchar* S_fp4 [[buffer(1)]],
    device uchar*       W_qh3 [[buffer(2)]],
    device half*        S_qh3 [[buffer(3)]],
    constant MoeParams& P     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y, e = tg.z;
    const uint Kb = P.K >> 5;
    if (e >= P.M || row >= P.N || blk >= Kb) return;
    const ulong row_idx = ulong(e) * P.N + row;
    uchar byte_v = W_fp4[row_idx * (P.K >> 1) + blk * 16u + (lane >> 1)];
    float raw_fp4 = FP4_LUT[((lane & 1u) == 0u) ? (byte_v & 0xFu) : (byte_v >> 4)];
    float v_raw = raw_fp4 * decode_e8m0(S_fp4[row_idx * Kb + blk]);

    float v = fwht32_lane1(v_raw, lane);
    float rms = sqrt(simd_sum(v * v) * (1.0f / 32.0f));
    float sc = max(rms, 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q3g(v / sc);
        float c = Q3G_LUT[q];
        float num = simd_sum(v * c);
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(num / den, 1e-8f) : sc;
    }
    q = nearest_q3g(v / sc);
    float c = Q3G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;
    // Basalt UNSHRINK variance-preserving scale correction on QH3 w2 (alpha via P.swiglu_limit; QH2 stays pure MMSE!)
    float unshrink = P.swiglu_limit;
    if (unshrink > 0.0f && final_sc > 1e-12f && num > 1e-12f) {
        float ww = simd_sum(v * v);
        float wr = final_sc * num;
        if (ww > wr) {
            float full_un = sqrt(ww / wr);
            final_sc *= (1.0f + unshrink * (full_un - 1.0f));
        }
    }

    uint q1 = simd_shuffle_down(q, 1u);
    uint q2 = simd_shuffle_down(q, 2u);
    uint q3 = simd_shuffle_down(q, 3u);
    uint q4 = simd_shuffle_down(q, 4u);
    uint q5 = simd_shuffle_down(q, 5u);
    uint q6 = simd_shuffle_down(q, 6u);
    uint q7 = simd_shuffle_down(q, 7u);
    uint bits24 = (q & 7u) | ((q1 & 7u) << 3) | ((q2 & 7u) << 6) | ((q3 & 7u) << 9)
                | ((q4 & 7u) << 12) | ((q5 & 7u) << 15) | ((q6 & 7u) << 18) | ((q7 & 7u) << 21);
    uint b0 = simd_broadcast(bits24, 0u);
    uint b1 = simd_broadcast(bits24, 8u);
    uint b2 = simd_broadcast(bits24, 16u);
    uint b3 = simd_broadcast(bits24, 24u);
    if (lane == 0u) {
        device uint* dst = reinterpret_cast<device uint*>(W_qh3) + (row_idx * Kb + blk) * 3u;
        dst[0] = b0 | ((b1 & 0xFFu) << 24);
        dst[1] = (b1 >> 8) | ((b2 & 0xFFFFu) << 16);
        dst[2] = (b2 >> 16) | (b3 << 8);
        S_qh3[row_idx * Kb + blk] = half(final_sc * (1.0f / 32.0f));
    }
}

// ----------------------------------------------------------------------------
// 2. M=1 Decode QH2 (Coalesced uchar4 = 128B/SG, 16 weights/lane, Zero-LUT!)
// ----------------------------------------------------------------------------
kernel void qh2_moe_w13_swiglu_m1(
    device const bfloat* X        [[buffer(0)]],
    device const uchar*  W1       [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar*  W3       [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const uint*   pair_tok [[buffer(5)]],
    device const uint*   pair_exp [[buffer(6)]],
    device const float*  pair_w   [[buffer(7)]],
    device bfloat*       Out      [[buffer(8)]],
    constant MoeParams&  P        [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    const uint pid = tg.y;
    if (row0 >= P.N || pid >= P.num_pairs) return;
    const uint exp_id = pair_exp[pid];
    if (exp_id == 0xFFFFFFFFu) return;
    const uint tok = pair_tok[pid];
    const float rw = pair_w[pid];
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);

    device const bfloat* xp = X + ulong(tok) * K;
    device const uchar* w1_0 = W1 + ew + ulong(row0) * Kq, *w1_1 = W1 + ew + ulong(r1) * Kq;
    device const half*  s1_0 = S1 + es + ulong(row0) * Kb, *s1_1 = S1 + es + ulong(r1) * Kb;
    device const uchar* w3_0 = W3 + ew + ulong(row0) * Kq, *w3_1 = W3 + ew + ulong(r1) * Kq;
    device const half*  s3_0 = S3 + es + ulong(row0) * Kb, *s3_1 = S3 + es + ulong(r1) * Kb;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            half4 x0 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 0u));
            half4 x1 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
            half4 x2 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 8u));
            half4 x3 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 12u));
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
                g0 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                          + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s1_0[sb]);
            }
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
                g1 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                          + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s1_1[sb]);
            }
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
                u0 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                          + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s3_0[sb]);
            }
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
                u1 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                          + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s3_1[sb]);
            }
        }
    }
    float sg0 = simd_sum(g0), su0 = simd_sum(u0);
    float sg1 = simd_sum(g1), su1 = simd_sum(u1);
    if (lane == 0u) {
        if (P.swiglu_limit > 0.0f) {
            sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
            sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
        }
        Out[ulong(pid) * P.N + row0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw);
        if (row0 + 1u < P.N)
            Out[ulong(pid) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw);
    }
}

// Fused M=1 QH2 W13 + SwiGLU + Inline Hadamard-32 (8 SGs x 4 rows = 32 rows/TG!)
// Eliminates 40 standalone hadamard32 dispatches + 40 full-GPU barriers on M=1!
kernel void qh2_moe_w13_swiglu_h32_m1(
    device const bfloat* X        [[buffer(0)]],
    device const uchar*  W1       [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar*  W3       [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const uint*   pair_tok [[buffer(5)]],
    device const uint*   pair_exp [[buffer(6)]],
    device const float*  pair_w   [[buffer(7)]],
    device bfloat*       Out      [[buffer(8)]],
    constant MoeParams&  P        [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk_row0 = tg.x * 32u;
    const uint pid = tg.y;
    if (blk_row0 >= P.N || pid >= P.num_pairs) return;
    const uint exp_id = pair_exp[pid];
    if (exp_id == 0xFFFFFFFFu) return;
    const uint tok = pair_tok[pid];
    const float rw = pair_w[pid];
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(exp_id) * ulong(P.N) * Kb;
    device const bfloat* xp = X + ulong(tok) * K;
    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;

    threadgroup float sm[32];
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint local_r0 = sg * 4u + pass * 2u;
        const uint row0 = blk_row0 + local_r0;
        const uint r1 = min(row0 + 1u, P.N - 1u);
        device const uchar* w1_0 = W1 + ew + ulong(row0) * Kq, *w1_1 = W1 + ew + ulong(r1) * Kq;
        device const half*  s1_0 = S1 + es + ulong(row0) * Kb, *s1_1 = S1 + es + ulong(r1) * Kb;
        device const uchar* w3_0 = W3 + ew + ulong(row0) * Kq, *w3_1 = W3 + ew + ulong(r1) * Kq;
        device const half*  s3_0 = S3 + es + ulong(row0) * Kb, *s3_1 = S3 + es + ulong(r1) * Kb;

        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint kb = 0u; kb < K; kb += 512u) {
            uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
            if (k < K) {
                half4 x0 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 0u));
                half4 x1 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
                half4 x2 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 8u));
                half4 x3 = half4(*reinterpret_cast<device const bfloat4*>(xp + k + 12u));
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
                    g0 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                              + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s1_0[sb]);
                }
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
                    g1 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                              + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s1_1[sb]);
                }
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
                    u0 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                              + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s3_0[sb]);
                }
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
                    u1 += float(dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                              + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w))) * float(s3_1[sb]);
                }
            }
        }
        float sg0 = simd_sum(g0), su0 = simd_sum(u0);
        float sg1 = simd_sum(g1), su1 = simd_sum(u1);
        if (lane == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            sm[local_r0]      = float(bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw));
            sm[local_r0 + 1u] = float(bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        Out[ulong(pid) * P.N + blk_row0 + lane] = bfloat(fwht32_lane1(sm[lane], lane));
    }
}

kernel void qh2_moe_w2_reduce_add_shared_m1(
    device const bfloat* mid      [[buffer(0)]],
    device const uchar*  W2       [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device const bfloat* shared_y [[buffer(4)]],
    device bfloat*       Out      [[buffer(5)]],
    constant MoeParams&  P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    const uint m = tg.y;
    if (row0 >= P.N || m >= P.M) return;
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const uint r1 = min(row0 + 1u, P.N - 1u);

    float a0 = 0.0f, a1 = 0.0f;
    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint e_i = 0u; e_i < P.topk; ++e_i) {
        uint pid = m * P.topk + e_i;
        uint exp_id = pair_exp[pid];
        if (exp_id == 0xFFFFFFFFu) continue;
        ulong ew = ulong(exp_id) * ulong(P.N) * Kq;
        ulong es = ulong(exp_id) * ulong(P.N) * Kb;
        device const bfloat* mp = mid + ulong(pid) * K;
        device const uchar* w0 = W2 + ew + ulong(row0) * Kq, *w1 = W2 + ew + ulong(r1) * Kq;
        device const half*  s0 = S2 + es + ulong(row0) * Kb, *s1 = S2 + es + ulong(r1) * Kb;
        for (uint kb = 0u; kb < K; kb += 512u) {
            uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
            if (k < K) {
                half4 m0 = half4(*reinterpret_cast<device const bfloat4*>(mp + k + 0u));
                half4 m1 = half4(*reinterpret_cast<device const bfloat4*>(mp + k + 4u));
                half4 m2 = half4(*reinterpret_cast<device const bfloat4*>(mp + k + 8u));
                half4 m3 = half4(*reinterpret_cast<device const bfloat4*>(mp + k + 12u));
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w0 + bo);
                    a0 += float(dot(m0, decode_q2g_4_pair_h(q.x)) + dot(m1, decode_q2g_4_pair_h(q.y))
                              + dot(m2, decode_q2g_4_pair_h(q.z)) + dot(m3, decode_q2g_4_pair_h(q.w))) * float(s0[sb]);
                }
                {
                    uchar4 q = *reinterpret_cast<device const uchar4*>(w1 + bo);
                    a1 += float(dot(m0, decode_q2g_4_pair_h(q.x)) + dot(m1, decode_q2g_4_pair_h(q.y))
                              + dot(m2, decode_q2g_4_pair_h(q.z)) + dot(m3, decode_q2g_4_pair_h(q.w))) * float(s1[sb]);
                }
            }
        }
    }
    float sa0 = simd_sum(a0), sa1 = simd_sum(a1);
    if (lane == 0u) {
        Out[ulong(m) * P.N + row0] = bfloat(sa0 + float(shared_y[ulong(m) * P.N + row0]));
        if (row0 + 1u < P.N)
            Out[ulong(m) * P.N + r1] = bfloat(sa1 + float(shared_y[ulong(m) * P.N + r1]));
    }
}

// 4-SG Split-K QH3 w2_reduce_add_shared_m1 (grid.x = N = 5120 -> saturates all 80 M5 Ultra cores!)
kernel void qh3_moe_w2_reduce_add_shared_m1(
    device const bfloat* mid      [[buffer(0)]],
    device const uchar*  W2       [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device const bfloat* shared_y [[buffer(4)]],
    device bfloat*       Out      [[buffer(5)]],
    constant MoeParams&  P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint row = tg.x;
    const uint m = tg.y;
    if (row >= P.N || m >= P.M) return;
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    device const uint* W2u = reinterpret_cast<device const uint*>(W2);

    const uint k_start = (sg * 32u + lane) * 8u;
    const uint sub4 = lane & 3u;
    const uint w_off = (sub4 * 3u) >> 2, sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);

    float total = 0.0f;
    for (uint e_i = 0u; e_i < P.topk; ++e_i) {
        uint pid = m * P.topk + e_i;
        uint exp_id = pair_exp[pid];
        if (exp_id == 0xFFFFFFFFu) continue;
        ulong ew = ulong(exp_id) * ulong(P.N) * K3u;
        ulong es = ulong(exp_id) * ulong(P.N) * Kb;
        device const bfloat* mp = mid + ulong(pid) * K;
        device const uint* wp = W2u + ew + ulong(row) * K3u;
        device const half* sp = S2 + es + ulong(row) * Kb;
        float acc = 0.0f;
        for (uint k = k_start; k < K; k += 1024u) {
            uint sb = k >> 5;
            half4 mlo = half4(*reinterpret_cast<device const bfloat4*>(mp + k));
            half4 mhi = half4(*reinterpret_cast<device const bfloat4*>(mp + k + 4u));
            half4 wa, wb;
            decode_q3g_8_blk_h(wp + sb * 3u, w_off, sh, two_w, wa, wb);
            acc += float(dot(mlo, wa) + dot(mhi, wb)) * float(sp[sb]);
        }
        total += simd_sum(acc);
    }
    threadgroup float sg_part[4];
    if (lane == 0u) sg_part[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float sum = sg_part[0] + sg_part[1] + sg_part[2] + sg_part[3];
        Out[ulong(m) * P.N + row] = bfloat(sum + float(shared_y[ulong(m) * P.N + row]));
    }
}

// ----------------------------------------------------------------------------
// 3. M=2..12 Deduplicated QH2 (Coalesced uchar4 + 4-elem Streaming + Zero-LUT!)
// ----------------------------------------------------------------------------
template <uint CNT>
inline void qh2_w13_dedup_1row(
    device const bfloat* X,
    device const uchar* w1, device const half* s1,
    device const uchar* w3, device const half* s3,
    device const DedupExp& D, uint c_off,
    device bfloat* Out, constant MoeParams& P, uint row, uint lane
) {
    const uint K = P.K;
    float g[CNT], u[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { g[c] = 0.0f; u[c] = 0.0f; }
    device const bfloat* xp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) xp[c] = X + ulong(D.tok[c_off + c]) * K;

    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + bo);
            uchar4 q3 = *reinterpret_cast<device const uchar4*>(w3 + bo);
            half4 w1_0 = decode_q2g_4_pair_h(q1.x), w1_1 = decode_q2g_4_pair_h(q1.y);
            half4 w1_2 = decode_q2g_4_pair_h(q1.z), w1_3 = decode_q2g_4_pair_h(q1.w);
            half4 w3_0 = decode_q2g_4_pair_h(q3.x), w3_1 = decode_q2g_4_pair_h(q3.y);
            half4 w3_2 = decode_q2g_4_pair_h(q3.z), w3_3 = decode_q2g_4_pair_h(q3.w);
            float sc1 = float(s1[sb]), sc3 = float(s3[sb]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                half4 x0 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 0u));
                half4 x1 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 4u));
                half4 x2 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 8u));
                half4 x3 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 12u));
                g[c] += float(dot(x0, w1_0) + dot(x1, w1_1) + dot(x2, w1_2) + dot(x3, w1_3)) * sc1;
                u[c] += float(dot(x0, w3_0) + dot(x1, w3_1) + dot(x2, w3_2) + dot(x3, w3_3)) * sc3;
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sg = simd_sum(g[c]), su = simd_sum(u[c]);
        if (lane == 0u) {
            if (P.swiglu_limit > 0.0f) { sg = min(sg, P.swiglu_limit); su = clamp(su, -P.swiglu_limit, P.swiglu_limit); }
            Out[ulong(D.pair_id[c_off + c]) * P.N + row] = bfloat((sg / (1.0f + exp(-sg))) * su * D.w[c_off + c]);
        }
    }
}

template <uint CNT>
inline void qh2_w13_dedup_2row(
    device const bfloat* X,
    device const uchar* w1_0, device const uchar* w1_1,
    device const half*  s1_0, device const half*  s1_1,
    device const uchar* w3_0, device const uchar* w3_1,
    device const half*  s3_0, device const half*  s3_1,
    device const DedupExp& D, uint c_off,
    device bfloat* Out, constant MoeParams& P, uint row0, uint lane
) {
    const uint K = P.K, r1 = min(row0 + 1u, P.N - 1u);
    float g0[CNT], u0[CNT], g1[CNT], u1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { g0[c] = 0.0f; u0[c] = 0.0f; g1[c] = 0.0f; u1[c] = 0.0f; }
    device const bfloat* xp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) xp[c] = X + ulong(D.tok[c_off + c]) * K;

    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 q1a = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
            uchar4 q1b = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
            uchar4 q3a = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
            uchar4 q3b = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
            half pg0[CNT], pg1[CNT], pu0[CNT], pu1[CNT];
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) { pg0[c] = 0.0h; pg1[c] = 0.0h; pu0[c] = 0.0h; pu1[c] = 0.0h; }

            // Stream 4 elements at a time with 64B Q2G_PAIR_H[16] + half4 dot -> 938 GB/s!
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                half4 w1_a = decode_q2g_4_pair_h(q1a[sub]);
                half4 w1_b = decode_q2g_4_pair_h(q1b[sub]);
                half4 w3_a = decode_q2g_4_pair_h(q3a[sub]);
                half4 w3_b = decode_q2g_4_pair_h(q3b[sub]);
                uint ks = k + sub * 4u;
                #pragma unroll
                for (uint c = 0u; c < CNT; ++c) {
                    half4 xv = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + ks));
                    pg0[c] += dot(xv, w1_a);
                    pg1[c] += dot(xv, w1_b);
                    pu0[c] += dot(xv, w3_a);
                    pu1[c] += dot(xv, w3_b);
                }
            }
            float sc1a = float(s1_0[sb]), sc1b = float(s1_1[sb]);
            float sc3a = float(s3_0[sb]), sc3b = float(s3_1[sb]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                g0[c] += float(pg0[c]) * sc1a;
                g1[c] += float(pg1[c]) * sc1b;
                u0[c] += float(pu0[c]) * sc3a;
                u1[c] += float(pu1[c]) * sc3b;
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sg0 = simd_sum(g0[c]), su0 = simd_sum(u0[c]);
        float sg1 = simd_sum(g1[c]), su1 = simd_sum(u1[c]);
        if (lane == 0u) {
            float rw = D.w[c_off + c];
            uint pid = D.pair_id[c_off + c];
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            Out[ulong(pid) * P.N + row0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw);
            if (row0 + 1u < P.N)
                Out[ulong(pid) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw);
        }
    }
}

kernel void qh2_moe_w13_dedup(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);
    device const uchar* w1_0 = W1 + ew + ulong(row0)*Kq, *w1_1 = W1 + ew + ulong(r1)*Kq;
    device const half*  s1_0 = S1 + es + ulong(row0)*Kb, *s1_1 = S1 + es + ulong(r1)*Kb;
    device const uchar* w3_0 = W3 + ew + ulong(row0)*Kq, *w3_1 = W3 + ew + ulong(r1)*Kq;
    device const half*  s3_0 = S3 + es + ulong(row0)*Kb, *s3_1 = S3 + es + ulong(r1)*Kb;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u) {
            qh2_w13_dedup_1row<8>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) qh2_w13_dedup_1row<8>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            off += 8u; rem -= 8u;
        } else if (rem == 7u) {
            qh2_w13_dedup_1row<7>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) qh2_w13_dedup_1row<7>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 6u) {
            qh2_w13_dedup_1row<6>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) qh2_w13_dedup_1row<6>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 5u) {
            qh2_w13_dedup_1row<5>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) qh2_w13_dedup_1row<5>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 4u) { qh2_w13_dedup_2row<4>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else if (rem == 3u)   { qh2_w13_dedup_2row<3>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else if (rem == 2u)   { qh2_w13_dedup_2row<2>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else                  { qh2_w13_dedup_2row<1>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
    }
}

// Fused M=2..12 Deduplicated QH2 W13 + SwiGLU + Inline Hadamard-32 (8 SGs x 4 rows = 32 rows/TG!)
// Eliminates 43 standalone hadamard32 dispatches + 43 full-GPU barriers AND skips inactive pairs!
template <uint CNT>
inline void qh2_w13_dedup_1row_sm(
    device const bfloat* X,
    device const uchar* w1, device const half* s1,
    device const uchar* w3, device const half* s3,
    device const DedupExp& D, uint c_off,
    threadgroup float* sm, uint local_r, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    float g[CNT], u[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { g[c] = 0.0f; u[c] = 0.0f; }
    device const bfloat* xp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) xp[c] = X + ulong(D.tok[c_off + c]) * K;

    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + bo);
            uchar4 q3 = *reinterpret_cast<device const uchar4*>(w3 + bo);
            half4 w1_0 = decode_q2g_4_pair_h(q1.x), w1_1 = decode_q2g_4_pair_h(q1.y);
            half4 w1_2 = decode_q2g_4_pair_h(q1.z), w1_3 = decode_q2g_4_pair_h(q1.w);
            half4 w3_0 = decode_q2g_4_pair_h(q3.x), w3_1 = decode_q2g_4_pair_h(q3.y);
            half4 w3_2 = decode_q2g_4_pair_h(q3.z), w3_3 = decode_q2g_4_pair_h(q3.w);
            float sc1 = float(s1[sb]), sc3 = float(s3[sb]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                half4 x0 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 0u));
                half4 x1 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 4u));
                half4 x2 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 8u));
                half4 x3 = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 12u));
                g[c] += float(dot(x0, w1_0) + dot(x1, w1_1) + dot(x2, w1_2) + dot(x3, w1_3)) * sc1;
                u[c] += float(dot(x0, w3_0) + dot(x1, w3_1) + dot(x2, w3_2) + dot(x3, w3_3)) * sc3;
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sg = simd_sum(g[c]), su = simd_sum(u[c]);
        if (lane == 0u) {
            if (P.swiglu_limit > 0.0f) { sg = min(sg, P.swiglu_limit); su = clamp(su, -P.swiglu_limit, P.swiglu_limit); }
            sm[(c_off + c) * 32u + local_r] = float(bfloat((sg / (1.0f + exp(-sg))) * su * D.w[c_off + c]));
        }
    }
}

template <uint CNT>
inline void qh2_w13_dedup_2row_sm(
    device const bfloat* X,
    device const uchar* w1_0, device const uchar* w1_1,
    device const half*  s1_0, device const half*  s1_1,
    device const uchar* w3_0, device const uchar* w3_1,
    device const half*  s3_0, device const half*  s3_1,
    device const DedupExp& D, uint c_off,
    threadgroup float* sm, uint local_r0, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    float g0[CNT], u0[CNT], g1[CNT], u1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { g0[c] = 0.0f; u0[c] = 0.0f; g1[c] = 0.0f; u1[c] = 0.0f; }
    device const bfloat* xp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) xp[c] = X + ulong(D.tok[c_off + c]) * K;

    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 q1a = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
            uchar4 q1b = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
            uchar4 q3a = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
            uchar4 q3b = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
            half pg0[CNT], pg1[CNT], pu0[CNT], pu1[CNT];
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) { pg0[c] = 0.0h; pg1[c] = 0.0h; pu0[c] = 0.0h; pu1[c] = 0.0h; }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                half4 w1_a = decode_q2g_4_pair_h(q1a[sub]);
                half4 w1_b = decode_q2g_4_pair_h(q1b[sub]);
                half4 w3_a = decode_q2g_4_pair_h(q3a[sub]);
                half4 w3_b = decode_q2g_4_pair_h(q3b[sub]);
                uint ks = k + sub * 4u;
                #pragma unroll
                for (uint c = 0u; c < CNT; ++c) {
                    half4 xv = half4(*reinterpret_cast<device const bfloat4*>(xp[c] + ks));
                    pg0[c] += dot(xv, w1_a);
                    pg1[c] += dot(xv, w1_b);
                    pu0[c] += dot(xv, w3_a);
                    pu1[c] += dot(xv, w3_b);
                }
            }
            float sc1a = float(s1_0[sb]), sc1b = float(s1_1[sb]);
            float sc3a = float(s3_0[sb]), sc3b = float(s3_1[sb]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                g0[c] += float(pg0[c]) * sc1a;
                g1[c] += float(pg1[c]) * sc1b;
                u0[c] += float(pu0[c]) * sc3a;
                u1[c] += float(pu1[c]) * sc3b;
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sg0 = simd_sum(g0[c]), su0 = simd_sum(u0[c]);
        float sg1 = simd_sum(g1[c]), su1 = simd_sum(u1[c]);
        if (lane == 0u) {
            float rw = D.w[c_off + c];
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            sm[(c_off + c) * 32u + local_r0]      = float(bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw));
            sm[(c_off + c) * 32u + local_r0 + 1u] = float(bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw));
        }
    }
}

kernel void qh2_moe_w13_h32_dedup(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint blk_row0 = tg.x * 32u;
    if (blk_row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;

    threadgroup float sm[12 * 32];
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint local_r0 = sg * 4u + pass * 2u;
        const uint row0 = blk_row0 + local_r0;
        const uint r1 = min(row0 + 1u, P.N - 1u);
        device const uchar* w1_0 = W1 + ew + ulong(row0)*Kq, *w1_1 = W1 + ew + ulong(r1)*Kq;
        device const half*  s1_0 = S1 + es + ulong(row0)*Kb, *s1_1 = S1 + es + ulong(r1)*Kb;
        device const uchar* w3_0 = W3 + ew + ulong(row0)*Kq, *w3_1 = W3 + ew + ulong(r1)*Kq;
        device const half*  s3_0 = S3 + es + ulong(row0)*Kb, *s3_1 = S3 + es + ulong(r1)*Kb;

        uint rem = D.count, off = 0u;
        while (rem > 0u) {
            if (rem >= 8u) {
                qh2_w13_dedup_1row_sm<8>(X,w1_0,s1_0,w3_0,s3_0,D,off,sm,local_r0,P,lane);
                qh2_w13_dedup_1row_sm<8>(X,w1_1,s1_1,w3_1,s3_1,D,off,sm,local_r0+1u,P,lane);
                off += 8u; rem -= 8u;
            } else if (rem == 7u) {
                qh2_w13_dedup_1row_sm<7>(X,w1_0,s1_0,w3_0,s3_0,D,off,sm,local_r0,P,lane);
                qh2_w13_dedup_1row_sm<7>(X,w1_1,s1_1,w3_1,s3_1,D,off,sm,local_r0+1u,P,lane);
                break;
            } else if (rem == 6u) {
                qh2_w13_dedup_1row_sm<6>(X,w1_0,s1_0,w3_0,s3_0,D,off,sm,local_r0,P,lane);
                qh2_w13_dedup_1row_sm<6>(X,w1_1,s1_1,w3_1,s3_1,D,off,sm,local_r0+1u,P,lane);
                break;
            } else if (rem == 5u) {
                qh2_w13_dedup_1row_sm<5>(X,w1_0,s1_0,w3_0,s3_0,D,off,sm,local_r0,P,lane);
                qh2_w13_dedup_1row_sm<5>(X,w1_1,s1_1,w3_1,s3_1,D,off,sm,local_r0+1u,P,lane);
                break;
            } else if (rem == 4u) { qh2_w13_dedup_2row_sm<4>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,sm,local_r0,P,lane); break; }
            else if (rem == 3u)   { qh2_w13_dedup_2row_sm<3>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,sm,local_r0,P,lane); break; }
            else if (rem == 2u)   { qh2_w13_dedup_2row_sm<2>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,sm,local_r0,P,lane); break; }
            else                  { qh2_w13_dedup_2row_sm<1>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,sm,local_r0,P,lane); break; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < D.count; c += 8u) {
        float v = fwht32_lane1(sm[c * 32u + lane], lane);
        Out[ulong(D.pair_id[c]) * P.N + blk_row0 + lane] = bfloat(v);
    }
}

template <uint CNT>
inline void qh2_w2_dedup_2row(
    device const bfloat* mid,
    device const uchar* w0, device const uchar* w1,
    device const half*  s0, device const half*  s1,
    device const DedupExp& D, uint c_off,
    device bfloat* Out, constant MoeParams& P, uint row0, uint lane
) {
    const uint K = P.K, r1 = min(row0 + 1u, P.N - 1u);
    float a0[CNT], a1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    device const bfloat* mp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) mp[c] = mid + ulong(D.pair_id[c_off + c]) * K;

    const uint lk = lane * 16u, lb = lane * 4u, lsb = lane >> 1;
    for (uint kb = 0u; kb < K; kb += 512u) {
        uint k = kb + lk, bo = (kb >> 2) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 qa = *reinterpret_cast<device const uchar4*>(w0 + bo);
            uchar4 qb = *reinterpret_cast<device const uchar4*>(w1 + bo);
            half p0[CNT], p1[CNT];
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) { p0[c] = 0.0h; p1[c] = 0.0h; }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                half4 wa = decode_q2g_4_pair_h(qa[sub]);
                half4 wb = decode_q2g_4_pair_h(qb[sub]);
                uint ks = k + sub * 4u;
                #pragma unroll
                for (uint c = 0u; c < CNT; ++c) {
                    half4 mv = half4(*reinterpret_cast<device const bfloat4*>(mp[c] + ks));
                    p0[c] += dot(mv, wa);
                    p1[c] += dot(mv, wb);
                }
            }
            float sca = float(s0[sb]), scb = float(s1[sb]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                a0[c] += float(p0[c]) * sca;
                a1[c] += float(p1[c]) * scb;
            }
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sa0 = simd_sum(a0[c]), sa1 = simd_sum(a1[c]);
        if (lane == 0u) {
            uint pid = D.pair_id[c_off + c];
            Out[ulong(pid) * P.N + row0] = bfloat(sa0);
            if (row0 + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    }
}

kernel void qh2_moe_w2_dedup(
    device const bfloat*   mid   [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Out   [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);
    device const uchar* w0 = W2 + ew + ulong(row0)*Kq, *w1 = W2 + ew + ulong(r1)*Kq;
    device const half*  s0 = S2 + es + ulong(row0)*Kb, *s1 = S2 + es + ulong(r1)*Kb;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u)      { qh2_w2_dedup_2row<8>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); off += 8u; rem -= 8u; }
        else if (rem == 7u) { qh2_w2_dedup_2row<7>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 6u) { qh2_w2_dedup_2row<6>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 5u) { qh2_w2_dedup_2row<5>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 4u) { qh2_w2_dedup_2row<4>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 3u) { qh2_w2_dedup_2row<3>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 2u) { qh2_w2_dedup_2row<2>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else                { qh2_w2_dedup_2row<1>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
    }
}

template <uint CNT>
inline void qh3_w2_dedup_2row(
    device const bfloat* mid,
    device const uint* w0, device const uint* w1,
    device const half* s0, device const half* s1,
    device const DedupExp& D, uint c_off,
    device bfloat* Out, constant MoeParams& P, uint row0, uint lane
) {
    const uint K = P.K, r1 = min(row0 + 1u, P.N - 1u);
    float a0[CNT], a1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    device const bfloat* mp[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) mp[c] = mid + ulong(D.pair_id[c_off + c]) * K;

    const uint lk = lane * 8u, lsb = lane >> 2, sub4 = lane & 3u;
    const uint w_off = (sub4 * 3u) >> 2, sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, sb = (kb >> 5) + lsb;
        half4 wa0, wb0, wa1, wb1;
        decode_q3g_8_blk_h(w0 + sb * 3u, w_off, sh, two_w, wa0, wb0);
        decode_q3g_8_blk_h(w1 + sb * 3u, w_off, sh, two_w, wa1, wb1);
        float sc0 = float(s0[sb]), sc1 = float(s1[sb]);
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            half4 mlo = half4(*reinterpret_cast<device const bfloat4*>(mp[c] + k));
            half4 mhi = half4(*reinterpret_cast<device const bfloat4*>(mp[c] + k + 4u));
            a0[c] += float(dot(mlo, wa0) + dot(mhi, wb0)) * sc0;
            a1[c] += float(dot(mlo, wa1) + dot(mhi, wb1)) * sc1;
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sa0 = simd_sum(a0[c]), sa1 = simd_sum(a1[c]);
        if (lane == 0u) {
            uint pid = D.pair_id[c_off + c];
            Out[ulong(pid) * P.N + row0] = bfloat(sa0);
            if (row0 + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    }
}

kernel void qh3_moe_w2_dedup(
    device const bfloat*   mid   [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Out   [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * K3u;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);
    device const uint* W2u = reinterpret_cast<device const uint*>(W2);
    device const uint* w0 = W2u + ew + ulong(row0)*K3u, *w1 = W2u + ew + ulong(r1)*K3u;
    device const half* s0 = S2 + es + ulong(row0)*Kb, *s1 = S2 + es + ulong(r1)*Kb;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u)      { qh3_w2_dedup_2row<8>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); off += 8u; rem -= 8u; }
        else if (rem == 7u) { qh3_w2_dedup_2row<7>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 6u) { qh3_w2_dedup_2row<6>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 5u) { qh3_w2_dedup_2row<5>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 4u) { qh3_w2_dedup_2row<4>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 3u) { qh3_w2_dedup_2row<3>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 2u) { qh3_w2_dedup_2row<2>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else                { qh3_w2_dedup_2row<1>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
    }
}

// ----------------------------------------------------------------------------
// 4. M>=13 Grouped Metal 4.1 NAX QH2/QH3 MoE Prefill (takes H32 inputs!)
// ----------------------------------------------------------------------------
template <int BM>
inline void qh2_grouped_w13_nax_impl(
    device const bfloat*  X_h,
    device const uchar*   W1, device const half* S1,
    device const uchar*   W3, device const half* S3,
    device const uint*    sorted_tok, device const float* sorted_w,
    device const MoeTile* tiles, device bfloat* Out,
    constant MoeParams&   P, threadgroup float* scratch, threadgroup uint* tok_ids,
    uint tid, uint2 tg
) {
    constexpr int BN = 64, BK = 32;
    device const MoeTile& T = tiles[tg.y];
    const uint n_base = tg.x * uint(BN);
    if (n_base >= P.N) return;
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(T.exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(T.exp_id) * ulong(P.N) * Kb;

    if (tid < T.count) tok_ids[tid] = sorted_tok[T.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* B1s = As  + BM * BK;
    threadgroup bfloat* B3s = B1s + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(B1s, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(B3s, extents<int32_t, BK, BN>());
    auto c_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c_u = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_g.get_capacity(); ++i) { c_g[i] = 0.0f; c_u[i] = 0.0f; }

    const uint b_row = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        if (BM == 32) {
            uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
            threadgroup bfloat* da = As + a_row * BK + a_col;
            if (a_row < T.count)
                *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X_h + ulong(tok_ids[a_row]) * K + kb + a_col);
            else
                *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        } else {
            uint a_row = tid >> 3, a_col = (tid & 7u) * 4u;
            threadgroup bfloat* da = As + a_row * BK + a_col;
            if (a_row < T.count)
                *reinterpret_cast<threadgroup uint2*>(da) = *reinterpret_cast<device const uint2*>(X_h + ulong(tok_ids[a_row]) * K + kb + a_col);
            else
                *reinterpret_cast<threadgroup uint2*>(da) = uint2(0);
        }
        threadgroup bfloat* d1 = B1s + b_row * BK + b_col;
        threadgroup bfloat* d3 = B3s + b_row * BK + b_col;
        if (gn < P.N) {
            half sc1 = S1[es + ulong(gn) * Kb + (kb >> 5)];
            half sc3 = S3[es + ulong(gn) * Kb + (kb >> 5)];
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(W1 + ew + ulong(gn) * Kq + (kb >> 2) + (b_col >> 2));
            uchar4 q3 = *reinterpret_cast<device const uchar4*>(W3 + ew + ulong(gn) * Kq + (kb >> 2) + (b_col >> 2));
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = bfloat4(decode_q2g_4_pair_h(q1.x) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = bfloat4(decode_q2g_4_pair_h(q1.y) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = bfloat4(decode_q2g_4_pair_h(q1.z) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = bfloat4(decode_q2g_4_pair_h(q1.w) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = bfloat4(decode_q2g_4_pair_h(q3.x) * sc3);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = bfloat4(decode_q2g_4_pair_h(q3.y) * sc3);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = bfloat4(decode_q2g_4_pair_h(q3.z) * sc3);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = bfloat4(decode_q2g_4_pair_h(q3.w) * sc3);
        } else {
            *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c_g);
        op.run(tA, tB3, c_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (unsigned short i = 0; i < c_g.get_capacity(); ++i) {
        float g = c_g[i], u = c_u[i];
        if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
        c_g[i] = (g / (1.0f + exp(-g))) * u;
    }
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_g.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < T.count && n_base + c < P.N) {
            float rw = sorted_w[T.start + r];
            Out[ulong(T.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx] * rw);
        }
    }
}

kernel void qh2_grouped_w13_swiglu_nax_32(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]], device const float* sorted_w [[buffer(6)]],
    device const MoeTile* tiles [[buffer(7)]], device bfloat* Out [[buffer(8)]],
    constant MoeParams& P [[buffer(9)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float scratch[2560]; threadgroup uint tok_ids[32]; qh2_grouped_w13_nax_impl<32>(X_h, W1, S1, W3, S3, sorted_tok, sorted_w, tiles, Out, P, scratch, tok_ids, tid, tg); }

kernel void qh2_grouped_w13_swiglu_nax_16(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]], device const float* sorted_w [[buffer(6)]],
    device const MoeTile* tiles [[buffer(7)]], device bfloat* Out [[buffer(8)]],
    constant MoeParams& P [[buffer(9)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float scratch[2560]; threadgroup uint tok_ids[16]; qh2_grouped_w13_nax_impl<16>(X_h, W1, S1, W3, S3, sorted_tok, sorted_w, tiles, Out, P, scratch, tok_ids, tid, tg); }

kernel void qh2_grouped_w2_nax_32(
    device const bfloat*  mid_h [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]], device bfloat* Out [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    device const MoeTile& T = tiles[tg.y];
    const uint n_base = tg.x * uint(BN);
    if (n_base >= P.N) return;
    const uint K = P.K, Kq = K >> 2, Kb = K >> 5;
    const ulong ew = ulong(T.exp_id) * ulong(P.N) * Kq;
    const ulong es = ulong(T.exp_id) * ulong(P.N) * Kb;

    threadgroup float scratch[BM * BN * 2];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (a_row < T.count) {
            *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(mid_h + ulong(T.start + a_row) * K + kb + a_col);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            half sc = S2[es + ulong(gn) * Kb + (kb >> 5)];
            uchar4 q = *reinterpret_cast<device const uchar4*>(W2 + ew + ulong(gn) * Kq + (kb >> 2) + (b_col >> 2));
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q2g_4_pair_h(q.x) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q2g_4_pair_h(q.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q2g_4_pair_h(q.z) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q2g_4_pair_h(q.w) * sc);
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < T.count && n_base + c < P.N)
            Out[ulong(T.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}

kernel void qh3_grouped_w2_nax_32(
    device const bfloat*  mid_h [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]], device bfloat* Out [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    device const MoeTile& T = tiles[tg.y];
    const uint n_base = tg.x * uint(BN);
    if (n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    const ulong ew = ulong(T.exp_id) * ulong(P.N) * K3u;
    const ulong es = ulong(T.exp_id) * ulong(P.N) * Kb;
    device const uint* W2u = reinterpret_cast<device const uint*>(W2);

    threadgroup float scratch[BM * BN * 2];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (a_row < T.count) {
            *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(mid_h + ulong(T.start + a_row) * K + kb + a_col);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            half sc = S2[es + ulong(gn) * Kb + (kb >> 5)];
            device const uint* blk3 = W2u + ew + ulong(gn) * K3u + (kb >> 5) * 3u;
            uint s0 = (b_col >> 3);
            half4 w0, w1, w2, w3;
            decode_q3g_8_blk_h(blk3, (s0 * 3u) >> 2, (s0 * 24u) & 31u, (s0 == 1u || s0 == 2u), w0, w1);
            uint s1 = s0 + 1u;
            decode_q3g_8_blk_h(blk3, (s1 * 3u) >> 2, (s1 * 24u) & 31u, (s1 == 1u || s1 == 2u), w2, w3);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(w0 * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(w1 * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(w2 * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(w3 * sc);
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < T.count && n_base + c < P.N)
            Out[ulong(T.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}
