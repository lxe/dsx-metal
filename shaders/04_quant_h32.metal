// ============================================================================
// dsx-metal — 04_quant_h32.metal
// On-GPU Hadamard-32 (H32) + Lloyd-Max Gaussian 4-bit (QH4, 4.50 bpw):
//   - 64-byte Q4G_LUT[16] (single L0 cacheline — zero constant-cache thrashing!)
//   - Half-streamed 4-elem/step QH4 decode GEMVs (< 56 regs -> 100% M5 occupancy!)
//   - Fused *_h32 RMSNorm/HC kernels (eliminates 120 GPU barriers/step!)
//   - Metal 4.1 NAX QH4 prefill GEMMs (64x128, 64x64, wo_a, shared_w13)
// ============================================================================

constant float Q4G_LUT[16] = {
    -2.732596f, -2.069017f, -1.618048f, -1.256231f, -0.942350f, -0.656758f, -0.388055f, -0.128397f,
     0.128397f,  0.388055f,  0.656758f,  0.942350f,  1.256231f,  1.618048f,  2.069017f,  2.732596f
};

inline float4 decode_q4g_4(uchar b0, uchar b1) {
    return float4(Q4G_LUT[b0 & 15u], Q4G_LUT[b0 >> 4], Q4G_LUT[b1 & 15u], Q4G_LUT[b1 >> 4]);
}

inline float fwht32_lane1(float v, uint lane) {
    #pragma unroll
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float p = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + p) : (p - v);
    }
    return v;
}

// 32-point Walsh-Hadamard across 8 consecutive lanes (4 elems/lane, zero smem!)
inline float4 fwht32_lane4(float4 v, uint lane) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    { float4 p = simd_shuffle_xor(v, 1u); v = ((lane & 1u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 2u); v = ((lane & 2u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 4u); v = ((lane & 4u) == 0u) ? (v + p) : (p - v); }
    return v;
}

inline uint nearest_q4g(float u) {
    uint lo = 0u;
    if (u >= 0.0f) lo = 8u;
    if (u >= 0.5f * (Q4G_LUT[lo + 3u] + Q4G_LUT[lo + 4u])) lo += 4u;
    if (u >= 0.5f * (Q4G_LUT[lo + 1u] + Q4G_LUT[lo + 2u])) lo += 2u;
    if (u >= 0.5f * (Q4G_LUT[lo + 0u] + Q4G_LUT[lo + 1u])) lo += 1u;
    return lo;
}

inline void quantize_block32_q4g(
    float v_raw, uint lane, float unshrink,
    device uchar* out_q16, device half* out_s
) {
    float v = fwht32_lane1(v_raw, lane);
    float rms = sqrt(simd_sum(v * v) * (1.0f / 32.0f));
    float sc = max(rms, 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q4g(v / sc);
        float c = Q4G_LUT[q];
        float num = simd_sum(v * c);
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(num / den, 1e-8f) : sc;
    }
    q = nearest_q4g(v / sc);
    float c = Q4G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;
    // Basalt UNSHRINK variance-preserving scale correction (configurable alpha via P.M float bits)
    if (unshrink > 0.0f && final_sc > 1e-12f && num > 1e-12f) {
        float ww = simd_sum(v * v);
        float wr = final_sc * num;
        if (ww > wr) {
            float full_un = sqrt(ww / wr);
            final_sc *= (1.0f + unshrink * (full_un - 1.0f));
        }
    }

    uint q_hi = simd_shuffle_down(q, 1u);
    if ((lane & 1u) == 0u) {
        out_q16[lane >> 1] = uchar((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0u) {
        *out_s = half(final_sc * (1.0f / 32.0f));
    }
}

// ----------------------------------------------------------------------------
// 1. On-GPU Load-Time Quantizers (FP8->QH4, BF16->QH4) + Standalone H32(X)
// ----------------------------------------------------------------------------
kernel void quantize_fp8_to_qh4(
    device const uchar* W_fp8 [[buffer(0)]],
    device const uchar* S_fp8 [[buffer(1)]],
    device uchar*       W_qh4 [[buffer(2)]],
    device half*        S_qh4 [[buffer(3)]],
    constant GemmParams& P    [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    float sc_fp8 = decode_e8m0(S_fp8[ulong(row >> 5) * Kb + blk]);
    float v = FP8_LUT_F[W_fp8[ulong(row) * P.K + blk * 32u + lane]] * sc_fp8;
    quantize_block32_q4g(
        v, lane, as_type<float>(P.M),
        W_qh4 + ulong(row) * (P.K >> 1) + blk * 16u,
        S_qh4 + ulong(row) * Kb + blk
    );
}

kernel void quantize_bf16_to_qh4(
    device const bfloat* W_bf16 [[buffer(0)]],
    device uchar*        W_qh4  [[buffer(1)]],
    device half*         S_qh4  [[buffer(2)]],
    constant GemmParams& P      [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    float v = float(W_bf16[ulong(row) * P.K + blk * 32u + lane]);
    quantize_block32_q4g(
        v, lane, as_type<float>(P.M),
        W_qh4 + ulong(row) * (P.K >> 1) + blk * 16u,
        S_qh4 + ulong(row) * Kb + blk
    );
}

kernel void hadamard32_bf16(
    device const bfloat* X   [[buffer(0)]],
    device bfloat*       Out [[buffer(1)]],
    constant GemmParams& P   [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, m = tg.y;
    if (m >= P.M || blk * 32u >= P.K) return;
    ulong idx = ulong(m) * P.K + blk * 32u + lane;
    float v = fwht32_lane1(float(X[idx]), lane);
    Out[idx] = bfloat(v);
}

// ----------------------------------------------------------------------------
// 1b. Fused RMSNorm / HC + H32 Kernels (eliminates 120 GPU barriers/step!)
// ----------------------------------------------------------------------------
kernel void rmsnorm_bf16_h32(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat*       Y_h [[buffer(2)]],
    constant NormParams& P   [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint m     [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const bfloat* xp = X + ulong(m) * P.D;
    device bfloat* yp = Y_h + ulong(m) * P.D;
    float sum_sq = 0.0f;
    for (uint d = tid * 4u; d < P.D; d += tg_sz * 4u) {
        float4 v = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        sum_sq += dot(v, v);
    }
    threadgroup float sb[8];
    float sgs = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) sb[tid >> 5] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint n_sg = tg_sz >> 5;
        float tot = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) tot += sb[i];
        sb[0] = rsqrt(tot / float(P.D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sb[0];
    uint lane = tid & 31u;
    for (uint d = tid * 4u; d < P.D; d += tg_sz * 4u) {
        float4 v = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(W + d));
        bfloat4 ob = bfloat4(w * (v * inv));
        *reinterpret_cast<device bfloat4*>(yp + d) = bfloat4(fwht32_lane4(float4(ob), lane));
    }
}

kernel void hc_pre_rmsnorm_h32(
    device const bfloat* H       [[buffer(0)]],
    device const float*  pre     [[buffer(1)]],
    device const bfloat* nw      [[buffer(2)]],
    device bfloat*       out_x   [[buffer(3)]],
    constant NormParams& P       [[buffer(4)]],
    device bfloat*       out_x_h [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    float p0 = pre[m*4u+0u], p1 = pre[m*4u+1u], p2 = pre[m*4u+2u], p3 = pre[m*4u+3u];
    ulong hb = ulong(m) * 4u * D;
    device const bfloat* h0 = H + hb + 0u * D;
    device const bfloat* h1 = H + hb + 1u * D;
    device const bfloat* h2 = H + hb + 2u * D;
    device const bfloat* h3 = H + hb + 3u * D;

    float4 cache[5];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 xv = p0 * float4(*reinterpret_cast<device const bfloat4*>(h0 + d))
                  + p1 * float4(*reinterpret_cast<device const bfloat4*>(h1 + d))
                  + p2 * float4(*reinterpret_cast<device const bfloat4*>(h2 + d))
                  + p3 * float4(*reinterpret_cast<device const bfloat4*>(h3 + d));
        cache[it] = xv;
        sum_sq += dot(xv, xv);
    }
    threadgroup float sb[8];
    float sgs = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) sb[tid >> 5] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sb[i];
        sb[0] = rsqrt(tot / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sb[0];
    uint lane = tid & 31u;
    device bfloat* xp  = out_x   + ulong(m) * D;
    device bfloat* xph = out_x_h + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(nw + d));
        bfloat4 ob = bfloat4(w * (cache[it] * inv));
        *reinterpret_cast<device bfloat4*>(xp + d) = ob;
        *reinterpret_cast<device bfloat4*>(xph + d) = bfloat4(fwht32_lane4(float4(ob), lane));
    }
}

kernel void hc_post_rms_pre_norm_h32(
    device const bfloat* sub_out    [[buffer(0)]],
    device const bfloat* residual   [[buffer(1)]],
    device const float*  post_mix   [[buffer(2)]],
    device const float*  comb_mix   [[buffer(3)]],
    device const float*  next_pre   [[buffer(4)]],
    device const bfloat* next_nw    [[buffer(5)]],
    device bfloat*       out_h      [[buffer(6)]],
    device float*        out_invrms [[buffer(7)]],
    device bfloat*       out_x      [[buffer(8)]],
    constant NormParams& P          [[buffer(9)]],
    device bfloat*       out_x_h    [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sp  = sub_out + ulong(m) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[2];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        uint d = (it * 640u + tid) * 4u;
        float4 s  = float4(*reinterpret_cast<device const bfloat4*>(sp + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[20], sh_x[20];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 20u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    uint lane = tid & 31u;
    device bfloat* xp  = out_x   + ulong(m) * D;
    device bfloat* xph = out_x_h + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        uint d = (it * 640u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        bfloat4 ob = bfloat4(nw * (x_cache[it] * inv_x));
        *reinterpret_cast<device bfloat4*>(xp + d) = ob;
        *reinterpret_cast<device bfloat4*>(xph + d) = bfloat4(fwht32_lane4(float4(ob), lane));
    }
}

kernel void moe_reduce_hc_post_rms_pre_norm_h32(
    device const bfloat* pair_out    [[buffer(0)]],
    device const bfloat* shared_y    [[buffer(1)]],
    device const bfloat* residual    [[buffer(2)]],
    device const float*  post_mix    [[buffer(3)]],
    device const float*  comb_mix    [[buffer(4)]],
    device const float*  next_pre    [[buffer(5)]],
    device const bfloat* next_nw     [[buffer(6)]],
    device bfloat*       out_h       [[buffer(7)]],
    device float*        out_invrms  [[buffer(8)]],
    device bfloat*       out_x       [[buffer(9)]],
    constant MoeHcFusedParams& P     [[buffer(10)]],
    device const uint*   pair_active [[buffer(11)]],
    device bfloat*       out_x_h     [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    uint active_mask = 0u;
    for (uint k = 0u; k < P.topk; ++k)
        if (pair_active[m * P.topk + k] != 0u) active_mask |= (1u << k);

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[2];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        uint d = (it * 640u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < P.topk; ++k)
            if ((active_mask & (1u << k)) != 0u)
                s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[20], sh_x[20];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 20u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    uint lane = tid & 31u;
    device bfloat* xp  = out_x   + ulong(m) * D;
    device bfloat* xph = out_x_h + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        uint d = (it * 640u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        bfloat4 ob = bfloat4(nw * (x_cache[it] * inv_x));
        *reinterpret_cast<device bfloat4*>(xp + d) = ob;
        *reinterpret_cast<device bfloat4*>(xph + d) = bfloat4(fwht32_lane4(float4(ob), lane));
    }
}

// ----------------------------------------------------------------------------
// 2. QH4 Decode GEMVs (M=1..12, 4 SGs/TG, 4-elem half-streamed, 64B Q4G_LUT!)
// ----------------------------------------------------------------------------
template <uint M_S, uint ROWS>
inline void qh4_gemv_impl(
    device const bfloat* X, device const uchar* W, device const half* S, device bfloat* Y,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * ROWS;
    if (row0 >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    float acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) acc[r][m] = 0.0f;

    device const uchar* wp[ROWS];
    device const half*  sp[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        uint rr = min(row0 + r, P.N - 1u);
        wp[r] = W + ulong(rr) * Kh;
        sp[r] = S + ulong(rr) * Kb;
    }

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 qv[ROWS];
            float  scv[ROWS];
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                qv[r]  = *reinterpret_cast<device const uchar4*>(wp[r] + bo);
                scv[r] = float(sp[r][sb]);
            }
            float4 xv[M_S];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xv[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                float4 wl = decode_q4g_4(qv[r].x, qv[r].y) * scv[r];
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xv[m], wl);
            }
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xv[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                float4 wh = decode_q4g_4(qv[r].z, qv[r].w) * scv[r];
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xv[m], wh);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (row0 + r >= P.N) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float s = simd_sum(acc[r][m]);
            if (lane == 0u) Y[ulong(m) * P.N + (row0 + r)] = bfloat(s);
        }
    }
}

#define DEF_QH4_GEMV(M, R) \
kernel void qh4_gemv_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { qh4_gemv_impl<M, R>(X, W, S, Y, P, lane, sg, tg); }

DEF_QH4_GEMV(1, 2)  DEF_QH4_GEMV(2, 2)  DEF_QH4_GEMV(3, 2)  DEF_QH4_GEMV(4, 2)  DEF_QH4_GEMV(5, 2)
DEF_QH4_GEMV(6, 1)  DEF_QH4_GEMV(7, 1)  DEF_QH4_GEMV(8, 1)  DEF_QH4_GEMV(9, 1)
DEF_QH4_GEMV(10, 1) DEF_QH4_GEMV(11, 1) DEF_QH4_GEMV(12, 1)
#undef DEF_QH4_GEMV

// Fused QH4 wq_b + Forward RoPE (4 SGs/TG x 2 rows/SG = 8 rows/TG, half-streamed!)
template <uint M_S>
inline void qh4_wq_b_rope_impl(
    device const bfloat* X, device const uchar* W, device const half* S,
    device const float* freqs, device bfloat* Y,
    constant WqbRopeParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * 2u;
    if (row0 >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    float a0[M_S], a1[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    device const uchar* w0 = W + ulong(row0) * Kh;
    device const uchar* w1 = W + ulong(min(row0 + 1u, P.N - 1u)) * Kh;
    device const half*  s0 = S + ulong(row0) * Kb;
    device const half*  s1 = S + ulong(min(row0 + 1u, P.N - 1u)) * Kb;

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        if (k < K) {
            uchar4 q0 = *reinterpret_cast<device const uchar4*>(w0 + bo);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + bo);
            float sc0 = float(s0[sb]), sc1 = float(s1[sb]);
            float4 xl[M_S];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            {
                float4 wl0 = decode_q4g_4(q0.x, q0.y) * sc0;
                float4 wl1 = decode_q4g_4(q1.x, q1.y) * sc1;
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) { a0[m] += dot(xl[m], wl0); a1[m] += dot(xl[m], wl1); }
            }
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
            {
                float4 wh0 = decode_q4g_4(q0.z, q0.w) * sc0;
                float4 wh1 = decode_q4g_4(q1.z, q1.w) * sc1;
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) { a0[m] += dot(xl[m], wh0); a1[m] += dot(xl[m], wh1); }
            }
        }
    }

    const uint d_in_head = row0 & 511u;
    const bool do_rope = (d_in_head >= 448u);
    const uint roff = d_in_head - 448u;
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float v0 = simd_sum(a0[m]), v1 = simd_sum(a1[m]);
        if (lane == 0u) {
            if (do_rope) {
                bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
                uint pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
                float c = freqs[ulong(pos) * 64u + roff];
                float s = freqs[ulong(pos) * 64u + roff + 1u];
                float b0 = float(bfloat(v0)), b1 = float(bfloat(v1));
                v0 = b0 * c - b1 * s;
                v1 = b0 * s + b1 * c;
            }
            ulong out_off = ulong(m) * P.N + row0;
            Y[out_off] = bfloat(v0); Y[out_off + 1u] = bfloat(v1);
        }
    }
}

#define DEF_QH4_WQB(M) \
kernel void qh4_wq_b_rope_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device const float* freqs [[buffer(3)]], \
    device bfloat*       Y [[buffer(4)]], constant WqbRopeParams& P [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]] \
) { qh4_wq_b_rope_impl<M>(X, W, S, freqs, Y, P, lane, sg, tg); }

DEF_QH4_WQB(1)  DEF_QH4_WQB(2)  DEF_QH4_WQB(3)  DEF_QH4_WQB(4)
DEF_QH4_WQB(5)  DEF_QH4_WQB(6)  DEF_QH4_WQB(7)  DEF_QH4_WQB(8)
DEF_QH4_WQB(9)  DEF_QH4_WQB(10) DEF_QH4_WQB(11) DEF_QH4_WQB(12)
#undef DEF_QH4_WQB

// Grouped QH4 wo_a [G=8, R=1024, D=4096] (half-streamed!)
template <uint M_S, uint ROWS>
inline void qh4_wo_a_impl(
    device const bfloat* O, device const uchar* W, device const half* S, device bfloat* Y,
    constant GroupParams& P, uint lane, uint sg, uint2 tg
) {
    const uint g = tg.y, r0 = (tg.x * 4u + sg) * ROWS;
    if (g >= P.G || r0 >= P.R) return;
    const uint D = P.D, Dh = D >> 1, Db = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    float acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) acc[r][m] = 0.0f;

    device const uchar* wp[ROWS];
    device const half*  sp[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        uint gr = g * P.R + min(r0 + r, P.R - 1u);
        wp[r] = W + ulong(gr) * Dh;
        sp[r] = S + ulong(gr) * Db;
    }

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < D; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        uchar4 qv[ROWS];
        float  scv[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            qv[r]  = *reinterpret_cast<device const uchar4*>(wp[r] + bo);
            scv[r] = float(sp[r][sb]);
        }
        float4 xl[M_S];
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w = decode_q4g_4(qv[r].x, qv[r].y) * scv[r];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
        }
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k + 4u));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w = decode_q4g_4(qv[r].z, qv[r].w) * scv[r];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (r0 + r >= P.R) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float s = simd_sum(acc[r][m]);
            if (lane == 0u) Y[ulong(m) * out_N + (g * P.R + r0 + r)] = bfloat(s);
        }
    }
}

#define DEF_QH4_WOA(M, R) \
kernel void qh4_wo_a_m##M( \
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GroupParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]] \
) { qh4_wo_a_impl<M, R>(O, W, S, Y, P, lane, sg, tg); }

DEF_QH4_WOA(1, 2)  DEF_QH4_WOA(2, 2)  DEF_QH4_WOA(3, 2)  DEF_QH4_WOA(4, 2)  DEF_QH4_WOA(5, 2)
DEF_QH4_WOA(6, 1)  DEF_QH4_WOA(7, 1)  DEF_QH4_WOA(8, 1)  DEF_QH4_WOA(9, 1)
DEF_QH4_WOA(10, 1) DEF_QH4_WOA(11, 1) DEF_QH4_WOA(12, 1)
#undef DEF_QH4_WOA

// Fused Grouped QH4 wo_a + Inline Hadamard-32 (8 SGs x 4 rows = 32 rows/TG, half4 ALU!)
// Eliminates 43 standalone hadamard32 dispatches + 43 full-GPU barriers per forward/draft!
template <uint M_S, uint PASS_ROWS>
inline void qh4_wo_a_h32_impl(
    device const bfloat* O, device const uchar* W, device const half* S, device bfloat* Y,
    constant GroupParams& P, threadgroup float* sm, uint lane, uint sg, uint2 tg
) {
    const uint g = tg.y, blk_r0 = tg.x * 32u;
    if (g >= P.G || blk_r0 >= P.R) return;
    const uint D = P.D, Dh = D >> 1, Db = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;
    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;

    constexpr uint N_PASS = 4u / PASS_ROWS;
    #pragma unroll
    for (uint pass = 0u; pass < N_PASS; ++pass) {
        const uint local_r0 = sg * 4u + pass * PASS_ROWS;
        const uint r0 = blk_r0 + local_r0;
        float acc[PASS_ROWS][M_S];
        #pragma unroll
        for (uint r = 0u; r < PASS_ROWS; ++r)
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) acc[r][m] = 0.0f;

        device const uchar* wp[PASS_ROWS];
        device const half*  sp[PASS_ROWS];
        #pragma unroll
        for (uint r = 0u; r < PASS_ROWS; ++r) {
            uint gr = g * P.R + min(r0 + r, P.R - 1u);
            wp[r] = W + ulong(gr) * Dh;
            sp[r] = S + ulong(gr) * Db;
        }
        for (uint kb = 0u; kb < D; kb += 256u) {
            uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
            uchar4 qv[PASS_ROWS];
            float  scv[PASS_ROWS];
            #pragma unroll
            for (uint r = 0u; r < PASS_ROWS; ++r) {
                qv[r]  = *reinterpret_cast<device const uchar4*>(wp[r] + bo);
                scv[r] = float(sp[r][sb]);
            }
            float4 xv[M_S];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xv[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k));
            #pragma unroll
            for (uint r = 0u; r < PASS_ROWS; ++r) {
                float4 wl = decode_q4g_4(qv[r].x, qv[r].y) * scv[r];
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xv[m], wl);
            }
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xv[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k + 4u));
            #pragma unroll
            for (uint r = 0u; r < PASS_ROWS; ++r) {
                float4 wh = decode_q4g_4(qv[r].z, qv[r].w) * scv[r];
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xv[m], wh);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < PASS_ROWS; ++r) {
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) {
                float s = simd_sum(acc[r][m]);
                if (lane == 0u) sm[m * 32u + local_r0 + r] = float(bfloat(s));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = sg; m < M_S; m += 8u) {
        float v = fwht32_lane1(sm[m * 32u + lane], lane);
        Y[ulong(m) * out_N + (g * P.R + blk_r0 + lane)] = bfloat(v);
    }
}

#define DEF_QH4_WOA_H32(M, PR) \
kernel void qh4_wo_a_h32_m##M( \
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GroupParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]] \
) { threadgroup float sm[(M) * 32]; qh4_wo_a_h32_impl<M, PR>(O, W, S, Y, P, sm, lane, sg, tg); }

DEF_QH4_WOA_H32(1, 2)  DEF_QH4_WOA_H32(2, 2)  DEF_QH4_WOA_H32(3, 2)  DEF_QH4_WOA_H32(4, 2)  DEF_QH4_WOA_H32(5, 2)
DEF_QH4_WOA_H32(6, 1)  DEF_QH4_WOA_H32(7, 1)  DEF_QH4_WOA_H32(8, 1)  DEF_QH4_WOA_H32(9, 1)
DEF_QH4_WOA_H32(10, 1) DEF_QH4_WOA_H32(11, 1) DEF_QH4_WOA_H32(12, 1)
#undef DEF_QH4_WOA_H32

// Fused QH4 Shared Expert W1 + W3 + Clamped SwiGLU (half-streamed!)
template <uint M_S, uint ROWS>
inline void qh4_shared_w13_impl(
    device const bfloat* X,
    device const uchar* W1, device const half* S1,
    device const uchar* W3, device const half* S3,
    device bfloat* Y, constant MoeParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * ROWS;
    if (row0 >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    float g_acc[ROWS][M_S], u_acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) { g_acc[r][m] = 0.0f; u_acc[r][m] = 0.0f; }

    device const uchar* w1p[ROWS]; device const half* s1p[ROWS];
    device const uchar* w3p[ROWS]; device const half* s3p[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        uint rr = min(row0 + r, P.N - 1u);
        w1p[r] = W1 + ulong(rr) * Kh; s1p[r] = S1 + ulong(rr) * Kb;
        w3p[r] = W3 + ulong(rr) * Kh; s3p[r] = S3 + ulong(rr) * Kb;
    }

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        uchar4 q1v[ROWS], q3v[ROWS];
        float s1v[ROWS], s3v[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            q1v[r] = *reinterpret_cast<device const uchar4*>(w1p[r] + bo);
            s1v[r] = float(s1p[r][sb]);
            q3v[r] = *reinterpret_cast<device const uchar4*>(w3p[r] + bo);
            s3v[r] = float(s3p[r][sb]);
        }
        float4 xl[M_S];
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w1 = decode_q4g_4(q1v[r].x, q1v[r].y) * s1v[r];
            float4 w3 = decode_q4g_4(q3v[r].x, q3v[r].y) * s3v[r];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) { g_acc[r][m] += dot(xl[m], w1); u_acc[r][m] += dot(xl[m], w3); }
        }
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w1 = decode_q4g_4(q1v[r].z, q1v[r].w) * s1v[r];
            float4 w3 = decode_q4g_4(q3v[r].z, q3v[r].w) * s3v[r];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) { g_acc[r][m] += dot(xl[m], w1); u_acc[r][m] += dot(xl[m], w3); }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (row0 + r >= P.N) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float g = simd_sum(g_acc[r][m]), u = simd_sum(u_acc[r][m]);
            if (lane == 0u) {
                if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
                Y[ulong(m) * P.N + (row0 + r)] = bfloat((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

#define DEF_QH4_SHW13(M, R) \
kernel void qh4_shared_w13_m##M( \
    device const bfloat* X [[buffer(0)]], \
    device const uchar* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]], \
    device const uchar* W3 [[buffer(3)]], device const half* S3 [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant MoeParams& P [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]] \
) { qh4_shared_w13_impl<M, R>(X, W1, S1, W3, S3, Y, P, lane, sg, tg); }

DEF_QH4_SHW13(1, 2)  DEF_QH4_SHW13(2, 2)  DEF_QH4_SHW13(3, 2)  DEF_QH4_SHW13(4, 2)
DEF_QH4_SHW13(5, 1)  DEF_QH4_SHW13(6, 1)  DEF_QH4_SHW13(7, 1)  DEF_QH4_SHW13(8, 1)
DEF_QH4_SHW13(9, 1)  DEF_QH4_SHW13(10, 1) DEF_QH4_SHW13(11, 1) DEF_QH4_SHW13(12, 1)
#undef DEF_QH4_SHW13

// ----------------------------------------------------------------------------
// 3. QH4 LM Head (3.56x smaller than BF16, 64B Q4G_LUT[16])
// ----------------------------------------------------------------------------
template <uint M_S>
inline void qh4_head_impl(
    device const bfloat* X, device const uchar* W, device const half* S, device float* Out,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    device const uchar* wp = W + ulong(row) * Kh;
    device const half*  sp = S + ulong(row) * Kb;
    float acc[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) acc[m] = 0.0f;

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        uchar4 q = *reinterpret_cast<device const uchar4*>(wp + bo);
        float sc = float(sp[sb]);
        float4 wl = decode_q4g_4(q.x, q.y) * sc;
        float4 wh = decode_q4g_4(q.z, q.w) * sc;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 xl = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 xh = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(xl, wl) + dot(xh, wh);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) Out[ulong(m) * P.N + row] = s;
    }
}

#define DEF_QH4_HEAD(M) \
kernel void qh4_head_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half* S [[buffer(2)]], device float* Out [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { qh4_head_impl<M>(X, W, S, Out, P, lane, sg, tg); }

DEF_QH4_HEAD(1)  DEF_QH4_HEAD(2)  DEF_QH4_HEAD(3)  DEF_QH4_HEAD(4)  DEF_QH4_HEAD(5)  DEF_QH4_HEAD(6)
DEF_QH4_HEAD(7)  DEF_QH4_HEAD(8)  DEF_QH4_HEAD(9)  DEF_QH4_HEAD(10) DEF_QH4_HEAD(11) DEF_QH4_HEAD(12)
#undef DEF_QH4_HEAD

kernel void qh4_head_m1_fast_argmax(
    device const bfloat*   X       [[buffer(0)]],
    device const uchar*    W       [[buffer(1)]],
    device const half*     S       [[buffer(2)]],
    device float*          tg_vals [[buffer(3)]],
    device uint*           tg_idxs [[buffer(4)]],
    constant GemmParams&   P       [[buffer(5)]],
    constant GumbelParams& GP      [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint r0 = tg * 8u + sg * 2u, r1 = r0 + 1u;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    if (r0 < P.N) {
        uint rr1 = min(r1, P.N - 1u);
        device const uchar* w0 = W + ulong(r0) * Kh, *w1 = W + ulong(rr1) * Kh;
        device const half*  s0 = S + ulong(r0) * Kb, *s1 = S + ulong(rr1) * Kb;
        const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
        for (uint kb = 0u; kb < K; kb += 256u) {
            uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
            float4 xl = float4(*reinterpret_cast<device const bfloat4*>(X + k));
            float4 xh = float4(*reinterpret_cast<device const bfloat4*>(X + k + 4u));
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w0 + bo);
                float sc = float(s0[sb]);
                a0 += (dot(xl, decode_q4g_4(q.x, q.y)) + dot(xh, decode_q4g_4(q.z, q.w))) * sc;
            }
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w1 + bo);
                float sc = float(s1[sb]);
                a1 += (dot(xl, decode_q4g_4(q.x, q.y)) + dot(xh, decode_q4g_4(q.z, q.w))) * sc;
            }
        }
    }
    float v0 = (r0 < P.N) ? simd_sum(a0) : -1e30f;
    float v1 = (r1 < P.N) ? simd_sum(a1) : -1e30f;
    threadgroup float sv[4]; threadgroup uint si[4];
    if (lane == 0u) {
        if (GP.inv_T > 0.0f) {
            uint rseed = lowbias32(GP.seed_lo ^ (GP.base_pos * 0x9E3779B9u) ^ GP.seed_hi);
            if (r0 < P.N) v0 = v0 * GP.inv_T + gumbel_noise_from_hash(rseed, r0);
            if (r1 < P.N) v1 = v1 * GP.inv_T + gumbel_noise_from_hash(rseed, r1);
        }
        if (v1 > v0) { sv[sg] = v1; si[sg] = r1; }
        else         { sv[sg] = v0; si[sg] = r0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint i = 1u; i < 4u; ++i)
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        tg_vals[tg] = bv; tg_idxs[tg] = bi;
    }
}

template <uint M_S>
inline void qh4_head_fast_argmax_multi_impl(
    device const bfloat* X, device const uchar* W, device const half* S,
    device float* tg_vals, device uint* tg_idxs,
    constant GemmParams& P, constant GumbelParams& GP,
    threadgroup float* sv, threadgroup uint* si,
    uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const uint n_tgs = (P.N + 3u) / 4u;
    float acc[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) acc[m] = 0.0f;

    if (row < P.N) {
        device const uchar* wp = W + ulong(row) * Kh;
        device const half*  sp = S + ulong(row) * Kb;
        const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
        for (uint kb = 0u; kb < K; kb += 256u) {
            uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
            uchar4 q = *reinterpret_cast<device const uchar4*>(wp + bo);
            float sc = float(sp[sb]);
            float4 wl = decode_q4g_4(q.x, q.y);
            float4 wh = decode_q4g_4(q.z, q.w);
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 xl = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 xh = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc[m] += (dot(xl, wl) + dot(xh, wh)) * sc;
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float val = (row < P.N) ? simd_sum(acc[m]) : -1e30f;
        if (lane == 0u) {
            if (GP.inv_T > 0.0f && row < P.N) {
                uint g = GP.base_pos + ((GP.use_sl > 0u && m >= GP.use_sl) ? 1u : m);
                uint rseed = lowbias32(GP.seed_lo ^ (g * 0x9E3779B9u) ^ GP.seed_hi);
                val = val * GP.inv_T + gumbel_noise_from_hash(rseed, row);
            }
            sv[m * 4u + sg] = val; si[m * 4u + sg] = row;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M_S) {
        float bv = sv[lane * 4u]; uint bi = si[lane * 4u];
        #pragma unroll
        for (uint j = 1u; j < 4u; ++j) {
            float v = sv[lane * 4u + j]; uint idx = si[lane * 4u + j];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        tg_vals[ulong(lane) * n_tgs + tg] = bv;
        tg_idxs[ulong(lane) * n_tgs + tg] = bi;
    }
}

#define DEF_QH4_HEAD_FAST(M) \
kernel void qh4_head_fast_argmax_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half* S [[buffer(2)]], device float* tg_vals [[buffer(3)]], \
    device uint* tg_idxs [[buffer(4)]], constant GemmParams& P [[buffer(5)]], \
    constant GumbelParams& GP [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]] \
) { threadgroup float sv[(M) * 4]; threadgroup uint si[(M) * 4]; \
    qh4_head_fast_argmax_multi_impl<M>(X, W, S, tg_vals, tg_idxs, P, GP, sv, si, lane, sg, tg); }

DEF_QH4_HEAD_FAST(2)  DEF_QH4_HEAD_FAST(3)  DEF_QH4_HEAD_FAST(4)  DEF_QH4_HEAD_FAST(5)
DEF_QH4_HEAD_FAST(6)  DEF_QH4_HEAD_FAST(7)  DEF_QH4_HEAD_FAST(8)  DEF_QH4_HEAD_FAST(9)
DEF_QH4_HEAD_FAST(10) DEF_QH4_HEAD_FAST(11) DEF_QH4_HEAD_FAST(12)
#undef DEF_QH4_HEAD_FAST

// ----------------------------------------------------------------------------
// 4. Metal 4.1 NAX QH4 Prefill GEMMs (takes H32-transformed X_h!)
// ----------------------------------------------------------------------------
kernel void qh4_gemm_prefill_nax_64x128(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar*  W   [[buffer(1)]],
    device const half*   S   [[buffer(2)]],
    device bfloat*       Y   [[buffer(3)]],
    constant GemmParams& P   [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * uint(BM), n_base = tg.x * uint(BN);
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;

    threadgroup float scratch[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row0 = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gm = m_base + a_row, gn = n_base + b_row0;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) {
            *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X_h + ulong(gm) * K + kb + a_col);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        }
        threadgroup bfloat* db = Bs + b_row0 * BK + b_col;
        if (gn < P.N) {
            float sc = float(S[ulong(gn) * Kb + (kb >> 5)]);
            device const uchar* wp = W + ulong(gn) * Kh + (kb >> 1) + (b_col >> 1);
            uchar4 q0 = *reinterpret_cast<device const uchar4*>(wp + 0u);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(wp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q4g_4(q0.x, q0.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q4g_4(q0.z, q0.w) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q4g_4(q1.x, q1.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q4g_4(q1.z, q1.w) * sc);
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

    for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
        uint r = idx >> 7, c = idx & 127u;
        if (m_base + r < P.M && n_base + c < P.N)
            Y[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}

// Wide BurstEdit (M=13..64) Metal 4.1 NAX QH4 LM Head writing float32 logits in 1 single pass!
kernel void qh4_gemm_prefill_nax_64x128_f32(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar*  W   [[buffer(1)]],
    device const half*   S   [[buffer(2)]],
    device float*        Y   [[buffer(3)]],
    constant GemmParams& P   [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * uint(BM), n_base = tg.x * uint(BN);
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;

    threadgroup float scratch[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row0 = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gm = m_base + a_row, gn = n_base + b_row0;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) {
            *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X_h + ulong(gm) * K + kb + a_col);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        }
        threadgroup bfloat* db = Bs + b_row0 * BK + b_col;
        if (gn < P.N) {
            float sc = float(S[ulong(gn) * Kb + (kb >> 5)]);
            device const uchar* wp = W + ulong(gn) * Kh + (kb >> 1) + (b_col >> 1);
            uchar4 q0 = *reinterpret_cast<device const uchar4*>(wp + 0u);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(wp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q4g_4(q0.x, q0.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q4g_4(q0.z, q0.w) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q4g_4(q1.x, q1.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q4g_4(q1.z, q1.w) * sc);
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

    for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
        uint r = idx >> 7, c = idx & 127u;
        if (m_base + r < P.M && n_base + c < P.N)
            Y[ulong(m_base + r) * P.N + (n_base + c)] = scratch[idx];
    }
}

kernel void qh4_gemm_prefill_nax_64x64(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar*  W   [[buffer(1)]],
    device const half*   S   [[buffer(2)]],
    device bfloat*       Y   [[buffer(3)]],
    constant GemmParams& P   [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * uint(BM), n_base = tg.x * uint(BN);
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;

    threadgroup float scratch[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gn = n_base + row;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            device const bfloat* xp = X_h + ulong(gm) * K + kb + col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (gn < P.N) {
            float sc = float(S[ulong(gn) * Kb + (kb >> 5)]);
            device const uchar* wp = W + ulong(gn) * Kh + (kb >> 1) + (col >> 1);
            uchar4 q0 = *reinterpret_cast<device const uchar4*>(wp + 0u);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(wp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q4g_4(q0.x, q0.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q4g_4(q0.z, q0.w) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q4g_4(q1.x, q1.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q4g_4(q1.z, q1.w) * sc);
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
        if (m_base + r < P.M && n_base + c < P.N)
            Y[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}

kernel void qh4_wo_a_prefill_nax(
    device const bfloat* O_h [[buffer(0)]],
    device const uchar*  W   [[buffer(1)]],
    device const half*   S   [[buffer(2)]],
    device bfloat*       Y   [[buffer(3)]],
    constant GroupParams& P  [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint g = tg.z, m_base = tg.y * uint(BM), r_base = tg.x * uint(BN);
    if (g >= P.G || m_base >= P.M || r_base >= P.R) return;
    const uint D = P.D, Dh = D >> 1, Db = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    threadgroup float scratch[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gr = g * P.R + r_base + row;

    for (uint kb = 0u; kb < D; kb += uint(BK)) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            device const bfloat* op_p = O_h + ulong(gm) * o_stride + ulong(g) * D + kb + col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(op_p + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(op_p + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (r_base + row < P.R) {
            float sc = float(S[ulong(gr) * Db + (kb >> 5)]);
            device const uchar* wp = W + ulong(gr) * Dh + (kb >> 1) + (col >> 1);
            uchar4 q0 = *reinterpret_cast<device const uchar4*>(wp + 0u);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(wp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q4g_4(q0.x, q0.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q4g_4(q0.z, q0.w) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q4g_4(q1.x, q1.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q4g_4(q1.z, q1.w) * sc);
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
        if (m_base + r < P.M && r_base + c < P.R)
            Y[ulong(m_base + r) * out_N + (g * P.R + r_base + c)] = bfloat(scratch[idx]);
    }
}

kernel void qh4_shared_w13_prefill_nax(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar*  W1  [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uchar*  W3  [[buffer(3)]], device const half* S3 [[buffer(4)]],
    device bfloat*       Y   [[buffer(5)]],
    constant MoeParams&  P   [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    const uint m_base = tg.y * uint(BM), n_base = tg.x * uint(BN);
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;

    threadgroup float scratch[BM * BN * 2];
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

    const uint a_row = tid >> 1, a_col = (tid & 1u) * 16u;
    const uint b_row = tid >> 2, b_col = (tid & 3u) * 8u;
    const uint gm = m_base + a_row, gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += uint(BK)) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) {
            device const bfloat* xp = X_h + ulong(gm) * K + kb + a_col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* d1 = B1s + b_row * BK + b_col;
        threadgroup bfloat* d3 = B3s + b_row * BK + b_col;
        if (gn < P.N) {
            float sc1 = float(S1[ulong(gn) * Kb + (kb >> 5)]);
            float sc3 = float(S3[ulong(gn) * Kb + (kb >> 5)]);
            uchar4 q1 = *reinterpret_cast<device const uchar4*>(W1 + ulong(gn) * Kh + (kb >> 1) + (b_col >> 1));
            uchar4 q3 = *reinterpret_cast<device const uchar4*>(W3 + ulong(gn) * Kh + (kb >> 1) + (b_col >> 1));
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u) = bfloat4(decode_q4g_4(q1.x, q1.y) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u) = bfloat4(decode_q4g_4(q1.z, q1.w) * sc1);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u) = bfloat4(decode_q4g_4(q3.x, q3.y) * sc3);
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u) = bfloat4(decode_q4g_4(q3.z, q3.w) * sc3);
        } else {
            *reinterpret_cast<threadgroup uint4*>(d1) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d3) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c_g);
        op.run(tA, tB3, c_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCg = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    auto tCu = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch + BM * BN, extents<int32_t, BN, BM>());
    c_g.store(tCg); c_u.store(tCu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (m_base + r < P.M && n_base + c < P.N) {
            float g = scratch[idx], u = scratch[BM * BN + idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            Y[ulong(m_base + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u);
        }
    }
}
