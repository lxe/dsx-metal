// ============================================================================
// dsx-metal — 06_vision.metal
// Native Metal 4.1 DeepSeek-V4.1 Vision Tower (32-layer ViT, D=1024, H=16, hd=64,
// 2D RoPE theta=10000, SwiGLU INTER=2816) + 3x3 Aligner -> 5120 BF16 embeddings!
// ============================================================================

struct VitParams {
    uint  n;
    uint  n_pad;
    uint  D;
    uint  H;
    uint  nw;
    uint  nh;
    uint  lw;
    uint  acc;
    uint  has_bias;
    float eps;
    float theta;
    float scale;
};

// 1. RMSNorm f32 [n, D] -> bf16 [n, D] with bf16 weight (eps = 1e-6)
// Grid: (n, 1, 1), TG: (256, 1, 1)
kernel void vit_rmsnorm(
    device const float*  x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant VitParams&  P   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]]
) {
    const uint D = P.D;
    device const float* r = x + ulong(row) * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = r[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
    float inv = rsqrt(tot / float(D) + P.eps);
    device bfloat* o = out + ulong(row) * D;
    for (uint i = tid; i < D; i += 256u) {
        o[i] = bfloat(r[i] * inv * float(w[i]));
    }
}

// 2. x[n, D] = (acc ? x : 0) + y[n, D] + (has_bias ? bf16(b[d]) : 0)
kernel void vit_bias_add(
    device float*        x [[buffer(0)]],
    device const float*  y [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    constant VitParams&  P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong tot = ulong(P.n) * P.D;
    if (ulong(gid) >= tot) return;
    float v = y[gid] + (P.has_bias ? float(b[gid % P.D]) : 0.0f);
    x[gid] = P.acc ? (x[gid] + v) : v;
}

// 3. qkv[n, 3*H*64] (f32) + bqkv (bf16) -> q, k, v as bf16 [H, n_pad, 64] with exact 2D RoPE
//    Zero-fills padded rows t in [n, n_pad) for safe 64x64 NAX FlashAttention loads.
// Grid: (n_pad, H, 1), TG: (32, 1, 1)
kernel void vit_rope_split(
    device const float*  qkv  [[buffer(0)]],
    device const bfloat* bqkv [[buffer(1)]],
    device bfloat*       Q    [[buffer(2)]],
    device bfloat*       K    [[buffer(3)]],
    device bfloat*       V    [[buffer(4)]],
    constant VitParams&  P    [[buffer(5)]],
    uint  i  [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint t = tg.x, h = tg.y;
    const ulong o = (ulong(h) * P.n_pad + t) * 64u;
    if (t >= P.n) {
        Q[o + i] = bfloat(0.0f); Q[o + i + 32u] = bfloat(0.0f);
        K[o + i] = bfloat(0.0f); K[o + i + 32u] = bfloat(0.0f);
        V[o + i] = bfloat(0.0f); V[o + i + 32u] = bfloat(0.0f);
        return;
    }
    const uint D = P.H * 64u;
    device const float* row = qkv + ulong(t) * (3u * D);
    const uint hp = t / P.nw;
    const uint wp = t % P.nw;
    const uint f = i & 15u;
    const float inv = pow(P.theta, -float(2u * f) / 32.0f);
    const float ang = float((i < 16u) ? hp : wp) * inv;
    const float c = cos(ang), s = sin(ang);

    for (uint part = 0u; part < 2u; ++part) {
        device const float*  src = row  + part * D + h * 64u;
        device const bfloat* bb  = bqkv + part * D + h * 64u;
        float x1 = src[i] + float(bb[i]);
        float x2 = src[i + 32u] + float(bb[i + 32u]);
        device bfloat* dst = (part == 0u) ? Q : K;
        dst[o + i]       = bfloat(x1 * c - x2 * s);
        dst[o + i + 32u] = bfloat(x2 * c + x1 * s);
    }
    device const float*  vsrc = row  + 2u * D + h * 64u;
    device const bfloat* vbb  = bqkv + 2u * D + h * 64u;
    V[o + i]       = bfloat(vsrc[i] + float(vbb[i]));
    V[o + i + 32u] = bfloat(vsrc[i + 32u] + float(vbb[i + 32u]));
}

// 4. Zero-SMEM-KV Metal 4.1 NAX Bidirectional FlashAttention for hd=64
//    - M_TILE = 64, N_TILE = 64, 8 SGs (256 threads), 24.6 KB SMEM, 2 barriers/tile
//    - Direct device-memory QK^T and PV NAX matmul2d (zero SMEM staging for K/V)
//    - Base-2 lazy softmax rescale (kLazyThreshold = 8.0f), fused transpose into cat[n, H*64]
// Grid: (ceil(n / 64), H, 1), TG: (256, 1, 1)
kernel void vit_flash_attn_hd64(
    device const bfloat* Q   [[buffer(0)]], // [H, n_pad, 64]
    device const bfloat* K   [[buffer(1)]], // [H, n_pad, 64]
    device const bfloat* V   [[buffer(2)]], // [H, n_pad, 64]
    device bfloat*       cat [[buffer(3)]], // [n, H * 64]
    constant VitParams&  P   [[buffer(4)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint M_TILE = 64u;
    constexpr uint N_TILE = 64u;
    constexpr uint LANES_PER_ROW = 4u; // 256 threads / 64 rows
    constexpr uint RUNS = 4u;          // 64 cols / (4 lanes * 4 floats)
    constexpr float kLazyThreshold = 8.0f;

    const uint n = P.n;
    const uint h = tgid.y;
    const uint q0 = tgid.x * M_TILE;
    if (q0 >= n) return;
    const uint live_rows = min(M_TILE, n - q0);

    threadgroup float  scores_s[M_TILE * N_TILE]; // 16 KB
    threadgroup bfloat probs_s[M_TILE * N_TILE];  //  8 KB
    threadgroup float  prev_scale[M_TILE];
    threadgroup float  row_inv_l[M_TILE];
    threadgroup uint   sg_bits_lo[8];
    threadgroup uint   sg_bits_hi[8];

    const uint row  = tid >> 2; // 0..63
    const uint part = tid & 3u; // 0..3

    constexpr auto desc_qk = matmul2d_descriptor(
        int(M_TILE), int(N_TILE), 64, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(
        int(M_TILE), 64, int(N_TILE), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    using QT     = tensor<device bfloat, extents<int, 64, int(M_TILE)>, tensor_inline>;
    using KT     = tensor<device bfloat, extents<int, 64, int(N_TILE)>, tensor_inline>;
    using ProbsT = tensor<threadgroup bfloat, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>;
    using VT     = tensor<device bfloat, extents<int, 64, int(N_TILE)>, tensor_inline>;

    auto tScores = tensor<threadgroup float, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>(
        scores_s, extents<int, int(N_TILE), int(M_TILE)>());
    auto tProbs  = ProbsT(probs_s, extents<int, int(N_TILE), int(M_TILE)>());

    device const bfloat* head_q = Q + ulong(h) * P.n_pad * 64u + ulong(q0) * 64u;
    device const bfloat* head_k = K + ulong(h) * P.n_pad * 64u;
    device const bfloat* head_v = V + ulong(h) * P.n_pad * 64u;

    auto q_t = QT(const_cast<device bfloat*>(head_q), extents<int, 64, int(M_TILE)>(), array<int, 2>{1, 64});

    auto o_ct = op_pv.template get_destination_cooperative_tensor<ProbsT, VT, float>();
    uint my_mask_lo = 0u;
    uint my_mask_hi = 0u;
    #pragma unroll
    for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
            auto idx = o_ct.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            if (r < 32u) my_mask_lo |= (1u << r);
            else         my_mask_hi |= (1u << (r - 32u));
        }
    }

    float running_max = -1e30f;
    float running_sum = 0.0f;
    const float scale_log2 = P.scale * 1.4426950408889634f;

    threadgroup const float4* row_scores = reinterpret_cast<threadgroup const float4*>(scores_s + row * N_TILE);
    threadgroup bfloat4*      row_probs  = reinterpret_cast<threadgroup bfloat4*>(probs_s + row * N_TILE);

    for (uint k0 = 0u; k0 < n; k0 += N_TILE) {
        device const bfloat* k_ptr = head_k + ulong(k0) * 64u;
        auto k_t = KT(const_cast<device bfloat*>(k_ptr), extents<int, 64, int(N_TILE)>(), array<int, 2>{1, 64});
        auto sc_ct = op_qk.template get_destination_cooperative_tensor<QT, KT, float>();
        op_qk.run(q_t, k_t, sc_ct);
        sc_ct.store(tScores);
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #1

        const bool is_whole = (k0 + N_TILE <= n) && (row < live_rows);
        float4 raw_v[RUNS];
        float raw_max = -1e20f;
        if (is_whole) {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                float4 sc = row_scores[r * LANES_PER_ROW + part];
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        } else if (row < live_rows) {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                const uint col_base = (r * LANES_PER_ROW + part) << 2;
                float4 sc = row_scores[r * LANES_PER_ROW + part];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + col_base + j >= n) sc[j] = -1e20f;
                }
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        }
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));

        bool grew = false;
        float scale = 1.0f;
        if (row < live_rows && raw_max > -1e19f) {
            const float tile_max = raw_max * scale_log2;
            float next_max;
            if (running_max < -1e25f) {
                next_max = tile_max;
                grew = false;
                scale = 1.0f;
            } else if (tile_max > running_max + kLazyThreshold) {
                next_max = tile_max;
                grew = true;
                scale = fast::exp2(running_max - next_max);
            } else {
                next_max = running_max;
                grew = false;
                scale = 1.0f;
            }
            const float neg_max = -next_max;
            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                float4 ex = fast::exp2(fma(raw_v[r], scale_log2, neg_max));
                tile_sum += (ex[0] + ex[1]) + (ex[2] + ex[3]);
                row_probs[r * LANES_PER_ROW + part] = bfloat4(ex);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            running_sum = running_sum * scale + tile_sum;
            running_max = next_max;
        } else {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                row_probs[r * LANES_PER_ROW + part] = bfloat4(float4(0.0f));
            }
        }

        const uint bit_lo = (part == 0u && grew && row < 32u)  ? (1u << row) : 0u;
        const uint bit_hi = (part == 0u && grew && row >= 32u) ? (1u << (row - 32u)) : 0u;
        const uint sgb_lo = simd_or(bit_lo);
        const uint sgb_hi = simd_or(bit_hi);
        if (part == 0u) prev_scale[row] = scale;
        if (lane == 0u) { sg_bits_lo[sg] = sgb_lo; sg_bits_hi[sg] = sgb_hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #2

        const uint mask_lo = (sg_bits_lo[0] | sg_bits_lo[1]) | (sg_bits_lo[2] | sg_bits_lo[3]) |
                             (sg_bits_lo[4] | sg_bits_lo[5]) | (sg_bits_lo[6] | sg_bits_lo[7]);
        const uint mask_hi = (sg_bits_hi[0] | sg_bits_hi[1]) | (sg_bits_hi[2] | sg_bits_hi[3]) |
                             (sg_bits_hi[4] | sg_bits_hi[5]) | (sg_bits_hi[6] | sg_bits_hi[7]);
        if (((mask_lo & my_mask_lo) | (mask_hi & my_mask_hi)) != 0u) {
            #pragma unroll
            for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
                if (!o_ct.is_valid_element(i)) continue;
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] *= prev_scale[uint(idx[1])];
            }
        }

        device const bfloat* v_ptr = head_v + ulong(k0) * 64u;
        auto v_t = VT(const_cast<device bfloat*>(v_ptr), extents<int, 64, int(N_TILE)>(), array<int, 2>{1, 64});
        op_pv.run(tProbs, v_t, o_ct);
    }

    if (part == 0u && row < live_rows) {
        row_inv_l[row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) continue;
        auto idx = o_ct.get_multidimensional_index(i);
        uint d = uint(idx[0]);
        uint r = uint(idx[1]);
        if (r < live_rows) {
            cat[ulong(q0 + r) * (P.H * 64u) + ulong(h) * 64u + d] = bfloat(o_ct[i] * row_inv_l[r]);
        }
    }
}

// 5. SwiGLU: g[n, 2*I] (f32) -> a[n, I] (bf16)
kernel void vit_swiglu(
    device const float* g [[buffer(0)]],
    device bfloat*      a [[buffer(1)]],
    constant VitParams& P [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint I = P.D;
    const ulong tot = ulong(P.n) * I;
    if (ulong(gid) >= tot) return;
    ulong t = ulong(gid) / I;
    uint j = gid % I;
    float gt = g[t * (2u * I) + j];
    float up = g[t * (2u * I) + I + j];
    a[gid] = bfloat((gt / (1.0f + exp(-gt))) * up);
}

// 6. 3x3 Unfold with right/bottom zero padding: x[nh*nw, C] (bf16) -> out[lh*lw, C*9] (bf16)
// Grid: (lh * lw, 1, 1), TG: (256, 1, 1)
kernel void vit_unfold3(
    device const bfloat* x   [[buffer(0)]],
    device bfloat*       out [[buffer(1)]],
    constant VitParams&  P   [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint L   [[threadgroup_position_in_grid]]
) {
    const uint C = P.D;
    const uint i = L / P.lw;
    const uint j = L % P.lw;
    const uint total = C * 9u;
    device bfloat* dst = out + ulong(L) * total;
    for (uint e = tid; e < total; e += 256u) {
        uint c = e / 9u;
        uint kk = e - c * 9u;
        uint ky = kk / 3u;
        uint kx = kk - ky * 3u;
        uint y = 3u * i + ky;
        uint xx = 3u * j + kx;
        dst[e] = (y < P.nh && xx < P.nw) ? x[(ulong(y) * P.nw + xx) * C + c] : bfloat(0.0f);
    }
}

// 7. Exact erf GELU + bf16 bias -> bf16
inline float vit_erf_approx(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? e : -e;
}

kernel void vit_gelu_bias(
    device const float*  y   [[buffer(0)]],
    device const bfloat* b   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant VitParams&  P   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong tot = ulong(P.n) * P.D;
    if (ulong(gid) >= tot) return;
    float v = y[gid] + float(b[gid % P.D]);
    out[gid] = bfloat(0.5f * v * (1.0f + vit_erf_approx(v * 0.7071067811865475f)));
}

// 8. Override image positions inside cur_h [M, 4, 5120] right after embed_lookup_expand_hc!
// Grid: (5120, M, 1), TG: (256, 1, 1)
kernel void embed_override_expand_hc(
    device const int*    ov_idx  [[buffer(0)]], // [M] (-1 = keep text, >=0 = row in img_emb)
    device const bfloat* img_emb [[buffer(1)]], // [n_img_rows, 5120]
    device bfloat*       out_h   [[buffer(2)]], // [M, 4, 5120]
    constant NormParams& P       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]       // (d, m)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    int idx = ov_idx[m];
    if (idx < 0) return;
    bfloat v = img_emb[ulong(idx) * P.D + d];
    ulong base = ulong(m) * 4u * P.D + d;
    out_h[base + 0u * P.D] = v;
    out_h[base + 1u * P.D] = v;
    out_h[base + 2u * P.D] = v;
    out_h[base + 3u * P.D] = v;
}
