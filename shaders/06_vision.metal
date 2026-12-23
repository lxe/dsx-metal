// ============================================================================
// dsx-metal — 06_vision.metal
// Native Metal 4.1 DeepSeek-V4.1 Vision Tower (32-layer ViT, D=1024, H=16, hd=64,
// 2D RoPE theta=10000, SwiGLU INTER=2816) + 3x3 Aligner -> 5120 BF16 embeddings!
// ============================================================================

struct VitParams {
    uint  n;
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

// 3. qkv[n, 3*H*64] (f32) + bqkv (bf16) -> q, k, v as bf16 [H, n, 64] with exact 2D RoPE
// Grid: (n, H, 1), TG: (32, 1, 1)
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
    const uint D = P.H * 64u;
    device const float* row = qkv + ulong(t) * (3u * D);
    const uint hp = t / P.nw;
    const uint wp = t % P.nw;
    const uint f = i & 15u;
    const float inv = pow(P.theta, -float(2u * f) / 32.0f);
    const float ang = float((i < 16u) ? hp : wp) * inv;
    const float c = cos(ang), s = sin(ang);
    const ulong o = (ulong(h) * P.n + t) * 64u;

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

// 4. Single-pass Full-Attention FlashAttention for hd=64 (ZERO O(N^2) buffer!)
// 4 SGs/TG = 4 query rows per TG; each SG has 32 lanes x 2 elems = 64 head_dim!
// Tiles K/V in 32-key blocks into 8 KB threadgroup memory.
// Grid: (ceil(n / 4), H, 1), TG: (128, 1, 1)
kernel void vit_flash_attn_hd64(
    device const bfloat* Q   [[buffer(0)]], // [H, n, 64]
    device const bfloat* K   [[buffer(1)]], // [H, n, 64]
    device const bfloat* V   [[buffer(2)]], // [H, n, 64]
    device bfloat*       cat [[buffer(3)]], // [n, H * 64]
    constant VitParams&  P   [[buffer(4)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg   [[threadgroup_position_in_grid]]
) {
    const uint n = P.n;
    const uint h = tg.y;
    const uint q_idx = tg.x * 4u + sg;
    const bool q_valid = (q_idx < n);
    const ulong h_base = ulong(h) * n * 64u;

    float2 qv = float2(0.0f);
    if (q_valid) {
        qv = float2(*reinterpret_cast<device const bfloat2*>(Q + h_base + ulong(q_idx) * 64u + lane * 2u));
    }

    threadgroup bfloat Ks[32 * 64];
    threadgroup bfloat Vs[32 * 64];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float2 acc = float2(0.0f);

    for (uint kb = 0u; kb < n; kb += 32u) {
        const uint kend = min(32u, n - kb);
        // Cooperative load of 32 x 64 K & V tiles (128 threads x 16 elems = 2048 elems!)
        for (uint e = tid; e < 32u * 32u; e += 128u) {
            uint kr = e >> 5;
            uint kc = (e & 31u) * 2u;
            if (kr < kend) {
                ulong off = h_base + ulong(kb + kr) * 64u + kc;
                *reinterpret_cast<threadgroup bfloat2*>(Ks + kr * 64u + kc) = *reinterpret_cast<device const bfloat2*>(K + off);
                *reinterpret_cast<threadgroup bfloat2*>(Vs + kr * 64u + kc) = *reinterpret_cast<device const bfloat2*>(V + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint kr = 0u; kr < kend; ++kr) {
                float2 kv = float2(*reinterpret_cast<threadgroup const bfloat2*>(Ks + kr * 64u + lane * 2u));
                float s = simd_sum(dot(qv, kv)) * P.scale;
                float m_new = max(m_max, s);
                float alpha = exp(m_max - m_new);
                float p = exp(s - m_new);
                float2 vv = float2(*reinterpret_cast<threadgroup const bfloat2*>(Vs + kr * 64u + lane * 2u));
                acc = acc * alpha + vv * p;
                l_sum = l_sum * alpha + p;
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float2 out_v = acc * inv_l;
        *reinterpret_cast<device bfloat2*>(cat + ulong(q_idx) * (P.H * 64u) + h * 64u + lane * 2u) = bfloat2(out_v);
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
