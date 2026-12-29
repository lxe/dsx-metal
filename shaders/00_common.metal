// ============================================================================
// dsx-metal — 00_common.metal
// Metal 4.1 (Apple M5 Ultra / applegpu_g17d) common types, LUTs, norms,
// Hyper-Connections (HC) Sinkhorn, Engram gating, RoPE, and utility kernels.
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ----------------------------------------------------------------------------
// Shared Parameter Structs (must match native/src/engine.mm byte-for-byte)
// ----------------------------------------------------------------------------
struct GemmParams       { uint M, N, K; };
struct GroupParams      { uint M, G, R, D; };
struct NormParams       { uint M, D; float eps; };
struct HcParams         { uint M, D, hc, sinkhorn_iters; float norm_eps, hc_eps; };
struct RopeParams       { uint M, H, D, rope_dim, start_pos, inverse, stride_pos, trunk_len; };
struct MoeGateParams    { uint M, E, K, topk; float route_scale; float swift_thresh; uint safe_draft_k; uint tree_trunk; };
struct MoeParams        { uint M, N, K, topk, num_pairs; float swiglu_limit; };
struct MoeHcFusedParams { uint M, D, topk; float eps; };
struct GatherParams     { uint V_short, K; };
struct Csa2MmaParams    { uint M, H, D, win_size, comp_len, topk_comp, start_pos, is_prefill, h_offset, stride_k, win_base_pos; float scale; uint trunk_len, alt_comp_pos; };
struct RingCopyParams   { uint old_start, old_cnt, win_size; };
struct WqbRopeParams    { uint M, N, K, start_pos, trunk_len; };
struct MarkovStepParams { uint step, V, D; };
struct KvFusedParams    { uint M, start_pos, win_size, write_ring_start; float eps; uint trunk_len; };
struct AttnParams {
    uint M, H, D, win_size, comp_len, topk_comp;
    uint start_pos, is_prefill, win_base_pos;
    float scale;
    uint trunk_len, alt_comp_pos;
};
struct EngramParams { uint M, D, hc; float eps, clamp_val; };
struct CompR2Params { uint M, D, start_pos; float eps; };
struct UnboundParams { uint M, D, hc, k; float alpha; };
struct IndexerParams {
    uint M, H, D, comp_len, ratio, topk;
    uint start_pos, offset, is_prefill, use_cand;
    uint is_cand_src, cand_topk_blocks, cand_block_size;
    float weight_scale;
    uint trunk_len, alt_comp_pos;
};

struct MoeTile { uint exp_id, start, count, pad; };
struct DedupExp {
    uint  exp_id;
    uint  count;
    uint  tok[12];
    uint  pair_id[12];
    float w[12];
};

// ----------------------------------------------------------------------------
// Constant LUTs for FP8 E4M3 (IEEE FN), MXFP4 E2M1, and E8M0 Scales
// ----------------------------------------------------------------------------
constant float FP4_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_e8m0(uchar s) {
    if (s == 0u) return as_type<float>(0x00400000u); // 2^-127
    if (s == 255u) return 0.0f;
    return as_type<float>(uint(s) << 23);
}

inline bfloat decode_e8m0_bf(uchar s) {
    return bfloat(decode_e8m0(s));
}

// Fast bit-exact FP8 E4M3FN -> float (matching DeepSeek-V4.1 F8_E4M3)
inline float decode_fp8_e4m3(uchar u) {
    uint sign = (uint(u) & 0x80u) << 24;
    uint exp4 = (uint(u) >> 3) & 0xFu;
    uint mant = uint(u) & 0x7u;
    if (exp4 == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -v : v;
    }
    if (exp4 == 15u && mant == 7u) return 0.0f; // NaN -> 0
    uint f32 = sign | ((exp4 + 120u) << 23) | (mant << 20);
    return as_type<float>(f32);
}

inline float4 decode_fp8x4(uint u) {
    return float4(
        decode_fp8_e4m3(uchar(u & 0xFFu)),
        decode_fp8_e4m3(uchar((u >> 8) & 0xFFu)),
        decode_fp8_e4m3(uchar((u >> 16) & 0xFFu)),
        decode_fp8_e4m3(uchar(u >> 24))
    );
}

// Fast 1-instruction FP8 E4M3FN -> bfloat4 via constant 256-entry table (for NAX tile loads)
// Computed identically to decode_fp8_e4m3 and stored as BF16 u16 bit patterns.
inline bfloat4 decode_fp8x4_bf(uint u) {
    return bfloat4(decode_fp8x4(u));
}

inline half2 decode_fp4_pair_h(uchar b) {
    return half2(half(FP4_LUT[b & 0xFu]), half(FP4_LUT[b >> 4]));
}

inline bfloat2 decode_fp4_pair_bf(uchar b) {
    return bfloat2(bfloat(FP4_LUT[b & 0xFu]), bfloat(FP4_LUT[b >> 4]));
}

inline float4 decode_fp4x4(ushort u) {
    return float4(
        FP4_LUT[u & 0xFu],
        FP4_LUT[(u >> 4) & 0xFu],
        FP4_LUT[(u >> 8) & 0xFu],
        FP4_LUT[(u >> 12) & 0xFu]
    );
}

inline uint float_to_sortable(float v) {
    uint u = as_type<uint>(v);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// ----------------------------------------------------------------------------
// 1. Token Embedding Lookup + Expand to 4 HC Copies + Init pre_mix=[1,0,0,0]
// ----------------------------------------------------------------------------
kernel void embed_lookup_expand_hc(
    device const int*    tok_ids [[buffer(0)]],
    device const bfloat* embed_w [[buffer(1)]], // [vocab, 5120]
    device bfloat*       out_h   [[buffer(2)]], // [M, 4, 5120]
    device float*        out_pre [[buffer(3)]], // [M, 4]
    constant NormParams& P       [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]       // (d, m)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    int tid = tok_ids[m];
    if (tid < 0 || uint(tid) >= 129280u) tid = 0;
    bfloat v = embed_w[ulong(tid) * P.D + d];
    ulong base = ulong(m) * 4u * P.D + d;
    out_h[base + 0u * P.D] = v;
    out_h[base + 1u * P.D] = v;
    out_h[base + 2u * P.D] = v;
    out_h[base + 3u * P.D] = v;
    if (d < 4u) {
        out_pre[m * 4u + d] = (d == 0u) ? 1.0f : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm BF16 (Grid: (M, 1, 1), TG: (256 or 128, 1, 1))
// ----------------------------------------------------------------------------
kernel void rmsnorm_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat*       Y   [[buffer(2)]],
    constant NormParams& P   [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const bfloat* xp = X + ulong(m) * P.D;
    device bfloat*       yp = Y + ulong(m) * P.D;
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
    for (uint d = tid * 4u; d < P.D; d += tg_sz * 4u) {
        float4 v = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(W + d));
        *reinterpret_cast<device bfloat4*>(yp + d) = bfloat4(w * (v * inv));
    }
}

// ----------------------------------------------------------------------------
// 3. Hyper-Connections (HC) Kernels (hc_mult=4, 20-iter Sinkhorn)
// ----------------------------------------------------------------------------
kernel void hc_rms_only(
    device const bfloat* X       [[buffer(0)]], // [M, 20480]
    device float*        inv_rms [[buffer(1)]], // [M]
    constant HcParams&   P       [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint HD = P.hc * P.D;
    device const bfloat* xp = X + ulong(m) * HD;
    float sum_sq = 0.0f;
    for (uint i = tid * 4u; i < HD; i += 1024u) {
        float4 v = float4(*reinterpret_cast<device const bfloat4*>(xp + i));
        sum_sq += dot(v, v);
    }
    threadgroup float sb[8];
    float sgs = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) sb[tid >> 5] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sb[i];
        inv_rms[m] = rsqrt(tot / float(HD) + P.norm_eps);
    }
}

kernel void hc_pre_rmsnorm(
    device const bfloat* H      [[buffer(0)]], // [M, 4, 5120]
    device const float*  pre    [[buffer(1)]], // [M, 4]
    device const bfloat* nw     [[buffer(2)]], // [5120]
    device bfloat*       out_x  [[buffer(3)]], // [M, 5120]
    constant NormParams& P      [[buffer(4)]],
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
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(w * (cache[it] * inv));
    }
}

// 1-pass multi-M HC dots for M=1..12: reads hc_fn [24, 20480] FP32 ONCE across all M tokens!
// Grid: (24, 1, 1), TG: (256, 1, 1)
kernel void hc_mixes_dots_multi(
    device const bfloat* X       [[buffer(0)]],
    device const float*  hc_fn   [[buffer(1)]],
    device const float*  inv_rms [[buffer(2)]],
    device float*        mixes   [[buffer(3)]],
    constant HcParams&   P       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint r   [[threadgroup_position_in_grid]]
) {
    if (r >= 24u) return;
    const uint M = min(P.M, 12u);
    const uint HD = P.hc * P.D;
    device const float* wp = hc_fn + ulong(r) * HD;
    float acc[12];
    #pragma unroll
    for (uint m = 0u; m < 12u; ++m) acc[m] = 0.0f;

    for (uint i = tid * 4u; i < HD; i += 1024u) {
        float4 wv = *reinterpret_cast<device const float4*>(wp + i);
        for (uint m = 0u; m < M; ++m) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * HD + i));
            acc[m] += dot(xv, wv);
        }
    }
    threadgroup float sb[12][8];
    uint sg = tid >> 5, lane = tid & 31u;
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) sb[m][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        float tot = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) tot += sb[tid][j];
        mixes[tid * 24u + r] = tot * inv_rms[tid];
    }
}

// Prefill HC dots (M >= 13): tiled 64 tokens x 24 rows using Metal 4 MPP bfloat NAX!
// Grid: (1, ceil(M/64), 1), TG: (128, 1, 1)
kernel void hc_mixes_dots_prefill(
    device const bfloat* X       [[buffer(0)]], // [M, 20480]
    device const float*  hc_fn   [[buffer(1)]], // [24, 20480]
    device const float*  inv_rms [[buffer(2)]], // [M]
    device float*        mixes   [[buffer(3)]], // [M, 24]
    constant HcParams&   P       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    const uint m_base = tg.y * BM;
    if (m_base >= P.M) return;
    const uint HD = P.hc * P.D;

    threadgroup float scratch[2048]; // 8 KB: As(4KB)+Bs(2KB)=6KB; Cs(64*32*4=8KB)
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 1, a_col = (tid & 1u) * 16u;
    const uint b_row = tid >> 2, b_col = (tid & 3u) * 8u;
    const uint gm = m_base + a_row;

    for (uint kb = 0u; kb < HD; kb += BK) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) {
            device const bfloat* xp = X + ulong(gm) * HD + kb + a_col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (b_row < 24u) {
            device const float* fp = hc_fn + ulong(b_row) * HD + kb + b_col;
            float4 f0 = *reinterpret_cast<device const float4*>(fp + 0u);
            float4 f1 = *reinterpret_cast<device const float4*>(fp + 4u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u) = bfloat4(f0);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u) = bfloat4(f1);
        } else {
            *reinterpret_cast<threadgroup uint4*>(db) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (m_base + r < P.M && c < 24u) {
            mixes[ulong(m_base + r) * 24u + c] = scratch[idx] * inv_rms[m_base + r];
        }
    }
}

kernel void hc_sinkhorn_finish(
    device const float* mixes    [[buffer(0)]],
    device const float* hc_scale [[buffer(1)]],
    device const float* hc_base  [[buffer(2)]],
    device float*       out_pre  [[buffer(3)]],
    device float*       out_post [[buffer(4)]],
    device float*       out_comb [[buffer(5)]],
    constant HcParams&  P        [[buffer(6)]],
    uint m [[thread_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* mx = mixes + m * 24u;
    float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2], eps = P.hc_eps;
    for (uint j = 0u; j < 4u; ++j) {
        out_pre[m * 4u + j]  = (1.0f / (1.0f + exp(-(mx[j] * s0 + hc_base[j])))) + eps;
        out_post[m * 4u + j] = 2.0f / (1.0f + exp(-(mx[4u + j] * s1 + hc_base[4u + j])));
    }
    float C[4][4];
    for (uint j = 0u; j < 4u; ++j) {
        float rmax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) {
            C[j][k] = mx[8u + j * 4u + k] * s2 + hc_base[8u + j * 4u + k];
            rmax = max(rmax, C[j][k]);
        }
        float rsum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) { C[j][k] = exp(C[j][k] - rmax); rsum += C[j][k]; }
        for (uint k = 0u; k < 4u; ++k) { C[j][k] = C[j][k] / rsum + eps; }
    }
    for (uint k = 0u; k < 4u; ++k) {
        float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
        for (uint j = 0u; j < 4u; ++j) C[j][k] /= csum;
    }
    for (uint it = 1u; it < P.sinkhorn_iters; ++it) {
        for (uint j = 0u; j < 4u; ++j) {
            float rsum = C[j][0] + C[j][1] + C[j][2] + C[j][3] + eps;
            for (uint k = 0u; k < 4u; ++k) C[j][k] /= rsum;
        }
        for (uint k = 0u; k < 4u; ++k) {
            float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
            for (uint j = 0u; j < 4u; ++j) C[j][k] /= csum;
        }
    }
    for (uint j = 0u; j < 4u; ++j)
        for (uint k = 0u; k < 4u; ++k)
            out_comb[m * 16u + j * 4u + k] = C[j][k];
}

kernel void hc_post_residual(
    device const bfloat* sub_out  [[buffer(0)]],
    device const bfloat* residual [[buffer(1)]],
    device const float*  post_mix [[buffer(2)]],
    device const float*  comb_mix [[buffer(3)]],
    device bfloat*       out_h    [[buffer(4)]],
    constant NormParams& P        [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    const uint D = P.D;
    float s = float(sub_out[ulong(m) * D + d]);
    ulong hb = ulong(m) * 4u * D + d;
    float r0 = float(residual[hb + 0u * D]);
    float r1 = float(residual[hb + 1u * D]);
    float r2 = float(residual[hb + 2u * D]);
    float r3 = float(residual[hb + 3u * D]);
    device const float* pm = post_mix + m * 4u;
    device const float* cm = comb_mix + m * 16u;
    for (uint j = 0u; j < 4u; ++j) {
        float v = pm[j] * s + cm[0u*4u+j]*r0 + cm[1u*4u+j]*r1 + cm[2u*4u+j]*r2 + cm[3u*4u+j]*r3;
        out_h[hb + j * D] = bfloat(v);
    }
}

kernel void hc_post_rms_pre_norm(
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

    float4 x_cache[5];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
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

    threadgroup float sh_h[8], sh_x[8];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(nw * (x_cache[it] * inv_x));
    }
}

kernel void collect_hc_mean(
    device const bfloat* H    [[buffer(0)]], // [M, 4, 5120]
    device bfloat*       out  [[buffer(1)]], // [M, 3, 5120]
    constant NormParams& P    [[buffer(2)]],
    constant uint&       slot [[buffer(3)]], // 0, 1, or 2
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    ulong hb = ulong(m) * 4u * P.D + d;
    float s = float(H[hb + 0u * P.D]) + float(H[hb + 1u * P.D])
            + float(H[hb + 2u * P.D]) + float(H[hb + 3u * P.D]);
    out[(ulong(m) * 3u + slot) * P.D + d] = bfloat(s * 0.25f);
}

// ----------------------------------------------------------------------------
// 4. Engram Gate + Residual Add (Layers 1 & 14)
// ----------------------------------------------------------------------------
kernel void engram_gate_add(
    device bfloat*       H        [[buffer(0)]], // [M, 4, 5120]
    device const bfloat* kv       [[buffer(1)]], // [M, 5*5120]
    device const bfloat* q_weight [[buffer(2)]], // [4, 5120]
    device const bfloat* k_weight [[buffer(3)]], // [4, 5120]
    constant EngramParams& P      [[buffer(4)]],
    device const uchar*  img_mask [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint c = tg.x, m = tg.y;
    if (c >= P.hc || m >= P.M || img_mask[m] != 0u) return;
    const uint D = P.D;
    device bfloat* hp = H + (ulong(m) * P.hc + c) * D;
    device const bfloat* kp = kv + (ulong(m) * (P.hc + 1u) + c) * D;
    device const bfloat* vp = kv + (ulong(m) * (P.hc + 1u) + P.hc) * D;
    device const bfloat* qw = q_weight + ulong(c) * D;
    device const bfloat* kw = k_weight + ulong(c) * D;

    float sq_h = 0.0f, sq_k = 0.0f, dot_hk = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 hv = float4(*reinterpret_cast<device const bfloat4*>(hp + d));
        float4 kvv = float4(*reinterpret_cast<device const bfloat4*>(kp + d));
        float4 qv = float4(*reinterpret_cast<device const bfloat4*>(qw + d));
        float4 kwv = float4(*reinterpret_cast<device const bfloat4*>(kw + d));
        sq_h += dot(hv, hv);
        sq_k += dot(kvv, kvv);
        dot_hk += dot(hv * (qv * kwv), kvv);
    }
    threadgroup float s_h[8], s_k[8], s_d[8];
    uint sg = tid >> 5, lane = tid & 31u;
    float sh = simd_sum(sq_h), sk = simd_sum(sq_k), sd = simd_sum(dot_hk);
    if (lane == 0u) { s_h[sg] = sh; s_k[sg] = sk; s_d[sg] = sd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tk = 0.0f, td = 0.0f;
        for (uint i = 0u; i < 8u; ++i) { th += s_h[i]; tk += s_k[i]; td += s_d[i]; }
        float rstd = rsqrt(th / float(D) + P.eps) * rsqrt(tk / float(D) + P.eps);
        float dval = td * rstd * rsqrt(float(D));
        float mag = sqrt(max(abs(dval), P.clamp_val));
        float sgn_sqrt = (dval < 0.0f) ? -mag : mag;
        s_h[0] = 1.0f / (1.0f + exp(-sgn_sqrt));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = s_h[0];
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 hv = float4(*reinterpret_cast<device const bfloat4*>(hp + d));
        float4 vv = float4(*reinterpret_cast<device const bfloat4*>(vp + d));
        *reinterpret_cast<device bfloat4*>(hp + d) = bfloat4(hv + gate * vv);
    }
}

// ----------------------------------------------------------------------------
// 5. RoPE Apply (Forward & Inverse) + Slice/Gather Utilities
// ----------------------------------------------------------------------------
kernel void rope_apply(
    device bfloat*       X     [[buffer(0)]], // [M, H, D]
    device const float*  freqs [[buffer(1)]], // [max_seq, 64]
    constant RopeParams& P     [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]     // (pair 0..31, h, m)
) {
    uint pair = gid.x, h = gid.y, m = gid.z;
    if (pair >= (P.rope_dim >> 1) || h >= P.H || m >= P.M) return;
    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m * P.stride_pos);
    float c = freqs[ulong(pos) * P.rope_dim + 2u * pair];
    float s = freqs[ulong(pos) * P.rope_dim + 2u * pair + 1u];
    if (P.inverse != 0u) s = -s;
    ulong base = (ulong(m) * P.H + h) * P.D + (P.D - P.rope_dim) + 2u * pair;
    float x0 = float(X[base]), x1 = float(X[base + 1u]);
    X[base]      = bfloat(x0 * c - x1 * s);
    X[base + 1u] = bfloat(x0 * s + x1 * c);
}

kernel void copy_bf16_slice(
    device const bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint&       n   [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n) dst[tid] = src[tid];
}

kernel void copy_f32_slice(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n) dst[tid] = src[tid];
}

kernel void gather_bf16_rows(
    device const bfloat*   src     [[buffer(0)]],
    device const int*      row_ids [[buffer(1)]],
    device bfloat*         dst     [[buffer(2)]],
    constant GatherParams& P       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.y, k = gid.x * 4u;
    if (r >= P.V_short || k >= P.K) return;
    uint sr = uint(row_ids[r]);
    *reinterpret_cast<device uint2*>(dst + ulong(r) * P.K + k) =
        *reinterpret_cast<device const uint2*>(src + ulong(sr) * P.K + k);
}

// ============================================================================
// Coupled Hashed Gumbel-Max + min_p Exact GPU Sampler (Daliri et al. 2408.07978)
// Uses pure stateless hash(seed, global_pos, global_vocab_id) so target verify
// and DSpark drafts share identical Gumbel noise -> maximal coupling,
// 100% exact marginal multinomial distribution, zero CPU 129K-float scans!
// ============================================================================
inline uint lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float gumbel_noise_from_hash(uint row_seed, uint gid) {
    uint h = lowbias32(row_seed ^ gid);
    float u = clamp(float(h >> 8) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
    return -log(-log(u));
}

struct GumbelParams {
    uint  V;          // vocab length (129280 or shortlist_len)
    uint  M;          // number of rows (1..64) or step index for MTP
    float inv_T;      // 1.0 / temperature
    float minp_delta; // temperature * log(min_p), or -1e29f if min_p <= 0
    uint  seed_lo;
    uint  seed_hi;
    uint  base_pos;   // global output position of row 0 / step 0
    uint  use_sl;     // 1 if mapping through shortlist_ids
};

// Target verify / decode exact GPU Gumbel-Max + min_p sampler (M TGs x 256 threads)
kernel void logits_sample_gumbel_minp(
    device const float*    logits [[buffer(0)]],
    device int*            out_id [[buffer(1)]],
    constant GumbelParams& P      [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* row = logits + ulong(m) * P.V;
    const uint V = P.V;

    float cutoff = -1e29f;
    if (P.minp_delta > -1e20f) {
        float ml = -1e30f;
        for (uint i = tid; i < V; i += 256u) ml = max(ml, row[i]);
        ml = simd_max(ml);
        threadgroup float sm[8];
        if (lane == 0u) sm[sg] = ml;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm[lane] : -1e30f;
            v = simd_max(v);
            if (lane == 0u) sm[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff = sm[0] + P.minp_delta;
    }

    uint g = P.base_pos + ((P.use_sl > 0u && m >= P.use_sl) ? 1u : m);
    uint rseed = lowbias32(P.seed_lo ^ (g * 0x9E3779B9u) ^ P.seed_hi);
    float bv = -1e30f;
    int   bi = 0;
    for (uint i = tid; i < V; i += 256u) {
        float l = row[i];
        if (l >= cutoff) {
            float sc = l * P.inv_T + gumbel_noise_from_hash(rseed, i);
            if (sc > bv || (sc == bv && int(i) < bi)) { bv = sc; bi = int(i); }
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int   oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; int fi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > fv || (sv[j] == fv && si[j] < fi)) { fv = sv[j]; fi = si[j]; }
        }
        out_id[m] = fi;
    }
}

// ----------------------------------------------------------------------------
// Rank-K Orthogonal Residual Subspace Projection (Runtime Unbound Switch)
// Operates in-place on Hyper-Connection stream h[M, hc=4, D=5120] BF16:
//   h[m, c] <- h[m, c] - alpha * sum_{j=0}^{k-1} dot(U[j], h[m, c]) * U[j]
// Grid: (hc, M, 1), TG: (256, 1, 1) — each thread owns 5x bfloat4 (= 20 elems).
// ----------------------------------------------------------------------------
kernel void unbound_project_hc(
    device bfloat*       h [[buffer(0)]],
    device const float*  U [[buffer(1)]],
    constant UnboundParams& P [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint c = tg.x;
    const uint m = tg.y;
    if (c >= P.hc || m >= P.M || P.k == 0u || P.alpha <= 0.0f) return;

    const uint D = P.D; // 5120 = 256 * 4 * 5
    device bfloat* hrow = h + (ulong(m) * P.hc + c) * D;

    float4 hv[5];
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        hv[it] = float4(*reinterpret_cast<device const bfloat4*>(hrow + d));
    }

    threadgroup float sh_sg[8];
    threadgroup float sh_dot[8];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint k = min(P.k, 8u);

    for (uint j = 0u; j < k; ++j) {
        device const float* urow = U + ulong(j) * D;
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 5u; ++it) {
            uint d = (it * 256u + tid) * 4u;
            float4 uv = *reinterpret_cast<device const float4*>(urow + d);
            acc += dot(uv, hv[it]);
        }
        float s = simd_sum(acc);
        if (lane == 0u) sh_sg[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sh_sg[lane] : 0.0f;
            float tot = simd_sum(v);
            if (lane == 0u) sh_dot[j] = tot * P.alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 sub = float4(0.0f);
        for (uint j = 0u; j < k; ++j) {
            device const float* urow = U + ulong(j) * D;
            float4 uv = *reinterpret_cast<device const float4*>(urow + d);
            sub = fma(float4(sh_dot[j]), uv, sub);
        }
        *reinterpret_cast<device bfloat4*>(hrow + d) = bfloat4(hv[it] - sub);
    }
}
