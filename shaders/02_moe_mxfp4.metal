// ============================================================================
// dsx-metal — 02_moe_mxfp4.metal
// DeepSeek-V4.1-Flash-1214 MoE kernels (384 routed experts top-6, 128 MTP top-3):
//   - sqrt(softplus) + bias-only-for-topk + 1.5x scaling router
//   - M=1 coalesced MXFP4 W13+SwiGLU & fused W2+reduce+shared
//   - M=2..12 deduplicated expert GEMV (weights loaded ONCE per active expert)
//   - M>=13 grouped MXFP4 Metal 4.1 NAX (concurrent BM=32 + BM=16 tiles!)
//   - Mega-fused MoE reduce + HC post residual + next-layer RMSNorm
// ============================================================================

// Fast 256-entry packed-byte -> 2x FP4 float2 LUT (2 KB in L0 constant cache -> zero half casts, zero bit-shifts!)
constant float2 FP4_PAIR_F[256] = {
    float2( 0.0f, 0.0f), float2( 0.5f, 0.0f), float2( 1.0f, 0.0f), float2( 1.5f, 0.0f), float2( 2.0f, 0.0f), float2( 3.0f, 0.0f), float2( 4.0f, 0.0f), float2( 6.0f, 0.0f),
    float2(-0.0f, 0.0f), float2(-0.5f, 0.0f), float2(-1.0f, 0.0f), float2(-1.5f, 0.0f), float2(-2.0f, 0.0f), float2(-3.0f, 0.0f), float2(-4.0f, 0.0f), float2(-6.0f, 0.0f),
    float2( 0.0f, 0.5f), float2( 0.5f, 0.5f), float2( 1.0f, 0.5f), float2( 1.5f, 0.5f), float2( 2.0f, 0.5f), float2( 3.0f, 0.5f), float2( 4.0f, 0.5f), float2( 6.0f, 0.5f),
    float2(-0.0f, 0.5f), float2(-0.5f, 0.5f), float2(-1.0f, 0.5f), float2(-1.5f, 0.5f), float2(-2.0f, 0.5f), float2(-3.0f, 0.5f), float2(-4.0f, 0.5f), float2(-6.0f, 0.5f),
    float2( 0.0f, 1.0f), float2( 0.5f, 1.0f), float2( 1.0f, 1.0f), float2( 1.5f, 1.0f), float2( 2.0f, 1.0f), float2( 3.0f, 1.0f), float2( 4.0f, 1.0f), float2( 6.0f, 1.0f),
    float2(-0.0f, 1.0f), float2(-0.5f, 1.0f), float2(-1.0f, 1.0f), float2(-1.5f, 1.0f), float2(-2.0f, 1.0f), float2(-3.0f, 1.0f), float2(-4.0f, 1.0f), float2(-6.0f, 1.0f),
    float2( 0.0f, 1.5f), float2( 0.5f, 1.5f), float2( 1.0f, 1.5f), float2( 1.5f, 1.5f), float2( 2.0f, 1.5f), float2( 3.0f, 1.5f), float2( 4.0f, 1.5f), float2( 6.0f, 1.5f),
    float2(-0.0f, 1.5f), float2(-0.5f, 1.5f), float2(-1.0f, 1.5f), float2(-1.5f, 1.5f), float2(-2.0f, 1.5f), float2(-3.0f, 1.5f), float2(-4.0f, 1.5f), float2(-6.0f, 1.5f),
    float2( 0.0f, 2.0f), float2( 0.5f, 2.0f), float2( 1.0f, 2.0f), float2( 1.5f, 2.0f), float2( 2.0f, 2.0f), float2( 3.0f, 2.0f), float2( 4.0f, 2.0f), float2( 6.0f, 2.0f),
    float2(-0.0f, 2.0f), float2(-0.5f, 2.0f), float2(-1.0f, 2.0f), float2(-1.5f, 2.0f), float2(-2.0f, 2.0f), float2(-3.0f, 2.0f), float2(-4.0f, 2.0f), float2(-6.0f, 2.0f),
    float2( 0.0f, 3.0f), float2( 0.5f, 3.0f), float2( 1.0f, 3.0f), float2( 1.5f, 3.0f), float2( 2.0f, 3.0f), float2( 3.0f, 3.0f), float2( 4.0f, 3.0f), float2( 6.0f, 3.0f),
    float2(-0.0f, 3.0f), float2(-0.5f, 3.0f), float2(-1.0f, 3.0f), float2(-1.5f, 3.0f), float2(-2.0f, 3.0f), float2(-3.0f, 3.0f), float2(-4.0f, 3.0f), float2(-6.0f, 3.0f),
    float2( 0.0f, 4.0f), float2( 0.5f, 4.0f), float2( 1.0f, 4.0f), float2( 1.5f, 4.0f), float2( 2.0f, 4.0f), float2( 3.0f, 4.0f), float2( 4.0f, 4.0f), float2( 6.0f, 4.0f),
    float2(-0.0f, 4.0f), float2(-0.5f, 4.0f), float2(-1.0f, 4.0f), float2(-1.5f, 4.0f), float2(-2.0f, 4.0f), float2(-3.0f, 4.0f), float2(-4.0f, 4.0f), float2(-6.0f, 4.0f),
    float2( 0.0f, 6.0f), float2( 0.5f, 6.0f), float2( 1.0f, 6.0f), float2( 1.5f, 6.0f), float2( 2.0f, 6.0f), float2( 3.0f, 6.0f), float2( 4.0f, 6.0f), float2( 6.0f, 6.0f),
    float2(-0.0f, 6.0f), float2(-0.5f, 6.0f), float2(-1.0f, 6.0f), float2(-1.5f, 6.0f), float2(-2.0f, 6.0f), float2(-3.0f, 6.0f), float2(-4.0f, 6.0f), float2(-6.0f, 6.0f),
    float2( 0.0f,-0.0f), float2( 0.5f,-0.0f), float2( 1.0f,-0.0f), float2( 1.5f,-0.0f), float2( 2.0f,-0.0f), float2( 3.0f,-0.0f), float2( 4.0f,-0.0f), float2( 6.0f,-0.0f),
    float2(-0.0f,-0.0f), float2(-0.5f,-0.0f), float2(-1.0f,-0.0f), float2(-1.5f,-0.0f), float2(-2.0f,-0.0f), float2(-3.0f,-0.0f), float2(-4.0f,-0.0f), float2(-6.0f,-0.0f),
    float2( 0.0f,-0.5f), float2( 0.5f,-0.5f), float2( 1.0f,-0.5f), float2( 1.5f,-0.5f), float2( 2.0f,-0.5f), float2( 3.0f,-0.5f), float2( 4.0f,-0.5f), float2( 6.0f,-0.5f),
    float2(-0.0f,-0.5f), float2(-0.5f,-0.5f), float2(-1.0f,-0.5f), float2(-1.5f,-0.5f), float2(-2.0f,-0.5f), float2(-3.0f,-0.5f), float2(-4.0f,-0.5f), float2(-6.0f,-0.5f),
    float2( 0.0f,-1.0f), float2( 0.5f,-1.0f), float2( 1.0f,-1.0f), float2( 1.5f,-1.0f), float2( 2.0f,-1.0f), float2( 3.0f,-1.0f), float2( 4.0f,-1.0f), float2( 6.0f,-1.0f),
    float2(-0.0f,-1.0f), float2(-0.5f,-1.0f), float2(-1.0f,-1.0f), float2(-1.5f,-1.0f), float2(-2.0f,-1.0f), float2(-3.0f,-1.0f), float2(-4.0f,-1.0f), float2(-6.0f,-1.0f),
    float2( 0.0f,-1.5f), float2( 0.5f,-1.5f), float2( 1.0f,-1.5f), float2( 1.5f,-1.5f), float2( 2.0f,-1.5f), float2( 3.0f,-1.5f), float2( 4.0f,-1.5f), float2( 6.0f,-1.5f),
    float2(-0.0f,-1.5f), float2(-0.5f,-1.5f), float2(-1.0f,-1.5f), float2(-1.5f,-1.5f), float2(-2.0f,-1.5f), float2(-3.0f,-1.5f), float2(-4.0f,-1.5f), float2(-6.0f,-1.5f),
    float2( 0.0f,-2.0f), float2( 0.5f,-2.0f), float2( 1.0f,-2.0f), float2( 1.5f,-2.0f), float2( 2.0f,-2.0f), float2( 3.0f,-2.0f), float2( 4.0f,-2.0f), float2( 6.0f,-2.0f),
    float2(-0.0f,-2.0f), float2(-0.5f,-2.0f), float2(-1.0f,-2.0f), float2(-1.5f,-2.0f), float2(-2.0f,-2.0f), float2(-3.0f,-2.0f), float2(-4.0f,-2.0f), float2(-6.0f,-2.0f),
    float2( 0.0f,-3.0f), float2( 0.5f,-3.0f), float2( 1.0f,-3.0f), float2( 1.5f,-3.0f), float2( 2.0f,-3.0f), float2( 3.0f,-3.0f), float2( 4.0f,-3.0f), float2( 6.0f,-3.0f),
    float2(-0.0f,-3.0f), float2(-0.5f,-3.0f), float2(-1.0f,-3.0f), float2(-1.5f,-3.0f), float2(-2.0f,-3.0f), float2(-3.0f,-3.0f), float2(-4.0f,-3.0f), float2(-6.0f,-3.0f),
    float2( 0.0f,-4.0f), float2( 0.5f,-4.0f), float2( 1.0f,-4.0f), float2( 1.5f,-4.0f), float2( 2.0f,-4.0f), float2( 3.0f,-4.0f), float2( 4.0f,-4.0f), float2( 6.0f,-4.0f),
    float2(-0.0f,-4.0f), float2(-0.5f,-4.0f), float2(-1.0f,-4.0f), float2(-1.5f,-4.0f), float2(-2.0f,-4.0f), float2(-3.0f,-4.0f), float2(-4.0f,-4.0f), float2(-6.0f,-4.0f),
    float2( 0.0f,-6.0f), float2( 0.5f,-6.0f), float2( 1.0f,-6.0f), float2( 1.5f,-6.0f), float2( 2.0f,-6.0f), float2( 3.0f,-6.0f), float2( 4.0f,-6.0f), float2( 6.0f,-6.0f),
    float2(-0.0f,-6.0f), float2(-0.5f,-6.0f), float2(-1.0f,-6.0f), float2(-1.5f,-6.0f), float2(-2.0f,-6.0f), float2(-3.0f,-6.0f), float2(-4.0f,-6.0f), float2(-6.0f,-6.0f)
};

inline bfloat4 fp4x4_bf(ushort u) {
    return bfloat4(float4(FP4_PAIR_F[u & 0xFFu], FP4_PAIR_F[u >> 8]));
}

// ----------------------------------------------------------------------------
// 1. Router Gate Scores (1-pass Multi-M M=1..12: reads gate_w ONCE!)
// ----------------------------------------------------------------------------
kernel void moe_gate_scores_multi(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device float*        scores [[buffer(2)]],
    constant MoeGateParams& P   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint e = tg * 4u + sg;
    if (e >= P.E) return;
    const uint M = min(P.M, 12u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(e) * K;
    float acc[12];
    #pragma unroll
    for (uint m = 0u; m < 12u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        for (uint m = 0u; m < M; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float logit = simd_sum(acc[m]);
        if (lane == 0u) {
            float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
            scores[ulong(m) * P.E + e] = sqrt(max(sp, 0.0f));
        }
    }
}

// Top-k selection (M=1 and prefill M>=13; 1 TG of 32T per token; supports vision bias_vl!)
kernel void moe_gate_select_topk(
    device const float* scores   [[buffer(0)]],
    device const float* bias     [[buffer(1)]],
    device uint*        pair_tok [[buffer(2)]],
    device uint*        pair_exp [[buffer(3)]],
    device float*       pair_w   [[buffer(4)]],
    constant MoeGateParams& P    [[buffer(5)]],
    device const float* bias_vl  [[buffer(6)]],
    device const uchar* img_mask [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    threadgroup float b_arr[384];
    device const float* sc = scores + ulong(m) * P.E;
    device const float* cur_bias = (img_mask[m] != 0u) ? bias_vl : bias;
    for (uint e = lane; e < P.E; e += 32u) b_arr[e] = sc[e] + cur_bias[e];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint top_e[6];
    float top_s[6];
    for (uint k = 0u; k < P.topk; ++k) {
        float best_b = -1e30f; uint best_e = 0u;
        for (uint e = lane; e < P.E; e += 32u) {
            float v = b_arr[e];
            if (v > best_b) { best_b = v; best_e = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ob = simd_shuffle_down(best_b, off);
            uint  oe = simd_shuffle_down(best_e, off);
            if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
        }
        best_e = simd_broadcast(best_e, 0u);
        if (lane == 0u) {
            top_e[k] = best_e;
            top_s[k] = sc[best_e];
            b_arr[best_e] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        bool keep[6];
        float denom = 1e-20f;
        uint min_rk = (P.swift_thresh >= 0.78f) ? 3u : 4u;
        for (uint k = 0u; k < P.topk; ++k) {
            bool k_ok = true;
            // Protect anchor token m == 0 when verifying/decoding (M <= 128) so M=1 & BurstEdit anchor match exact Top-6!
            if ((m > 0u || P.M > 128u) && P.swift_thresh > 0.0f && P.topk == 6u && k >= min_rk && top_s[k] < P.swift_thresh * top_s[0]) {
                k_ok = false;
            }
            keep[k] = k_ok;
            if (k_ok) denom += top_s[k];
        }
        for (uint k = 0u; k < P.topk; ++k) {
            uint pid = m * P.topk + k;
            pair_tok[pid] = m;
            if (keep[k]) {
                pair_exp[pid] = top_e[k];
                pair_w[pid]   = (top_s[k] / denom) * P.route_scale;
            } else {
                pair_exp[pid] = 0xFFFFFFFFu;
                pair_w[pid]   = 0.0f;
            }
        }
    }
}

// Fused Top-k + Dedup + Verify-Consensus Singleton-Tail Swift Pruning + Indirect Dispatch (M=2..12)
kernel void moe_gate_select_and_dedup(
    device const float* scores      [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device DedupExp*    dedup       [[buffer(2)]],
    device uint*        ind_w13     [[buffer(3)]],
    device uint*        ind_w2      [[buffer(4)]],
    constant MoeGateParams& P       [[buffer(5)]],
    device uint*        pair_active [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float b_all[12 * 384];
    threadgroup uint  tg_exp[72];
    threadgroup float tg_s[72];
    threadgroup float tg_s0[12];
    threadgroup uint  u_exp[72], u_cnt[72], p_slot[72], p_keep[72], slot_map[72];
    threadgroup float tok_denom[12];

    if (m < P.M) {
        device const float* sc = scores + ulong(m) * P.E;
        threadgroup float* b_arr = b_all + m * 384u;
        for (uint e = lane; e < P.E; e += 32u) b_arr[e] = sc[e] + bias[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint top_e[6];
        float top_s[6];
        for (uint k = 0u; k < P.topk; ++k) {
            float best_b = -1e30f; uint best_e = 0u;
            for (uint e = lane; e < P.E; e += 32u) {
                float v = b_arr[e];
                if (v > best_b) { best_b = v; best_e = e; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ob = simd_shuffle_down(best_b, off);
                uint  oe = simd_shuffle_down(best_e, off);
                if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
            }
            best_e = simd_broadcast(best_e, 0u);
            if (lane == 0u) {
                top_e[k] = best_e;
                top_s[k] = sc[best_e];
                b_arr[best_e] = -1e30f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            tg_s0[m] = top_s[0];
            for (uint k = 0u; k < P.topk; ++k) {
                uint pid = m * P.topk + k;
                tg_exp[pid] = top_e[k];
                tg_s[pid]   = top_s[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m == 0u && lane == 0u) {
        uint npairs = P.M * P.topk;
        uint n_uniq = 0u;
        uint out_uniq = 0u;
        for (uint t = 0u; t < P.M; ++t) tok_denom[t] = 1e-20f;

        if (P.safe_draft_k > 0u && P.topk == 6u) {
            // Distance-Decaying SafeHighK + FREE Union Reuse (+ optional Score Floor for >=200):
            // - Phase 2a: Anchor t==0 ALWAYS commits 100% exact Top-6 (zero KV poisoning!).
            //   Draft tokens t>=1 commit distance-decaying top-req experts into the batch union;
            //   tree alt leaves (t >= P.tree_trunk) run at depth=1 for high branch accuracy.
            //   In score-gated mode (>=200), also commits any expert with score >= 0.85 * s0!
            // - Phase 2b: Every token gets ALL of its Top-6 experts already in the union FOR FREE!
            const bool floor3      = (P.safe_draft_k >= 210u);
            const bool score_gated = (P.safe_draft_k >= 200u);
            const bool decay_mode  = (P.safe_draft_k >= 100u);
            const uint base_k = floor3 ? (P.safe_draft_k - 210u)
                              : (score_gated ? (P.safe_draft_k - 200u)
                              : (decay_mode ? (P.safe_draft_k - 100u) : P.safe_draft_k));
            const uint dk = min(base_k, P.topk);
            const uint min_req = floor3 ? 3u : 1u;
            for (uint t = 0u; t < P.M; ++t) {
                uint req = P.topk;
                if (t > 0u) {
                    if (decay_mode) {
                        uint depth = (P.tree_trunk > 0u && t >= P.tree_trunk) ? 1u : t;
                        uint drop  = min(depth - 1u, 2u);
                        req = max((dk > drop) ? (dk - drop) : 1u, min_req);
                    } else {
                        req = dk;
                    }
                }
                float s_floor = score_gated ? (0.85f * tg_s0[t]) : 1e30f;
                for (uint k = 0u; k < P.topk; ++k) {
                    if (k >= req && tg_s[t * P.topk + k] < s_floor) continue;
                    uint e = tg_exp[t * P.topk + k];
                    uint slot = out_uniq;
                    for (uint j = 0u; j < out_uniq; ++j) if (dedup[j].exp_id == e) { slot = j; break; }
                    if (slot == out_uniq) {
                        dedup[out_uniq].exp_id = e;
                        dedup[out_uniq].count = 0u;
                        ++out_uniq;
                    }
                }
            }
            for (uint i = 0u; i < npairs; ++i) {
                uint t = i / P.topk;
                uint e = tg_exp[i];
                uint ds = 0xFFFFFFFFu;
                for (uint j = 0u; j < out_uniq; ++j) if (dedup[j].exp_id == e) { ds = j; break; }
                p_slot[i] = ds;
                uint keep = (ds != 0xFFFFFFFFu) ? 1u : 0u;
                p_keep[i] = keep;
                pair_active[i] = keep;
                if (keep != 0u) tok_denom[t] += tg_s[i];
            }
            for (uint i = 0u; i < npairs; ++i) {
                if (p_keep[i] == 0u) continue;
                uint ds = p_slot[i];
                uint c = dedup[ds].count;
                if (c < 12u) {
                    uint t = i / P.topk;
                    dedup[ds].tok[c]     = t;
                    dedup[ds].pair_id[c] = i;
                    dedup[ds].w[c]       = (tg_s[i] / tok_denom[t]) * P.route_scale;
                    dedup[ds].count      = c + 1u;
                }
            }
        } else {
            for (uint i = 0u; i < npairs; ++i) {
                uint e = tg_exp[i];
                uint slot = n_uniq;
                for (uint j = 0u; j < n_uniq; ++j) if (u_exp[j] == e) { slot = j; break; }
                if (slot == n_uniq) {
                    u_exp[slot] = e;
                    u_cnt[slot] = 0u;
                    ++n_uniq;
                }
                p_slot[i] = slot;
                u_cnt[slot] += 1u;
            }

            // Verify-Consensus Singleton-Tail Swift Pruning (fallback when safe_draft_k == 0):
            uint min_rk = (P.swift_thresh >= 1.02f) ? 2u : ((P.swift_thresh >= 0.78f) ? 3u : 4u);
            for (uint i = 0u; i < npairs; ++i) {
                uint t = i / P.topk;
                uint rk = i - t * P.topk;
                uint keep = 1u;
                if (t > 0u && P.swift_thresh > 0.0f && P.topk == 6u && rk >= min_rk && u_cnt[p_slot[i]] == 1u
                    && tg_s[i] < P.swift_thresh * tg_s0[t]) {
                    keep = 0u;
                }
                p_keep[i] = keep;
                pair_active[i] = keep;
                if (keep != 0u) tok_denom[t] += tg_s[i];
            }

            // Compact kept unique experts into dedup[0..out_uniq-1]
            for (uint j = 0u; j < n_uniq; ++j) slot_map[j] = 0xFFFFFFFFu;
            for (uint i = 0u; i < npairs; ++i) {
                if (p_keep[i] == 0u) continue;
                uint s = p_slot[i];
                uint ds = slot_map[s];
                if (ds == 0xFFFFFFFFu) {
                    ds = out_uniq++;
                    slot_map[s] = ds;
                    dedup[ds].exp_id = u_exp[s];
                    dedup[ds].count = 0u;
                }
                uint c = dedup[ds].count;
                if (c < 12u) {
                    uint t = i / P.topk;
                    dedup[ds].tok[c]     = t;
                    dedup[ds].pair_id[c] = i;
                    dedup[ds].w[c]       = (tg_s[i] / tok_denom[t]) * P.route_scale;
                    dedup[ds].count      = c + 1u;
                }
            }
        }
        ind_w13[0] = (2304u + 7u) / 8u; ind_w13[1] = out_uniq; ind_w13[2] = 1u;
        ind_w13[3] = 2304u / 32u;       ind_w13[4] = out_uniq; ind_w13[5] = 1u;
        ind_w2[0]  = (5120u + 7u) / 8u; ind_w2[1]  = out_uniq; ind_w2[2]  = 1u;
    }
}

// ----------------------------------------------------------------------------
// 2. M=1 Decode MXFP4 MoE W13+SwiGLU & Fused W2+Reduce+Shared (80-core saturated!)
// ----------------------------------------------------------------------------
// Grid: (ceil(2304/8), topk, 1), TG: (128, 1, 1) -> 1728 TGs (21.6 TGs/core on M5 Ultra!)
kernel void mxfp4_moe_w13_swiglu_m1(
    device const bfloat* X        [[buffer(0)]],
    device const uchar*  W1       [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*  W3       [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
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
    const uint tok    = pair_tok[pid];
    const float rw    = pair_w[pid];
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);

    device const bfloat* xp = X + ulong(tok) * K;
    device const uchar* w1_0 = W1 + ew + ulong(row0) * Kh;
    device const uchar* w1_1 = W1 + ew + ulong(r1)   * Kh;
    device const uchar* s1_0 = S1 + es + ulong(row0) * Kb;
    device const uchar* s1_1 = S1 + es + ulong(r1)   * Kb;
    device const uchar* w3_0 = W3 + ew + ulong(row0) * Kh;
    device const uchar* w3_1 = W3 + ew + ulong(r1)   * Kh;
    device const uchar* s3_0 = S3 + es + ulong(row0) * Kb;
    device const uchar* s3_1 = S3 + es + ulong(r1)   * Kb;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
            g0 += (dot(xlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(xhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s1_0[sb]);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
            g1 += (dot(xlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(xhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s1_1[sb]);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
            u0 += (dot(xlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(xhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s3_0[sb]);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
            u1 += (dot(xlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(xhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s3_1[sb]);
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

// M=1 Fused W2 + Top-6 Reduction + Shared Add
// Grid: (ceil(5120/8), 1, 1), TG: (128, 1, 1) -> 640 TGs (8 TGs/core on M5 Ultra!)
kernel void mxfp4_moe_w2_reduce_add_shared_m1(
    device const bfloat* mid      [[buffer(0)]],
    device const uchar*  W2       [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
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
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const uint r1 = min(row0 + 1u, P.N - 1u);

    float a0 = 0.0f, a1 = 0.0f;
    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint e_i = 0u; e_i < P.topk; ++e_i) {
        uint pid = m * P.topk + e_i;
        uint exp_id = pair_exp[pid];
        if (exp_id == 0xFFFFFFFFu) continue;
        ulong ew = ulong(exp_id) * ulong(P.N) * Kh;
        ulong es = ulong(exp_id) * ulong(P.N) * Kb;
        device const bfloat* mp = mid + ulong(pid) * K;
        device const uchar* w0 = W2 + ew + ulong(row0) * Kh;
        device const uchar* w1 = W2 + ew + ulong(r1)   * Kh;
        device const uchar* s0 = S2 + es + ulong(row0) * Kb;
        device const uchar* s1 = S2 + es + ulong(r1)   * Kb;
        for (uint kb = 0u; kb < K; kb += 256u) {
            uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
            float4 mlo = float4(*reinterpret_cast<device const bfloat4*>(mp + k));
            float4 mhi = float4(*reinterpret_cast<device const bfloat4*>(mp + k + 4u));
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w0 + bo);
                a0 += (dot(mlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(mhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s0[sb]);
            }
            {
                uchar4 q = *reinterpret_cast<device const uchar4*>(w1 + bo);
                a1 += (dot(mlo, float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y])) + dot(mhi, float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]))) * decode_e8m0(s1[sb]);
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

// ----------------------------------------------------------------------------
// 3. M=2..12 Deduplicated MXFP4 MoE W13 & W2 (weights loaded ONCE per expert!)
// ----------------------------------------------------------------------------
template <uint CNT>
inline void mxfp4_w13_dedup_1row(
    device const bfloat* X,
    device const uchar* w1, device const uchar* s1,
    device const uchar* w3, device const uchar* s3,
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

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + bo);
        uchar4 q3 = *reinterpret_cast<device const uchar4*>(w3 + bo);
        float sc1 = decode_e8m0(s1[sb]), sc3 = decode_e8m0(s3[sb]);
        float4 w1a = float4(FP4_PAIR_F[q1.x], FP4_PAIR_F[q1.y]) * sc1;
        float4 w1b = float4(FP4_PAIR_F[q1.z], FP4_PAIR_F[q1.w]) * sc1;
        float4 w3a = float4(FP4_PAIR_F[q3.x], FP4_PAIR_F[q3.y]) * sc3;
        float4 w3b = float4(FP4_PAIR_F[q3.z], FP4_PAIR_F[q3.w]) * sc3;
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp[c] + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 4u));
            g[c] += dot(xlo, w1a) + dot(xhi, w1b);
            u[c] += dot(xlo, w3a) + dot(xhi, w3b);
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
inline void mxfp4_w13_dedup_2row(
    device const bfloat* X,
    device const uchar* w1_0, device const uchar* w1_1,
    device const uchar* s1_0, device const uchar* s1_1,
    device const uchar* w3_0, device const uchar* w3_1,
    device const uchar* s3_0, device const uchar* s3_1,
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

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        float4 xlo[CNT], xhi[CNT];
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            xlo[c] = float4(*reinterpret_cast<device const bfloat4*>(xp[c] + k));
            xhi[c] = float4(*reinterpret_cast<device const bfloat4*>(xp[c] + k + 4u));
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_0 + bo);
            float sc = decode_e8m0(s1_0[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) g0[c] += dot(xlo[c], wa) + dot(xhi[c], wb);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_1 + bo);
            float sc = decode_e8m0(s1_1[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) g1[c] += dot(xlo[c], wa) + dot(xhi[c], wb);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_0 + bo);
            float sc = decode_e8m0(s3_0[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) u0[c] += dot(xlo[c], wa) + dot(xhi[c], wb);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_1 + bo);
            float sc = decode_e8m0(s3_1[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) u1[c] += dot(xlo[c], wa) + dot(xhi[c], wb);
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

kernel void mxfp4_moe_w13_dedup(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);
    device const uchar* w1_0 = W1 + ew + ulong(row0)*Kh, *w1_1 = W1 + ew + ulong(r1)*Kh;
    device const uchar* s1_0 = S1 + es + ulong(row0)*Kb, *s1_1 = S1 + es + ulong(r1)*Kb;
    device const uchar* w3_0 = W3 + ew + ulong(row0)*Kh, *w3_1 = W3 + ew + ulong(r1)*Kh;
    device const uchar* s3_0 = S3 + es + ulong(row0)*Kb, *s3_1 = S3 + es + ulong(r1)*Kb;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u) {
            mxfp4_w13_dedup_1row<8>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) mxfp4_w13_dedup_1row<8>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            off += 8u; rem -= 8u;
        } else if (rem == 7u) {
            mxfp4_w13_dedup_1row<7>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) mxfp4_w13_dedup_1row<7>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 6u) {
            mxfp4_w13_dedup_1row<6>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) mxfp4_w13_dedup_1row<6>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 5u) {
            mxfp4_w13_dedup_1row<5>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,row0,lane);
            if (row0 + 1u < P.N) mxfp4_w13_dedup_1row<5>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,lane);
            break;
        } else if (rem == 4u) { mxfp4_w13_dedup_2row<4>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else if (rem == 3u)   { mxfp4_w13_dedup_2row<3>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else if (rem == 2u)   { mxfp4_w13_dedup_2row<2>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
        else                  { mxfp4_w13_dedup_2row<1>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row0,lane); break; }
    }
}

template <uint CNT>
inline void mxfp4_w2_dedup_2row(
    device const bfloat* mid,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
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

    const uint lk = lane * 8u, lb = lane * 4u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk, bo = (kb >> 1) + lb, sb = (kb >> 5) + lsb;
        float4 mlo[CNT], mhi[CNT];
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            mlo[c] = float4(*reinterpret_cast<device const bfloat4*>(mp[c] + k));
            mhi[c] = float4(*reinterpret_cast<device const bfloat4*>(mp[c] + k + 4u));
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w0 + bo);
            float sc = decode_e8m0(s0[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) a0[c] += dot(mlo[c], wa) + dot(mhi[c], wb);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1 + bo);
            float sc = decode_e8m0(s1[sb]);
            float4 wa = float4(FP4_PAIR_F[q.x], FP4_PAIR_F[q.y]) * sc;
            float4 wb = float4(FP4_PAIR_F[q.z], FP4_PAIR_F[q.w]) * sc;
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) a1[c] += dot(mlo[c], wa) + dot(mhi[c], wb);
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

kernel void mxfp4_moe_w2_dedup(
    device const bfloat*   mid   [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Out   [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r1 = min(row0 + 1u, P.N - 1u);
    device const uchar* w0 = W2 + ew + ulong(row0)*Kh, *w1 = W2 + ew + ulong(r1)*Kh;
    device const uchar* s0 = S2 + es + ulong(row0)*Kb, *s1 = S2 + es + ulong(r1)*Kb;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u)      { mxfp4_w2_dedup_2row<8>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); off += 8u; rem -= 8u; }
        else if (rem == 7u) { mxfp4_w2_dedup_2row<7>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 6u) { mxfp4_w2_dedup_2row<6>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 5u) { mxfp4_w2_dedup_2row<5>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 4u) { mxfp4_w2_dedup_2row<4>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 3u) { mxfp4_w2_dedup_2row<3>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else if (rem == 2u) { mxfp4_w2_dedup_2row<2>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
        else                { mxfp4_w2_dedup_2row<1>(mid,w0,w1,s0,s1,D,off,Out,P,row0,lane); break; }
    }
}

// ----------------------------------------------------------------------------
// 4. Mega-Fused MoE Reduce + HC Post Residual (+ Next-Layer RMSNorm)
// ----------------------------------------------------------------------------
kernel void moe_reduce_hc_post_rms_pre_norm(
    device const bfloat* pair_out   [[buffer(0)]],
    device const bfloat* shared_y   [[buffer(1)]],
    device const bfloat* residual   [[buffer(2)]],
    device const float*  post_mix   [[buffer(3)]],
    device const float*  comb_mix   [[buffer(4)]],
    device const float*  next_pre   [[buffer(5)]],
    device const bfloat* next_nw    [[buffer(6)]],
    device bfloat*       out_h      [[buffer(7)]],
    device float*        out_invrms [[buffer(8)]],
    device bfloat*       out_x      [[buffer(9)]],
    constant MoeHcFusedParams& P    [[buffer(10)]],
    device const uint*   pair_active [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint active_mask = 0u;
    for (uint k = 0u; k < P.topk; ++k) {
        if (pair_active[m * P.topk + k] != 0u) active_mask |= (1u << k);
    }
    const uint D = P.D;
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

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

    float4 x_cache[5];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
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

kernel void moe_reduce_hc_post_residual(
    device const bfloat* pair_out [[buffer(0)]],
    device const bfloat* shared_y [[buffer(1)]],
    device const bfloat* residual [[buffer(2)]],
    device const float*  post_mix [[buffer(3)]],
    device const float*  comb_mix [[buffer(4)]],
    device bfloat*       out_h    [[buffer(5)]],
    constant MoeHcFusedParams& P  [[buffer(6)]],
    device const uint*   pair_active [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (m >= P.M || d >= P.D) return;
    const uint D = P.D;
    float s = float(shared_y[ulong(m) * D + d]);
    ulong pbase = ulong(m * P.topk) * D + d;
    for (uint k = 0u; k < P.topk; ++k)
        if (pair_active[m * P.topk + k] != 0u) s += float(pair_out[pbase + ulong(k) * D]);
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

// ----------------------------------------------------------------------------
// 5. Prefill Grouped MXFP4 MoE (M >= 13): Dual BM=32 + BM=16 Metal 4.1 NAX!
// ----------------------------------------------------------------------------
kernel void moe_build_buckets_and_tiles(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]], // [0..2]=BM32, [3..5]=BM16
    device uint*        ind_w2     [[buffer(9)]], // [0..2]=BM32 covering ALL
    constant MoeParams& P          [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, nt32 = 0u, nt16 = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            uint off = 0u;
            while (off + 32u <= c) { tiles32[nt32++] = MoeTile{e, acc + off, 32u, 0u}; off += 32u; }
            uint rem = c - off;
            if (rem > 16u)     tiles32[nt32++] = MoeTile{e, acc + off, rem, 0u};
            else if (rem > 0u) tiles16[nt16++] = MoeTile{e, acc + off, rem, 0u};
            acc += c;
        }
        for (uint k = 0u; k < nt16; ++k) tiles32[nt32 + k] = tiles16[k];
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt32;        ind_w13[2] = 1u;
        ind_w13[3] = (2304u + 63u) / 64u; ind_w13[4] = nt16;        ind_w13[5] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt32 + nt16; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint s = atomic_fetch_add_explicit(&cursors[pair_exp[p]], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[p]; sorted_w[s] = pair_w[p]; pair_to_s[p] = s;
    }
}

template <int BM>
inline void mxfp4_grouped_w13_swiglu_nax_impl(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device const uint* sorted_tok, device const float* sorted_w,
    device const MoeTile* tiles, device bfloat* Out,
    constant MoeParams& P, threadgroup float* scratch, threadgroup uint* tok_ids,
    uint tid, uint2 tg
) {
    constexpr int BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    if (tid < tile.count) tok_ids[tid] = sorted_tok[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    const uint b_row = tid >> 1, b_hi = tid & 1u, b_col = b_hi * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        if (BM == 32) {
            uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
            threadgroup bfloat* da = As + a_row * BK + a_col;
            if (a_row < tile.count) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X + ulong(tok_ids[a_row]) * K + kb + a_col);
            else                    *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
        } else {
            uint a_row = tid >> 3, a_col = (tid & 7u) * 4u;
            threadgroup bfloat* da = As + a_row * BK + a_col;
            if (a_row < tile.count) *reinterpret_cast<threadgroup uint2*>(da) = *reinterpret_cast<device const uint2*>(X + ulong(tok_ids[a_row]) * K + kb + a_col);
            else                    *reinterpret_cast<threadgroup uint2*>(da) = uint2(0);
        }

        threadgroup bfloat* d1 = Bs1 + b_row * BK + b_col;
        threadgroup bfloat* d3 = Bs3 + b_row * BK + b_col;
        if (gn < P.N) {
            ulong so = es + ulong(gn) * Kb + (kb >> 5);
            ulong wo = ew + ulong(gn) * Kh + (kb >> 1) + b_hi * 8u;
            bfloat sc1 = decode_e8m0_bf(S1[so]), sc3 = decode_e8m0_bf(S3[so]);
            ushort4 v1 = *reinterpret_cast<device const ushort4*>(W1 + wo);
            ushort4 v3 = *reinterpret_cast<device const ushort4*>(W3 + wo);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = fp4x4_bf(v1.x) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = fp4x4_bf(v1.y) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = fp4x4_bf(v1.z) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = fp4x4_bf(v1.w) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = fp4x4_bf(v3.x) * sc3;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = fp4x4_bf(v3.y) * sc3;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = fp4x4_bf(v3.z) * sc3;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = fp4x4_bf(v3.w) * sc3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) {
        float g = c1[i], u = c3[i];
        if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
        c1[i] = (g / (1.0f + exp(-g))) * u;
    }
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c1.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx] * rw);
        }
    }
}

kernel void mxfp4_grouped_w13_swiglu_nax_32(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]], device const float* sorted_w [[buffer(6)]],
    device const MoeTile* tiles [[buffer(7)]], device bfloat* Out [[buffer(8)]],
    constant MoeParams& P [[buffer(9)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float scratch[2560]; threadgroup uint tok_ids[32]; mxfp4_grouped_w13_swiglu_nax_impl<32>(X, W1, S1, W3, S3, sorted_tok, sorted_w, tiles, Out, P, scratch, tok_ids, tid, tg); }

kernel void mxfp4_grouped_w13_swiglu_nax_16(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint* sorted_tok [[buffer(5)]], device const float* sorted_w [[buffer(6)]],
    device const MoeTile* tiles [[buffer(7)]], device bfloat* Out [[buffer(8)]],
    constant MoeParams& P [[buffer(9)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float scratch[2560]; threadgroup uint tok_ids[16]; mxfp4_grouped_w13_swiglu_nax_impl<16>(X, W1, S1, W3, S3, sorted_tok, sorted_w, tiles, Out, P, scratch, tok_ids, tid, tg); }

kernel void mxfp4_grouped_w2_nax_32(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup bfloat scratch[3072]; // 6 KB: As(2KB)+Bs(4KB); Cs(4KB)
    threadgroup bfloat* As = scratch;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_hi = tid & 1u, b_col = b_hi * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (a_row < tile.count) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(Mid + ulong(tile.start + a_row) * K + kb + a_col);
        else                    *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);

        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            bfloat sc = decode_e8m0_bf(S2[es + ulong(gn) * Kb + (kb >> 5)]);
            ushort4 v = *reinterpret_cast<device const ushort4*>(W2 + ew + ulong(gn) * Kh + (kb >> 1) + b_hi * 8u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp4x4_bf(v.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp4x4_bf(v.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp4x4_bf(v.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp4x4_bf(v.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = scratch[idx];
    }
}

kernel void moe_unpermute_add_shared(
    device const bfloat* sorted_out [[buffer(0)]],
    device const uint*   pair_to_s  [[buffer(1)]],
    device const bfloat* shared_y   [[buffer(2)]],
    device bfloat*       Out        [[buffer(3)]],
    constant MoeParams&  P          [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.N || m >= P.M) return;
    float s = float(shared_y[ulong(m) * P.N + d]);
    for (uint k = 0u; k < P.topk; ++k) {
        uint slot = pair_to_s[m * P.topk + k];
        s += float(sorted_out[ulong(slot) * P.N + d]);
    }
    Out[ulong(m) * P.N + d] = bfloat(s);
}
