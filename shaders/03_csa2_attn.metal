// ============================================================================
// dsx-metal — 03_csa2_attn.metal
// DeepSeek-V4.1-Flash-1214 CSA2 Attention, Compressor, Sparse Indexer,
// and DSpark 3-Layer MTP Attention + Markov + Confidence kernels.
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Sliding Window KV Helpers & Fused KV-Norm + RoPE + Ring Write
// ----------------------------------------------------------------------------
kernel void copy_ring_to_linear(
    device const bfloat* ring [[buffer(0)]],
    device bfloat*       lin  [[buffer(1)]],
    constant RingCopyParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (d4 0..127, row 0..old_cnt-1)
) {
    uint d4 = gid.x, r = gid.y;
    if (d4 >= 128u || r >= P.old_cnt) return;
    uint slot = (P.old_start + r) & (P.win_size - 1u);
    *reinterpret_cast<device uint2*>(lin + ulong(r) * 512u + d4 * 4u) =
        *reinterpret_cast<device const uint2*>(ring + ulong(slot) * 512u + d4 * 4u);
}

kernel void window_kv_write(
    device const bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant AttnParams& P   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (d, m)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    uint pos = P.start_pos + m;
    if (pos < P.win_size) dst[ulong(pos) * P.D + d] = src[ulong(m) * P.D + d];
}

kernel void kv_norm_rope_win_write(
    device const bfloat* kv_in   [[buffer(0)]],
    device const bfloat* kv_nw   [[buffer(1)]],
    device const float*  freqs   [[buffer(2)]],
    device bfloat*       kv_norm [[buffer(3)]],
    device bfloat*       win_kv  [[buffer(4)]],
    constant KvFusedParams& P    [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint d = tid * 4u;
    float4 v = float4(*reinterpret_cast<device const bfloat4*>(kv_in + ulong(m) * 512u + d));
    float sq = simd_sum(dot(v, v));
    threadgroup float sb[4];
    if ((tid & 31u) == 0u) sb[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sb[0] = rsqrt((sb[0] + sb[1] + sb[2] + sb[3]) / 512.0f + P.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 nw = float4(*reinterpret_cast<device const bfloat4*>(kv_nw + d));
    float4 y  = nw * (v * sb[0]);
    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint eff_pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
    if (d >= 448u) {
        uint roff = d - 448u;
        device const float* fp = freqs + ulong(eff_pos) * 64u + roff;
        float c0 = fp[0], s0 = fp[1], c1 = fp[2], s1 = fp[3];
        bfloat4 yb = bfloat4(y);
        float x0 = float(yb.x), x1 = float(yb.y), x2 = float(yb.z), x3 = float(yb.w);
        y = float4(x0 * c0 - x1 * s0, x0 * s0 + x1 * c0, x2 * c1 - x3 * s1, x2 * s1 + x3 * c1);
    }
    bfloat4 out4 = bfloat4(y);
    *reinterpret_cast<device bfloat4*>(kv_norm + ulong(m) * 512u + d) = out4;
    if (!is_leaf && m >= P.write_ring_start) {
        uint slot = eff_pos & (P.win_size - 1u);
        *reinterpret_cast<device bfloat4*>(win_kv + ulong(slot) * 512u + d) = out4;
    }
}

// ----------------------------------------------------------------------------
// 2. r=2 Softmax KV Compressor (Layers 2, 8, 14) + Speculative Tree Snapshots
// ----------------------------------------------------------------------------
kernel void save_r2_verify_snap(
    device const float* kv_raw   [[buffer(0)]],
    device const float* gate_raw [[buffer(1)]],
    device float*       snap_kv  [[buffer(2)]],
    device float*       snap_gt  [[buffer(3)]],
    constant uint&      M        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (d >= 512u || m >= M) return;
    ulong off = ulong(m) * 512u + d;
    snap_kv[off] = kv_raw[off];
    snap_gt[off] = gate_raw[off];
}

kernel void compressor_r2_pool(
    device const float*  kv_raw     [[buffer(0)]],
    device const float*  gate_raw   [[buffer(1)]],
    device float*        kv_state   [[buffer(2)]],
    device float*        sc_state   [[buffer(3)]],
    device const bfloat* norm_w     [[buffer(4)]],
    device bfloat*       latent_out [[buffer(5)]],
    constant CompR2Params& P        [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint d = tid;
    uint out_idx = tg;
    uint p1_global = ((P.start_pos / 2u) + out_idx) * 2u + 1u;
    uint p0_global = p1_global - 1u;

    float k0, s0, k1, s1;
    if (p0_global >= P.start_pos) {
        uint i0 = p0_global - P.start_pos;
        k0 = kv_raw[ulong(i0) * 512u + d];
        s0 = gate_raw[ulong(i0) * 512u + d];
    } else {
        k0 = kv_state[d];
        s0 = sc_state[d];
    }
    uint i1 = p1_global - P.start_pos;
    k1 = kv_raw[ulong(i1) * 512u + d];
    s1 = gate_raw[ulong(i1) * 512u + d];

    float smax = max(s0, s1);
    float e0 = exp(s0 - smax), e1 = exp(s1 - smax);
    float pb = float(bfloat((k0 * e0 + k1 * e1) / (e0 + e1)));

    threadgroup float sb[16];
    float sgs = simd_sum(pb * pb);
    if ((tid & 31u) == 0u) sb[tid >> 5] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 16u; ++i) tot += sb[i];
        sb[0] = rsqrt(tot / 512.0f + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    latent_out[ulong(out_idx) * 512u + d] = bfloat(float(norm_w[d]) * (pb * sb[0]));
}

kernel void compressor_r2_pool_alt(
    device const float*  kv_raw     [[buffer(0)]],
    device const float*  gate_raw   [[buffer(1)]],
    device const bfloat* norm_w     [[buffer(2)]],
    device bfloat*       alt_latent [[buffer(3)]],
    constant uint&       trunk_len  [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint a   [[threadgroup_position_in_grid]]
) {
    uint d = tid;
    uint m1 = trunk_len + a;
    float k0 = kv_raw[d], s0 = gate_raw[d];
    float k1 = kv_raw[ulong(m1) * 512u + d], s1 = gate_raw[ulong(m1) * 512u + d];
    float mx = max(s0, s1);
    float w0 = exp(s0 - mx), w1 = exp(s1 - mx);
    float v  = float(bfloat((k0 * w0 + k1 * w1) / (w0 + w1)));

    float sq = simd_sum(v * v);
    threadgroup float sb[16];
    if ((tid & 31u) == 0u) sb[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 16u; ++j) tot += sb[j];
        sb[0] = rsqrt(tot / 512.0f + 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alt_latent[ulong(a) * 512u + d] = bfloat(v * sb[0] * float(norm_w[d]));
}

kernel void compressor_r2_save_tail(
    device const float* kv_raw   [[buffer(0)]],
    device const float* gate_raw [[buffer(1)]],
    device float*       kv_state [[buffer(2)]],
    device float*       sc_state [[buffer(3)]],
    constant uint&      src_idx  [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= 512u) return;
    kv_state[d] = kv_raw[ulong(src_idx) * 512u + d];
    sc_state[d] = gate_raw[ulong(src_idx) * 512u + d];
}

// ----------------------------------------------------------------------------
// 3. Sparse Lightning Indexer (Metal 4.1 NAX Scores + 32-TG Deterministic Top-512)
// ----------------------------------------------------------------------------
kernel void indexer_clear_hist(
    device uint*   g_hist    [[buffer(0)]],
    constant uint& total_u32 [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < total_u32) g_hist[tid] = 0u;
}

// Decode K-loaded-once NAX indexer scores (M <= 12)
kernel void indexer_scores_nax_decode(
    device const bfloat* Q       [[buffer(0)]],
    device const bfloat* K       [[buffer(1)]],
    device const bfloat* weights [[buffer(2)]],
    device float*        scores  [[buffer(3)]],
    constant IndexerParams& P    [[buffer(4)]],
    device const bfloat* alt_K   [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const uint t_base = tg_x * 64u;
    if (t_base >= P.comp_len) return;

    threadgroup bfloat Ks[64 * 128];
    threadgroup float  scratch[32 * 64];
    threadgroup bfloat* Qs = reinterpret_cast<threadgroup bfloat*>(scratch);

    {
        uint row = tid >> 1, half_k = (tid & 1u) * 64u;
        uint gt = t_base + row;
        threadgroup bfloat* dst = Ks + row * 128u + half_k;
        if (gt < P.comp_len) {
            device const bfloat* kp = K + ulong(gt) * 128u + half_k;
            #pragma unroll
            for (uint u = 0u; u < 64u; u += 8u)
                *reinterpret_cast<threadgroup uint4*>(dst + u) = *reinterpret_cast<device const uint4*>(kp + u);
        } else {
            #pragma unroll
            for (uint u = 0u; u < 64u; u += 8u)
                *reinterpret_cast<threadgroup uint4*>(dst + u) = uint4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ     = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Qs, extents<int32_t, BK, BM>());
    auto tK_all = tensor<threadgroup bfloat, extents<int32_t, 128, BN>, tensor_inline>(Ks, extents<int32_t, 128, BN>());

    for (uint m = 0u; m < P.M; ++m) {
        const bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
        const uint cur_pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
        const uint max_valid_t = (cur_pos + 1u) / P.ratio;
        if (is_leaf && P.alt_comp_pos >= t_base && P.alt_comp_pos < t_base + 64u) {
            uint local_r = P.alt_comp_pos - t_base;
            Ks[local_r * 128u + tid] = alt_K[ulong(m - P.trunk_len) * 128u + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t_base >= max_valid_t) {
            if (tid < 64u && t_base + tid < P.comp_len)
                scores[ulong(m) * P.comp_len + (t_base + tid)] = -1e30f;
            continue;
        }
        auto c_acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_all.slice(0, 0)), float>();
        #pragma unroll
        for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

        device const bfloat* qm = Q + ulong(m) * (32u * 128u);
        for (uint d_base = 0u; d_base < 128u; d_base += 32u) {
            uint row = tid >> 2, col = (tid & 3u) * 8u;
            *reinterpret_cast<threadgroup uint4*>(Qs + row * 32u + col) =
                *reinterpret_cast<device const uint4*>(qm + row * 128u + d_base + col);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sK = tK_all.slice(int(d_base), 0);
            op.run(tQ, sK, c_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tD = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
        c_acc.store(tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            uint gt = t_base + tid;
            if (gt < P.comp_len) {
                float s = -1e30f;
                if (gt < max_valid_t) {
                    s = 0.0f;
                    device const bfloat* wm = weights + ulong(m) * 32u;
                    #pragma unroll
                    for (uint h = 0u; h < 32u; ++h) {
                        float v = scratch[h * 64u + tid];
                        if (v > 0.0f) s += v * float(wm[h]);
                    }
                }
                scores[ulong(m) * P.comp_len + gt] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill NAX indexer scores: Grid (ceil(comp_len/64), M, 1), TG (128, 1, 1)
kernel void indexer_scores_nax_prefill(
    device const bfloat* Q       [[buffer(0)]],
    device const bfloat* K       [[buffer(1)]],
    device const bfloat* weights [[buffer(2)]],
    device float*        scores  [[buffer(3)]],
    constant IndexerParams& P    [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const uint t_base = tg.x * 64u, m = tg.y;
    if (m >= P.M || t_base >= P.comp_len) return;
    const uint cur_pos = P.start_pos + m;
    const uint max_valid_t = (cur_pos + 1u) / P.ratio;
    if (t_base >= max_valid_t) {
        if (tid < 64u && t_base + tid < P.comp_len) scores[ulong(m) * P.comp_len + (t_base + tid)] = -1e30f;
        return;
    }

    threadgroup float scratch[2048]; // 8 KB: Qs(2KB)+Ks(4KB)=6KB; Ds(8KB)
    threadgroup bfloat* Qs = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Ks = Qs + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Qs, extents<int32_t, BK, BM>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Ks, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const bfloat* qm = Q + ulong(m) * (32u * 128u);
    const uint q_row = tid >> 2, q_col = (tid & 3u) * 8u;
    const uint k_row = tid >> 1, k_col = (tid & 1u) * 16u;
    const uint gt_k = t_base + k_row;

    for (uint kb = 0u; kb < 128u; kb += BK) {
        *reinterpret_cast<threadgroup uint4*>(Qs + q_row * BK + q_col) =
            *reinterpret_cast<device const uint4*>(qm + q_row * 128u + kb + q_col);
        threadgroup bfloat* dk = Ks + k_row * BK + k_col;
        if (gt_k < P.comp_len) {
            device const bfloat* kp = K + ulong(gt_k) * 128u + kb + k_col;
            *reinterpret_cast<threadgroup uint4*>(dk + 0u) = *reinterpret_cast<device const uint4*>(kp + 0u);
            *reinterpret_cast<threadgroup uint4*>(dk + 8u) = *reinterpret_cast<device const uint4*>(kp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dk + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(dk + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tQ, tK, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tD = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_acc.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint gt = t_base + tid;
        if (gt < P.comp_len) {
            float s = -1e30f;
            if (gt < max_valid_t) {
                s = 0.0f;
                device const bfloat* wm = weights + ulong(m) * 32u;
                #pragma unroll
                for (uint h = 0u; h < 32u; ++h) {
                    float v = scratch[h * 64u + tid];
                    if (v > 0.0f) s += v * float(wm[h]);
                }
            }
            scores[ulong(m) * P.comp_len + gt] = s;
        }
    }
}

// 32-TG Deterministic Top-512 Pass 1 & Pass 2 (long context >= 4096)
kernel void indexer_topk_pass1(
    device const float* scores [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    constant IndexerParams& P  [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y, cid = tg.x;
    if (m >= P.M) return;
    uint cur_p = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + 1u) : (P.start_pos + m);
    uint visible = (cur_p + 1u) / P.ratio;
    if (P.comp_len <= P.topk || visible <= P.topk) return;

    threadgroup atomic_uint lhist[2048];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint per = (visible + 31u) >> 5;
    uint s = cid * per, e = min(s + per, visible);
    device const float* sc = scores + ulong(m) * P.comp_len;
    for (uint i = s + tid; i < e; i += 256u) {
        uint key = float_to_sortable(sc[i]);
        atomic_fetch_add_explicit(&lhist[key >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* gh = g_hist + ulong(m) * 2052u;
    device uint* th = reinterpret_cast<device uint*>(g_hist + ulong(P.M) * 2052u) + (ulong(m) * 32u + cid) * 2048u;
    for (uint b = tid; b < 2048u; b += 256u) {
        uint v = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        th[b] = v;
        if (v > 0u) atomic_fetch_add_explicit(&gh[b], v, memory_order_relaxed);
    }
}

kernel void indexer_topk_pass2(
    device const float* scores  [[buffer(0)]],
    device atomic_uint* g_hist  [[buffer(1)]],
    device int*         out_idx [[buffer(2)]],
    constant IndexerParams& P   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y, cid = tg.x;
    if (m >= P.M) return;
    uint cur_p = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + 1u) : (P.start_pos + m);
    uint visible = (cur_p + 1u) / P.ratio;
    device int* dst = out_idx + ulong(m) * P.topk;
    if (P.comp_len <= P.topk || visible <= P.topk) {
        if (cid == 0u) for (uint t = tid; t < P.topk; t += 256u) dst[t] = (t < visible) ? int(t) : -1;
        return;
    }

    device atomic_uint* gh = g_hist + ulong(m) * 2052u;
    threadgroup uint sg_totals[8];
    uint my_d0 = tid * 8u, local_sum = 0u, vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint v = atomic_load_explicit(&gh[2047u - (my_d0 + j)], memory_order_relaxed);
        vals[j] = v; local_sum += v;
    }
    uint sg_pref = simd_prefix_inclusive_sum(local_sum);
    if (lane == 31u) sg_totals[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off += sg_totals[s];
    uint end_acc = sg_off + sg_pref, start_acc = end_acc - local_sum;

    threadgroup uint thresh_b, acc_above;
    if (start_acc < P.topk && end_acc >= P.topk) {
        uint acc = start_acc;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (acc + vals[j] >= P.topk) { thresh_b = 2047u - (my_d0 + j); acc_above = acc; break; }
            acc += vals[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tb = thresh_b;
    threadgroup uint eq_cursor;
    if (tid < 32u) {
        device const uint* th_m = reinterpret_cast<device const uint*>(g_hist + ulong(P.M) * 2052u) + ulong(m) * 32u * 2048u;
        uint cv = (tid < cid) ? th_m[ulong(tid) * 2048u + tb] : 0u;
        uint pref = simd_sum(cv);
        if (tid == 0u) eq_cursor = acc_above + pref;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint per = (visible + 31u) >> 5;
    uint s = cid * per, e = min(s + per, visible);
    device const float* sc = scores + ulong(m) * P.comp_len;
    uint n_waves = (e > s) ? (((e - s) + 255u) >> 8) : 0u;
    for (uint w = 0u; w < n_waves; ++w) {
        uint i = s + w * 256u + tid;
        uint is_eq = 0u;
        if (i < e) {
            uint b = float_to_sortable(sc[i]) >> 21;
            if (b > tb) {
                uint pos = atomic_fetch_add_explicit(&gh[2048], 1u, memory_order_relaxed);
                if (pos < P.topk) dst[pos] = int(i);
            } else if (b == tb) {
                is_eq = 1u;
            }
        }
        uint cur_eq = eq_cursor;
        if (cur_eq < P.topk) {
            uint eq_pref = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_totals[sg] = eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint k = 0u; k < sg; ++k) eq_sg += sg_totals[k];
            if (is_eq) {
                uint pos = cur_eq + eq_sg + eq_pref;
                if (pos < P.topk) dst[pos] = int(i);
            }
            if (tid == 255u) eq_cursor = cur_eq + eq_sg + eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fast single-TG radix histogram Top-512 (comp_len < 4096 or prefill)
kernel void indexer_select_topk_fast(
    device const float* scores  [[buffer(0)]],
    device int*         out_idx [[buffer(1)]],
    constant IndexerParams& P   [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint cur_p = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + 1u) : (P.start_pos + m);
    uint visible = (cur_p + 1u) / P.ratio;
    device int* dst = out_idx + ulong(m) * P.topk;
    if (P.comp_len <= P.topk || visible <= P.topk) {
        for (uint t = tid; t < P.topk; t += 256u) dst[t] = (t < visible) ? int(t) : -1;
        return;
    }

    threadgroup atomic_uint hist[2048];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* sc = scores + ulong(m) * P.comp_len;
    for (uint i = tid; i < visible; i += 256u) {
        uint b = float_to_sortable(sc[i]) >> 21;
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint sg_totals[8];
    uint my_d0 = tid * 8u, local_sum = 0u, vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint v = atomic_load_explicit(&hist[2047u - (my_d0 + j)], memory_order_relaxed);
        vals[j] = v; local_sum += v;
    }
    uint sg_pref = simd_prefix_inclusive_sum(local_sum);
    if (lane == 31u) sg_totals[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off += sg_totals[s];
    uint end_acc = sg_off + sg_pref, start_acc = end_acc - local_sum;

    threadgroup uint thresh_b, acc_above;
    threadgroup atomic_uint gt_cursor;
    if (tid == 0u) atomic_store_explicit(&gt_cursor, 0u, memory_order_relaxed);
    if (start_acc < P.topk && end_acc >= P.topk) {
        uint acc = start_acc;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (acc + vals[j] >= P.topk) { thresh_b = 2047u - (my_d0 + j); acc_above = acc; break; }
            acc += vals[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tb = thresh_b;
    threadgroup uint eq_cursor;
    if (tid == 0u) eq_cursor = acc_above;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_waves = (visible + 255u) >> 8;
    for (uint w = 0u; w < n_waves; ++w) {
        uint i = w * 256u + tid;
        uint is_eq = 0u;
        if (i < visible) {
            uint b = float_to_sortable(sc[i]) >> 21;
            if (b > tb) {
                uint pos = atomic_fetch_add_explicit(&gt_cursor, 1u, memory_order_relaxed);
                if (pos < P.topk) dst[pos] = int(i);
            } else if (b == tb) is_eq = 1u;
        }
        uint cur_eq = eq_cursor;
        if (cur_eq < P.topk) {
            uint eq_pref = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_totals[sg] = eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint k = 0u; k < sg; ++k) eq_sg += sg_totals[k];
            if (is_eq) {
                uint pos = cur_eq + eq_sg + eq_pref;
                if (pos < P.topk) dst[pos] = int(i);
            }
            if (tid == 255u) eq_cursor = cur_eq + eq_sg + eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Broadcast anchor m=0 top-k compressed indices to draft slots m=1..M-1 (100% causally valid!)
kernel void indexer_broadcast_anchor_topk(
    device int*             out_idx [[buffer(0)]],
    constant IndexerParams& P       [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]] // (t 0..topk-1, m_off 0..M-2)
) {
    uint t = gid.x, m = gid.y + 1u;
    if (t >= P.topk || m >= P.M) return;
    out_idx[ulong(m) * P.topk + t] = out_idx[t];
}

// ----------------------------------------------------------------------------
// 4. CSA2 Attention: 8-SG Split-K Decode (M<=12) & 64-Head 1-Pass NAX Prefill
// ----------------------------------------------------------------------------
kernel void csa2_sparse_attn_decode(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]],
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    const bool use_linear = (P.is_prefill & 1u) != 0u;
    const bool do_h32     = (P.is_prefill & 2u) != 0u;
    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (use_linear) win_start = max(win_start, P.win_base_pos);
    uint win_mask = 255u; // 256-slot safe ring buffer (zero clobber on M<=128 speculative reject!)

    for (uint pos = win_start + sg; pos <= cur_pos; pos += 8u) {
        uint kv_slot = (is_leaf && pos == cur_pos) ? ((P.start_pos - P.win_base_pos) + m) : (use_linear ? (pos - P.win_base_pos) : (pos & win_mask));
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    if (P.topk_comp > 0u) {
        device const int* idxs = comp_idx + ulong(m) * P.topk_comp;
        for (uint t = sg; t < P.topk_comp; t += 8u) {
            int ci = idxs[t];
            if (ci < 0) continue;
            device const bfloat* kp = (is_leaf && uint(ci) == P.alt_comp_pos)
                ? (alt_ckv + ulong(m - P.trunk_len) * 512u + lane * 16u)
                : (comp_kv + ulong(ci) * 512u + lane * 16u);
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    threadgroup float tg_m[8], tg_l[8], tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so = tg_o + s * 512u + lane * 16u;
            o0 += (*reinterpret_cast<threadgroup const float4*>(so + 0u))  * w;
            o1 += (*reinterpret_cast<threadgroup const float4*>(so + 4u))  * w;
            o2 += (*reinterpret_cast<threadgroup const float4*>(so + 8u))  * w;
            o3 += (*reinterpret_cast<threadgroup const float4*>(so + 12u)) * w;
        }
        float inv_l = 1.0f / g_l;
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
        if (lane >= 28u) {
            uint roff = (lane - 28u) * 16u;
            device const float* fp = freqs + ulong(cur_pos) * 64u + roff;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0 = inv_rot4(o0, fp + 0u);  o1 = inv_rot4(o1, fp + 4u);
            o2 = inv_rot4(o2, fp + 8u);  o3 = inv_rot4(o3, fp + 12u);
        }
        if (do_h32) {
            // Exact 32-point normalized FWHT across (lane, lane^1) — eliminates 40 barriers & 40 hadamard32 dispatches!
            o0 = float4(bfloat4(o0)); o1 = float4(bfloat4(o1));
            o2 = float4(bfloat4(o2)); o3 = float4(bfloat4(o3));
            auto h4 = [](float4 v) -> float4 {
                float4 s1 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
                return float4(s1.x + s1.z, s1.y + s1.w, s1.x - s1.z, s1.y - s1.w);
            };
            o0 = h4(o0); o1 = h4(o1); o2 = h4(o2); o3 = h4(o3);
            float4 t0 = o0 + o1, t1 = o0 - o1, t2 = o2 + o3, t3 = o2 - o3;
            float4 u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float4 p0 = simd_shuffle_xor(u0, 1u), p1 = simd_shuffle_xor(u1, 1u);
            float4 p2 = simd_shuffle_xor(u2, 1u), p3 = simd_shuffle_xor(u3, 1u);
            bool hi16 = (lane & 1u) != 0u;
            o0 = hi16 ? (p0 - u0) : (u0 + p0);
            o1 = hi16 ? (p1 - u1) : (u1 + p1);
            o2 = hi16 ? (p2 - u2) : (u2 + p2);
            o3 = hi16 ? (p3 - u3) : (u3 + p3);
        }
        device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
        *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(o1);
        *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(o2);
        *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(o3);
    }
}

// 1-pass 64-Head CSA2 QK^T (NAX 64x64x32), Softmax, PV (NAX 64x64x32 + Inverse RoPE + Inline H32)
// Reads shared MQA win_kv + comp_kv ONCE for all 64 heads (64x less KV bandwidth than scalar decode!)
kernel void csa2_qk_64x64_nax(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device bfloat*       scores   [[buffer(4)]], // [M, 64, stride_k]
    constant Csa2MmaParams& P     [[buffer(5)]],
    device const bfloat* alt_ckv  [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]    // (k_blk, m)
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m = tg.y, k_base = tg.x * 64u;
    if (m >= P.M || k_base >= P.stride_k) return;
    const bool use_linear = (P.is_prefill & 1u) != 0u;
    const bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    const uint cur_pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (use_linear) win_start = max(win_start, P.win_base_pos);
    const uint n_win = cur_pos + 1u - win_start;
    const uint total_k = n_win + P.topk_comp;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with As=4KB + Bs=4KB)
    threadgroup bfloat* Qs = Cs;
    threadgroup bfloat* Ks = Qs + BM * BK;
    threadgroup int kv_is_comp[64];
    threadgroup int kv_slot[64];

    if (tid < 64u) {
        uint ki = k_base + tid;
        if (ki < n_win) {
            uint pos = win_start + ki;
            kv_is_comp[tid] = 0;
            kv_slot[tid] = int((is_leaf && pos == cur_pos) ? ((P.start_pos - P.win_base_pos) + m)
                                                           : (use_linear ? (pos - P.win_base_pos) : (pos & 255u)));
        } else if (ki < total_k && P.topk_comp > 0u) {
            int ci = comp_idx[ulong(m) * P.topk_comp + (ki - n_win)];
            if (ci >= 0) {
                if (is_leaf && uint(ci) == P.alt_comp_pos) {
                    kv_is_comp[tid] = 2;
                    kv_slot[tid] = int(m - P.trunk_len);
                } else {
                    kv_is_comp[tid] = 1;
                    kv_slot[tid] = ci;
                }
            } else {
                kv_is_comp[tid] = -1;
                kv_slot[tid] = -1;
            }
        } else {
            kv_is_comp[tid] = -1;
            kv_slot[tid] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Qs, extents<int32_t, BK, BM>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Ks, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    device const bfloat* qm = Q + ulong(m) * (64u * 512u);

    for (uint kb = 0u; kb < 512u; kb += BK) {
        device const bfloat* qp = qm + ulong(row) * 512u + kb + col;
        threadgroup bfloat* dq = Qs + row * BK + col;
        *reinterpret_cast<threadgroup uint4*>(dq + 0u) = *reinterpret_cast<device const uint4*>(qp + 0u);
        *reinterpret_cast<threadgroup uint4*>(dq + 8u) = *reinterpret_cast<device const uint4*>(qp + 8u);

        threadgroup bfloat* dk = Ks + row * BK + col;
        int kind = kv_is_comp[row];
        if (kind >= 0) {
            device const bfloat* kp = (kind == 0 ? win_kv : (kind == 1 ? comp_kv : alt_ckv)) + ulong(kv_slot[row]) * 512u + kb + col;
            *reinterpret_cast<threadgroup uint4*>(dk + 0u) = *reinterpret_cast<device const uint4*>(kp + 0u);
            *reinterpret_cast<threadgroup uint4*>(dk + 8u) = *reinterpret_cast<device const uint4*>(kp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dk + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(dk + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tQ, tK, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i] * P.scale);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint h = idx >> 6, c = idx & 63u;
        bfloat v = (kv_is_comp[c] >= 0) ? Cs[idx] : bfloat(-65000.0f);
        scores[(ulong(m) * 64u + h) * P.stride_k + (k_base + c)] = v;
    }
}

kernel void csa2_softmax_64(
    device bfloat*      scores [[buffer(0)]],
    device const float* sink   [[buffer(1)]],
    constant Csa2MmaParams& P  [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (h 0..63, m)
) {
    const uint h = tg.x, m = tg.y;
    if (h >= 64u || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;
    device bfloat* row = scores + (ulong(m) * 64u + h) * P.stride_k;
    float mx = sink[h];
    for (uint k = lane; k < P.stride_k; k += 32u) mx = max(mx, float(row[k]));
    mx = simd_max(mx);

    float lsum = 0.0f;
    for (uint k = lane; k < P.stride_k; k += 32u) {
        float v = float(row[k]);
        float e = (v > -60000.0f) ? exp2((v - mx) * LOG2E) : 0.0f;
        row[k] = bfloat(e);
        lsum += e;
    }
    lsum = simd_sum(lsum) + exp2((sink[h] - mx) * LOG2E);
    float inv_l = 1.0f / lsum;
    for (uint k = lane; k < P.stride_k; k += 32u) row[k] = bfloat(float(row[k]) * inv_l);
}

kernel void csa2_pv_64x64_nax(
    device const bfloat* probs    [[buffer(0)]], // [M, 64, stride_k]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]],
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant Csa2MmaParams& P     [[buffer(6)]],
    device const bfloat* alt_ckv  [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]    // (d_blk 0..7, m)
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m = tg.y, d_base = tg.x * 64u;
    if (m >= P.M) return;
    const bool use_linear = (P.is_prefill & 1u) != 0u;
    const bool do_h32     = (P.is_prefill & 2u) != 0u;
    const bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    const uint cur_pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (use_linear) win_start = max(win_start, P.win_base_pos);
    const uint n_win = cur_pos + 1u - win_start;
    const uint total_k = n_win + P.topk_comp;

    threadgroup bfloat Cs[BM * BN]; // 8 KB: Ps(4KB)+Vs(4KB)=8KB
    threadgroup bfloat* Ps = Cs;
    threadgroup bfloat* Vs = Ps + BM * BK; // [BK, BN] row-major (non-transposed B!)

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Ps, extents<int32_t, BK, BM>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, BN, BK>, tensor_inline>(Vs, extents<int32_t, BN, BK>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint p_row = tid >> 1, p_col = (tid & 1u) * 16u;
    const uint v_row = tid >> 2, v_col = (tid & 3u) * 16u;
    device const bfloat* pm = probs + ulong(m) * 64u * P.stride_k;

    for (uint kb = 0u; kb < total_k; kb += BK) {
        threadgroup bfloat* dp = Ps + p_row * BK + p_col;
        device const bfloat* pp = pm + ulong(p_row) * P.stride_k + kb + p_col;
        *reinterpret_cast<threadgroup uint4*>(dp + 0u) = *reinterpret_cast<device const uint4*>(pp + 0u);
        *reinterpret_cast<threadgroup uint4*>(dp + 8u) = *reinterpret_cast<device const uint4*>(pp + 8u);

        threadgroup bfloat* dv = Vs + v_row * BN + v_col;
        uint ki = kb + v_row;
        int kind = -1, slot = -1;
        if (ki < n_win) {
            uint pos = win_start + ki;
            kind = 0;
            slot = int((is_leaf && pos == cur_pos) ? ((P.start_pos - P.win_base_pos) + m)
                                                   : (use_linear ? (pos - P.win_base_pos) : (pos & 255u)));
        } else if (ki < total_k && P.topk_comp > 0u) {
            int ci = comp_idx[ulong(m) * P.topk_comp + (ki - n_win)];
            if (ci >= 0) {
                if (is_leaf && uint(ci) == P.alt_comp_pos) { kind = 2; slot = int(m - P.trunk_len); }
                else                                       { kind = 1; slot = ci; }
            }
        }
        if (kind >= 0) {
            device const bfloat* vp = (kind == 0 ? win_kv : (kind == 1 ? comp_kv : alt_ckv)) + ulong(slot) * 512u + d_base + v_col;
            *reinterpret_cast<threadgroup uint4*>(dv + 0u) = *reinterpret_cast<device const uint4*>(vp + 0u);
            *reinterpret_cast<threadgroup uint4*>(dv + 8u) = *reinterpret_cast<device const uint4*>(vp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dv + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(dv + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tP, tV, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Inline Inverse RoPE on the last 64 dims (d_base == 448, i.e., tg.x == 7)!
    if (d_base == 448u) {
        device const float* fp = freqs + ulong(cur_pos) * 64u;
        for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
            uint h = idx >> 5, pair = idx & 31u;
            float x0 = float(Cs[h * 64u + 2u * pair]);
            float x1 = float(Cs[h * 64u + 2u * pair + 1u]);
            float c = fp[2u * pair], s = -fp[2u * pair + 1u];
            Cs[h * 64u + 2u * pair]      = bfloat(x0 * c - x1 * s);
            Cs[h * 64u + 2u * pair + 1u] = bfloat(x0 * s + x1 * c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (do_h32) {
        // Inline 32-point FWHT directly from Cs -> O (eliminates 40 hadamard32(32768) dispatches & barriers!)
        uint sg = tid >> 5, lane = tid & 31u;
        for (uint blk = sg; blk < 128u; blk += 4u) {
            uint h = blk >> 1, c0 = (blk & 1u) * 32u;
            float v = float(Cs[h * 64u + c0 + lane]);
            #pragma unroll
            for (uint s = 1u; s <= 16u; s <<= 1) {
                float p = simd_shuffle_xor(v, s);
                v = ((lane & s) == 0u) ? (v + p) : (p - v);
            }
            O[(ulong(m) * 64u + h) * 512u + d_base + c0 + lane] = bfloat(v);
        }
    } else {
        for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
            uint h = idx >> 6, c = idx & 63u;
            O[(ulong(m) * 64u + h) * 512u + d_base + c] = Cs[idx];
        }
    }
}

// ----------------------------------------------------------------------------
// 5. DSpark 3-Layer MTP Attention, Markov Head, and Confidence Head
// ----------------------------------------------------------------------------
kernel void dspark_attn(
    device const bfloat* Q      [[buffer(0)]],
    device const bfloat* win_kv [[buffer(1)]],
    device const bfloat* blk_kv [[buffer(2)]],
    device const float*  sink   [[buffer(3)]],
    device const float*  freqs  [[buffer(4)]],
    device bfloat*       O      [[buffer(5)]],
    constant AttnParams& P      [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    uint win_start = (P.start_pos + 1u > P.win_size) ? (P.start_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= P.start_pos; ++pos) {
        device const bfloat* kp = win_kv + ulong(pos & (P.win_size - 1u)) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    uint b_end = (m < 5u) ? min(P.M, 5u) : ((m < 7u) ? min(P.M, 7u) : ((m < 9u) ? min(P.M, 9u) : P.M));
    for (uint b = 0u; b < b_end; ++b) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    l_sum += exp2((sink[h] - m_max) * LOG2E);
    float inv_l = 1.0f / l_sum;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;

    if (lane >= 28u) {
        uint pos_o = P.start_pos + 1u + m;
        device const float* fp = freqs + ulong(pos_o) * 64u + (lane - 28u) * 16u;
        auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
            float c0 = f[0], s0 = f[1], c1 = f[2], s1 = f[3];
            return float4(v.x * c0 + v.y * s0, -v.x * s0 + v.y * c0,
                          v.z * c1 + v.w * s1, -v.z * s1 + v.w * c1);
        };
        a0 = inv_rot4(a0, fp + 0u);  a1 = inv_rot4(a1, fp + 4u);
        a2 = inv_rot4(a2, fp + 8u);  a3 = inv_rot4(a3, fp + 12u);
    }
    if ((P.is_prefill & 2u) != 0u) {
        // Exact 32-point FWHT across (lane, lane^1) — eliminates 3 barriers & 3 hadamard32(32768) dispatches per draft!
        a0 = float4(bfloat4(a0)); a1 = float4(bfloat4(a1));
        a2 = float4(bfloat4(a2)); a3 = float4(bfloat4(a3));
        auto h4 = [](float4 v) -> float4 {
            float4 s1 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
            return float4(s1.x + s1.z, s1.y + s1.w, s1.x - s1.z, s1.y - s1.w);
        };
        a0 = h4(a0); a1 = h4(a1); a2 = h4(a2); a3 = h4(a3);
        float4 t0 = a0 + a1, t1 = a0 - a1, t2 = a2 + a3, t3 = a2 - a3;
        float4 u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
        float4 p0 = simd_shuffle_xor(u0, 1u), p1 = simd_shuffle_xor(u1, 1u);
        float4 p2 = simd_shuffle_xor(u2, 1u), p3 = simd_shuffle_xor(u3, 1u);
        bool hi16 = (lane & 1u) != 0u;
        a0 = hi16 ? (p0 - u0) : (u0 + p0);
        a1 = hi16 ? (p1 - u1) : (u1 + p1);
        a2 = hi16 ? (p2 - u2) : (u2 + p2);
        a3 = hi16 ? (p3 - u3) : (u3 + p3);
    }
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(a0);
    *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(a1);
    *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(a2);
    *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(a3);
}

kernel void markov_add_argmax_tg(
    device const bfloat* mk_emb  [[buffer(0)]],
    device const bfloat* mk_head [[buffer(1)]],
    device const int*    argmax  [[buffer(2)]],
    device const float*  logits  [[buffer(3)]],
    device float*        tg_vals [[buffer(4)]],
    device uint*         tg_idxs [[buffer(5)]],
    constant MarkovStepParams& P [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint prev_tok = uint(argmax[P.step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float e0=e_sh[lane*8u+0u], e1=e_sh[lane*8u+1u], e2=e_sh[lane*8u+2u], e3=e_sh[lane*8u+3u];
    float e4=e_sh[lane*8u+4u], e5=e_sh[lane*8u+5u], e6=e_sh[lane*8u+6u], e7=e_sh[lane*8u+7u];

    float best_v = -1e30f; uint best_i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float val = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u && val > best_v) { best_v = val; best_i = v; }
        }
    }
    threadgroup float sv[4]; threadgroup uint si[4];
    if (lane == 0u) { sv[sg_id] = best_v; si[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint s = 1u; s < 4u; ++s) if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        tg_vals[tg] = bv; tg_idxs[tg] = bi;
    }
}

kernel void markov_add_top3_tg(
    device const bfloat* mk_emb  [[buffer(0)]],
    device const bfloat* mk_head [[buffer(1)]],
    device const int*    argmax  [[buffer(2)]],
    device const float*  logits  [[buffer(3)]],
    device float*        tg_vals [[buffer(4)]],
    device uint*         tg_idxs [[buffer(5)]],
    constant MarkovStepParams& P [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint prev_tok = uint(argmax[P.step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float e0=e_sh[lane*8u+0u], e1=e_sh[lane*8u+1u], e2=e_sh[lane*8u+2u], e3=e_sh[lane*8u+3u];
    float e4=e_sh[lane*8u+4u], e5=e_sh[lane*8u+5u], e6=e_sh[lane*8u+6u], e7=e_sh[lane*8u+7u];

    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u, b1i = 0u, b2i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float val = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u) {
                if (val > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = val; b0i = v; }
                else if (val > b1v) { b2v = b1v; b2i = b1i; b1v = val; b1i = v; }
                else if (val > b2v) { b2v = val; b2i = v; }
            }
        }
    }
    threadgroup float sv[12]; threadgroup uint si[12];
    if (lane == 0u) {
        sv[sg_id*3u+0u] = b0v; si[sg_id*3u+0u] = b0i;
        sv[sg_id*3u+1u] = b1v; si[sg_id*3u+1u] = b1i;
        sv[sg_id*3u+2u] = b2v; si[sg_id*3u+2u] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u, t1i = 0u, t2i = 0u;
        for (uint k = 0u; k < 12u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        tg_vals[tg*3u+0u] = t0v; tg_idxs[tg*3u+0u] = t0i;
        tg_vals[tg*3u+1u] = t1v; tg_idxs[tg*3u+1u] = t1i;
        tg_vals[tg*3u+2u] = t2v; tg_idxs[tg*3u+2u] = t2i;
    }
}

kernel void reduce_tg_argmax_step(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device const int*   short_map [[buffer(2)]],
    device int*         argmax    [[buffer(3)]],
    constant MarkovStepParams& P  [[buffer(4)]], // D != 0 => map through short_map
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv = -1e30f; uint bi = 0u;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i]; uint idx = tg_idxs[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sv[0]; uint mi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        argmax[P.step + 1u] = (P.D != 0u) ? short_map[mi] : int(mi);
    }
}

kernel void reduce_tg_top3_step(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device const int*   short_map [[buffer(2)]],
    device int*         argmax    [[buffer(3)]],
    device float*       conf_out  [[buffer(4)]],
    constant MarkovStepParams& P  [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u, b1i = 0u, b2i = 0u;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i]; uint idx = tg_idxs[i];
        if (v > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = v; b0i = idx; }
        else if (v > b1v) { b2v = b1v; b2i = b1i; b1v = v; b1i = idx; }
        else if (v > b2v) { b2v = v; b2i = idx; }
    }
    threadgroup float sv[256 * 3]; threadgroup uint si[256 * 3];
    sv[tid*3u+0u] = b0v; si[tid*3u+0u] = b0i;
    sv[tid*3u+1u] = b1v; si[tid*3u+1u] = b1i;
    sv[tid*3u+2u] = b2v; si[tid*3u+2u] = b2i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u, t1i = 0u, t2i = 0u;
        for (uint k = 0u; k < 256u * 3u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        argmax[P.step + 1u] = (P.D != 0u) ? short_map[t0i] : int(t0i);
        argmax[16]          = (P.D != 0u) ? short_map[t1i] : int(t1i);
        argmax[17]          = (P.D != 0u) ? short_map[t2i] : int(t2i);
        float e1 = exp(t1v - t0v), e2 = exp(t2v - t0v);
        float inv = 1.0f / (1.0f + e1 + e2);
        conf_out[16] = inv;
        conf_out[17] = e1 * inv;
        conf_out[18] = e2 * inv;
    }
}

kernel void dspark_confidence_n(
    device const bfloat* cur_h      [[buffer(0)]],
    device const float*  cur_pre    [[buffer(1)]],
    device const bfloat* mk_emb     [[buffer(2)]],
    device const int*    argmax_buf [[buffer(3)]],
    device const bfloat* conf_proj  [[buffer(4)]],
    device float*        out_conf   [[buffer(5)]],
    constant uint&       B_cnt      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= B_cnt) return;
    float p0 = cur_pre[m*4u+0u], p1 = cur_pre[m*4u+1u], p2 = cur_pre[m*4u+2u], p3 = cur_pre[m*4u+3u];
    ulong hb = ulong(m) * 4u * 5120u;
    device const bfloat* h0 = cur_h + hb + 0u * 5120u;
    device const bfloat* h1 = cur_h + hb + 1u * 5120u;
    device const bfloat* h2 = cur_h + hb + 2u * 5120u;
    device const bfloat* h3 = cur_h + hb + 3u * 5120u;

    float acc = 0.0f;
    for (uint d = tid; d < 5120u; d += 256u) {
        float xv = p0 * float(h0[d]) + p1 * float(h1[d]) + p2 * float(h2[d]) + p3 * float(h3[d]);
        acc += xv * float(conf_proj[d]);
    }
    int prev_tok = argmax_buf[m];
    if (prev_tok < 0 || uint(prev_tok) >= 129280u) prev_tok = 0;
    acc += float(mk_emb[ulong(prev_tok) * 256u + tid]) * float(conf_proj[5120u + tid]);

    acc = simd_sum(acc);
    threadgroup float sb[8];
    if ((tid & 31u) == 0u) sb[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sb[i];
        out_conf[m] = 1.0f / (1.0f + exp(-tot));
    }
}

// Coupled Hashed Gumbel-Max DSpark Markov step (exact maximal coupling with target!)
kernel void markov_add_gumbel_tg(
    device const bfloat*   mk_emb    [[buffer(0)]],
    device const bfloat*   mk_head   [[buffer(1)]],
    device const int*      argmax    [[buffer(2)]],
    device const float*    logits    [[buffer(3)]],
    device const int*      short_map [[buffer(4)]],
    device float*          tg_vals   [[buffer(5)]],
    device uint*           tg_idxs   [[buffer(6)]],
    constant GumbelParams& P         [[buffer(7)]], // M = step, V = V_cur, base_pos = start_pos+1
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg    [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint step = P.M;
    const uint prev_tok = uint(argmax[step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(step) * P.V;
    float e0=e_sh[lane*8u+0u], e1=e_sh[lane*8u+1u], e2=e_sh[lane*8u+2u], e3=e_sh[lane*8u+3u];
    float e4=e_sh[lane*8u+4u], e5=e_sh[lane*8u+5u], e6=e_sh[lane*8u+6u], e7=e_sh[lane*8u+7u];

    const uint g = P.base_pos + step;
    const uint rseed = lowbias32(P.seed_lo ^ (g * 0x9E3779B9u) ^ P.seed_hi);

    float best_v = -1e30f; uint best_i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float raw_l = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u) {
                uint gid = (P.use_sl != 0u) ? uint(short_map[v]) : v;
                float sc = raw_l * P.inv_T + gumbel_noise_from_hash(rseed, gid);
                if (sc > best_v) { best_v = sc; best_i = v; }
            }
        }
    }
    threadgroup float sv[4]; threadgroup uint si[4];
    if (lane == 0u) { sv[sg_id] = best_v; si[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint s = 1u; s < 4u; ++s) if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        tg_vals[tg] = bv; tg_idxs[tg] = bi;
    }
}

// Coupled Hashed Gumbel-Max DSpark Markov step 0 with top-3 runner-ups (for T>0 1-level tree!)
kernel void markov_add_gumbel_top3_tg(
    device const bfloat*   mk_emb    [[buffer(0)]],
    device const bfloat*   mk_head   [[buffer(1)]],
    device const int*      argmax    [[buffer(2)]],
    device const float*    logits    [[buffer(3)]],
    device const int*      short_map [[buffer(4)]],
    device float*          tg_vals   [[buffer(5)]],
    device uint*           tg_idxs   [[buffer(6)]],
    constant GumbelParams& P         [[buffer(7)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint tg    [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint step = P.M;
    const uint prev_tok = uint(argmax[step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(step) * P.V;
    float e0=e_sh[lane*8u+0u], e1=e_sh[lane*8u+1u], e2=e_sh[lane*8u+2u], e3=e_sh[lane*8u+3u];
    float e4=e_sh[lane*8u+4u], e5=e_sh[lane*8u+5u], e6=e_sh[lane*8u+6u], e7=e_sh[lane*8u+7u];

    const uint g = P.base_pos + step;
    const uint rseed = lowbias32(P.seed_lo ^ (g * 0x9E3779B9u) ^ P.seed_hi);

    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u, b1i = 0u, b2i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float raw_l = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u) {
                uint gid = (P.use_sl != 0u) ? uint(short_map[v]) : v;
                float val = raw_l * P.inv_T + gumbel_noise_from_hash(rseed, gid);
                if (val > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = val; b0i = v; }
                else if (val > b1v) { b2v = b1v; b2i = b1i; b1v = val; b1i = v; }
                else if (val > b2v) { b2v = val; b2i = v; }
            }
        }
    }
    threadgroup float sv[12]; threadgroup uint si[12];
    if (lane == 0u) {
        sv[sg_id*3u+0u] = b0v; si[sg_id*3u+0u] = b0i;
        sv[sg_id*3u+1u] = b1v; si[sg_id*3u+1u] = b1i;
        sv[sg_id*3u+2u] = b2v; si[sg_id*3u+2u] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u, t1i = 0u, t2i = 0u;
        for (uint k = 0u; k < 12u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        tg_vals[tg*3u+0u] = t0v; tg_idxs[tg*3u+0u] = t0i;
        tg_vals[tg*3u+1u] = t1v; tg_idxs[tg*3u+1u] = t1i;
        tg_vals[tg*3u+2u] = t2v; tg_idxs[tg*3u+2u] = t2i;
    }
}
