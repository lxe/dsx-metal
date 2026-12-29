#include "../include/dsx_metal.h"
#include "arm64_hot.h"
#include "engram_nvme.hpp"
#include "metal_ctx.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace dsx {

// Must match 00_common.metal byte-for-byte
struct GemmParams       { uint32_t M, N, K; };
struct GroupParams      { uint32_t M, G, R, D; };
struct NormParams       { uint32_t M, D; float eps; };
struct HcParams         { uint32_t M, D, hc, sinkhorn_iters; float norm_eps, hc_eps; };
struct RopeParams       { uint32_t M, H, D, rope_dim, start_pos, inverse, stride_pos, trunk_len; };
struct MoeGateParams    { uint32_t M, E, K, topk; float route_scale; float swift_thresh; uint32_t safe_draft_k; uint32_t tree_trunk; };
struct MoeParams        { uint32_t M, N, K, topk, num_pairs; float swiglu_limit; };
struct MoeHcFusedParams { uint32_t M, D, topk; float eps; };
struct GatherParams     { uint32_t V_short, K; };
struct Csa2MmaParams    { uint32_t M, H, D, win_size, comp_len, topk_comp, start_pos, is_prefill, h_offset, stride_k, win_base_pos; float scale; uint32_t trunk_len, alt_comp_pos; };
struct RingCopyParams   { uint32_t old_start, old_cnt, win_size; };
struct WqbRopeParams    { uint32_t M, N, K, start_pos, trunk_len; };
struct MarkovStepParams { uint32_t step, V, D; };
struct KvFusedParams    { uint32_t M, start_pos, win_size, write_ring_start; float eps; uint32_t trunk_len; };
struct AttnParams {
    uint32_t M, H, D, win_size, comp_len, topk_comp;
    uint32_t start_pos, is_prefill, win_base_pos;
    float scale;
    uint32_t trunk_len, alt_comp_pos;
};
struct EngramParams { uint32_t M, D, hc; float eps, clamp_val; };
struct CompR2Params { uint32_t M, D, start_pos; float eps; };
struct UnboundParams { uint32_t M, D, hc, k; float alpha; };
struct IndexerParams {
    uint32_t M, H, D, comp_len, ratio, topk;
    uint32_t start_pos, offset, is_prefill, use_cand;
    uint32_t is_cand_src, cand_topk_blocks, cand_block_size;
    float weight_scale;
    uint32_t trunk_len, alt_comp_pos;
};
struct GumbelParams {
    uint32_t V, M;
    float    inv_T, minp_delta;
    uint32_t seed_lo, seed_hi, base_pos, use_sl;
};
struct VitParams {
    uint32_t n, n_pad, D, H, nw, nh, lw, acc, has_bias;
    float    eps, theta, scale;
};

struct VisionBlock {
    id<MTLBuffer> norm1 = nil, norm2 = nil;
    id<MTLBuffer> wqkv = nil, bqkv = nil;
    id<MTLBuffer> wo = nil, bo = nil;
    id<MTLBuffer> w1 = nil, w2 = nil;
};

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return uint16_t((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + rb) >> 16);
}

struct FP8Weight {
    uint32_t N = 0, K = 0;
    bool is_qh4 = false;
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
};

struct LayerWeights {
    int layer_id = 0;
    uint32_t compress_ratio = 0;
    bool is_kv_source = false;
    bool is_index_source = false;
    int engram_slot = -1;
    uint32_t n_routed_experts = 384;
    uint32_t topk_experts = 6;
    uint32_t moe_quant_mode = 0; // 0=MXFP4, 1=QH25 (w1/w3 QH2, w2 QH3), 2=QH2 (all QH2)

    id<MTLBuffer> hc_attn_fn = nil, hc_attn_base = nil, hc_attn_scale = nil;
    id<MTLBuffer> hc_ffn_fn = nil,  hc_ffn_base = nil,  hc_ffn_scale = nil;
    id<MTLBuffer> attn_norm = nil,  ffn_norm = nil;

    id<MTLBuffer> attn_sink = nil;
    FP8Weight wq_a, wq_b, wkv, wo_a, wo_b;
    id<MTLBuffer> q_norm = nil, kv_norm = nil;

    id<MTLBuffer> comp_wkv = nil, comp_wgate = nil, comp_norm = nil;
    id<MTLBuffer> idx_wk = nil, idx_k_norm = nil, idx_weights_proj = nil;
    FP8Weight idx_wq_b;

    FP8Weight eng_wkv;
    id<MTLBuffer> eng_q_weight = nil, eng_k_weight = nil;

    id<MTLBuffer> gate_w = nil, gate_bias = nil, gate_bias_vl = nil;
    FP8Weight shared_w1, shared_w2, shared_w3;
    id<MTLBuffer> exp_w1 = nil, exp_s1 = nil;
    id<MTLBuffer> exp_w3 = nil, exp_s3 = nil;
    id<MTLBuffer> exp_w2 = nil, exp_s2 = nil;
    id<MTLBuffer> unbound_u = nil; // [unbound_k, 5120] F32 orthonormal rows
    uint32_t unbound_k = 0u;
    float unbound_scale = 0.0f;
};

struct LayerKVCache {
    id<MTLBuffer> win_kv = nil;     // [128, 512] BF16 (Shared)
    id<MTLBuffer> comp_kv = nil;    // [max_comp, 512] BF16 (Private)
    id<MTLBuffer> idx_k = nil;      // [max_comp, 128] BF16 (Private)
    id<MTLBuffer> comp_kv_st = nil; // [512] F32 (Shared)
    id<MTLBuffer> comp_sc_st = nil; // [512] F32 (Shared)
};

struct KVSnapshot {
    std::vector<int32_t> tokens;
    std::vector<uint16_t> win_kv;
    std::vector<uint16_t> mtp_win_kv;
    bool has_mtp_kv = false;
    bool pinned = false;
    bool unbound_active = false;
    float r2_kv_st[3][512]{};
    float r2_sc_st[3][512]{};
    id<MTLBuffer> comp_kv[4] = {nil, nil, nil, nil};
    id<MTLBuffer> idx_k[4]   = {nil, nil, nil, nil};
    size_t comp_kv_bytes[4] = {0, 0, 0, 0};
    size_t idx_k_bytes[4]   = {0, 0, 0, 0};
};

static id<MTLBuffer> build_rope_table(MetalCtx& mtl, uint32_t dim, uint32_t max_seq,
                                      uint32_t orig_seq, double base, double factor,
                                      double beta_fast, double beta_slow) {
    size_t bytes = size_t(max_seq) * dim * sizeof(float);
    @autoreleasepool {
        id<MTLBuffer> buf = mtl.alloc_staging(bytes);
        float* out = (float*)[buf contents];
        uint32_t half = dim / 2;
        std::vector<double> inv_freq(half);
        for (uint32_t i = 0; i < half; ++i)
            inv_freq[i] = 1.0 / std::pow(base, double(2 * i) / double(dim));
        if (orig_seq > 0) {
            auto corrected = [&](double rot) {
                return double(dim) * std::log(double(orig_seq) / (rot * 2.0 * M_PI)) / (2.0 * std::log(base));
            };
            double low  = std::max(std::floor(corrected(beta_fast)), 0.0);
            double high = std::min(std::ceil(corrected(beta_slow)), double(dim - 1));
            for (uint32_t i = 0; i < half; ++i) {
                double ramp = std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
                double smooth = 1.0 - ramp;
                inv_freq[i] = (inv_freq[i] / factor) * (1.0 - smooth) + inv_freq[i] * smooth;
            }
        }
        for (uint32_t pos = 0; pos < max_seq; ++pos) {
            for (uint32_t i = 0; i < half; ++i) {
                double ang = double(pos) * inv_freq[i];
                out[size_t(pos) * dim + 2 * i]     = float(std::cos(ang));
                out[size_t(pos) * dim + 2 * i + 1] = float(std::sin(ang));
            }
        }
        return mtl.upload_private_ro(buf, bytes);
    }
}

static id<MTLBuffer> load_buf(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name) {
    auto it = repo.tensors.find(name);
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "[engine] Missing tensor: %s\n", name.c_str());
        std::abort();
    }
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(it->second.nbytes);
        if (!repo.read_tensor(name, [stg contents], it->second.nbytes)) {
            std::fprintf(stderr, "[engine] Failed reading tensor: %s\n", name.c_str());
            std::abort();
        }
        return mtl.upload_private_ro(stg, it->second.nbytes);
    }
}

static float get_unshrink_alpha() {
    static float val = []() {
        const char* e = std::getenv("DSX_UNSHRINK");
        return e ? std::strtof(e, nullptr) : 1.0f;
    }();
    return val;
}

static uint32_t float_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

static FP8Weight load_fp8(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& prefix, bool quant_qh4) {
    FP8Weight fw;
    auto it = repo.tensors.find(prefix + ".weight");
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "[engine] Missing FP8 weight: %s.weight\n", prefix.c_str());
        std::abort();
    }
    if (it->second.shape.size() == 3) {
        fw.N = uint32_t(it->second.shape[0] * it->second.shape[1]);
        fw.K = uint32_t(it->second.shape[2]);
    } else {
        fw.N = uint32_t(it->second.shape[0]);
        fw.K = uint32_t(it->second.shape[1]);
    }
    if (!quant_qh4) {
        fw.w = load_buf(mtl, repo, prefix + ".weight");
        fw.s = load_buf(mtl, repo, prefix + ".scale");
        fw.is_qh4 = false;
        return fw;
    }
    // On-GPU load-time H32 + Lloyd-Max QH4 (4.50 bpw) quantization directly from non-resident staging!
    auto it_s = repo.tensors.find(prefix + ".scale");
    if (it_s == repo.tensors.end()) {
        std::fprintf(stderr, "[engine] Missing FP8 scale: %s.scale\n", prefix.c_str());
        std::abort();
    }
    @autoreleasepool {
        id<MTLBuffer> stg_w = mtl.alloc_staging(it->second.nbytes);
        id<MTLBuffer> stg_s = mtl.alloc_staging(it_s->second.nbytes);
        if (!repo.read_tensor(prefix + ".weight", [stg_w contents], it->second.nbytes) ||
            !repo.read_tensor(prefix + ".scale",  [stg_s contents], it_s->second.nbytes)) {
            std::fprintf(stderr, "[engine] Failed reading FP8 tensor: %s\n", prefix.c_str());
            std::abort();
        }
        size_t w_bytes = size_t(fw.N) * (fw.K / 2u);
        size_t s_bytes = size_t(fw.N) * (fw.K / 32u) * 2u;
        fw.w = mtl.alloc_private_ro(w_bytes);
        fw.s = mtl.alloc_private_ro(s_bytes);
        fw.is_qh4 = true;

        GemmParams QP{float_bits(get_unshrink_alpha()), fw.N, fw.K};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        mtl.set_pso(enc, PSO_quantize_fp8_to_qh4);
        mtl.set_buf(enc, stg_w, 0, 0); mtl.set_buf(enc, stg_s, 0, 1);
        mtl.set_buf(enc, fw.w, 0, 2);  mtl.set_buf(enc, fw.s, 0, 3);
        mtl.set_bytes(enc, &QP, sizeof(QP), 4);
        mtl.disp_tg(enc, MTLSizeMake(fw.K / 32u, fw.N, 1), MTLSizeMake(32, 1, 1));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return fw;
}

static bool is_in(int v, std::initializer_list<int> lst) {
    for (int x : lst) if (x == v) return true;
    return false;
}

static void load_layer_common(MetalCtx& mtl, const SafetensorsRepo& repo,
                              const std::string& p, LayerWeights& L,
                              bool quant_dense, uint32_t moe_quant_mode) {
    L.moe_quant_mode = moe_quant_mode;
    L.hc_attn_fn    = load_buf(mtl, repo, p + "hc_attn_fn");
    L.hc_attn_base  = load_buf(mtl, repo, p + "hc_attn_base");
    L.hc_attn_scale = load_buf(mtl, repo, p + "hc_attn_scale");
    L.hc_ffn_fn     = load_buf(mtl, repo, p + "hc_ffn_fn");
    L.hc_ffn_base   = load_buf(mtl, repo, p + "hc_ffn_base");
    L.hc_ffn_scale  = load_buf(mtl, repo, p + "hc_ffn_scale");
    L.attn_norm     = load_buf(mtl, repo, p + "attn_norm.weight");
    L.ffn_norm      = load_buf(mtl, repo, p + "ffn_norm.weight");

    L.attn_sink = load_buf(mtl, repo, p + "attn.attn_sink");
    L.wq_a      = load_fp8(mtl, repo, p + "attn.wq_a", quant_dense);
    L.q_norm    = load_buf(mtl, repo, p + "attn.q_norm.weight");
    L.wq_b      = load_fp8(mtl, repo, p + "attn.wq_b", quant_dense);
    L.wkv       = load_fp8(mtl, repo, p + "attn.wkv", quant_dense);
    L.kv_norm   = load_buf(mtl, repo, p + "attn.kv_norm.weight");
    L.wo_a      = load_fp8(mtl, repo, p + "attn.wo_a", quant_dense);
    L.wo_b      = load_fp8(mtl, repo, p + "attn.wo_b", quant_dense);

    L.gate_w    = load_buf(mtl, repo, p + "ffn.gate.weight");
    L.gate_bias = load_buf(mtl, repo, p + "ffn.gate.bias");
    L.gate_bias_vl = repo.tensors.count(p + "ffn.gate.bias_vl")
        ? load_buf(mtl, repo, p + "ffn.gate.bias_vl")
        : L.gate_bias;
    L.shared_w1 = load_fp8(mtl, repo, p + "ffn.shared_experts.w1", quant_dense);
    L.shared_w2 = load_fp8(mtl, repo, p + "ffn.shared_experts.w2", quant_dense);
    L.shared_w3 = load_fp8(mtl, repo, p + "ffn.shared_experts.w3", quant_dense);

    const uint32_t E = L.n_routed_experts;
    const size_t w13_e = size_t(2304) * 2560;
    const size_t s13_e = size_t(2304) * 160;
    const size_t w2_e  = size_t(5120) * 1152;
    const size_t s2_e  = size_t(5120) * 72;

    @autoreleasepool {
        id<MTLBuffer> stg_w1 = mtl.alloc_staging(E * w13_e);
        id<MTLBuffer> stg_s1 = mtl.alloc_staging(E * s13_e);
        id<MTLBuffer> stg_w3 = mtl.alloc_staging(E * w13_e);
        id<MTLBuffer> stg_s3 = mtl.alloc_staging(E * s13_e);
        id<MTLBuffer> stg_w2 = mtl.alloc_staging(E * w2_e);
        id<MTLBuffer> stg_s2 = mtl.alloc_staging(E * s2_e);

        uint8_t* pw1 = (uint8_t*)[stg_w1 contents];
        uint8_t* ps1 = (uint8_t*)[stg_s1 contents];
        uint8_t* pw3 = (uint8_t*)[stg_w3 contents];
        uint8_t* ps3 = (uint8_t*)[stg_s3 contents];
        uint8_t* pw2 = (uint8_t*)[stg_w2 contents];
        uint8_t* ps2 = (uint8_t*)[stg_s2 contents];

        constexpr int NTH = 32; // M5 Ultra has 36 CPU cores + ultra-fast NVMe!
        std::vector<std::thread> threads;
        threads.reserve(NTH);
        for (int t = 0; t < NTH; ++t) {
            threads.emplace_back([&, t]() {
                std::unordered_map<std::string, int> fds;
                auto read_fast = [&](const std::string& tname, uint8_t* dst, size_t expected) {
                    const auto& ti = repo.tensors.at(tname);
                    int fd;
                    auto it = fds.find(ti.file);
                    if (it == fds.end()) {
                        std::string fp = repo.model_dir + "/" + ti.file;
                        fd = ::open(fp.c_str(), O_RDONLY);
#ifdef F_NOCACHE
                        ::fcntl(fd, F_NOCACHE, 1);
#endif
                        fds[ti.file] = fd;
                    } else fd = it->second;
                    size_t done = 0;
                    while (done < expected) {
                        ssize_t r = ::pread(fd, dst + done, expected - done, off_t(ti.data_offset + done));
                        if (r <= 0) {
                            std::fprintf(stderr, "[engine] Short pread on %s\n", tname.c_str());
                            std::abort();
                        }
                        done += size_t(r);
                    }
                };
                for (uint32_t e = uint32_t(t); e < E; e += NTH) {
                    std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                    read_fast(ep + "w1.weight", pw1 + e * w13_e, w13_e);
                    read_fast(ep + "w1.scale",  ps1 + e * s13_e, s13_e);
                    read_fast(ep + "w3.weight", pw3 + e * w13_e, w13_e);
                    read_fast(ep + "w3.scale",  ps3 + e * s13_e, s13_e);
                    read_fast(ep + "w2.weight", pw2 + e * w2_e,  w2_e);
                    read_fast(ep + "w2.scale",  ps2 + e * s2_e,  s2_e);
                }
                for (auto& kv : fds) ::close(kv.second);
            });
        }
        for (auto& th : threads) th.join();

        if (moe_quant_mode == 0u) {
            L.exp_w1 = mtl.alloc_private_ro(E * w13_e);
            L.exp_s1 = mtl.alloc_private_ro(E * s13_e);
            L.exp_w3 = mtl.alloc_private_ro(E * w13_e);
            L.exp_s3 = mtl.alloc_private_ro(E * s13_e);
            L.exp_w2 = mtl.alloc_private_ro(E * w2_e);
            L.exp_s2 = mtl.alloc_private_ro(E * s2_e);

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:stg_w1 sourceOffset:0 toBuffer:L.exp_w1 destinationOffset:0 size:E * w13_e];
            [bl copyFromBuffer:stg_s1 sourceOffset:0 toBuffer:L.exp_s1 destinationOffset:0 size:E * s13_e];
            [bl copyFromBuffer:stg_w3 sourceOffset:0 toBuffer:L.exp_w3 destinationOffset:0 size:E * w13_e];
            [bl copyFromBuffer:stg_s3 sourceOffset:0 toBuffer:L.exp_s3 destinationOffset:0 size:E * s13_e];
            [bl copyFromBuffer:stg_w2 sourceOffset:0 toBuffer:L.exp_w2 destinationOffset:0 size:E * w2_e];
            [bl copyFromBuffer:stg_s2 sourceOffset:0 toBuffer:L.exp_s2 destinationOffset:0 size:E * s2_e];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        } else {
            // On-GPU load-time H32 + Lloyd-Max QH2 (2.50 bpw) / QH3 (3.50 bpw) MoE quantization!
            // Staging buffers stay non-resident and are released at @autoreleasepool exit.
            const size_t qh2_w13_e = size_t(2304) * (5120 / 4);     // 2 bits/weight
            const size_t qh_s13_e  = size_t(2304) * (5120 / 32) * 2; // FP16 scale per 32
            const size_t qh_w2_e   = (moe_quant_mode == 1u)
                ? (size_t(5120) * (2304 / 8) * 3)   // QH3: 3 bytes per 8 weights
                : (size_t(5120) * (2304 / 4));      // QH2: 2 bits/weight
            const size_t qh_s2_e   = size_t(5120) * (2304 / 32) * 2;

            L.exp_w1 = mtl.alloc_private_ro(E * qh2_w13_e);
            L.exp_s1 = mtl.alloc_private_ro(E * qh_s13_e);
            L.exp_w3 = mtl.alloc_private_ro(E * qh2_w13_e);
            L.exp_s3 = mtl.alloc_private_ro(E * qh_s13_e);
            L.exp_w2 = mtl.alloc_private_ro(E * qh_w2_e);
            L.exp_s2 = mtl.alloc_private_ro(E * qh_s2_e);

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            MoeParams QP13{E, 2304, 5120, 0, 0, 0.0f};
            mtl.set_pso(enc, PSO_quantize_mxfp4_to_qh2);
            mtl.set_buf(enc, stg_w1, 0, 0); mtl.set_buf(enc, stg_s1, 0, 1);
            mtl.set_buf(enc, L.exp_w1, 0, 2); mtl.set_buf(enc, L.exp_s1, 0, 3);
            mtl.set_bytes(enc, &QP13, sizeof(QP13), 4);
            mtl.disp_tg(enc, MTLSizeMake(5120 / 32, 2304, E), MTLSizeMake(32, 1, 1));

            mtl.set_buf(enc, stg_w3, 0, 0); mtl.set_buf(enc, stg_s3, 0, 1);
            mtl.set_buf(enc, L.exp_w3, 0, 2); mtl.set_buf(enc, L.exp_s3, 0, 3);
            mtl.set_bytes(enc, &QP13, sizeof(QP13), 4);
            mtl.disp_tg(enc, MTLSizeMake(5120 / 32, 2304, E), MTLSizeMake(32, 1, 1));

            MoeParams QP2{E, 5120, 2304, 0, 0, get_unshrink_alpha()};
            mtl.set_pso(enc, (moe_quant_mode == 1u) ? PSO_quantize_mxfp4_to_qh3 : PSO_quantize_mxfp4_to_qh2);
            mtl.set_buf(enc, stg_w2, 0, 0); mtl.set_buf(enc, stg_s2, 0, 1);
            mtl.set_buf(enc, L.exp_w2, 0, 2); mtl.set_buf(enc, L.exp_s2, 0, 3);
            mtl.set_bytes(enc, &QP2, sizeof(QP2), 4);
            mtl.disp_tg(enc, MTLSizeMake(2304 / 32, 5120, E), MTLSizeMake(32, 1, 1));

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
}

class EngineImpl {
public:
    static constexpr int NUM_LAYERS = 40;
    int num_layers_loaded = 40;
    uint32_t max_seq_len = 65536;
    uint32_t max_chunk = 2048;
    bool exact_mode = true;
    bool enable_profile = false;
    bool quant_dense = false;
    uint32_t moe_quant_mode = 0; // 0=MXFP4, 1=QH25, 2=QH2
    float swift_thresh = 0.0f;
    uint32_t safe_draft_k = 0u;
    // On-GPU Coupled Hashed Gumbel-Max + min_p sampler config
    bool     gumbel_active = false;
    float    gumbel_inv_T = 1.0f;
    float    gumbel_minp_delta = -1e29f;
    uint32_t gumbel_seed_lo = 0u;
    uint32_t gumbel_seed_hi = 0u;
    bool head_is_qh4 = false;
    bool has_mtp = false;
    bool mtp_main_x_ready = false;
    bool unbound_loaded = false;
    float unbound_alpha = 0.0f;

    MetalCtx mtl;
    SafetensorsRepo repo;
    EngramNvme engram;
    DsxProfile last_profile{};

    id<MTLBuffer> freqs_swa = nil, freqs_comp = nil;
    id<MTLBuffer> embed_w = nil, norm_w = nil, head_w = nil, head_s = nil;
    std::vector<LayerWeights> layers;
    std::vector<LayerKVCache> kv_caches;

    // DSpark 3-layer MTP
    FP8Weight mtp_main_proj;
    id<MTLBuffer> mtp_main_norm = nil, mtp_out_norm = nil;
    id<MTLBuffer> mtp_markov_embed = nil, mtp_markov_head = nil, mtp_conf_proj = nil;
    id<MTLBuffer> head_w_short = nil, head_s_short = nil, mtp_markov_head_short = nil, b_short_map = nil;
    uint32_t shortlist_size = 0;
    std::vector<LayerWeights> mtp_layers;
    std::vector<LayerKVCache> mtp_kv_caches;

    // Scratch buffers
    id<MTLBuffer> b_tok_ids = nil;
    id<MTLBuffer> b_h = nil, b_h_tmp = nil;
    id<MTLBuffer> b_pre = nil, b_pre_next = nil, b_post = nil, b_comb = nil;
    id<MTLBuffer> b_inv_rms = nil, b_hc_mixes = nil;
    id<MTLBuffer> b_x = nil, b_qr = nil, b_qr_norm = nil, b_q = nil, b_attn_o = nil;
    id<MTLBuffer> b_kv = nil, b_kv_norm = nil, b_win_concat = nil;
    id<MTLBuffer> b_wo_a = nil, b_sub_out = nil;
    id<MTLBuffer> b_comp_kv_raw = nil, b_comp_gate_raw = nil, b_latent = nil;
    id<MTLBuffer> b_idx_q = nil, b_idx_w = nil, b_idx_scores = nil, b_idx_topk = nil, b_idx_hist = nil;
    id<MTLBuffer> b_tree_win_kv = nil, b_tree_comp_kv = nil, b_tree_idx_k = nil, b_tree_tmp_idx = nil;
    id<MTLBuffer> b_eng_in[2] = {nil, nil}, b_eng_next[2] = {nil, nil}, b_eng_kv = nil;
    id<MTLBuffer> b_gate_scores = nil, b_pair_tok = nil, b_pair_exp = nil, b_pair_w = nil;
    id<MTLBuffer> b_moe_mid = nil, b_moe_sorted_tok = nil, b_moe_sorted_w = nil, b_moe_pair_to_s = nil;
    id<MTLBuffer> b_moe_tiles = nil, b_moe_tiles32 = nil;
    id<MTLBuffer> b_moe_ind_w13 = nil, b_moe_ind_w2 = nil, b_moe_sorted_out = nil, b_moe_dedup = nil;
    id<MTLBuffer> b_r2_snap_kv[3] = {nil, nil, nil}, b_r2_snap_gt[3] = {nil, nil, nil};
    id<MTLBuffer> b_sh_mid = nil, b_sh_out = nil;
    id<MTLBuffer> b_h32_tmp = nil, b_h32_sh = nil;
    id<MTLBuffer> b_main_hidden = nil, b_mtp_main_x = nil;
    id<MTLBuffer> b_logits = nil, b_logits_mtp = nil;
    id<MTLBuffer> b_argmax = nil, b_tg_vals = nil, b_tg_idxs = nil, b_conf = nil, b_dummy = nil;

    // Async Engram sync
    id<MTLSharedEvent> eng_event[2] = {nil, nil}, eng_next_ev[2] = {nil, nil};
    uint64_t eng_event_val[2] = {0, 0}, eng_next_val[2] = {0, 0};
    dispatch_group_t eng_prefetch_grp = nullptr;
    uint32_t eng_prefetch_start = UINT32_MAX, eng_prefetch_M = 0;

    // Native Metal 4.1 Vision Tower (32-layer ViT + 3x3 Aligner)
    bool has_vision = false;
    bool chunk_has_img = false;
    uint32_t chunk_img_M = 0;
    id<MTLBuffer> vis_patch_w = nil, vis_patch_b = nil, vis_norm = nil;
    id<MTLBuffer> vis_al_w1 = nil, vis_al_b1 = nil, vis_al_w2 = nil, vis_al_b2 = nil;
    std::vector<VisionBlock> vis_blocks;
    std::vector<uint16_t> vis_img_start, vis_img_end, vis_img_newline;
    id<MTLBuffer> b_img_ov_idx = nil, b_img_mask = nil, b_img_emb = nil;

    std::vector<int32_t> live_tokens;
    std::vector<KVSnapshot> kv_snapshots;

    bool init(const DsxConfig& cfg) {
        auto t0 = std::chrono::steady_clock::now();
        max_seq_len    = cfg.max_seq_len > 0 ? cfg.max_seq_len : 65536u;
        max_chunk      = cfg.max_chunk > 0 ? cfg.max_chunk : 2048u;
        exact_mode     = cfg.exact_mode;
        enable_profile = cfg.enable_profile;
        quant_dense    = cfg.quant_dense;
        moe_quant_mode = cfg.moe_quant_mode;
        swift_thresh   = cfg.swift_thresh;
        const char* env_sdk = std::getenv("DSX_SAFE_DRAFT_K");
        safe_draft_k   = env_sdk ? uint32_t(std::atoi(env_sdk)) : cfg.safe_draft_k;
        head_is_qh4    = cfg.quant_dense;

        if (quant_dense || moe_quant_mode > 0u || swift_thresh > 0.0f || safe_draft_k > 0u) {
            const char* mstr = (moe_quant_mode == 2u) ? "QH2 (2.50bpw)" :
                               ((moe_quant_mode == 1u) ? "QH25 (w13=2.50bpw, w2=3.50bpw)" : "MXFP4 (4.25bpw)");
            std::fprintf(stderr, "[engine] Turbo config: dense=%s | moe=%s | swift_thresh=%.2f | safe_draft_k=%u\n",
                         quant_dense ? "QH4 (4.50bpw)" : "FP8/BF16 lossless", mstr, swift_thresh, safe_draft_k);
        }

        std::string shader_dir = cfg.shader_dir ? cfg.shader_dir : "shaders";
        std::string cache_dir  = cfg.cache_dir ? cfg.cache_dir : "";
        if (!mtl.init(shader_dir, cache_dir)) return false;
        if (!repo.load_index(cfg.model_dir)) return false;
        if (!engram.init(repo, cfg.engram_vocab_size, cfg.engram_comp_vocab, cfg.engram_pad_id,
                         cfg.engram_token_map, cfg.engram_primes, cfg.engram_offsets, cfg.engram_multipliers)) {
            return false;
        }
        if (!mtl.prewarm_all_psos()) return false;

        freqs_swa  = build_rope_table(mtl, 64, max_seq_len, 0,     10000.0,  16.0, 32.0, 1.0);
        freqs_comp = build_rope_table(mtl, 64, max_seq_len, 65536, 160000.0, 16.0, 32.0, 1.0);

        embed_w = load_buf(mtl, repo, "embed.weight");
        norm_w  = load_buf(mtl, repo, "norm.weight");

        int load_layers = NUM_LAYERS;
        if (const char* env_l = std::getenv("DSX_MAX_LAYERS")) {
            int v = std::atoi(env_l);
            if (v > 0 && v <= NUM_LAYERS) load_layers = v;
        }
        num_layers_loaded = load_layers;
        layers.resize(load_layers);
        kv_caches.resize(load_layers);
        for (int i = 0; i < load_layers; ++i) {
            auto& L = layers[i];
            L.layer_id = i;
            L.compress_ratio  = (i < 2) ? 0u : (i < 20 ? 2u : 1u);
            L.is_kv_source    = is_in(i, {2, 8, 14, 20});
            L.is_index_source = is_in(i, {2, 8, 14, 20, 24, 28, 32, 36});
            L.engram_slot     = (i == 1) ? 0 : ((i == 14) ? 1 : -1);
            L.n_routed_experts = 384;
            L.topk_experts     = 6;

            std::string p = "layers." + std::to_string(i) + ".";
            load_layer_common(mtl, repo, p, L, quant_dense, moe_quant_mode);
            if (L.is_kv_source) {
                L.comp_wkv  = load_buf(mtl, repo, p + "attn.compressor.wkv.weight");
                L.comp_norm = load_buf(mtl, repo, p + "attn.compressor.norm.weight");
                if (L.compress_ratio > 1) L.comp_wgate = load_buf(mtl, repo, p + "attn.compressor.wgate.weight");
                L.idx_wk     = load_buf(mtl, repo, p + "attn.indexer.wk.weight");
                L.idx_k_norm = load_buf(mtl, repo, p + "attn.indexer.k_norm.weight");
            }
            if (L.is_index_source) {
                L.idx_wq_b         = load_fp8(mtl, repo, p + "attn.indexer.wq_b", quant_dense);
                L.idx_weights_proj = load_buf(mtl, repo, p + "attn.indexer.weights_proj.weight");
            }
            if (L.engram_slot >= 0) {
                L.eng_wkv      = load_fp8(mtl, repo, p + "engram.wkv", quant_dense);
                L.eng_q_weight = load_buf(mtl, repo, p + "engram.q_weight");
                L.eng_k_weight = load_buf(mtl, repo, p + "engram.k_weight");
            }

            auto& C = kv_caches[i];
            // 256-slot safe ring buffer (zero clobber on M<=128 speculative reject!)
            C.win_kv = mtl.alloc_shared(256ULL * 512ULL * 2ULL);
            if (L.is_kv_source) {
                uint32_t max_comp = max_seq_len / L.compress_ratio;
                C.comp_kv = mtl.alloc_private_rw(size_t(max_comp) * 512ULL * 2ULL);
                C.idx_k   = mtl.alloc_private_rw(size_t(max_comp) * 128ULL * 2ULL);
                if (L.compress_ratio > 1) {
                    C.comp_kv_st = mtl.alloc_shared(512ULL * 4ULL);
                    C.comp_sc_st = mtl.alloc_shared(512ULL * 4ULL);
                }
            }
            if ((i + 1) % 8 == 0 || i + 1 == load_layers) {
                double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[engine] Loaded %d/%d layers (%.1fs)\n", i + 1, load_layers, s);
            }
        }

        if (cfg.enable_dspark && num_layers_loaded == NUM_LAYERS && repo.tensors.count("mtp.0.main_proj.weight")) {
            mtp_main_proj    = load_fp8(mtl, repo, "mtp.0.main_proj", quant_dense);
            mtp_main_norm    = load_buf(mtl, repo, "mtp.0.main_norm.weight");
            mtp_out_norm     = load_buf(mtl, repo, "mtp.2.norm.weight");
            mtp_markov_embed = load_buf(mtl, repo, "mtp.2.markov_head.embed.weight");
            mtp_markov_head  = load_buf(mtl, repo, "mtp.2.markov_head.head.weight");
            mtp_conf_proj    = load_buf(mtl, repo, "mtp.2.confidence_head.proj.weight");
            mtp_layers.resize(3);
            mtp_kv_caches.resize(3);
            for (int s = 0; s < 3; ++s) {
                auto& ML = mtp_layers[s];
                ML.layer_id = 40 + s;
                ML.compress_ratio = 0;
                ML.n_routed_experts = 128;
                ML.topk_experts = 3;
                // Quantize MTP dense to QH4 when quant_dense, keep tiny 1.2 GB MTP MoE in exact MXFP4 for max draft acceptance!
                load_layer_common(mtl, repo, "mtp." + std::to_string(s) + ".", ML, quant_dense, 0u);
                mtp_kv_caches[s].win_kv = mtl.alloc_shared(128ULL * 512ULL * 2ULL);
            }
            has_mtp = true;
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[engine] Loaded 3 DSpark MTP draft layers (total %.1fs)\n", s);
        }

        // Load LM head (and optional DSpark shortlist) in lossless BF16 or QH4 (4.50 bpw)
        if (!head_is_qh4) {
            head_w = load_buf(mtl, repo, "head.weight");
            if (has_mtp && cfg.shortlist_ids && cfg.shortlist_len > 0) {
                std::vector<int32_t> sids(cfg.shortlist_ids, cfg.shortlist_ids + cfg.shortlist_len);
                while (sids.size() % 128u != 0u) sids.push_back(0);
                shortlist_size = uint32_t(sids.size());
                @autoreleasepool {
                    id<MTLBuffer> stg = mtl.alloc_staging(size_t(shortlist_size) * 4u);
                    std::memcpy([stg contents], sids.data(), size_t(shortlist_size) * 4u);
                    b_short_map = mtl.upload_private_ro(stg, size_t(shortlist_size) * 4u);
                }
                head_w_short          = mtl.alloc_private_ro(size_t(shortlist_size) * 5120ULL * 2ULL);
                mtp_markov_head_short = mtl.alloc_private_ro(size_t(shortlist_size) * 256ULL * 2ULL);
                id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                mtl.set_pso(enc, PSO_gather_bf16_rows);
                GatherParams GP1{shortlist_size, 5120};
                mtl.set_buf(enc, head_w, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
                mtl.set_buf(enc, head_w_short, 0, 2); mtl.set_bytes(enc, &GP1, sizeof(GP1), 3);
                mtl.disp_th(enc, MTLSizeMake(5120 / 4, shortlist_size, 1), MTLSizeMake(256, 1, 1));
                GatherParams GP2{shortlist_size, 256};
                mtl.set_buf(enc, mtp_markov_head, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
                mtl.set_buf(enc, mtp_markov_head_short, 0, 2); mtl.set_bytes(enc, &GP2, sizeof(GP2), 3);
                mtl.disp_th(enc, MTLSizeMake(256 / 4, shortlist_size, 1), MTLSizeMake(64, 1, 1));
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::fprintf(stderr, "[engine] Built BF16 draft shortlist: %u / 129280 rows\n", shortlist_size);
            }
        } else {
            @autoreleasepool {
                auto it = repo.tensors.find("head.weight");
                if (it == repo.tensors.end()) {
                    std::fprintf(stderr, "[engine] Missing tensor: head.weight\n");
                    std::abort();
                }
                id<MTLBuffer> stg_head = mtl.alloc_staging(it->second.nbytes);
                if (!repo.read_tensor("head.weight", [stg_head contents], it->second.nbytes)) {
                    std::fprintf(stderr, "[engine] Failed reading head.weight\n");
                    std::abort();
                }
                head_w = mtl.alloc_private_ro(129280ULL * (5120ULL / 2ULL));
                head_s = mtl.alloc_private_ro(129280ULL * (5120ULL / 32ULL) * 2ULL);
                {
                    GemmParams QP{float_bits(get_unshrink_alpha()), 129280u, 5120u};
                    id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    mtl.set_pso(enc, PSO_quantize_bf16_to_qh4);
                    mtl.set_buf(enc, stg_head, 0, 0); mtl.set_buf(enc, head_w, 0, 1);
                    mtl.set_buf(enc, head_s, 0, 2);   mtl.set_bytes(enc, &QP, sizeof(QP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(5120 / 32, 129280, 1), MTLSizeMake(32, 1, 1));
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                if (has_mtp && cfg.shortlist_ids && cfg.shortlist_len > 0) {
                    std::vector<int32_t> sids(cfg.shortlist_ids, cfg.shortlist_ids + cfg.shortlist_len);
                    while (sids.size() % 128u != 0u) sids.push_back(0);
                    shortlist_size = uint32_t(sids.size());
                    id<MTLBuffer> stg_map = mtl.alloc_staging(size_t(shortlist_size) * 4u);
                    std::memcpy([stg_map contents], sids.data(), size_t(shortlist_size) * 4u);
                    b_short_map = mtl.upload_private_ro(stg_map, size_t(shortlist_size) * 4u);

                    id<MTLBuffer> stg_short_bf16 = mtl.alloc_staging(size_t(shortlist_size) * 5120ULL * 2ULL);
                    head_w_short          = mtl.alloc_private_ro(size_t(shortlist_size) * (5120ULL / 2ULL));
                    head_s_short          = mtl.alloc_private_ro(size_t(shortlist_size) * (5120ULL / 32ULL) * 2ULL);
                    mtp_markov_head_short = mtl.alloc_private_ro(size_t(shortlist_size) * 256ULL * 2ULL);

                    id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    mtl.set_pso(enc, PSO_gather_bf16_rows);
                    GatherParams GP1{shortlist_size, 5120};
                    mtl.set_buf(enc, stg_head, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
                    mtl.set_buf(enc, stg_short_bf16, 0, 2); mtl.set_bytes(enc, &GP1, sizeof(GP1), 3);
                    mtl.disp_th(enc, MTLSizeMake(5120 / 4, shortlist_size, 1), MTLSizeMake(256, 1, 1));
                    GatherParams GP2{shortlist_size, 256};
                    mtl.set_buf(enc, mtp_markov_head, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
                    mtl.set_buf(enc, mtp_markov_head_short, 0, 2); mtl.set_bytes(enc, &GP2, sizeof(GP2), 3);
                    mtl.disp_th(enc, MTLSizeMake(256 / 4, shortlist_size, 1), MTLSizeMake(64, 1, 1));

                    GemmParams QPs{float_bits(get_unshrink_alpha()), shortlist_size, 5120u};
                    mtl.set_pso(enc, PSO_quantize_bf16_to_qh4);
                    mtl.set_buf(enc, stg_short_bf16, 0, 0); mtl.set_buf(enc, head_w_short, 0, 1);
                    mtl.set_buf(enc, head_s_short, 0, 2);   mtl.set_bytes(enc, &QPs, sizeof(QPs), 3);
                    mtl.disp_tg(enc, MTLSizeMake(5120 / 32, shortlist_size, 1), MTLSizeMake(32, 1, 1));

                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    std::fprintf(stderr, "[engine] Built QH4 draft shortlist: %u / 129280 rows\n", shortlist_size);
                }
            }
        }

        const uint32_t MC = max_chunk;
        b_tok_ids        = mtl.alloc_shared(size_t(MC) * 4);
        b_h              = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
        b_h_tmp          = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
        b_pre            = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
        b_pre_next       = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
        b_post           = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
        b_comb           = mtl.alloc_private_rw(size_t(MC) * 16 * 4);
        b_inv_rms        = mtl.alloc_private_rw(size_t(MC) * 4);
        b_hc_mixes       = mtl.alloc_private_rw(size_t(MC) * 24 * 4);
        b_x              = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
        b_qr             = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
        b_qr_norm        = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
        b_q              = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
        b_attn_o         = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
        b_kv             = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
        b_kv_norm        = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
        b_win_concat     = mtl.alloc_private_rw(size_t(MC + 128u) * 512 * 2);
        b_wo_a           = mtl.alloc_private_rw(size_t(MC) * 8192 * 2);
        b_sub_out        = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
        b_comp_kv_raw    = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
        b_comp_gate_raw  = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
        b_latent         = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
        b_idx_q          = mtl.alloc_private_rw(size_t(MC) * 32 * 128 * 2);
        b_idx_w          = mtl.alloc_private_rw(size_t(MC) * 32 * 2);
        b_idx_scores     = mtl.alloc_private_rw(size_t(MC) * max_seq_len * 4);
        b_idx_topk       = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
        b_idx_hist       = mtl.alloc_private_rw(12ULL * (2052ULL + 32ULL * 2048ULL) * 4ULL);
        b_tree_win_kv    = mtl.alloc_private_rw(40ULL * 2ULL * 512ULL * 2ULL);
        b_tree_comp_kv   = mtl.alloc_private_rw(4ULL * 2ULL * 512ULL * 2ULL);
        b_tree_idx_k     = mtl.alloc_private_rw(4ULL * 2ULL * 128ULL * 2ULL);
        b_tree_tmp_idx   = mtl.alloc_private_rw(4ULL * 128ULL * 2ULL);
        b_eng_in[0]      = mtl.alloc_shared(size_t(MC) * 6144 * 2);
        b_eng_in[1]      = mtl.alloc_shared(size_t(MC) * 6144 * 2);
        b_eng_next[0]    = mtl.alloc_shared(size_t(MC) * 6144 * 2);
        b_eng_next[1]    = mtl.alloc_shared(size_t(MC) * 6144 * 2);
        b_eng_kv         = mtl.alloc_private_rw(size_t(MC) * 25600 * 2);
        b_gate_scores    = mtl.alloc_private_rw(size_t(MC) * 384 * 4);
        b_pair_tok       = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_pair_exp       = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_pair_w         = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_moe_mid        = mtl.alloc_private_rw(size_t(MC) * 6 * 2304 * 2);
        b_moe_sorted_tok = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_moe_sorted_w   = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_moe_pair_to_s  = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
        b_moe_tiles      = mtl.alloc_private_rw((size_t(MC) * 6 / 16 + 512) * 16);
        b_moe_tiles32    = mtl.alloc_private_rw((size_t(MC) * 6 / 32 + 512) * 16);
        b_moe_ind_w13    = mtl.alloc_private_rw(32);
        b_moe_ind_w2     = mtl.alloc_private_rw(64);
        b_moe_sorted_out = mtl.alloc_private_rw(size_t(MC) * 6 * 5120 * 2);
        b_moe_dedup      = mtl.alloc_private_rw(32768);
        for (int r = 0; r < 3; ++r) {
            b_r2_snap_kv[r] = mtl.alloc_shared(128ULL * 512 * 4);
            b_r2_snap_gt[r] = mtl.alloc_shared(128ULL * 512 * 4);
        }
        b_sh_mid      = mtl.alloc_private_rw(size_t(MC) * 2304 * 2);
        b_sh_out      = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
        if (quant_dense || moe_quant_mode > 0u) {
            b_h32_tmp = mtl.alloc_private_rw(size_t(MC) * 32768 * 2);
            b_h32_sh  = mtl.alloc_private_rw(std::max<size_t>(size_t(MC) * 2304 * 2, 128ULL * 15360 * 2));
        }
        b_main_hidden = mtl.alloc_private_rw(size_t(MC) * 15360 * 2);
        b_mtp_main_x  = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
        b_logits      = mtl.alloc_shared(128ULL * 129280ULL * 4);
        b_logits_mtp  = mtl.alloc_private_rw(11ULL * 129280ULL * 4);
        b_argmax      = mtl.alloc_shared(1024);
        b_tg_vals     = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
        b_tg_idxs     = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
        b_conf        = mtl.alloc_shared(128);
        b_dummy       = mtl.alloc_private_rw(256);

        b_img_ov_idx  = mtl.alloc_shared(size_t(MC) * 4ULL);
        b_img_mask    = mtl.alloc_shared(size_t(MC));
        b_img_emb     = mtl.alloc_shared(size_t(MC) * 5120ULL * 2ULL);
        std::memset([b_img_mask contents], 0, size_t(MC));

        if (repo.tensors.count("vision.patch_embed.proj.weight") && repo.tensors.count("aligner.w1.weight")) {
            auto tv0 = std::chrono::steady_clock::now();
            @autoreleasepool {
                auto it = repo.tensors.find("vision.patch_embed.proj.weight");
                std::vector<uint16_t> raw_pw(1024ULL * 588ULL);
                if (!repo.read_tensor(it->first, raw_pw.data(), raw_pw.size() * 2ULL)) {
                    std::fprintf(stderr, "[engine] Failed reading vision.patch_embed.proj.weight\n");
                    std::abort();
                }
                id<MTLBuffer> stg = mtl.alloc_staging(1024ULL * 608ULL * 2ULL);
                uint16_t* dst = (uint16_t*)[stg contents];
                std::memset(dst, 0, 1024ULL * 608ULL * 2ULL);
                for (size_t r = 0; r < 1024ULL; ++r) {
                    std::memcpy(dst + r * 608ULL, raw_pw.data() + r * 588ULL, 588ULL * 2ULL);
                }
                vis_patch_w = mtl.upload_private_ro(stg, 1024ULL * 608ULL * 2ULL);
            }
            vis_patch_b = load_buf(mtl, repo, "vision.patch_embed.proj.bias");
            vis_norm    = load_buf(mtl, repo, "vision.norm.weight");
            vis_al_w1   = load_buf(mtl, repo, "aligner.w1.weight");
            vis_al_b1   = load_buf(mtl, repo, "aligner.w1.bias");
            vis_al_w2   = load_buf(mtl, repo, "aligner.w2.weight");
            vis_al_b2   = load_buf(mtl, repo, "aligner.w2.bias");
            vis_blocks.resize(32);
            for (int b = 0; b < 32; ++b) {
                std::string vp = "vision.blocks." + std::to_string(b) + ".";
                vis_blocks[b].norm1 = load_buf(mtl, repo, vp + "norm1.weight");
                vis_blocks[b].norm2 = load_buf(mtl, repo, vp + "norm2.weight");
                vis_blocks[b].wqkv  = load_buf(mtl, repo, vp + "attn.wqkv.weight");
                vis_blocks[b].bqkv  = load_buf(mtl, repo, vp + "attn.wqkv.bias");
                vis_blocks[b].wo    = load_buf(mtl, repo, vp + "attn.wo.weight");
                vis_blocks[b].bo    = load_buf(mtl, repo, vp + "attn.wo.bias");
                vis_blocks[b].w1    = load_buf(mtl, repo, vp + "mlp.w1.weight");
                vis_blocks[b].w2    = load_buf(mtl, repo, vp + "mlp.w2.weight");
            }
            vis_img_start.resize(5120);
            vis_img_end.resize(5120);
            vis_img_newline.resize(5120);
            repo.read_tensor("image_start",   vis_img_start.data(),   5120ULL * 2ULL);
            repo.read_tensor("image_end",     vis_img_end.data(),     5120ULL * 2ULL);
            repo.read_tensor("image_newline", vis_img_newline.data(), 5120ULL * 2ULL);
            has_vision = true;
            double vs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
            std::fprintf(stderr, "[engine] Loaded 32-layer BF16 Vision Tower + 3x3 Aligner (%.2fs)\n", vs);
        }

        eng_event[0]   = [mtl.device newSharedEvent];
        eng_event[1]   = [mtl.device newSharedEvent];
        eng_next_ev[0] = [mtl.device newSharedEvent];
        eng_next_ev[1] = [mtl.device newSharedEvent];

        reset_kv();
        mtl.commit_residency();
        return true;
    }

    void wait_engram_prefetch() {
        if (eng_prefetch_grp) {
            dispatch_group_wait(eng_prefetch_grp, DISPATCH_TIME_FOREVER);
            eng_prefetch_grp = nullptr;
        }
        eng_prefetch_M = 0;
        eng_prefetch_start = UINT32_MAX;
    }

    void prepare_engram(const int32_t* token_ids, uint32_t count, uint32_t start_pos) {
        wait_engram_prefetch();
        if (count > 0) engram.update_tokens(token_ids, count, start_pos);
    }

    void reset_kv() {
        wait_engram_prefetch();
        mtp_main_x_ready = false;
        engram.reset();
        live_tokens.clear();
        for (auto& c : kv_caches) {
            std::memset([c.win_kv contents], 0, [c.win_kv length]);
            if (c.comp_kv_st) std::memset([c.comp_kv_st contents], 0, [c.comp_kv_st length]);
            if (c.comp_sc_st) {
                float* p = (float*)[c.comp_sc_st contents];
                for (int j = 0; j < 512; ++j) p[j] = -1e30f;
            }
        }
        for (auto& c : mtp_kv_caches) {
            std::memset([c.win_kv contents], 0, [c.win_kv length]);
        }
    }

    inline void encode_hadamard32(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> X, id<MTLBuffer> Out, uint32_t M, uint32_t K, size_t x_off = 0) {
        GemmParams P{M, 0u, K};
        mtl.set_pso(enc, PSO_hadamard32_bf16);
        mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, Out, 0, 1);
        mtl.set_bytes(enc, &P, sizeof(P), 2);
        mtl.disp_tg(enc, MTLSizeMake(K / 32u, M, 1), MTLSizeMake(32, 1, 1));
    }

    inline void encode_fp8_linear(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> X, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M, size_t x_off = 0) {
        GemmParams P{M, W.N, W.K};
        if (M >= 1 && M <= 12) {
            static const PsoId k_fp8[13] = {
                PSO_COUNT, PSO_fp8_gemv_m1, PSO_fp8_gemv_m2, PSO_fp8_gemv_m3, PSO_fp8_gemv_m4,
                PSO_fp8_gemv_m5, PSO_fp8_gemv_m6, PSO_fp8_gemv_m7, PSO_fp8_gemv_m8,
                PSO_fp8_gemv_m9, PSO_fp8_gemv_m10, PSO_fp8_gemv_m11, PSO_fp8_gemv_m12
            };
            static const PsoId k_qh4[13] = {
                PSO_COUNT, PSO_qh4_gemv_m1, PSO_qh4_gemv_m2, PSO_qh4_gemv_m3, PSO_qh4_gemv_m4,
                PSO_qh4_gemv_m5, PSO_qh4_gemv_m6, PSO_qh4_gemv_m7, PSO_qh4_gemv_m8,
                PSO_qh4_gemv_m9, PSO_qh4_gemv_m10, PSO_qh4_gemv_m11, PSO_qh4_gemv_m12
            };
            mtl.set_pso(enc, W.is_qh4 ? k_qh4[M] : k_fp8[M]);
            mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W.w, 0, 1);
            mtl.set_buf(enc, W.s, 0, 2);   mtl.set_buf(enc, Y, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            uint32_t gx = (M <= 5) ? ((W.N + 7u) / 8u) : ((W.N + 3u) / 4u);
            mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else if (W.N >= 1280 && M >= 64) {
            mtl.set_pso(enc, W.is_qh4 ? PSO_qh4_gemm_prefill_nax_64x128 : PSO_fp8_gemm_prefill_nax_64x128);
            mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W.w, 0, 1);
            mtl.set_buf(enc, W.s, 0, 2);   mtl.set_buf(enc, Y, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            mtl.disp_tg(enc, MTLSizeMake((W.N + 127u) / 128u, (M + 63u) / 64u, 1), MTLSizeMake(256, 1, 1));
        } else {
            mtl.set_pso(enc, W.is_qh4 ? PSO_qh4_gemm_prefill_nax_64x64 : PSO_fp8_gemm_prefill_nax_64x64);
            mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W.w, 0, 1);
            mtl.set_buf(enc, W.s, 0, 2);   mtl.set_buf(enc, Y, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            mtl.disp_tg(enc, MTLSizeMake((W.N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    inline void encode_wo_a(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> O, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M, bool out_h32 = false) {
        GroupParams GP{M, 8, 1024, 4096};
        if (M >= 1 && M <= 12) {
            if (W.is_qh4 && out_h32) {
                static const PsoId k_qh4_h32[13] = {
                    PSO_COUNT, PSO_qh4_wo_a_h32_m1, PSO_qh4_wo_a_h32_m2, PSO_qh4_wo_a_h32_m3, PSO_qh4_wo_a_h32_m4,
                    PSO_qh4_wo_a_h32_m5, PSO_qh4_wo_a_h32_m6, PSO_qh4_wo_a_h32_m7, PSO_qh4_wo_a_h32_m8,
                    PSO_qh4_wo_a_h32_m9, PSO_qh4_wo_a_h32_m10, PSO_qh4_wo_a_h32_m11, PSO_qh4_wo_a_h32_m12
                };
                mtl.set_pso(enc, k_qh4_h32[M]);
                mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
                mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
                mtl.set_bytes(enc, &GP, sizeof(GP), 4);
                mtl.disp_tg(enc, MTLSizeMake(1024u / 32u, 8, 1), MTLSizeMake(256, 1, 1));
                return;
            }
            static const PsoId k_fp8[13] = {
                PSO_COUNT, PSO_wo_a_fp8_m1, PSO_wo_a_fp8_m2, PSO_wo_a_fp8_m3, PSO_wo_a_fp8_m4,
                PSO_wo_a_fp8_m5, PSO_wo_a_fp8_m6, PSO_wo_a_fp8_m7, PSO_wo_a_fp8_m8,
                PSO_wo_a_fp8_m9, PSO_wo_a_fp8_m10, PSO_wo_a_fp8_m11, PSO_wo_a_fp8_m12
            };
            static const PsoId k_qh4[13] = {
                PSO_COUNT, PSO_qh4_wo_a_m1, PSO_qh4_wo_a_m2, PSO_qh4_wo_a_m3, PSO_qh4_wo_a_m4,
                PSO_qh4_wo_a_m5, PSO_qh4_wo_a_m6, PSO_qh4_wo_a_m7, PSO_qh4_wo_a_m8,
                PSO_qh4_wo_a_m9, PSO_qh4_wo_a_m10, PSO_qh4_wo_a_m11, PSO_qh4_wo_a_m12
            };
            mtl.set_pso(enc, W.is_qh4 ? k_qh4[M] : k_fp8[M]);
            mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
            mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
            mtl.set_bytes(enc, &GP, sizeof(GP), 4);
            uint32_t gx = (M <= 5) ? (1024u / 8u) : (1024u / 4u);
            mtl.disp_tg(enc, MTLSizeMake(gx, 8, 1), MTLSizeMake(128, 1, 1));
        } else {
            mtl.set_pso(enc, W.is_qh4 ? PSO_qh4_wo_a_prefill_nax : PSO_wo_a_fp8_prefill_nax);
            mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
            mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
            mtl.set_bytes(enc, &GP, sizeof(GP), 4);
            mtl.disp_tg(enc, MTLSizeMake(1024u / 64u, (M + 63u) / 64u, 8), MTLSizeMake(128, 1, 1));
        }
    }

    inline void encode_shared_w13(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> X, const LayerWeights& L, id<MTLBuffer> Out, uint32_t M) {
        MoeParams MP{M, 2304, 5120, 1, M, 10.0f};
        const bool qh4 = L.shared_w1.is_qh4;
        if (M >= 1 && M <= 12) {
            static const PsoId k_fp8[13] = {
                PSO_COUNT, PSO_shared_w13_m1, PSO_shared_w13_m2, PSO_shared_w13_m3, PSO_shared_w13_m4,
                PSO_shared_w13_m5, PSO_shared_w13_m6, PSO_shared_w13_m7, PSO_shared_w13_m8,
                PSO_shared_w13_m9, PSO_shared_w13_m10, PSO_shared_w13_m11, PSO_shared_w13_m12
            };
            static const PsoId k_qh4[13] = {
                PSO_COUNT, PSO_qh4_shared_w13_m1, PSO_qh4_shared_w13_m2, PSO_qh4_shared_w13_m3, PSO_qh4_shared_w13_m4,
                PSO_qh4_shared_w13_m5, PSO_qh4_shared_w13_m6, PSO_qh4_shared_w13_m7, PSO_qh4_shared_w13_m8,
                PSO_qh4_shared_w13_m9, PSO_qh4_shared_w13_m10, PSO_qh4_shared_w13_m11, PSO_qh4_shared_w13_m12
            };
            mtl.set_pso(enc, qh4 ? k_qh4[M] : k_fp8[M]);
            mtl.set_buf(enc, X, 0, 0);
            mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
            mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
            mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
            uint32_t gx = (M <= 4) ? ((2304u + 7u) / 8u) : ((2304u + 3u) / 4u);
            mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            mtl.set_pso(enc, qh4 ? PSO_qh4_shared_w13_prefill_nax : PSO_shared_w13_swiglu_prefill_nax);
            mtl.set_buf(enc, X, 0, 0);
            mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
            mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
            mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
            mtl.disp_tg(enc, MTLSizeMake((2304u + 31u) / 32u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    inline void encode_bf16_linear(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
                                   uint32_t M, uint32_t N, uint32_t K, bool to_f32, size_t x_off = 0) {
        GemmParams P{M, N, K};
        if (M <= 12) {
            mtl.set_pso(enc, to_f32 ? PSO_bf16_gemv_multi_f32 : PSO_bf16_gemv_multi_bf16);
            mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
            mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
            mtl.disp_tg(enc, MTLSizeMake((N + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            mtl.set_pso(enc, to_f32 ? PSO_bf16_gemm_prefill_nax_f32 : PSO_bf16_gemm_prefill_nax_bf16);
            mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
            mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
            mtl.disp_tg(enc, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    inline void encode_hc_rms(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> cur_h, uint32_t M) {
        HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
        mtl.set_pso(enc, PSO_hc_rms_only);
        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_inv_rms, 0, 1);
        mtl.set_bytes(enc, &HP, sizeof(HP), 2);
        mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
    }

    inline void encode_hc_dots(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> cur_h, id<MTLBuffer> hc_fn, uint32_t M) {
        HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
        if (M <= 12) {
            mtl.set_pso(enc, PSO_hc_mixes_dots_multi);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
            mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
            mtl.set_bytes(enc, &HP, sizeof(HP), 4);
            mtl.disp_tg(enc, MTLSizeMake(24, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            mtl.set_pso(enc, PSO_hc_mixes_dots_prefill);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
            mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
            mtl.set_bytes(enc, &HP, sizeof(HP), 4);
            mtl.disp_tg(enc, MTLSizeMake(1, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    inline void encode_hc_sinkhorn(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> hc_scale, id<MTLBuffer> hc_base,
                                   id<MTLBuffer> out_pre, uint32_t M) {
        HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
        mtl.set_pso(enc, PSO_hc_sinkhorn_finish);
        mtl.set_buf(enc, b_hc_mixes, 0, 0); mtl.set_buf(enc, hc_scale, 0, 1);
        mtl.set_buf(enc, hc_base, 0, 2);    mtl.set_buf(enc, out_pre, 0, 3);
        mtl.set_buf(enc, b_post, 0, 4);     mtl.set_buf(enc, b_comb, 0, 5);
        mtl.set_bytes(enc, &HP, sizeof(HP), 6);
        mtl.disp_th(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
    }

    void encode_moe_ffn(id<MTLComputeCommandEncoder> enc, const LayerWeights& L,
                        id<MTLBuffer> cur_h, id<MTLBuffer> nxt_pre, uint32_t M, size_t img_mask_off = 0,
                        uint32_t tree_trunk = 0u, bool allow_safe_k = false) {
        const float sw = (M <= 12u && L.topk_experts == 6u) ? swift_thresh : 0.0f;
        const uint32_t sdk = (allow_safe_k && M >= 2u && M <= 12u && L.topk_experts == 6u) ? safe_draft_k : 0u;
        MoeGateParams MGP{M, L.n_routed_experts, 5120, L.topk_experts, 1.5f, sw, sdk, tree_trunk};
        const uint32_t mq = L.moe_quant_mode;
        // Note: caller's hc_post_rms_pre_norm_h32 already produced b_h32_tmp = H32(b_x)!

        // WAVE A (concurrent): hc_ffn_dots + moe_gate_scores + shared_w13
        encode_hc_dots(enc, cur_h, L.hc_ffn_fn, M);
        if (M <= 12) {
            mtl.set_pso(enc, PSO_moe_gate_scores_multi);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
            mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &MGP, sizeof(MGP), 3);
            mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            GemmParams GP{M, L.n_routed_experts, 5120};
            mtl.set_pso(enc, PSO_bf16_gemm_prefill_nax_moe_gate);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
            mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &GP, sizeof(GP), 3);
            mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
        encode_shared_w13(enc, L.shared_w1.is_qh4 ? b_h32_tmp : b_x, L, b_sh_mid, M);
        mtl.barrier(enc);

        const uint32_t npairs = M * L.topk_experts;
        if (M == 1u) {
            encode_hc_sinkhorn(enc, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, M);
            mtl.set_pso(enc, PSO_moe_gate_select_topk);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
            mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
            mtl.set_buf(enc, L.gate_bias_vl, 0, 6); mtl.set_buf(enc, b_img_mask, img_mask_off, 7);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
            if (L.shared_w2.is_qh4) encode_hadamard32(enc, b_sh_mid, b_h32_sh, M, 2304u);
            else                    encode_fp8_linear(enc, b_sh_mid, L.shared_w2, b_sh_out, M);
            mtl.barrier(enc);

            MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
            mtl.set_pso(enc, (mq > 0u) ? PSO_qh2_moe_w13_swiglu_h32_m1 : PSO_mxfp4_moe_w13_swiglu_m1);
            mtl.set_buf(enc, (mq > 0u) ? b_h32_tmp : b_x, 0, 0);
            mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
            mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
            mtl.set_buf(enc, b_pair_tok, 0, 5); mtl.set_buf(enc, b_pair_exp, 0, 6);
            mtl.set_buf(enc, b_pair_w, 0, 7); mtl.set_buf(enc, b_moe_mid, 0, 8);
            mtl.set_bytes(enc, &MP13, sizeof(MP13), 9);
            if (mq > 0u) {
                mtl.disp_tg(enc, MTLSizeMake(2304u / 32u, npairs, 1), MTLSizeMake(256, 1, 1));
            } else {
                mtl.disp_tg(enc, MTLSizeMake((2304u + 7u) / 8u, npairs, 1), MTLSizeMake(128, 1, 1));
            }
            if (L.shared_w2.is_qh4) encode_fp8_linear(enc, b_h32_sh, L.shared_w2, b_sh_out, M);
            mtl.barrier(enc);

            // b_moe_mid is already H32-transformed for mq > 0u (eliminates 40 hadamard32 dispatches + 40 barriers!)
            MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
            PsoId w2_pso = (mq == 2u) ? PSO_qh2_moe_w2_reduce_add_shared_m1 :
                           ((mq == 1u) ? PSO_qh3_moe_w2_reduce_add_shared_m1 : PSO_mxfp4_moe_w2_reduce_add_shared_m1);
            mtl.set_pso(enc, w2_pso);
            mtl.set_buf(enc, b_moe_mid, 0, 0);
            mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
            mtl.set_buf(enc, b_pair_exp, 0, 3); mtl.set_buf(enc, b_sh_out, 0, 4);
            mtl.set_buf(enc, b_sub_out, 0, 5); mtl.set_bytes(enc, &MP2, sizeof(MP2), 6);
            uint32_t w2_gx = (mq == 1u) ? 5120u : ((5120u + 7u) / 8u);
            mtl.disp_tg(enc, MTLSizeMake(w2_gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else if (M <= 12u && !chunk_has_img) {
            encode_hc_sinkhorn(enc, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, M);
            mtl.set_pso(enc, PSO_moe_gate_select_and_dedup);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, b_moe_dedup, 0, 2);
            mtl.set_buf(enc, b_moe_ind_w13, 0, 3); mtl.set_buf(enc, b_moe_ind_w2, 0, 4);
            mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
            mtl.set_buf(enc, b_pair_tok, 0, 6);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(M * 32u, 1, 1));
            if (L.shared_w2.is_qh4) encode_hadamard32(enc, b_sh_mid, b_h32_sh, M, 2304u);
            else                    encode_fp8_linear(enc, b_sh_mid, L.shared_w2, b_sh_out, M);
            mtl.barrier(enc);

            MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
            mtl.set_pso(enc, (mq > 0u) ? PSO_qh2_moe_w13_h32_dedup : PSO_mxfp4_moe_w13_dedup);
            mtl.set_buf(enc, (mq > 0u) ? b_h32_tmp : b_x, 0, 0);
            mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
            mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
            mtl.set_buf(enc, b_moe_dedup, 0, 5); mtl.set_buf(enc, b_moe_mid, 0, 6);
            mtl.set_bytes(enc, &MP13, sizeof(MP13), 7);
            if (mq > 0u) {
                mtl.disp_ind(enc, b_moe_ind_w13, 12, MTLSizeMake(256, 1, 1));
            } else {
                mtl.disp_ind(enc, b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));
            }
            if (L.shared_w2.is_qh4) encode_fp8_linear(enc, b_h32_sh, L.shared_w2, b_sh_out, M);
            mtl.barrier(enc);

            // b_moe_mid is already H32-transformed for mq > 0u (eliminates 43 hadamard32 dispatches + 43 barriers!)
            MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
            PsoId w2_pso = (mq == 2u) ? PSO_qh2_moe_w2_dedup :
                           ((mq == 1u) ? PSO_qh3_moe_w2_dedup : PSO_mxfp4_moe_w2_dedup);
            mtl.set_pso(enc, w2_pso);
            mtl.set_buf(enc, b_moe_mid, 0, 0);
            mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
            mtl.set_buf(enc, b_moe_dedup, 0, 3); mtl.set_buf(enc, b_moe_sorted_out, 0, 4);
            mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
            mtl.disp_ind(enc, b_moe_ind_w2, 0, MTLSizeMake(128, 1, 1));
            // Pair reduction is fused directly into moe_reduce_hc_post_* by caller!
        } else {
            encode_hc_sinkhorn(enc, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, M);
            mtl.set_pso(enc, PSO_moe_gate_select_topk);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
            mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
            mtl.set_buf(enc, L.gate_bias_vl, 0, 6); mtl.set_buf(enc, b_img_mask, img_mask_off, 7);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
            if (L.shared_w2.is_qh4) {
                encode_hadamard32(enc, b_sh_mid, b_h32_sh, M, 2304u);
            } else {
                encode_fp8_linear(enc, b_sh_mid, L.shared_w2, b_sh_out, M);
            }
            mtl.barrier(enc);

            MoeParams BP{M, L.n_routed_experts, 5120, L.topk_experts, npairs, 10.0f};
            mtl.set_pso(enc, PSO_moe_build_buckets_and_tiles);
            mtl.set_buf(enc, b_pair_tok, 0, 0); mtl.set_buf(enc, b_pair_exp, 0, 1);
            mtl.set_buf(enc, b_pair_w, 0, 2);   mtl.set_buf(enc, b_moe_sorted_tok, 0, 3);
            mtl.set_buf(enc, b_moe_sorted_w, 0, 4); mtl.set_buf(enc, b_moe_pair_to_s, 0, 5);
            mtl.set_buf(enc, b_moe_tiles, 0, 6);    mtl.set_buf(enc, b_moe_tiles32, 0, 7);
            mtl.set_buf(enc, b_moe_ind_w13, 0, 8);  mtl.set_buf(enc, b_moe_ind_w2, 0, 9);
            mtl.set_bytes(enc, &BP, sizeof(BP), 10);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            if (L.shared_w2.is_qh4) {
                encode_fp8_linear(enc, b_h32_sh, L.shared_w2, b_sh_out, M);
            }
            mtl.barrier(enc);

            MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
            mtl.set_pso(enc, (mq > 0u) ? PSO_qh2_grouped_w13_swiglu_nax_32 : PSO_mxfp4_grouped_w13_swiglu_nax_32);
            mtl.set_buf(enc, (mq > 0u) ? b_h32_tmp : b_x, 0, 0);
            mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
            mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
            mtl.set_buf(enc, b_moe_sorted_tok, 0, 5); mtl.set_buf(enc, b_moe_sorted_w, 0, 6);
            mtl.set_buf(enc, b_moe_tiles32, 0, 7);    mtl.set_buf(enc, b_moe_mid, 0, 8);
            mtl.set_bytes(enc, &MP13, sizeof(MP13), 9);
            mtl.disp_ind(enc, b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));

            mtl.set_pso(enc, (mq > 0u) ? PSO_qh2_grouped_w13_swiglu_nax_16 : PSO_mxfp4_grouped_w13_swiglu_nax_16);
            mtl.set_buf(enc, b_moe_tiles, 0, 7);
            mtl.disp_ind(enc, b_moe_ind_w13, 12, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            if (mq > 0u) {
                encode_hadamard32(enc, b_moe_mid, b_h32_tmp, npairs, 2304u);
                mtl.barrier(enc);
            }

            MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
            PsoId w2_nax = (mq == 2u) ? PSO_qh2_grouped_w2_nax_32 :
                           ((mq == 1u) ? PSO_qh3_grouped_w2_nax_32 : PSO_mxfp4_grouped_w2_nax_32);
            mtl.set_pso(enc, w2_nax);
            mtl.set_buf(enc, (mq > 0u) ? b_h32_tmp : b_moe_mid, 0, 0);
            mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
            mtl.set_buf(enc, b_moe_tiles32, 0, 3); mtl.set_buf(enc, b_moe_sorted_out, 0, 4);
            mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
            mtl.disp_ind(enc, b_moe_ind_w2, 0, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            mtl.set_pso(enc, PSO_moe_unpermute_add_shared);
            mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_moe_pair_to_s, 0, 1);
            mtl.set_buf(enc, b_sh_out, 0, 2); mtl.set_buf(enc, b_sub_out, 0, 3);
            mtl.set_bytes(enc, &MP2, sizeof(MP2), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, M, 1), MTLSizeMake(256, 1, 1));
        }
    }

    int32_t forward(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                    bool return_all_logits, bool seed_mtp_kv, bool greedy_only, int ced_mode,
                    uint32_t prefetch_start, uint32_t prefetch_M, uint32_t trunk_len,
                    double* gpu_ms_out) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            const bool is_tree = (trunk_len >= 2u && trunk_len < M && (M - trunk_len) <= 2u && M <= 12u);
            const uint32_t eff_trunk = is_tree ? trunk_len : M;
            const uint32_t n_alt = is_tree ? (M - trunk_len) : 0u;
            const uint32_t tree_trunk = is_tree ? trunk_len : 0u;

            if (live_tokens.size() < start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk, 0);
            std::memcpy(live_tokens.data() + start_pos, token_ids, eff_trunk * sizeof(int32_t));
            if (live_tokens.size() > start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk);

            // Staggered L1-first + double-buffered next-chunk async Engram pipeline
            dispatch_group_t eng_grp = nullptr;
            uint64_t l1_ev = 0, l14_ev = 0;

            if (M >= 16u) {
                bool prefetch_hit = (eng_prefetch_M == M && eng_prefetch_start == start_pos);
                if (prefetch_hit) {
                    std::swap(b_eng_in[0], b_eng_next[0]);
                    std::swap(b_eng_in[1], b_eng_next[1]);
                    std::swap(eng_event[0], eng_next_ev[0]);
                    std::swap(eng_event[1], eng_next_ev[1]);
                    std::swap(eng_event_val[0], eng_next_val[0]);
                    std::swap(eng_event_val[1], eng_next_val[1]);
                    l1_ev  = eng_event_val[0];
                    l14_ev = eng_event_val[1];
                    eng_grp = eng_prefetch_grp;
                    eng_prefetch_grp = nullptr;
                    eng_prefetch_M = 0;
                    eng_prefetch_start = UINT32_MAX;

                    if (prefetch_M > 0u) {
                        eng_prefetch_grp = dispatch_group_create();
                        eng_prefetch_start = prefetch_start;
                        eng_prefetch_M = prefetch_M;
                        uint64_t nl1 = ++eng_next_val[0], nl14 = ++eng_next_val[1];
                        uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                        uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                        id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                        const EngramNvme* eh = &engram;
                        dispatch_group_t prev_grp = eng_grp;
                        dispatch_group_async(eng_prefetch_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            if (prev_grp) dispatch_group_wait(prev_grp, DISPATCH_TIME_FOREVER);
                            eh->fetch_engram_bf16(0, prefetch_start, prefetch_M, nd0); nev0.signaledValue = nl1;
                            eh->fetch_engram_bf16(1, prefetch_start, prefetch_M, nd1); nev1.signaledValue = nl14;
                        });
                    }
                } else {
                    wait_engram_prefetch();
                    if (engram.seq_cache.size() < start_pos + M || prefetch_M == 0u)
                        engram.update_tokens(token_ids, M, start_pos);
                    l1_ev  = ++eng_event_val[0];
                    l14_ev = ++eng_event_val[1];
                    uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                    uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                    id<MTLSharedEvent> ev0 = eng_event[0], ev1 = eng_event[1];
                    const EngramNvme* eh = &engram;

                    if (prefetch_M > 0u) {
                        eng_prefetch_grp = dispatch_group_create();
                        eng_prefetch_start = prefetch_start;
                        eng_prefetch_M = prefetch_M;
                        uint64_t nl1 = ++eng_next_val[0], nl14 = ++eng_next_val[1];
                        uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                        uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                        id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                        dispatch_group_async(eng_prefetch_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            eh->fetch_engram_bf16(0, start_pos, M, dst0); ev0.signaledValue = l1_ev;
                            eh->fetch_engram_bf16(1, start_pos, M, dst1); ev1.signaledValue = l14_ev;
                            eh->fetch_engram_bf16(0, prefetch_start, prefetch_M, nd0); nev0.signaledValue = nl1;
                            eh->fetch_engram_bf16(1, prefetch_start, prefetch_M, nd1); nev1.signaledValue = nl14;
                        });
                    } else {
                        eng_grp = dispatch_group_create();
                        dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            eh->fetch_engram_bf16(0, start_pos, M, dst0); ev0.signaledValue = l1_ev;
                            eh->fetch_engram_bf16(1, start_pos, M, dst1); ev1.signaledValue = l14_ev;
                        });
                    }
                }
            } else {
                wait_engram_prefetch();
                engram.update_tokens(token_ids, eff_trunk, start_pos);
                int32_t lt0 = (n_alt >= 1u) ? token_ids[trunk_len] : 0;
                int32_t lt1 = (n_alt >= 2u) ? token_ids[trunk_len + 1u] : 0;
                eng_grp = dispatch_group_create();
                l1_ev  = ++eng_event_val[0];
                l14_ev = ++eng_event_val[1];
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                id<MTLSharedEvent> ev0 = eng_event[0], ev1 = eng_event[1];
                const EngramNvme* eh = &engram;
                dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                    if (is_tree) { int32_t lts[2] = {lt0, lt1}; eh->fetch_engram_tree_bf16(0, start_pos, trunk_len, lts, n_alt, dst0); }
                    else         { eh->fetch_engram_bf16(0, start_pos, M, dst0); }
                    ev0.signaledValue = l1_ev;
                });
                dispatch_group_async(eng_grp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                    if (is_tree) { int32_t lts[2] = {lt0, lt1}; eh->fetch_engram_tree_bf16(1, start_pos, trunk_len, lts, n_alt, dst1); }
                    else         { eh->fetch_engram_bf16(1, start_pos, M, dst1); }
                    ev1.signaledValue = l14_ev;
                });
            }

            std::memcpy([b_tok_ids contents], token_ids, M * sizeof(int32_t));
            bool is_prefill = (M > 12u);
            int eff_ced = (ced_mode < 0) ? ((is_prefill && start_pos == 0 && M > 128) ? 2 : 0) : ced_mode;
            bool do_ced_skip = (eff_ced > 0);
            uint32_t cur_M = M, cur_start_pos = start_pos;

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
            id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

            {
                NormParams NP{cur_M, 5120, 0.0f};
                mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
                mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
                mtl.set_buf(enc, cur_h, 0, 2);     mtl.set_buf(enc, cur_pre, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
                if (chunk_has_img) {
                    mtl.set_pso(enc, PSO_embed_override_expand_hc);
                    mtl.set_buf(enc, b_img_ov_idx, 0, 0); mtl.set_buf(enc, b_img_emb, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2);        mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                    mtl.barrier(enc);
                }
            }

            id<MTLBuffer> shared_comp_kv = b_dummy;
            id<MTLBuffer> shared_idx_k   = b_dummy;
            size_t shared_alt_comp_off = 0, shared_alt_idx_off = 0;
            uint32_t shared_alt_comp_pos = 0xFFFFFFFFu;
            uint32_t shared_topk_len = 0;
            bool pre_already_ready = false;
            bool ced_encoder_only = false;

            bool dbg = (std::getenv("DSX_DEBUG") != nullptr);
            auto dbg_bf16 = [&](const char* tag, id<MTLBuffer> buf, size_t n_elems) {
                if (!dbg) return;
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                id<MTLBuffer> stg = mtl.alloc_staging(n_elems * 2);
                id<MTLCommandBuffer> bcb = [mtl.queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
                [bl copyFromBuffer:buf sourceOffset:0 toBuffer:stg destinationOffset:0 size:n_elems * 2];
                [bl endEncoding]; [bcb commit]; [bcb waitUntilCompleted];
                const uint16_t* p = (const uint16_t*)[stg contents];
                double sum_sq = 0.0; float mx = 0.0f; size_t nans = 0;
                float first4[4] = {0,0,0,0};
                for (size_t k = 0; k < n_elems; ++k) {
                    uint32_t bits = uint32_t(p[k]) << 16;
                    float f; std::memcpy(&f, &bits, 4);
                    if (k < 4) first4[k] = f;
                    if (!std::isfinite(f)) ++nans;
                    else { sum_sq += double(f)*double(f); mx = std::max(mx, std::fabs(f)); }
                }
                std::fprintf(stderr, "[DBG M=%u] %-24s rms=%.4f max=%.4f nan=%zu first4=[%.4f %.4f %.4f %.4f]\n",
                             cur_M, tag, std::sqrt(sum_sq / std::max<size_t>(1, n_elems - nans)), mx, nans,
                             first4[0], first4[1], first4[2], first4[3]);
                cb = [mtl.queue commandBuffer];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            };

            last_profile = DsxProfile{};
            auto sync_stage = [&](double& accum_ms) {
                if (!enable_profile) return;
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double g0 = [cb GPUStartTime], g1 = [cb GPUEndTime];
                if (g1 > g0) accum_ms += (g1 - g0) * 1000.0;
                cb = [mtl.queue commandBuffer];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            };

            for (int i = 0; i < num_layers_loaded; ++i) {
                if (i == 1) {
                    [enc endEncoding]; [cb commit];
                    if (enable_profile) {
                        [cb waitUntilCompleted];
                    }
                    auto ew0 = std::chrono::steady_clock::now();
                    cb = [mtl.queue commandBuffer];
                    [cb encodeWaitForEvent:eng_event[0] value:l1_ev];
                    if (enable_profile) {
                        [cb commit]; [cb waitUntilCompleted];
                        auto ew1 = std::chrono::steady_clock::now();
                        last_profile.engram_wait_ms += std::chrono::duration<double, std::milli>(ew1 - ew0).count();
                        cb = [mtl.queue commandBuffer];
                    }
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                } else if (i == 14) {
                    [enc endEncoding]; [cb commit];
                    if (enable_profile) {
                        [cb waitUntilCompleted];
                    }
                    auto ew0 = std::chrono::steady_clock::now();
                    cb = [mtl.queue commandBuffer];
                    [cb encodeWaitForEvent:eng_event[1] value:l14_ev];
                    if (enable_profile) {
                        [cb commit]; [cb waitUntilCompleted];
                        auto ew1 = std::chrono::steady_clock::now();
                        last_profile.engram_wait_ms += std::chrono::duration<double, std::milli>(ew1 - ew0).count();
                        cb = [mtl.queue commandBuffer];
                    }
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                }

                const auto& L = layers[i];
                auto& C = kv_caches[i];
                id<MTLBuffer> freqs = (L.compress_ratio > 0) ? freqs_comp : freqs_swa;

                bool layer20_ced_precomputed = false;
                if (i == 20 && do_ced_skip) {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                    mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    mtl.barrier(enc);

                    encode_bf16_linear(enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                    mtl.barrier(enc);
                    NormParams NP512{cur_M, 512, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                    mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP512, sizeof(NP512), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    mtl.barrier(enc);

                    encode_bf16_linear(enc, b_latent, L.idx_wk, b_comp_gate_raw, cur_M, 128, 512, false);
                    mtl.barrier(enc);
                    NormParams NP128{cur_M, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 2); mtl.set_bytes(enc, &NP128, sizeof(NP128), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                    mtl.barrier(enc);

                    RopeParams RPk{cur_M, 1, 128, 64, cur_start_pos, 0, 1, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RPk, sizeof(RPk), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                    RopeParams RPl{cur_M, 1, 512, 64, cur_start_pos, 0, 1, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RPl, sizeof(RPl), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                    uint32_t tail = std::min(128u, cur_M), skip = cur_M - tail;
                    if (eff_ced == 2 && skip > 0u) {
                        uint32_t h_elems = tail * 4u * 5120u, p_elems = tail * 4u;
                        mtl.set_pso(enc, PSO_copy_bf16_slice);
                        mtl.set_buf(enc, cur_h, size_t(skip) * 4 * 5120 * 2, 0); mtl.set_buf(enc, nxt_h, 0, 1);
                        mtl.set_bytes(enc, &h_elems, 4, 2);
                        mtl.disp_th(enc, MTLSizeMake(h_elems, 1, 1), MTLSizeMake(256, 1, 1));

                        mtl.set_pso(enc, PSO_copy_f32_slice);
                        mtl.set_buf(enc, cur_pre, size_t(skip) * 4 * 4, 0); mtl.set_buf(enc, nxt_pre, 0, 1);
                        mtl.set_bytes(enc, &p_elems, 4, 2);
                        mtl.disp_th(enc, MTLSizeMake(p_elems, 1, 1), MTLSizeMake(64, 1, 1));
                    }
                    mtl.barrier(enc);

                    AttnParams CP_W{cur_M, 1, 512, max_seq_len, 0, 0, cur_start_pos, 0, 0, 0.0f, 0, 0xFFFFFFFFu};
                    mtl.set_pso(enc, PSO_window_kv_write);
                    mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                    mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                    mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(128, 1, 1));
                    mtl.barrier(enc);

                    if (eff_ced == 1) { ced_encoder_only = true; break; }
                    if (skip > 0u) {
                        std::swap(cur_h, nxt_h);
                        std::swap(cur_pre, nxt_pre);
                        cur_start_pos += skip;
                        cur_M = tail;
                    }
                    shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                    layer20_ced_precomputed = true;
                    pre_already_ready = false;
                }

                if (L.engram_slot >= 0) {
                    id<MTLBuffer> eng_x = b_eng_in[L.engram_slot];
                    if (L.eng_wkv.is_qh4) {
                        encode_hadamard32(enc, eng_x, b_h32_tmp, cur_M, L.eng_wkv.K);
                        mtl.barrier(enc);
                        eng_x = b_h32_tmp;
                    }
                    encode_fp8_linear(enc, eng_x, L.eng_wkv, b_eng_kv, cur_M);
                    mtl.barrier(enc);
                    EngramParams EP{cur_M, 5120, 4, 1e-20f, 1e-6f};
                    mtl.set_pso(enc, PSO_engram_gate_add);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_bytes(enc, &EP, sizeof(EP), 4);
                    mtl.set_buf(enc, b_img_mask, size_t(cur_start_pos - start_pos), 5);
                    mtl.disp_tg(enc, MTLSizeMake(4, cur_M, 1), MTLSizeMake(256, 1, 1));
                    mtl.barrier(enc);
                    pre_already_ready = false;
                    sync_stage(last_profile.engram_ms);
                }

                if (has_mtp && (i == 37 || i == 38 || i == 39)) {
                    uint32_t slot = uint32_t(i - 37);
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_collect_hc_mean);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_main_hidden, 0, 1);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 2); mtl.set_bytes(enc, &slot, 4, 3);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }

                if (!pre_already_ready) {
                    encode_hc_rms(enc, cur_h, cur_M);
                    NormParams NP{cur_M, 5120, 1e-20f};
                    if (quant_dense) {
                        mtl.set_pso(enc, PSO_hc_pre_rmsnorm_h32);
                        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                        mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                        mtl.set_buf(enc, b_h32_tmp, 0, 5);
                    } else {
                        mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                        mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                    }
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    mtl.barrier(enc);
                }

                uint32_t comp_len = 0, topk_comp = 0, comp_start = 0, n_new_comp = 0, ratio = 0, end_pos = 0;
                uint32_t cur_eff_trunk = is_tree ? eff_trunk : cur_M;
                bool do_kv_src = false, do_idx_src = false, do_idx_score = false, do_idx_reuse = false, do_tree_alt_comp = false;
                uint32_t kv_src_slot = (i == 2) ? 0u : ((i == 8) ? 1u : ((i == 14) ? 2u : 3u));
                if (L.compress_ratio > 0) {
                    ratio = L.compress_ratio;
                    end_pos = cur_start_pos + cur_eff_trunk;
                    comp_len = end_pos / ratio;
                    comp_start = cur_start_pos / ratio;
                    n_new_comp = comp_len - comp_start;
                    do_kv_src = (L.is_kv_source && !layer20_ced_precomputed);
                    if (do_kv_src) {
                        shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                        shared_alt_comp_off = size_t(kv_src_slot) * 2ULL * 512ULL * 2ULL;
                        shared_alt_idx_off  = size_t(kv_src_slot) * 2ULL * 128ULL * 2ULL;
                        if (is_tree && ratio == 2u && (cur_start_pos & 1u) == 0u) {
                            shared_alt_comp_pos = cur_start_pos / 2u; do_tree_alt_comp = true;
                        } else if (is_tree && ratio == 1u) {
                            shared_alt_comp_pos = cur_start_pos + 1u; do_tree_alt_comp = true;
                        } else {
                            shared_alt_comp_pos = 0xFFFFFFFFu;
                        }
                    }
                    if (L.is_index_source) {
                        if (comp_len == 0) shared_topk_len = 0;
                        else {
                            shared_topk_len = std::min(512u, comp_len);
                            do_idx_src = true;
                            do_idx_score = (comp_len > shared_topk_len);
                            static const bool env_idx_reuse = !(std::getenv("DSX_IDX_REUSE") && std::atoi(std::getenv("DSX_IDX_REUSE")) == 0);
                            do_idx_reuse = (do_idx_score && env_idx_reuse && cur_M >= 2u && cur_M <= 12u
                                            && (swift_thresh > 0.0f || safe_draft_k > 0u));
                        }
                    }
                    topk_comp = shared_topk_len;
                }
                const uint32_t idx_M = do_idx_reuse ? 1u : cur_M;

                // WAVE 2 (concurrent) — b_h32_tmp already ready from fused *_h32!
                id<MTLBuffer> x_dense = quant_dense ? b_h32_tmp : b_x;
                bool need_win_concat = (cur_M > 1u && cur_start_pos > 0u && !(do_ced_skip && i >= 20));
                uint32_t old_cnt = need_win_concat ? std::min(cur_start_pos, 128u) : 0u;
                uint32_t old_start = need_win_concat ? (cur_start_pos - old_cnt) : 0u;
                if (need_win_concat) {
                    RingCopyParams RCP{old_start, old_cnt, 256u};
                    mtl.set_pso(enc, PSO_copy_ring_to_linear);
                    mtl.set_buf(enc, C.win_kv, 0, 0); mtl.set_buf(enc, b_win_concat, 0, 1);
                    mtl.set_bytes(enc, &RCP, sizeof(RCP), 2);
                    mtl.disp_th(enc, MTLSizeMake(128, old_cnt, 1), MTLSizeMake(128, 1, 1));
                }
                encode_hc_dots(enc, cur_h, L.hc_attn_fn, cur_M);
                encode_fp8_linear(enc, x_dense, L.wq_a, b_qr, cur_M);
                encode_fp8_linear(enc, x_dense, L.wkv, b_kv, cur_M);
                if (do_kv_src) {
                    if (ratio == 2) {
                        encode_bf16_linear(enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, true);
                        encode_bf16_linear(enc, b_x, L.comp_wgate, b_comp_gate_raw, cur_M, 512, 5120, true);
                    } else {
                        encode_bf16_linear(enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                    }
                }
                if (do_idx_score) {
                    encode_bf16_linear(enc, b_x, L.idx_weights_proj, b_idx_w, idx_M, 32, 5120, false);
                }
                mtl.barrier(enc);

                // WAVE 3 (concurrent)
                encode_hc_sinkhorn(enc, L.hc_attn_scale, L.hc_attn_base, nxt_pre, cur_M);
                {
                    NormParams NP{cur_M, 1280, 1e-20f};
                    mtl.set_pso(enc, L.wq_b.is_qh4 ? PSO_rmsnorm_bf16_h32 : PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                    mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t w_start = (cur_M > 256) ? (cur_M - 256) : 0;
                    KvFusedParams KP{cur_M, cur_start_pos, 256u, w_start, 1e-20f, tree_trunk};
                    mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                    mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                    mtl.set_buf(enc, freqs, 0, 2);
                    mtl.set_buf(enc, (need_win_concat ? b_win_concat : b_kv_norm), (need_win_concat ? size_t(old_cnt) * 512 * 2 : 0), 3);
                    mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                }
                if (do_kv_src) {
                    if (ratio == 2) {
                        if (return_all_logits && cur_M <= 128 && (i == 2 || i == 8 || i == 14)) {
                            int rs = (i == 2) ? 0 : ((i == 8) ? 1 : 2);
                            mtl.set_pso(enc, PSO_save_r2_verify_snap);
                            mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                            mtl.set_buf(enc, b_r2_snap_kv[rs], 0, 2); mtl.set_buf(enc, b_r2_snap_gt[rs], 0, 3);
                            mtl.set_bytes(enc, &cur_M, 4, 4);
                            mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(256, 1, 1));
                        }
                        if (n_new_comp > 0) {
                            CompR2Params CP{cur_eff_trunk, 512, cur_start_pos, 1e-20f};
                            mtl.set_pso(enc, PSO_compressor_r2_pool);
                            mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                            mtl.set_buf(enc, C.comp_kv_st, 0, 2);  mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                            mtl.set_buf(enc, L.comp_norm, 0, 4);   mtl.set_buf(enc, b_latent, 0, 5);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                            mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(512, 1, 1));
                        }
                        if (do_tree_alt_comp) {
                            mtl.set_pso(enc, PSO_compressor_r2_pool_alt);
                            mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                            mtl.set_buf(enc, L.comp_norm, 0, 2);   mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 3);
                            mtl.set_bytes(enc, &tree_trunk, 4, 4);
                            mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(512, 1, 1));
                        }
                        if ((end_pos & 1u) != 0u) {
                            if (n_new_comp > 0 || do_tree_alt_comp) mtl.barrier(enc);
                            uint32_t last_idx = cur_eff_trunk - 1;
                            mtl.set_pso(enc, PSO_compressor_r2_save_tail);
                            mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                            mtl.set_buf(enc, C.comp_kv_st, 0, 2);  mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                            mtl.set_bytes(enc, &last_idx, 4, 4);
                            mtl.disp_th(enc, MTLSizeMake(512, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                    } else {
                        NormParams NP{cur_M, 512, 1e-20f};
                        mtl.set_pso(enc, PSO_rmsnorm_bf16);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                        mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
                mtl.barrier(enc);

                // WAVE 4 (concurrent): b_qr_norm already H32-transformed by rmsnorm_bf16_h32!
                bool wqb_fused = (cur_M >= 1 && cur_M <= 12);
                id<MTLBuffer> qr_dense = b_qr_norm;
                if (wqb_fused) {
                    WqbRopeParams WP{cur_M, L.wq_b.N, L.wq_b.K, cur_start_pos, tree_trunk};
                    static const PsoId wk_fp8[13] = {
                        PSO_COUNT, PSO_wq_b_rope_m1, PSO_wq_b_rope_m2, PSO_wq_b_rope_m3, PSO_wq_b_rope_m4,
                        PSO_wq_b_rope_m5, PSO_wq_b_rope_m6, PSO_wq_b_rope_m7, PSO_wq_b_rope_m8,
                        PSO_wq_b_rope_m9, PSO_wq_b_rope_m10, PSO_wq_b_rope_m11, PSO_wq_b_rope_m12
                    };
                    static const PsoId wk_qh4[13] = {
                        PSO_COUNT, PSO_qh4_wq_b_rope_m1, PSO_qh4_wq_b_rope_m2, PSO_qh4_wq_b_rope_m3, PSO_qh4_wq_b_rope_m4,
                        PSO_qh4_wq_b_rope_m5, PSO_qh4_wq_b_rope_m6, PSO_qh4_wq_b_rope_m7, PSO_qh4_wq_b_rope_m8,
                        PSO_qh4_wq_b_rope_m9, PSO_qh4_wq_b_rope_m10, PSO_qh4_wq_b_rope_m11, PSO_qh4_wq_b_rope_m12
                    };
                    mtl.set_pso(enc, L.wq_b.is_qh4 ? wk_qh4[cur_M] : wk_fp8[cur_M]);
                    mtl.set_buf(enc, qr_dense, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                    mtl.set_buf(enc, L.wq_b.s, 0, 2);  mtl.set_buf(enc, freqs, 0, 3);
                    mtl.set_buf(enc, b_q, 0, 4);       mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                    uint32_t gx = (L.wq_b.N + 7u) / 8u;
                    mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
                } else {
                    encode_fp8_linear(enc, qr_dense, L.wq_b, b_q, cur_M);
                }
                if (is_tree) {
                    id<MTLBuffer> wsrc = need_win_concat ? b_win_concat : b_kv_norm;
                    size_t wsrc_off = (size_t(need_win_concat ? old_cnt : 0u) + size_t(tree_trunk)) * 512ULL * 2ULL;
                    AttnParams TW{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f, 0, 0xFFFFFFFFu};
                    mtl.set_pso(enc, PSO_window_kv_write);
                    mtl.set_buf(enc, wsrc, wsrc_off, 0);
                    mtl.set_buf(enc, b_tree_win_kv, size_t(i) * 2ULL * 512ULL * 2ULL, 1);
                    mtl.set_bytes(enc, &TW, sizeof(TW), 2);
                    mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
                }
                if (do_kv_src && n_new_comp > 0)
                    encode_bf16_linear(enc, b_latent, L.idx_wk, b_comp_gate_raw, n_new_comp, 128, 512, false);
                if (do_kv_src && do_tree_alt_comp) {
                    id<MTLBuffer> alt_lat = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                    size_t alt_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                    encode_bf16_linear(enc, alt_lat, L.idx_wk, b_tree_tmp_idx, n_alt, 128, 512, false, alt_off);
                }
                if (do_idx_score)
                    encode_fp8_linear(enc, qr_dense, L.idx_wq_b, b_idx_q, idx_M);
                mtl.barrier(enc);

                // WAVE 5
                if (!wqb_fused || (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) || do_idx_score) {
                    if (!wqb_fused) {
                        RopeParams RP{cur_M, 64, 512, 64, cur_start_pos, 0, 1, tree_trunk};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, freqs, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 64, cur_M), MTLSizeMake(32, 4, 1));
                    }
                    if (do_kv_src && n_new_comp > 0) {
                        NormParams NP{n_new_comp, 128, 1e-20f};
                        mtl.set_pso(enc, PSO_rmsnorm_bf16);
                        mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 2);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(128, 1, 1));

                        RopeParams RP{n_new_comp, 1, 512, 64, comp_start * ratio, 0, ratio, 0};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));
                    }
                    if (do_kv_src && do_tree_alt_comp) {
                        NormParams NP{n_alt, 128, 1e-20f};
                        mtl.set_pso(enc, PSO_rmsnorm_bf16);
                        mtl.set_buf(enc, b_tree_tmp_idx, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 2);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(128, 1, 1));

                        id<MTLBuffer> alt_lat = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                        size_t alt_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                        RopeParams RP{n_alt, 1, 512, 64, shared_alt_comp_pos * ratio, 0, 0, 0};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, alt_lat, alt_off, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                    }
                    if (do_idx_score) {
                        RopeParams RP{idx_M, 32, 128, 64, cur_start_pos, 0, 1, do_idx_reuse ? 0u : tree_trunk};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 32, idx_M), MTLSizeMake(32, 4, 1));
                    }
                    mtl.barrier(enc);
                }

                if (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) {
                    if (n_new_comp > 0) {
                        RopeParams RP{n_new_comp, 1, 128, 64, comp_start * ratio, 0, ratio, 0};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 0);
                        mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));

                        AttnParams CP_W{n_new_comp, 1, 512, max_seq_len, 0, 0, comp_start, 0, 0, 0.0f, 0, 0xFFFFFFFFu};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                        mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_new_comp, 1), MTLSizeMake(128, 1, 1));
                    }
                    if (do_tree_alt_comp) {
                        RopeParams RP{n_alt, 1, 128, 64, shared_alt_comp_pos * ratio, 0, 0, 0};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 0);
                        mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                        if (ratio == 1u) {
                            AttnParams CP_A{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f, 0, 0xFFFFFFFFu};
                            mtl.set_pso(enc, PSO_window_kv_write);
                            mtl.set_buf(enc, b_latent, size_t(tree_trunk) * 512ULL * 2ULL, 0);
                            mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 1);
                            mtl.set_bytes(enc, &CP_A, sizeof(CP_A), 2);
                            mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
                        }
                    }
                    mtl.barrier(enc);
                }

                // Sparse Lightning Indexer
                sync_stage(last_profile.attn_qkv_ms);
                if (do_idx_src) {
                    IndexerParams IP{idx_M, 32, 128, comp_len, ratio, shared_topk_len, cur_start_pos, 0,
                                     uint32_t(is_prefill), 0, 0, 2048, 8, 1.0f / 64.0f,
                                     do_idx_reuse ? 0u : tree_trunk, do_idx_reuse ? 0xFFFFFFFFu : shared_alt_comp_pos};
                    bool use_32tg = (cur_M <= 12u && comp_len > shared_topk_len && comp_len >= 4096u);
                    if (comp_len > shared_topk_len) {
                        if (use_32tg) {
                            uint32_t h_u32 = idx_M * 2052u;
                            mtl.set_pso(enc, PSO_indexer_clear_hist);
                            mtl.set_buf(enc, b_idx_hist, 0, 0); mtl.set_bytes(enc, &h_u32, 4, 1);
                            mtl.disp_th(enc, MTLSizeMake(h_u32, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                        if (cur_M <= 12u) {
                            mtl.set_pso(enc, PSO_indexer_scores_nax_decode);
                            mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                            mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                            mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                            mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                            mtl.disp_tg(enc, MTLSizeMake((comp_len + 63u) / 64u, 1, 1), MTLSizeMake(128, 1, 1));
                        } else {
                            mtl.set_pso(enc, PSO_indexer_scores_nax_prefill);
                            mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                            mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                            mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                            mtl.disp_tg(enc, MTLSizeMake((comp_len + 63u) / 64u, cur_M, 1), MTLSizeMake(128, 1, 1));
                        }
                        mtl.barrier(enc);
                    }
                    if (use_32tg) {
                        mtl.set_pso(enc, PSO_indexer_topk_pass1);
                        mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_hist, 0, 1);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(32, idx_M, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);

                        mtl.set_pso(enc, PSO_indexer_topk_pass2);
                        mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_hist, 0, 1);
                        mtl.set_buf(enc, b_idx_topk, 0, 2); mtl.set_bytes(enc, &IP, sizeof(IP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(32, idx_M, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    } else {
                        mtl.set_pso(enc, PSO_indexer_select_topk_fast);
                        mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_topk, 0, 1);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(idx_M, 1, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    }
                    if (do_idx_reuse) {
                        IndexerParams IPB = IP;
                        IPB.M = cur_M;
                        mtl.set_pso(enc, PSO_indexer_broadcast_anchor_topk);
                        mtl.set_buf(enc, b_idx_topk, 0, 0); mtl.set_bytes(enc, &IPB, sizeof(IPB), 1);
                        mtl.disp_th(enc, MTLSizeMake(shared_topk_len, cur_M - 1u, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    }
                    sync_stage(last_profile.indexer_ms);
                }
                const bool csa2_h32 = L.wo_a.is_qh4;
                const bool use_nax_csa2 = (cur_M > 12u && topk_comp > 0u);
                {
                    bool use_linear_win = (cur_M > 1u);
                    uint32_t win_base = need_win_concat ? old_start : (use_linear_win ? cur_start_pos : 0u);
                    id<MTLBuffer> win_buf = need_win_concat ? b_win_concat : (use_linear_win ? b_kv_norm : C.win_kv);
                    uint32_t flags = uint32_t(use_linear_win) | (csa2_h32 ? 2u : 0u);
                    if (!use_nax_csa2) {
                        AttnParams AP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, flags,
                                      win_base, 1.0f / std::sqrt(512.0f), tree_trunk, shared_alt_comp_pos};
                        mtl.set_pso(enc, PSO_csa2_sparse_attn_decode);
                        mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2); mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, L.attn_sink, 0, 4); mtl.set_buf(enc, freqs, 0, 5);
                        mtl.set_buf(enc, b_attn_o, 0, 6); mtl.set_bytes(enc, &AP, sizeof(AP), 7);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 8);
                        mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    } else {
                        uint32_t stride_k = ((128u + topk_comp + 63u) / 64u) * 64u;
                        uint32_t k_blks = stride_k / 64u;
                        Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos,
                                         flags, 0u, stride_k, win_base, 1.0f / std::sqrt(512.0f),
                                         tree_trunk, shared_alt_comp_pos};
                        mtl.set_pso(enc, PSO_csa2_qk_64x64_nax);
                        mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2); mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, b_idx_scores, 0, 4); mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 6);
                        mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);

                        mtl.set_pso(enc, PSO_csa2_softmax_64);
                        mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, L.attn_sink, 0, 1);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(32, 1, 1));
                        mtl.barrier(enc);

                        mtl.set_pso(enc, PSO_csa2_pv_64x64_nax);
                        mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2); mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, freqs, 0, 4); mtl.set_buf(enc, b_attn_o, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 7);
                        mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);
                    }
                }

                sync_stage(last_profile.csa2_ms);
                if (L.wo_a.is_qh4 && !csa2_h32) {
                    encode_hadamard32(enc, b_attn_o, b_h32_tmp, cur_M, 32768u);
                    mtl.barrier(enc);
                }
                const bool wo_a_h32 = (L.wo_a.is_qh4 && L.wo_b.is_qh4 && cur_M <= 12u);
                encode_wo_a(enc, (L.wo_a.is_qh4 && !csa2_h32) ? b_h32_tmp : b_attn_o, L.wo_a, b_wo_a, cur_M, wo_a_h32);
                mtl.barrier(enc);
                if (L.wo_b.is_qh4 && !wo_a_h32) {
                    encode_hadamard32(enc, b_wo_a, b_h32_tmp, cur_M, 8192u);
                    mtl.barrier(enc);
                }
                encode_fp8_linear(enc, (L.wo_b.is_qh4 && !wo_a_h32) ? b_h32_tmp : b_wo_a, L.wo_b, b_sub_out, cur_M);
                mtl.barrier(enc);
                sync_stage(last_profile.attn_o_ms);
                if (dbg && i <= 3) {
                    char tb[64];
                    std::snprintf(tb, sizeof(tb), "L%d.x_in", i);     dbg_bf16(tb, b_x, size_t(cur_M) * 5120);
                    std::snprintf(tb, sizeof(tb), "L%d.q", i);        dbg_bf16(tb, b_q, size_t(cur_M) * 512 * 4);
                    std::snprintf(tb, sizeof(tb), "L%d.attn_o", i);   dbg_bf16(tb, b_attn_o, size_t(cur_M) * 512 * 4);
                    std::snprintf(tb, sizeof(tb), "L%d.wo_a", i);     dbg_bf16(tb, b_wo_a, size_t(cur_M) * 8192);
                    std::snprintf(tb, sizeof(tb), "L%d.attn_out", i); dbg_bf16(tb, b_sub_out, size_t(cur_M) * 5120);
                }

                // Mega-fused HC post + FFN RMS + FFN pre-norm (+ fused H32 for MoE/Shared!)
                {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    bool need_ffn_h32 = (quant_dense || L.moe_quant_mode > 0u);
                    mtl.set_pso(enc, need_ffn_h32 ? PSO_hc_post_rms_pre_norm_h32 : PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2);    mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4);   mtl.set_buf(enc, L.ffn_norm, 0, 5);
                    mtl.set_buf(enc, nxt_h, 0, 6);     mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8);       mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    if (need_ffn_h32) mtl.set_buf(enc, b_h32_tmp, 0, 10);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(need_ffn_h32 ? 640 : 256, 1, 1));
                    mtl.barrier(enc);
                }
                std::swap(cur_h, nxt_h);
                std::swap(cur_pre, nxt_pre);
                sync_stage(last_profile.hc_ms);

                // MoE FFN
                bool fused_moe_hc = (cur_M >= 2u && cur_M <= 12u && !chunk_has_img);
                encode_moe_ffn(enc, L, cur_h, nxt_pre, cur_M, size_t(cur_start_pos - start_pos), tree_trunk, true);
                mtl.barrier(enc);
                sync_stage(last_profile.moe_routed_ms);

                const bool do_unbound = (unbound_alpha > 0.0f) && (L.unbound_u != nil) && (L.unbound_k > 0u);
                bool fuse_next = (i + 1 < num_layers_loaded)
                              && (layers[i + 1].engram_slot < 0)
                              && !(i + 1 == 20 && do_ced_skip)
                              && !(has_mtp && (i + 1 == 37 || i + 1 == 38 || i + 1 == 39))
                              && !do_unbound;
                if (dbg && i <= 3) {
                    char tb[64];
                    std::snprintf(tb, sizeof(tb), "L%d.sh_out", i);  dbg_bf16(tb, b_sh_out, size_t(cur_M) * 5120);
                    std::snprintf(tb, sizeof(tb), "L%d.ffn_out", i); dbg_bf16(tb, b_sub_out, size_t(cur_M) * 5120);
                }
                if (fuse_next) {
                    if (fused_moe_hc) {
                        MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 1e-20f};
                        mtl.set_pso(enc, quant_dense ? PSO_moe_reduce_hc_post_rms_pre_norm_h32 : PSO_moe_reduce_hc_post_rms_pre_norm);
                        mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                        mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                        mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                        mtl.set_buf(enc, layers[i + 1].attn_norm, 0, 6); mtl.set_buf(enc, nxt_h, 0, 7);
                        mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                        mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                        mtl.set_buf(enc, b_pair_tok, 0, 11);
                        if (quant_dense) mtl.set_buf(enc, b_h32_tmp, 0, 12);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(quant_dense ? 640 : 256, 1, 1));
                    } else {
                        NormParams NP{cur_M, 5120, 1e-20f};
                        mtl.set_pso(enc, quant_dense ? PSO_hc_post_rms_pre_norm_h32 : PSO_hc_post_rms_pre_norm);
                        mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                        mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                        mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, layers[i + 1].attn_norm, 0, 5);
                        mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                        mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                        if (quant_dense) mtl.set_buf(enc, b_h32_tmp, 0, 10);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(quant_dense ? 640 : 256, 1, 1));
                    }
                    mtl.barrier(enc);
                    pre_already_ready = true;
                } else {
                    if (fused_moe_hc) {
                        MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 0.0f};
                        mtl.set_pso(enc, PSO_moe_reduce_hc_post_residual);
                        mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                        mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                        mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_h, 0, 5);
                        mtl.set_bytes(enc, &FP, sizeof(FP), 6);
                        mtl.set_buf(enc, b_pair_tok, 0, 7);
                        mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        NormParams NP{cur_M, 5120, 0.0f};
                        mtl.set_pso(enc, PSO_hc_post_residual);
                        mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                        mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                        mtl.set_buf(enc, nxt_h, 0, 4); mtl.set_bytes(enc, &NP, sizeof(NP), 5);
                        mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                    }
                    mtl.barrier(enc);
                    if (do_unbound) {
                        UnboundParams UP{cur_M, 5120u, 4u, L.unbound_k, unbound_alpha * L.unbound_scale};
                        mtl.set_pso(enc, PSO_unbound_project_hc);
                        mtl.set_buf(enc, nxt_h, 0, 0);
                        mtl.set_buf(enc, L.unbound_u, 0, 1);
                        mtl.set_bytes(enc, &UP, sizeof(UP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(4u, cur_M, 1u), MTLSizeMake(256u, 1u, 1u));
                        mtl.barrier(enc);
                    }
                    pre_already_ready = false;
                }
                std::swap(cur_h, nxt_h);
                std::swap(cur_pre, nxt_pre);
                sync_stage(last_profile.hc_ms);
            }

            if (!ced_encoder_only && has_mtp && seed_mtp_kv) {
                id<MTLBuffer> mh_in = b_main_hidden;
                if (mtp_main_proj.is_qh4) {
                    encode_hadamard32(enc, b_main_hidden, b_h32_tmp, cur_M, 15360u);
                    mtl.barrier(enc);
                    mh_in = b_h32_tmp;
                }
                encode_fp8_linear(enc, mh_in, mtp_main_proj, b_x, cur_M);
                mtl.barrier(enc);
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
                id<MTLBuffer> mtp_wkv_in = b_mtp_main_x;
                if (mtp_layers[0].wkv.is_qh4) {
                    encode_hadamard32(enc, b_mtp_main_x, b_h32_tmp, cur_M, 5120u);
                    mtl.barrier(enc);
                    mtp_wkv_in = b_h32_tmp;
                }
                for (int s = 0; s < 3; ++s) {
                    encode_fp8_linear(enc, mtp_wkv_in, mtp_layers[s].wkv, b_kv, cur_M);
                    mtl.barrier(enc);
                    uint32_t ws = (cur_M > 128) ? (cur_M - 128) : 0;
                    KvFusedParams KP{cur_M, cur_start_pos, 128, ws, 1e-20f, 0};
                    mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                    mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, mtp_layers[s].kv_norm, 0, 1);
                    mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_kv_norm, 0, 3);
                    mtl.set_buf(enc, mtp_kv_caches[s].win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                    mtl.barrier(enc);
                }
            }

            if (!ced_encoder_only) {
                bool overlap_mtp = (has_mtp && !seed_mtp_kv && cur_M <= 128u);
                mtp_main_x_ready = overlap_mtp;
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, head_is_qh4 ? PSO_hc_pre_rmsnorm_h32 : PSO_hc_pre_rmsnorm);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, norm_w, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                if (head_is_qh4) mtl.set_buf(enc, b_h32_tmp, 0, 5);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                if (overlap_mtp && mtp_main_proj.is_qh4) {
                    encode_hadamard32(enc, b_main_hidden, b_h32_sh, cur_M, 15360u);
                }
                mtl.barrier(enc);

                uint32_t n_log = (return_all_logits && cur_M <= 128u) ? cur_M : 1u;
                size_t x_off = (return_all_logits && cur_M <= 128u) ? 0 : size_t(cur_M - 1) * 5120 * 2;
                uint32_t sample_base_pos = cur_start_pos + ((return_all_logits && cur_M <= 128u) ? 0u : (cur_M - 1u));
                const bool use_gpu_gumbel = greedy_only && gumbel_active;
                const bool use_fused_gumbel = use_gpu_gumbel && head_is_qh4 && (gumbel_minp_delta <= -1e20f);
                GumbelParams GP_head{129280u, n_log, use_fused_gumbel ? gumbel_inv_T : 0.0f, gumbel_minp_delta,
                                     gumbel_seed_lo, gumbel_seed_hi, sample_base_pos, tree_trunk};
                GemmParams P{n_log, 129280, 5120};
                if (overlap_mtp) encode_fp8_linear(enc, mtp_main_proj.is_qh4 ? b_h32_sh : b_main_hidden, mtp_main_proj, b_sub_out, cur_M);

                if (n_log == 1u && greedy_only && (!use_gpu_gumbel || use_fused_gumbel)) {
                    uint32_t n_tgs = (129280u + 7u) / 8u;
                    if (head_is_qh4) {
                        mtl.set_pso(enc, PSO_qh4_head_m1_fast_argmax);
                        mtl.set_buf(enc, b_h32_tmp, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                        mtl.set_buf(enc, head_s, 0, 2);  mtl.set_buf(enc, b_tg_vals, 0, 3);
                        mtl.set_buf(enc, b_tg_idxs, 0, 4); mtl.set_bytes(enc, &P, sizeof(P), 5);
                        mtl.set_bytes(enc, &GP_head, sizeof(GP_head), 6);
                    } else {
                        mtl.set_pso(enc, PSO_bf16_head_m1_fast_argmax);
                        mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                        mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                        mtl.set_bytes(enc, &P, sizeof(P), 4);
                    }
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    mtl.barrier(enc);

                    mtl.set_pso(enc, PSO_reduce_tg_argmax_multi);
                    mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                    mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                } else if (n_log >= 2u && n_log <= 12u && greedy_only && (!use_gpu_gumbel || use_fused_gumbel)) {
                    static const PsoId hfa_bf16[13] = {
                        PSO_COUNT, PSO_COUNT, PSO_bf16_head_fast_argmax_m2, PSO_bf16_head_fast_argmax_m3,
                        PSO_bf16_head_fast_argmax_m4, PSO_bf16_head_fast_argmax_m5, PSO_bf16_head_fast_argmax_m6,
                        PSO_bf16_head_fast_argmax_m7, PSO_bf16_head_fast_argmax_m8, PSO_bf16_head_fast_argmax_m9,
                        PSO_bf16_head_fast_argmax_m10, PSO_bf16_head_fast_argmax_m11, PSO_bf16_head_fast_argmax_m12
                    };
                    static const PsoId hfa_qh4[13] = {
                        PSO_COUNT, PSO_COUNT, PSO_qh4_head_fast_argmax_m2, PSO_qh4_head_fast_argmax_m3,
                        PSO_qh4_head_fast_argmax_m4, PSO_qh4_head_fast_argmax_m5, PSO_qh4_head_fast_argmax_m6,
                        PSO_qh4_head_fast_argmax_m7, PSO_qh4_head_fast_argmax_m8, PSO_qh4_head_fast_argmax_m9,
                        PSO_qh4_head_fast_argmax_m10, PSO_qh4_head_fast_argmax_m11, PSO_qh4_head_fast_argmax_m12
                    };
                    uint32_t n_tgs = (129280u + 3u) / 4u;
                    if (head_is_qh4) {
                        mtl.set_pso(enc, hfa_qh4[n_log]);
                        mtl.set_buf(enc, b_h32_tmp, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                        mtl.set_buf(enc, head_s, 0, 2);  mtl.set_buf(enc, b_tg_vals, 0, 3);
                        mtl.set_buf(enc, b_tg_idxs, 0, 4); mtl.set_bytes(enc, &P, sizeof(P), 5);
                        mtl.set_bytes(enc, &GP_head, sizeof(GP_head), 6);
                    } else {
                        mtl.set_pso(enc, hfa_bf16[n_log]);
                        mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                        mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                        mtl.set_bytes(enc, &P, sizeof(P), 4);
                    }
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    mtl.barrier(enc);

                    mtl.set_pso(enc, PSO_reduce_tg_argmax_multi);
                    mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                    mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
                } else {
                    if (n_log <= 12u) {
                        static const PsoId hk_bf16[13] = {
                            PSO_COUNT, PSO_bf16_head_m1, PSO_bf16_head_m2, PSO_bf16_head_m3, PSO_bf16_head_m4,
                            PSO_bf16_head_m5, PSO_bf16_head_m6, PSO_bf16_head_m7, PSO_bf16_head_m8,
                            PSO_bf16_head_m9, PSO_bf16_head_m10, PSO_bf16_head_m11, PSO_bf16_head_m12
                        };
                        static const PsoId hk_qh4[13] = {
                            PSO_COUNT, PSO_qh4_head_m1, PSO_qh4_head_m2, PSO_qh4_head_m3, PSO_qh4_head_m4,
                            PSO_qh4_head_m5, PSO_qh4_head_m6, PSO_qh4_head_m7, PSO_qh4_head_m8,
                            PSO_qh4_head_m9, PSO_qh4_head_m10, PSO_qh4_head_m11, PSO_qh4_head_m12
                        };
                        if (head_is_qh4) {
                            mtl.set_pso(enc, hk_qh4[n_log]);
                            mtl.set_buf(enc, b_h32_tmp, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                            mtl.set_buf(enc, head_s, 0, 2);  mtl.set_buf(enc, b_logits, 0, 3);
                            mtl.set_bytes(enc, &P, sizeof(P), 4);
                        } else {
                            mtl.set_pso(enc, hk_bf16[n_log]);
                            mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                            mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                        }
                        mtl.disp_tg(enc, MTLSizeMake((129280u + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        // Wide BurstEdit M=13..64: single-pass Metal 4.1 NAX LM Head!
                        if (head_is_qh4) {
                            mtl.set_pso(enc, PSO_qh4_gemm_prefill_nax_64x128_f32);
                            mtl.set_buf(enc, b_h32_tmp, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                            mtl.set_buf(enc, head_s, 0, 2);  mtl.set_buf(enc, b_logits, 0, 3);
                            mtl.set_bytes(enc, &P, sizeof(P), 4);
                            mtl.disp_tg(enc, MTLSizeMake((129280u + 127u) / 128u, (n_log + 63u) / 64u, 1), MTLSizeMake(256, 1, 1));
                        } else {
                            mtl.set_pso(enc, PSO_bf16_gemm_prefill_nax_f32);
                            mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                            mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                            mtl.disp_tg(enc, MTLSizeMake((129280u + 63u) / 64u, (n_log + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
                        }
                    }
                    mtl.barrier(enc);

                    if (use_gpu_gumbel) {
                        GumbelParams GP{129280u, n_log, gumbel_inv_T, gumbel_minp_delta,
                                        gumbel_seed_lo, gumbel_seed_hi, sample_base_pos, tree_trunk};
                        mtl.set_pso(enc, PSO_logits_sample_gumbel_minp);
                        mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
                        mtl.set_bytes(enc, &GP, sizeof(GP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        GemmParams AP{n_log, 129280, 1};
                        mtl.set_pso(enc, PSO_logits_argmax);
                        mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
                        mtl.set_bytes(enc, &AP, sizeof(AP), 2);
                        mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
                if (overlap_mtp) {
                    NormParams NPm{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                    mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NPm, sizeof(NPm), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (chunk_has_img) {
                std::memset([b_img_mask contents], 0, chunk_img_M);
                chunk_has_img = false;
                chunk_img_M = 0;
            }
            if (enable_profile) {
                double g0 = [cb GPUStartTime], g1 = [cb GPUEndTime];
                if (g1 > g0) last_profile.head_ms += (g1 - g0) * 1000.0;
            }
            if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);

            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (enable_profile) {
                last_profile.total_gpu_ms = last_profile.engram_ms + last_profile.hc_ms + last_profile.attn_qkv_ms
                    + last_profile.indexer_ms + last_profile.csa2_ms + last_profile.attn_o_ms
                    + last_profile.moe_routed_ms + last_profile.head_ms;
            } else {
                last_profile.total_gpu_ms = ms;
            }
            if (gpu_ms_out) *gpu_ms_out = ms;
            if (!ced_encoder_only) {
                uint32_t idx = (return_all_logits && cur_M <= 128u) ? (cur_M - 1u) : 0u;
                return ((const int32_t*)[b_argmax contents])[idx];
            }
            return 0;
        }
    }

    void draft_mtp(int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh, uint32_t mh_base_pos,
                   uint32_t b_draft, bool use_shortlist,
                   int32_t* out_drafts, float* out_conf, int32_t* out_alt, float* out_alt_prob,
                   double* gpu_ms_out) {
        if (!has_mtp) return;
        @autoreleasepool {
            const uint32_t B = (b_draft == 11u) ? 11u : ((b_draft == 9u) ? 9u : ((b_draft == 7u) ? 7u : 5u));
            int32_t draft_in[11] = {last_tok, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799};
            std::memcpy([b_tok_ids contents], draft_in, B * sizeof(int32_t));
            ((int32_t*)[b_argmax contents])[0] = last_tok;

            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
            id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

            bool need_mh_proj = (n_new_mh > 0u && !mtp_main_x_ready);
            mtp_main_x_ready = false;
            if (need_mh_proj && mtp_main_proj.is_qh4) {
                encode_hadamard32(enc, b_main_hidden, b_h32_tmp, n_new_mh, 15360u);
                mtl.barrier(enc);
            }
            if (need_mh_proj) encode_fp8_linear(enc, mtp_main_proj.is_qh4 ? b_h32_tmp : b_main_hidden, mtp_main_proj, b_sub_out, n_new_mh);
            {
                NormParams P{B, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
                mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
                mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_th(enc, MTLSizeMake(5120, B, 1), MTLSizeMake(256, 1, 1));
            }
            mtl.barrier(enc);

            if (need_mh_proj) {
                NormParams NP{n_new_mh, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(256, 1, 1));
            }
            encode_hc_rms(enc, cur_h, B);
            {
                NormParams NP{B, 5120, 1e-20f};
                mtl.set_pso(enc, quant_dense ? PSO_hc_pre_rmsnorm_h32 : PSO_hc_pre_rmsnorm);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, mtp_layers[0].attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                if (quant_dense) mtl.set_buf(enc, b_h32_tmp, 0, 5);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            mtl.barrier(enc);

            for (int s = 0; s < 3; ++s) {
                const auto& L = mtp_layers[s];
                auto& C = mtp_kv_caches[s];

                if (L.wkv.is_qh4 && n_new_mh > 0u) {
                    encode_hadamard32(enc, b_mtp_main_x, b_h32_sh, n_new_mh, 5120u);
                    mtl.barrier(enc);
                }
                encode_hc_dots(enc, cur_h, L.hc_attn_fn, B);
                encode_fp8_linear(enc, L.wq_a.is_qh4 ? b_h32_tmp : b_x, L.wq_a, b_qr, B);
                encode_fp8_linear(enc, L.wkv.is_qh4 ? b_h32_tmp : b_x, L.wkv, b_kv, B);
                if (n_new_mh > 0u) encode_fp8_linear(enc, L.wkv.is_qh4 ? b_h32_sh : b_mtp_main_x, L.wkv, b_comp_kv_raw, n_new_mh);
                mtl.barrier(enc);

                encode_hc_sinkhorn(enc, L.hc_attn_scale, L.hc_attn_base, nxt_pre, B);
                {
                    NormParams NP{B, 1280, 1e-20f};
                    mtl.set_pso(enc, L.wq_b.is_qh4 ? PSO_rmsnorm_bf16_h32 : PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                    mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    NormParams NP{B, 512, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                    mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                }
                if (n_new_mh > 0u) {
                    KvFusedParams KP{n_new_mh, mh_base_pos, 128, 0, 1e-20f, 0};
                    mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                    mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                    mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_latent, 0, 3);
                    mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(128, 1, 1));
                }
                mtl.barrier(enc);

                {
                    WqbRopeParams WP{B, L.wq_b.N, L.wq_b.K, start_pos + 1u, 0};
                    PsoId mwk;
                    if (L.wq_b.is_qh4) {
                        mwk = (B == 11u) ? PSO_qh4_wq_b_rope_m11 : ((B == 9u) ? PSO_qh4_wq_b_rope_m9 : ((B == 7u) ? PSO_qh4_wq_b_rope_m7 : PSO_qh4_wq_b_rope_m5));
                    } else {
                        mwk = (B == 11u) ? PSO_wq_b_rope_m11 : ((B == 9u) ? PSO_wq_b_rope_m9 : ((B == 7u) ? PSO_wq_b_rope_m7 : PSO_wq_b_rope_m5));
                    }
                    uint32_t mgx = (L.wq_b.N + 7u) / 8u;
                    mtl.set_pso(enc, mwk);
                    mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                    mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs_swa, 0, 3);
                    mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(mgx, 1, 1), MTLSizeMake(128, 1, 1));
                }
                {
                    RopeParams RP{B, 1, 512, 64, start_pos + 1u, 0, 1, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_kv_norm, 0, 0); mtl.set_buf(enc, freqs_swa, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, B), MTLSizeMake(32, 1, 1));
                }
                mtl.barrier(enc);

                const bool dspark_h32 = L.wo_a.is_qh4;
                {
                    AttnParams AP{B, 64, 512, 128, 0, 0, start_pos, dspark_h32 ? 2u : 0u, 0, 1.0f / std::sqrt(512.0f), 0, 0xFFFFFFFFu};
                    mtl.set_pso(enc, PSO_dspark_attn);
                    mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, C.win_kv, 0, 1);
                    mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_buf(enc, L.attn_sink, 0, 3);
                    mtl.set_buf(enc, freqs_swa, 0, 4); mtl.set_buf(enc, b_attn_o, 0, 5);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 6);
                    mtl.disp_tg(enc, MTLSizeMake(64, B, 1), MTLSizeMake(32, 1, 1));
                    mtl.barrier(enc);
                }
                const bool mtp_wo_a_h32 = (L.wo_a.is_qh4 && L.wo_b.is_qh4);
                encode_wo_a(enc, b_attn_o, L.wo_a, b_wo_a, B, mtp_wo_a_h32);
                mtl.barrier(enc);
                if (L.wo_b.is_qh4 && !mtp_wo_a_h32) {
                    encode_hadamard32(enc, b_wo_a, b_h32_tmp, B, 8192u);
                    mtl.barrier(enc);
                }
                encode_fp8_linear(enc, (L.wo_b.is_qh4 && !mtp_wo_a_h32) ? b_h32_tmp : b_wo_a, L.wo_b, b_sub_out, B);
                mtl.barrier(enc);
                {
                    NormParams NP{B, 5120, 1e-20f};
                    bool need_ffn_h32 = (quant_dense || L.moe_quant_mode > 0u);
                    mtl.set_pso(enc, need_ffn_h32 ? PSO_hc_post_rms_pre_norm_h32 : PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                    mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    if (need_ffn_h32) mtl.set_buf(enc, b_h32_tmp, 0, 10);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(need_ffn_h32 ? 640 : 256, 1, 1));
                    mtl.barrier(enc);
                }
                std::swap(cur_h, nxt_h);
                std::swap(cur_pre, nxt_pre);

                encode_moe_ffn(enc, L, cur_h, nxt_pre, B);
                mtl.barrier(enc);
                {
                    id<MTLBuffer> nxt_norm = (s < 2) ? mtp_layers[s + 1].attn_norm : mtp_out_norm;
                    MoeHcFusedParams FP{B, 5120, L.topk_experts, 1e-20f};
                    bool need_next_h32 = (quant_dense || head_is_qh4);
                    mtl.set_pso(enc, need_next_h32 ? PSO_moe_reduce_hc_post_rms_pre_norm_h32 : PSO_moe_reduce_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                    mtl.set_buf(enc, nxt_norm, 0, 6); mtl.set_buf(enc, nxt_h, 0, 7);
                    mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                    mtl.set_buf(enc, b_pair_tok, 0, 11);
                    if (need_next_h32) mtl.set_buf(enc, b_h32_tmp, 0, 12);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(need_next_h32 ? 640 : 256, 1, 1));
                    mtl.barrier(enc);
                }
                std::swap(cur_h, nxt_h);
                std::swap(cur_pre, nxt_pre);
            }

            {
                const bool sl = (use_shortlist && shortlist_size > 0u && head_w_short != nil && mtp_markov_head_short != nil);
                const uint32_t V_cur = sl ? shortlist_size : 129280u;
                id<MTLBuffer> cur_head   = sl ? head_w_short : head_w;
                id<MTLBuffer> cur_head_s = sl ? head_s_short : head_s;
                id<MTLBuffer> cur_mk_h   = sl ? mtp_markov_head_short : mtp_markov_head;

                GemmParams P{B, V_cur, 5120};
                if (head_is_qh4) {
                    PsoId mhk = (B == 11u) ? PSO_qh4_head_m11 : ((B == 9u) ? PSO_qh4_head_m9 : ((B == 7u) ? PSO_qh4_head_m7 : PSO_qh4_head_m5));
                    mtl.set_pso(enc, mhk);
                    mtl.set_buf(enc, b_h32_tmp, 0, 0); mtl.set_buf(enc, cur_head, 0, 1);
                    mtl.set_buf(enc, cur_head_s, 0, 2); mtl.set_buf(enc, b_logits_mtp, 0, 3);
                    mtl.set_bytes(enc, &P, sizeof(P), 4);
                } else {
                    PsoId mhk = (B == 11u) ? PSO_bf16_head_m11 : ((B == 9u) ? PSO_bf16_head_m9 : ((B == 7u) ? PSO_bf16_head_m7 : PSO_bf16_head_m5));
                    mtl.set_pso(enc, mhk);
                    mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, cur_head, 0, 1);
                    mtl.set_buf(enc, b_logits_mtp, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                }
                mtl.disp_tg(enc, MTLSizeMake((V_cur + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
                mtl.barrier(enc);

                uint32_t n_tgs = (V_cur + 127u) / 128u;
                for (uint32_t step = 0; step < B; ++step) {
                    MarkovStepParams MP{step, V_cur, 256};
                    if (gumbel_active && step == 0u && out_alt != nullptr) {
                        GumbelParams GP{V_cur, step, gumbel_inv_T, gumbel_minp_delta,
                                        gumbel_seed_lo, gumbel_seed_hi, start_pos + 1u, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_markov_add_gumbel_top3_tg);
                        mtl.set_buf(enc, mtp_markov_embed, 0, 0); mtl.set_buf(enc, cur_mk_h, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_buf(enc, b_logits_mtp, 0, 3);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 4);
                        mtl.set_buf(enc, b_tg_vals, 0, 5); mtl.set_buf(enc, b_tg_idxs, 0, 6);
                        mtl.set_bytes(enc, &GP, sizeof(GP), 7);
                        mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);

                        MarkovStepParams RP{step, n_tgs * 3u, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_reduce_tg_top3_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 2);
                        mtl.set_buf(enc, b_argmax, 0, 3); mtl.set_buf(enc, b_conf, 0, 4);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 5);
                        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    } else if (gumbel_active) {
                        GumbelParams GP{V_cur, step, gumbel_inv_T, gumbel_minp_delta,
                                        gumbel_seed_lo, gumbel_seed_hi, start_pos + 1u, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_markov_add_gumbel_tg);
                        mtl.set_buf(enc, mtp_markov_embed, 0, 0); mtl.set_buf(enc, cur_mk_h, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_buf(enc, b_logits_mtp, 0, 3);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 4);
                        mtl.set_buf(enc, b_tg_vals, 0, 5); mtl.set_buf(enc, b_tg_idxs, 0, 6);
                        mtl.set_bytes(enc, &GP, sizeof(GP), 7);
                        mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);

                        MarkovStepParams RP{step, n_tgs, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 2);
                        mtl.set_buf(enc, b_argmax, 0, 3); mtl.set_bytes(enc, &RP, sizeof(RP), 4);
                        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    } else if (step == 0u && out_alt != nullptr) {
                        mtl.set_pso(enc, PSO_markov_add_top3_tg);
                        mtl.set_buf(enc, mtp_markov_embed, 0, 0); mtl.set_buf(enc, cur_mk_h, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_buf(enc, b_logits_mtp, 0, 3);
                        mtl.set_buf(enc, b_tg_vals, 0, 4); mtl.set_buf(enc, b_tg_idxs, 0, 5);
                        mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                        mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);

                        MarkovStepParams RP{step, n_tgs * 3u, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_reduce_tg_top3_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 2);
                        mtl.set_buf(enc, b_argmax, 0, 3); mtl.set_buf(enc, b_conf, 0, 4);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 5);
                        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    } else {
                        mtl.set_pso(enc, PSO_markov_add_argmax_tg);
                        mtl.set_buf(enc, mtp_markov_embed, 0, 0); mtl.set_buf(enc, cur_mk_h, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_buf(enc, b_logits_mtp, 0, 3);
                        mtl.set_buf(enc, b_tg_vals, 0, 4); mtl.set_buf(enc, b_tg_idxs, 0, 5);
                        mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                        mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                        mtl.barrier(enc);

                        MarkovStepParams RP{step, n_tgs, uint32_t(sl ? 1u : 0u)};
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, sl ? b_short_map : b_argmax, 0, 2);
                        mtl.set_buf(enc, b_argmax, 0, 3); mtl.set_bytes(enc, &RP, sizeof(RP), 4);
                        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        mtl.barrier(enc);
                    }
                }
                if (mtp_conf_proj != nil) {
                    mtl.set_pso(enc, PSO_dspark_confidence_n);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                    mtl.set_buf(enc, mtp_markov_embed, 0, 2); mtl.set_buf(enc, b_argmax, 0, 3);
                    mtl.set_buf(enc, mtp_conf_proj, 0, 4); mtl.set_buf(enc, b_conf, 0, 5);
                    mtl.set_bytes(enc, &B, sizeof(B), 6);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const int32_t* res = (const int32_t*)[b_argmax contents];
            const float* cf = (const float*)[b_conf contents];
            for (uint32_t i = 0; i < B; ++i) {
                out_drafts[i] = res[i + 1u];
                if (out_conf) out_conf[i] = (mtp_conf_proj != nil) ? cf[i] : 0.9f;
            }
            if (out_alt) { out_alt[0] = res[16]; out_alt[1] = res[17]; }
            if (out_alt_prob) { out_alt_prob[0] = cf[17]; out_alt_prob[1] = cf[18]; }
            if (gpu_ms_out) *gpu_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    void flush_mtp_kv(uint32_t n_new_mh, uint32_t mh_base_pos) {
        if (!has_mtp || n_new_mh == 0u) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bool need_mh_proj = !mtp_main_x_ready;
            mtp_main_x_ready = false;
            if (need_mh_proj) {
                if (mtp_main_proj.is_qh4) {
                    encode_hadamard32(enc, b_main_hidden, b_h32_tmp, n_new_mh, 15360u);
                    mtl.barrier(enc);
                }
                encode_fp8_linear(enc, mtp_main_proj.is_qh4 ? b_h32_tmp : b_main_hidden, mtp_main_proj, b_sub_out, n_new_mh);
                mtl.barrier(enc);
                NormParams NP{n_new_mh, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }
            if (mtp_layers[0].wkv.is_qh4) {
                encode_hadamard32(enc, b_mtp_main_x, b_h32_tmp, n_new_mh, 5120u);
                mtl.barrier(enc);
            }
            for (int s = 0; s < 3; ++s) {
                encode_fp8_linear(enc, mtp_layers[s].wkv.is_qh4 ? b_h32_tmp : b_mtp_main_x, mtp_layers[s].wkv, b_comp_kv_raw, n_new_mh);
                mtl.barrier(enc);
                KvFusedParams KP{n_new_mh, mh_base_pos, 128, 0, 1e-20f, 0};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, mtp_layers[s].kv_norm, 0, 1);
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_latent, 0, 3);
                mtl.set_buf(enc, mtp_kv_caches[s].win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(128, 1, 1));
                mtl.barrier(enc);
            }
            // Async commit on serial mtl.queue: Metal executes FIFO before next forward/draft CB with 0ms CPU stall!
            [enc endEncoding]; [cb commit];
        }
    }

    void rollback_r2_tail(uint32_t accepted_idx, bool new_pos_is_odd) {
        if (!new_pos_is_odd || accepted_idx >= 128u) return;
        static const int r2_layers[3] = {2, 8, 14};
        for (int r = 0; r < 3; ++r) {
            const float* sk = ((const float*)[b_r2_snap_kv[r] contents]) + size_t(accepted_idx) * 512u;
            const float* sg = ((const float*)[b_r2_snap_gt[r] contents]) + size_t(accepted_idx) * 512u;
            std::memcpy([kv_caches[r2_layers[r]].comp_kv_st contents], sk, 512u * 4u);
            std::memcpy([kv_caches[r2_layers[r]].comp_sc_st contents], sg, 512u * 4u);
        }
    }

    void commit_tree_alt(uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len) {
        if (alt_idx >= 2u) return;
        @autoreleasepool {
            if (live_tokens.size() < alt_pos + 1u) live_tokens.resize(alt_pos + 1u, 0);
            live_tokens[alt_pos] = alt_tok;
            if (live_tokens.size() > alt_pos + 1u) live_tokens.resize(alt_pos + 1u);
            engram.update_tokens(&alt_tok, 1u, alt_pos);
            if ((alt_pos & 1u) == 0u) rollback_r2_tail(trunk_len + alt_idx, true);

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t win_dst_off = size_t(alt_pos & 255u) * 512ULL * 2ULL;
            for (int i = 0; i < num_layers_loaded; ++i) {
                size_t win_src_off = (size_t(i) * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
                [blit copyFromBuffer:b_tree_win_kv sourceOffset:win_src_off
                            toBuffer:kv_caches[i].win_kv destinationOffset:win_dst_off size:512ULL * 2ULL];
            }
            if ((alt_pos & 1u) == 1u) {
                static const int r2_layers[3] = {2, 8, 14};
                uint32_t c_r2 = alt_pos / 2u;
                for (int r = 0; r < 3; ++r) {
                    size_t c_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
                    size_t k_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
                    [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                                toBuffer:kv_caches[r2_layers[r]].comp_kv destinationOffset:size_t(c_r2) * 512ULL * 2ULL size:512ULL * 2ULL];
                    [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                                toBuffer:kv_caches[r2_layers[r]].idx_k destinationOffset:size_t(c_r2) * 128ULL * 2ULL size:128ULL * 2ULL];
                }
            }
            {
                size_t c_src = (3ULL * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
                size_t k_src = (3ULL * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
                [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                            toBuffer:kv_caches[20].comp_kv destinationOffset:size_t(alt_pos) * 512ULL * 2ULL size:512ULL * 2ULL];
                [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                            toBuffer:kv_caches[20].idx_k destinationOffset:size_t(alt_pos) * 128ULL * 2ULL size:128ULL * 2ULL];
            }
            if (has_mtp) {
                size_t mh_src = size_t(trunk_len + alt_idx) * 3ULL * 5120ULL * 2ULL;
                [blit copyFromBuffer:b_main_hidden sourceOffset:mh_src
                            toBuffer:b_main_hidden destinationOffset:3ULL * 5120ULL * 2ULL size:3ULL * 5120ULL * 2ULL];
                if (mtp_main_x_ready) {
                    size_t mx_src = size_t(trunk_len + alt_idx) * 5120ULL * 2ULL;
                    [blit copyFromBuffer:b_mtp_main_x sourceOffset:mx_src
                                toBuffer:b_mtp_main_x destinationOffset:5120ULL * 2ULL size:5120ULL * 2ULL];
                }
            }
            // Async commit on serial mtl.queue: executes FIFO before next draft_mtp CB with 0ms CPU stall!
            [blit endEncoding]; [cb commit];
        }
    }

    void set_gpu_sampler(float temperature, float min_p, uint64_t seed) {
        if (temperature > 1e-4f) {
            gumbel_active     = true;
            gumbel_inv_T      = 1.0f / temperature;
            gumbel_minp_delta = (min_p > 0.0f) ? (temperature * std::log(min_p)) : -1e29f;
            gumbel_seed_lo    = uint32_t(seed & 0xFFFFFFFFULL);
            gumbel_seed_hi    = uint32_t(seed >> 32);
        } else {
            gumbel_active     = false;
            gumbel_inv_T      = 1.0f;
            gumbel_minp_delta = -1e29f;
        }
    }

    int32_t verify_leviathan(const int32_t* drafts, uint32_t k_drafts, float temperature, float top_p,
                             uint64_t* rng_state, uint32_t* out_accepted) {
        const float* lg = (const float*)[b_logits contents];
        return arm64_verify_leviathan_top_p(lg, 129280u, drafts, k_drafts, temperature, top_p, rng_state, out_accepted);
    }

    int32_t sample_logits(uint32_t slot, float temperature, float top_p, uint64_t* rng_state) {
        if (temperature <= 1e-4f) return ((const int32_t*)[b_argmax contents])[slot];
        const float* lg = ((const float*)[b_logits contents]) + size_t(slot) * 129280ULL;
        return arm64_sample_top_p(lg, 129280u, temperature, top_p, rng_state);
    }

    void save_kv_snapshot(const int32_t* seq, uint32_t len, bool mtp_seeded, bool pinned) {
        if (len == 0) return;
        @autoreleasepool {
            KVSnapshot snap;
            snap.tokens.assign(seq, seq + len);
            snap.win_kv.resize(size_t(NUM_LAYERS) * 256u * 512u);
            for (int i = 0; i < num_layers_loaded; ++i) {
                std::memcpy(snap.win_kv.data() + size_t(i) * 256u * 512u,
                            [kv_caches[i].win_kv contents], 256u * 512u * 2u);
            }
            snap.has_mtp_kv = (has_mtp && mtp_seeded);
            snap.unbound_active = (unbound_loaded && unbound_alpha > 0.0f);
            if (snap.has_mtp_kv) {
                snap.mtp_win_kv.resize(3u * 128u * 512u);
                for (int s = 0; s < 3; ++s) {
                    std::memcpy(snap.mtp_win_kv.data() + size_t(s) * 128u * 512u,
                                [mtp_kv_caches[s].win_kv contents], 128u * 512u * 2u);
                }
            }
            static const int r2_layers[3] = {2, 8, 14};
            for (int r = 0; r < 3; ++r) {
                std::memcpy(snap.r2_kv_st[r], [kv_caches[r2_layers[r]].comp_kv_st contents], 512u * 4u);
                std::memcpy(snap.r2_sc_st[r], [kv_caches[r2_layers[r]].comp_sc_st contents], 512u * 4u);
            }
            static const int kv_src_layers[4] = {2, 8, 14, 20};
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            bool did_blit = false;
            for (int s = 0; s < 4; ++s) {
                int l = kv_src_layers[s];
                uint32_t comp_len = len / layers[l].compress_ratio;
                if (comp_len == 0) continue;
                size_t kb = size_t(comp_len) * 512ULL * 2ULL;
                size_t ib = size_t(comp_len) * 128ULL * 2ULL;
                snap.comp_kv[s] = [mtl.device newBufferWithLength:kb options:MTLResourceStorageModePrivate];
                snap.idx_k[s]   = [mtl.device newBufferWithLength:ib options:MTLResourceStorageModePrivate];
                snap.comp_kv_bytes[s] = kb;
                snap.idx_k_bytes[s]   = ib;
                [blit copyFromBuffer:kv_caches[l].comp_kv sourceOffset:0 toBuffer:snap.comp_kv[s] destinationOffset:0 size:kb];
                [blit copyFromBuffer:kv_caches[l].idx_k   sourceOffset:0 toBuffer:snap.idx_k[s]   destinationOffset:0 size:ib];
                did_blit = true;
            }
            [blit endEncoding];
            if (did_blit) { [cb commit]; [cb waitUntilCompleted]; }

            snap.pinned = pinned;
            for (size_t idx = 0; idx < kv_snapshots.size(); ++idx) {
                if (kv_snapshots[idx].tokens == snap.tokens) {
                    snap.pinned = snap.pinned || kv_snapshots[idx].pinned;
                    kv_snapshots.erase(kv_snapshots.begin() + idx);
                    break;
                }
            }
            kv_snapshots.push_back(std::move(snap));

            auto snap_bytes = [](const KVSnapshot& s) -> size_t {
                size_t t = 0; for (int k = 0; k < 4; ++k) t += s.comp_kv_bytes[k] + s.idx_k_bytes[k]; return t;
            };
            size_t total_b = 0;
            for (const auto& s : kv_snapshots) total_b += snap_bytes(s);
            while (kv_snapshots.size() > 32 || (total_b > (36ULL << 30) && kv_snapshots.size() > 1)) {
                int victim = -1;
                for (size_t idx = 0; idx + 1 < kv_snapshots.size(); ++idx)
                    if (!kv_snapshots[idx].pinned) { victim = int(idx); break; }
                if (victim < 0) victim = 0;
                total_b -= snap_bytes(kv_snapshots[victim]);
                kv_snapshots.erase(kv_snapshots.begin() + victim);
            }
        }
    }

    uint32_t restore_best_prefix(const int32_t* prompt_ids, uint32_t len, bool* out_mtp_seeded) {
        if (out_mtp_seeded) *out_mtp_seeded = false;
        int best_idx = -1; uint32_t best_len = 0;
        const bool want_unbound = (unbound_loaded && unbound_alpha > 0.0f);
        for (int idx = 0; idx < int(kv_snapshots.size()); ++idx) {
            if (kv_snapshots[idx].unbound_active != want_unbound) continue;
            uint32_t L = uint32_t(kv_snapshots[idx].tokens.size());
            if (L == 0 || L >= len || L <= best_len) continue;
            if (std::memcmp(kv_snapshots[idx].tokens.data(), prompt_ids, L * sizeof(int32_t)) != 0) continue;
            best_idx = idx; best_len = L;
        }
        if (best_idx < 0) { reset_kv(); return 0; }
        @autoreleasepool {
            if (best_idx + 1 < int(kv_snapshots.size())) {
                KVSnapshot tmp = std::move(kv_snapshots[best_idx]);
                kv_snapshots.erase(kv_snapshots.begin() + best_idx);
                kv_snapshots.push_back(std::move(tmp));
                best_idx = int(kv_snapshots.size()) - 1;
            }
            const auto& snap = kv_snapshots[best_idx];
            for (int i = 0; i < NUM_LAYERS; ++i)
                std::memcpy([kv_caches[i].win_kv contents], snap.win_kv.data() + size_t(i) * 256u * 512u, 256u * 512u * 2u);
            if (snap.has_mtp_kv && has_mtp) {
                for (int s = 0; s < 3; ++s)
                    std::memcpy([mtp_kv_caches[s].win_kv contents], snap.mtp_win_kv.data() + size_t(s) * 128u * 512u, 128u * 512u * 2u);
                if (out_mtp_seeded) *out_mtp_seeded = true;
            }
            static const int r2_layers[3] = {2, 8, 14};
            for (int r = 0; r < 3; ++r) {
                std::memcpy([kv_caches[r2_layers[r]].comp_kv_st contents], snap.r2_kv_st[r], 512u * 4u);
                std::memcpy([kv_caches[r2_layers[r]].comp_sc_st contents], snap.r2_sc_st[r], 512u * 4u);
            }
            static const int kv_src_layers[4] = {2, 8, 14, 20};
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            bool did_blit = false;
            for (int s = 0; s < 4; ++s) {
                int l = kv_src_layers[s];
                if (snap.comp_kv[s] != nil && snap.comp_kv_bytes[s] > 0) {
                    [blit copyFromBuffer:snap.comp_kv[s] sourceOffset:0 toBuffer:kv_caches[l].comp_kv destinationOffset:0 size:snap.comp_kv_bytes[s]];
                    [blit copyFromBuffer:snap.idx_k[s]   sourceOffset:0 toBuffer:kv_caches[l].idx_k   destinationOffset:0 size:snap.idx_k_bytes[s]];
                    did_blit = true;
                }
            }
            [blit endEncoding];
            if (did_blit) { [cb commit]; [cb waitUntilCompleted]; }

            live_tokens = snap.tokens;
            wait_engram_prefetch();
            engram.reset();
            engram.update_tokens(snap.tokens.data(), best_len, 0);
            return best_len;
        }
    }

    void set_chunk_vision(const int32_t* override_idx, const uint8_t* img_mask,
                          const uint16_t* chunk_embeds_bf16, uint32_t n_img_rows, uint32_t M) {
        if (!override_idx || !img_mask || !chunk_embeds_bf16 || n_img_rows == 0 || M == 0 || M > max_chunk) {
            if (chunk_has_img) {
                std::memset([b_img_mask contents], 0, chunk_img_M);
                chunk_has_img = false;
                chunk_img_M = 0;
            }
            return;
        }
        std::memcpy([b_img_ov_idx contents], override_idx, size_t(M) * sizeof(int32_t));
        std::memcpy([b_img_mask contents], img_mask, size_t(M));
        std::memcpy([b_img_emb contents], chunk_embeds_bf16, size_t(n_img_rows) * 5120ULL * sizeof(uint16_t));
        chunk_has_img = true;
        chunk_img_M = M;
    }

    int encode_image(const uint16_t* patches_bf16_pad608, uint32_t n_vit_h, uint32_t n_vit_w,
                     uint32_t n_llm_h, uint32_t n_llm_w, const int8_t* types, uint32_t n_span_toks,
                     uint16_t* out_embeds_bf16, double* out_ms) {
        if (!has_vision || !patches_bf16_pad608 || !types || !out_embeds_bf16) return -1;
        const uint32_t n = n_vit_h * n_vit_w;
        const uint32_t l = n_llm_h * n_llm_w;
        if (n == 0 || l == 0 || n_span_toks == 0) return -1;
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            constexpr uint32_t D = 1024u, H = 16u, INTER = 2816u, DIM = 5120u;
            const uint32_t n_pad = ((n + 63u) / 64u) * 64u;

            id<MTLBuffer> v_patches = mtl.alloc_staging(size_t(n) * 608ULL * 2ULL);
            std::memcpy([v_patches contents], patches_bf16_pad608, size_t(n) * 608ULL * 2ULL);

            auto alloc_priv = [&](size_t bytes) -> id<MTLBuffer> {
                return [mtl.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            };
            id<MTLBuffer> v_x   = alloc_priv(size_t(n) * D * 4ULL);
            id<MTLBuffer> v_tmp = alloc_priv(std::max<size_t>(size_t(n) * (2ULL * INTER), size_t(l) * DIM) * 4ULL);
            id<MTLBuffer> v_xn  = alloc_priv(std::max<size_t>(size_t(n) * INTER, size_t(l) * DIM) * 2ULL);
            id<MTLBuffer> v_q   = alloc_priv(size_t(n_pad) * D * 2ULL);
            id<MTLBuffer> v_k   = alloc_priv(size_t(n_pad) * D * 2ULL);
            id<MTLBuffer> v_v   = alloc_priv(size_t(n_pad) * D * 2ULL);
            id<MTLBuffer> v_cat = alloc_priv(size_t(n) * D * 2ULL);
            id<MTLBuffer> v_uf  = alloc_priv(size_t(l) * (9ULL * D) * 2ULL);
            id<MTLBuffer> v_y2  = mtl.alloc_staging(size_t(l) * DIM * 4ULL);

            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // 1. Patch embedding: [n, 608] x [1024, 608]^T + bias -> v_x [n, 1024] f32
            encode_bf16_linear(enc, v_patches, vis_patch_w, v_tmp, n, D, 608u, true);
            mtl.barrier(enc);
            {
                VitParams VP{n, n_pad, D, H, n_vit_w, n_vit_h, n_llm_w, 0u, 1u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_bias_add);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, v_tmp, 0, 1);
                mtl.set_buf(enc, vis_patch_b, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_th(enc, MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            // 2. 32 ViT blocks
            for (int bi = 0; bi < 32; ++bi) {
                const auto& blk = vis_blocks[bi];
                VitParams VP{n, n_pad, D, H, n_vit_w, n_vit_h, n_llm_w, 1u, 1u, 1e-6f, 10000.0f, 0.125f};

                // norm1 -> wqkv -> 2D RoPE split -> NAX 64x64 FlashAttention -> wo + bias + residual
                mtl.set_pso(enc, PSO_vit_rmsnorm);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, blk.norm1, 0, 1);
                mtl.set_buf(enc, v_xn, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_tg(enc, MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                encode_bf16_linear(enc, v_xn, blk.wqkv, v_tmp, n, 3u * D, D, true);
                mtl.barrier(enc);

                mtl.set_pso(enc, PSO_vit_rope_split);
                mtl.set_buf(enc, v_tmp, 0, 0); mtl.set_buf(enc, blk.bqkv, 0, 1);
                mtl.set_buf(enc, v_q, 0, 2); mtl.set_buf(enc, v_k, 0, 3); mtl.set_buf(enc, v_v, 0, 4);
                mtl.set_bytes(enc, &VP, sizeof(VP), 5);
                mtl.disp_tg(enc, MTLSizeMake(n_pad, H, 1), MTLSizeMake(32, 1, 1));
                mtl.barrier(enc);

                mtl.set_pso(enc, PSO_vit_flash_attn_hd64);
                mtl.set_buf(enc, v_q, 0, 0); mtl.set_buf(enc, v_k, 0, 1);
                mtl.set_buf(enc, v_v, 0, 2); mtl.set_buf(enc, v_cat, 0, 3);
                mtl.set_bytes(enc, &VP, sizeof(VP), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_pad / 64u, H, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                encode_bf16_linear(enc, v_cat, blk.wo, v_tmp, n, D, D, true);
                mtl.barrier(enc);

                mtl.set_pso(enc, PSO_vit_bias_add);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, v_tmp, 0, 1);
                mtl.set_buf(enc, blk.bo, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_th(enc, MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                // norm2 -> mlp.w1 -> SwiGLU -> mlp.w2 + residual
                mtl.set_pso(enc, PSO_vit_rmsnorm);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, blk.norm2, 0, 1);
                mtl.set_buf(enc, v_xn, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_tg(enc, MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                encode_bf16_linear(enc, v_xn, blk.w1, v_tmp, n, 2u * INTER, D, true);
                mtl.barrier(enc);

                VitParams VP_sg{n, n_pad, INTER, H, n_vit_w, n_vit_h, n_llm_w, 0u, 0u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_swiglu);
                mtl.set_buf(enc, v_tmp, 0, 0); mtl.set_buf(enc, v_xn, 0, 1);
                mtl.set_bytes(enc, &VP_sg, sizeof(VP_sg), 2);
                mtl.disp_th(enc, MTLSizeMake(n * INTER, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                encode_bf16_linear(enc, v_xn, blk.w2, v_tmp, n, D, INTER, true);
                mtl.barrier(enc);

                VitParams VP_nb{n, n_pad, D, H, n_vit_w, n_vit_h, n_llm_w, 1u, 0u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_bias_add);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, v_tmp, 0, 1);
                mtl.set_buf(enc, b_dummy, 0, 2); mtl.set_bytes(enc, &VP_nb, sizeof(VP_nb), 3);
                mtl.disp_th(enc, MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            // 3. Final ViT RMSNorm -> 3x3 Unfold -> Aligner w1 + GELU -> Aligner w2 + bias
            {
                VitParams VP{n, n_pad, D, H, n_vit_w, n_vit_h, n_llm_w, 0u, 0u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_rmsnorm);
                mtl.set_buf(enc, v_x, 0, 0); mtl.set_buf(enc, vis_norm, 0, 1);
                mtl.set_buf(enc, v_xn, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_tg(enc, MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                mtl.set_pso(enc, PSO_vit_unfold3);
                mtl.set_buf(enc, v_xn, 0, 0); mtl.set_buf(enc, v_uf, 0, 1);
                mtl.set_bytes(enc, &VP, sizeof(VP), 2);
                mtl.disp_tg(enc, MTLSizeMake(l, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            encode_bf16_linear(enc, v_uf, vis_al_w1, v_tmp, l, DIM, 9u * D, true);
            mtl.barrier(enc);
            {
                VitParams VP{l, n_pad, DIM, H, n_vit_w, n_vit_h, n_llm_w, 0u, 1u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_gelu_bias);
                mtl.set_buf(enc, v_tmp, 0, 0); mtl.set_buf(enc, vis_al_b1, 0, 1);
                mtl.set_buf(enc, v_xn, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_th(enc, MTLSizeMake(l * DIM, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            encode_bf16_linear(enc, v_xn, vis_al_w2, v_tmp, l, DIM, DIM, true);
            mtl.barrier(enc);
            {
                VitParams VP{l, n_pad, DIM, H, n_vit_w, n_vit_h, n_llm_w, 0u, 1u, 1e-6f, 10000.0f, 0.125f};
                mtl.set_pso(enc, PSO_vit_bias_add);
                mtl.set_buf(enc, v_y2, 0, 0); mtl.set_buf(enc, v_tmp, 0, 1);
                mtl.set_buf(enc, vis_al_b2, 0, 2); mtl.set_bytes(enc, &VP, sizeof(VP), 3);
                mtl.disp_th(enc, MTLSizeMake(l * DIM, 1, 1), MTLSizeMake(256, 1, 1));
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            // 4. Assemble span embeddings (delimiters + BF16-rounded aligner rows)
            const float* rows = (const float*)[v_y2 contents];
            uint32_t next_row = 0;
            for (uint32_t i = 0; i < n_span_toks; ++i) {
                uint16_t* dst = out_embeds_bf16 + size_t(i) * DIM;
                switch (types[i]) {
                    case 0: std::memcpy(dst, vis_img_start.data(),   DIM * 2ULL); break;
                    case 3: std::memcpy(dst, vis_img_end.data(),     DIM * 2ULL); break;
                    case 2: std::memcpy(dst, vis_img_newline.data(), DIM * 2ULL); break;
                    case 1: {
                        if (next_row >= l) return -2;
                        const float* src = rows + size_t(next_row++) * DIM;
                        for (uint32_t d = 0; d < DIM; ++d) dst[d] = f32_to_bf16_rne(src[d]);
                        break;
                    }
                    default: return -3;
                }
            }
            if (next_row != l) return -4;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace dsx

struct DsxEngine {
    dsx::EngineImpl impl;
};

extern "C" {

DsxEngine* dsx_create(const DsxConfig* cfg) {
    if (!cfg) return nullptr;
    auto* e = new DsxEngine();
    if (!e->impl.init(*cfg)) { delete e; return nullptr; }
    return e;
}

void dsx_destroy(DsxEngine* eng) { delete eng; }
void dsx_reset_kv(DsxEngine* eng) { if (eng) eng->impl.reset_kv(); }
bool dsx_has_mtp(const DsxEngine* eng) { return eng ? eng->impl.has_mtp : false; }

void dsx_prepare_engram(DsxEngine* eng, const int32_t* token_ids, uint32_t count, uint32_t start_pos) {
    if (eng) eng->impl.prepare_engram(token_ids, count, start_pos);
}

int32_t dsx_forward(DsxEngine* eng, const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                    bool return_all_logits, bool seed_mtp_kv, bool greedy_only, int ced_mode,
                    uint32_t prefetch_start, uint32_t prefetch_M, uint32_t trunk_len,
                    double* gpu_ms_out) {
    if (!eng) return -1;
    return eng->impl.forward(token_ids, M, start_pos, return_all_logits, seed_mtp_kv,
                             greedy_only, ced_mode, prefetch_start, prefetch_M, trunk_len, gpu_ms_out);
}

void dsx_draft_mtp(DsxEngine* eng, int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh,
                   uint32_t mh_base_pos, uint32_t b_draft, bool use_shortlist,
                   int32_t* out_drafts, float* out_conf, int32_t* out_alt, float* out_alt_prob,
                   double* gpu_ms_out) {
    if (eng) eng->impl.draft_mtp(last_tok, start_pos, n_new_mh, mh_base_pos, b_draft,
                                 use_shortlist, out_drafts, out_conf, out_alt, out_alt_prob, gpu_ms_out);
}

void dsx_flush_mtp_kv(DsxEngine* eng, uint32_t n_new_mh, uint32_t mh_base_pos) {
    if (eng) eng->impl.flush_mtp_kv(n_new_mh, mh_base_pos);
}

void dsx_rollback_r2_tail(DsxEngine* eng, uint32_t accepted_idx, bool new_pos_is_odd) {
    if (eng) eng->impl.rollback_r2_tail(accepted_idx, new_pos_is_odd);
}

void dsx_commit_tree_alt(DsxEngine* eng, uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len) {
    if (eng) eng->impl.commit_tree_alt(alt_idx, alt_tok, alt_pos, trunk_len);
}

void dsx_set_gpu_sampler(DsxEngine* eng, float temperature, float min_p, uint64_t seed) {
    if (eng) eng->impl.set_gpu_sampler(temperature, min_p, seed);
}

int32_t dsx_verify_leviathan(DsxEngine* eng, const int32_t* drafts, uint32_t k_drafts,
                             float temperature, float top_p, uint64_t* rng_state, uint32_t* out_accepted) {
    if (!eng) { if (out_accepted) *out_accepted = 0; return 0; }
    return eng->impl.verify_leviathan(drafts, k_drafts, temperature, top_p, rng_state, out_accepted);
}

int32_t dsx_sample_logits(DsxEngine* eng, uint32_t slot, float temperature, float top_p, uint64_t* rng_state) {
    if (!eng) return 0;
    return eng->impl.sample_logits(slot, temperature, top_p, rng_state);
}

int32_t dsx_argmax_slot(const DsxEngine* eng, uint32_t slot) {
    if (!eng) return 0;
    return ((const int32_t*)[eng->impl.b_argmax contents])[slot];
}

const float* dsx_logits_ptr(const DsxEngine* eng, uint32_t slot) {
    if (!eng) return nullptr;
    return ((const float*)[eng->impl.b_logits contents]) + size_t(slot) * 129280ULL;
}

void dsx_save_kv_snapshot(DsxEngine* eng, const int32_t* seq, uint32_t len, bool mtp_seeded, bool pinned) {
    if (eng) eng->impl.save_kv_snapshot(seq, len, mtp_seeded, pinned);
}

uint32_t dsx_restore_best_prefix(DsxEngine* eng, const int32_t* prompt_ids, uint32_t len, bool* out_mtp_seeded) {
    if (!eng) return 0;
    return eng->impl.restore_best_prefix(prompt_ids, len, out_mtp_seeded);
}

void dsx_get_last_profile(const DsxEngine* eng, DsxProfile* out) {
    if (eng && out) *out = eng->impl.last_profile;
}

bool dsx_has_vision(const DsxEngine* eng) {
    return eng ? eng->impl.has_vision : false;
}

int dsx_encode_image(DsxEngine* eng, const uint16_t* patches_bf16_pad608,
                     uint32_t n_vit_h, uint32_t n_vit_w, uint32_t n_llm_h, uint32_t n_llm_w,
                     const int8_t* types, uint32_t n_span_toks,
                     uint16_t* out_embeds_bf16, double* out_ms) {
    if (!eng) return -1;
    return eng->impl.encode_image(patches_bf16_pad608, n_vit_h, n_vit_w, n_llm_h, n_llm_w,
                                  types, n_span_toks, out_embeds_bf16, out_ms);
}

void dsx_set_chunk_vision(DsxEngine* eng, const int32_t* override_idx, const uint8_t* img_mask,
                          const uint16_t* chunk_embeds_bf16, uint32_t n_img_rows, uint32_t M) {
    if (eng) eng->impl.set_chunk_vision(override_idx, img_mask, chunk_embeds_bf16, n_img_rows, M);
}

int dsx_set_unbound_layer(DsxEngine* eng, int32_t layer_id, const float* u_f32, uint32_t k, float scale) {
    if (!eng || !u_f32 || k == 0u || k > 8u) return -1;
    auto& impl = eng->impl;
    if (layer_id < 0 || layer_id >= impl.num_layers_loaded) return -1;
    @autoreleasepool {
        const size_t bytes = size_t(k) * 5120u * sizeof(float);
        id<MTLBuffer> stg = impl.mtl.alloc_staging(bytes);
        std::memcpy([stg contents], u_f32, bytes);
        id<MTLBuffer> dev = impl.mtl.upload_private_ro(stg, bytes);
        impl.mtl.pin_allocation(dev);
        auto& L = impl.layers[size_t(layer_id)];
        L.unbound_u = dev;
        L.unbound_k = k;
        L.unbound_scale = scale;
        impl.unbound_loaded = true;
    }
    return 0;
}

void dsx_set_unbound_alpha(DsxEngine* eng, float alpha) {
    if (!eng) return;
    eng->impl.unbound_alpha = (alpha > 0.0f) ? alpha : 0.0f;
}

bool dsx_has_unbound(const DsxEngine* eng) {
    return eng ? eng->impl.unbound_loaded : false;
}

} // extern "C"
