#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsxEngine DsxEngine;

typedef struct {
    const char* model_dir;
    const char* shader_dir;
    const char* cache_dir;
    uint32_t max_seq_len;
    uint32_t max_chunk;
    bool exact_mode;          // true: FP8/BF16 exact NAX; false: fast M5 INT8 NAX prefill where beneficial
    bool enable_dspark;       // load 3-layer DSpark MTP draft head
    bool enable_profile;      // collect per-stage GPU timings
    // Engram tables built natively in Rust (zero Python dependency!)
    uint32_t engram_vocab_size;
    uint32_t engram_comp_vocab;
    int32_t  engram_pad_id;
    const int32_t* engram_token_map;     // [engram_vocab_size]
    const int64_t* engram_primes;        // [2 * 24]
    const int64_t* engram_offsets;       // [2 * 24]
    const int64_t* engram_multipliers;   // [2 * 4]
    // Optional ASCII+Special shortlist for fast DSpark drafting
    const int32_t* shortlist_ids;
    uint32_t shortlist_len;
    // Quantization & Swift MoE routing options (default false/0/0.0 = bit-exact lossless)
    bool     quant_dense;     // H32 + Lloyd-Max QH4 (4.50 bpw) for dense FP8 projections + LM head
    uint32_t moe_quant_mode;  // 0=lossless MXFP4, 1=QH25 (w1/w3 QH2 + w2 QH3), 2=QH2 (all QH2)
    float    swift_thresh;    // 0.0=off; >0=Verify-Consensus singleton-tail rank>=4 pruning threshold
    uint32_t safe_draft_k;    // 0=off (use swift_thresh); >0=SafeHighK (100+k=distance-decaying + free union reuse)
} DsxConfig;

typedef struct {
    double hc_ms;
    double attn_qkv_ms;
    double indexer_ms;
    double csa2_ms;
    double attn_o_ms;
    double engram_ms;
    double moe_gate_ms;
    double moe_routed_ms;
    double moe_shared_ms;
    double head_ms;
    double total_gpu_ms;
    double engram_wait_ms;
} DsxProfile;

DsxEngine* dsx_create(const DsxConfig* cfg);
void       dsx_destroy(DsxEngine* eng);
void       dsx_reset_kv(DsxEngine* eng);
bool       dsx_has_mtp(const DsxEngine* eng);

// Prepare Engram compressed-token cache for upcoming prompt tokens
void dsx_prepare_engram(DsxEngine* eng, const int32_t* token_ids, uint32_t count, uint32_t start_pos);

// Forward M tokens starting at start_pos.
// ced_mode: -1=auto, 0=full, 1=encoder-only (multi-chunk skip L20..39), 2=final tail128
// Returns argmax token for position M-1 (or -1 on error).
int32_t dsx_forward(
    DsxEngine* eng,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t start_pos,
    bool return_all_logits,
    bool seed_mtp_kv,
    bool greedy_only,
    int ced_mode,
    uint32_t prefetch_start,
    uint32_t prefetch_M,
    uint32_t trunk_len,
    double* gpu_ms_out
);

// Run 3-layer DSpark MTP draft from last accepted token -> B_draft tokens (+ optional top-2 alt0/alt1)
void dsx_draft_mtp(
    DsxEngine* eng,
    int32_t last_tok,
    uint32_t start_pos,
    uint32_t n_new_mh,
    uint32_t mh_base_pos,
    uint32_t b_draft,
    bool use_shortlist,
    int32_t* out_drafts,
    float* out_conf,
    int32_t* out_alt,
    float* out_alt_prob,
    double* gpu_ms_out
);

void dsx_flush_mtp_kv(DsxEngine* eng, uint32_t n_new_mh, uint32_t mh_base_pos);
void dsx_rollback_r2_tail(DsxEngine* eng, uint32_t accepted_idx, bool new_pos_is_odd);
void dsx_commit_tree_alt(DsxEngine* eng, uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len);

// Sample token from slot (greedy if temperature <= 0, GPU/NEON Gumbel-Max if top_p >= 1.0, NEON top-p otherwise)
void    dsx_set_gpu_sampler(DsxEngine* eng, float temperature, float min_p, uint64_t seed);
int32_t dsx_verify_leviathan(DsxEngine* eng, const int32_t* drafts, uint32_t k_drafts,
                             float temperature, float top_p, uint64_t* rng_state, uint32_t* out_accepted);
int32_t dsx_sample_logits(DsxEngine* eng, uint32_t slot, float temperature, float top_p, uint64_t* rng_state);
int32_t dsx_argmax_slot(const DsxEngine* eng, uint32_t slot);
const float* dsx_logits_ptr(const DsxEngine* eng, uint32_t slot);

// Prefix KV snapshot pool (zero-copy append-only comp_kv/idx_k reuse)
void     dsx_save_kv_snapshot(DsxEngine* eng, const int32_t* seq, uint32_t len, bool mtp_seeded, bool pinned);
uint32_t dsx_restore_best_prefix(DsxEngine* eng, const int32_t* prompt_ids, uint32_t len, bool* out_mtp_seeded);

// Profile stats
void dsx_get_last_profile(const DsxEngine* eng, DsxProfile* out);

// Native Metal 4.1 Vision Tower (DeepSeek-V4.1 32-layer ViT + 3x3 Aligner)
bool dsx_has_vision(const DsxEngine* eng);
int  dsx_encode_image(
    DsxEngine* eng,
    const uint16_t* patches_bf16_pad608, // [n_vit_h * n_vit_w, 608]
    uint32_t n_vit_h,
    uint32_t n_vit_w,
    uint32_t n_llm_h,
    uint32_t n_llm_w,
    const int8_t* types,                 // [n_span_toks]
    uint32_t n_span_toks,
    uint16_t* out_embeds_bf16,           // [n_span_toks, 5120]
    double* out_ms
);
void dsx_set_chunk_vision(
    DsxEngine* eng,
    const int32_t* override_idx,         // [M] (-1 = text, >=0 = row in chunk_embeds_bf16)
    const uint8_t* img_mask,             // [M] (0 = text bias, 1 = vision bias_vl)
    const uint16_t* chunk_embeds_bf16,   // [n_img_rows, 5120]
    uint32_t n_img_rows,
    uint32_t M
);

// Runtime Unbound (Uncensored) Rank-K Orthogonal Residual Subspace Projection
// (bit-exact 0% drift when alpha == 0.0; isolated KV prefix snapshots per mode)
int  dsx_set_unbound_layer(DsxEngine* eng, int32_t layer_id, const float* u_f32, uint32_t k, float scale);
void dsx_set_unbound_alpha(DsxEngine* eng, float alpha);
bool dsx_has_unbound(const DsxEngine* eng);

#ifdef __cplusplus
}
#endif
