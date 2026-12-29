//! Safe Rust FFI bindings for dsx-metal native Metal 4.1 C++/ObjC++ engine.

use std::ffi::{CString, c_char, c_int};
use std::path::Path;

use crate::engram::{ENGRAM_PAD_ID, EngramTables};

#[repr(C)]
struct RawDsxEngine {
    _private: [u8; 0],
}

#[repr(C)]
struct DsxConfig {
    model_dir: *const c_char,
    shader_dir: *const c_char,
    cache_dir: *const c_char,
    max_seq_len: u32,
    max_chunk: u32,
    exact_mode: bool,
    enable_dspark: bool,
    enable_profile: bool,
    engram_vocab_size: u32,
    engram_comp_vocab: u32,
    engram_pad_id: i32,
    engram_token_map: *const i32,
    engram_primes: *const i64,
    engram_offsets: *const i64,
    engram_multipliers: *const i64,
    shortlist_ids: *const i32,
    shortlist_len: u32,
    quant_dense: bool,
    moe_quant_mode: u32,
    swift_thresh: f32,
    safe_draft_k: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DsxProfile {
    pub hc_ms: f64,
    pub attn_qkv_ms: f64,
    pub indexer_ms: f64,
    pub csa2_ms: f64,
    pub attn_o_ms: f64,
    pub engram_ms: f64,
    pub moe_gate_ms: f64,
    pub moe_routed_ms: f64,
    pub moe_shared_ms: f64,
    pub head_ms: f64,
    pub total_gpu_ms: f64,
    pub engram_wait_ms: f64,
}

unsafe extern "C" {
    fn dsx_create(cfg: *const DsxConfig) -> *mut RawDsxEngine;
    fn dsx_destroy(eng: *mut RawDsxEngine);
    fn dsx_reset_kv(eng: *mut RawDsxEngine);
    fn dsx_has_mtp(eng: *const RawDsxEngine) -> bool;
    fn dsx_prepare_engram(eng: *mut RawDsxEngine, token_ids: *const i32, count: u32, start_pos: u32);
    fn dsx_forward(
        eng: *mut RawDsxEngine,
        token_ids: *const i32,
        m: u32,
        start_pos: u32,
        return_all_logits: bool,
        seed_mtp_kv: bool,
        greedy_only: bool,
        ced_mode: c_int,
        prefetch_start: u32,
        prefetch_m: u32,
        trunk_len: u32,
        gpu_ms_out: *mut f64,
    ) -> i32;
    fn dsx_draft_mtp(
        eng: *mut RawDsxEngine,
        last_tok: i32,
        start_pos: u32,
        n_new_mh: u32,
        mh_base_pos: u32,
        b_draft: u32,
        use_shortlist: bool,
        out_drafts: *mut i32,
        out_conf: *mut f32,
        out_alt: *mut i32,
        out_alt_prob: *mut f32,
        gpu_ms_out: *mut f64,
    );
    fn dsx_flush_mtp_kv(eng: *mut RawDsxEngine, n_new_mh: u32, mh_base_pos: u32);
    fn dsx_rollback_r2_tail(eng: *mut RawDsxEngine, accepted_idx: u32, new_pos_is_odd: bool);
    fn dsx_commit_tree_alt(
        eng: *mut RawDsxEngine,
        alt_idx: u32,
        alt_tok: i32,
        alt_pos: u32,
        trunk_len: u32,
    );
    fn dsx_set_gpu_sampler(eng: *mut RawDsxEngine, temperature: f32, min_p: f32, seed: u64);
    fn dsx_verify_leviathan(
        eng: *mut RawDsxEngine,
        drafts: *const i32,
        k_drafts: u32,
        temperature: f32,
        top_p: f32,
        rng_state: *mut u64,
        out_accepted: *mut u32,
    ) -> i32;
    fn dsx_sample_logits(
        eng: *mut RawDsxEngine,
        slot: u32,
        temperature: f32,
        top_p: f32,
        rng_state: *mut u64,
    ) -> i32;
    fn dsx_argmax_slot(eng: *const RawDsxEngine, slot: u32) -> i32;
    fn dsx_save_kv_snapshot(
        eng: *mut RawDsxEngine,
        seq: *const i32,
        len: u32,
        mtp_seeded: bool,
        pinned: bool,
    );
    fn dsx_restore_best_prefix(
        eng: *mut RawDsxEngine,
        prompt_ids: *const i32,
        len: u32,
        out_mtp_seeded: *mut bool,
    ) -> u32;
    fn dsx_get_last_profile(eng: *const RawDsxEngine, out: *mut DsxProfile);
    fn dsx_has_vision(eng: *const RawDsxEngine) -> bool;
    fn dsx_encode_image(
        eng: *mut RawDsxEngine,
        patches_bf16_pad608: *const u16,
        n_vit_h: u32,
        n_vit_w: u32,
        n_llm_h: u32,
        n_llm_w: u32,
        types: *const i8,
        n_span_toks: u32,
        out_embeds_bf16: *mut u16,
        out_ms: *mut f64,
    ) -> c_int;
    fn dsx_set_chunk_vision(
        eng: *mut RawDsxEngine,
        override_idx: *const i32,
        img_mask: *const u8,
        chunk_embeds_bf16: *const u16,
        n_img_rows: u32,
        m: u32,
    );
    fn dsx_set_unbound_layer(
        eng: *mut RawDsxEngine,
        layer_id: i32,
        u_f32: *const f32,
        k: u32,
        scale: f32,
    ) -> c_int;
    fn dsx_set_unbound_alpha(eng: *mut RawDsxEngine, alpha: f32);
    fn dsx_has_unbound(eng: *const RawDsxEngine) -> bool;
}

pub struct DsxEngine {
    raw: *mut RawDsxEngine,
    pub max_seq_len: u32,
    pub max_chunk: u32,
    pub has_shortlist: bool,
    pub is_quantized: bool,
    in_shortlist: Vec<bool>,
}

unsafe impl Send for DsxEngine {}

impl DsxEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_dir: &Path,
        shader_dir: &Path,
        cache_dir: &Path,
        max_seq_len: u32,
        max_chunk: u32,
        exact_mode: bool,
        enable_dspark: bool,
        enable_profile: bool,
        quant_dense: bool,
        moe_quant_mode: u32,
        swift_thresh: f32,
        safe_draft_k: u32,
        engram: &EngramTables,
    ) -> Result<Self, String> {
        let c_model = CString::new(model_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_shader = CString::new(shader_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_cache = CString::new(cache_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;

        let cfg = DsxConfig {
            model_dir: c_model.as_ptr(),
            shader_dir: c_shader.as_ptr(),
            cache_dir: c_cache.as_ptr(),
            max_seq_len,
            max_chunk,
            exact_mode,
            enable_dspark,
            enable_profile,
            engram_vocab_size: engram.vocab_size,
            engram_comp_vocab: engram.comp_vocab,
            engram_pad_id: ENGRAM_PAD_ID,
            engram_token_map: engram.token_map.as_ptr(),
            engram_primes: engram.primes.as_ptr(),
            engram_offsets: engram.offsets.as_ptr(),
            engram_multipliers: engram.multipliers.as_ptr(),
            shortlist_ids: engram.shortlist_ids.as_ptr(),
            shortlist_len: engram.shortlist_ids.len() as u32,
            quant_dense,
            moe_quant_mode,
            swift_thresh,
            safe_draft_k,
        };

        let raw = unsafe { dsx_create(&cfg) };
        if raw.is_null() {
            return Err("dsx_create returned null (check stderr for Metal/safetensors error)".into());
        }
        let mut in_shortlist = vec![false; 129_280];
        for &id in &engram.shortlist_ids {
            if id >= 0 && (id as usize) < in_shortlist.len() {
                in_shortlist[id as usize] = true;
            }
        }
        Ok(Self {
            raw,
            max_seq_len,
            max_chunk,
            has_shortlist: !engram.shortlist_ids.is_empty(),
            is_quantized: quant_dense || moe_quant_mode > 0 || swift_thresh > 0.0 || safe_draft_k > 0,
            in_shortlist,
        })
    }

    pub fn token_in_shortlist(&self, tok: i32) -> bool {
        tok >= 0 && (tok as usize) < self.in_shortlist.len() && self.in_shortlist[tok as usize]
    }

    pub fn has_mtp(&self) -> bool {
        unsafe { dsx_has_mtp(self.raw) }
    }

    pub fn has_vision(&self) -> bool {
        unsafe { dsx_has_vision(self.raw) }
    }

    pub fn has_unbound(&self) -> bool {
        unsafe { dsx_has_unbound(self.raw) }
    }

    pub fn set_unbound_layer(&mut self, layer_id: i32, u_f32: &[f32], k: u32, scale: f32) -> Result<(), String> {
        if u_f32.len() != (k as usize) * 5120 {
            return Err(format!("invalid unbound U len {} for k={k}", u_f32.len()));
        }
        let rc = unsafe { dsx_set_unbound_layer(self.raw, layer_id, u_f32.as_ptr(), k, scale) };
        if rc != 0 {
            return Err(format!("dsx_set_unbound_layer failed for layer {layer_id} (rc={rc})"));
        }
        Ok(())
    }

    pub fn set_unbound_alpha(&mut self, alpha: f32) {
        unsafe { dsx_set_unbound_alpha(self.raw, alpha) }
    }

    pub fn encode_image(
        &mut self,
        patches_bf16_pad608: &[u16],
        n_vit_h: usize,
        n_vit_w: usize,
        n_llm_h: usize,
        n_llm_w: usize,
        types: &[i8],
    ) -> Result<(Vec<u16>, f64), String> {
        let mut out = vec![0u16; types.len() * 5120];
        let mut ms = 0.0f64;
        let rc = unsafe {
            dsx_encode_image(
                self.raw,
                patches_bf16_pad608.as_ptr(),
                n_vit_h as u32,
                n_vit_w as u32,
                n_llm_h as u32,
                n_llm_w as u32,
                types.as_ptr(),
                types.len() as u32,
                out.as_mut_ptr(),
                &mut ms,
            )
        };
        if rc != 0 {
            return Err(format!("dsx_encode_image failed (rc={rc})"));
        }
        Ok((out, ms))
    }

    pub fn set_chunk_vision(
        &mut self,
        override_idx: &[i32],
        img_mask: &[u8],
        chunk_embeds_bf16: &[u16],
        n_img_rows: usize,
    ) {
        unsafe {
            dsx_set_chunk_vision(
                self.raw,
                override_idx.as_ptr(),
                img_mask.as_ptr(),
                chunk_embeds_bf16.as_ptr(),
                n_img_rows as u32,
                override_idx.len() as u32,
            );
        }
    }

    pub fn reset_kv(&mut self) {
        unsafe { dsx_reset_kv(self.raw) };
    }

    pub fn prepare_engram(&mut self, tokens: &[i32], start_pos: u32) {
        unsafe { dsx_prepare_engram(self.raw, tokens.as_ptr(), tokens.len() as u32, start_pos) };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        tokens: &[i32],
        start_pos: u32,
        return_all_logits: bool,
        seed_mtp_kv: bool,
        greedy_only: bool,
        ced_mode: i32,
        prefetch_start: u32,
        prefetch_m: u32,
        trunk_len: u32,
    ) -> (i32, f64) {
        let mut ms = 0.0f64;
        let tok = unsafe {
            dsx_forward(
                self.raw,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos,
                return_all_logits,
                seed_mtp_kv,
                greedy_only,
                ced_mode,
                prefetch_start,
                prefetch_m,
                trunk_len,
                &mut ms,
            )
        };
        (tok, ms)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_mtp(
        &mut self,
        last_tok: i32,
        start_pos: u32,
        n_new_mh: u32,
        mh_base_pos: u32,
        b_draft: u32,
        use_shortlist: bool,
        with_tree_alt: bool,
    ) -> ([i32; 11], [f32; 11], [i32; 2], [f32; 2], f64) {
        let mut drafts = [0i32; 11];
        let mut conf = [0.0f32; 11];
        let mut alt = [0i32; 2];
        let mut alt_prob = [0.0f32; 2];
        let mut ms = 0.0f64;
        unsafe {
            dsx_draft_mtp(
                self.raw,
                last_tok,
                start_pos,
                n_new_mh,
                mh_base_pos,
                b_draft,
                use_shortlist,
                drafts.as_mut_ptr(),
                conf.as_mut_ptr(),
                if with_tree_alt { alt.as_mut_ptr() } else { std::ptr::null_mut() },
                if with_tree_alt { alt_prob.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut ms,
            );
        }
        (drafts, conf, alt, alt_prob, ms)
    }

    pub fn flush_mtp_kv(&mut self, n_new_mh: u32, mh_base_pos: u32) {
        unsafe { dsx_flush_mtp_kv(self.raw, n_new_mh, mh_base_pos) }
    }

    pub fn rollback_r2_tail(&mut self, accepted_idx: u32, new_pos_is_odd: bool) {
        unsafe { dsx_rollback_r2_tail(self.raw, accepted_idx, new_pos_is_odd) };
    }

    pub fn commit_tree_alt(&mut self, alt_idx: u32, alt_tok: i32, alt_pos: u32, trunk_len: u32) {
        unsafe { dsx_commit_tree_alt(self.raw, alt_idx, alt_tok, alt_pos, trunk_len) };
    }

    pub fn set_gpu_sampler(&mut self, temperature: f32, min_p: f32, seed: u64) {
        unsafe { dsx_set_gpu_sampler(self.raw, temperature, min_p, seed) };
    }

    pub fn verify_leviathan(
        &mut self,
        drafts: &[i32],
        temperature: f32,
        top_p: f32,
        rng: &mut u64,
    ) -> (usize, i32) {
        let mut accepted = 0u32;
        let bonus = unsafe {
            dsx_verify_leviathan(
                self.raw,
                drafts.as_ptr(),
                drafts.len() as u32,
                temperature,
                top_p,
                rng,
                &mut accepted,
            )
        };
        (accepted as usize, bonus)
    }

    pub fn sample_logits(&mut self, slot: u32, temperature: f32, top_p: f32, rng: &mut u64) -> i32 {
        unsafe { dsx_sample_logits(self.raw, slot, temperature, top_p, rng) }
    }

    pub fn argmax_slot(&self, slot: u32) -> i32 {
        unsafe { dsx_argmax_slot(self.raw, slot) }
    }

    pub fn save_kv_snapshot(&mut self, seq: &[i32], mtp_seeded: bool, pinned: bool) {
        unsafe { dsx_save_kv_snapshot(self.raw, seq.as_ptr(), seq.len() as u32, mtp_seeded, pinned) };
    }

    pub fn restore_best_prefix(&mut self, prompt_ids: &[i32]) -> (u32, bool) {
        let mut mtp_seeded = false;
        let len = unsafe {
            dsx_restore_best_prefix(self.raw, prompt_ids.as_ptr(), prompt_ids.len() as u32, &mut mtp_seeded)
        };
        (len, mtp_seeded)
    }

    pub fn last_profile(&self) -> DsxProfile {
        let mut p = DsxProfile::default();
        unsafe { dsx_get_last_profile(self.raw, &mut p) };
        p
    }
}

impl Drop for DsxEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { dsx_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
