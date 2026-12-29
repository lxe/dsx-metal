//! Prefill (Multi-Turn CED) + Adaptive DSpark 3-Layer MTP + Coupled Gumbel-Max / Leviathan
//! Lossless Stochastic Speculation + 9-Bin Bayesian DraftPolicy + Wide M<=64 Burst Speculative Editing.

use std::time::Instant;

use tokenizers::Tokenizer;

use crate::burst::{BurstDrafter, BurstSource};
use crate::dsml_drafter::{DsmlDraftTracker, DsmlTrieDrafter};
use crate::ffi::DsxEngine;
use crate::loop_guard::{Dsv41LoopGuard, LoopAction, THINK_END_TOKEN_ID};
use crate::vision::EncodedImageSpan;

pub const EOS_TOKEN_ID: i32 = 1;
pub const DEEPSEEK_DIGIT0_ID: i32 = 18; // '0'..'9' == 18..=27 in DeepSeek-V4.1-Flash-1214

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub use_dspark: bool,
    pub use_tree: bool,
    pub use_ngram: bool,
    pub burst_edit: bool,
    pub use_prefix_cache: bool,
    pub ced_prefill: bool,
    pub digit0_id: i32,
    pub prediction: Vec<i32>,
    pub prediction_esc: Vec<i32>,
    pub shadow_views: Vec<Vec<i32>>,
    pub cache_keys: Vec<i32>,
    pub images: Vec<EncodedImageSpan>,
    pub unbound_alpha: f32,
    pub dsml_drafter: Option<DsmlTrieDrafter>,
    pub loop_guard: bool,
    pub started_in_thinking: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            use_dspark: true,
            use_tree: true,
            use_ngram: true,
            burst_edit: true,
            use_prefix_cache: true,
            ced_prefill: true,
            digit0_id: DEEPSEEK_DIGIT0_ID,
            prediction: Vec::new(),
            prediction_esc: Vec::new(),
            shadow_views: Vec::new(),
            cache_keys: Vec::new(),
            images: Vec::new(),
            unbound_alpha: 0.0,
            dsml_drafter: None,
            loop_guard: true,
            started_in_thinking: false,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct GenStats {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub verify_steps: u32,
    pub draft_steps: u32,
    pub tree_alt_hits: u32,
    pub ngram_hits: u32,
    pub dsml_trie_hits: u32,
    pub burst_steps: u32,
    pub burst_drafted: u32,
    pub burst_accepted: u32,
    pub draft_gpu_ms: f64,
    pub verify_gpu_ms: f64,
    pub think_loop_broken: bool,
    pub tail_loop_broken: bool,
}

impl GenStats {
    pub fn prefill_tok_s(&self) -> f64 {
        let computed = self.prompt_tokens.saturating_sub(self.cached_tokens);
        if self.prefill_ms > 0.0 {
            (computed as f64) * 1000.0 / self.prefill_ms
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 {
            (self.generated_tokens as f64) * 1000.0 / self.decode_ms
        } else {
            0.0
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        if self.verify_steps > 0 {
            (self.generated_tokens as f64) / (self.verify_steps as f64)
        } else {
            0.0
        }
    }
}

/// Fast rolling n-gram suffix matcher fallback (used only when --no-burst-edit).
fn find_ngram_draft(history: &[i32], max_draft: usize) -> Vec<i32> {
    let n = history.len();
    if n < 8 || max_draft == 0 {
        return Vec::new();
    }
    for gram in [8usize, 6, 5, 4] {
        if n <= gram + 1 {
            continue;
        }
        let needle = &history[n - gram..n];
        let start_min = n.saturating_sub(8192);
        let mut i = n - gram - 1;
        loop {
            if &history[i..i + gram] == needle {
                let avail = (n - (i + gram)).min(max_draft);
                if avail >= 4 {
                    return history[i + gram..i + gram + avail].to_vec();
                }
            }
            if i <= start_min {
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}

pub fn run_generation<F>(
    eng: &mut DsxEngine,
    prompt_ids: &[i32],
    params: &GenParams,
    on_token: F,
) -> (Vec<i32>, GenStats)
where
    F: FnMut(i32) -> bool,
{
    run_generation_with_ready(eng, prompt_ids, params, None, |_| {}, on_token)
}

pub fn run_generation_with_ready<R, F>(
    eng: &mut DsxEngine,
    prompt_ids: &[i32],
    params: &GenParams,
    tokenizer: Option<&Tokenizer>,
    on_ready: R,
    mut on_token: F,
) -> (Vec<i32>, GenStats)
where
    R: FnOnce(u32),
    F: FnMut(i32) -> bool,
{
    let mut stats = GenStats {
        prompt_tokens: prompt_ids.len() as u32,
        ..Default::default()
    };
    if prompt_ids.is_empty() || params.max_tokens == 0 {
        on_ready(0);
        return (Vec::new(), stats);
    }

    // Configure per-request Runtime Unbound Switch BEFORE prefix restore so KV snapshots
    // isolate stock (alpha == 0.0) vs Unbound (alpha > 0.0) cleanly!
    eng.set_unbound_alpha(params.unbound_alpha);

    let greedy = params.temperature <= 1e-4;
    let gpu_gumbel = !greedy && params.top_p >= 0.999;
    let gpu_fast_path = greedy || gpu_gumbel;
    let mut rng = if params.seed == 0 { 0x9e3779b97f4a7c15 } else { params.seed };
    let can_dspark = params.use_dspark && eng.has_mtp();

    if gpu_gumbel {
        eng.set_gpu_sampler(params.temperature, params.min_p, rng);
    } else {
        eng.set_gpu_sampler(0.0, 0.0, 0);
    }

    // 1. Prefix KV Cache Lookup (keyed by cache_keys so distinct images never collide!)
    let key_slice: &[i32] = if params.cache_keys.len() == prompt_ids.len() {
        &params.cache_keys
    } else {
        prompt_ids
    };
    let t_prefill = Instant::now();
    let (mut cached_len, mut mtp_seeded) = if params.use_prefix_cache {
        eng.restore_best_prefix(key_slice)
    } else {
        eng.reset_kv();
        (0, false)
    };
    // Never start mid-image-span if a prefix snapshot somehow fell inside one
    for im in &params.images {
        let s = im.start as u32;
        let e = (im.start + im.len) as u32;
        if cached_len > s && cached_len < e {
            eng.reset_kv();
            cached_len = 0;
            mtp_seeded = false;
            break;
        }
    }
    stats.cached_tokens = cached_len;
    on_ready(cached_len);

    // 2. Multi-chunk Prefill with Double-Buffered Async Engram Prefetch + Multi-Turn CED + Prefix Snap
    let total_p = prompt_ids.len() as u32;
    let max_chunk = eng.max_chunk.min(2048);
    if total_p > cached_len {
        eng.prepare_engram(&prompt_ids[cached_len as usize..], cached_len);
    }

    // Save an exact prefix snapshot 4 tokens before the end (before <｜Assistant｜><think>\n)
    // so multi-turn follow-ups reuse 100% of prior context even when <think> is stripped!
    let pre_snap_pos: u32 = if params.use_prefix_cache && total_p >= 128 && total_p > cached_len + 8 {
        total_p - 4
    } else {
        0
    };

    // Multi-turn CED eligibility: works for BOTH cold (cached_len == 0) AND multi-turn
    // cached follow-ups (cached_len > 0) whenever the new uncached suffix exceeds 256 tokens,
    // because tail-128 CED completely refreshes the 128-token decoder sliding window!
    let ced_target_end = if pre_snap_pos > cached_len { pre_snap_pos } else { total_p };
    let can_ced = params.ced_prefill && ced_target_end.saturating_sub(cached_len) > 256;

    let mut pos = cached_len;
    let mut first_tok = 0i32;
    while pos < total_p {
        let target_end = if pre_snap_pos > pos { pre_snap_pos } else { total_p };
        let rem = target_end - pos;
        let ch = rem.min(max_chunk);
        let is_snap_boundary = pre_snap_pos > 0 && (pos + ch) == pre_snap_pos;
        let is_last = (pos + ch) == total_p;
        let next_start = if is_last { 0 } else { pos + ch };
        let next_m = if is_last {
            0
        } else {
            let nxt_end = if pre_snap_pos > next_start { pre_snap_pos } else { total_p };
            (nxt_end - next_start).min(max_chunk)
        };

        let ced_mode = if !can_ced || (pre_snap_pos > 0 && pos >= pre_snap_pos) {
            0
        } else if !is_last && !is_snap_boundary {
            1 // encoder-only (skip L20..39 on non-final chunks!)
        } else if ch >= 128 {
            2 // tail-128 CED (completely refreshes 128-slot decoder win_kv!)
        } else {
            0
        };

        let seed_mtp = (is_last || is_snap_boundary) && can_dspark;
        if !params.images.is_empty() {
            let chunk_start = pos as usize;
            let chunk_end = (pos + ch) as usize;
            let mut ov_idx = vec![-1i32; ch as usize];
            let mut img_mask = vec![0u8; ch as usize];
            let mut chunk_emb: Vec<u16> = Vec::new();
            let mut n_img_rows = 0usize;
            for im in &params.images {
                let im_end = im.start + im.len;
                let ov_s = chunk_start.max(im.start);
                let ov_e = chunk_end.min(im_end);
                if ov_s < ov_e {
                    for p_idx in ov_s..ov_e {
                        let local_m = p_idx - chunk_start;
                        let src_row = p_idx - im.start;
                        ov_idx[local_m] = n_img_rows as i32;
                        img_mask[local_m] = 1;
                        chunk_emb.extend_from_slice(&im.embeds_bf16[src_row * 5120..(src_row + 1) * 5120]);
                        n_img_rows += 1;
                    }
                }
            }
            if n_img_rows > 0 {
                eng.set_chunk_vision(&ov_idx, &img_mask, &chunk_emb, n_img_rows);
            }
        }
        let (sampled_tok, _ms) = eng.forward(
            &prompt_ids[pos as usize..(pos + ch) as usize],
            pos,
            false,
            seed_mtp,
            gpu_fast_path || !is_last,
            ced_mode,
            next_start,
            next_m,
            0,
        );
        if is_snap_boundary {
            eng.save_kv_snapshot(&key_slice[..pre_snap_pos as usize], seed_mtp, total_p <= 4096);
        }
        if is_last {
            first_tok = if gpu_fast_path {
                sampled_tok
            } else {
                eng.sample_logits(0, params.temperature, params.top_p, &mut rng)
            };
            if seed_mtp {
                mtp_seeded = true;
            }
        }
        pos += ch;
    }
    stats.prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    if params.use_prefix_cache && total_p >= 32 {
        eng.save_kv_snapshot(key_slice, mtp_seeded, total_p <= 4096);
    }

    // Emit first generated token
    let mut generated = Vec::with_capacity(params.max_tokens as usize);
    let mut history = Vec::with_capacity(prompt_ids.len() + params.max_tokens as usize);
    history.extend_from_slice(prompt_ids);

    let mut loop_guard = Dsv41LoopGuard::new(
        params.loop_guard,
        params.started_in_thinking,
        THINK_END_TOKEN_ID,
    );
    let mut dsml_tracker = DsmlDraftTracker::default();
    let mut piece_dec = tokenizer.map(|t| t.decode_stream(false));
    let mut observe_tok = |tok: i32,
                           lg: &mut Dsv41LoopGuard,
                           dt: &mut DsmlDraftTracker|
     -> LoopAction {
        let piece = if let Some(ds) = piece_dec.as_mut() {
            match ds.step(tok as u32) {
                Ok(Some(s)) => s,
                Ok(None) => String::new(),
                Err(_) => {
                    if let Some(t) = tokenizer {
                        *ds = t.decode_stream(false);
                        t.decode(&[tok as u32], false).unwrap_or_default()
                    } else {
                        String::new()
                    }
                }
            }
        } else {
            String::new()
        };
        if let Some(ref dd) = params.dsml_drafter {
            dt.observe_piece(dd, &piece);
        }
        lg.observe(tok, &piece)
    };

    let mut cur_tok = first_tok;
    let mut cur_pos = total_p;

    generated.push(cur_tok);
    history.push(cur_tok);
    stats.generated_tokens = 1;
    let first_act = observe_tok(cur_tok, &mut loop_guard, &mut dsml_tracker);
    if cur_tok == EOS_TOKEN_ID
        || first_act == LoopAction::ForceStop
        || !on_token(cur_tok)
        || stats.generated_tokens >= params.max_tokens
    {
        stats.think_loop_broken = loop_guard.think_loop_triggered;
        stats.tail_loop_broken = loop_guard.tail_loop_triggered;
        eng.set_gpu_sampler(0.0, 0.0, 0);
        eng.set_unbound_alpha(0.0);
        return (generated, stats);
    }

    // 3. Decode Loop (Adaptive DSpark + Tree + Wide M<=64 BurstEdit + 9-Bin Bayesian DraftPolicy!)
    let t_decode = Instant::now();
    let mut n_new_mh: u32 = 0;
    let mut mh_base_pos: u32 = total_p;
    let mut ema_acc: f32 = 3.5;
    let mut use_shortlist_draft = eng.has_shortlist;

    let use_burst = params.burst_edit && (params.use_ngram || !params.prediction.is_empty());
    let mut burst = BurstDrafter::new(params.digit0_id, prompt_ids.len());
    if use_burst {
        if !params.prediction.is_empty() {
            let esc = if params.prediction_esc.is_empty() {
                None
            } else {
                Some(params.prediction_esc.as_slice())
            };
            burst.set_prediction(&params.prediction, esc);
        }
        if !params.shadow_views.is_empty() {
            burst.set_shadow_views(&params.shadow_views);
        }
    }

    // Online-calibrated M5 Ultra MoE verify latency curve & per-position DSpark confidence calibration
    let mut ema_fwd = [0.0f64; 13];
    for m in 1..=12 {
        ema_fwd[m] = if eng.is_quantized {
            10.5 + 1.45 * ((m - 1) as f64)
        } else {
            19.0 + 3.2 * ((m - 1) as f64)
        };
    }
    let mut fwd_seen = [0u32; 13];
    let mut spec_round: u32 = 0;
    let mut ema_draft_ms: f64 = if eng.is_quantized { 1.6 } else { 2.8 };
    let mut ema_cal_acc = [0.85f32; 11];
    let mut ema_cal_conf = [0.85f32; 11];

    while stats.generated_tokens < params.max_tokens && cur_pos + 2 < eng.max_seq_len {
        let remaining = ((params.max_tokens - stats.generated_tokens) as usize)
            .min((eng.max_seq_len - cur_pos - 1) as usize);

        if !can_dspark || remaining <= 1 {
            let (sampled_tok, ms) = eng.forward(&[cur_tok], cur_pos, false, false, gpu_fast_path, 0, 0, 0, 0);
            stats.verify_steps += 1;
            stats.verify_gpu_ms += ms;
            let next_tok = if gpu_fast_path {
                sampled_tok
            } else {
                eng.sample_logits(0, params.temperature, params.top_p, &mut rng)
            };
            cur_pos += 1;
            cur_tok = next_tok;
            generated.push(cur_tok);
            history.push(cur_tok);
            stats.generated_tokens += 1;
            let act = observe_tok(cur_tok, &mut loop_guard, &mut dsml_tracker);
            if cur_tok == EOS_TOKEN_ID || !on_token(cur_tok) || act == LoopAction::ForceStop {
                break;
            }
            if act == LoopAction::ForceCloseThink && stats.generated_tokens < params.max_tokens {
                // Feed cur_tok into KV, then pivot cleanly to `</think>`
                let _ = eng.forward(&[cur_tok], cur_pos, false, false, true, 0, 0, 0, 0);
                cur_pos += 1;
                cur_tok = THINK_END_TOKEN_ID;
                generated.push(cur_tok);
                history.push(cur_tok);
                stats.generated_tokens += 1;
                if !on_token(cur_tok) {
                    break;
                }
            }
            continue;
        }

        let hist_prefix = &history[..history.len() - 1];
        let max_burst_k = 127usize.min(remaining - 1);
        let mut verify_buf = Vec::with_capacity(128);
        verify_buf.push(cur_tok);

        let mut is_copy_draft = false;
        let mut is_dsml_draft = false;
        let mut burst_meta: Option<(BurstSource, usize, usize)> = None;
        let mut normal_lk_meta: Option<(BurstSource, usize, usize, usize)> = None;
        let mut trunk_len: u32 = 0;
        let mut alt_toks = [0i32; 2];
        let mut n_alt: usize = 0;
        let mut last_conf = [0.0f32; 11];
        let mut drafted_k: usize = 0;

        if use_burst {
            if let Some(bp) = burst.plan_burst(hist_prefix, cur_tok, max_burst_k) {
                if n_new_mh > 0 {
                    eng.flush_mtp_kv(n_new_mh, mh_base_pos);
                    n_new_mh = 0;
                }
                verify_buf.extend_from_slice(&bp.draft);
                burst_meta = Some((bp.src, bp.pos, bp.match_len));
                is_copy_draft = true;
            } else if let Some(ip) = burst.draft_inline(hist_prefix, cur_tok, 11usize.min(remaining - 1)) {
                if n_new_mh > 0 {
                    eng.flush_mtp_kv(n_new_mh, mh_base_pos);
                    n_new_mh = 0;
                }
                verify_buf.extend_from_slice(&ip.draft);
                normal_lk_meta = Some((ip.src, ip.pos, ip.match_len, 0));
                is_copy_draft = true;
            }
        } else if params.use_ngram && remaining >= 5 {
            let ng = find_ngram_draft(&history, remaining.min(11));
            if ng.len() >= 4 {
                if n_new_mh > 0 {
                    eng.flush_mtp_kv(n_new_mh, mh_base_pos);
                    n_new_mh = 0;
                }
                verify_buf.extend_from_slice(&ng);
                is_copy_draft = true;
            }
        }

        // Zero-GPU-cost deterministic DSML tool-call Trie draft (KL = 0, lossless verify!)
        if !is_copy_draft {
            if let Some(ref dd) = params.dsml_drafter {
                let td = dd.draft(hist_prefix, cur_tok, &dsml_tracker, EOS_TOKEN_ID, 11usize.min(remaining - 1));
                if td.len() >= 2 {
                    if n_new_mh > 0 {
                        eng.flush_mtp_kv(n_new_mh, mh_base_pos);
                        n_new_mh = 0;
                    }
                    verify_buf.extend_from_slice(&td);
                    is_dsml_draft = true;
                    is_copy_draft = true;
                }
            }
        }

        if !is_copy_draft {
            let (t11, t9, t7) = if eng.is_quantized { (7.0f32, 5.2f32, 3.6f32) } else { (8.2f32, 6.4f32, 4.6f32) };
            let b_draft: u32 = if ema_acc >= t11 && remaining >= 11 {
                11
            } else if ema_acc >= t9 && remaining >= 9 {
                9
            } else if ema_acc >= t7 && remaining >= 7 {
                7
            } else {
                5
            };
            // 1-level speculative tree is active in BOTH greedy AND Coupled Gumbel-Max (T>0, top_p=1.0)!
            let want_tree = gpu_fast_path && params.use_tree && b_draft == 5 && remaining >= 3;
            let (drafts, conf, alts, alt_probs, d_ms) = eng.draft_mtp(
                cur_tok,
                cur_pos - 1,
                n_new_mh,
                mh_base_pos,
                b_draft,
                use_shortlist_draft,
                want_tree,
            );
            stats.draft_steps += 1;
            stats.draft_gpu_ms += d_ms;
            if d_ms > 0.5 && d_ms < 25.0 {
                ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * d_ms;
            }
            let t_d = if d_ms > 0.5 && d_ms < 25.0 { d_ms } else { ema_draft_ms };

            // Sunk-cost-correct expected tok/s optimizer using per-position calibrated DSpark conf[0..max_d]
            let max_d = (b_draft as usize).min(remaining - 1);
            let mut trunk_cum = [1.0f64; 12];
            let mut trunk_exp = [1.0f64; 12];
            for k in 0..max_d {
                last_conf[k] = conf[k];
                let mult = (ema_cal_acc[k] / ema_cal_conf[k].max(1e-3)).clamp(if k >= 5 { 0.15 } else { 0.60 }, 1.25);
                let pk = (conf[k] * mult).clamp(0.02, 0.98) as f64;
                trunk_cum[k + 1] = trunk_cum[k] * pk;
                trunk_exp[k + 1] = trunk_exp[k] + trunk_cum[k + 1];
            }

            let mut best_k: usize = 0;
            let mut best_n_alt: usize = 0;
            let mut best_rate = 1.0 / (t_d + ema_fwd[1]);
            for k in 0..max_d {
                let m_tot = (k + 2).min(12);
                let rate = trunk_exp[k + 1] / (t_d + ema_fwd[m_tot]);
                if rate > best_rate {
                    best_rate = rate;
                    best_k = k + 1;
                    best_n_alt = 0;
                }
            }
            // Stale-window exploration probe when joint acceptance >= 0.85
            if best_k < max_d && best_k + 2 <= 12 {
                let m_next = best_k + 2;
                let stale = fwd_seen[m_next] == 0 || spec_round.saturating_sub(fwd_seen[m_next]) > 64;
                if stale && trunk_cum[best_k + 1] >= 0.85 {
                    best_k += 1;
                }
            }

            if want_tree && best_k >= 1 && best_k <= 4 && alt_probs[0] >= 0.15 && alts[0] != drafts[0] {
                let p_miss0 = (1.0 - trunk_cum[1]).max(0.0);
                let gain_alt0 = (alt_probs[0] as f64).min(p_miss0);
                let m_tree1 = (best_k + 2).min(7);
                let rate_tree1 = (trunk_exp[best_k] + gain_alt0) / (t_d + ema_fwd[m_tree1]);
                if rate_tree1 > best_rate {
                    best_n_alt = 1;
                }
            }

            drafted_k = best_k;
            let mut dvec = drafts[..best_k].to_vec();
            if use_burst && best_n_alt == 0 {
                let off = dvec.len();
                if let Some((esrc, epos, elen)) =
                    burst.extend_neural_draft(hist_prefix, cur_tok, &mut dvec, 11usize.min(remaining - 1))
                {
                    normal_lk_meta = Some((esrc, epos, elen, off));
                }
            }
            verify_buf.extend_from_slice(&dvec);
            if best_n_alt >= 1 {
                trunk_len = verify_buf.len() as u32;
                verify_buf.push(alts[0]);
                alt_toks[0] = alts[0];
                if best_n_alt == 2 {
                    verify_buf.push(alts[1]);
                    alt_toks[1] = alts[1];
                }
                n_alt = best_n_alt;
            }
        }

        let m_verify = verify_buf.len();
        let k_trunk = if trunk_len > 0 { trunk_len as usize } else { verify_buf.len() };
        let k_drafts = k_trunk - 1;
        let (_, v_ms) = eng.forward(&verify_buf, cur_pos, true, false, gpu_fast_path, 0, 0, 0, trunk_len);
        stats.verify_steps += 1;
        stats.verify_gpu_ms += v_ms;

        spec_round = spec_round.saturating_add(1);
        if m_verify <= 12 && v_ms > 2.0 && v_ms < 200.0 {
            fwd_seen[m_verify] = spec_round;
            ema_fwd[m_verify] = 0.80 * ema_fwd[m_verify] + 0.20 * v_ms;
            let slope = if eng.is_quantized { 1.8 } else { 3.0 };
            for j in (m_verify + 1)..=12 {
                if ema_fwd[j] < ema_fwd[j - 1] + slope {
                    ema_fwd[j] = ema_fwd[j - 1] + slope;
                }
            }
            for j in (1..m_verify).rev() {
                if ema_fwd[j] > ema_fwd[j + 1] {
                    ema_fwd[j] = ema_fwd[j + 1];
                }
            }
        }

        // Verify trunk tokens against target (GPU greedy / Coupled Gumbel-Max OR exact NEON Leviathan top-p!)
        let mut accepted = 0usize;
        let mut bonus_tok: i32;
        let mut hit_alt: Option<usize> = None;

        if gpu_fast_path {
            bonus_tok = eng.argmax_slot(0);
            if k_trunk > 1 && bonus_tok == verify_buf[1] {
                accepted = 1;
                for j in 1..(k_trunk - 1) {
                    let pred = eng.argmax_slot(j as u32);
                    if pred == verify_buf[j + 1] {
                        accepted += 1;
                    } else {
                        bonus_tok = pred;
                        break;
                    }
                }
                if accepted == k_trunk - 1 {
                    bonus_tok = eng.argmax_slot((k_trunk - 1) as u32);
                }
            } else if trunk_len > 0 {
                for a in 0..n_alt {
                    if bonus_tok == alt_toks[a] {
                        hit_alt = Some(a);
                        break;
                    }
                }
            }
        } else {
            let (acc_cnt, btok) = eng.verify_leviathan(&verify_buf[1..k_trunk], params.temperature, params.top_p, &mut rng);
            accepted = acc_cnt;
            bonus_tok = btok;
        }

        // Update BurstDrafter AIMD & warm cursor state
        if use_burst {
            if let Some((bsrc, bpos, blen)) = burst_meta {
                burst.on_burst_result(bsrc, bpos, blen, k_drafts, accepted, bonus_tok, 127);
                stats.burst_steps += 1;
                stats.burst_drafted += k_drafts as u32;
                stats.burst_accepted += accepted as u32;
            } else if hit_alt.is_none() {
                burst.on_normal_result(k_drafts, accepted, bonus_tok, normal_lk_meta);
            }
        }

        // Update online per-position confidence calibration for observed DSpark draft positions
        if !is_copy_draft && drafted_k > 0 {
            let obs = (accepted + 1).min(drafted_k);
            for k in 0..obs {
                let hit = if k < accepted { 1.0f32 } else { 0.0f32 };
                ema_cal_acc[k] = 0.90 * ema_cal_acc[k] + 0.10 * hit;
                ema_cal_conf[k] = 0.90 * ema_cal_conf[k] + 0.10 * last_conf[k];
            }
        }

        // Disable shortlist dynamically if backbone emits non-shortlist token (e.g. CJK/emoji)
        if use_shortlist_draft && !eng.token_in_shortlist(bonus_tok) {
            use_shortlist_draft = false;
        }

        if let Some(a_idx) = hit_alt {
            stats.tree_alt_hits += 1;
            let alt_tok = alt_toks[a_idx];
            let alt_pos = cur_pos + 1;
            eng.commit_tree_alt(a_idx as u32, alt_tok, alt_pos, trunk_len);
            let next_after_alt = eng.argmax_slot(trunk_len + a_idx as u32);

            let mut stop = false;
            let mut force_close_think = false;
            for (ti, &t) in [alt_tok, next_after_alt].iter().enumerate() {
                if stats.generated_tokens >= params.max_tokens {
                    stop = true;
                    break;
                }
                generated.push(t);
                history.push(t);
                stats.generated_tokens += 1;
                let act = observe_tok(t, &mut loop_guard, &mut dsml_tracker);
                if t == EOS_TOKEN_ID || !on_token(t) || act == LoopAction::ForceStop {
                    stop = true;
                    break;
                }
                if act == LoopAction::ForceCloseThink && stats.generated_tokens < params.max_tokens {
                    // If alt_tok triggered, cur_pos+1 already holds alt_tok; if next_after_alt triggered, feed it first.
                    if ti == 0 {
                        cur_pos += 2;
                        mh_base_pos = cur_pos - 2;
                        n_new_mh = 2;
                    } else {
                        eng.flush_mtp_kv(2, cur_pos);
                        let _ = eng.forward(&[next_after_alt], cur_pos + 2, false, false, true, 0, 0, 0, 0);
                        cur_pos += 3;
                        mh_base_pos = cur_pos;
                        n_new_mh = 0;
                    }
                    cur_tok = THINK_END_TOKEN_ID;
                    generated.push(cur_tok);
                    history.push(cur_tok);
                    stats.generated_tokens += 1;
                    if !on_token(cur_tok) {
                        stop = true;
                    }
                    force_close_think = true;
                    break;
                }
            }
            if !force_close_think {
                mh_base_pos = cur_pos;
                n_new_mh = 2;
                cur_pos += 2;
                cur_tok = next_after_alt;
                ema_acc = 0.75 * ema_acc + 0.25 * 2.0;
            }
            if stop {
                break;
            }
            continue;
        }

        if is_dsml_draft && accepted > 0 {
            stats.dsml_trie_hits += accepted as u32;
        } else if (is_copy_draft || normal_lk_meta.is_some()) && accepted > 0 {
            stats.ngram_hits += accepted as u32;
        }

        let mut stop = false;
        let mut emitted_acc = 0usize;
        let mut forced_close_mid = false;
        for &t in &verify_buf[1..=accepted] {
            if stats.generated_tokens >= params.max_tokens {
                stop = true;
                break;
            }
            generated.push(t);
            history.push(t);
            stats.generated_tokens += 1;
            emitted_acc += 1;
            let act = observe_tok(t, &mut loop_guard, &mut dsml_tracker);
            if t == EOS_TOKEN_ID || !on_token(t) || act == LoopAction::ForceStop {
                stop = true;
                break;
            }
            if act == LoopAction::ForceCloseThink && stats.generated_tokens < params.max_tokens {
                forced_close_mid = true;
                break;
            }
        }

        let effective_acc = if forced_close_mid { emitted_acc } else { accepted };
        let new_pos = cur_pos + 1 + effective_acc as u32;
        if effective_acc < k_trunk - 1 {
            eng.rollback_r2_tail(effective_acc as u32, (new_pos & 1) == 1);
        }

        if forced_close_mid {
            mh_base_pos = cur_pos;
            n_new_mh = 1 + effective_acc as u32;
            cur_pos = new_pos;
            cur_tok = THINK_END_TOKEN_ID;
            generated.push(cur_tok);
            history.push(cur_tok);
            stats.generated_tokens += 1;
            if !on_token(cur_tok) {
                break;
            }
            continue;
        }

        let mut forced_close_bonus = false;
        if !stop && stats.generated_tokens < params.max_tokens {
            generated.push(bonus_tok);
            history.push(bonus_tok);
            stats.generated_tokens += 1;
            let act = observe_tok(bonus_tok, &mut loop_guard, &mut dsml_tracker);
            if bonus_tok == EOS_TOKEN_ID || !on_token(bonus_tok) || act == LoopAction::ForceStop {
                stop = true;
            } else if act == LoopAction::ForceCloseThink && stats.generated_tokens < params.max_tokens {
                forced_close_bonus = true;
            }
        }

        if forced_close_bonus {
            eng.flush_mtp_kv(1 + effective_acc as u32, cur_pos);
            let _ = eng.forward(&[bonus_tok], new_pos, false, false, true, 0, 0, 0, 0);
            cur_pos = new_pos + 1;
            mh_base_pos = cur_pos;
            n_new_mh = 0;
            cur_tok = THINK_END_TOKEN_ID;
            generated.push(cur_tok);
            history.push(cur_tok);
            stats.generated_tokens += 1;
            if !on_token(cur_tok) {
                break;
            }
            continue;
        }

        mh_base_pos = cur_pos;
        n_new_mh = 1 + effective_acc as u32;
        cur_pos = new_pos;
        cur_tok = bonus_tok;
        if !is_copy_draft {
            ema_acc = 0.75 * ema_acc + 0.25 * (n_new_mh as f32);
        }

        if stop {
            break;
        }
    }

    stats.think_loop_broken = loop_guard.think_loop_triggered;
    stats.tail_loop_broken = loop_guard.tail_loop_triggered;
    eng.set_gpu_sampler(0.0, 0.0, 0);
    eng.set_unbound_alpha(0.0);
    stats.decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    (generated, stats)
}
