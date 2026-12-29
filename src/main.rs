//! dsx-metal — Bare-metal Rust + Metal 4.1 NAX inference engine for DeepSeek-V4.1-Flash-1214
//! on Apple M5 Ultra (512 GiB Unified Memory).

mod burst;
mod dsml_drafter;
mod engram;
mod ffi;
mod generate;
mod loop_guard;
mod server;
mod unbound;
mod vision;
mod webui;

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use clap::{Parser, Subcommand};
use deepseek_recipe_core::conversation::Conversation;
use deepseek_recipe_core::messages::InputMessage;
use deepseek_recipe_encoding::PromptEncoding;
use tokenizers::Tokenizer;

use crate::engram::build_engram_tables;
use crate::ffi::DsxEngine;
use crate::generate::{EOS_TOKEN_ID, GenParams, run_generation, run_generation_with_ready};
use crate::server::{ServerState, build_encoding};

#[derive(Parser, Debug)]
#[command(name = "dsx-metal", about = "Apple M5 Ultra Metal 4.1 NAX engine for DeepSeek-V4.1-Flash-1214")]
struct Cli {
    #[arg(long, default_value = "/Users/lxe/models/DeepSeek-V4.1-Flash-1214")]
    model_dir: PathBuf,

    #[arg(long, default_value = "shaders")]
    shader_dir: PathBuf,

    #[arg(long, default_value = "/Users/lxe/.cache/dsx-metal")]
    cache_dir: PathBuf,

    #[arg(long, default_value_t = 65536)]
    ctx: u32,

    #[arg(long, default_value_t = 2048)]
    max_chunk: u32,

    #[arg(long, default_value_t = false)]
    no_dspark: bool,

    #[arg(long, default_value_t = false)]
    no_ced: bool,

    #[arg(long, default_value_t = true)]
    exact: bool,

    #[arg(long, default_value_t = false)]
    profile: bool,

    /// Quantize dense FP8 projections + LM head to on-GPU H32 + Lloyd-Max QH4 (4.50 bpw)
    #[arg(long, default_value_t = false)]
    quant_dense: bool,

    /// Quantize MoE experts on GPU at load time: none (MXFP4 4.25bpw), qh25 (w13=2.50/w2=3.50bpw), qh2 (all 2.50bpw)
    #[arg(long, default_value = "none")]
    moe_quant: String,

    /// Verify-Consensus singleton-tail Swift routing threshold (0.0=off; default 0.90 in --turbo when safe-draft-k=0)
    #[arg(long)]
    swift_k: Option<f32>,

    /// Distance-decaying SafeHighK draft routing (0=off, 104=anchor Top-6 + drafts 4/3/2 + free union reuse)
    #[arg(long)]
    safe_draft_k: Option<u32>,

    /// Turbo preset (high-quality M5 Ultra speedup): --quant-dense --moe-quant qh25 --swift-k 0.90
    #[arg(long, default_value_t = false)]
    turbo: bool,

    /// Disable wide M<=128 Burst Speculative Editing (enabled by default)
    #[arg(long, default_value_t = false)]
    no_burst_edit: bool,

    /// Optional 0.59 MiB Runtime Unbound SVD safetensors sidecar (e.g. 002_unbound_svd_v1.safetensors)
    #[arg(long)]
    unbound: Option<PathBuf>,

    /// Multiplier for the Runtime Unbound projection when enabled (default: 1.0)
    #[arg(long, default_value_t = 1.0)]
    unbound_scale: f32,

    /// Zero-RAM model alias exposing Unbound mode in /v1/models & WebUI router mode (default: <model>-Uncensored; 'none' enables Unbound by default on primary model)
    #[arg(long)]
    unbound_alias: Option<String>,

    /// Disable zero-overhead <think> & post-</think> loop breaker (Dsv41LoopGuard)
    #[arg(long, default_value_t = false)]
    no_loop_guard: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Start OpenAI + Anthropic compatible HTTP server with embedded llama.cpp WebUI
    Serve {
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "DeepSeek-V4.1-Flash-1214")]
        model_name: String,
        /// Optional disk directory overriding the embedded llama.cpp WebUI assets
        #[arg(long)]
        webui_dir: Option<PathBuf>,
    },
    /// Generate a response from a prompt on stdout
    Generate {
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = false)]
        no_think: bool,
    },
    /// Verify parity between serial M=1 decode and DSpark speculative tree decode
    Verify {
        #[arg(long, default_value = "Write a Python function to compute the nth Fibonacci number using matrix exponentiation, and explain its time complexity briefly.")]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
    },
    /// Benchmark cold prefill, M=1 decode, and DSpark speculative decode throughput
    Bench {
        #[arg(long, default_value_t = 2048)]
        prompt_len: usize,
        #[arg(long, default_value_t = 256)]
        gen_tokens: u32,
    },
}

fn resolve_shader_dir(given: &Path) -> PathBuf {
    if given.exists() {
        return given.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join("shaders"), dir.join("../shaders"), dir.join("../../shaders")] {
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    given.to_path_buf()
}

fn load_tokenizer(model_dir: &Path) -> Result<Tokenizer, String> {
    Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| format!("Failed to load tokenizer.json: {e}"))
}

fn encode_chat_prompt(tok: &Tokenizer, prompt: &str, think: bool) -> Result<Vec<i32>, String> {
    let enc = build_encoding(tok);
    let conv = Conversation {
        messages: vec![InputMessage::User {
            content: deepseek_recipe_core::prompt!("{prompt}"),
            image_sources: Vec::new(),
        }],
        thinking_mode: think,
        ..Default::default()
    };
    let ids = enc.encode(&conv).map_err(|e| format!("Encode error: {e}"))?;
    Ok(ids.into_iter().map(|x| x as i32).collect())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    let shader_dir = resolve_shader_dir(&cli.shader_dir);

    let quant_dense = cli.quant_dense || cli.turbo;
    let moe_quant_mode: u32 = match cli.moe_quant.to_lowercase().as_str() {
        "qh2" => 2,
        "qh25" | "qh2.5" => 1,
        "none" | "mxfp4" if cli.turbo => 1,
        "none" | "mxfp4" => 0,
        other => panic!("Invalid --moe-quant value '{other}' (expected: none, qh25, qh2)"),
    };
    let swift_thresh = match cli.swift_k {
        Some(v) => v,
        None => if cli.turbo { 0.90 } else { 0.0 },
    };
    let safe_draft_k = match cli.safe_draft_k {
        Some(v) => v,
        None => 0,
    };

    let tok = load_tokenizer(&cli.model_dir).expect("load tokenizer");
    let engram = build_engram_tables(&cli.model_dir).expect("build engram tables");
    let mut engine = DsxEngine::new(
        &cli.model_dir,
        &shader_dir,
        &cli.cache_dir,
        cli.ctx,
        cli.max_chunk,
        cli.exact,
        !cli.no_dspark,
        cli.profile,
        quant_dense,
        moe_quant_mode,
        swift_thresh,
        safe_draft_k,
        &engram,
    )
    .expect("initialize DsxEngine");

    if let Some(ref unbound_path) = cli.unbound {
        unbound::load_unbound_sidecar(&mut engine, unbound_path)
            .expect("load Runtime Unbound SVD sidecar");
    }

    match cli.cmd {
        Command::Serve { host, port, model_name, webui_dir } => {
            let encoding = build_encoding(&tok);
            let webui_dir = webui_dir.filter(|p| p.is_dir());
            let has_vision = engine.has_vision();
            let has_unbound = engine.has_unbound();
            let unbound_alias = if has_unbound {
                match cli.unbound_alias.as_deref().map(str::trim) {
                    Some(s) if s.eq_ignore_ascii_case("none") || s.is_empty() => None,
                    Some(s) => Some(s.to_string()),
                    None => Some(format!("{model_name}-Uncensored")),
                }
            } else {
                None
            };
            if has_unbound {
                if let Some(ref ua) = unbound_alias {
                    eprintln!(
                        "[server] Runtime Unbound Switch ready (scale={:.2}): stock='{}' (0.000% drift) | uncensored='{}' (or header x-dsx-unbound: on)",
                        cli.unbound_scale, model_name, ua
                    );
                } else {
                    eprintln!(
                        "[server] Runtime Unbound Switch active by default on '{}' (scale={:.2}; disable per request with x-dsx-unbound: off)",
                        model_name, cli.unbound_scale
                    );
                }
            }
            let state = Arc::new(ServerState {
                engine: Mutex::new(engine),
                tokenizer: Arc::new(tok),
                encoding,
                model_name,
                ctx_limit: cli.ctx,
                has_vision,
                has_unbound,
                unbound_scale: cli.unbound_scale,
                unbound_alias,
                default_loop_guard: !cli.no_loop_guard,
                default_dspark: !cli.no_dspark,
                default_ced: !cli.no_ced,
                default_burst_edit: !cli.no_burst_edit,
                webui_dir,
                telemetry: Arc::new(Mutex::new(server::LiveTelemetry::default())),
                vision_cache: Mutex::new(VecDeque::with_capacity(16)),
            });
            server::serve(state, &host, port).await.expect("serve failed");
        }

        Command::Generate { prompt, max_tokens, temperature, top_p, no_think } => {
            let prompt_ids = encode_chat_prompt(&tok, &prompt, !no_think).expect("encode prompt");
            let params = GenParams {
                max_tokens,
                temperature,
                top_p,
                use_dspark: !cli.no_dspark,
                use_tree: !cli.no_dspark,
                use_ngram: true,
                burst_edit: !cli.no_burst_edit,
                use_prefix_cache: false,
                ced_prefill: !cli.no_ced,
                unbound_alpha: if engine.has_unbound() { cli.unbound_scale } else { 0.0 },
                loop_guard: !cli.no_loop_guard,
                started_in_thinking: !no_think,
                ..Default::default()
            };
            let mut emitted: Vec<u32> = Vec::new();
            let mut printed_bytes = 0usize;
            let (_ids, stats) = run_generation_with_ready(&mut engine, &prompt_ids, &params, Some(&tok), |_| {}, |t| {
                if t == EOS_TOKEN_ID {
                    return false;
                }
                emitted.push(t as u32);
                if let Ok(full) = tok.decode(&emitted, false) {
                    if full.len() > printed_bytes && full.is_char_boundary(printed_bytes) {
                        let d = &full[printed_bytes..];
                        if !d.contains('\u{FFFD}') {
                            print!("{d}");
                            let _ = io::stdout().flush();
                            printed_bytes = full.len();
                        }
                    }
                }
                true
            });
            println!();
            eprintln!(
                "\n[stats] prompt={} {:.1}ms ({:.1} tok/s) | gen={} {:.1}ms ({:.1} tok/s, {:.2} tok/step, draft={:.1}ms, verify={:.1}ms, tree_alt={}, ngram={})",
                stats.prompt_tokens,
                stats.prefill_ms,
                stats.prefill_tok_s(),
                stats.generated_tokens,
                stats.decode_ms,
                stats.decode_tok_s(),
                stats.avg_tokens_per_step(),
                stats.draft_gpu_ms,
                stats.verify_gpu_ms,
                stats.tree_alt_hits,
                stats.ngram_hits
            );
        }

        Command::Verify { prompt, max_tokens } => {
            if std::env::var("DSX_SELFTEST").is_ok() {
                let toks: Vec<i32> = vec![
                    0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500,
                ];
                engine.reset_kv();
                let mut t_m1 = 0i32;
                for (i, &tk) in toks.iter().enumerate() {
                    let (out, _) = engine.forward(&[tk], i as u32, false, false, false, 0, 0, 0, 0);
                    t_m1 = out;
                }
                engine.reset_kv();
                let mut t_m4 = 0i32;
                for chunk in 0..4 {
                    let (out, _) = engine.forward(&toks[chunk * 4..(chunk + 1) * 4], (chunk * 4) as u32, false, false, false, 0, 0, 0, 0);
                    t_m4 = out;
                }
                engine.reset_kv();
                let (t_m16, _) = engine.forward(&toks, 0, false, false, false, 0, 0, 0, 0);
                eprintln!("[selftest] M=1x16={t_m1} M=4x4={t_m4} M=16x1={t_m16}");
                return;
            }
            let prompt_ids = encode_chat_prompt(&tok, &prompt, true).expect("encode prompt");
            eprintln!("[verify] Prompt length: {} tokens. Running SERIAL (M=1) greedy...", prompt_ids.len());
            let serial_params = GenParams {
                max_tokens,
                temperature: 0.0,
                use_dspark: false,
                use_tree: false,
                use_ngram: false,
                use_prefix_cache: false,
                ced_prefill: false,
                ..Default::default()
            };
            let (serial_ids, serial_stats) = run_generation(&mut engine, &prompt_ids, &serial_params, |_| true);
            eprintln!(
                "[verify] SERIAL: {} tok in {:.1}ms ({:.1} tok/s)",
                serial_stats.generated_tokens, serial_stats.decode_ms, serial_stats.decode_tok_s()
            );

            eprintln!("[verify] Running DSPARK + TREE + NGRAM greedy...");
            let dspark_params = GenParams {
                max_tokens,
                temperature: 0.0,
                use_dspark: true,
                use_tree: true,
                use_ngram: true,
                use_prefix_cache: false,
                ced_prefill: false,
                ..Default::default()
            };
            let (dspark_ids, dspark_stats) = run_generation(&mut engine, &prompt_ids, &dspark_params, |_| true);
            eprintln!(
                "[verify] DSPARK: {} tok in {:.1}ms ({:.1} tok/s, {:.2} tok/step, draft={:.1}ms verify={:.1}ms, tree_alt={}, ngram={})",
                dspark_stats.generated_tokens,
                dspark_stats.decode_ms,
                dspark_stats.decode_tok_s(),
                dspark_stats.avg_tokens_per_step(),
                dspark_stats.draft_gpu_ms,
                dspark_stats.verify_gpu_ms,
                dspark_stats.tree_alt_hits,
                dspark_stats.ngram_hits
            );

            let mut mismatches = 0usize;
            for (i, (&a, &b)) in serial_ids.iter().zip(dspark_ids.iter()).enumerate() {
                if a != b {
                    if mismatches == 0 {
                        eprintln!("[verify] FIRST MISMATCH at token {i}: serial={a} vs dspark={b}");
                    }
                    mismatches += 1;
                }
            }
            if mismatches == 0 && serial_ids.len() == dspark_ids.len() {
                eprintln!("[verify] PASS: 100% BIT-EXACT TOKEN PARITY ({} / {} tokens match!)", serial_ids.len(), serial_ids.len());
            } else {
                eprintln!("[verify] MISMATCH COUNT: {mismatches} (len {} vs {})", serial_ids.len(), dspark_ids.len());
            }
            let text = tok.decode(&dspark_ids.iter().map(|&x| x as u32).collect::<Vec<_>>(), false).unwrap_or_default();
            println!("\n--- SAMPLE OUTPUT ---\n{text}");
        }

        Command::Bench { prompt_len, gen_tokens } => {
            let base = "In systems engineering, optimizing inference on unified memory GPUs requires careful attention to memory bandwidth, kernel fusion, and speculative decoding. ";
            let mut text = String::new();
            while text.len() < prompt_len * 6 {
                text.push_str(base);
            }
            let mut prompt_ids = encode_chat_prompt(&tok, &text, false).expect("encode");
            prompt_ids.truncate(prompt_len);
            eprintln!("[bench] Testing prompt_len={} gen_tokens={}", prompt_ids.len(), gen_tokens);

            // 1. Cold prefill + Warm Prefix Cache TTFT + Serial M=1 decode
            let serial_p = GenParams {
                max_tokens: gen_tokens.min(64),
                temperature: 0.0,
                use_dspark: false,
                use_tree: false,
                use_ngram: false,
                use_prefix_cache: true,
                ced_prefill: !cli.no_ced,
                ..Default::default()
            };
            let (_s_ids, s_st) = run_generation(&mut engine, &prompt_ids, &serial_p, |_| true);
            if cli.profile {
                let p = engine.last_profile();
                eprintln!(
                    "[profile M=1] total={:.2}ms | engram_wait={:.2} engram_gpu={:.2} hc={:.2} qkv={:.2} idx={:.2} csa2={:.2} attn_o={:.2} moe={:.2} head={:.2}",
                    p.total_gpu_ms, p.engram_wait_ms, p.engram_ms, p.hc_ms, p.attn_qkv_ms, p.indexer_ms, p.csa2_ms, p.attn_o_ms, p.moe_routed_ms, p.head_ms
                );
            }
            eprintln!(
                "[bench] Cold Prefill ({} tok, ced={}): {:.1}ms ({:.1} tok/s)",
                s_st.prompt_tokens, !cli.no_ced, s_st.prefill_ms, s_st.prefill_tok_s()
            );
            eprintln!(
                "[bench] Serial M=1 Decode ({} tok): {:.1}ms ({:.1} tok/s | {:.2} ms/tok)",
                s_st.generated_tokens, s_st.decode_ms, s_st.decode_tok_s(),
                s_st.decode_ms / s_st.generated_tokens.max(1) as f64
            );

            // Warm prefix cache test (same prompt + new user tokens)
            let mut warm_ids = prompt_ids.clone();
            let extra = encode_chat_prompt(&tok, "Summarize the main points in one concise sentence.", false).expect("encode");
            warm_ids.extend_from_slice(&extra[..extra.len().min(12)]);
            let warm_p = GenParams {
                max_tokens: 1,
                temperature: 0.0,
                use_dspark: false,
                use_prefix_cache: true,
                ced_prefill: false,
                ..Default::default()
            };
            let (_w_ids, w_st) = run_generation(&mut engine, &warm_ids, &warm_p, |_| true);
            eprintln!(
                "[bench] Warm Prefix Cache TTFT ({} cached + {} new tok): {:.1}ms",
                w_st.cached_tokens,
                w_st.prompt_tokens.saturating_sub(w_st.cached_tokens),
                w_st.prefill_ms
            );
            // 2K-Context DSpark Decode (tests 4-head shared-KV CSA2 + anchor-shared indexer reuse at real 2K context!)
            let long_prompt = format!("{text}\n\nWrite a detailed 3-paragraph explanation of how KV caching and speculative decoding interact on unified memory GPUs.");
            let long_ids = encode_chat_prompt(&tok, &long_prompt, false).expect("encode long");
            let long_dspark_p = GenParams {
                max_tokens: gen_tokens.min(128),
                temperature: 0.0,
                use_dspark: true,
                use_tree: true,
                use_ngram: true,
                use_prefix_cache: false,
                ced_prefill: !cli.no_ced,
                ..Default::default()
            };
            let (_ld_ids, ld_st) = run_generation(&mut engine, &long_ids, &long_dspark_p, |_| true);
            eprintln!(
                "[bench] 2K-Context DSpark Decode ({} ctx -> {} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | draft={:.1}ms verify={:.1}ms)",
                ld_st.prompt_tokens, ld_st.generated_tokens, ld_st.decode_ms, ld_st.decode_tok_s(),
                ld_st.avg_tokens_per_step(), ld_st.draft_gpu_ms, ld_st.verify_gpu_ms
            );

            // 2. Direct Code Generation (thinking=false) — Serial M=1 vs DSpark+Tree+Ngram!
            let code_prompt = "Write a complete, well-structured Rust implementation of an LRU cache with O(1) get and put operations using a doubly-linked list and HashMap, plus unit tests.";
            let code_ids = encode_chat_prompt(&tok, code_prompt, false).expect("encode code");

            let code_s = GenParams {
                max_tokens: 64,
                temperature: 0.0,
                use_dspark: false,
                use_tree: false,
                use_ngram: false,
                use_prefix_cache: false,
                ced_prefill: false,
                ..Default::default()
            };
            let (_cs_ids, cs_st) = run_generation(&mut engine, &code_ids, &code_s, |_| true);
            eprintln!(
                "[bench] Coding Serial M=1 ({} tok): {:.1}ms ({:.1} tok/s | {:.2} ms/tok)",
                cs_st.generated_tokens, cs_st.decode_ms, cs_st.decode_tok_s(),
                cs_st.decode_ms / cs_st.generated_tokens.max(1) as f64
            );

            let code_p = GenParams {
                max_tokens: gen_tokens,
                temperature: 0.0,
                use_dspark: true,
                use_tree: true,
                use_ngram: true,
                use_prefix_cache: false,
                ced_prefill: false,
                ..Default::default()
            };
            let (_c_ids, c_st) = run_generation(&mut engine, &code_ids, &code_p, |_| true);
            if cli.profile {
                let p = engine.last_profile();
                eprintln!(
                    "[profile verify] total={:.2}ms | engram_wait={:.2} engram_gpu={:.2} hc={:.2} qkv={:.2} idx={:.2} csa2={:.2} attn_o={:.2} moe={:.2} head={:.2}",
                    p.total_gpu_ms, p.engram_wait_ms, p.engram_ms, p.hc_ms, p.attn_qkv_ms, p.indexer_ms, p.csa2_ms, p.attn_o_ms, p.moe_routed_ms, p.head_ms
                );
            }
            eprintln!(
                "[bench] Direct Coding DSpark+Tree+Ngram ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | draft={:.1}ms verify={:.1}ms | tree_alt={} ngram={})",
                c_st.generated_tokens, c_st.decode_ms, c_st.decode_tok_s(),
                c_st.avg_tokens_per_step(), c_st.draft_gpu_ms, c_st.verify_gpu_ms,
                c_st.tree_alt_hits, c_st.ngram_hits
            );

            // 3. Reasoning + Code (thinking=true) — DSpark+Tree+Burst!
            let think_ids = encode_chat_prompt(&tok, code_prompt, true).expect("encode think");
            let (_t_ids, t_st) = run_generation(&mut engine, &think_ids, &code_p, |_| true);
            eprintln!(
                "[bench] Reasoning DSpark+Tree+Burst ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | draft={:.1}ms verify={:.1}ms | tree_alt={} ngram={} burst={})",
                t_st.generated_tokens, t_st.decode_ms, t_st.decode_tok_s(),
                t_st.avg_tokens_per_step(), t_st.draft_gpu_ms, t_st.verify_gpu_ms,
                t_st.tree_alt_hits, t_st.ngram_hits, t_st.burst_accepted
            );

            // 4. Stochastic T=1.0, top_p=1.0 Coupled Gumbel-Max + T=0.6, top_p=0.95 NEON Leviathan DSpark!
            let stoch_p = GenParams {
                max_tokens: gen_tokens,
                temperature: 1.0,
                top_p: 1.0,
                seed: 42,
                use_dspark: true,
                use_tree: true,
                use_ngram: true,
                burst_edit: !cli.no_burst_edit,
                use_prefix_cache: false,
                ced_prefill: false,
                ..Default::default()
            };
            let (_st_ids, st_st) = run_generation(&mut engine, &code_ids, &stoch_p, |_| true);
            eprintln!(
                "[bench] Stochastic T=1.0 Gumbel-Max DSpark ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | draft={:.1}ms verify={:.1}ms | tree_alt={})",
                st_st.generated_tokens, st_st.decode_ms, st_st.decode_tok_s(),
                st_st.avg_tokens_per_step(), st_st.draft_gpu_ms, st_st.verify_gpu_ms, st_st.tree_alt_hits
            );

            let levi_p = GenParams {
                temperature: 0.6,
                top_p: 0.95,
                ..stoch_p.clone()
            };
            let (_lv_ids, lv_st) = run_generation(&mut engine, &code_ids, &levi_p, |_| true);
            eprintln!(
                "[bench] Stochastic T=0.6 top_p=0.95 Leviathan DSpark ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | draft={:.1}ms verify={:.1}ms)",
                lv_st.generated_tokens, lv_st.decode_ms, lv_st.decode_tok_s(),
                lv_st.avg_tokens_per_step(), lv_st.draft_gpu_ms, lv_st.verify_gpu_ms
            );

            // 5. Multi-Hunk Rust File Edit (Wide M<=128 BurstEdit benchmark, T=0.0 and T=1.0!)
            let sample_rs = if cli.profile { String::new() } else { std::fs::read_to_string("src/engram.rs").unwrap_or_default() };
            if !sample_rs.is_empty() {
                let edit_prompt = format!(
                    "Return the complete Rust file below verbatim, changing ONLY the constant `EXPECTED_COMP_VOCAB` comment to say `// Verified 1214 table`. Output only the full Rust code:\n\n```rust\n{}\n```",
                    sample_rs
                );
                let edit_ids = encode_chat_prompt(&tok, &edit_prompt, false).expect("encode edit");
                let edit_p0 = GenParams {
                    max_tokens: 1024,
                    temperature: 0.0,
                    use_dspark: true,
                    use_tree: true,
                    use_ngram: true,
                    burst_edit: !cli.no_burst_edit,
                    use_prefix_cache: false,
                    ced_prefill: !cli.no_ced,
                    ..Default::default()
                };
                let (_e0_ids, e0_st) = run_generation(&mut engine, &edit_ids, &edit_p0, |_| true);
                eprintln!(
                    "[bench] File Edit BurstEdit T=0.0 ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | burst_steps={} burst_acc={}/{})",
                    e0_st.generated_tokens, e0_st.decode_ms, e0_st.decode_tok_s(),
                    e0_st.avg_tokens_per_step(), e0_st.burst_steps, e0_st.burst_accepted, e0_st.burst_drafted
                );
                let edit_p1 = GenParams { temperature: 1.0, top_p: 1.0, ..edit_p0 };
                let (_e1_ids, e1_st) = run_generation(&mut engine, &edit_ids, &edit_p1, |_| true);
                eprintln!(
                    "[bench] File Edit BurstEdit T=1.0 ({} tok): {:.1}ms ({:.1} tok/s | {:.2} tok/step | burst_steps={} burst_acc={}/{})",
                    e1_st.generated_tokens, e1_st.decode_ms, e1_st.decode_tok_s(),
                    e1_st.avg_tokens_per_step(), e1_st.burst_steps, e1_st.burst_accepted, e1_st.burst_drafted
                );
            }
        }
    }
}
