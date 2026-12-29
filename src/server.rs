//! Axum HTTP Server integrating official DeepSeek-V4.1 `deepseek-recipe`
//! for OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{
    ConversationRequest, ConversionError, ConversionOptions, ModelVersion, ProtocolRequest,
};
use deepseek_recipe::response::{Accumulate, ProtocolResponse};
use deepseek_recipe::stream::{
    ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor,
};
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer};
use futures::StreamExt;
use serde::Serialize;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::burst::{json_escape_shadow, prefix_lines_shadow};
use crate::dsml_drafter::DsmlTrieDrafter;
use crate::ffi::DsxEngine;
use crate::generate::{EOS_TOKEN_ID, GenParams, run_generation_with_ready};
use crate::loop_guard::{THINK_END_TOKEN_ID, THINK_START_TOKEN_ID, ToolLoopState};
use crate::vision::{
    EncodedImageSpan, IMAGE_TOKEN_ID, decode_image_source, expand_prompt_images,
};

#[derive(Debug, Clone, Default)]
pub struct LiveTelemetry {
    pub state: String,
    pub instant_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub last_decode_tok_per_sec: f64,
    pub prefill_tok_per_sec: f64,
    pub last_prefill_tok_per_sec: f64,
    pub last_avg_tok_per_step: f64,
    pub decoded_tokens: u64,
    pub total_tokens_served: u64,
    pub total_requests: u64,
    pub last_cached_tokens: u32,
}

pub struct ServerState {
    pub engine: Mutex<DsxEngine>,
    pub tokenizer: Arc<Tokenizer>,
    pub encoding: DeepseekV41Encoding,
    pub model_name: String,
    pub ctx_limit: u32,
    pub has_vision: bool,
    pub has_unbound: bool,
    pub unbound_scale: f32,
    pub unbound_alias: Option<String>,
    pub default_loop_guard: bool,
    pub default_dspark: bool,
    pub default_ced: bool,
    pub default_burst_edit: bool,
    pub webui_dir: Option<PathBuf>,
    pub telemetry: Arc<Mutex<LiveTelemetry>>,
    pub vision_cache: Mutex<VecDeque<(u64, Vec<u16>)>>,
}

fn conversion_options(model_name: &str, unbound_alias: Option<&str>) -> ConversionOptions {
    let mut opts = ConversionOptions::default()
        .with_model_alias("deepseek-flash", ModelVersion::DeepseekV41Flash)
        .with_model_alias("DeepSeek-V4.1-Flash", ModelVersion::DeepseekV41Flash)
        .with_model_alias("DeepSeek-V4.1-Flash-1214", ModelVersion::DeepseekV41Flash)
        .with_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored", ModelVersion::DeepseekV41Flash)
        .with_model_alias("DeepSeek-V4.1-Flash-Uncensored", ModelVersion::DeepseekV41Flash)
        .with_model_alias("deepseek-v4.1-flash-unbound", ModelVersion::DeepseekV41Flash)
        .with_model_alias(model_name, ModelVersion::DeepseekV41Flash);
    if let Some(ua) = unbound_alias {
        opts = opts.with_model_alias(ua, ModelVersion::DeepseekV41Flash);
    }
    opts
}

fn gen_request_id() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("dsx-{ts:x}")
}

fn error_response(err: ConversionError) -> Response {
    let status = StatusCode::from_u16(err.status_code()).unwrap_or(StatusCode::BAD_REQUEST);
    let body = err.into_error_response();
    (status, Json(body)).into_response()
}

pub async fn serve(state: Arc<ServerState>, host: &str, port: u16) -> Result<(), String> {
    let app = Router::new()
        .route("/health", get(handle_health))
        .route("/props", get(crate::webui::props))
        .route("/slots", get(handle_slots))
        .route("/models/load", post(crate::webui::models_load))
        .route("/models/unload", post(crate::webui::models_unload))
        .route("/models/sse", get(crate::webui::models_sse))
        .route("/tools", get(crate::webui::no_tools).post(crate::webui::no_tools))
        .route("/v1/tools", get(crate::webui::no_tools))
        .route("/v1/streams", get(crate::webui::no_streams))
        .route("/v1/streams/lookup", post(crate::webui::no_streams))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/responses", post(handle_responses))
        .route("/v1/messages", post(handle_messages))
        .fallback(get(crate::webui::asset))
        .layer(axum::extract::DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    eprintln!("[server] dsx-metal listening on http://{addr}");
    eprintln!("[server] WebUI: http://{addr}/ | API: /v1/chat/completions, /v1/responses, /v1/messages, /v1/models, /props, /slots, /health");
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("Server error: {e}"))
}

async fn handle_health(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "engine": "dsx-metal",
        "model": state.model_name,
        "vision": state.has_vision,
        "unbound": state.has_unbound,
        "unbound_alias": state.unbound_alias,
        "loop_guard": state.default_loop_guard,
        "backend": "Apple M5 Ultra Metal 4.1 NAX"
    }))
}

async fn handle_slots(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    let t = state.telemetry.lock().unwrap().clone();
    let is_processing = !t.state.is_empty() && t.state != "idle";
    Json(json!([{
        "id": 0,
        "n_ctx": state.ctx_limit,
        "is_processing": is_processing,
        "model": state.model_name,
        "live": {
            "state": if t.state.is_empty() { "idle" } else { t.state.as_str() },
            "instant_tok_per_sec": t.instant_tok_per_sec,
            "decode_tok_per_sec": t.decode_tok_per_sec,
            "last_decode_tok_per_sec": t.last_decode_tok_per_sec,
            "prefill_tok_per_sec": t.prefill_tok_per_sec,
            "last_prefill_tok_per_sec": t.last_prefill_tok_per_sec,
            "last_avg_tok_per_step": t.last_avg_tok_per_step,
            "decoded_tokens": t.decoded_tokens,
            "total_tokens_served": t.total_tokens_served,
            "total_requests": t.total_requests,
            "last_cached_tokens": t.last_cached_tokens,
        }
    }]))
}

async fn handle_models(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut data = vec![json!({
        "id": state.model_name,
        "object": "model",
        "created": created,
        "owned_by": "dsx-metal",
        "status": { "value": "loaded" },
        "capabilities": {
            "vision": state.has_vision,
            "unbound": state.has_unbound && state.unbound_alias.is_none()
        }
    })];
    if state.has_unbound {
        if let Some(ref ua) = state.unbound_alias {
            data.push(json!({
                "id": ua,
                "object": "model",
                "created": created,
                "owned_by": "dsx-metal",
                "status": { "value": "loaded" },
                "capabilities": {
                    "vision": state.has_vision,
                    "unbound": true
                }
            }));
        }
    } else if state.model_name != "DeepSeek-V4.1-Flash" {
        data.push(json!({
            "id": "DeepSeek-V4.1-Flash",
            "object": "model",
            "created": created,
            "owned_by": "dsx-metal",
            "status": { "value": "loaded" }
        }));
    }
    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn handle_chat_completions(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    dispatch_protocol::<ChatCompletionRequest>(state, &headers, &body, true).await
}

async fn handle_responses(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    dispatch_protocol::<ResponsesRequest>(state, &headers, &body, false).await
}

async fn handle_messages(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    dispatch_protocol::<MessagesRequest>(state, &headers, &body, false).await
}

fn parse_bool_flag(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn parse_json_unbound(v: &serde_json::Value) -> Option<(bool, Option<f32>)> {
    if let Some(b) = v.as_bool() {
        return Some((b, None));
    }
    if let Some(f) = v.as_f64() {
        let a = (f as f32).clamp(0.0, 2.5);
        return Some((a > 0.0, Some(a)));
    }
    if let Some(s) = v.as_str() {
        if let Some(b) = parse_bool_flag(s) {
            return Some((b, None));
        }
        if let Ok(f) = s.trim().parse::<f32>() {
            let a = f.clamp(0.0, 2.5);
            return Some((a > 0.0, Some(a)));
        }
    }
    None
}

async fn dispatch_protocol<T>(
    state: Arc<ServerState>,
    headers: &HeaderMap,
    body: &[u8],
    emit_llama_timings: bool,
) -> Response
where
    T: ProtocolRequest + serde::de::DeserializeOwned,
    T::Response: Serialize,
    <<T::Response as ProtocolResponse>::ChunkGenerator as ChunkGenerator>::Chunk: Serialize + Send,
{
    let mut body_val: Option<serde_json::Value> = serde_json::from_slice(body).ok();
    let caller_temp: Option<f32> = body_val
        .as_ref()
        .and_then(|v| v.get("temperature").and_then(|t| t.as_f64()))
        .map(|t| t as f32);
    let caller_top_p: Option<f32> = body_val
        .as_ref()
        .and_then(|v| v.get("top_p").and_then(|t| t.as_f64()))
        .map(|t| t as f32);
    let caller_min_p: f32 = body_val
        .as_ref()
        .and_then(|v| v.get("min_p").and_then(|t| t.as_f64()))
        .map(|t| t as f32)
        .unwrap_or(0.0);
    let prediction_text: Option<String> = body_val.as_ref().and_then(|v| {
        let p = v.get("prediction")?;
        if let Some(s) = p.as_str() {
            return Some(s.to_string());
        }
        if let Some(c) = p.get("content") {
            if let Some(s) = c.as_str() {
                return Some(s.to_string());
            }
            if let Some(arr) = c.as_array() {
                let mut out = String::new();
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                        out.push_str(t);
                    }
                }
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
        None
    });
    // Extract raw text from recent large user/tool messages for lazy JSON-escaped & unified-diff shadow views
    let shadow_source_text: String = if state.default_burst_edit {
        let mut buf = String::new();
        if let Some(msgs) = body_val.as_ref().and_then(|v| v.get("messages").and_then(|m| m.as_array())) {
            for m in msgs.iter().rev().take(6) {
                let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                if role != "user" && role != "tool" {
                    continue;
                }
                if let Some(s) = m.get("content").and_then(|c| c.as_str()) {
                    if s.len() >= 256 && buf.len() < 48_000 {
                        buf.push_str(s);
                        buf.push('\n');
                    }
                } else if let Some(arr) = m.get("content").and_then(|c| c.as_array()) {
                    for part in arr {
                        if let Some(s) = part.get("text").and_then(|t| t.as_str()) {
                            if s.len() >= 256 && buf.len() < 48_000 {
                                buf.push_str(s);
                                buf.push('\n');
                            }
                        }
                    }
                }
            }
        }
        buf
    } else {
        String::new()
    };
    // Extract per-request Runtime Unbound Switch, LoopGuard, DSML tools trie, and ToolLoopState
    let req_model_raw = body_val
        .as_ref()
        .and_then(|v| v.get("model").and_then(|m| m.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let model_requests_unbound = req_model_raw.as_deref().is_some_and(|m| {
        state
            .unbound_alias
            .as_deref()
            .is_some_and(|ua| m.eq_ignore_ascii_case(ua))
            || m.to_ascii_lowercase().contains("uncensored")
            || m.to_ascii_lowercase().contains("unbound")
    });
    let header_unbound: Option<(bool, Option<f32>)> = headers
        .get("x-dsx-unbound")
        .or_else(|| headers.get("x-nefon-unbound"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            if let Some(b) = parse_bool_flag(s) {
                Some((b, None))
            } else if let Ok(f) = s.trim().parse::<f32>() {
                let a = f.clamp(0.0, 2.5);
                Some((a > 0.0, Some(a)))
            } else {
                None
            }
        });
    let body_unbound = body_val
        .as_ref()
        .and_then(|v| {
            v.get("unbound_alpha")
                .or_else(|| v.get("unbound"))
                .or_else(|| v.get("uncensored"))
        })
        .and_then(parse_json_unbound);
    let default_unbound_on = state.has_unbound && state.unbound_alias.is_none();
    let (want_unbound, custom_alpha) = if !state.has_unbound {
        (false, None)
    } else if let Some((b, a)) = header_unbound {
        (b, a)
    } else if let Some((b, a)) = body_unbound {
        (b, a)
    } else if model_requests_unbound {
        (true, None)
    } else {
        (default_unbound_on, None)
    };
    let unbound_alpha: f32 = if want_unbound {
        custom_alpha.unwrap_or(state.unbound_scale)
    } else {
        0.0
    };
    let response_model = if want_unbound {
        if let Some(ref ua) = state.unbound_alias {
            if model_requests_unbound {
                ua.clone()
            } else {
                state.model_name.clone()
            }
        } else {
            state.model_name.clone()
        }
    } else {
        state.model_name.clone()
    };

    let caller_loop_guard: bool = body_val
        .as_ref()
        .and_then(|v| v.get("loop_guard").and_then(|b| b.as_bool()))
        .unwrap_or(state.default_loop_guard);

    let dsml_drafter: Option<DsmlTrieDrafter> = body_val
        .as_ref()
        .and_then(|v| v.get("tools").and_then(|t| t.as_array()))
        .filter(|arr| !arr.is_empty())
        .and_then(|tools| {
            let tok = Arc::clone(&state.tokenizer);
            let d = DsmlTrieDrafter::compile(tools, move |s| {
                tok.encode(s, false)
                    .map(|e| e.get_ids().iter().map(|&x| x as i32).collect())
                    .unwrap_or_default()
            });
            d.enabled().then_some(d)
        });

    if let Some(msgs) = body_val
        .as_ref()
        .and_then(|v| v.get("messages").and_then(|m| m.as_array()))
    {
        let tls = ToolLoopState::analyze_messages(msgs);
        if !tls.blocked_sigs.is_empty() {
            eprintln!(
                "[loop_guard] detected {} repeated trailing read-only tool signature(s) across {} calls",
                tls.blocked_sigs.len(),
                tls.trailing_readonly_calls
            );
        }
    }

    if let Some(obj) = body_val.as_mut().and_then(|v| v.as_object_mut()) {
        // Strip dsx-metal extension fields before strict protocol deserialization
        obj.remove("unbound_alpha");
        obj.remove("unbound");
        obj.remove("uncensored");
        obj.remove("loop_guard");
        // llama.cpp WebUI (single-model mode) omits `model` on /v1/chat/completions
        let model_missing = match obj.get("model") {
            None | Some(serde_json::Value::Null) => true,
            Some(serde_json::Value::String(s)) => s.trim().is_empty(),
            _ => false,
        };
        if model_missing || model_requests_unbound {
            obj.insert("model".into(), serde_json::json!(state.model_name));
        }
        if emit_llama_timings {
            // llama.cpp WebUI sends max_tokens: -1 / seed: -1 for "unlimited / random"
            if obj.get("max_tokens").and_then(|v| v.as_i64()).is_some_and(|n| n <= 0) {
                obj.remove("max_tokens");
            }
            if !obj.contains_key("max_tokens") {
                if let Some(n) = obj.get("n_predict").and_then(|v| v.as_i64()).filter(|&n| n > 0) {
                    obj.insert("max_tokens".into(), serde_json::json!(n));
                }
            }
            if obj.get("seed").and_then(|v| v.as_i64()).is_some_and(|n| n < 0) {
                obj.remove("seed");
            }
            if obj.get("stop").and_then(|v| v.as_array()).is_some_and(|a| a.is_empty()) {
                obj.remove("stop");
            }
            if obj.get("reasoning_effort").and_then(|v| v.as_str()) == Some("off") {
                obj.insert("reasoning_effort".into(), serde_json::json!("none"));
            }
            if !obj.contains_key("thinking") {
                if let Some(et) = obj
                    .get("chat_template_kwargs")
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(|b| b.as_bool())
                {
                    obj.insert(
                        "thinking".into(),
                        serde_json::json!({ "type": if et { "enabled" } else { "disabled" } }),
                    );
                }
            }
        }
    }
    let raw_req: T = match body_val {
        Some(v) => match serde_json::from_value(v) {
            Ok(r) => r,
            Err(e) => return error_response(ConversionError::bad_request(format!("Invalid JSON: {e}"))),
        },
        None => match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(e) => return error_response(ConversionError::bad_request(format!("Invalid JSON: {e}"))),
        },
    };
    let req: ConversationRequest =
        match raw_req.convert(conversion_options(&state.model_name, state.unbound_alias.as_deref())) {
            Ok(r) => r,
            Err(e) => return error_response(e),
        };

    let rendered = state.encoding.render_conversation(&req.conversation);
    if !rendered.image_sources.is_empty() && !state.has_vision {
        return error_response(ConversionError::bad_request(
            "Model checkpoint does not include vision tower weights".to_string(),
        ));
    }

    let (raw_prompt_ids, raw_images) = if rendered.image_sources.is_empty() {
        let prompt_u32 = match state.encoding.encode(&req.conversation) {
            Ok(ids) => ids,
            Err(e) => return error_response(ConversionError::internal(format!("Prompt encode failed: {e}"))),
        };
        (prompt_u32.iter().map(|&x| x as i32).collect::<Vec<_>>(), Vec::new())
    } else {
        // Template writes `<｜image｜>`, while the V4.1-1214 tokenizer spells ID 129264 as `<｜deepseek_image｜>`.
        let prompt = match state.tokenizer.id_to_token(IMAGE_TOKEN_ID as u32) {
            Some(tok_str) => rendered.prompt.replace("<｜image｜>", &tok_str),
            None => rendered.prompt.clone(),
        };
        let enc = match state.tokenizer.encode(prompt.as_str(), false) {
            Ok(e) => e,
            Err(e) => return error_response(ConversionError::internal(format!("Tokenizer encode failed: {e}"))),
        };
        let imgs = match rendered
            .image_sources
            .iter()
            .map(decode_image_source)
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(v) => v,
            Err(e) => return error_response(ConversionError::bad_request(format!("Image decode failed: {e}"))),
        };
        (enc.get_ids().iter().map(|&x| x as i32).collect::<Vec<_>>(), imgs)
    };
    let (prompt_ids, cache_keys, img_inputs) = match expand_prompt_images(&raw_prompt_ids, &raw_images) {
        Ok(res) => res,
        Err(e) => return error_response(ConversionError::bad_request(format!("Image preprocess failed: {e}"))),
    };
    let max_tokens = match req.resolve_max_tokens(prompt_ids.len() as u32, state.ctx_limit) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    // Respect explicit caller temperature & top_p (default T=1.0, top_p=1.0 -> full GPU Coupled Gumbel-Max DSpark!)
    let temperature = caller_temp.unwrap_or(1.0);
    let top_p = caller_top_p.unwrap_or_else(|| {
        if temperature > 1e-4 {
            1.0
        } else {
            req.inference_options.top_p.unwrap_or(1.0)
        }
    });
    let seed = req.inference_options.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
            ^ 0x517c_c1b7
    });
    let stream_mode = req.stream;

    let mut prediction = Vec::new();
    let mut prediction_esc = Vec::new();
    if let Some(ref ptxt) = prediction_text {
        if let Ok(enc) = state.tokenizer.encode(ptxt.as_str(), false) {
            prediction = enc.get_ids().iter().map(|&x| x as i32).collect();
        }
        let esc = json_escape_shadow(ptxt);
        if let Ok(enc) = state.tokenizer.encode(esc.as_str(), false) {
            prediction_esc = enc.get_ids().iter().map(|&x| x as i32).collect();
        }
    }
    let mut shadow_views: Vec<Vec<i32>> = Vec::new();
    if state.default_burst_edit && !shadow_source_text.is_empty() {
        let esc = json_escape_shadow(&shadow_source_text);
        if let Ok(e) = state.tokenizer.encode(esc.as_str(), false) {
            let ids: Vec<i32> = e.get_ids().iter().map(|&x| x as i32).collect();
            if ids.len() >= 16 {
                shadow_views.push(ids);
            }
        }
        let plus = prefix_lines_shadow(&shadow_source_text, '+');
        if let Ok(e) = state.tokenizer.encode(plus.as_str(), false) {
            let ids: Vec<i32> = e.get_ids().iter().map(|&x| x as i32).collect();
            if ids.len() >= 16 {
                shadow_views.push(ids);
            }
        }
    }

    let req_id = gen_request_id();
    let model = response_model;
    let generator = T::chunk_generator(&req, req_id.clone(), model.clone());
    let processor = StreamProcessor::new(generator, req.parsing_options);

    // Detect if the prompt template ended inside an open `<think>` block (no closing `</think>` after it).
    let started_in_thinking = {
        let tail_start = prompt_ids.len().saturating_sub(8);
        let mut in_think = false;
        for &tid in &prompt_ids[tail_start..] {
            if tid == THINK_START_TOKEN_ID {
                in_think = true;
            } else if tid == THINK_END_TOKEN_ID {
                in_think = false;
            }
        }
        in_think
    };

    let (tx, rx) = mpsc::unbounded_channel::<InferenceChunk>();
    let state_bg = Arc::clone(&state);
    let gen_params = GenParams {
        max_tokens,
        temperature,
        top_p,
        min_p: caller_min_p,
        seed,
        use_dspark: state.default_dspark,
        use_tree: state.default_dspark,
        use_ngram: true,
        burst_edit: state.default_burst_edit,
        use_prefix_cache: true,
        ced_prefill: state.default_ced,
        prediction,
        prediction_esc,
        shadow_views,
        cache_keys,
        unbound_alpha,
        dsml_drafter,
        loop_guard: caller_loop_guard,
        started_in_thinking,
        ..Default::default()
    };

    let req_id_bg = req_id.clone();
    let prompt_len_total = prompt_ids.len();
    let timings_slot: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
    let timings_bg = Arc::clone(&timings_slot);

    // Spawn blocking GPU inference task streaming token pieces over channel
    tokio::task::spawn_blocking(move || {
        let mut eng = state_bg.engine.lock().unwrap();
        let mut gen_params = gen_params;
        if !img_inputs.is_empty() {
            let mut spans: Vec<EncodedImageSpan> = Vec::with_capacity(img_inputs.len());
            for im in &img_inputs {
                let cached = {
                    let vc = state_bg.vision_cache.lock().unwrap();
                    vc.iter().find(|(h, _)| *h == im.hash).map(|(_, e)| e.clone())
                };
                let embeds_bf16 = if let Some(emb) = cached {
                    emb
                } else {
                    match eng.encode_image(
                        &im.patches_bf16,
                        im.n_vit_h,
                        im.n_vit_w,
                        im.n_llm_h,
                        im.n_llm_w,
                        &im.types,
                    ) {
                        Ok((emb, ms)) => {
                            eprintln!(
                                "[req {}] vision encoded {}x{} -> {} tok in {:.1}ms",
                                req_id_bg, im.n_vit_w * 14, im.n_vit_h * 14, im.len(), ms
                            );
                            let mut vc = state_bg.vision_cache.lock().unwrap();
                            if vc.len() >= 16 {
                                vc.pop_front();
                            }
                            vc.push_back((im.hash, emb.clone()));
                            emb
                        }
                        Err(e) => {
                            eprintln!("[req {}] vision encode failed: {e}", req_id_bg);
                            let _ = tx.send(InferenceChunk::Finish {
                                finish_reason: InferenceFinishReason::Stop,
                            });
                            return;
                        }
                    }
                };
                spans.push(EncodedImageSpan {
                    start: im.start,
                    len: im.len(),
                    embeds_bf16,
                });
            }
            gen_params.images = spans;
        }
        let t_prefill_start = Instant::now();
        {
            let mut tel = state_bg.telemetry.lock().unwrap();
            tel.state = "prefill".into();
            tel.decoded_tokens = 0;
            tel.instant_tok_per_sec = 0.0;
            tel.decode_tok_per_sec = 0.0;
            tel.prefill_tok_per_sec = 0.0;
            tel.last_cached_tokens = 0;
            tel.total_requests += 1;
        }
        let mut t_decode_start: Option<Instant> = None;
        let mut recent_toks: VecDeque<Instant> = VecDeque::with_capacity(128);
        let mut prev_text_len = 0usize;
        let mut emitted_ids: Vec<u32> = Vec::with_capacity(gen_params.max_tokens as usize);

        let (out_ids, stats) = run_generation_with_ready(
            &mut eng,
            &prompt_ids,
            &gen_params,
            Some(state_bg.tokenizer.as_ref()),
            |cached| {
                {
                    let mut tel = state_bg.telemetry.lock().unwrap();
                    tel.last_cached_tokens = cached;
                }
                let _ = tx.send(InferenceChunk::Ready {
                    system_fingerprint: Some("dsx-metal-m5-ultra".into()),
                    prompt_usage: PromptUsage {
                        prompt_tokens: prompt_len_total,
                        prompt_cache_hit_tokens: cached as usize,
                    },
                });
            },
            |tok| {
                let now = Instant::now();
                let dec_t0 = match t_decode_start {
                    Some(t0) => t0,
                    None => {
                        let pf_s = t_prefill_start.elapsed().as_secs_f64().max(1e-4);
                        let mut tel = state_bg.telemetry.lock().unwrap();
                        let computed = prompt_len_total.saturating_sub(tel.last_cached_tokens as usize);
                        let pf_tps = (computed as f64) / pf_s;
                        tel.state = "decode".into();
                        tel.prefill_tok_per_sec = pf_tps;
                        tel.last_prefill_tok_per_sec = pf_tps;
                        t_decode_start = Some(now);
                        now
                    }
                };
                recent_toks.push_back(now);
                while let Some(&front) = recent_toks.front() {
                    if now.duration_since(front).as_secs_f64() > 0.40 && recent_toks.len() > 2 {
                        recent_toks.pop_front();
                    } else {
                        break;
                    }
                }
                {
                    let mut tel = state_bg.telemetry.lock().unwrap();
                    tel.decoded_tokens += 1;
                    let dec_el = now.duration_since(dec_t0).as_secs_f64();
                    if dec_el > 0.02 {
                        tel.decode_tok_per_sec = (tel.decoded_tokens as f64) / dec_el;
                    }
                    if recent_toks.len() >= 2 {
                        let win = now.duration_since(*recent_toks.front().unwrap()).as_secs_f64();
                        if win > 0.02 {
                            tel.instant_tok_per_sec = ((recent_toks.len() - 1) as f64) / win;
                        }
                    }
                }
                if tok == EOS_TOKEN_ID {
                    return false;
                }
                emitted_ids.push(tok as u32);
                if let Ok(full) = state_bg.tokenizer.decode(&emitted_ids, false) {
                    if full.len() > prev_text_len && full.is_char_boundary(prev_text_len) {
                        let delta = &full[prev_text_len..];
                        if !delta.contains('\u{FFFD}') {
                            prev_text_len = full.len();
                            if tx
                                .send(InferenceChunk::Text {
                                    content: delta.to_string(),
                                    token_count: 1,
                                })
                                .is_err()
                            {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        );

        {
            let mut tel = state_bg.telemetry.lock().unwrap();
            tel.state = "idle".into();
            tel.instant_tok_per_sec = 0.0;
            if stats.decode_tok_s() > 0.0 {
                tel.last_decode_tok_per_sec = stats.decode_tok_s();
                tel.decode_tok_per_sec = stats.decode_tok_s();
            }
            if stats.prefill_tok_s() > 0.0 {
                tel.last_prefill_tok_per_sec = stats.prefill_tok_s();
            }
            tel.last_avg_tok_per_step = stats.avg_tokens_per_step();
            tel.last_cached_tokens = stats.cached_tokens;
            tel.total_tokens_served += stats.generated_tokens as u64;
            tel.decoded_tokens = 0;
        }

        // Flush any trailing partial bytes
        if let Ok(full) = state_bg.tokenizer.decode(&emitted_ids, false) {
            if full.len() > prev_text_len && full.is_char_boundary(prev_text_len) {
                let _ = tx.send(InferenceChunk::Text {
                    content: full[prev_text_len..].to_string(),
                    token_count: 0,
                });
            }
        }

        let hit_eos = out_ids.last() == Some(&EOS_TOKEN_ID) || stats.tail_loop_broken;
        let finish_reason = if hit_eos {
            InferenceFinishReason::Stop
        } else {
            InferenceFinishReason::Length
        };
        {
            let computed = stats.prompt_tokens.saturating_sub(stats.cached_tokens as u32);
            let prompt_per_tok = if computed > 0 { stats.prefill_ms / computed as f64 } else { 0.0 };
            let pred_per_tok = if stats.generated_tokens > 0 {
                stats.decode_ms / stats.generated_tokens as f64
            } else {
                0.0
            };
            *timings_bg.lock().unwrap() = Some(json!({
                "cache_n": stats.cached_tokens,
                "prompt_n": computed,
                "prompt_ms": stats.prefill_ms,
                "prompt_per_token_ms": prompt_per_tok,
                "prompt_per_second": stats.prefill_tok_s(),
                "predicted_n": stats.generated_tokens,
                "predicted_ms": stats.decode_ms,
                "predicted_per_token_ms": pred_per_tok,
                "predicted_per_second": stats.decode_tok_s(),
            }));
        }
        let _ = tx.send(InferenceChunk::Finish { finish_reason });
        eprintln!(
            "[req {}] prompt={} (cached={}) {:.1}ms ({:.0} t/s) | gen={} {:.1}ms ({:.1} t/s, {:.2} tok/step, tree_alt={}, ngram={}, dsml_trie={}, unbound={:.2}{}{})",
            req_id_bg,
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s(),
            stats.generated_tokens,
            stats.decode_ms,
            stats.decode_tok_s(),
            stats.avg_tokens_per_step(),
            stats.tree_alt_hits,
            stats.ngram_hits,
            stats.dsml_trie_hits,
            gen_params.unbound_alpha,
            if stats.think_loop_broken { ", think_loop_broken=1" } else { "" },
            if stats.tail_loop_broken { ", tail_loop_broken=1" } else { "" },
        );
    });

    let inf_stream = UnboundedReceiverStream::new(rx);

    if stream_mode {
        let events = processor.into_protocol_stream(inf_stream).map(|chunk| {
            let chunk = chunk.map_err(|e| std::io::Error::other(e.to_string()))?;
            let data = serde_json::to_string(&chunk)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let frame = match <T::Response as ProtocolResponse>::sse_event_name(&chunk) {
                Some(ev) => format!("event: {ev}\ndata: {data}\n\n"),
                None => format!("data: {data}\n\n"),
            };
            Ok::<_, std::io::Error>(frame)
        });
        let tid = req_id.clone();
        let tmodel = model.clone();
        let timings_stream = futures::stream::iter([()]).filter_map(move |_| {
            let out = if emit_llama_timings {
                timings_slot.lock().unwrap().take().map(|t| {
                    Ok::<_, std::io::Error>(format!(
                        "data: {}\n\n",
                        json!({
                            "id": tid,
                            "object": "chat.completion.chunk",
                            "model": tmodel,
                            "choices": [],
                            "timings": t,
                        })
                    ))
                })
            } else {
                None
            };
            futures::future::ready(out)
        });
        let done = <T::Response as ProtocolResponse>::sse_done_data()
            .map(|d| Ok::<_, std::io::Error>(format!("data: {d}\n\n")));
        let body_stream = events.chain(timings_stream).chain(futures::stream::iter(done));

        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        (StatusCode::OK, headers, axum::body::Body::from_stream(body_stream)).into_response()
    } else {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut response = T::Response::new(req_id, model, created, prompt_len_total, 0);
        let mut chunks = pin!(processor.into_protocol_stream(inf_stream));
        while let Some(chunk) = chunks.next().await {
            match chunk {
                Ok(c) => response.accumulate(c),
                Err(e) => return error_response(ConversionError::internal(e.to_string())),
            }
        }
        (StatusCode::OK, Json(response)).into_response()
    }
}

pub fn build_encoding(tokenizer: &Tokenizer) -> DeepseekV41Encoding {
    DeepseekV41Encoding::new().with_tokenizer(PromptTokenizer::new(tokenizer))
}
