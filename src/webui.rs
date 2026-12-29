//! Embedded llama.cpp WebUI (`webui/dist`, MIT) served at `/`, plus llama.cpp-compatible
//! `/props`, `/tools`, `/v1/tools`, and `/v1/streams` endpoints.
//! Optional `--webui-dir <DIR>` overrides the embedded bundle from disk.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;
use serde::Deserialize;
use serde_json::json;

use crate::server::ServerState;

#[derive(RustEmbed)]
#[folder = "webui/dist"]
struct EmbeddedAssets;

pub async fn asset(State(state): State<Arc<ServerState>>, uri: Uri) -> Response {
    let rel = uri.path().trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };

    if let Some(root) = state.webui_dir.as_deref() {
        return serve_from_disk(root, rel).await;
    }
    serve_embedded(rel)
}

fn serve_embedded(rel: &str) -> Response {
    let (file, name) = match EmbeddedAssets::get(rel) {
        Some(f) => (f, rel),
        None if !rel.contains('.') => match EmbeddedAssets::get("index.html") {
            Some(f) => (f, "index.html"),
            None => return StatusCode::NOT_FOUND.into_response(),
        },
        None => return StatusCode::NOT_FOUND.into_response(),
    };
    let mut res = file.data.into_owned().into_response();
    let h = res.headers_mut();
    if let Ok(v) = HeaderValue::from_str(file.metadata.mimetype()) {
        h.insert(header::CONTENT_TYPE, v);
    }
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

async fn serve_from_disk(root: &Path, rel: &str) -> Response {
    let Some(safe_path) = sanitize_join(root, rel) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let (target, name) = if safe_path.is_file() {
        (safe_path, rel)
    } else if !rel.contains('.') {
        let idx = root.join("index.html");
        if idx.is_file() {
            (idx, "index.html")
        } else {
            return StatusCode::NOT_FOUND.into_response();
        }
    } else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let Ok(bytes) = tokio::fs::read(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let mut res = bytes.into_response();
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime_for(name)));
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

fn sanitize_join(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut out = root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => out.push(p),
            Component::CurDir => {}
            _ => return None,
        }
    }
    Some(out)
}

fn mime_for(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "webmanifest" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct PropsQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// llama.cpp `/props` endpoint consumed by the WebUI for model name, context, and defaults.
/// Supports router mode automatically when `--unbound` exposes the zero-RAM Uncensored alias.
pub async fn props(
    State(state): State<Arc<ServerState>>,
    Query(q): Query<PropsQuery>,
) -> Response {
    let is_processing = {
        let t = state.telemetry.lock().unwrap();
        !t.state.is_empty() && t.state != "idle"
    };
    let req_model = q.model.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let is_router_root = state.has_unbound && state.unbound_alias.is_some() && req_model.is_none();
    let alias = match (req_model, state.unbound_alias.as_deref()) {
        (Some(m), Some(ua)) if m.eq_ignore_ascii_case(ua) || m.to_ascii_lowercase().contains("uncensored") || m.to_ascii_lowercase().contains("unbound") => ua,
        _ => state.model_name.as_str(),
    };
    axum::Json(json!({
        "default_generation_settings": {
            "id": 0,
            "id_task": -1,
            "n_ctx": state.ctx_limit,
            "speculative": state.default_dspark,
            "is_processing": is_processing,
            "params": {
                "n_predict": -1,
                "seed": -1,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "max_tokens": -1,
                "stream": true,
                "stop": [],
                "samplers": ["top_p", "min_p", "temperature"],
                "chat_format": "DeepSeek V4.1",
                "reasoning_format": "deepseek",
                "reasoning_in_content": false,
                "timings_per_token": false,
                "lora": []
            },
            "prompt": ""
        },
        "total_slots": 1,
        "model_path": alias,
        "model_alias": alias,
        "role": if is_router_root { "router" } else { "model" },
        "modalities": { "vision": state.has_vision, "audio": false, "video": false },
        "chat_template": "{% if enable_thinking %}{% endif %}",
        "bos_token": "<｜begin▁of▁sentence｜>",
        "eos_token": "<｜end▁of▁sentence｜>",
        "build_info": concat!("dsx-metal ", env!("CARGO_PKG_VERSION"), " (Apple M5 Ultra Metal 4.1 NAX)"),
        "ui_settings": {
            "showAdvancedSettings": true
        }
    }))
    .into_response()
}

pub async fn models_load() -> Response {
    axum::Json(json!({ "success": true })).into_response()
}

pub async fn models_unload() -> Response {
    (
        StatusCode::BAD_REQUEST,
        axum::Json(json!({ "error": { "message": "resident models remain loaded in dsx-metal" } })),
    )
        .into_response()
}

pub async fn models_sse() -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(8);
    tokio::spawn(async move {
        let _ = tx
            .send(Ok(axum::body::Bytes::from_static(b": dsx-router-ready\n\n")))
            .await;
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            if tx
                .send(Ok(axum::body::Bytes::from_static(b": keepalive\n\n")))
                .await
                .is_err()
            {
                break;
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut res = axum::body::Body::from_stream(stream).into_response();
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

pub async fn no_tools() -> Response {
    (
        StatusCode::FORBIDDEN,
        axum::Json(json!({
            "error": {
                "message": "server tools are not enabled",
                "type": "forbidden"
            }
        })),
    )
        .into_response()
}

pub async fn no_streams() -> Response {
    axum::Json(json!([])).into_response()
}
