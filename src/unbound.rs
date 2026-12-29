//! Pure-Rust safetensors loader for DeepSeek-V4.1 Runtime Unbound (Uncensored) Switch
//! (`002_unbound_svd_v1.safetensors`, MIT, rank-K Capability-Protected Nullspace SVD).
//!
//! Expected tensors per active layer `L`:
//!   - `unbound.layers.<L>.U`     : `[k, 5120]` (`F32` / `BF16` / `F16`, orthonormal rows)
//!   - `unbound.layers.<L>.scale` : `[1]` (`F32` / `BF16` / `F16`, optional, defaults to `1.0`)

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::ffi::DsxEngine;

const HIDDEN_SIZE: usize = 5120;
const MAX_RANK: usize = 8;

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn decode_f32_tensor(body: &[u8], info: &Value) -> Result<(Vec<usize>, Vec<f32>), String> {
    let dtype = info
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or("missing dtype")?;
    let shape: Vec<usize> = info
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or("missing shape")?
        .iter()
        .map(|d| d.as_u64().map(|x| x as usize).ok_or("invalid shape dim"))
        .collect::<Result<Vec<_>, _>>()?;
    let offs = info
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or("missing data_offsets")?;
    if offs.len() != 2 {
        return Err("invalid data_offsets".into());
    }
    let a = offs[0].as_u64().ok_or("bad offset start")? as usize;
    let b = offs[1].as_u64().ok_or("bad offset end")? as usize;
    if b > body.len() || a > b {
        return Err(format!("offset [{a}, {b}) out of bounds ({})", body.len()));
    }
    let slice = &body[a..b];
    let n_elem: usize = shape.iter().product();
    let vals = match dtype {
        "F32" => {
            if slice.len() != n_elem * 4 {
                return Err(format!("F32 size mismatch: {} vs {}", slice.len(), n_elem * 4));
            }
            slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "BF16" => {
            if slice.len() != n_elem * 2 {
                return Err(format!("BF16 size mismatch: {} vs {}", slice.len(), n_elem * 2));
            }
            slice
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        }
        "F16" => {
            if slice.len() != n_elem * 2 {
                return Err(format!("F16 size mismatch: {} vs {}", slice.len(), n_elem * 2));
            }
            slice
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        }
        other => return Err(format!("unsupported unbound dtype '{other}'")),
    };
    Ok((shape, vals))
}

/// Load a rank-K orthogonal Unbound SVD safetensors file into `eng`.
/// Returns `(n_layers_loaded, max_rank, total_bytes)`.
pub fn load_unbound_sidecar(eng: &mut DsxEngine, path: &Path) -> Result<(usize, u32, usize), String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.len() < 8 {
        return Err(format!("{}: truncated safetensors header", path.display()));
    }
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    if 8 + hlen > raw.len() {
        return Err(format!("{}: invalid header length {hlen}", path.display()));
    }
    let hdr: Value = serde_json::from_slice(&raw[8..8 + hlen])
        .map_err(|e| format!("{}: invalid safetensors JSON header: {e}", path.display()))?;
    let obj = hdr.as_object().ok_or("safetensors header is not a JSON object")?;
    let body = &raw[8 + hlen..];

    let mut loaded_layers = 0usize;
    let mut max_rank = 0u32;
    let mut total_bytes = 0usize;

    for layer_id in 0..40i32 {
        let u_key = format!("unbound.layers.{layer_id}.U");
        let Some(u_info) = obj.get(&u_key) else {
            continue;
        };
        let (shape, u_vals) = decode_f32_tensor(body, u_info)
            .map_err(|e| format!("{u_key}: {e}"))?;
        if shape.len() != 2 || shape[1] != HIDDEN_SIZE || shape[0] == 0 || shape[0] > MAX_RANK {
            return Err(format!(
                "{u_key}: expected [1..={MAX_RANK}, {HIDDEN_SIZE}], got {shape:?}"
            ));
        }
        let k = shape[0] as u32;
        let scale_key = format!("unbound.layers.{layer_id}.scale");
        let scale = if let Some(s_info) = obj.get(&scale_key) {
            let (_, sv) = decode_f32_tensor(body, s_info)
                .map_err(|e| format!("{scale_key}: {e}"))?;
            sv.first().copied().unwrap_or(1.0)
        } else {
            1.0
        };
        eng.set_unbound_layer(layer_id, &u_vals, k, scale)?;
        loaded_layers += 1;
        max_rank = max_rank.max(k);
        total_bytes += u_vals.len() * 4;
    }

    if loaded_layers == 0 {
        return Err(format!(
            "{}: no `unbound.layers.<L>.U` tensors found",
            path.display()
        ));
    }
    eprintln!(
        "[unbound] Loaded {} ({} layers, rank={}, {:.1} KiB pinned in Metal residency set; default alpha=0.0)",
        path.display(),
        loaded_layers,
        max_rank,
        (total_bytes as f64) / 1024.0
    );
    Ok((loaded_layers, max_rank, total_bytes))
}
