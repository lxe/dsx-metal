//! Exact DeepSeek-V4.1 image preprocessing (Pillow bit-exact BICUBIC resize, 14x14 patchify
//! padded to K=608 for Metal 4.1 NAX, 3x3 aligner token types, and conversation image extraction).

use base64::Engine as _;
use deepseek_recipe_core::conversation::Conversation;
use deepseek_recipe_core::messages::InputMessage;
use deepseek_recipe_core::multimodal::ImageSource;
use half::bf16;

pub const PATCH: usize = 14;
pub const PATCH_IN_PAD: usize = 608; // 3*14*14=588 padded to multiple of 32 for NAX GEMM
pub const DOWNSAMPLE: usize = 3;
pub const MAX_IMAGE_TOKENS: usize = 1024;
pub const MIN_PIXELS: usize = 544 * 544;
pub const IMAGE_TOKEN_ID: i32 = 129_264;

pub const IMAGE_START: i8 = 0;
pub const IMAGE: i8 = 1;
pub const IMAGE_NEW_LINE: i8 = 2;
pub const IMAGE_END: i8 = 3;

#[derive(Debug, Clone)]
pub struct ImageInput {
    pub start: usize,
    /// [n_vit_h * n_vit_w, 608] BF16 bit patterns (channels 0..588 in [-1, 1], 588..608 zero-padded)
    pub patches_bf16: Vec<u16>,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub types: Vec<i8>,
    pub hash: u64,
}

impl ImageInput {
    pub fn len(&self) -> usize {
        self.types.len()
    }
}

#[derive(Debug, Clone)]
pub struct EncodedImageSpan {
    pub start: usize,
    pub len: usize,
    /// [len * 5120] BF16 embeddings (delimiters + aligner rows in reading order)
    pub embeds_bf16: Vec<u16>,
}

pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn llm_grid(best_h: usize, best_w: usize) -> (usize, usize) {
    ((best_h / PATCH).div_ceil(DOWNSAMPLE), (best_w / PATCH).div_ceil(DOWNSAMPLE))
}

fn solve_resize_ratio(height: f64, width: f64, max_tokens: usize) -> (usize, usize) {
    let r = height / width;
    let max_w = ((max_tokens - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    let cell = PATCH * DOWNSAMPLE;
    if max_w < 1.0 {
        return ((max_tokens - 2) / 2 * cell, cell);
    }
    if max_h < 1.0 {
        return (cell, (max_tokens - 3) * cell);
    }
    let beta = (max_w.floor() * cell as f64 / width).min(max_h.floor() * cell as f64 / height);
    (
        ((height * beta) / PATCH as f64).floor() as usize * PATCH,
        ((width * beta) / PATCH as f64).floor() as usize * PATCH,
    )
}

pub fn plan_grid(width: usize, height: usize) -> (usize, usize, usize, usize) {
    let (mut w, mut h) = (width as f64, height as f64);
    if w * h > 0.0 && w * h < MIN_PIXELS as f64 {
        let ratio = (MIN_PIXELS as f64 / (w * h)).sqrt();
        w = (w * ratio).trunc();
        h = (h * ratio).trunc();
    }
    let (mut best_w, mut best_h) = (
        (w / PATCH as f64).ceil() as usize * PATCH,
        (h / PATCH as f64).ceil() as usize * PATCH,
    );
    let (mut lh, mut lw) = llm_grid(best_h, best_w);
    if num_image_tokens(lh, lw) > MAX_IMAGE_TOKENS {
        (best_h, best_w) = solve_resize_ratio(h, w, MAX_IMAGE_TOKENS);
        (lh, lw) = llm_grid(best_h, best_w);
    }
    (lh, lw, best_h, best_w)
}

pub fn token_types(n_llm_h: usize, n_llm_w: usize) -> Vec<i8> {
    let mut t = Vec::with_capacity(num_image_tokens(n_llm_h, n_llm_w));
    t.push(IMAGE_START);
    for _ in 0..n_llm_h {
        t.extend(std::iter::repeat_n(IMAGE, n_llm_w));
        t.push(IMAGE_NEW_LINE);
    }
    t.push(IMAGE_END);
    t
}

// Pillow bit-exact BICUBIC resize (libImaging/Resample.c)
const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

fn coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let (mut bounds, mut kk) = (Vec::with_capacity(out_size), vec![0i32; out_size * ksize]);
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for x in 0..xmax {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for x in 0..ksize {
            let v = if x < xmax && ww != 0.0 {
                k[x] / ww
            } else if x < xmax {
                k[x]
            } else {
                0.0
            };
            let f = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + f) as i32 } else { (0.5 + f) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (bounds, kk, ksize)
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

fn pil_resize(img: &image::RgbImage, w: usize, h: usize) -> image::RgbImage {
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    let src = img.as_raw();
    let mut tmp = src.clone();
    let mut tw = w0;
    if w != w0 {
        let (b, kk, ks) = coeffs(w0, w);
        let mut out = vec![0u8; w * h0 * 3];
        for y in 0..h0 {
            for xx in 0..w {
                let (xmin, xn) = b[xx];
                let k = &kk[xx * ks..];
                for c in 0..3 {
                    let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                    for x in 0..xn {
                        ss = ss.wrapping_add(src[(y * w0 + xmin + x) * 3 + c] as i32 * k[x]);
                    }
                    out[(y * w + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        tmp = out;
        tw = w;
    }
    if h != h0 {
        let (b, kk, ks) = coeffs(h0, h);
        let mut out = vec![0u8; tw * h * 3];
        for yy in 0..h {
            let (ymin, yn) = b[yy];
            let k = &kk[yy * ks..];
            for x in 0..tw {
                for c in 0..3 {
                    let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                    for y in 0..yn {
                        ss = ss.wrapping_add(tmp[((ymin + y) * tw + x) * 3 + c] as i32 * k[y]);
                    }
                    out[(yy * tw + x) * 3 + c] = clip8(ss);
                }
            }
        }
        tmp = out;
    }
    image::RgbImage::from_raw(w as u32, h as u32, tmp).expect("resize buffer")
}

pub fn data_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    let (header, payload) = url.split_once(',').ok_or_else(|| "data URL missing comma".to_string())?;
    if header.contains(";base64") {
        let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(clean)
            .map_err(|e| format!("bad base64 image data: {e}"));
    }
    let b = payload.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(v) = hex {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    Ok(out)
}

pub fn decode_image_source(src: &ImageSource) -> Result<Vec<u8>, String> {
    match src {
        ImageSource::DataUrl { data_url, .. } => data_url_bytes(data_url),
        ImageSource::Bytes { data, .. } => Ok(data.clone()),
        ImageSource::Url { url, .. } => {
            if url.starts_with("data:") {
                data_url_bytes(url)
            } else if let Some(path) = url.strip_prefix("file://") {
                std::fs::read(path).map_err(|e| format!("read file image {path}: {e}"))
            } else {
                Err(format!("external HTTP image URLs not supported offline (send base64 data URL): {url}"))
            }
        }
    }
}

#[allow(dead_code)]
pub fn collect_conversation_images(conv: &Conversation) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for msg in &conv.messages {
        let srcs = match msg {
            InputMessage::System { image_sources, .. }
            | InputMessage::User { image_sources, .. }
            | InputMessage::Tool { image_sources, .. } => image_sources.as_slice(),
            _ => &[],
        };
        for s in srcs {
            out.push(decode_image_source(s)?);
        }
    }
    Ok(out)
}

pub fn load_image(bytes: &[u8], start: usize) -> Result<ImageInput, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("decode image failed (PNG/JPEG/GIF/WebP): {e}"))?
        .to_rgb8();
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    if w0 == 0 || h0 == 0 {
        return Err(format!("empty image ({w0}x{h0})"));
    }
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_grid(w0, h0);
    let (im_r, dst_r) = (w0 as f64 / h0 as f64, best_w as f64 / best_h as f64);
    let (mut rw, mut rh) = (best_w, best_h);
    if im_r != dst_r {
        if im_r > dst_r {
            rh = (h0 as f64 / w0 as f64 * best_w as f64).round_ties_even() as usize;
        } else {
            rw = (w0 as f64 / h0 as f64 * best_h as f64).round_ties_even() as usize;
        }
    }
    let (rw, rh) = (rw.max(1), rh.max(1));
    let resized = if (rw, rh) == (w0, h0) { img } else { pil_resize(&img, rw, rh) };
    let mut canvas = image::RgbImage::from_pixel(best_w as u32, best_h as u32, image::Rgb([127, 127, 127]));
    let (x0, y0) = if rw != best_w {
        (((best_w - rw) as f64 * 0.5).round_ties_even() as i64, 0)
    } else {
        (0, ((best_h - rh) as f64 * 0.5).round_ties_even() as i64)
    };
    image::imageops::replace(&mut canvas, &resized, x0, y0);
    let (n_vit_h, n_vit_w) = (best_h / PATCH, best_w / PATCH);
    let mut patches_bf16 = vec![0u16; n_vit_h * n_vit_w * PATCH_IN_PAD];
    for py in 0..n_vit_h {
        for px in 0..n_vit_w {
            let base = (py * n_vit_w + px) * PATCH_IN_PAD;
            for y in 0..PATCH {
                for x in 0..PATCH {
                    let p = canvas.get_pixel((px * PATCH + x) as u32, (py * PATCH + y) as u32);
                    for c in 0..3 {
                        let v = (p[c] as f32 / 255.0 - 0.5) / 0.5;
                        patches_bf16[base + c * PATCH * PATCH + y * PATCH + x] = bf16::from_f32(v).to_bits();
                    }
                }
            }
        }
    }
    let hash = canvas
        .as_raw()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    Ok(ImageInput {
        start,
        patches_bf16,
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
        types: token_types(n_llm_h, n_llm_w),
        hash,
    })
}

/// Expand every `<｜image｜>` (`129264`) placeholder into its full `[IMAGE_START]..[IMAGE_END]` span.
/// Returns `(expanded_ids, cache_keys, image_inputs)`.
pub fn expand_prompt_images(
    ids: &[i32],
    raw_images: &[Vec<u8>],
) -> Result<(Vec<i32>, Vec<i32>, Vec<ImageInput>), String> {
    if raw_images.is_empty() {
        return Ok((ids.to_vec(), ids.to_vec(), Vec::new()));
    }
    let n_ph = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if n_ph != raw_images.len() {
        return Err(format!(
            "prompt has {n_ph} image placeholders for {} images",
            raw_images.len()
        ));
    }
    let mut out = Vec::with_capacity(ids.len() + raw_images.len() * 512);
    let mut keys = Vec::with_capacity(ids.len() + raw_images.len() * 512);
    let mut inputs = Vec::with_capacity(raw_images.len());
    let mut img_idx = 0usize;
    for &t in ids {
        if t != IMAGE_TOKEN_ID {
            out.push(t);
            keys.push(t);
            continue;
        }
        let im = load_image(&raw_images[img_idx], out.len())?;
        img_idx += 1;
        let span_len = im.len();
        // Unique negative cache key per (image_hash, offset) so KV prefix cache never collides across images!
        let h32 = ((im.hash ^ (im.hash >> 32)) as u32) | 0x8000_0000u32;
        for k in 0..span_len {
            out.push(IMAGE_TOKEN_ID);
            keys.push((h32 ^ (k as u32).wrapping_mul(0x9e37_79b9)) as i32 | i32::MIN);
        }
        inputs.push(im);
    }
    Ok((out, keys, inputs))
}
