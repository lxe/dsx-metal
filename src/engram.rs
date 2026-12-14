//! Pure-Rust Engram compressed vocabulary builder + exact DeepSeek-V4.1 primes/multipliers
//! + ASCII/Special shortlist builder for zero-quantization DSpark drafting.

use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

pub const ENGRAM_PAD_ID: i32 = 2;
pub const EXPECTED_COMP_VOCAB: u32 = 99_092;

pub const ENGRAM_PRIMES: [[i64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];

pub const ENGRAM_MULTIPLIERS: [[i64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

pub struct EngramTables {
    pub vocab_size: u32,
    pub comp_vocab: u32,
    pub token_map: Vec<i32>,
    pub primes: [i64; 48],
    pub offsets: [i64; 48],
    pub multipliers: [i64; 8],
    pub shortlist_ids: Vec<i32>,
}

/// Exact port of official/inference/engram.py CompressedTokenizer normalizer:
///   NFKC -> NFD -> StripAccents (Mn) -> Lowercase -> Regex("[ \t\r\n]+", " ") ->
///   Replace(" ", SENTINEL) -> Strip -> Replace(SENTINEL, " ")
fn normalize_engram_token(text: &str) -> String {
    const SENTINEL: char = '\u{E000}';
    let mut s = String::with_capacity(text.len());
    let mut prev_ws = false;
    for c in text.nfkc().nfd() {
        // StripAccents removes Unicode Nonspacing_Mark (category Mn)
        if unicode_normalization::char::canonical_combining_class(c) != 0 {
            continue;
        }
        // Also strip Mn characters with ccc == 0 (matches HuggingFace StripAccents / unicodedata.category == "Mn")
        if is_mark_nonspacing_zero_ccc(c) {
            continue;
        }
        for lc in c.to_lowercase() {
            if matches!(lc, ' ' | '\t' | '\r' | '\n') {
                if !prev_ws {
                    s.push(SENTINEL);
                    prev_ws = true;
                }
            } else {
                s.push(lc);
                prev_ws = false;
            }
        }
    }
    let trimmed = s.trim();
    trimmed.replace(SENTINEL, " ")
}

fn is_mark_nonspacing_zero_ccc(c: char) -> bool {
    // HuggingFace tokenizers StripAccents checks Unicode general category Mn.
    // Most Mn chars have ccc > 0, plus variation selectors / zero-width / Hebrew/Arabic/Indic Mn with ccc == 0.
    // We use tokenizers' own StripAccents via Normalizer or cover standard Mn ranges directly.
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0487
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x0901..=0x0902
            | 0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20F0
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

pub fn build_engram_tables(model_dir: &Path) -> Result<EngramTables, String> {
    let tok_path = model_dir.join("tokenizer.json");
    let tok = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("Failed to load tokenizer.json: {e}"))?;

    // Use HuggingFace tokenizers' exact Normalizer stages (matches official engram.py 100%!)
    use tokenizers::normalizers::{Lowercase, NFD, NFKC, Replace, Strip, StripAccents};
    use tokenizers::{NormalizedString, Normalizer};

    let rep_ws = Replace::new(
        tokenizers::normalizers::replace::ReplacePattern::Regex("[ \t\r\n]+".into()),
        " ",
    )
    .map_err(|e| format!("Replace regex error: {e}"))?;
    let rep_sent = Replace::new(
        tokenizers::normalizers::replace::ReplacePattern::Regex("^ $".into()),
        "\u{E000}",
    )
    .map_err(|e| format!("Replace sentinel error: {e}"))?;
    let strip = Strip::new(true, true);
    let rep_rest = Replace::new(
        tokenizers::normalizers::replace::ReplacePattern::String("\u{E000}".into()),
        " ",
    )
    .map_err(|e| format!("Replace restore error: {e}"))?;

    let apply_norm = |s: &str| -> Result<String, String> {
        let mut ns = NormalizedString::from(s);
        NFKC.normalize(&mut ns).map_err(|e| e.to_string())?;
        NFD.normalize(&mut ns).map_err(|e| e.to_string())?;
        StripAccents.normalize(&mut ns).map_err(|e| e.to_string())?;
        Lowercase.normalize(&mut ns).map_err(|e| e.to_string())?;
        rep_ws.normalize(&mut ns).map_err(|e| e.to_string())?;
        rep_sent.normalize(&mut ns).map_err(|e| e.to_string())?;
        strip.normalize(&mut ns).map_err(|e| e.to_string())?;
        rep_rest.normalize(&mut ns).map_err(|e| e.to_string())?;
        Ok(ns.get().to_string())
    };

    let vocab = tok.get_vocab(true);
    let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
    let vocab_size = max_id + 1;
    let mut id_to_token = vec![String::new(); vocab_size];
    for (piece, id) in &vocab {
        if (*id as usize) < vocab_size {
            id_to_token[*id as usize] = piece.clone();
        }
    }

    let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_size);
    let mut token_map = vec![0i32; vocab_size];
    let mut next_id: i32 = 0;

    for tid in 0..vocab_size {
        let decoded = tok
            .decode(&[tid as u32], false)
            .unwrap_or_else(|_| id_to_token[tid].clone());
        let key = if decoded.contains('\u{FFFD}') {
            id_to_token[tid].clone()
        } else if let Ok(s) = apply_norm(&decoded) {
            if s.is_empty() { decoded } else { s }
        } else {
            let s = normalize_engram_token(&decoded);
            if s.is_empty() { decoded } else { s }
        };
        let cid = *key_to_new.entry(key).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        token_map[tid] = cid;
    }

    let comp_vocab = next_id as u32;
    eprintln!(
        "[engram-rs] Built compressed vocab: {} -> {} (expected {})",
        vocab_size, comp_vocab, EXPECTED_COMP_VOCAB
    );
    if comp_vocab != EXPECTED_COMP_VOCAB {
        return Err(format!(
            "Engram compressed vocab mismatch: got {comp_vocab}, expected {EXPECTED_COMP_VOCAB}"
        ));
    }

    let mut primes = [0i64; 48];
    let mut offsets = [0i64; 48];
    let mut multipliers = [0i64; 8];
    for slot in 0..2 {
        let mut acc = 0i64;
        for h in 0..24 {
            primes[slot * 24 + h] = ENGRAM_PRIMES[slot][h];
            offsets[slot * 24 + h] = acc;
            acc += ENGRAM_PRIMES[slot][h];
        }
        for k in 0..4 {
            multipliers[slot * 4 + k] = ENGRAM_MULTIPLIERS[slot][k];
        }
    }

    // Build zero-quantization ASCII + special token shortlist for ultra-fast DSpark drafting
    let mut shortlist_ids = Vec::with_capacity(48_000);
    for tid in 0..vocab_size {
        let is_special = tid < 256 || tid >= 128_000;
        let is_ascii = !id_to_token[tid].is_empty()
            && tok
                .decode(&[tid as u32], false)
                .map(|s| !s.is_empty() && s.bytes().all(|b| b < 128))
                .unwrap_or(false);
        if is_special || is_ascii {
            shortlist_ids.push(tid as i32);
        }
    }
    eprintln!(
        "[engram-rs] Shortlist size: {} / {} tokens",
        shortlist_ids.len(),
        vocab_size
    );

    Ok(EngramTables {
        vocab_size: vocab_size as u32,
        comp_vocab,
        token_map,
        primes,
        offsets,
        multipliers,
        shortlist_ids,
    })
}
