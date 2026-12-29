//! Zero-overhead `<think>` & post-`</think>` loop breaker for DeepSeek-V4.1-Flash-1214.
//!
//! Ported from catonooka/nefon (`dsv41_loop_guard.hpp`, MIT):
//! - Guard A1: Rolling 8-gram cycle inside 512-token `<think>` window (>= 5 hits after >= 48 think toks) -> `ForceCloseThink`
//! - Guard A2: Repeated normalized clause (>= 24 chars, >= 3 occurrences in last 64 clauses) -> `ForceCloseThink`
//! - Guard A3: Self-doubt hesitation spiral (>= 8 pivot phrases in 384-token window after >= 256 think toks) -> `ForceCloseThink`
//! - Guard C:  Post-`</think>` exact contiguous periodic tail loop (strict back-to-back periodicity) -> `ForceStop`

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::Value;

pub const THINK_START_TOKEN_ID: i32 = 128_821; // `<think>`
pub const THINK_END_TOKEN_ID: i32 = 128_822;   // `</think>`

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAction {
    None,
    ForceCloseThink,
    ForceStop,
}

/// Analyzes trailing assistant/tool turns in an OpenAI/Anthropic request for repeated identical
/// read-only tool calls since the last mutating action.
#[derive(Debug, Default, Clone)]
pub struct ToolLoopState {
    pub blocked_sigs: HashSet<String>,
    pub trailing_readonly_calls: usize,
}

impl ToolLoopState {
    fn is_mutating_bash(cmd_raw: &str) -> bool {
        let s = cmd_raw.to_ascii_lowercase();
        const MUT_TOKENS: &[&str] = &[
            ">", ">>", "tee ", "sed -i", "perl -pi", "rm ", "mv ", "cp ", "mkdir ",
            "touch ", "chmod ", "chown ", "ln ", "git commit", "git add", "git checkout",
            "git reset", "git apply", "git stash", "patch ", "pip install", "npm install",
            "cargo add", "apt ", "systemctl ", "kill ", "pkill ", "dd ", "truncate ",
        ];
        MUT_TOKENS.iter().any(|tok| s.contains(tok))
    }

    fn is_readonly_tool(name_raw: &str, args_obj: &Value) -> bool {
        let n = name_raw.to_ascii_lowercase();
        const MUT_NAMES: &[&str] = &[
            "write_file", "edit_file", "str_replace", "replace_file_content",
            "multi_replace_file_content", "apply_patch", "patch_file", "delete_file",
            "remove_file", "create_file", "move_file", "rename_file", "mkdir",
            "write_to_file", "notebook_edit",
        ];
        if MUT_NAMES.iter().any(|&m| m == n) {
            return false;
        }
        const RO_NAMES: &[&str] = &[
            "read_file", "view_file", "view_file_outline", "view_code_item",
            "grep_search", "grep", "ripgrep", "rg", "glob", "find_by_name",
            "find_files", "list_dir", "ls", "search", "cat", "stat",
            "git_status", "git_diff", "git_log", "read", "inspect",
        ];
        if RO_NAMES.iter().any(|&r| r == n) {
            return true;
        }
        if matches!(n.as_str(), "bash" | "run_command" | "shell" | "exec") {
            let cmd = args_obj
                .get("command")
                .or_else(|| args_obj.get("cmd"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if cmd.is_empty() {
                return false;
            }
            return !Self::is_mutating_bash(cmd);
        }
        false
    }

    fn canonical_sig(name_raw: &str, args_json_str: &str) -> String {
        let n = name_raw.to_ascii_lowercase();
        if let Ok(parsed) = serde_json::from_str::<Value>(args_json_str) {
            format!("{n}|{parsed}")
        } else {
            let compact: String = args_json_str.chars().filter(|c| !c.is_whitespace()).collect();
            format!("{n}|{compact}")
        }
    }

    pub fn analyze_messages(messages: &[Value]) -> Self {
        let mut st = Self::default();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for msg in messages.iter().rev() {
            let Some(obj) = msg.as_object() else { continue };
            let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "tool" {
                continue;
            }
            if role != "assistant" {
                break;
            }
            let Some(tcs) = obj.get("tool_calls").and_then(|v| v.as_array()) else {
                break;
            };
            if tcs.is_empty() {
                break;
            }
            let mut saw_mutation = false;
            for tc in tcs {
                let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) else {
                    continue;
                };
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let (args_str, args_obj) = match fn_obj.get("arguments") {
                    Some(Value::String(s)) => {
                        let parsed = serde_json::from_str::<Value>(s).unwrap_or(Value::Null);
                        (s.clone(), parsed)
                    }
                    Some(other) => (other.to_string(), other.clone()),
                    None => ("{}".to_string(), Value::Object(Default::default())),
                };
                if !Self::is_readonly_tool(name, &args_obj) {
                    saw_mutation = true;
                    break;
                }
                let sig = Self::canonical_sig(name, &args_str);
                *counts.entry(sig).or_insert(0) += 1;
                st.trailing_readonly_calls += 1;
            }
            if saw_mutation {
                break;
            }
        }
        for (sig, c) in counts {
            if c >= 2 {
                st.blocked_sigs.insert(sig);
            }
        }
        st
    }
}

#[derive(Debug, Clone)]
pub struct Dsv41LoopGuard {
    enabled: bool,
    think_closed: bool,
    think_end_tok: i32,
    think_toks: usize,
    post_toks: usize,
    pub think_loop_triggered: bool,
    pub tail_loop_triggered: bool,

    think_ring: VecDeque<i32>,
    think_ngram_hashes: VecDeque<u64>,
    think_ngram_counts: HashMap<u64, usize>,

    post_ring: VecDeque<i32>,
    post_tail_text: String,
    in_dsml_call: bool,
    in_song_chorus: bool,

    cur_clause: String,
    clause_ring: VecDeque<String>,
    clause_counts: HashMap<String, usize>,

    tail_text: String,
    hesitation_positions: VecDeque<usize>,
}

impl Dsv41LoopGuard {
    const THINK_NGRAM: usize = 8;
    const THINK_WINDOW: usize = 512;
    const THINK_NGRAM_LIMIT: usize = 5;

    const CLAUSE_WINDOW: usize = 64;
    const CLAUSE_MIN_LEN: usize = 24;
    const CLAUSE_LIMIT: usize = 3;

    const HESITATION_WINDOW: usize = 384;
    const HESITATION_LIMIT: usize = 8;
    const HESITATION_MIN_THINK_TOKS: usize = 256;

    const POST_RING_CAP: usize = 1024;
    const POST_MAX_PERIOD: usize = 64;
    const POST_MIN_REPEATS: usize = 6;
    const POST_MIN_CONTIG_TOKS: usize = 128;
    const DSML_MIN_REPEATS: usize = 12;
    const DSML_MIN_CONTIG_TOKS: usize = 384;

    pub fn new(enabled: bool, started_in_thinking: bool, think_end_tok: i32) -> Self {
        Self {
            enabled,
            think_closed: !started_in_thinking,
            think_end_tok,
            think_toks: 0,
            post_toks: 0,
            think_loop_triggered: false,
            tail_loop_triggered: false,
            think_ring: VecDeque::with_capacity(Self::THINK_WINDOW + 1),
            think_ngram_hashes: VecDeque::with_capacity(Self::THINK_WINDOW + 1),
            think_ngram_counts: HashMap::new(),
            post_ring: VecDeque::with_capacity(Self::POST_RING_CAP + 1),
            post_tail_text: String::new(),
            in_dsml_call: false,
            in_song_chorus: false,
            cur_clause: String::new(),
            clause_ring: VecDeque::with_capacity(Self::CLAUSE_WINDOW + 1),
            clause_counts: HashMap::new(),
            tail_text: String::new(),
            hesitation_positions: VecDeque::new(),
        }
    }

    #[allow(dead_code)]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn observe(&mut self, tok: i32, piece: &str) -> LoopAction {
        if !self.enabled {
            return LoopAction::None;
        }

        if !self.think_closed {
            if self.think_end_tok >= 0 && tok == self.think_end_tok {
                self.think_closed = true;
                self.clear_think_state();
                return LoopAction::None;
            }
            self.think_toks += 1;

            // Guard A1: Rolling 8-gram cycle inside 512-token <think> window
            if self.observe_think_ngram(tok) >= Self::THINK_NGRAM_LIMIT && self.think_toks >= 48 {
                self.think_closed = true;
                self.think_loop_triggered = true;
                self.clear_think_state();
                return LoopAction::ForceCloseThink;
            }

            // Guard A2: Repeated normalized clause (>= 24 chars, >= 3 in last 64 clauses)
            if self.observe_clauses(piece) {
                self.think_closed = true;
                self.think_loop_triggered = true;
                self.clear_think_state();
                return LoopAction::ForceCloseThink;
            }

            // Guard A3: Self-doubt hesitation spiral (>= 8 triggers in 384-token window after >= 256 think toks)
            if self.observe_hesitation(piece) {
                self.think_closed = true;
                self.think_loop_triggered = true;
                self.clear_think_state();
                return LoopAction::ForceCloseThink;
            }
            return LoopAction::None;
        }

        // Guard C: Post-</think> strict contiguous periodic tail loop
        self.post_toks += 1;
        self.update_dsml_state(piece);
        self.post_ring.push_back(tok);
        if self.post_ring.len() > Self::POST_RING_CAP {
            self.post_ring.pop_front();
        }
        let min_reps = if self.in_dsml_call || self.in_song_chorus {
            Self::DSML_MIN_REPEATS
        } else {
            Self::POST_MIN_REPEATS
        };
        let min_span = if self.in_dsml_call {
            Self::DSML_MIN_CONTIG_TOKS
        } else if self.in_song_chorus {
            256
        } else {
            Self::POST_MIN_CONTIG_TOKS
        };
        if self.post_ring.len() >= min_span && self.has_contiguous_period_loop(min_reps, min_span) {
            self.tail_loop_triggered = true;
            return LoopAction::ForceStop;
        }
        LoopAction::None
    }

    fn clear_think_state(&mut self) {
        self.think_ring.clear();
        self.think_ngram_hashes.clear();
        self.think_ngram_counts.clear();
        self.cur_clause.clear();
        self.clause_ring.clear();
        self.clause_counts.clear();
        self.tail_text.clear();
        self.hesitation_positions.clear();
    }

    fn hash_tail(ring: &VecDeque<i32>, n: usize) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let start = ring.len() - n;
        for i in start..ring.len() {
            let v = ring[i] as u32 as u64;
            h ^= v
                .wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(h << 6)
                .wrapping_add(h >> 2);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    fn observe_think_ngram(&mut self, tok: i32) -> usize {
        self.think_ring.push_back(tok);
        if self.think_ring.len() > Self::THINK_WINDOW {
            self.think_ring.pop_front();
        }
        if self.think_ring.len() < Self::THINK_NGRAM {
            return 0;
        }
        let h = Self::hash_tail(&self.think_ring, Self::THINK_NGRAM);
        self.think_ngram_hashes.push_back(h);
        let c = self.think_ngram_counts.entry(h).or_insert(0);
        *c += 1;
        let cur_count = *c;
        if self.think_ngram_hashes.len() > Self::THINK_WINDOW {
            if let Some(old_h) = self.think_ngram_hashes.pop_front() {
                if let Some(oc) = self.think_ngram_counts.get_mut(&old_h) {
                    if *oc <= 1 {
                        self.think_ngram_counts.remove(&old_h);
                    } else {
                        *oc -= 1;
                    }
                }
            }
        }
        cur_count
    }

    fn normalize_clause(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        let mut prev_sp = true;
        for ch in raw.chars() {
            if ch.is_ascii() {
                if ch.is_ascii_whitespace() {
                    if !prev_sp {
                        out.push(' ');
                        prev_sp = true;
                    }
                } else {
                    out.push(ch.to_ascii_lowercase());
                    prev_sp = false;
                }
            } else {
                out.push(ch);
                prev_sp = false;
            }
        }
        while out.ends_with(' ') {
            out.pop();
        }
        out
    }

    fn commit_clause(&mut self) -> bool {
        let norm = Self::normalize_clause(&self.cur_clause);
        self.cur_clause.clear();
        if norm.len() < Self::CLAUSE_MIN_LEN {
            return false;
        }
        let c = {
            let entry = self.clause_counts.entry(norm.clone()).or_insert(0);
            *entry += 1;
            *entry
        };
        self.clause_ring.push_back(norm);
        if self.clause_ring.len() > Self::CLAUSE_WINDOW {
            if let Some(old) = self.clause_ring.pop_front() {
                if let Some(oc) = self.clause_counts.get_mut(&old) {
                    if *oc <= 1 {
                        self.clause_counts.remove(&old);
                    } else {
                        *oc -= 1;
                    }
                }
            }
        }
        c >= Self::CLAUSE_LIMIT
    }

    fn observe_clauses(&mut self, piece: &str) -> bool {
        for ch in piece.chars() {
            if matches!(ch, '\n' | '.' | '?' | '!') {
                if self.commit_clause() {
                    return true;
                }
            } else if self.cur_clause.len() < 512 {
                self.cur_clause.push(ch);
            }
        }
        false
    }

    fn observe_hesitation(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return false;
        }
        for ch in piece.chars() {
            self.tail_text.push(if ch.is_ascii() {
                ch.to_ascii_lowercase()
            } else {
                ch
            });
        }
        if self.tail_text.len() > 96 {
            let mut cut = self.tail_text.len() - 64;
            while cut < self.tail_text.len() && !self.tail_text.is_char_boundary(cut) {
                cut += 1;
            }
            self.tail_text.drain(..cut);
        }
        const PIVOTS: &[&str] = &[
            "wait,", "wait.", "wait ", "actually,", "hold on,", "hold on.",
            "let me double-check", "let me double check", "let me re-check",
            "let me recheck", "let me check again", "khoan đã", "kiểm tra lại",
        ];
        if PIVOTS.iter().any(|p| self.tail_text.ends_with(p)) {
            if self
                .hesitation_positions
                .back()
                .is_none_or(|&last| self.think_toks.saturating_sub(last) >= 4)
            {
                self.hesitation_positions.push_back(self.think_toks);
            }
        }
        while let Some(&front) = self.hesitation_positions.front() {
            if self.think_toks.saturating_sub(front) > Self::HESITATION_WINDOW {
                self.hesitation_positions.pop_front();
            } else {
                break;
            }
        }
        self.think_toks >= Self::HESITATION_MIN_THINK_TOKS
            && self.hesitation_positions.len() >= Self::HESITATION_LIMIT
    }

    fn update_dsml_state(&mut self, piece: &str) {
        if piece.contains("Chorus")
            || piece.contains("CHORUS")
            || piece.contains("khúc")
            || piece.contains("KHÚC")
        {
            self.in_song_chorus = true;
        }
        if piece.is_empty() {
            return;
        }
        self.post_tail_text.push_str(piece);
        if self.post_tail_text.len() > 160 {
            let mut cut = self.post_tail_text.len() - 96;
            while cut < self.post_tail_text.len() && !self.post_tail_text.is_char_boundary(cut) {
                cut += 1;
            }
            self.post_tail_text.drain(..cut);
        }
        let open_pos = [
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke",
            "<｜DSML｜function_calls>",
            "<｜DSML｜invoke",
        ]
        .iter()
        .filter_map(|m| self.post_tail_text.rfind(m).map(|p| p + 1))
        .max()
        .unwrap_or(0);
        let close_pos = [
            "</｜DSML｜ calls>",
            "</｜DSML｜ invoke>",
            "</｜DSML｜function_calls>",
            "</｜DSML｜invoke>",
        ]
        .iter()
        .filter_map(|m| self.post_tail_text.rfind(m).map(|p| p + 1))
        .max()
        .unwrap_or(0);
        if open_pos > close_pos {
            self.in_dsml_call = true;
        } else if close_pos > open_pos {
            self.in_dsml_call = false;
        }
    }

    fn has_contiguous_period_loop(&self, min_reps: usize, min_span: usize) -> bool {
        let n = self.post_ring.len();
        let max_p = Self::POST_MAX_PERIOD.min(n / min_reps);
        for p in 1..=max_p {
            if self.post_ring[n - 1] != self.post_ring[n - 1 - p] {
                continue;
            }
            let need_reps = min_reps.max(min_span.div_ceil(p));
            let need_toks = need_reps * p;
            if need_toks > n {
                continue;
            }
            let checks = need_toks - p;
            let mut ok = true;
            for i in 1..=checks {
                if self.post_ring[n - i] != self.post_ring[n - i - p] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_a2_forces_close_think_on_repeated_clause() {
        let mut g = Dsv41LoopGuard::new(true, true, THINK_END_TOKEN_ID);
        let clause = "I have a complete picture of this codebase now.\n";
        assert_eq!(g.observe(100, clause), LoopAction::None);
        assert_eq!(g.observe(101, clause), LoopAction::None);
        assert_eq!(g.observe(102, clause), LoopAction::ForceCloseThink);
        assert!(g.think_loop_triggered);
    }

    #[test]
    fn guard_c_forces_stop_on_contiguous_tail_loop() {
        let mut g = Dsv41LoopGuard::new(true, false, THINK_END_TOKEN_ID);
        let mut hit = false;
        for i in 0..200 {
            let tok = 500 + (i % 4) as i32;
            if g.observe(tok, " x") == LoopAction::ForceStop {
                hit = true;
                break;
            }
        }
        assert!(hit);
        assert!(g.tail_loop_triggered);
    }
}
