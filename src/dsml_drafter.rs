//! Zero-GPU-cost deterministic DSML tool-call trie drafter for DeepSeek-V4.1-Flash-1214.
//!
//! Ported from catonooka/nefon (`dsv41_dsml_drafter.hpp`, MIT).
//! Compiles per-request OpenAI/Anthropic `tools` JSON schemas into a tiny token-ID Trie (<0.1 ms)
//! that deterministically proposes exact `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`,
//! and `<｜DSML｜ parameter name="..." string="true|false">` sequences for lossless GPU verification
//! (KL = 0 under both greedy and Coupled Gumbel-Max / Leviathan sampling).

use std::collections::HashMap;

use serde_json::Value;

pub const DSML_TOKEN_ID: i32 = 128_825; // "｜DSML｜" in DeepSeek-V4.1-Flash-1214

#[derive(Debug, Default, Clone)]
pub struct DsmlDraftTracker {
    pub active_tool_idx: Option<usize>,
    pub next_param_idx: usize,
    pub in_calls: bool,
    pub in_param_value: bool,
    tail_text: String,
}

impl DsmlDraftTracker {
    pub fn observe_piece(&mut self, drafter: &DsmlTrieDrafter, piece: &str) {
        if piece.is_empty() || !drafter.enabled() {
            return;
        }
        self.tail_text.push_str(piece);
        loop {
            let mut best: Option<(usize, usize, u8)> = None;
            let mut consider = |p: Option<usize>, len: usize, kind: u8| {
                if let Some(pos) = p {
                    let end = pos + len;
                    if best.is_none_or(|(bp, _, _)| pos < bp) {
                        best = Some((pos, end, kind));
                    }
                }
            };

            const CALLS_OPEN: &str = "<｜DSML｜ calls>";
            const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
            const INV_OPEN: &str = "<｜DSML｜ invoke";
            const INV_CLOSE: &str = "</｜DSML｜ invoke>";
            const PAR_OPEN: &str = "<｜DSML｜ parameter";
            const PAR_CLOSE: &str = "</｜DSML｜ parameter>";

            consider(self.tail_text.find(CALLS_OPEN), CALLS_OPEN.len(), 1);
            consider(self.tail_text.find(CALLS_CLOSE), CALLS_CLOSE.len(), 2);
            if let Some(p) = self.tail_text.find(INV_OPEN) {
                if let Some(gt) = self.tail_text[p..].find('>') {
                    consider(Some(p), gt + 1, 3);
                }
            }
            consider(self.tail_text.find(INV_CLOSE), INV_CLOSE.len(), 4);
            if let Some(p) = self.tail_text.find(PAR_OPEN) {
                if let Some(gt) = self.tail_text[p..].find('>') {
                    consider(Some(p), gt + 1, 5);
                }
            }
            consider(self.tail_text.find(PAR_CLOSE), PAR_CLOSE.len(), 6);

            let Some((pos, end, kind)) = best else {
                break;
            };
            match kind {
                1 => self.in_calls = true,
                2 => {
                    self.active_tool_idx = None;
                    self.next_param_idx = 0;
                    self.in_calls = false;
                    self.in_param_value = false;
                }
                3 => {
                    let tag = &self.tail_text[pos..end];
                    if let Some(np) = tag.find("name=\"") {
                        let rest = &tag[np + 6..];
                        if let Some(nq) = rest.find('"') {
                            let tname = &rest[..nq];
                            self.active_tool_idx = drafter.tool_name_to_idx.get(tname).copied();
                            self.next_param_idx = 0;
                        }
                    }
                    self.in_param_value = false;
                }
                4 => {
                    self.active_tool_idx = None;
                    self.next_param_idx = 0;
                    self.in_param_value = false;
                }
                5 => self.in_param_value = true,
                6 => {
                    self.in_param_value = false;
                    if self.active_tool_idx.is_some() {
                        self.next_param_idx += 1;
                    }
                }
                _ => {}
            }
            self.tail_text.drain(..end);
        }
        if self.tail_text.len() > 512 {
            let mut cut = self.tail_text.len() - 256;
            while cut < self.tail_text.len() && !self.tail_text.is_char_boundary(cut) {
                cut += 1;
            }
            self.tail_text.drain(..cut);
        }
    }
}

#[derive(Debug, Default, Clone)]
struct ParamSpec {
    open_seq: Vec<i32>,
}

#[derive(Debug, Default, Clone)]
struct ToolSpec {
    params: Vec<ParamSpec>,
    invoke_open_tail: Vec<i32>,
    invoke_close_seq: Vec<i32>,
}

#[derive(Debug, Default, Clone)]
struct TrieNode {
    children: Vec<(i32, usize)>,
}

#[derive(Debug, Default, Clone)]
pub struct DsmlTrieDrafter {
    enabled: bool,
    dsml_tok_id: i32,
    nodes: Vec<TrieNode>,
    tools: Vec<ToolSpec>,
    tool_name_to_idx: HashMap<String, usize>,
    param_close_toks: Vec<i32>,
}

impl DsmlTrieDrafter {
    pub fn compile<F>(tools: &[Value], mut encode_fn: F) -> Self
    where
        F: FnMut(&str) -> Vec<i32>,
    {
        let mut d = Self {
            enabled: false,
            dsml_tok_id: DSML_TOKEN_ID,
            nodes: vec![TrieNode::default()],
            tools: Vec::new(),
            tool_name_to_idx: HashMap::new(),
            param_close_toks: Vec::new(),
        };
        if tools.is_empty() {
            return d;
        }

        // 1. Parse OpenAI (`{"type":"function","function":{...}}`) or Anthropic (`{"name":...,"input_schema":...}`) tools
        for item in tools {
            let Some(obj) = item.as_object() else { continue };
            let fn_obj = obj
                .get("function")
                .and_then(|v| v.as_object())
                .unwrap_or(obj);
            let Some(tname) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let schema = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
                .and_then(|v| v.as_object());

            let mut params = Vec::new();
            if let Some(props) = schema.and_then(|s| s.get("properties")).and_then(|v| v.as_object()) {
                let mut order: Vec<String> = Vec::new();
                if let Some(req) = schema.and_then(|s| s.get("required")).and_then(|v| v.as_array()) {
                    for r in req {
                        if let Some(rn) = r.as_str() {
                            if props.contains_key(rn) && !order.iter().any(|x| x == rn) {
                                order.push(rn.to_string());
                            }
                        }
                    }
                }
                for k in props.keys() {
                    if !order.iter().any(|x| x == k) {
                        order.push(k.clone());
                    }
                }
                for pname in order {
                    let is_str = props
                        .get(&pname)
                        .and_then(|p| p.get("type"))
                        .and_then(|t| t.as_str())
                        .map(|t| t == "string")
                        .unwrap_or(true);
                    let open_str = format!(
                        "\n<｜DSML｜ parameter name=\"{pname}\" string=\"{}\">",
                        if is_str { "true" } else { "false" }
                    );
                    params.push(ParamSpec {
                        open_seq: encode_fn(&open_str),
                    });
                }
            }

            let invoke_open_tail = encode_fn(&format!("name=\"{tname}\">"));
            let invoke_close_seq = encode_fn("\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
            let idx = d.tools.len();
            d.tool_name_to_idx.insert(tname.to_string(), idx);
            d.tools.push(ToolSpec {
                params,
                invoke_open_tail,
                invoke_close_seq,
            });
        }

        // 2. Insert base DSML boilerplate sequences
        let base_seqs = [
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"",
            "\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "</｜DSML｜ parameter>\n",
        ];
        for s in base_seqs {
            let ids = encode_fn(s);
            if ids.len() >= 2 {
                d.insert_seq(&ids);
            }
        }
        d.param_close_toks = encode_fn("</｜DSML｜ parameter>");

        // 3. Insert per-tool opening + first-parameter sequences into Trie
        for item in tools {
            let Some(obj) = item.as_object() else { continue };
            let fn_obj = obj
                .get("function")
                .and_then(|v| v.as_object())
                .unwrap_or(obj);
            let Some(tname) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let schema = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
                .and_then(|v| v.as_object());
            let first_param: Option<(String, bool)> = schema
                .and_then(|s| s.get("properties"))
                .and_then(|v| v.as_object())
                .and_then(|props| {
                    let pname = schema
                        .and_then(|s| s.get("required"))
                        .and_then(|r| r.as_array())
                        .and_then(|arr| arr.iter().filter_map(|x| x.as_str()).find(|k| props.contains_key(*k)))
                        .or_else(|| props.keys().next().map(|s| s.as_str()))?;
                    let is_str = props
                        .get(pname)
                        .and_then(|p| p.get("type"))
                        .and_then(|t| t.as_str())
                        .map(|t| t == "string")
                        .unwrap_or(true);
                    Some((pname.to_string(), is_str))
                });

            if let Some((p0, is_str)) = first_param {
                let s1 = format!(
                    "<｜DSML｜ invoke name=\"{tname}\">\n<｜DSML｜ parameter name=\"{p0}\" string=\"{}\">",
                    if is_str { "true" } else { "false" }
                );
                let ids1 = encode_fn(&s1);
                if ids1.len() >= 2 {
                    d.insert_seq(&ids1);
                }
                let s2 = format!(
                    "name=\"{tname}\">\n<｜DSML｜ parameter name=\"{p0}\" string=\"{}\">",
                    if is_str { "true" } else { "false" }
                );
                let ids2 = encode_fn(&s2);
                if ids2.len() >= 2 {
                    d.insert_seq(&ids2);
                }
            } else {
                let s1 = format!("<｜DSML｜ invoke name=\"{tname}\">\n</｜DSML｜ invoke>");
                let ids1 = encode_fn(&s1);
                if ids1.len() >= 2 {
                    d.insert_seq(&ids1);
                }
            }
        }

        d.enabled = d.nodes.len() > 1;
        d
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Propose deterministic DSML continuation tokens (`2..=max_k`); empty if no confident match.
    pub fn draft(
        &self,
        hist_prefix: &[i32],
        cur_tok: i32,
        tr: &DsmlDraftTracker,
        eos_id: i32,
        max_k: usize,
    ) -> Vec<i32> {
        if !self.enabled || max_k < 2 {
            return Vec::new();
        }

        // Fast-path A: inside a known tool right after invoke open or parameter close
        if let Some(tidx) = tr.active_tool_idx {
            if tidx < self.tools.len() && !tr.in_param_value {
                let ts = &self.tools[tidx];
                let at_open = tr.next_param_idx == 0
                    && !ts.invoke_open_tail.is_empty()
                    && ends_with(hist_prefix, cur_tok, &ts.invoke_open_tail);
                let at_pclose = !self.param_close_toks.is_empty()
                    && ends_with(hist_prefix, cur_tok, &self.param_close_toks);
                if at_open || at_pclose {
                    let seq = if tr.next_param_idx < ts.params.len() {
                        &ts.params[tr.next_param_idx].open_seq
                    } else {
                        &ts.invoke_close_seq
                    };
                    if seq.len() >= 2 {
                        let mut out = Vec::with_capacity(seq.len().min(max_k));
                        for &tk in seq.iter().take(max_k) {
                            out.push(tk);
                            if tk == eos_id {
                                break;
                            }
                        }
                        if out.len() >= 2 {
                            return out;
                        }
                    }
                }
            }
        }

        // Fast-path B: longest matching suffix in Token-ID Trie followed by deterministic chain
        let hlen = hist_prefix.len();
        let max_suf = 16usize.min(hlen + 1);
        let min_suf = if cur_tok == self.dsml_tok_id && self.dsml_tok_id >= 0 {
            1
        } else {
            2
        };
        for slen in (min_suf..=max_suf).rev() {
            let mut node = 0usize;
            let mut ok = true;
            for i in 0..slen {
                let tk = if i == slen - 1 {
                    cur_tok
                } else {
                    hist_prefix[hlen - (slen - 1) + i]
                };
                match self.find_child(node, tk) {
                    Some(nxt) => node = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut out = Vec::with_capacity(max_k);
            let mut cur = node;
            while out.len() < max_k && self.nodes[cur].children.len() == 1 {
                let (tk, nxt) = self.nodes[cur].children[0];
                out.push(tk);
                cur = nxt;
                if tk == eos_id {
                    break;
                }
            }
            if out.len() >= 2 {
                return out;
            }
        }
        Vec::new()
    }

    fn find_child(&self, node: usize, tok: i32) -> Option<usize> {
        self.nodes[node]
            .children
            .iter()
            .find(|&&(t, _)| t == tok)
            .map(|&(_, nxt)| nxt)
    }

    fn insert_seq(&mut self, seq: &[i32]) {
        let mut cur = 0usize;
        for &tk in seq {
            if let Some(nxt) = self.find_child(cur, tk) {
                cur = nxt;
            } else {
                let nxt = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[cur].children.push((tk, nxt));
                cur = nxt;
            }
        }
    }
}

fn ends_with(hist_prefix: &[i32], cur_tok: i32, pat: &[i32]) -> bool {
    let Some(&last) = pat.last() else { return false };
    if last != cur_tok {
        return false;
    }
    let need = pat.len() - 1;
    if hist_prefix.len() < need {
        return false;
    }
    hist_prefix[hist_prefix.len() - need..] == pat[..need]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trie_drafts_tool_boilerplate_deterministically() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {"type": "string"}
                    }
                }
            }
        })];
        // Simple byte-level mock tokenizer with DSML_TOKEN_ID for "｜DSML｜"
        let encode = |s: &str| -> Vec<i32> {
            let mut ids = Vec::new();
            let mut rest = s;
            while !rest.is_empty() {
                if let Some(tail) = rest.strip_prefix("｜DSML｜") {
                    ids.push(DSML_TOKEN_ID);
                    rest = tail;
                } else {
                    let ch = rest.chars().next().unwrap();
                    ids.push(ch as i32);
                    rest = &rest[ch.len_utf8()..];
                }
            }
            ids
        };
        let drafter = DsmlTrieDrafter::compile(&tools, encode);
        assert!(drafter.enabled());

        let tr = DsmlDraftTracker::default();
        let prefix = encode("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file");
        let cur = '"' as i32;
        let drafted = drafter.draft(&prefix, cur, &tr, 1, 32);
        let expected = encode(">\n<｜DSML｜ parameter name=\"path\" string=\"true\">");
        assert_eq!(drafted, expected[..drafted.len()]);
        assert!(drafted.len() >= 10);
    }
}
