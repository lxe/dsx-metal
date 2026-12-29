# dsx-metal

Bare-metal Rust + Metal 4.1 NAX + ObjC++/C++/NEON inference engine for **DeepSeek-V4.1-Flash-1214** on **Apple M5 Ultra (512 GiB unified memory)**.

## Key Features
- **Lossless Default & On-GPU `--turbo` Quantization:** Runs native checkpoint weights by default (FP8 E4M3 dense, MXFP4 MoE, BF16 LM head, and zero-syscall `mmap` Engram). Pass `--turbo` (`--quant-dense --moe-quant qh25 --swift-k 0.90`) to quantize on GPU at load time (`~40 s` cold load, `-94 GiB` RAM, zero extra disk files):
  - **`QH4` (`4.50 bpw`) Dense + LM Head:** Hadamard-32 Lloyd-Max 4-bit quantization with variance-preserving unshrink scaling (`DSX_UNSHRINK=1.0`), 640-thread fused Hadamard RMSNorm/HC kernels, inline H32 inside `qh4_wo_a_h32`, `csa2_pv_64x64_nax`, and `dspark_attn` (eliminating 120+ standalone `hadamard32` dispatches & GPU barriers/step), and single-pass Metal 4.1 NAX prefill + wide-verify GEMMs.
  - **`QH25` (`2.83 bpw` avg) Mixed-Precision MoE:** Fused-H32 `QH2` (`2.50 bpw`) `w1`/`w3` (`qh2_moe_w13_h32_dedup` / `m1`) with single-cacheline `half2` pair LUTs paired with variance-preserving `QH3` (`3.50 bpw`) `w2` (4-simdgroup Split-K decode). The 3-layer DSpark MTP drafter stays lossless MXFP4 to protect acceptance.
  - **Anchor-Protected Routing & Indexer Reuse:** Anchor token `t == 0` always runs exact Top-6 routing and exact sparse indexing (zero KV poisoning); `--turbo` prunes low-confidence singleton draft tail experts (`--swift-k 0.90`, or optional score-gated SafeHighK `--safe-draft-k 204`) and reuses anchor top-512 indices across draft verify slots at `comp_len > 512` (while skipping indexer Q/weight projections entirely when `comp_len <= 512`).
- **Lossless Speculative Decoding at Any Temperature (`T = 0` and `T > 0`):**
  - **DSpark 3-Layer MTP + Tree:** Per-position calibrated expected-tok/s optimizer with 73,728-token shortlist and 1-level speculative tree.
  - **Coupled Hashed Gumbel-Max + Tree (`T > 0, top_p = 1.0`):** Fused on-GPU Gumbel-Max inside the `QH4` LM head + 1-level Gumbel-Max speculative tree (`markov_add_gumbel_top3_tg`) matching DeepSeek's default `T=1.0, top_p=1.0` sampling with zero quality loss.
  - **NEON Leviathan Verification (`T > 0, top_p < 1.0`):** Exact rejection sampling for arbitrary `temperature` and `top_p`.
  - **Wide `M <= 128` BurstEdit & DSML Tool-Call Trie:** Suffix-array + warm-cursor + shadow-view speculative file editing (including OpenAI `prediction` buffers, `400+ tok/s`) plus zero-GPU-cost deterministic `DsmlTrieDrafter` compiled per request from OpenAI/Anthropic `tools` schemas (lossless GPU verification, `KL = 0`, `~6.8+ tok/step` on multi-tool calls).
- **Zero-RAM Runtime Unbound (Uncensored) Switch & `<think>` Loop Guard:**
  - **Runtime Unbound (`--unbound <002_unbound_svd_v1.safetensors>`):** Loads a `600 KiB` rank-3 Capability-Protected Nullspace SVD sidecar on even layers `L14..L32` with `0.000%` drift / `0 ms` overhead when OFF, isolated per-mode KV prefix snapshots, and instant per-request toggling via the zero-RAM `DeepSeek-V4.1-Flash-1214-Uncensored` model alias (WebUI router mode), JSON (`"uncensored": true` / `"unbound_alpha": 1.0`), or header (`x-dsx-unbound: on` / `x-nefon-unbound: on`).
  - **Zero-Overhead `Dsv41LoopGuard` (default ON, `--no-loop-guard` to disable):** Breaks `<think>` rolling 8-gram cycles, repeated clauses, and hesitation spirals cleanly (`ForceCloseThink` with exact KV rollback/advance) and terminates contiguous post-`</think>` tail loops (`ForceStop`).
- **Native Metal 4.1 Multimodal Vision (`--turbo` & lossless):** Automatically loads the checkpoint's 32-layer BF16 ViT + 3×3 Aligner (`0.24 s` load, `+0.92 GiB` RAM) with Pillow-exact bicubic preprocessing, 2D RoPE + Zero-SMEM-KV Metal 4.1 NAX `64×64` FlashAttention (`75.8 ms` @ 192 tok, `199.7 ms` @ 977 tok full-res), `bias_vl` MoE routing, Engram image-gate masking, and image-keyed prefix KV + vision embedding caching.
- **Multi-Turn CED Prefill & Prefix Caching:** Encoder-only + tail-128 decoder prefill works on both cold prompts and multi-turn cached follow-ups (`>256` new tokens), paired with zero-syscall radix-sorted `mmap` Engram lookups and automatic prefix KV snapshots.
- **OpenAI + Anthropic API & Embedded WebUI:** Serves `/v1/chat/completions` (SSE + images + parallel tool calls + `timings`), `/v1/responses`, `/v1/messages`, `/v1/models`, `/health`, `/props`, `/slots`, and the embedded llama.cpp WebUI at `/` (override with `--webui-dir <DIR>`).

## Measured M5 Ultra Results (`DeepSeek-V4.1-Flash-1214`, 40 Layers, `--turbo`)

| Workload | Throughput | Details |
|---|---:|---|
| **Cold Prefill (2K / 16K CED)** | **`2,864` / `3,528 tok/s`** | `691 ms` @ 2K (`+10.2%`), `4.44 s` @ 16K |
| **Warm Prefix Cache TTFT (2K / 16K)** | **`59.5` / `61.0 ms`** | `+12` new tokens on cached prefix |
| **Serial `M=1` Decode (Coding / 2K ctx)** | **`76.5` / `67.7 tok/s`** | `13.07 ms/tok` coding, `14.77 ms/tok` @ 2K |
| **Direct Coding (`T=0.0`, DSpark)** | **`140.9–151.5 tok/s`** | `3.56–4.27 tok/step` (`256 tok`) |
| **Reasoning (`T=0.0`, DSpark + Tree)** | **`121.5–128.6 tok/s`** | `2.94–3.24 tok/step` (`256 tok`) |
| **Stochastic Coding (`T=1.0, top_p=1.0`, Fused Gumbel-Max + Tree)** | **`145.1–153.8 tok/s`** | `4.00–4.13 tok/step` (`153.8` w/ `--safe-draft-k 204`) |
| **Stochastic Coding (`T=0.6, top_p=0.95`, Leviathan)** | **`118.9–128.5 tok/s`** | `2.72–3.12 tok/step` (`128.5` w/ `--safe-draft-k 204`) |
| **File Edit (`T=0.0` / `T=1.0`, `M<=128` BurstEdit)** | **`401.5` / `401.3 tok/s`** | `68.27 tok/step` (`94.9%` acc, `1024 tok`) |
| **Vision Encode (32L BF16 ViT + 3×3 Aligner, NAX FlashAttn)** | **`75.8 ms` / `199.7 ms`** | `728×420` (`192` tok) / `1582×1036` (`977` tok) |
| **Exact Parity (`--quant-dense --moe-quant qh25`)** | **`128 / 128` bit-exact** | `verify` serial `M=1` vs DSpark |
| **Memory Footprint (`--turbo`, 64K / 1M ctx)** | **`194 GiB` / `~205 GiB`** | vs `288 GiB` lossless (`-94 GiB`) |

## Quick Start
```bash
cargo build --release

# Recommended high-throughput mode with 1M context (~205 GiB RAM, WebUI at http://localhost:8080/):
./target/release/dsx-metal --ctx 1048576 --turbo serve --host 0.0.0.0 --port 8080

# With 0.59 MiB Runtime Unbound Switch (exposes both stock + -Uncensored in WebUI & /v1/models):
./target/release/dsx-metal --ctx 1048576 --turbo \
  --unbound /Users/lxe/models/dsv41-sidecars/002_unbound_svd_v1.safetensors \
  serve --host 0.0.0.0 --port 8080

# Lossless checkpoint mode (~288 GiB RAM at 64K ctx):
./target/release/dsx-metal --ctx 65536 serve --host 0.0.0.0 --port 8080

# Bit-exact verification & benchmark:
./target/release/dsx-metal --quant-dense --moe-quant qh25 verify --max-tokens 128
./target/release/dsx-metal --turbo bench --prompt-len 2048 --gen-tokens 256
```
