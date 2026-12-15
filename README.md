# dsx-metal

Bare-metal Rust + Metal 4.1 NAX + ObjC++/C++/NEON inference engine for **DeepSeek-V4.1-Flash-1214** on **Apple M5 Ultra (512 GiB unified memory)**.

## Key Features
- **Lossless Default & On-GPU `--turbo` Quantization:** Runs 100% lossless checkpoint weights by default (native FP8 E4M3 dense, MXFP4 MoE experts, BF16 LM head, and direct raw-safetensors `mmap(MADV_RANDOM)` NVMe Engram). Pass `--turbo` (`--quant-dense --moe-quant qh25 --swift-k 0.90`) to quantize directly from staging to GPU private residency at load time (`44 s` cold load, `-94 GiB` RAM, zero extra disk storage):
  - **`QH4` (`4.50 bpw`) Dense + LM Head (`--quant-dense`):** Hadamard-32 rotated, 2-iter LS scale-refit Lloyd-Max Gaussian 4-bit quantization with single-cacheline 64-byte `Q4G_LUT[16]`, half-streamed `<56`-register decode GEMVs, Metal 4.1 NAX prefill GEMMs, and 4 fused `fwht32_lane4` RMSNorm/HC kernels (`-120` GPU barriers/step).
  - **`QH25` (`2.83 bpw` avg) Mixed-Precision MoE (`--moe-quant qh25`, or `--moe-quant qh2` for all-2bit):** Hadamard-32 rotated `QH2` (`2.50 bpw`) `w1`/`w3` decoded via 64-byte single-cacheline `Q2G_PAIR_H[16]` (`half2` pair LUT + `half4` dot, `938 GB/s` on M5 Ultra) with 128B/SG coalesced `uchar4` loads, paired with 4-byte-aligned `uint3`-packed `QH3` (`3.50 bpw`) `w2` using minimal-word loads + `Q3G_PAIR_H[64]` to preserve fluent prose and bug-free coding. Tiny 1.2 GiB 3-layer MTP MoE stays lossless MXFP4 to protect speculative acceptance.
  - **Verify-Consensus Singleton-Tail Swift Pruning (`--swift-k <f32>`):** Prunes low-confidence singleton tail experts (`rk >= 3` at `0.90`) while always retaining shared multi-token experts (`u_cnt >= 2`) for zero extra memory bandwidth during speculative verification.
- **Metal 4.1 NAX Kernels:** 80-core M5 Ultra FP8/BF16/MXFP4/`QH4`/`QH2`/`QH3` prefill GEMMs, 64-head 1-pass NAX CSA2 attention with inline inverse RoPE, 4-simdgroup (`TG=128`) decode GEMVs, and fused `wq_b + RoPE` / `moe_reduce + hc_post + rms + pre_norm`.
- **Adaptive DSpark + Tree + N-gram Decoding:** 3-layer DSpark MTP draft with 73,728-token shortlist, monotone online-calibrated expected-tok/s MoE bandwidth optimizer, 11-token lookback n-gram copy drafter, `flush_mtp_kv()`, and multi-turn prefix KV snapshots.
- **Embedded llama.cpp WebUI & Official `1214` API:** Vendored `deepseek-recipe` serving OpenAI `/v1/chat/completions` (SSE + parallel tool calling + llama.cpp `timings` tok/s readout), `/v1/responses`, Anthropic `/v1/messages`, `/v1/models`, `/health`, `/props`, and live `/slots` telemetry, plus the embedded llama.cpp chat WebUI at `/` (with optional `--webui-dir <DIR>` override).

## Measured M5 Ultra Results (`DeepSeek-V4.1-Flash-1214`, 40 Layers)

### Synthetic 40-Layer Benchmark (`bench --prompt-len 2048 --gen-tokens 384`)

| Mode | Pinned RAM | 2K Prefill | Warm TTFT | Coding M=1 | Direct Coding (DSpark) | Quality |
|---|---:|---:|---:|---:|---:|---|
| **Lossless (default)** | `287.44 GiB` | `2,821.6 tok/s` | `81.0 ms` | `51.9 tok/s` (`19.25 ms`) | `100.0 tok/s` (`3.59 tok/step`) | Exact lossless |
| **`--quant-dense` (`QH4`)** | `283.16 GiB` | `2,688.8 tok/s` | `75.8 ms` | `70.4 tok/s` (`14.20 ms`, `1.36x`) | `115.5 tok/s` (`4.17 tok/step`) | Near-lossless |
| **`--turbo` (`QH4 + QH25 + Swift 0.90`)** | **`193.51 GiB`** | **`3,108.0 tok/s`** | **`57.6 ms`** | **`87.5 tok/s` (`11.43 ms`, `1.69x`)** | **`145.6 tok/s` (`149.4 tok/s` verify)** | **100% fluent & clean code** |
| `--quant-dense --moe-quant qh2 --swift-k 0.72` | `172.42 GiB` | `3,108.7 tok/s` | `57.7 ms` | `86.6 tok/s` (`11.55 ms`) | `147.7 tok/s` | Experimental (`w2` 2-bit clips prose) |

### Real-World 2-Turn 60fps Pi Buckyball Benchmark (`:low` thinking, 64K ctx)

| Metric | Lossless (`bucky_report_low.json`) | `--turbo` (`bucky_report_turbo_low.json`) | Delta |
|---|---:|---:|---:|
| Wired RAM (64K ctx) | `287.98 GiB` | **`194.06 GiB`** | **`-93.9 GiB`** |
| Turn 1 Wall Time (write + verify `bucky.py`) | `151.75 s` | **`66.54 s`** | **`2.28x faster`** |
| Total 2-Turn Wall Time | `271.71 s` | **`225.03 s`** | **`-46.7 s`** |
| Turn 1 Last Decode TPS | `81.2 tok/s` | **`104.7 tok/s`** | **`+28.9%`** |
| Turn 2 Last Decode TPS | `83.1 tok/s` | **`119.9 tok/s`** | **`+44.3%`** |
| Median Decode TPS | `104.7 tok/s` | **`111.6 tok/s`** | `+6.6%` |
| Peak Decode TPS | `187.2 tok/s` | **`245.7 tok/s`** | **`+31.3%`** |
| Prefix Cache Hit Rate | `99.7%` | **`99.6%`** | Parity |

## Quick Start
```bash
cargo build --release

# Recommended high-throughput mode with 1M context (~205 GiB RAM, WebUI at http://localhost:8080/):
./target/release/dsx-metal --ctx 1048576 --turbo serve --host 0.0.0.0 --port 8080

# 100% lossless mode (~288 GiB RAM at 64K ctx):
./target/release/dsx-metal --ctx 65536 serve --host 0.0.0.0 --port 8080
```
