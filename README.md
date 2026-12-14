# dsx-metal

Bare-metal Rust + Metal 4.1 NAX + ObjC++/C++/NEON inference engine for **DeepSeek-V4.1-Flash-1214** on **Apple M5 Ultra (512 GiB unified memory)**.

## Key Features
- **100% Lossless Checkpoint Execution:** Native FP8 E4M3 dense projections, MXFP4 MoE experts (384 routed top-6 + 128 MTP top-3), BF16 LM head, and direct zero-conversion raw-safetensors `mmap(MADV_RANDOM)` + 64-way radix-deduped NVMe Engram (L1/L14 staggered via `MTLSharedEvent`).
- **Metal 4.1 NAX Kernels:** 80-core M5 Ultra FP8/BF16/MXFP4 prefill GEMMs (`64x128`, `64x64`, concurrent `BM=32 + BM=16` grouped MoE), 64-head 1-pass NAX CSA2 attention with inline inverse RoPE, 4-simdgroup (`TG=128`) pure-FP32 `uchar4` + constant LUT decode GEMVs, and fused `wq_b + RoPE` / `moe_reduce + hc_post + rms + pre_norm`.
- **Adaptive DSpark + Tree + N-gram Decoding:** 3-layer DSpark MTP draft with 73,728-token shortlist, online-calibrated expected-tok/s MoE bandwidth optimizer, `flush_mtp_kv()` for continuous MTP KV across rolling n-gram drafts, and multi-turn prefix KV snapshots.
- **Official `1214` API Compatibility:** Vendored `deepseek-recipe` serving OpenAI `/v1/chat/completions` (SSE + parallel tool calling), `/v1/responses`, Anthropic `/v1/messages`, `/v1/models`, `/health`, and live `/slots` telemetry.

## Measured M5 Ultra Results (`DeepSeek-V4.1-Flash-1214`, 64K Context)
- **Cold Load & Residency Pinning (`287.98 GiB`):** `45.5 s`
- **4K Cold Prefill (`3,930 tok`, CED=true):** `3,313.3 tok/s` (`1,186.1 ms`)
- **Warm Prefix Cache TTFT (`3,930` cached + `12` new):** `81.0 ms` (`99.7%` cache hit in Pi multi-turn)
- **Serial M=1 Decode:** `51.0 tok/s` (`945 GB/s` LM head bandwidth)
- **DSpark + Tree + N-gram Decode:** `101.0–111.0 tok/s` direct/tool-call (`104.7 tok/s` median / `187.2 tok/s` peak in Pi 2-turn Buckyball bench across 23K tokens)

## Quick Start
```bash
cargo build --release
./target/release/dsx-metal --ctx 65536 serve --host 0.0.0.0 --port 8080
```
