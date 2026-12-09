<p align="center">
  <img src="assets/openphoton-banner.jpg" alt="OpenPhoton — Pure-Rust PHOTON Architecture & Transformer-to-PHOTON Conversion" width="100%" />
</p>

# OpenPhoton (`v0.2.0`)

**OpenPhoton** is an open-source, **pure-Rust** end-to-end reimplementation of **PHOTON** (*Parallel Hierarchical Operation for Top-down Networks*), **Transformer-to-PHOTON model conversion**, and **TileKV** on-device KV-cache acceleration for Apple Silicon Metal GPUs.

- **PHOTON Paper:** *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687), ACL 2026)
- **TileKV Paper:** *Rearchitecting the KV Cache for On-CPU LLM Serving* ([arXiv:2612.12029](https://arxiv.org/abs/2612.12029), Yonsei University) — Engine-Native INT8 KV, Shared-Read Hit Attention, and Prefix-Split parallelism adapted for Apple Silicon unified memory.
- **Conversion Motivation:** Fujitsu Kozuchi PHOTON announcement (December 4, 2026) demonstrating ~10× long-context inference acceleration via open-weight Transformer-to-PHOTON conversion.

---

## Why PHOTON?

Standard autoregressive Transformers act as **horizontal token-by-token scanners**: every generated token reads an ever-growing global KV cache of length $T$, making long-context and multi-agent serving severely HBM-bandwidth bound.

**PHOTON** replaces flat horizontal scanning with a **vertical, multi-resolution hierarchy** ($`l \in \{1, \dots, L\}`$, chunk sizes $`C_l`$, cumulative compression $`C_{\le l} = \prod_{k=1}^l C_k`$):

1. **Bottom-Up Hierarchical Encoder** ($`\mathcal{E}_\theta^{(l)} = \mathcal{F}_\theta^{(l)} \circ \mathcal{C}_\theta^{(l)}`$):
   - **Context Chunker** $`\mathcal{C}_\theta^{(l)}`$ compresses $`C_l`$ lower-level states into one level-$`l`$ vector $`A_g^{(l)}`$.
   - **Context Encoder** $`\mathcal{F}_\theta^{(l)}`$ runs causal attention over the shortened stream of length $`M_l = T / C_{\le l}`$.
2. **Top-Down Hierarchical Decoder** ($`\mathcal{D}_\theta^{(l)} = \mathcal{G}_\theta^{(l)} \circ \mathcal{U}_\theta^{(l)}`$):
   - **Context Converter** $`\mathcal{U}_\theta^{(l)}`$ expands the *previous* coarse latent $`\hat{X}_{g-1}^{(l)}`$ into $`R_l`$ conditioning prefix vectors $`U_{g-1}^{(l)}`$.
   - **Chunk-Local Causal Decoder** $`\mathcal{G}_\theta^{(l)}`$ decodes each chunk autoregressively with attention span strictly bounded by $`R_l + C_l`$ (independent of $`T`$).
3. **Training Objective:**
   - $`\displaystyle \mathcal{L}_{\text{PHOTON}}(\theta) = \mathcal{L}_{\text{token}} + \alpha \sum_{l=1}^{L} \sum_{g=1}^{M_l} \left(1 - \cos\left(\hat{X}^{(l-1)}_{I_g^{(l)}},\, X^{(l-1)}_{I_g^{(l)}}\right)\right)`$
4. **Recursive Generation (`RecGen`):**
   - After a one-time hierarchical prefill, **only** the coarsest cache $`\mathrm{KV}^{(L)}`$ is retained.
   - At each meta-context step ($`C_{\le L}`$ tokens), the top-down decoder's bottleneck reconstruction $`\hat{X}^{(L-1)}`$ is re-chunked directly to update $`\mathrm{KV}^{(L)}`$, eliminating bottom-up re-encoding.

| Mode | Global KV Cache Size | Cumulative Global KV Reads | Local Decoder KV Span |
| :--- | :--- | :--- | :--- |
| Vanilla Transformer | $`\mathcal{O}(T)`$ | $`\mathcal{O}(T^2)`$ | — |
| PHOTON (`HierGen`) | $`\sum_{l=1}^L \mathcal{O}(T / C_{\le l})`$ | $`\sum_{l=1}^L \mathcal{O}((T / C_{\le l})^2)`$ | $`R_l + C_l`$ |
| PHOTON (`RecGen`) | $`\mathcal{O}(T / C_{\le L})`$ | $`\mathcal{O}((T / C_{\le L})^2)`$ | $`R_l + C_l`$ |

---

## Transformer-to-PHOTON Conversion (Research & Reimplementation)

OpenPhoton implements and benchmarks multiple conversion strategies to convert standard pretrained decoder-only Transformers into PHOTON models:

- **H1 — U-Net Split & Graft:** Partition pretrained $`N`$ layers into $`\mathcal{F}^{(l)}`$ and $`\mathcal{G}^{(l)}`$, graft manifold-preserving $`\mathcal{C}_\theta / \mathcal{U}_\theta`$ bridges, and run KL distillation + $`\mathcal{L}_{\text{rec}}`$ alignment.
- **H2 — Heavy Trunk + Thin Local Shell:** Keep ~100% of pretrained layers in the coarse global trunk $`\mathcal{F}^{(L)}`$ and distill a compact local decoder $`\mathcal{G}^{(1)}`$.
- **H3 — Attention-Only Hierarchical Surgery:** Keep FFN/MoE weights untouched while converting global attention sublayers to chunk-compressed KV attention and local layers to bounded windows.
- **H4 — Dynamic Semantic Chunking:** Content-adaptive boundary prediction with attentive pooling for variable-length semantic/code units.

---

## Quick Start (Pure Rust, Zero External Dependencies)

```bash
# Run full workspace test suite (autograd grad checks, strict causality, RecGen exactness, H1-H4 conversion)
cargo test --workspace

# Install CLI
cargo install --path crates/openphoton-cli

# Run the end-to-end demo (train PHOTON -> convert Baseline -> verify RecGen -> benchmark)
openphoton demo

# Individual CLI commands
openphoton train --steps 120 --out photon.opht
openphoton generate --checkpoint photon.opht --prompt "OpenPhoton is a " --max-tokens 32 --mode recgen
openphoton convert --strategy h1-multi --out converted.opht
openphoton generate --checkpoint converted.opht --prompt "OpenPhoton is a " --max-tokens 32 --mode recgen
openphoton verify-recgen
openphoton bench --prompt 512 --gen 128

# OpenAI-compatible inference server & prime-agent coupling
openphoton serve --port 8090 --chunk-sizes 4,4 --max-context 2048
openphoton prime-config --port 8090 --out prime-agent-models.json
openphoton agent-bench --concurrency 4 --prompt 1024 --gen 64 --chunk-sizes 4,4
```

### Live `prime-agent` + Metal GPU `SmolLM2-135M-Instruct` Results (`prompt=2048`, ~270 generated tokens, Apple M2 Pro)

Run live via `prime-agent --provider openphoton --model <id>` against `openphoton serve --port 8090` (loading real HuggingFace `safetensors` weights onto Apple Silicon Metal GPU):

| Model (`prime-agent` live, 135M Metal GPU) | Latency (s) | Throughput (tok/s) | Peak KV Cache | Gain vs. Baseline |
| :--- | ---: | ---: | ---: | :--- |
| `openphoton-baseline` (30L flat KV) | 21.64 | 12.99 | 107.32 MB | 1.00× |
| `openphoton-recgen` (24 bounded-local + 6 chunked-global + sinks) | **5.79** | **45.95** | **11.12 MB** | **3.74× faster · 9.65× less KV · 34.14× TPM** |

### Concurrent Multi-Agent HTTP Benchmark (`openphoton agent-bench --concurrency 4 --prompt 1024 --gen 64 --chunk-sizes 4,4`)

| Mode | Avg Latency (ms) | Throughput (tok/s) | Peak Global KV (B) | Cumulative KV Reads (B) | TPM (tok/s/KB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `openphoton-baseline` | 162.52 | 393.79 | 557,056 | 1,213,267,968 | 0.72 |
| `openphoton-hiergen` | 38.29 | 1,671.39 | 42,880 | 19,824,640 | 39.91 |
| `openphoton-recgen` | **36.39** (**4.47×**) | **1,758.73** | **8,576** (**64.96×**) | **1,369,088** (**886.19×**) | **210.00** (**290.10×**) |

---

## Rust Workspace Architecture

- `crates/openphoton-core` — Pure-Rust reverse-mode autograd `Tensor`, `Rng`, RMSNorm, RoPE, SwiGLU, GQA causal/bounded attention, losses (CE, KL, cosine distance, MSE), `KvCache` with telemetry, and `OPHT` binary checkpoints.
- `crates/openphoton-model` — `TransformerBlock`, `BaselineTransformer`, multi-level `PhotonModel` (`ContextChunker`, `ContextEncoder`, `ContextConverter`, `ContextDecoder`), `HierGen`, and `RecGen` with exactness verification.
- `crates/openphoton-train` — `ByteTokenizer`, `AdamW` with cosine LR warmup & grad clipping, and training loops for `BaselineTransformer` and `PhotonModel` ($`\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}`$).
- `crates/openphoton-convert` — Pretrained Transformer-to-PHOTON conversion (H1–H4) and two-stage KL + hidden + $`\mathcal{L}_{\text{rec}}`$ distillation.
- `crates/openphoton-metal` — Apple Silicon Metal GPU engine (`candle-metal-kernels` + `objc2-metal` + `safetensors` + `tokenizers`) running both HuggingFace Llama models (`SmolLM2-135M-Instruct`) and native pure-Rust **Looped `Qwen4-35B-A3B` (`STQ spec1-w15` + `pair1-w16-v1` + `MLX-8bit` + 51B Layer-1 PLE n-grams + 4-stream Hyper-Connections + 30 GDN + 10 Full-Attention with PHOTON KV compression + parallel 8-expert Switch-MoE + 3-pass `loop_adapter_mlx`)** with zero external servers.
- `crates/openphoton-serve` — Pure-Rust OpenAI-compatible HTTP/1.1 + live token-by-token SSE inference server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/metrics`) with OpenAI sampling, Qwen4 tool-calling, multi-turn prefix state caching, live TPM telemetry, and `prime-agent` provider config generation.
- `crates/openphoton-cli` — Unified CLI (`demo`, `train`, `generate`, `convert`, `convert-qwen4`, `verify-recgen`, `bench`, `serve`, `prime-config`, `agent-bench`).

### Native Metal GPU Production Serving (`Qwen4-35B-A3B` + PHOTON + TileKV, Apple M2 Pro)

```bash
cargo build --release -p openphoton-cli
OPENPHOTON_TOP_K=6 OPENPHOTON_PREFILL_TOP_K=4 ./target/release/openphoton serve \
  --port 8090 \
  --qwen4-dir ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw \
  --photon-shell models/qwen4-35b-looped-photon
```

- **Zero external servers:** loads STQ/MLX-8bit shards directly into Apple Silicon `StorageModeShared` Metal GPU memory (zero duplicate host RAM).
- **High-throughput Metal decode & prefill (Apple M2 Pro, 200 GB/s unified memory):**
  - **40L `M = 1` decode (`OPENPHOTON_TOP_K=6`, `OPENPHOTON_MOE_P_THRESH=0.90`):** **`33.9 tok/s`** (`29.52 ms/tok` all-time record; `backbone = 26.29 ms/tok`, `10x_Full = 6.47 ms/tok`, `40x_MoE = 17.53 ms/tok`) via Dynamic Probability-Mass MoE Routing (`k_min = 4`, cycle-1 GPU early-exit on skipped experts), 32-bit branchless funnel-shift STQ unpacking, 2-way MLP batch-unpack, fused GPU Hyper-Connections, and parallel Switch-MoE.
  - **Lossless Prompt-Lookup Speculative Decoding (`OPENPHOTON_SPEC_K=4`):** zero-cost suffix n-gram drafter (`n = 5, 4, 3`) + batched `verify_spec_batch_argmax_gpu` (`M = 1 + K`) + zero-upload GPU KV rollback (`gpu_dirty_from = pre_len`), delivering 100% bit-for-bit identical greedy output on code edits, tool calls, and JSON echoing.
  - **72L Looped batched prefill (`M = 256`):** **`117.1–120.7 tok/s`** (`2.12–2.19 s` per 256-token chunk) with Dynamic Probability-Mass MoE Routing (`cos = 1.000000` vs serial).
- **TileKV (`arXiv:2612.12029`) KV-Cache Architecture:**
  - **Engine-Native INT8 KV (`int8-g32`):** 32-dim simdgroup-scaled `i8 + f16` (`8.50 bits/val`, **`1.88×` smaller than FP16**, **`3.76×` smaller than FP32**), quantized inside `full_attn_qkv_rope_append` with zero extra dispatches and zero cross-simdgroup barriers.
  - **Shared-Read `B_q = 8` + Prefix-Split Hit Attention:** stacks `8` new tokens × `8` GQA heads (`64` query rows per TG) and auto-splits long cached prefixes across all 19 M2 Pro GPU cores — **`8.48×` faster** hit attention at `M = 8` (`12k` ctx: `11.90 ms -> 1.40 ms`) and **`5.15×` faster** at `M = 16`.
  - **Persistent `F_NOCACHE` `OPHTPFX4` Disk Prefix Cache:** zero-heap-RAM memory-mapped `sys_prefix_cache.bin` and `rolling_prefix_cache.bin` with dynamic-line hoisting, cutting warm fresh-session `prime-agent` prefill from `125.9 s -> 1.2 s`.
- **Pure-Rust Metal GPU `h2-coarse-ar` Distillation (`openphoton convert-qwen4`):**
  - Distills `Qwen4-35B-A3B` on `prime-agent` trace corpora using `candle-core` + `candle-nn` Metal GPU autograd, persistent `OPHTTC02` Top-16 teacher logit caches, Top-16 KL + 512-negative sampled-vocab CE + hidden/recursive consistency losses, empirical RMS scale matching, and `LocalChunkCache` AR decode.
- **Production `prime-agent` integration:** live token-by-token SSE streaming, OpenAI sampling (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `stop`), Qwen4 `<tool_call>` parsing, `<think></think>` reasoning effort routing, and `/v1/metrics` TileKV + prefix-cache telemetry.

---

## Status

See [PROGRESS.md](PROGRESS.md) for the full task-by-task development log.

---

## License

Licensed under the [BSD 4-Clause License](LICENSE) (`BSD-4-Clause`).
