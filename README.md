<p align="center">
  <img src="assets/openphoton-banner.jpg" alt="OpenPhoton — Pure-Rust PHOTON Architecture & Transformer-to-PHOTON Conversion" width="100%" />
</p>

# OpenPhoton

**OpenPhoton** is an open-source, **pure-Rust** end-to-end reimplementation of **PHOTON** (*Parallel Hierarchical Operation for Top-down Networks*) and **Transformer-to-PHOTON model conversion**.

- **Paper:** *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687), ACL 2026)
- **Conversion Motivation:** Fujitsu Kozuchi PHOTON announcement (December 4, 2026) demonstrating ~10× long-context inference acceleration via open-weight Transformer-to-PHOTON conversion.

---

## Why PHOTON?

Standard autoregressive Transformers act as **horizontal token-by-token scanners**: every generated token reads an ever-growing global KV cache of length $T$, making long-context and multi-agent serving severely HBM-bandwidth bound.

**PHOTON** replaces flat horizontal scanning with a **vertical, multi-resolution hierarchy** ($l \in \{1, \dots, L\}$, chunk sizes $C_l$, cumulative compression $C_{\le l} = \prod_{k=1}^l C_k$):

1. **Bottom-Up Hierarchical Encoder** ($\mathcal{E}_\theta^{(l)} = \mathcal{F}_\theta^{(l)} \circ \mathcal{C}_\theta^{(l)}$):
   - **Context Chunker** $\mathcal{C}_\theta^{(l)}$ compresses $C_l$ lower-level states into one level-$l$ vector $A_g^{(l)}$.
   - **Context Encoder** $\mathcal{F}_\theta^{(l)}$ runs causal attention over the shortened stream of length $M_l = T / C_{\le l}$.
2. **Top-Down Hierarchical Decoder** ($\mathcal{D}_\theta^{(l)} = \mathcal{G}_\theta^{(l)} \circ \mathcal{U}_\theta^{(l)}$):
   - **Context Converter** $\mathcal{U}_\theta^{(l)}$ expands the *previous* coarse latent $\hat{X}_{g-1}^{(l)}$ into $R_l$ conditioning prefix vectors $U_{g-1}^{(l)}$.
   - **Chunk-Local Causal Decoder** $\mathcal{G}_\theta^{(l)}$ decodes each chunk autoregressively with attention span strictly bounded by $R_l + C_l$ (independent of $T$).
3. **Training Objective:**
   $$\mathcal{L}_{\text{PHOTON}}(\theta) = \mathcal{L}_{\text{token}} + \alpha \sum_{l=1}^{L} \sum_{g=1}^{M_l} \Big(1 - \cos\!\big(\hat{X}^{(l-1)}_{I_g^{(l)}},\, X^{(l-1)}_{I_g^{(l)}}\big)\Big)$$
4. **Recursive Generation (`RecGen`):**
   - After a one-time hierarchical prefill, **only** the coarsest cache $\mathrm{KV}^{(L)}$ is retained.
   - At each meta-context step ($C_{\le L}$ tokens), the top-down decoder's bottleneck reconstruction $\hat{X}^{(L-1)}$ is re-chunked directly to update $\mathrm{KV}^{(L)}$, eliminating bottom-up re-encoding.

| Mode | Global KV Cache Size | Cumulative Global KV Reads | Local Decoder KV Span |
| :--- | :--- | :--- | :--- |
| Vanilla Transformer | $\mathcal{O}(T)$ | $\mathcal{O}(T^2)$ | — |
| PHOTON (`HierGen`) | $\sum_{l=1}^L \mathcal{O}(T / C_{\le l})$ | $\sum_{l=1}^L \mathcal{O}((T / C_{\le l})^2)$ | $R_l + C_l$ |
| PHOTON (`RecGen`) | $\mathcal{O}(T / C_{\le L})$ | $\mathcal{O}((T / C_{\le L})^2)$ | $R_l + C_l$ |

---

## Transformer-to-PHOTON Conversion (Research & Reimplementation)

OpenPhoton implements and benchmarks multiple conversion strategies to convert standard pretrained decoder-only Transformers into PHOTON models:

- **H1 — U-Net Split & Graft:** Partition pretrained $N$ layers into $\mathcal{F}^{(l)}$ and $\mathcal{G}^{(l)}$, graft manifold-preserving $\mathcal{C}_\theta / \mathcal{U}_\theta$ bridges, and run KL distillation + $\mathcal{L}_{\text{rec}}$ alignment.
- **H2 — Heavy Trunk + Thin Local Shell:** Keep ~100% of pretrained layers in the coarse global trunk $\mathcal{F}^{(L)}$ and distill a compact local decoder $\mathcal{G}^{(1)}$.
- **H3 — Attention-Only Hierarchical Surgery:** Keep FFN/MoE weights untouched while converting global attention sublayers to chunk-compressed KV attention and local layers to bounded windows.
- **H4 — Dynamic Semantic Chunking:** Content-adaptive boundary prediction with attentive pooling for variable-length semantic/code units.

---

## Quick Start (Pure Rust, Zero External Dependencies)

```bash
# Run full workspace test suite (autograd grad checks, strict causality, RecGen exactness, H1-H4 conversion)
cargo test --workspace

# Run the end-to-end MVP demo (train PHOTON -> convert Baseline -> verify RecGen -> benchmark)
cargo run --release --bin openphoton -- demo

# Individual CLI commands
cargo run --release --bin openphoton -- train --steps 120 --out photon.opht
cargo run --release --bin openphoton -- generate --checkpoint photon.opht --prompt "OpenPhoton is a " --max-tokens 32 --mode recgen
cargo run --release --bin openphoton -- convert --strategy h1-multi --out converted.opht
cargo run --release --bin openphoton -- generate --checkpoint converted.opht --prompt "OpenPhoton is a " --max-tokens 32 --mode recgen
cargo run --release --bin openphoton -- verify-recgen
cargo run --release --bin openphoton -- bench --prompt 512 --gen 128

# OpenAI-compatible inference server & prime-agent coupling
cargo run --release --bin openphoton -- serve --port 8090 --chunk-sizes 4,4 --max-context 2048
cargo run --release --bin openphoton -- prime-config --port 8090 --out prime-agent-models.json
cargo run --release --bin openphoton -- agent-bench --concurrency 4 --prompt 1024 --gen 64 --chunk-sizes 4,4
```

### Live `prime-agent` + OpenPhoton Server Results (`prompt=2048`, `gen=128`, 4L Baseline vs. 4L PHOTON $L=2, C=[4,4]$)

Run live via `prime-agent --offline --provider openphoton --model <id> -p "..."` against `openphoton serve` (SSE streaming `/v1/chat/completions`):

| Model (`prime-agent` live) | Latency (ms) | Peak Global KV (B) | Cumulative KV Reads (B) | Gain vs. Baseline |
| :--- | ---: | ---: | ---: | :--- |
| `openphoton-baseline` | 466.24 | 1,114,112 | 1,212,710,912 | 1.00× |
| `openphoton-recgen` | **57.79** | **17,280** | **1,276,416** | **8.07× faster · 64.5× less KV · 950× fewer KV reads · ~520× TPM** |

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
- `crates/openphoton-train` — `ByteTokenizer`, `AdamW` with cosine LR warmup & grad clipping, and training loops for `BaselineTransformer` and `PhotonModel` ($\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$).
- `crates/openphoton-convert` — Pretrained Transformer-to-PHOTON conversion (H1–H4) and two-stage KL + hidden + $\mathcal{L}_{\text{rec}}$ distillation.
- `crates/openphoton-serve` — Pure-Rust OpenAI-compatible HTTP/1.1 + SSE inference server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/metrics`) with live TPM telemetry and `prime-agent` provider config generation.
- `crates/openphoton-cli` — Unified CLI (`demo`, `train`, `generate`, `convert`, `verify-recgen`, `bench`, `serve`, `prime-config`, `agent-bench`).

---

## Status

MVP complete! See [PROGRESS.md](PROGRESS.md) for the full task-by-task log.
