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

## Planned Rust Workspace Architecture

- `crates/openphoton-core` — Pure-Rust tensor/compute primitives, RMSNorm, RoPE, SwiGLU, Attention, KV cache.
- `crates/openphoton-model` — PHOTON encoder/decoder hierarchy, `HierGen`, `RecGen`, and baseline Transformer for A/B comparison.
- `crates/openphoton-train` — Scratch training ($\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$), AdamW, checkpointing.
- `crates/openphoton-convert` — Pretrained Transformer-to-PHOTON conversion (H1–H4), KL distillation, recursive consistency tuning.
- `crates/openphoton-cli` — Unified CLI for training, conversion, generation, verification, and roofline benchmarking.

---

## Status

See [PROGRESS.md](PROGRESS.md) for the live task-by-task log and roadmap.
