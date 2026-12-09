# AGENTS.md — OpenPhoton Engineering Guide

## Project Overview

**OpenPhoton** is an open-source, **100% Rust** end-to-end reimplementation of **PHOTON** (*Parallel Hierarchical Operation for Top-down Networks*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) and **Transformer-to-PHOTON model conversion** (inspired by Fujitsu's December 4, 2026 announcement).

Every component—tensor/compute backend, tokenizer/data pipeline, model architecture, training loop, distillation/conversion pipeline, inference engine (`HierGen` & `RecGen`), and benchmarking CLI—is implemented in **Rust only**.

---

## Core Engineering Rules

1. **Rust Only:**
   - All source code, tests, benchmarks, scripts, and tooling must be written in Rust (`Cargo` workspace).
   - Do **not** introduce Python, PyTorch, C++, or shell-script glue for core functionality.
   - Prefer safe, idiomatic Rust. Any `unsafe` code (e.g., SIMD or FFI to GPU drivers if ever needed) must be isolated, documented with `// SAFETY:` invariants, and covered by unit tests.
2. **Update `README.md`, Docs, and `PROGRESS.md` After Every Task:**
   - Immediately after finishing each task:
     - Update `README.md` (and any affected documentation) whenever features, CLI flags, architecture, benchmarks, or version numbers change.
     - Append/update `PROGRESS.md` with:
       - Date & task title
       - What was implemented / changed
       - Verification commands run and their results
       - Next planned task(s)
3. **Commit and Push After Every Task:**
   - Create a clean, atomic git commit after completing each task (including `README.md`, docs, and `PROGRESS.md` updates), then `git push` to the remote (`origin/main`).
   - Use conventional commit prefixes: `docs:`, `feat:`, `fix:`, `test:`, `perf:`, `refactor:`, `chore:`.
4. **Verification Gate (for all code tasks):**
   - Before committing Rust code, run:
     - `cargo fmt --check`
     - `cargo clippy --workspace --all-targets -- -D warnings`
     - `cargo test --workspace`
5. **Performance Regression Gate (for `openphoton-metal` / `openphoton-serve` optimizations):**
   - Correctness parity (`max_diff < 0.05`) is **never** sufficient on its own for a performance task.
   - Before and after every optimization batch (every phase/commit touching `kernels.metal`, `metal_gpu.rs`, `qwen4.rs`, or `qwen4_gpu.rs`), stop any running `openphoton serve` daemon (to prevent 32 GB unified RAM swap) and measure `diag_decode_profile_40l` (`OPENPHOTON_TOP_K=6`) and `diag_qwen4_batched_prefill_parity`.
   - **Never commit a net decode-speed regression.** If `ms/tok` increases relative to the baseline commit, immediately bisect/isolate and revert the regressing change before moving on.
   - After committing performance changes, rebuild `--release`, restart the `openphoton serve` daemon on port `8090`, and verify live throughput and accuracy in `prime-agent` (`NO_PROXY='*'`).

---

## Target Cargo Workspace Layout

```text
openphoton/
├── Cargo.toml                 # Workspace root
├── AGENTS.md                  # Agent & contributor rules
├── README.md                  # Architecture, math, usage
├── PROGRESS.md                # Living progress log (updated every task)
└── crates/
    ├── openphoton-core/       # Tensor ops, autograd, RMSNorm, RoPE, SwiGLU, Attention, KV-cache
    ├── openphoton-model/      # PHOTON architecture: Chunker, Encoder, Converter, Decoder, HierGen, RecGen
    ├── openphoton-train/      # Training loop, L_token + alpha * L_rec, AdamW, LR schedules, checkpoints
    ├── openphoton-convert/    # Transformer-to-PHOTON conversion (H1–H4), KL distillation, alignment
    └── openphoton-cli/        # CLI: train, generate, convert, bench, verify-recgen
```

---

## Mathematical & Architectural Invariants

Every implementation change in `openphoton-model` and `openphoton-convert` must preserve and test these invariants:

1. **Strict Causality:**
   - At level $l$, chunk $g$ of the decoder $\mathcal{D}_\theta^{(l)}$ conditions **only** on the *previous* coarse latent $\hat{X}_{g-1}^{(l)}$ (with learned start latent $\hat{X}_0^{(l)}$) and preceding positions within chunk $g$.
   - Perturbing any token $t_k$ must produce **zero** change in logits for all positions $i < k$.
2. **Bounded Local Attention:**
   - Each local decoder $\mathcal{G}_\theta^{(l)}$ has attention span strictly bounded by $R_l + C_l$, independent of total sequence length $T$.
   - Local KV caches are discarded at chunk boundaries.
3. **Bottleneck Recursive Consistency & RecGen Exactness:**
   - Under `RecGen`, only the coarsest KV cache $\mathrm{KV}^{(L)}$ (length $T / C_{\le L}$) persists across meta-context steps.
   - When $\hat{X}^{(L-1)} = X^{(L-1)}$, `RecGen` must produce bit-for-bit (within floating-point tolerance) identical outputs to `HierGen` with full bottom-up re-encoding.
4. **Objective Fidelity:**
   - $\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$, where $\mathcal{L}_{\text{rec}}$ is the mean cosine distance $1 - \cos(\hat{X}^{(l-1)}, X^{(l-1)})$ summed across levels $l \in \{1, \dots, L\}$.
5. **Conversion Hypotheses Coverage:**
   - `openphoton-convert` should support pluggable conversion strategies corresponding to:
     - **H1:** Layer-Partitioned Weight Transplantation ("U-Net Split & Graft") + KL & $\mathcal{L}_{\text{rec}}$ distillation.
     - **H2:** Frozen/Heavy Trunk + Newly Trained Thin Local Decoder Shell.
     - **H3:** Selective Attention-Only Hierarchical Surgery (Hybrid Local/Global).
     - **H4:** Content-Adaptive / Dynamic Semantic Boundary Chunking.
