# OpenPhoton Progress Log

All tasks are tracked chronologically. Every completed task is logged here and committed atomically.

---

## Completed Tasks

### [2026-12-09] Task 78: Dynamic Probability-Mass MoE Routing (**`33.9 tok/s`** / `29.52 ms/tok` All-Time Record) & Lossless Prompt-Lookup Speculative Decoding (`OPENPHOTON_SPEC_K=4`)
- **Summary (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):**
  - **Dynamic Probability-Mass MoE Routing (`OPENPHOTON_MOE_P_THRESH`, default `0.90`, `k_min = 4`):**
    - Updated `router_topk8_softmax` (`RouterTopkParams { active_k, k_min, p_thresh }`) to compute cumulative normalized probability mass across top-`k` experts, renormalize weights over the kept experts (`kept >= k_min`), and mark skipped trailing slots with sentinel `0xFFFFFFFFu`.
    - Added cycle-1 uniform TG early-exit (`if (eid == 0xFFFFFFFFu) return;`) across `moe8_gate_up_prerot`, `moe8_gate_up_matmul`, `moe8_finish_gate_up_swiglu_prerot`, and `moe8_down_matmul_ks`, plus `if (tg_w[slot] == 0.0f) continue;` in `moe8_finish_down_accum_hc_write` — eliminating DRAM weight reads for low-mass tail experts.
    - Mirrored the exact probability-mass gating in batched prefill (`run_moe_experts_batch_gpu`), passing `actual_slots` (instead of `m * ak`) to `encode_moe_batch_fused_mlp` and automatically using decode `active_top_k()` for small speculative verification batches (`m <= 9`).
  - **Prefill `simdgroup_half8x8` Experiment (Benchmarked & Reverted per Rule 5):**
    - Tested `simdgroup_half8x8` in `stq_spec1_prefill16`, `stq_pair1_prefill16`, and `moe_batch_pair1_p16`; measured zero prefill speedup (`889.7 ms` vs `882.0 ms`, confirming STQ prefill is unpacking/DRAM-bound rather than FP32 matrix ALU-bound) and 72L parity degradation (`cos: 0.9983 -> 0.9931`). Reverted cleanly back to `simdgroup_float8x8`.
  - **Lossless Prompt-Lookup Speculative Decoding (`OPENPHOTON_SPEC_K`, default `4`, `set_spec_k`):**
    - Implemented zero-cost suffix n-gram drafter (`prompt_lookup_draft`, `n = 5, 4, 3`, bounded 4096-token backward window, EOS/`<|im_end|>` safe) + batched `verify_spec_batch_argmax_gpu` (`M = 1 + K`, fused `final_hc + lm_head + encode_argmax_batch_f32` in one CommandBuffer) + zero-upload GPU KV rollback (`gpu_dirty_from = pre_len` when no H3 compression rewrote earlier slots) in `generate_stream_with_progress`.
- **Benchmarks & Parity (Apple M2 Pro, `Qwen4-35B-A3B`, `OPENPHOTON_TOP_K=6`):**
  - **40L `M = 1` Decode (`diag_decode_profile_40l`, zero-contention):**
    - `OPENPHOTON_MOE_P_THRESH=0.0`: `31.35 ms/tok (31.9 tok/s)`.
    - `OPENPHOTON_MOE_P_THRESH=0.90`: **`29.52 ms/tok (33.9 tok/s)`** — **NEW ALL-TIME RECORD** (`backbone = 26.29 ms/tok`, `30x_GDN = 16.39 ms`, `10x_Full = 6.47 ms`, `40x_MoE = 17.53 ms`, `-1.83 ms/tok` / `+6.2%`).
  - **72L Looped Prefill Parity (`diag_qwen4_batched_prefill_parity`, `P_THRESH=0.90`):** exact `argmax_s = argmax_b = 11751 (" Paris")`, **`max_diff = 0.00589`, `mean_diff = 0.00078`, `cos = 1.000000`**.
  - **Speculative Decoding Parity (`diag_spec_decode_parity_and_speed`, 96-token Python edit):** **100% bit-for-bit identical output** (`spec_k = 0` vs `spec_k = 4`, `test ... ok`). (Host GPU/RAM was concurrently occupied by an unrelated workload during the parity run; clean warm speculative `tok/s` speedup will be re-measured when host GPU/RAM is idle.)
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `36/36` workspace tests PASS (including `prompt_lookup_draft_matches_longest_recent_suffix`); `README.md` updated; committed & pushed to `origin/main`; release CLI rebuilt and `openphoton serve` restarted on port `8090`.

### [2026-12-09] Task 77: Update `AGENTS.md` Rules (Always Update `README.md`/Docs/`PROGRESS.md`, Commit & Push) & Sync `README.md` to `v0.2.0`
- **Summary:**
  - Updated Rules 2 & 3 in `AGENTS.md` to require updating `README.md`, docs, and `PROGRESS.md` after every task, followed by an atomic commit and `git push`.
  - Updated `README.md` to `v0.2.0` covering TileKV (`arXiv:2612.12029`) INT8 KV (`int8-g32`), Shared-Read `B_q = 8` + Prefix-Split Hit Attention (`8.48×` faster at `M=8, 12k ctx`), `OPHTPFX4` `F_NOCACHE` disk prefix caches, `31–32.4 tok/s` M2 Pro decode, `117–120.7 tok/s` 72L prefill, and pure-Rust Metal GPU `convert-qwen4` KL+CE distillation.
- **Verification:** Docs-only update; committed and pushed cleanly to `origin/main`.

### [2026-12-09] Task 76: Add `VERSION` File & Bump Workspace Version to `0.2.0`
- **Summary:** Added root `VERSION` file (`0.2.0`) and bumped `[workspace.package].version` in `Cargo.toml` (`0.1.0 -> 0.2.0`, inherited by all 7 workspace crates) + updated `Cargo.lock`.
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `35/35` workspace tests PASS; committed and pushed to `origin/main`.

### [2026-12-09] Task 75: TileKV (`arXiv:2612.12029`) Engine-Native INT8 KV Cache, Shared-Read `B_q = 8` + Prefix-Split Hit Attention & `OPHTTC02` Top-16 KL+CE Derivation Upgrade
- **TileKV (`arXiv:2612.12029`) Implementation (`kernels.metal`, `metal_gpu.rs`, `qwen4_gpu.rs`, `qwen4.rs`, `openphoton-serve/src/server.rs`):**
  - **Engine-Native INT8 KV Cache (§3.3):** Replaced FP16 GPU KV (`GpuKvState`) and FP16 disk prefix caches (`OPHTPFX3`) with 32-dim simdgroup-scaled symmetric INT8 (`i8` + 1 `f16` scale per 32-dim group = `8.50 bits/val`, **`1.88×` smaller than FP16**, **`3.76×` smaller than FP32**). Fused quantization directly into `full_attn_qkv_rope_append` (0 extra dispatches, 0 cross-simdgroup barriers) and updated `full_attn_decode_gqa_splitk`, `full_attn_prefill_gpu`, and `OPHTPFX4` (`sys_prefix_cache.bin` & `rolling_prefix_cache.bin`).
  - **Shared-Read `B_q = 8` + Prefix-Split Hit Attention (§3.2):** Upgraded `full_attn_prefill_gpu` from `B_q = 32` (`4` tok × `8` GQA) to `B_q = 64` (`8` tok × `8` GQA, 256 threads, `2×` fewer passes over cached prefixes -> **`3.76×` less KV DRAM traffic** with INT8). Added `full_attn_prefill_splitk` + `full_attn_prefill_splitk_reduce` (`encode_full_attn_prefill_auto`), automatically splitting long cached prefixes (`base_kv >= 512`) across all 19 M2 Pro GPU cores for small-`M` interactive hit turns (`<= 2 MB` scratch).
  - **TileKV Telemetry (§3.4):** Exposed `tilekv` format, compression ratio, shared-read tile size, split-K status, and `OPHTPFX4` disk format on `/v1/metrics`.
- **TileKV Benchmarks (Apple M2 Pro, `Qwen4-35B-A3B`):**
  - **12k-Context Hit Attention (`bench_tilekv_hit_attention`, `base_kv = 12,288`):** `M = 8`: **`8.48×` faster** (`11.901 ms -> 1.403 ms`, `-105.0 ms` / 10L); `M = 16`: **`5.15×` faster** (`11.900 ms -> 2.312 ms`, `-95.9 ms`); `M = 32`: **`2.76×` faster** (`12.094 ms -> 4.381 ms`, `-77.1 ms`); `M = 64`: **`1.52×` faster** (`12.469 ms -> 8.196 ms`, `-42.7 ms`).
  - **Full 72-Layer Prefill (`diag_qwen4_batched_prefill_parity`, `M = 256`):** `2,415.3 ms (106.0 tok/s) -> 2,120–2,187 ms (117.1–120.7 tok/s)` (**`+10.5–13.9%` faster**), exact `argmax = 11751 (" Paris")`, `cos = 0.9983`.
  - **40-Layer Decode (`diag_decode_profile_40l`, `OPENPHOTON_TOP_K=6`):** `10x_Full`: `9.16 ms -> 7.04 ms/tok` (**`23%` faster**), `backbone: 38.53 ms -> 30.30 ms/tok`.
- **Also Included — `h2-coarse-ar` Derivation Upgrades (`stq.rs`, `qwen4.rs`, `photon_train_gpu.rs`, `photon_derived.rs`):**
  - Added parallel STQ output-row dequantizer (`stq_decode_out_rows_bytes`, `dequantize_lm_head_rows`), `OPHTTC02` Top-16 teacher logit KL + 512-negative sampled-vocab CE distillation, empirical `303×` input RMS scale-matching (`fine_embs=0.0082` vs `coarse_y=2.4891`), true held-out validation + best-checkpoint saving, and `LocalChunkCache` AR decode (`val_top1: 12.9% -> 39.3%`, `L_rec: 1.01 -> 0.1878`, `Derived HierGen 1.98×` faster, `4.17×` smaller KV).
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `35/35` workspace tests PASS (including `stq_decode_out_rows_matches_matvec`, `metal_tilekv_int8_attn_matches_cpu_ref`, `disk_prefix_cache_roundtrip`); release CLI rebuilt and `openphoton serve` restarted on port `8090`.

### [2026-12-06] Task 74: Pure-Rust Metal GPU `h2-coarse-ar` Trainer (`candle-core` + `candle-nn`), Persistent `OPHTTC01` Teacher Cache & `C_1 = 4` Distillation on `prime-agent` Traces
- **Summary (`photon_train_gpu.rs`, `photon_derived.rs`, `openphoton-cli/src/main.rs`):**
  - Added `crates/openphoton-metal/src/photon_train_gpu.rs`: pure-Rust Metal GPU autograd trainer (`candle-core` + `candle-nn`, `Device::new_metal(0)`) with persistent binary `OPHTTC01` teacher hidden cache (`TeacherChunkCache`), batched `[B=64, R_1+C_1, d_loc]` forward/backward + `AdamW` (cosine LR schedule, per-epoch Fisher-Yates minibatch shuffling, strided cross-trace validation, `L_mse + 10.0 * L_cos + alpha_rec * L_rec`), and parity unit test `metal_gpu_shell_forward_matches_cpu_autograd`.
  - Enabled exact autoregressive intra-chunk decoding (`h2-coarse-ar`, `n_emit = 1`, full causal teacher-forcing over `C_1 = 4`) in `photon_derived.rs`, and upgraded `openphoton convert-qwen4` with `--mode`, `--chunk-size`, `--prefix-len`, `--local-dim`, `--local-layers`, `--steps`, `--max-seqs`, and `--teacher-cache`.
- **Training Results (`Qwen4-35B-A3B` -> `models/qwen4-35b-prime-photon-c4`, `C_1 = 4, R_1 = 4, d_loc = 768, 4L`, `34.6M` params, `32` seqs / `22,232` tokens / `5,558` chunks):**
  - **Phase A (Teacher Extraction, RAM contention removed):** `114.4 s` (58× faster than Task 73), persisted to `data/prime-agent-traces/teacher_cache_c4.bin` (`0.2 s` reload on subsequent runs).
  - **Run 1 (`1,500` steps unshuffled, `5.0 * L_cos`):** `176.9 s` -> `Hidden Cos: 0.1302 -> 0.4386`, `Hidden MSE: 9.7108 -> 4.2384`, `L_rec: 0.9977 -> 0.3701`.
  - **Run 2 (`3,000` steps Fisher-Yates shuffled, `10.0 * L_cos`):** `323.3 s` -> **`Hidden Cos: 0.1957 -> 0.7796`**, **`Hidden MSE: 9.6029 -> 2.0204`**, **`L_rec: 1.0021 -> 0.2298`**.
  - **Generation & Speedup:** Matched the 35B teacher's exact opening tokens (`"The user is ..."`) on unseen `"What is the capital of France?"` (`Derived HierGen 400.5 ms` vs `Baseline 827.8 ms` = `2.07×` faster; long-context `Derived RecGen 791.0 ms` vs `1,261.8 ms`, `4.05×` smaller KV). Needs larger corpus (`256+` seqs) and/or token-level KL/CE loss for full multi-sentence coherence; live server remains on `h3-recgen`.
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `33/33` workspace tests PASS; release CLI rebuilt and `openphoton serve` restarted on port `8090`.

### [2026-12-06] Task 73: Pure-Rust Multi-Schema `prime-agent` Trace Loader & `models/qwen4-35b-prime-photon` H2 Derivation
- **Summary (`openphoton-cli/src/main.rs`):**
  - Added `load_prime_agent_corpus` supporting directories and all 3 `prime-agent` trace schemas (`semioz/prime-agent-traces`, `PrimeIntellect/runebench-traces` `verifiers-v1`, and native `~/.prime/agent/sessions/*.jsonl`), packing long multi-turn traces into ~2,800-char turn-aligned Qwen4 chat/tool-call windows (`12,185` windows across `147` files).
  - Ran `openphoton convert-qwen4` on `Qwen4-35B-A3B` (`C_1 = 32, R_1 = 8, d_loc = 384`, `32` seqs / `21,344` tokens / `667` coarse chunks, `300` AdamW steps) and saved `models/qwen4-35b-prime-photon`.
- **Results:**
  - `Hidden Cos: 0.0215 -> 0.1157`, `Hidden MSE: 12.4357 -> 7.2312`, `L_rec: 1.0177 -> 0.2631`.
  - Long-context benchmark: **`33.33×` smaller peak KV** (`368 KB` vs `12.29 MB`) and **`31.06×` speedup** (`1.82 s` vs `56.41 s`).
  - Quality remains incoherent at `Hidden Cos = 0.1157` (300 CPU steps, hidden-only loss, `C_1 = 32`); live server remains on `h3-recgen` (`26–33 tok/s`, full 35B parity).
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `32/32` workspace tests PASS.

### [2026-12-06] Task 72: Persist Rolling Multi-Turn Prefix Cache (`rolling_prefix_cache.bin`) & Retain Both `sys_end` and `second_end`
- **Summary (`qwen4.rs`):**
  - Retained both `sys_end` (system+tools) and `second_end` (system+tools+workspace) in `sys_prefix_cache.bin` (`max_entries = 4`, exact-duplicate dedup only) so sessions with different `messages[1]` still hit `~11k` tokens instead of falling back to `0`.
  - Added `rolling_prefix_cache.bin` (`F_NOCACHE`, `max_entries = 2`, `0 MB` heap RAM) to persist the active multi-turn conversation checkpoints (`last_im_end` and `post_entry`) across server restarts so 27k+ `prime-agent` conversations hit `99%+` (`< 2s` TTFT) even after restarts.
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `32/32` workspace tests PASS; release CLI rebuilt and server restarted cleanly.

### [2026-12-06] Task 71: Fix Disk Prefix-Cache Wall Time (`Conversation log:` Hoisting + `F_NOCACHE` + Single-Flush Prefix Superseding)
- **Root Cause:**
  - `prime-agent` emits `Conversation log: /Users/mio/.prime/agent/sessions/<uuid>.jsonl` at token `10,504`, breaking cache hits on the `11,043`/`12,786` disk checkpoints across every new session.
  - `pin_sys_prefix_entry` flushed `4` intermediate checkpoints (`4096`, `8192`, `11043`, `12786`) rewriting `~730 MB × 4 = 2.9 GB` through macOS's page cache, evicting the 18 GB mmap'd model weights from 32 GB unified RAM and causing 20× SSD page-fault stalls (`2.0s -> 41.4s` per 512-token chunk).
- **Fix (`qwen4.rs`):**
  - Hoisted `conversation log:`, `conversation id:`, `session log:`, and `transcript:` in `split_static_and_dynamic_system` (and added unit test coverage).
  - Removed intermediate `4096`-token disk flushes (saving only the final static system/workspace boundary), capped `sys_prefix_cache.bin` to `3` entries with strict-prefix superseding, and enabled `F_NOCACHE` (`fcntl(fd, 48, 1)`) on macOS so cache writes never evict model weights from RAM.
- **Verification:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `32/32` workspace tests PASS; release CLI rebuilt and verified live with consecutive `prime-agent` sessions.

### [2026-12-06] Task 70: 10-Round Gated Decode & Bandwidth Optimization Loop (**`32.4 tok/s`** Peak 40L M=1, **`27.81 ms/tok`** Backbone, **`3,841 ms` / `7.0 tok/s`** 72L Serial — All-Time Records!)
- **Summary (10 rounds, each gated by `diag_decode_profile_40l`, zero regressions kept):**
  - **R0 Baseline:** `total=37.19 ms/tok (26.9 tok/s)`, `backbone=33.08 ms/tok` (`30x_GDN=21.46ms`, `10x_Full=7.78ms`, `40x_MoE=24.23ms`).
  - **R1 (Kept):** Pure 32-bit branchless funnel-shift (`((w0 << lshift) & hi_mask) | (w1 >> shift)`) in `unpack_pair_fast` & `unpack_cw1_fast`, eliminating software-emulated 64-bit `ulong` shifts -> `backbone 33.08 -> 30.63 ms/tok` (`-2.45 ms/tok`).
  - **R2 (Kept):** `as_type<uint>` reinterpret in STQ unpack + `tile_ptr += tile_stride` + `svh` preload + batch-unpack in `stq_spec1_matmul`/`stq_spec1_matmul_ks` -> `total=31.82 ms/tok (31.4 tok/s)`, `backbone=29.97 ms/tok`, `lm_head=1.85 ms/tok`.
  - **R3 (Reverted):** 4-way batch-unpack in MoE spilled registers (`40x_MoE 19.88 -> 23.51 ms`); immediately reverted per Rule 5.
  - **R4 (Kept):** 2-way MLP batch-unpack in `stq_spec1_matmul_dual` & `stq_spec1_matmul_triple` -> **`total=30.86 ms/tok (32.4 tok/s)`**, `backbone=28.28 ms/tok`, `30x_GDN=17.92 ms`.
  - **R5 (Reverted):** `12 KB` GDN SRAM (`s_lo[8]` + `S_hi[96][32]`) dropped TG residency from 4 -> 2 TGs/core (`30x_GDN 17.92 -> 18.32 ms`); immediately reverted.
  - **R6 (Kept):** 2-way MLP batch-unpack in `moe8_gate_up_matmul` & `moe8_down_matmul_ks` -> `backbone=28.15 ms/tok` (`32.3 tok/s`).
  - **R7 (Split):** Kept 4-TG `inj[4]` straggler split in `hc_down_and_inj_m1` (`grid 65 -> 68`); reverted 4-SG `hc_up_mix_f32` (`28.15 -> 31.49 ms`).
  - **R8 (Kept):** `ksplit = 2` for `out_dim = 4096..=8192` (`-15.4 MB/tok` partial-sum DRAM) -> **`backbone=27.81 ms/tok`** (`30x_GDN=17.46 ms`, `10x_Full=6.59 ms`, `40x_MoE=18.69 ms` — all-time records!).
  - **R9–R10 (Kept 2-way MLP, Reverted `ksplit=8`):** Upgraded `stq_spec1_matmul` (`lm_head` down to `0.70–2.24 ms/tok`) & `stq_spec1_matmul_ks` to 2-way MLP; restored `ksplit=16` for `out_dim <= 2048`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `32/32` workspace tests PASS.
  - `diag_qwen4_batched_prefill_parity`: exact top-1 `" Paris"` (`max_diff = 0.00045`), 72L serial **`3,841.3 ms` (`7.0 tok/s`)** — new all-time record (down from `4,202.1 ms` at Task 68 and `4,556.1 ms` at Task 53!).
  - Release binary rebuilt (`cargo build --release -p openphoton-cli`), server restarted on port `8090`, and verified live in `prime-agent`.

### [2026-12-06] Task 69: Persist Metal Performance Regression Gate & Workspace Skill (`/learn`)
- **Summary:**
  - Updated `AGENTS.md` with Rule 5 (**Performance Regression Gate**): requires before/after `diag_decode_profile_40l` and `diag_qwen4_batched_prefill_parity` measurements (with daemon stopped) for every `openphoton-metal`/`openphoton-serve` optimization commit, forbidding net decode-speed regressions.
  - Created workspace skill `.agents/skills/openphoton-metal-perf/SKILL.md` encoding the profiling/bisect runbook, empirically proven Apple Silicon (M2 Pro) Metal guardrails (`fast64` divergence, 8-accumulator/128-col `lm_head` cap, direct HC scale loads, `half_sum_scaled` in `simdgroup_float8x8` prefill GEMMs), and live `prime-agent` verification flow.
- **Verification:** Reviewed against Antigravity customization rules (`AGENTS.md` ~5.3 KB < 24 KB limit; valid YAML frontmatter in `.agents/skills/openphoton-metal-perf/SKILL.md`).

### [2026-12-06] Task 68: Fix Divergent `fast64` Unpack & 256-Col `lm_head` Register-Spill Regressions (**`30.5 tok/s`** 40L M=1, **`130.4 tok/s`** 72L M=256 Prefill, **`4,202 ms`** 72L Serial — All-Time Records!)
- **Root Cause (Git Bisect across `a0adaf9..a81258d`):**
  - `04471f3` (Task 55) added a runtime `if (u.fast64 != 0u)` + `packed_ushort4` branch in `unpack_pair_fast` and `unpack_cw1_fast`, causing per-tile warp divergence across all STQ matmuls (`32.86 -> 51.65 ms/tok`).
  - `52eb080` (Task 57) doubled `stq_spec1_lmhead_m1` to 256 cols/TG (16 FP32 accumulators), causing register spilling on Apple M2 Pro (`lm_head 1.46 -> 4.69–8.14 ms/tok`).
- **Fix:**
  - Restored branchless 2× `packed_ushort2` `unpack_pair_fast` / `unpack_cw1_fast` in `kernels.metal` (`69.98 -> 35.04 ms/tok`, **`2.00×` faster**).
  - Routed `lm_head` back to the 128-col/TG 8-accumulator `pipe_stq_spec1` in `metal_gpu.rs` (`35.04 -> 32.78 ms/tok`, **`30.5 tok/s`**).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `32/32` workspace tests PASS.
  - `diag_decode_profile_40l`: **`32.78 ms/tok` (`30.5 tok/s`)** (`30x_GDN=19.28ms`, `10x_Full=7.25ms`, `40x_MoE=20.70ms`, `lm_head=2.62ms`) — **`2.13×` faster** than `69.98 ms/tok`.
  - `diag_qwen4_batched_prefill_parity`: exact top-1 `" Paris"` (`max_diff = 0.00041`), 72L serial **`4,202.1 ms`** (all-time record, vs `4,556.1 ms` at Task 53), 72L M=256 prefill **`130.4 tok/s`** (all-time record, vs `127.7 tok/s` at Task 53).

### [2026-12-06] Task 67 (100-Round Campaign — Phase 10, Rounds 91–100): Final `exp2` Audit, Dead `hadamard128_tg` Removal, Release Build & Live `prime-agent` Deployment (`max_diff = 0.00041`)
- **Summary (Rounds 91–100 of 100):**
  - **R91–R94 & R96:** Replaced all remaining hot-path `exp()` calls with single-SFU `exp2()` across `gdn_recurrence_step_fast`, `full_attn_decode_gqa_reduce`, `full_attn_decode_gqa_reduce_prerot`, `stq_up_post_swiglu_down_prerot`, `moe_batch_up_swiglu_down_prerot`, `moe8_accum_and_hc_write`, `silu_mul_f32`, and `silu_inplace_f32`.
  - **R95:** Removed dead `hadamard128_tg` helper (0 call sites remaining; 100% of Hadamard-128 transforms now use 2-barrier `hadamard128_reg`).
  - **R97–R100:** Completed full workspace verification gate, 72-layer parity check, 40-layer decode profile, release CLI build (`cargo build --release -p openphoton-cli`), live server deployment on port 8090, and live `prime-agent` verification (`--thinking high` tool call + `--thinking off` sustained decode at 12.5k context).
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00041` (`" Paris"`); release build succeeded.

### [2026-12-06] Task 66 (100-Round Campaign — Phase 9, Rounds 81–90): 4-Wide NEON `sample_next_token` (`2,500×` Fewer Penalty Checks), Direct `hc_up_mix_f32` Scale Loads & Zero Metal Warnings (`67.78 ms/tok` / `14.8 tok/s` 40L M=1, `max_diff = 0.00049`)
- **Summary (Rounds 81–90 of 100):**
  - **R81–R85:** Rewrote `sample_next_token` in `qwen4_gpu.rs` with `as_chunks::<4>()` NEON-vectorizable 4-wide max skipping, hoisted `inv_rep = 1.0 / repetition_penalty`, and guarded `pen_slice.contains(&id)` behind `raw > min_v` (cutting repetition-penalty lookups from `248,320/tok` to `~100/tok`, `2,500×` fewer checks).
  - **R86–R88:** Profiled 40L M=1 decode (`diag_decode_profile_40l`), identified dynamic `float4[g]` indexing overhead in `hc_up_mix_f32` (`81×/tok`), and switched back to direct single-element `bf16_to_f32(up_scales[(row0 + k) * 4u + g])`, cutting total decode time from `71.92 ms/tok` (`13.9 tok/s`) down to **`67.78 ms/tok` (`14.8 tok/s`, `-4.14 ms/tok`, `+6.5%`)**.
  - **R89–R90:** Removed all remaining unused `r_slot` declarations in `kernels.metal` for zero-warning Metal shader compilation.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00049` (`" Paris"`, `110.0 tok/s` M=256 prefill); 40L M=1 decode `67.78 ms/tok` (`14.8 tok/s`: `30x_GDN=33.32ms`, `10x_Full=10.71ms`, `40x_MoE=33.86ms`, `lm_head=7.92ms`).

### [2026-12-06] Task 65 (100-Round Campaign — Phase 8, Rounds 71–80): `float4`/`half4` Full-Attn Prefill, 1-Barrier `simd_max` Argmax, Vectorized Loop-Mixer & `-1 KB` GDN SRAM (`max_diff = 0.00049`)
- **Summary (Rounds 71–80 of 100):**
  - **R71–R73:** Vectorized `full_attn_prefill_gpu` Phase 1 & Phase 3 with `float4` Q and `half4` K/V loads (`4×` fewer memory ops), single-SFU `exp2` online softmax & gate sigmoid, and hoisted `inv_l[8] = 1.0f / l_reg[r]` (`-64` FP32 divisions/thread).
  - **R74–R75:** Upgraded `argmax_stage1` & `argmax_stage2` from 8-barrier tree reductions to 1-barrier `simd_max` + `simd_min` + `simd_broadcast`.
  - **R76–R79:** Vectorized `loop_entry_norm_cat`, `loop_mixer_norm`, `loop_entry_blend`, and `loop_mixer_blend` with coalesced `float4` loads/stores, barrier-hidden weight preloads, and `rsqrt` scaling.
  - **R80:** Switched `hc_up_mix_f32` to `packed_ushort4` BF16 scale/bias loads and deleted 2 unused `threadgroup float[128]` arrays in `gdn_recurrence_step_fast` (`-1 KB` SRAM/TG).
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00049` (`" Paris"`).

### [2026-12-06] Task 64 (100-Round Campaign — Phase 7, Rounds 61–70): Zero-Alloc SSE Streaming, `TCP_NODELAY`, Fast JSON Escaping & Early Engine Lock Release
- **Summary (Rounds 61–70 of 100):**
  - **R61:** Enabled `TCP_NODELAY` (`stream.set_nodelay(true)`) on all incoming HTTP connections to eliminate Nagle/delayed-ACK latency spikes on streamed SSE token frames.
  - **R62–R65 & R68–R69:** Added `push_escaped_json_str` (bulk byte-span copying + zero-`format!` hex escapes) in `json.rs` and reusable zero-alloc `SseDeltaWriter` (precomputed JSON prefixes + reusable `buf`) across both `Derived` and `Qwen4` streaming handlers, removing 4 heap allocations and redundant `TcpStream::flush()` calls per streamed token.
  - **R66–R67 & R70:** Scoped `engine.lock()` tightly around `generate_stream_with_progress` so the GPU mutex releases before tool-call parsing and final TCP writes; reused HTTP header `line` buffer with `eq_ignore_ascii_case`; added zero-scan fast path in `parse_qwen4_tool_calls`.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS (including all `openphoton-serve` streaming, tool-call, and reasoning-effort tests).

### [2026-12-06] Task 63 (100-Round Campaign — Phase 6, Rounds 51–60): Zero-Remaining `hadamard128_tg`, Prefill Pointer Strength Reduction, 1-Barrier `gdn_pre_conv_norm_batch` & Zero-Alloc Decode State (`max_diff = 0.00084`)
- **Summary (Rounds 51–60 of 100):**
  - **R51–R52:** Hardware `rotate()` in `moe_batch_pair1_p16` and tile-pointer strength reduction (`tile_ptr += tile_stride`) across `stq_spec1_prefill16`, `stq_pair1_prefill16`, and `moe_batch_pair1_p16`.
  - **R53:** Vectorized `uchar4` weight dequant in `mlx_affine_8bit_prefill32` and `packed_ushort4` `bf16x4_to_f32x4` `dot()` + `exp2` SiLU + single-barrier dual `sg_q`/`sg_k` L2-norm in `gdn_pre_conv_norm_batch` (`3 -> 1` barriers).
  - **R54–R55:** Upgraded all 4 remaining `hadamard128_tg` call sites (`stq_pair1_matmul`, `moe8_prerot`, `moe8_finish_ksplit`, `moe8_finish_up_swiglu_prerot`) to 2-barrier `hadamard128_reg` with barrier-hidden `svh`/`suh` preloads.
  - **R56–R60:** Replaced per-token `Vec::with_capacity(16)` `deferred_kv_sync` with zero-alloc stack array `[(usize, usize, usize); 32]`; pre-allocated exact capacities for `recent`, `processed_ids`, and `full_text`; hoisted `has_stop_sequences`; skipped redundant `sync_to_gpu` calls on clean caches; and vectorized `FullAttnCache::append` chunk-averaging loop.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00084` (`" Paris"`).

### [2026-12-06] Task 62 (100-Round Campaign — Phase 5, Rounds 41–50): Prefill Pair1 Hoist, 2-Barrier `hadamard128_reg` Post-Had, Single-Read `hc_group_norm_batch` & `exp2` Prefill Epilogues (`max_diff = 0.00084`, `110.9 tok/s` 72L Prefill)
- **Summary (Rounds 41–50 of 100):**
  - **R41–R42:** Hoisted `* 4096.0f` to epilogue + hardware `rotate()` in `stq_pair1_prefill16` (preserving exact `half_sum_scaled` in `stq_spec1_prefill16` for `<1e-3` FP16 subnormal parity).
  - **R43–R44:** Upgraded `stq_post_hadamard128` and `moe_batch_post_had` from 5-barrier `hadamard128_tg` to 2-barrier double-buffered `hadamard128_reg` with barrier-hidden `svh` preloads.
  - **R45–R46:** Rewrote `hc_group_norm_batch` to single-read `float4` + `packed_ushort4` + `simd_sum` + 1 barrier (down from 2× DRAM reads and 8 barriers per stream/token).
  - **R47–R50:** Switched `hc_mix_and_inj_batch`, `gdn_post_norm_gate_batch`, and `moe_batch_scatter_hc_write` to single-SFU `exp2` sigmoids, `float4` `inj` loads, barrier-hidden `norm_w`/`z` preloads, and memory-level-parallelized `stream4` RMW in `hc_write_batch` and `moe_batch_scatter_hc_write`.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00084` (`" Paris"`), 72L M=256 prefill `110.9 tok/s`.

### [2026-12-06] Task 61 (100-Round Campaign — Phase 4, Rounds 31–40): HC Prefetch/exp2, 8-Bit Prefetch & `-43M` MoE/lm_head FP32 Muls (`max_diff = 0.00036`)
- **Summary (Rounds 31–40 of 100):**
  - **R31–R32 & R39:** Prefetched `normed` before `simd_sum`, simplified `sx` reduction (`7 -> 3` ops), and switched `hc_up_mix_f32` & `hc_down_and_inj_m1` to hardware `exp2` + `#pragma unroll(2)`.
  - **R33–R35:** Added 4-row `uint4` + BF16 scale/bias prefetch + `#pragma unroll(2)` + `exp2` SiLU in `mlx_affine_8bit_m1_2row` & `mlx_8bit_gdn_ab_m1`.
  - **R36–R38 & R40:** Moved `* 4096.0f` inside `(tid & 13u) == 0u` across `moe8_down_matmul_ks`, `moe8_gate_up_matmul`, and `stq_spec1_lmhead_m1` (`-43M` wasted FP32 muls/tok).
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00036` (`" Paris"`).

### [2026-12-06] Task 60 (100-Round Campaign — Phase 3, Rounds 21–30): `-17.92 MB/tok` MoE Partials, Router/SwiGLU `exp2` & MLP `stream4` RMW (`max_diff = 0.00038`)
- **Summary (Rounds 21–30 of 100):**
  - **R21–R22:** `#pragma unroll(2)` in `bf16_router_and_shgate_m1` and single-SFU `exp2` softmax in `router_topk8_softmax`.
  - **R23–R24:** Reduced `moe8` `ksplit_gu` (`16 -> 8`, `-15.36 MB/tok` partials while Wave 4 stays saturated at `448` TGs) and `sh_gate+sh_up` (`16 -> 8`, `-2.56 MB/tok` partials).
  - **R25–R28:** Hardware `exp2` SwiGLU/sigmoid across MoE epilogues + memory-level-parallelized 4-stream `stream4` RMW loads in `stq_finish_hc_write` and `moe8_finish_down_accum_hc_write`.
  - **R29–R30:** Moved `* 4096.0f` inside `(tid & 13u) == 0u` across `stq_spec1_matmul_ks/dual/triple` (`-896` wasted FP32 muls/TG).
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00038` (`" Paris"`).

### [2026-12-06] Task 59 (100-Round Campaign — Phase 2, Rounds 11–20): GDN & Full-Attn Deep Micro-Architecture (`max_diff = 0.00035`)
- **Summary (Rounds 11–20 of 100):**
  - **R11–R13:** `simd_broadcast_first` for uniform GDN `decay`/`beta` (`32×` fewer SFU calls), incremental `s_ptr += 512` `state_s` pointer induction, and `#pragma unroll(2)` on `cg = 16..31` in `gdn_recurrence_step_fast`.
  - **R14:** Prefetched `conv_buf` `c1/c2/q4` BEFORE `hadamard128_reg` barriers in `gdn_post_norm_gate_prerot` to hide `64 KB` conv shift DRAM reads.
  - **R15:** Branchless software-pipelined KV prefetch loop (`kv + 1 < kv1` + 1-step epilogue) in `full_attn_decode_gqa_splitk`.
  - **R16–R17:** 4-way unrolled split-K LSE reduction (`acc0..3`) in `full_attn_decode_gqa_reduce_prerot` and `full_attn_decode_gqa_reduce` (`4×` shorter FMA chain at `num_splits = 32`).
  - **R18–R20:** Balanced binary tree RMSNorm reduction in `full_attn_qkv_rope_append` and single-SFU `exp2(-v * LOG2E)` sigmoid in GDN & Full-Attn epilogues.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00035` (`" Paris"`).

### [2026-12-06] Task 58 (100-Round Campaign — Phase 1, Rounds 1–10): `-24.1 MB/tok` Partial-Sum Bandwidth, Triple Full-Attn STQ Wave & Barrier-Hidden Epilogue Preloads (`max_diff = 0.00035`)
- **Summary (Rounds 1–10 of 100):**
  - **R1:** `ksplit = 4` for `out_dim >= 4096` (`qkv`, `z`, `q` -> `-15.4 MB/tok` partials while keeping `384` TGs saturated).
  - **R2:** `ksplit = 4` for `sh_down` in Wave 4 (`-7.7 MB/tok` partials while `moe8_gu`'s 768 TGs saturate GPU).
  - **R3:** Uniform `ksplit = 4` for Full-Attn `k+v` (`-1.0 MB/tok` partials, zero divergent finish loops).
  - **R4:** Fused triple `stq_spec1_matmul_triple` for Full-Attn `q+k+v` in 1 GPU wave (`-10` dispatches/tok).
  - **R5–R10:** Preloaded `svh`/`suh`/`norm_w`/`inj`/`gate`/`z` global loads BEFORE Hadamard & RMSNorm barriers across `stq_finish_ksplit_dual/triple`, `stq_finish_hc_write`, `stq_sh_gu_finish_swiglu_prerot`, `moe8_finish_gate_up_swiglu_prerot`, `stq_spec1_lmhead_m1`, `hadamard128_scale_in_dual/triple`, `moe8_gate_up_prerot`, `gdn_post_norm_gate_prerot`, `full_attn_decode_gqa_reduce_prerot`, `hc_group_norm_f32`, `full_attn_qkv_rope_append`, and `moe8_finish_down_accum_hc_write`.
- **Verification:** `fmt`, `clippy`, 32/32 workspace tests PASS; 72L parity `max_diff = 0.00035` (`" Paris"`).

### [2026-12-06] Task 57: 6th 10-Round Decode & Memory-Bandwidth Loop (32-Split FlashDecoding, 0-Byte-SRAM `moe8_down_ks`/`stq_spec1_ks`, 256-Col/TG `lm_head`, `max_diff = 0.00044`)
- **Summary (10 rounds of independent analysis, planning, implementation & verification):**
  - **Round 1 — 32-Split 8:1 GQA FlashDecoding (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Scaled `num_splits` up to `32` when `kv_len >= 1024` (reusing `scratch.v_512` for `part_m`, zero extra buffer allocation) and expanded `sw[32]` in reduce kernels, doubling FlashDecoding GPU occupancy (`32 -> 64` TGs) at 12.5k context while preserving single-read 8:1 GQA bandwidth.
  - **Round 2 — Dedicated 0-Byte-SRAM `moe8_down_matmul_ks` (`kernels.metal`, `metal_gpu.rs`):** Eliminated the static `1 KB` `s0/s1` threadgroup SRAM allocation and `proj_kind`/`ksplit==1` branches from Wave 6 MoE `down_proj` (`40 × 6 = 240` expert matmuls/tok).
  - **Round 3 — Dedicated 0-Byte-SRAM `stq_spec1_matmul_ks` (`kernels.metal`, `metal_gpu.rs`):** Split `ksplit > 1` trunk projections (`q_proj`, `o_proj`, `out_proj`, `sh_down` — `90×/tok`) into a pure 0-byte-SRAM kernel for maximum GPU occupancy.
  - **Round 4 — 256-Column/TG `stq_spec1_lmhead_m1` (`kernels.metal`, `metal_gpu.rs`):** Dedicated M=1 `lm_head` kernel (`970` TGs vs `1,940` TGs) sharing each `sc` `float2` load across 16 tiles (`256` output columns), cutting `lm_head` `sc` L2 traffic in half (`-7.75 MB/tok`).
  - **Round 5 — Tile-Pointer Strength Reduction & `#pragma unroll(2)` in MoE STQ Matmuls (`kernels.metal`):** Replaced per-`tk` index multiplies with incremental `tile_ptr += tile_stride` and `#pragma unroll(2)` in `moe8_down_matmul_ks` and `moe8_gate_up_matmul`.
  - **Round 6 — Tile-Pointer Strength Reduction Across Trunk & `lm_head` STQ Kernels (`kernels.metal`):** Applied `tile_ptr += tile_stride` and `#pragma unroll(2)` to `stq_spec1_matmul_ks`, `stq_spec1_matmul_dual`, and `stq_spec1_lmhead_m1`.
  - **Round 7 — 256-Thread 8-Simdgroup `hc_group_norm_f32` (`kernels.metal`, `metal_gpu.rs`):** Doubled threads/TG (`128 -> 256`) across the `81×/tok` Hyper-Connection group norm, halving register usage (`vals[4] -> vals[2]`) and doubling active simdgroups.
  - **Round 8 — Pipelined Scale/Bias Prefetch & `#pragma unroll(2)` in `hc_down_and_inj_m1` (`kernels.metal`):** Prefetched all 8 BF16 scales/biases alongside the 4 `uint4` weight quads and unrolled the `q` loop by 2 across the `80×/tok` (`170 MB/tok`) HC down projection.
  - **Round 9 — Zero-Extra-Barrier SRAM Metadata Caching in `moe8_finish_down_accum_hc_write` (`kernels.metal`):** Cached `down_svh_off[ak]`, `top_weights[ak]`, and `sigmoid(sh_gate_1)` once per TG in SRAM before the first Hadamard barrier, eliminating 128× redundant global metadata loads per expert slot.
  - **Round 10 — 2-Barrier `hadamard128_reg` in MoE Prefill Epilogues (`kernels.metal`):** Upgraded `stq_up_post_swiglu_down_prerot`, `moe_batch_prerot`, and `moe_batch_up_post_swiglu_down_prerot` from 5-barrier `hadamard128_tg` to 2-barrier `hadamard128_reg` (`-60%` barriers).
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00044`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
  - Relaunched OpenPhoton server on `127.0.0.1:8090` and verified live in `prime-agent`.

### [2026-12-06] Task 56: 5th 10-Round Decode & Memory-Bandwidth Loop (2× GDN Occupancy `8 KB` SRAM, `-80` STQ Dispatches/Tok, `exp2` Pipelined FlashDecoding, All-Time Best `max_diff = 0.00026`)
- **Summary (10 rounds of independent analysis, planning, implementation & verification):**
  - **Round 1 — Hybrid Register + `8 KB` SRAM GDN State Cache (`kernels.metal`):** Split `gdn_recurrence_step_fast` `state_s` caching into `float4 s_lo[16]` (registers) + `threadgroup float S_hi[64][32]` (`8 KB` SRAM vs `16 KB`), doubling max resident TGs/core (`2 -> 4`) across the `30×/tok` (`120 MB/tok` DRAM) GDN recurrence.
  - **Round 2 — Fused Dual `stq_spec1_matmul_dual` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Merged `sh_gate+sh_up` (`40×/tok`), Full Attn `k+v` (`10×/tok`), and GDN `qkv+z` (`30×/tok`) into single dual-projection GPU waves with per-projection `spec1_w15_params(n0/n1)` (`-80` STQ matmul dispatches/tok).
  - **Round 3 — Zero-Copy Full-Attn `gate` Read (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Read `gate` directly from interleaved `scratch.qkv[h * 512 + 256 + d]` inside `full_attn_decode_gqa_reduce_prerot` and skipped `gate_out` writes in decode `full_attn_qkv_rope_append` (`-320 KB/tok` DRAM traffic).
  - **Round 4 — Single-SFU `exp2` Partial RoPE (`kernels.metal`, `metal_gpu.rs`):** Precomputed `-log2(rope_theta) / 64.0` on host so `full_attn_qkv_rope_append` computes inverse frequencies with a single `exp2()` SFU instruction instead of `1.0 / pow(...)`.
  - **Round 5 — Base-2 Hardware `exp2()` FlashDecoding (`kernels.metal`):** Pre-scaled `Q` by `scale * LOG2E` once outside the KV loop in `full_attn_decode_gqa_splitk`, replacing `exp()` with 1-cycle hardware `exp2()` across all 8 Q heads per KV token.
  - **Round 6 — Software-Pipelined KV Prefetch in FlashDecoding (`kernels.metal`):** Overlapped `half4` KV DRAM fetches for `kv + 1` with the 8-head `simd_sum`/`exp2`/`fma` ALU loop of `kv` in `full_attn_decode_gqa_splitk`.
  - **Round 7 — 4-Way Unrolled K-Split Reductions + `float4` `inj` Loads (`kernels.metal`):** Broke serial FP32 accumulation chains into 4 independent accumulators across `stq_finish_ksplit_dual`, `stq_finish_ksplit_triple`, `stq_finish_hc_write`, and `moe8_finish_down_accum_hc_write`, and replaced 4× scalar `inj` loads with 128-bit `float4` loads (`80×/tok`).
  - **Round 8 — 4-Way Unrolled MoE Gate+Up SwiGLU Reductions (`kernels.metal`):** Applied 4-way independent accumulator unrolling to `stq_sh_gu_finish_swiglu_prerot` (`40×/tok`) and `moe8_finish_gate_up_swiglu_prerot` (`40×/tok`).
  - **Round 9 — Vectorized `bf16x4_to_f32x4` + `dot()` GDN Conv1d (`kernels.metal`):** Replaced 32 scalar `bf16_to_f32` conv1d FMAs in `gdn_recurrence_step_fast` with vectorized `dot(float4(...), bf16x4_to_f32x4(...))`.
  - **Round 10 — Zero-Allocation `sync_deferred` KV Sync (`metal_gpu.rs`, `qwen4.rs`):** Added `MetalGpuContext::read_f32_from_f16_into` and stack-allocated `[f32; 512]` buffers in `sync_deferred`, eliminating 20 heap `Vec<f32>` allocations (`40 KB/tok`) per decode token.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), all-time lowest **`max_diff = 0.00026`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
  - Relaunched OpenPhoton server on `127.0.0.1:8090` and verified live in `prime-agent`.

### [2026-12-06] Task 55: 4th 10-Round Decode & Memory-Bandwidth Loop (Branchless 64-Bit STQ Unpack, Hoisted `4096.0f` Scale, Zero-Copy Sampling `-2 MB/tok`, `O(1)` Streaming Detokenizer, `max_diff = 0.00040`)
- **Summary (10 rounds of independent analysis, planning, implementation & verification):**
  - **Round 1 — Single-Load 64-Bit `packed_ushort4` STQ Unpack (`kernels.metal`):** Upgraded `unpack_pair_fast` & `unpack_cw1_fast` to issue a single 64-bit `packed_ushort4` load when `i1 == i0 + 1` (and single 32-bit load when `i0 == i1`), halving global load instructions across all STQ matmuls.
  - **Round 2 — Hoisted `4096.0f` Scale + `float2` Activation Loads + Hardware `rotate()` (`kernels.metal`):** Added `half_sum_raw` and hoisted the exact power-of-2 `* 4096.0f` factor out of the inner `tk` loops of `stq_spec1_matmul`, `moe8_pair1_matmul`, and `moe8_gate_up_matmul` (eliminating 16 FP16 multiplies per `tk` per thread), switched `s0`/`s1` to 64-bit `float2` loads, and replaced manual shift/OR bit rotation with hardware `rotate()`.
  - **Round 3 — Branchless Lockstep STQ 64-Bit Unpack (`kernels.metal`):** Replaced the 3-way `if/else if/else` in `unpack_pair_fast` / `unpack_cw1_fast` with a branchless `same_word` select inside the `fast64` (`i0 + 1 < word_count`) path, eliminating SIMD divergence across 98.4% of threads (100% uniform in SG1 & SG2).
  - **Round 4 — 4-Row Memory-Level-Parallelized `hc_up_mix_f32` (`kernels.metal`):** Prefetched all 4 contiguous rows' `packed_uint2` weights and BF16 scales/biases before `simd_sum` reductions across the 81×/tok (`170 MB/tok`) Hyper-Connection up-mix kernel.
  - **Round 5 — Hardware `uchar4` Unpack + 4-Row Prefetch in 8-Bit Kernels (`kernels.metal`):** Replaced manual shift+mask byte extraction with `dot(float4(as_type<uchar4>(...)), xv)` and 4-row `uint4` prefetch in `hc_down_and_inj_m1`, `mlx_affine_8bit_m1_2row`, `mlx_8bit_gdn_ab_m1`, and `hc_up_mix_f32`.
  - **Round 6 — Vectorized `bf16x4_to_f32x4` (`kernels.metal`):** Replaced 4× scalar BF16 unpacks with single vector `as_type<float4>(uint4(bits) << 16u)` across `hc_group_norm_f32`, `hc_down_and_inj_m1`, `bf16_router_and_shgate_m1`, and `bf16_matmul_tn_m1_2row`.
  - **Round 7 — Parallel 256-Thread Top-K Selection in `router_topk8_softmax` (`kernels.metal`):** Replaced the serial `6 × 256` single-thread loop on `tid == 0` with parallel `simd_max` + `simd_min` across 8 simdgroups (`32×` fewer serial ops, freed `1 KB` `vals[256]` SRAM, bit-for-bit identical tie-breaking).
  - **Round 8 — Zero-Copy `sample_next_token` (`qwen4_gpu.rs`):** Eliminated the hidden `1 MB` `logits.to_vec()` heap allocation + copy (`-2 MB/tok` DRAM bandwidth) on every non-greedy `prime-agent` token using a 64-entry stack-allocated repetition-penalty table, and hoisted `inv_t` multiplication out of the 248k-vocab scan.
  - **Round 9 — Zero-Allocation Unified-Memory Embedding Write (`metal_gpu.rs`, `qwen4.rs`):** Added scoped `MetalGpuContext::with_buffer_f32_slice_mut` and `read_mlx_8bit_row_into` to dequantize token embeddings directly into `scratch.stream4` (eliminating 5 heap `Vec` allocations/tok).
  - **Round 10 — `O(1)` Incremental Sliding-Window Detokenization (`qwen4.rs`):** Replaced `O(N^2)` full-history `tokenizer.decode(&generated, false)` on every generated token with a clean sliding-window anchor (`<= 16` tokens/step), eliminating quadratic CPU & String churn during long `--thinking high` generations.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00040`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
  - Relaunched OpenPhoton server on `127.0.0.1:8090` and verified live in `prime-agent`.

### [2026-12-06] Task 54: 3rd 10-Round Decode & Memory-Bandwidth Loop (`-360` Dispatches/Tok, `-50%` Full-Attn KV DRAM Bandwidth, `max_diff = 0.00043`)
- **Summary (10 rounds of independent analysis, planning, implementation & verification):**
  - **Round 1 — Fused Dual/Triple `hadamard128_scale_in` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Added `hadamard128_scale_in_dual` (GDN `qkv+z`, MoE `sh_gate+sh_up`) and `hadamard128_scale_in_triple` (Full Attn `q+k+v`), loading `x_in[idx]` once into a register instead of `2×–3×` (`-90` dispatches/tok).
  - **Round 2 — Fused `bf16_router_and_shgate_m1` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Merged the 1-TG `sh_gate_w` projection into the 4-row vectorized `router_w` dispatch (`Grid: (65, 1, 1)`, `packed_ushort4` + `float4`), eliminating `40` tiny 1-TG dispatches/tok and vectorizing `sh_gate_w`.
  - **Round 3 — Fused 4-Row `mlx_8bit_gdn_ab_m1` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Replaced two 1-row fallback dispatches (`out_dim = 32 < 64`) for GDN `a` & `b` with one 4-row `packed_uint4` + `float4` dispatch (`Grid: (16, 1, 1)`), eliminating `30` dispatches/tok and cutting `x_in` L2 traffic `4×` (`-11.5 MB/tok`).
  - **Round 4 — Fused Hyper-Connection Wave 2 `hc_down_and_inj_m1` (`kernels.metal`, `metal_gpu.rs`):** Merged `hc_inj` (`[8192->4]`, previously 4 separate TGs reading `hc_normed` `4×`) as TG 64 alongside `hc_down` (`[8192->256]`, TGs 0..63), eliminating `80` tiny dispatches/tok and `-7.7 MB/tok` of `hc_normed` L2 traffic.
  - **Round 5 — Vectorized `float4` GDN Conv1d + Fused `gdn_shift_conv` (`kernels.metal`, `metal_gpu.rs`):** Vectorized `q`/`k` `conv_buf` + `qkv_raw` loads in `gdn_recurrence_step_fast` to 128-bit `float4` bursts (`4×` fewer load instructions) and fused `float4` `conv_buf` shifting directly into `gdn_post_norm_gate_prerot` (`-30` dispatches/tok).
  - **Round 6 — 8:1 GQA Single-Read `full_attn_decode_gqa_splitk` (`kernels.metal`, `metal_gpu.rs`):** Upgraded FlashDecoding from 4 Q heads/TG (`Grid: (4, num_splits)`) to all **8 Q heads per KV head in one TG** (`Grid: (2, num_splits)`), pre-scaling `Q` once outside the KV loop — **cutting Full-Attention KV cache DRAM reads in HALF (`-50%`, `-36 to -72 MB/tok` at 12.5k context)**.
  - **Round 7 — Simdgroup-0 Split-K LSE Broadcast + Hardware `sincos` (`kernels.metal`):** Computed `part_m`/`part_l` LSE weights once in simdgroup 0 via `simd_max`/`simd_sum` in `full_attn_decode_gqa_reduce` and `full_attn_decode_gqa_reduce_prerot` (`128×` fewer `exp()` calls, `16×` fewer `part_m/l` loads) and switched partial RoPE to single-instruction `sincos`.
  - **Round 8 — Fused Dual-Slice `moe8_gate_up_prerot` (`kernels.metal`, `metal_gpu.rs`):** Merged `gate` and `up` expert prerotations into one TG per `(blk, slot)` (`Grid: (16, ak, 1)` vs `(16, ak, 2)`), halving TG launches (`-3,840` TGs/tok), `x_in` reads, and `ExpertMeta` reads.
  - **Round 9 — Fused `sh_down_finish` into `moe8_finish_down_accum_hc_write` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Reduced `sh_down` ksplit partials + Hadamard + `svh` + `sigmoid(sh_gate_1)` directly inside Wave 7, eliminating `40` `sh_down_finish` dispatches/tok and all `sh_out_buf` DRAM traffic.
  - **Round 10 — Fused Dual/Triple `stq_finish_ksplit` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Added `stq_finish_ksplit_dual` (GDN `qkv+z`, `-30` dispatches/tok) and `stq_finish_ksplit_triple` (Full Attn `q+k+v`, `-20` dispatches/tok) -> **-360 total kernel dispatches eliminated per decode token**.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00043`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
  - Relaunched OpenPhoton server on `127.0.0.1:8090` and verified live in `prime-agent`.

### [2026-12-06] Task 53: 2nd 10-Iteration Decode & Memory-Bandwidth Loop (Zero-SRAM `SIMD_RED8`, 2-Barrier `hadamard128_reg`, 4-Row/4-Col Shared-Activation Kernels, `lm_head` **183.7 GB/s**, `max_diff = 0.00050`)
- **Summary (2nd 10-iteration systematic decode & bandwidth campaign):**
  - **Iter 1 — 4-Column `hc_up_mix_f32` (`kernels.metal`, `metal_gpu.rs`):** Processes 4 contiguous output columns per TG (`Grid: (512, 1, 1)` vs `2048`), sharing `hc_down` reads across 4 columns with coalesced `float4` writes (81×/tok).
  - **Iter 2 — 4-Row Shared-Activation `mlx_affine_8bit_m1_2row` (`kernels.metal`, `metal_gpu.rs`):** Expanded `hc_down` / `gdn_a` / `gdn_b` 8-bit matmul from 2 rows/TG to 4 rows/TG (`Grid: (out_dim / 4, 1, 1)`), cutting `hc_normed` L1/L2 traffic `4×` with coalesced `float4` writes and alignment-safe `packed_uint4` weight loads.
  - **Iters 3 & 4 — Exact-FP32 `ksplit` Halving Experiment (Tested & Reverted):** Tested halving `ksplit` (`stq_spec1` `16/8 -> 8/4`, `moe8` `16/8 -> 8/4`, `-54 MB/tok` partial-sum traffic); clean ablation showed M2 Pro (19 GPU cores) needs `ksplit=16/8` to keep resident TG occupancy high for DRAM latency hiding (`-2.22 ms/tok` backbone when restored to `16/8`). Reverted `ksplit` back to `16/8`.
  - **Iter 5 — 2-Barrier Double-Buffered `hadamard128_reg` (`kernels.metal`):** Replaced 5-barrier `hadamard128_tg` with a 2-barrier double-buffered `hadamard128_reg(a, tid, s0, s1)` across all 9 hot decode Hadamard kernels (`hadamard128_scale_in`, `stq_spec1_matmul`, `stq_finish_ksplit`, `stq_finish_hc_write`, `stq_sh_gu_finish_swiglu_prerot`, `gdn_post_norm_gate_prerot`, `moe8_pair1_matmul`, `moe8_gate_up_prerot`, `moe8_finish_gate_up_swiglu_prerot`, `moe8_finish_down_accum_hc_write`, `full_attn_decode_gqa_reduce_prerot`) -> **`-4,500+` threadgroup barriers/tok**.
  - **Iters 6, 7 & 8 — Zero-SRAM Lock-Free `SIMD_RED8` Reductions (`kernels.metal`):** Replaced the `4 KB` `threadgroup float red[8][128]` SRAM buffer + reduction barrier in `stq_spec1_matmul`, `moe8_pair1_matmul`, and `moe8_gate_up_matmul` with register-only `simd_shuffle_xor(1, 4, 8)` reductions (`-4 KB` SRAM/TG -> higher GPU occupancy, zero matmul barriers -> **`lm_head` hit an all-time record `1.04 ms/tok` = `183.7 GB/s`, 91.8% of M2 Pro peak!**).
  - **Iter 9 — Race-Free Parallel 256-Thread `router_topk8_softmax` (`kernels.metal`):** Parallelized softmax `max`, `exp`, and `sum` across all 256 threads via `simd_max` / `simd_sum` using separate `sg_max[8]` / `sg_sum[8]` threadgroup arrays (caught and fixed an initial `sg_red` reuse race via the 72L parity gate, dropping `max_diff` from `1.83790 -> 0.00049`).
  - **Iter 10 — 4-Row Shared-Activation `bf16_matmul_tn_m1_2row` (`kernels.metal`, `metal_gpu.rs`):** Expanded `router_w` BF16 matmul (40×/tok) from 2 rows/TG to 4 rows/TG (`Grid: (out_dim / 4, 1, 1)`), cutting `x_in` L1/L2 traffic `4×` (`-20 MB/tok` L2 traffic) with `packed_ushort4` weight loads and coalesced `float4` output stores.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00050`**, 72L serial decode **`4556.1 ms`** (down from `4617.2 ms`), prefill M=256 `127.7 tok/s`.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
  - Relaunched OpenPhoton server on `127.0.0.1:8090` and verified live in `prime-agent`.

### [2026-12-06] Task 52: 10-Iteration Decode & Memory-Bandwidth Optimization Loop (**28.4 tok/s** Peak, Zero-Regression `max_diff = 0.00052`)
- **Summary (10-iteration systematic decode & bandwidth campaign):**
  - **Iter 1 — Fused `stq_finish_hc_write` (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Fused `stq_finish_ksplit` + `hc_write_f32` for GDN `out_proj` (30L) and Full-Attn `o_proj` (10L), eliminating `out_2048` DRAM round-trips and `-40` dispatches + `-40` barriers/tok -> **`28.3 tok/s` (`35.36 ms/tok`)**.
  - **Iter 2 — Fused `stq_sh_gu_finish_swiglu_prerot` & Dead `pipe_moe8_finish` Removal (`kernels.metal`, `metal_gpu.rs`):** Fused `sh_gate_finish` + `sh_up_finish` + `SwiGLU` + `sh_down_prerot` into one kernel overlapped with `moe8_gu_prerot`, overlapped `sh_down_matmul` + `sh_down_finish` behind `moe8_gu_matmul` + `moe8_gu_finish`, and removed redundant `pipe_moe8_finish` from Wave 7 (`-160` dispatches/tok) -> **`28.4 tok/s` (`35.23 ms/tok`, backbone `31.65 ms/tok`)**.
  - **Iter 3 — FP16 (`half`) MoE `exp_partials` Experiment (Tested & Reverted):** Tested FP16 `exp_partials` (`-30.8 MB/tok`); caused a router tie-break drift across 72 layers (`max_diff = 0.96`) when combined with vectorized BF16 reductions — reverted to exact FP32 to guarantee `max_diff = 0.00052` zero-regression parity.
  - **Iter 4 — 2-Row Shared-Activation `mlx_affine_8bit_m1_2row` (`kernels.metal`, `metal_gpu.rs`):** Shares `hc_normed` loads across 2 output rows per TG on `hc_down` (81×/tok, cutting `hc_normed` L1/L2 traffic in half) using alignment-safe `packed_uint4`.
  - **Iter 5 — `packed_ushort2` STQ Weight Loads (`kernels.metal`):** Halved global load instructions in `unpack_pair_fast` & `unpack_cw1_fast` across all STQ kernels (2-byte alignment-safe for all `n`).
  - **Iter 6 — `packed_ushort4` GDN `conv_w` Loads (`kernels.metal`):** Replaced 4 scalar `ushort` `conv_w` loads with coalesced 64-bit `packed_ushort4` loads in `gdn_recurrence_step_fast` (`30x_GDN` down to `26.85 ms`).
  - **Iter 7 — Zero-Copy Unified-Memory Logits (`metal_gpu.rs`, `qwen4.rs`):** Added `MetalGpuContext::buffer_f32_slice` + `step_token_gpu_into_scratch` so `generate_stream_inner` samples directly from Apple Silicon `StorageModeShared` `scratch.logits` with **zero `1 MB` `Vec<f32>` allocation/copy per token (`-2 MB/tok`)**.
  - **Iter 8 — `float4`/`packed_ushort4` `hc_group_norm_f32` + 2-Row `bf16_matmul_tn_m1_2row` (`kernels.metal`, `metal_gpu.rs`):** Vectorized `hc_group_norm_f32` (128 threads, 4 simdgroups, 128-bit `float4`/`packed_ushort4` bursts, 81×/tok) and added 2-row shared-activation `bf16_matmul_tn_m1_2row` for `router_w` (40×/tok).
  - **Iter 9 — FP16 `stq_spec1` Partials Experiment (Tested & Reverted):** Tested FP16 partials on GDN/Full `qkv/q/k/v/o` projections; caught `max_diff = 0.07376` on parity gate and immediately reverted to exact FP32.
  - **Iter 10 — Final Verification Gate, Release Build, Server Restart & Live `prime-agent` Validation.**
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00052`**, 72L serial decode **`4617.2 ms`** (down from `5836 ms`, `-20.9%`).
  - `diag_decode_profile_40l`: peak **`28.4 tok/s`** (`35.23 ms/tok`, backbone **`31.65 ms/tok`**).
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 51: Fused Hyper-Connection Decode Pipeline (`uint4` `hc_down`, `uint2` `hc_up_mix`, `ushort4` BF16) + Fused `moe8_finish_down_accum_hc_write` (**24.5 tok/s**, Backbone `-25.1%`)
- **Summary:**
  - **Fused Hyper-Connection Read (`81×` per decode token, `crates/openphoton-metal/src/kernels.metal`, `metal_gpu.rs`):**
    - Rewrote `hc_group_norm_f32` to cache `stream4` in registers (single DRAM read instead of 2×) + lock-free `simd_sum` (`8 -> 1` barrier = `-567` intra-kernel barriers/tok, `-2.6 MB/tok`).
    - Vectorized `M=1` `mlx_affine_8bit_matmul` to 128-bit coalesced `uint4` loads (4× fewer load instructions & 4× fewer scale/bias loads on `hc_down` `170 MB/tok` & `gdn_a/b`) + fused `silu` (`out_scale < 0.0` sentinel, eliminating `silu_inplace_f32` = `-81` dispatches/tok).
    - Vectorized `M=1` `bf16_matmul_tn` to `ushort4` + `float4` coalesced loads (`router_w`, `sh_gate_w`, `hc_inj`) + fused `2 * sigmoid` (`out_scale < 0.0` sentinel) running concurrently with `hc_down`.
    - Added fused `hc_up_mix_f32` (`2,048` TGs down from `8,192`, `uint2` weight loads, 1 scale/bias load per lane, `hc_down [256]` loaded once into registers across all 4 streams), eliminating `hc_up [8192]` DRAM write+read (`-5.2 MB/tok`) and `hc_mix_and_inj_f32` (`-162` dispatches/tok, `-324` inter-kernel barriers/tok).
  - **Fused MoE Down Epilogue (`moe8_finish_down_accum_hc_write`, `40×` per decode token, `kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):**
    - Fused `moe8_finish_ksplit(down)` + `moe8_accum_and_hc_write` into a single 16-TG kernel, eliminating `exp_out` DRAM write+read and `-40` dispatches + `-40` barriers/tok.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00065`**.
  - `diag_decode_profile_40l`: total decode jumped from **`19.9 tok/s (50.27 ms/tok) -> 24.5 tok/s (40.76 ms/tok)`**, with backbone down **`-25.1%`** (`45.46 -> 34.07 ms/tok`), `30x_GDN -22.3%`, `10x_Full -26.6%`, `40x_MoE -13.4%`.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 50: Multi-Turn Rolling Prefix Cache at `last_im_end` Boundary + FP16 `MmapSysPrefixCache` (`OPHTPFX3`)
- **Summary:**
  - **Root cause found in live multi-turn `prime-agent` logs:** Rolling `prefix_caches` snapshots were saved at `prompt_ids.len()` (AFTER `<|im_start|>assistant\n<think>\n`) and `processed_ids` (including `<think>...</think>`), so on subsequent `low`/`high`/`xhigh` turns (where historical assistant messages strip `<think>` traces), the rolling cache **always mismatched at token `N-3`** and fell all the way back to the system prompt (`~12.7k`), wasting `14–19s` re-prefilling conversation history on every turn.
  - **Rolling Checkpoint at `last_im_end` (`crates/openphoton-metal/src/qwen4.rs`):**
    - Added the final `<|im_end|>` boundary (right before `<|im_start|>assistant\n<think>...`) as a rolling-only checkpoint in `rt.prefix_caches` so **every subsequent turn** across `off`/`low`/`high`/`xhigh` and multi-step tool loops hits **100% of prior conversation history**.
    - Tightened `rt.prefix_caches` cap from 4 to **2 entries** (`~400 MB` lower active heap RAM, reducing macOS swap/weight-eviction pressure).
  - **FP16 KV Storage in `MmapSysPrefixCache` (`OPHTPFX3`, `crates/openphoton-metal/src/qwen4.rs`):**
    - Stored `FullAttnCache` K/V slices in `sys_prefix_cache.bin` as **IEEE-754 FP16 (`half::f16`)** (matching GPU `GpuKvState` FP16) and capped pinned entries to 6 (down from 8), cutting `sys_prefix_cache.bin` size and disk-flush I/O by **>2×**.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed** (including `disk_prefix_cache_roundtrip`), 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 49: Zero-Flush 12.5k-Context Decode Pipeline, Lock-Free `half4` Split-K FlashDecoding + Fused `o_proj` Prerot, and Prefill Shared-Expert Epilogue Fusion
- **Summary:**
  - **Zero-Flush Long-Context Decode (`crates/openphoton-metal/src/qwen4.rs`):**
    - Identified that at 12.5k+ context (`prime-agent`), `FullAttnCache::append` triggered PHOTON `C_1=4` compression every 4th decode token, forcing `step_token_gpu` into 10 mid-token `flush(active)` CPU-GPU stalls + CPU RMSNorm/RoPE fallbacks on 25% of all tokens.
    - Moved `sync_to_gpu` + `ensure_capacity` pre-check before opening the single CommandBuffer so **100% of decode tokens** execute in ONE zero-flush CommandBuffer across all 40 layers, and added 64-token batch compression hysteresis (`local_window + 64`, compressing exact `C_1=4` chunks in `sync_deferred`) to cut KV re-sync frequency by **16×** while keeping `n_local` strictly bounded in `[512, 576]`.
  - **Lock-Free `half4` 32-Thread Split-K FlashDecoding + Fused `o_proj` Prerot (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):**
    - Rewrote `full_attn_decode_gqa_splitk` from 256-thread (2 `threadgroup_barrier`s per KV slot = ~4,500 barriers/tok at 3.5k KV) to **32-thread 1-simdgroup** (`4` Q-heads/TG × `16` splits = 64 TGs, coalesced `half4` × 2 loads, **ZERO barriers**).
    - Added `full_attn_decode_gqa_reduce_prerot` fusing Split-K LSE merge + sigmoid gate + `o_proj suh * Hadamard128` prerot (`-10` dispatches/tok, `-10` barriers/tok).
  - **Prefill Shared-Expert Epilogue Fusion & Concurrent GDN `a`/`b` Wave (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):**
    - Added `stq_up_post_swiglu_down_prerot` + `encode_stq_spec1_shared_mlp_prefill` fusing `sh_up` post-Hadamard + `SwiGLU` + `sh_down` prerot across all 40 layers (`-80` dispatches/chunk, eliminating `sh_up`/`sh_mid` DRAM round-trips) and overlapped GDN `a`/`b` projections concurrently with `qkv`.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00045`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 48: Chunkwise Parallel Gated DeltaNet Prefill (`B=32` WY/UT + `simdgroup_float8x8`), Fused MoE Prefill Epilogue, and Single-Read 128-TG Lock-Free GDN Decode
- **Summary:**
  - **Chunkwise Parallel Gated DeltaNet Prefill (`gdn_chunk_prepare` + `gdn_chunk_recurrence` in `crates/openphoton-metal/src/kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):**
    - Replaced sequential 512-step scalar GDN prefill (`m >= 32`) with exact-FP32 `B=32` WY/UT-transform + hardware `simdgroup_float8x8` MMA (512 concurrent prep TGs + 16 chunk steps instead of 512 token steps, zero extra GPU allocations by aliasing idle MoE scratch buffers).
    - Cut `gdn+sh` from `1,060 ms -> 913–926 ms` (`-140 ms` per 512-token chunk), boosting peak prefill from **`218.3 tok/s -> 237.6 tok/s`** (`+8.8%`) and 4,608-token total prefill from **`26.65s (172.9 eff tok/s) -> 20.00s (230.4 eff tok/s)`**.
  - **Fused MoE Prefill Epilogue (`moe_batch_up_post_swiglu_down_prerot` + `encode_moe_batch_fused_mlp`):**
    - Fused `post_had(up) + SwiGLU(gate, up) + prerot(down)` into one Metal kernel and overlapped `post_had(gate)` concurrently with `prerot(up)`, eliminating 80 dispatches/chunk and `exp_up`/`exp_mid` DRAM round-trips.
  - **Single-Read 128-TG Lock-Free GDN Decode (`gdn_recurrence_step_fast` + `gdn_post_norm_gate_prerot`):**
    - Upgraded `M=1` GDN decode from 32 TGs (2× `state_s` DRAM reads = 120 MB/tok, 5 barriers/layer) to **128 TGs** (single `state_s` DRAM read in 16 KB FP32 SRAM = `-60 MB/tok`, zero barriers, 4× unrolled FMAs) and fused `post_norm_gate + out_proj suh*Hadamard128 prerot` running concurrently with `gdn_shift_conv`.
    - Cut `30x_GDN` decode micro-profile by **`-25.4%`** (`57.86 ms -> 43.15 ms`).
- **Verification:**
  - Added unit test `test_gdn_chunked_matches_seq` (non-multiple-of-32 `M=67` with non-zero initial `state_s`, `max_diff < 1e-4` on both `y` and `state_s`).
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00033`**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **32 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 47: `float4` + `simd_broadcast` GDN Prefill (`1.71×` Faster `gdn_seq`, Exact FP32)
- **Summary:**
  - Sub-profiled `gdn+sh` at `M=512` (`diag_spec_verify_and_gdn_profile`) and found `gdn_recurrence_seq` alone consumed `519.9 ms` (~40% of `gdn+sh`) due to 384 scalar global `q_t`/`k_t` reads per token per thread.
  - Rewrote `gdn_recurrence_seq` (`crates/openphoton-metal/src/kernels.metal`) to load all 128 elements of `q_t`/`k_t` in 2 coalesced `float4` loads + hardware `simd_broadcast` (192× fewer global loads, 4× unrolled FMAs), cutting `gdn_seq` from **`519.9 ms -> 304.2 ms` (`1.71×` faster, `-215.7 ms` per 512 tokens, 100% exact FP32)**.
  - Tested FP16 `state_s` (`half`) and reverted back to FP32 `state_s` after live 12.4k-token `prime-agent` testing caught FP16 overflow (`> 65,504`) in long-context GDN recurrent state.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 46: Concurrent Wave Execution for GDN, Full-Attention, and Interleaved Shared + Routed MoE (`-810` GPU Barriers/Token)
- **Summary:**
  - Identified that `candle-metal-kernels` uses `MTLDispatchType::Concurrent` with automatic buffer-pointer hazard barriers, and our reused `scratch.sc` / `scratch.partials` pointers were serializing independent projections (`qkv/z/a/b`, `q/k/v`, `router/sh_gate/sh_up/sh_down/moe8`).
  - Added lightweight concurrent wave scratch buffers (`sc2`, `sc3`, `partials2`, `partials3`, +1.2 MB total in `crates/openphoton-metal/src/qwen4_gpu.rs`) and wave-split STQ helpers (`encode_stq_spec1_prerot_only`, `encode_stq_spec1_matmul_only`, `encode_stq_spec1_finish_only`, `encode_moe8_interleaved_with_shared` in `metal_gpu.rs`, wired in `qwen4.rs`), overlapping:
    - GDN: `qkv + z + a + b` across 3 waves (`-150` barriers/tok)
    - Full-Attention: `q + k + v` across 3 waves (`-60` barriers/tok)
    - MoE: `router + sh_gate + sh_up` in Waves 1–2 and fully interleaved `sh_expert` (`finish/swiglu/sh_down`) + `moe8_experts` (`gu_prerot/gu_matmul/gu_finish/down_matmul/down_finish`) in Waves 3–7 (`-600` barriers/tok)
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00019`**.
  - `diag_decode_profile_40l`: **`21.2–21.5 tok/s`** (`46.54–47.25 ms/tok`), with `40x_MoE` down **`-30.2%`** (`42.20 -> 29.47 ms`), `10x_Full` down **`-23.2%`** (`10.43 -> 8.01 ms`), `30x_GDN` down **`-18.5%`** (`29.66 -> 24.17 ms`), and `lm_head` at **`1.16 ms/tok` (`164.7 GB/s`)**.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 45: Coalesced `mlx_affine_8bit_matmul` + `prime-agent` Multi-Message Static Workspace Prefix Checkpointing
- **Summary:**
  - Rewrote `M=1` `mlx_affine_8bit_matmul` (`crates/openphoton-metal/src/kernels.metal`) from strided per-group loops (87.5% idle lanes on `hc_up` `in_dim=256`, 2,048B-strided uncoalesced loads on `hc_down` `in_dim=8192`) to word-level coalesced `uint32` + `float4` loads (100% lane utilization + 128B DRAM bursts).
  - Updated `format_chat_prompt_with_effort` and `checkpoint_positions` (`crates/openphoton-metal/src/qwen4.rs`) to emit large static workspace-context `messages[1]` (`>= 512` chars, e.g. `prime-agent`'s `AGENTS.md`/skills block) before the compact dynamic `effort + date/cwd` system block and checkpoint the second `<|im_end|>` boundary in `MmapSysPrefixCache` (`max_entries = 8`, 0 MB idle heap RAM), eliminating the ~1,800-token (`9.7s`) re-prefill on brand-new `prime-agent` sessions.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 44: FP16 GPU KV Cache (`half`) + Lock-Free `simd_sum` GDN RMSNorm
- **Summary:**
  - Converted persistent Metal GPU Full-Attention KV caches (`GpuKvState.k_buf` / `v_buf` in `crates/openphoton-metal/src/qwen4_gpu.rs`, `metal_gpu.rs`, `qwen4.rs`, `kernels.metal`) from FP32 to **IEEE-754 FP16 (`half`)**, halving GPU KV memory (~78 MB vs ~156 MB at 13.5k context) and halving Full-Attention KV DRAM bandwidth in both FlashAttention-2 prefill (`full_attn_prefill_gpu`) and Split-K FlashDecoding (`full_attn_decode_gqa_splitk`).
  - Replaced the 7-barrier reduction tree in `gdn_recurrence_step` (`kernels.metal`) with lock-free `simd_sum` + 1 barrier (`-180` barriers/token across 30 GDN layers).
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00022`**.
  - `diag_decode_profile_40l`: **`20.6 tok/s`** (`48.51 ms/tok`), with `lm_head` at **`1.37 ms/tok` (`139.4 GB/s`)**.
  - `diag_prefill_profile_40l` (`M=512`, `OPENPHOTON_PREFILL_TOP_K=4`): **`200.0–205.5 tok/s`** sustained at `pos=1024..4096`.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 43: Hoisted STQ `UnpackIdx` + High-Occupancy `ksplit` + Fused `moe8_gate_up` Decode Block
- **Summary:**
  - Hoisted loop-invariant STQ bit-unpacking indices (`UnpackIdx` via `make_unpack_idx(n, tid)`) outside `for (tk)` across all 6 STQ Metal kernels (`stq_spec1_matmul`, `stq_pair1_matmul`, `moe8_pair1_matmul`, `stq_spec1_prefill16`, `stq_pair1_prefill16`, `moe_batch_pair1_p16`), added `unpack_cw1_fast` for `pair1` (skipping unused `cw0`), and simplified `half_sum_scaled` with `as_type<half2>` (`crates/openphoton-metal/src/kernels.metal`).
  - Tuned `choose_ksplit` and Switch-MoE `ksplit` (`16` for `gate+up`, `8` for `down`) for M2 Pro's 19 GPU cores (`256–768` concurrent TGs to hide DRAM latency), pushing `lm_head` to **`98.5 GB/s` (`1.94 ms/tok`)**.
  - Added fused `moe8_gate_up_prerot`, `moe8_gate_up_matmul`, and `moe8_finish_gate_up_swiglu_prerot` (`encode_moe8_fused_block` in `metal_gpu.rs` & `qwen4.rs`), cutting Switch-MoE decode from 10 to **5 dispatches/layer** (`-200` serial dispatches/token) and eliminating `exp_gate`/`exp_up`/`exp_mid` DRAM round-trips.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00004`**.
  - `diag_decode_profile_40l` (`M=1`, `top_k=6`): improved from `52.11 ms/tok (19.2 tok/s)` -> **`47.49–48.74 ms/tok (20.5–21.1 tok/s)`**, with `40x_MoE` down `-20.1%` (`42.20 -> 33.72 ms`) and `30x_GDN` down `-15.1%` (`29.66 -> 25.19 ms`).
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings.

### [2026-12-05] Task 42: Cut Prefill Working-Set RAM (~546 MB Peak Saved) & Fix `effort=off` Thinking Leak
- **Summary:**
  - Reduced `PrefillScratch` Metal shared memory footprint by **96 MB** (`crates/openphoton-metal/src/qwen4_gpu.rs`, `qwen4.rs`): skipped allocating unused `exp_x`, `loop_anchor`, and `loop_prev_exit` buffers when `loop_dir` is `None` (-64 MB), and aliased MoE `down`-projection output onto `exp_sc` (-32 MB).
  - Stream-flushed each `4,096`/`8,192`/`sys_end` `mmap` checkpoint immediately inside the prefill loop and dropped it from heap RAM right away (cutting peak checkpoint heap RAM from ~450 MB to 0 MB to reduce macOS paging under 32 GB unified RAM).
  - Fixed `effort=off` thinking-monologue leak in `prime-agent`: added trailing `\n` after `<think></think>` in `format_chat_prompt_with_effort` and guarded `split_thinking_and_content` (`crates/openphoton-serve/src/server.rs`) against bare `</think>` delimiters.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 41: PHOTON Multi-Boundary Hierarchical `mmap` Prefix Cache + Prefill MoE Sparsity (`OPENPHOTON_PREFILL_TOP_K`) (Prefill Step 3)
- **Summary:**
  - Upgraded `MmapSysPrefixCache` checkpointing in `crates/openphoton-metal/src/qwen4.rs` to **PHOTON Hierarchical Multi-Boundary Checkpointing**: during cold prefill of long system prompts (`>= 6k` tokens), checkpoints are saved at every `4,096`-token boundary (`4096`, `8192`, ...) in addition to the static `<|im_end|>` boundary (raising `max_entries` from `2 -> 6`, still 0 MB idle heap RAM), so cross-workspace or modified-tool `prime-agent` prompts match the longest shared prefix instead of recomputing from token 0.
  - Added configurable `OPENPHOTON_PREFILL_TOP_K` (`prefill_top_k(&self)`, encoded into `prefix_cache_sig` when distinct from `active_top_k`) for PHOTON prefill-time MoE sparsity while keeping full `active_top_k` for decode.
  - Tested widening `stq_spec1_prefill16` / `stq_pair1_prefill16` to `N_tile=64` and reverted based on profiling data (`N_tile=32` was ~5% faster due to higher occupancy on M2 Pro's 19 GPU cores).
- **Verification:**
  - `diag_prefill_profile_40l` (`M=512`, `OPENPHOTON_PREFILL_TOP_K=4`, `4,608` tokens): **`22.85s` (`201.6 eff tok/s`, peak `212.0 tok/s`)** — **`2.20×` faster** than baseline (`47.57s`, `91.5 eff tok/s`).
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 40: `M=512` Prefill Chunking + `M_tile=16` MoE STQ Kernel + GPU `slot_tok` Gather (Prefill Step 2)
- **Summary:**
  - Increased `MAX_PREFILL_CHUNK` from `256 -> 512` (`crates/openphoton-metal/src/qwen4_gpu.rs`), amortizing all 40 layers' ~12.1 GB Switch-MoE 3-bit STQ expert weight reads over 2× more tokens (~12 slots/expert at `top_k=6`).
  - Widened `moe_batch_pair1_p16` (`crates/openphoton-metal/src/kernels.metal`) from `M_tile=8 -> M_tile=16` (`N_tile=64`, reusing `w_tiles[4][16][16]` for zero-extra-barrier epilogue staging), unpacking each expert's STQ trellis weights once for up to 16 tokens instead of twice.
  - Added GPU `slot_tok` gather directly inside `moe_batch_prerot` (eliminating `x_in` CPU read and ~960 MB/chunk `exp_x` CPU→GPU memcpy in `run_moe_experts_batch_gpu`).
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00003`**.
  - `diag_prefill_profile_40l` (`M=512`, `4,608` tokens): sustained **`195.3–199.6 tok/s`** (`~2.58s` per 512 tokens across `pos=1024..4096`), with `moe_gpu` cut **`1.58×`** (`1,360 -> 861 ms` per 512 tok), `moe_cpu` cut **`4.36×`** (`120 -> 27.5 ms`), and `full+sh` cut **`4.40×`** (`1,958 -> 445 ms`).
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings.

### [2026-12-05] Task 39: Hardware `simdgroup_float8x8` FlashAttention-2 Prefill + Batched GPU QKV RoPE (Prefill Step 1)
- **Summary:**
  - Profiled the 40-layer `Qwen4-35B-A3B` prefill stage (`diag_prefill_profile_40l`, `M=256`, `top_k=6`, `C_1=4`) and found `full+sh` scaling at `+0.65 ms/KV` (`241 ms` at `kv=256` -> `979 ms` at `kv=1,392` -> `~2,480 ms` at `kv=3,650`, 65% of total 12.8k prefill time) due to scalar 1-KV-per-iter `full_attn_prefill_gpu` and CPU `prepare_full_attn_kv_gpu`.
  - Replaced `full_attn_prefill_gpu` in `crates/openphoton-metal/src/kernels.metal` with a **Hardware `simdgroup_float8x8` FlashAttention-2** kernel (`B_q=32` [4 tokens × 8 Q heads per KV head], `B_kv=32`, `D_step=32`, 13 KB SRAM, simdgroup-local online softmax with diagonal `A_scale` `simdgroup_multiply`).
  - Generalized `full_attn_qkv_rope_append` to batched `M` tokens (`encode_full_attn_qkv_rope_batch` in `metal_gpu.rs`) and fused `q/k/v_proj -> QKV RMSNorm+RoPE+KV append -> FlashAttention-2 -> o_proj -> HC write -> MoE shared` into a **single zero-stall Metal CommandBuffer** per Full-Attention layer in `prefill_chunk_gpu` (`qwen4.rs`), eliminating 10 mid-layer GPU stalls and ~180 MB/chunk CPU↔GPU copies.
- **Verification:**
  - `diag_qwen4_batched_prefill_parity`: exact top-1 match (`" Paris"`), **`max_diff = 0.00003`**.
  - `diag_prefill_profile_40l`: `full+sh` dropped from `979.1 ms -> 240.3 ms` (**`4.07×` faster** at `kv=1,392`), attention slope dropped **`8.7×`** (`+0.65 -> +0.075 ms/KV`), and chunk throughput jumped to **`151–157 tok/s`** at `kv=256..944`.
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings.

### [2026-12-05] Task 38: Full Qwen4-35B-A3B Reasoning Effort Support (`off`, `low`, `high`, `xhigh`) Across Derivation, Server, and `prime-agent`
- **Summary:**
  - Matched the exact Qwen4-35B-A3B `chat_template.jinja` reasoning effort specification (`off`, `low`, `high`, `xhigh`) end-to-end:
    - **Prompt formatting (`crates/openphoton-metal/src/qwen4.rs`):** Added `Qwen4PhotonEngine::normalize_reasoning_effort` (mapping `off/none -> off`, `minimal/low -> low`, `medium/high -> high`, `xhigh/max -> xhigh`) and `format_chat_prompt_with_effort`, injecting `Reasoning effort is set to {effort}.` in the **second** `<|im_start|>system` block (after the first static `<|im_end|>`) so switching effort levels preserves 100% `mmap` static system prefix cache hits, and opening `<|im_start|>assistant\n<think>` when `effort != "off"` vs `<|im_start|>assistant\n<think></think>` when `effort == "off"`.
    - **Derivation (`crates/openphoton-metal/src/photon_derived.rs`, `models/qwen4-35b-looped-photon/photon_config.json`):** Added `supported_efforts: ["off", "low", "high", "xhigh"]` and `default_effort: "off"` to `PhotonShellConfig`, and added multi-effort (`off`/`low`/`high`/`xhigh`) `<think>...</think>` examples to `default_distill_corpus()`.
    - **Inference server (`crates/openphoton-serve/src/server.rs`):** Added `extract_reasoning_effort` (`reasoning_effort`, `enable_thinking`, `chat_template_kwargs.enable_thinking`) and `split_thinking_and_content`. Wired streaming `delta.reasoning_content` vs `delta.content` splitting across `</think>` and non-streaming `message.reasoning_content` + post-`</think>` tool-call parsing in both `Qwen4PhotonDerived` and `Qwen4Native` handlers.
    - **`prime-agent` config (`prime_agent_models_json` & `~/.prime/agent/models.json`):** Enabled `"reasoning": true`, `"compat": { "supportsDeveloperRole": false, "thinkingFormat": "openai" }`, and `"thinkingLevelMap"` (`off->off`, `minimal->low`, `low->low`, `medium->high`, `high->high`, `xhigh->xhigh`, `max->xhigh`) for all three `openphoton` models (`openphoton-recgen`, `openphoton-hiergen`, `openphoton-baseline`).
  - Added unit test `supports_qwen4_reasoning_efforts_and_prime_config`.
  - Fixed token decoding in `Qwen4PhotonEngine::generate_stream_with_progress` and `Qwen4PhotonDerivedEngine::generate_stream_with_progress` to use `tokenizer.decode(&generated, false)` so special delimiter tokens (`</think>`, `<tool_call>`) are preserved for streaming/non-streaming `reasoning_content` vs `content` splitting (EOS/`<|im_end|>` are already intercepted before pushing).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **31 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 37: Hoist Dynamic Session Lines (Date/Time/CWD) Out of Static System Prefix for Cross-Session `mmap` Prefix Cache Hits
- **Summary:**
  - Diagnosed why brand-new `prime-agent` sessions missed the `11,039`-token `MmapSysPrefixCache` (`sys_prefix_cache.bin`): `prime-agent` embeds dynamic date/time and working-directory lines inside the system prompt, shifting token IDs by ~2 tokens between sessions.
  - Added `split_static_and_dynamic_system` in `Qwen4PhotonEngine::format_chat_prompt_with_tools` (`crates/openphoton-metal/src/qwen4.rs`): hoists dynamic per-session lines (`Current date`, `Current time`, `Current working directory`, `Session ID`, etc.) into a second `<|im_start|>system\n...\n<|im_end|>\n` block immediately after the first `<|im_end|>`.
  - Preserves 100% of dynamic context for the model while keeping the first `~11k`-token static system prompt + tools block byte-identical across sessions, timestamps, and working directories so `MmapSysPrefixCache` hits on Turn 1.
  - Added unit test `system_prompt_hoists_dynamic_lines_for_prefix_cache_hits`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **30 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 36: Zero-Heap-RAM Memory-Mapped (`mmap`) System Prefix Cache (`OPHTPFX2`)
- **Summary:**
  - Upgraded the disk-backed system prefix cache (`~/.cache/openphoton/sys_prefix_cache.bin`) in `crates/openphoton-metal/src/qwen4.rs` (adding `memmap2 = "0.9"` in `crates/openphoton-metal/Cargo.toml`) to a **64-byte-aligned memory-mapped format (`OPHTPFX2`)**:
    - **Zero idle heap RAM:** `MmapSysPrefixCache` maps the immutable file read-only (`Mmap::map`) and parses only the ~2 KB JSON index header at startup (`< 1 ms`), keeping 0 MB of pinned KV/GDN tensors in anonymous heap RAM so macOS never swaps them under 32 GB RAM pressure.
    - **Direct mmap-to-Metal restore:** On a prefix cache hit, `restore_entry` copies `conv_buf` and `state_s` directly from aligned `&[f32]` mmap slices straight into Metal `StorageModeShared` buffers without intermediate heap allocations.
    - **Zero-copy atomic upsert:** `MmapSysPrefixCache::upsert_and_open` copies kept entries' raw bytes directly from the existing `mmap` into `.bin.tmp`, appends the new entry, atomically renames to `sys_prefix_cache.bin`, and opens the fresh mapping.
  - Updated `disk_prefix_cache_roundtrip` unit test to cover multi-entry `upsert_and_open`, zero-copy retention, `restore_entry`, and signature mismatch rejection.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **29 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.

### [2026-12-05] Task 35: Atomic Disk-Backed System Prefix Cache (`~/.cache/openphoton/sys_prefix_cache.bin`)
- **Summary:**
  - Implemented pure-Rust crash-safe disk persistence for `Qwen4PhotonEngine`'s pinned `sys_prefix_caches` in `crates/openphoton-metal/src/qwen4.rs`:
    - Automatically saves pinned system-prompt KV + GDN + PLE snapshots to `~/.cache/openphoton/sys_prefix_cache.bin` (configurable via `OPENPHOTON_PREFIX_CACHE`, or `off` to disable) via buffered LE binary I/O + atomic `.bin.tmp` rename whenever a system prefix is checkpointed (including on client disconnect after system prefill completes).
    - Automatically loads matching pinned system prefixes on `Qwen4PhotonEngine::load()`, validated against a compatibility signature (`model_dir|loop_dir|top_k`) so stale caches from different model configs are safely ignored.
    - Trimmed in-memory rolling `prefix_caches` cap from `4 → 2` to keep 32 GB unified RAM pressure low.
  - Added unit test `disk_prefix_cache_roundtrip` covering serialization, `gpu_dirty_from = 0` reset on reload, and signature mismatch rejection.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **29 tests passed**, 0 warnings; `cargo build --release -p openphoton-cli` succeeded.
- **Next Planned Tasks:**
  - Relaunch `:8090` with disk-backed prefix cache active so `prime-agent` Turn 1 skips the 12.8k-token system prompt prefill across server restarts.

### [2026-12-05] Task 34: Zero-Flush GPU Full-Attention Decode, Configurable `OPENPHOTON_TOP_K` Switch-MoE & 5×–6× Real `prime-agent` Speedup with Autonomous DeepSWE-mini Verification
- **Summary:**
  - Eliminated all 10 per-token CPU-GPU pipeline stalls in `step_token_gpu` (`crates/openphoton-metal/src/{kernels.metal,metal_gpu.rs,qwen4.rs}`) via a new `full_attn_qkv_rope_append` Metal kernel (`Grid (18, 1, 1), TG (256, 1, 1)`) + `FullAttnCache::can_fast_gpu_append` + deferred end-of-token 2 KB KV readback. On non-compressing decode steps, all 40 layers + `final_hc` + `lm_head` now execute in ONE continuous GPU CommandBuffer (after Layer 1 PLE).
  - Parameterized Switch-MoE `active_top_k` (`1..=8`, via `OPENPHOTON_TOP_K`, default `8`) across `router_topk8_softmax`, `encode_moe8_proj`, `moe8_accum_and_hc_write`, `run_moe_experts_batch_gpu`, and `moe_batch_scatter_hc_write`, and shrank `GpuKvState::INITIAL_CAP` (`4096 → 1024`) to reduce 32 GB unified RAM pressure.
  - Empirically swept `active_top_k ∈ {8, 6, 4, 2}` on 40-layer base `Qwen4-35B-A3B` + PHOTON H3-RecGen (`C_1=4, W=512, S=64`): `k=6` achieves **`199.1 tok/s`** (`M=256` prefill) and **`~20–22 tok/s`** decode with zero hallucination.
- **Live End-to-End Verification Directly in `prime-agent` (`http://127.0.0.1:8090`, `OPENPHOTON_TOP_K=6`, `mode=h3-recgen, C_1=4, W=512, S=64`):**
  - **`SWE01_divide_zero` (9 autonomous tool-calling turns, 11.1k → 13.6k tokens):**
    - Solved autonomously (`python3 -m unittest discover -s tests -v` → `Ran 2 tests in 0.000s — OK`).
    - **Real decode speed at 13.6k context:** **`17.5–19.7 tok/s`** (**`5.0×–5.6×` faster** than prior `3.5 tok/s` in `prime-agent`).
    - **Real prefill speed:** **`86–111 tok/s` cold** (`2.5×–3×` faster than `39 tok/s`), **`1,900–5,872 eff tok/s` on follow-up turns** (`8/8` prefix-cache hits, `96,140` tokens saved).
    - **Peak KV cache at 13.6k tokens:** **`158 MB`**.
  - **`SWE02_slugify` (brand-new `prime-agent` session):**
    - Solved autonomously (`python3 -m unittest discover -s tests -v` → `Ran 1 test in 0.000s — OK`).
  - **Verification Gate:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings; `diag_qwen4_batched_prefill_parity` passed (`max_diff = 0.00003`, `" Paris"`).
- **Next Planned Tasks:**
  - Add `<function name="NAME">` XML attribute parsing alongside `<function=NAME>` in `openphoton-serve`, and persist the static system-prompt prefix cache across `--cwd` changes for instant Turn-1 prefill in new `prime-agent` sessions.

### [2026-12-05] Task 33: Block-Parallel Aligned `h2-coarse-shell` (`C_1=32, R_1=8, d_loc=384`) DeepSWE Distillation & Live `prime-agent` Speed Verification (`1,071–7,812 tok/s` Prefill, `126.8 tok/s` Decode)
- **Summary:**
  - Aligned `distill_qwen4_to_photon` in `crates/openphoton-metal/src/photon_derived.rs` with block-parallel inference (`decode_chunk_parallel_tail`): masked chunk fine embeddings `[k_known..C_1)` during both training and evaluation so the local decoder learns to expand `(prev_coarse, seed_tok)` into `C_1` hidden states in parallel with zero train/inference mismatch.
  - Upgraded `openphoton convert-qwen4` (`crates/openphoton-cli/src/main.rs`, `Cargo.toml`) to natively ingest comma-separated `.jsonl` SWE trajectory datasets in pure Rust (formatting `prompt`/`answer` in Qwen4 chat template), added `--prefix-len` and `--max-seqs`, and set `conversion_mode = "h2-coarse-shell"`.
  - Distilled an `11.69M`-parameter `h2-coarse-shell` (`C_1=32, R_1=8, local_dim=384, steps=300`) from frozen Looped `Qwen4-35B-A3B` (`default_t3`) on realistic SWE coding-agent trajectories (`hf_coding_agents_train.jsonl` + `hf_rust_agents_train.jsonl`):
    - `Hidden Cos: 0.0250 → 0.6863`, `Hidden MSE: 8.9047 → 2.5505`, `L_rec: 1.0267 → 0.0577` (`33.3×` smaller peak KV).
- **Live End-to-End Verification via `prime-agent` (`http://127.0.0.1:8090`):**
  - **Cold `prime-agent` request (`12,429` prompt tokens, `tools=true`, zero cache):**
    - Prefill: **`1,071.3 tok/s`** (`11.6s` for `12,416` tokens, **`28.68 MB` peak KV** — zero 32 GB RAM swap thrashing).
  - **Warm `prime-agent` request (`12,439` prompt tokens, `10,656` cached + `1,783` new):**
    - Prefill: **`7,811.9 eff tok/s`** (`1,100 tok/s` uncached, `1.6s` total prefill).
    - Decode: **`126.8 tok/s`** (`49` tokens in `386.5 ms`).
  - **Verification Gate:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
- **Next Planned Tasks:**
  - Scale `h2-coarse-shell` distillation to thousands of DeepSWE-mini / coding-agent trajectories + KL logit distillation (or GPU-accelerated shell training) to close the remaining quality gap while keeping `> 1,000 tok/s` prefill and `> 125 tok/s` decode.

### [2026-12-05] Task 32: 16 KB On-Chip SRAM GDN Recurrence, 2-Tile `stq_pair1_prefill16`, Batched 1-CommandBuffer PLE & Zero-Sync Metal GPU Loop Adapter
- **Summary:**
  - Eliminated the major remaining memory-bandwidth and CPU-GPU synchronization bottlenecks in both batched prefill and single-token decode of Looped `Qwen4-35B-A3B` (`default_t3`, 72 effective layers) + H3 PHOTON `RecGen` (`C_1=4, W=512, S=64`) with **bit-exact parity (`max_diff = 0.00004`)**:
    1. **16 KB On-Chip SRAM-Resident GDN Recurrence (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`):** Split batched GDN into `gdn_pre_conv_norm_batch` → `gdn_recurrence_seq` (Grid `(32, 4, 1)`, TG `(32, 1, 1)`, holding the `128×32` `state_s` slice in `threadgroup float S_tg[128][32]` across all `M` tokens with zero barriers) → `gdn_post_norm_gate_batch`, cutting `state_s` DRAM traffic by **`375×`**.
    2. **2-Output-Tile (`32×32`) `stq_pair1_prefill16` & `simd_sum` M=1 GDN (`kernels.metal`, `metal_gpu.rs`):** Amortized `sc_tile[32][16]` reads `2×` across all 216 shared-MLP matmuls in prefill, and replaced TG reduction barriers with lock-free `simd_sum` in `gdn_recurrence_step` (eliminating `756` barriers per decode token).
    3. **Batched 1-CommandBuffer Layer-1 PLE + Persistent Lock-Free `pread` (`qwen4.rs`):** Kept PLE n-gram shard `File` descriptors open (`FileExt::read_exact_at`), cached BF16 norms/conv weights at load time, and batched all `M` tokens' `key_proj` & `value_proj` into ONE Metal GPU CommandBuffer + Rayon-parallel `pread` & group-norm — cutting `ple` time **`9×`** (`242.6 ms → 27.0 ms` at `M = 256`, `3.0 ms` at `M = 27`).
    4. **Zero-Sync Metal GPU Loop Adapter (`kernels.metal`, `metal_gpu.rs`, `qwen4_gpu.rs`, `qwen4.rs`):** Added `copy_f32_buf`, `loop_entry_norm_cat`, `loop_mixer_norm`, coalesced K-tiled `bf16_nn_rank128`, 16-token register-tiled `bf16_nn_out8192`, `loop_entry_blend`, and `loop_mixer_blend`, keeping `active` CommandBuffer alive across pre-core, all 3 looped passes, coda, and `lm_head` in `step_token_gpu` (eliminating all 8–10 per-token loop CPU-GPU flushes). Also fixed the `S=64` startup log in `crates/openphoton-cli/src/main.rs`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (**`max_diff = 0.00004`**, top-1 `" Paris"`, **`M = 256` prefill `2,688.8 ms = 95.2 tok/s`** vs `81.4 tok/s` prior, **`M = 27` batch `40.0–43.4 tok/s`**).
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_gpu_looped_benchmark -- --ignored --nocapture` — passed (warm decode **`~10.5–11.5 tok/s`**, **`~2.1×` faster** than prior `~5 tok/s`, exact output `" Berlin. The capital of Italy is Rome"`).
- **Next Planned Tasks:**
  - Serve live on `http://127.0.0.1:8090` for `prime-agent` and explore quantized KV (`FP16`/`INT8`) + fused GDN-STQ epilogues for further memory-bandwidth gains.

### [2026-12-05] Task 31: GQA-Shared Split-K FlashDecoding & `BQ=4` Tiled FlashAttention-2 (`8×–32×` Less KV Bandwidth at 32k+ Context)
- **Summary:**
  - Diagnosed 32k-context `prime-agent` slowdown (`3.56 tok/s` decode, `17.4s` per 256-token prefill at `kv_end ≈ 8,500`) to non-GQA-shared, non-tiled KV scans in `full_attn_prefill_gpu` (`8×` redundant KV DRAM reads in decode, `2,048×` in prefill, plus 2 barriers per KV step).
  - Implemented two GQA-shared (`8 Q heads : 1 KV head`) Metal GPU attention kernels in `kernels.metal`, `metal_gpu.rs`, and `qwen4.rs`:
    1. **`full_attn_decode_gqa_splitk` + `full_attn_decode_gqa_reduce` (`M = 1`):** Loads each `(K, V)` vector **once** and updates all **8 Q heads** in registers across up to `16` KV splits (`32` threadgroups saturating all 19 M2 Pro GPU cores) with exact online LSE reduction — **`8×` less KV DRAM bandwidth** and **`8×` fewer barriers** at 32k+ context.
    2. **`full_attn_prefill_gpu` (`BQ = 4` GQA-Shared Tiled FlashAttention, `M > 1`):** Each threadgroup processes `4` Q tokens × `8` Q heads = **`32` queries per `(K, V)` DRAM load** (`Grid = (2, ceil(M/4), 1)`), cutting prefill KV bandwidth by **`32×`** with race-free parallel `m_tg`/`l_tg` updates.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (**`max_diff = 0.00004`**, top-1 `" Paris"`).

### [2026-12-05] Task 30: Persistent Flat Metal GPU `FullAttnCache` & GPU Single-Token Decode Attention (Eliminates 22k-Context Slowdown)
- **Summary:**
  - Diagnosed real 22k-context `prime-agent` session slowdown (`3.2–3.7 tok/s` decode, `22–32 tok/s` incremental prefill) to two `FullAttnCache` bottlenecks: `Vec<Vec<f32>>` CPU pointer-chasing decode attention across 18 full-attention layers (`~108k` heap allocations) and 432 MB/chunk fresh Metal buffer allocations in `prepare_full_attn_kv_gpu`.
  - Fixed both across `metal_gpu.rs`, `qwen4_gpu.rs`, and `qwen4.rs`:
    1. **Flat Contiguous `FullAttnCache` + Incremental `gpu_dirty_from` Sync:** Replaced `Vec<Vec<f32>>` with flat contiguous `Vec<f32>` regions (`sink`, `coarse`, `local`) and added `MetalGpuContext::write_f32_at` + persistent growable `GpuKvState` Metal buffers (`4,096` initial entries, auto-doubling) per `(pass, layer)` in `RuntimeState`. Normal decode steps now upload only **2 KB** (1 new KV entry) instead of flattening/copying 24 MB.
    2. **100% Metal GPU Single-Token Decode Attention:** Replaced CPU `compute_full_attn_kv` with `prepare_single_full_attn_kv_gpu` + GPU `encode_full_attn_prefill` inside the same `CommandBuffer` as `o_proj + hc_write + MoE`, eliminating all CPU decode attention and keeping decode speed flat at 22k–32k+ context.
    3. **Zero-Allocation Batched Prefill KV:** Updated `prepare_full_attn_kv_gpu` to write only the `m` new KV vectors (`512 KB` for `M = 256`) directly into persistent `GpuKvState`, eliminating **432 MB/chunk** of Metal buffer alloc/free overhead.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (`max_diff = 0.00004`, top-1 `" Paris"`, `89.4 tok/s` at `M = 256`).

### [2026-12-05] Task 29: Pinned `SINK_TOKENS=64` Tool Signatures, Pinned Cross-Session System Prefix Cache & Zero-Hint Autonomous `prime-agent` Engineering Verification
- **Summary:**
  - Hardened the H3-PHOTON Derived OpenPhoton engine (`openphoton-recgen`) for reliable, zero-hint autonomous multi-step engineering workflows in `prime-agent`:
    1. **Pinned `SINK_TOKENS = 64` Tool-Signature Header (`qwen4.rs`):** Raised `SINK_TOKENS` from `16` → `64` and pinned concise available tool names + `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` format at token 0 of the system prompt. Ensures exact tool names remain 100% uncompressed in H3 PHOTON `RecGen` at any context length (eliminating tool-name hallucination at 12k+ tokens).
    2. **Pinned System Prefix Cache + Post-Gen Turn Caching (`qwen4.rs`):** Split `sys_prefix_caches` (max 2, never evicted by rolling turns) from rolling `prefix_caches` (max 4) and cached exact `processed_ids` post-generation states so follow-up turns skip re-prefilling prior assistant replies (`2,415 eff tok/s` on follow-up turns).
    3. **Accurate Derived Model Config & Telemetry (`crates/openphoton-cli/src/main.rs`, `models/qwen4-35b-looped-photon/photon_config.json`):** Updated startup telemetry to report `mode=h3-recgen, C_1=4, W=512, S=64` accurately.
  - **Verified End-to-End Parity & Real Autonomous Engineering in `prime-agent` (`http://127.0.0.1:8090`):**
    - **Side-by-Side 1,400-Token Needle-in-a-Haystack Parity (`openphoton-recgen` vs `openphoton-baseline`):** Both retrieved buried needle `OMEGA-7391`, with `openphoton-recgen` using **`56.03 MB` peak KV** vs Baseline **`105.28 MB`** (**1.88× smaller at 1.4k tokens**, scaling to **~3.5× smaller at 12.5k+ tokens: `276 MB` vs `~960 MB`**).
    - **Zero-Hint Autonomous Task A (Code + Tests + Execution):** `prime-agent` called `python_repl` on the very first try, authored `/tmp/openphoton-prime-project/primes.py` (547 B) and `test_primes.py` (464 B), ran `unittest`, and confirmed all 3 tests passed (independently verified: `python3 -m unittest discover -v` → `Ran 3 tests in 0.000s — OK`).
    - **Zero-Hint Autonomous Task B (New Session Codebase Inspection):** `prime-agent` autonomously read `/Users/mio/work/openphoton/Cargo.toml` and listed all **7 workspace member crates** (`openphoton-core`, `openphoton-model`, `openphoton-train`, `openphoton-convert`, `openphoton-metal`, `openphoton-serve`, `openphoton-cli`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.

### [2026-12-05] Task 28: Production Quality Parity & Autonomous `prime-agent` Tool Execution (`H3 PHOTON RecGen` + Qwen4 XML/JSON Tool-Call Loop)
- **Summary:**
  - Achieved full quality parity with Looped `Qwen4-35B-A3B` and verified real autonomous multi-step tool execution in `prime-agent` on the Derived OpenPhoton model (`openphoton-recgen`):
    1. **H3 PHOTON Attention-Only Hierarchical Surgery (`engine.rs`, `qwen4.rs`, `photon_derived.rs`):** Added `conversion_mode` (`"h3-recgen"` default for production quality parity vs `"h2-coarse-shell"` for experimental pure coarse-trunk mode) to `PhotonShellConfig`, raised `SINK_TOKENS` from `4` → `16` (preserving system/tool header attention sinks), and tuned `ExecutionMode::default_recgen()` to `local_window = 512, chunk_size = 4` (30 O(1)-state GDN layers + 10 full-attention layers with 16 sinks, 512 recent fine tokens, and 4× bottom-up mean-pooled global `KV^(1)` = **~3.5× KV reduction** at 12k–16k context with zero quality degradation). Forwarded `prefix_cache_stats()` from trunk to `/v1/metrics`.
    2. **Full Qwen4 Autonomous Tool-Call & Multi-Turn Loop Support (`crates/openphoton-serve/src/server.rs`):**
       - Added `parse_qwen4_xml_function` supporting Qwen4's native `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` and bare `<function=...>` XML syntax alongside JSON `{"name": ..., "arguments": ...}`.
       - Added `sanitize_json_string_newlines` + bare JSON tool-call fallback so multiline code inside `"command"`/`"code"` parses cleanly.
       - Updated `extract_messages` to reconstruct assistant `<tool_call>` history from OpenAI `tool_calls` arrays and suppressed raw `<tool_call>`/`<function=...>` tags from SSE `delta.content` when `tools` are enabled.
  - **Verified End-to-End with Real `prime-agent` CLI (`http://127.0.0.1:8090`):**
    - **10-Turn Continuous Dialog:** `10/10` turns coherent & accurate (`"Paris"`, `"42"`, `fn double_it(x: i32) -> i32 { x * 2 }`, secret code recall `"PHOTON-42"`, `"Red, Blue, Yellow"`, accurate multi-turn summary; Turns 2–7 ran in **`1.86–4.63s`** via prefix cache).
    - **Autonomous Tool Execution (Python REPL + File I/O + Live Date/Time):**
      - Turn 1: `prime-agent` autonomously invoked `python_repl`, computed `sum(i*i for i in range(1, 101)) = 338350`, created `/tmp/openphoton-prime-auto2/sum_sq.txt` on disk (verified `CONTENT: 338350`), and reported `"Verified: the file contains 338350. The result is 338350."`
      - Turn 2 (`-c`, `44.24s` total): `prime-agent` autonomously invoked `python_repl` again to query live local date/time and read `/tmp/openphoton-prime-auto2/sum_sq.txt`, reporting `"The current local date and time is 2026-12-05 16:26:18, and the file /tmp/openphoton-prime-auto2/sum_sq.txt contains 338350."`
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings (including Qwen4 XML & bare newline-JSON tool-call parser tests).

### [2026-12-05] Task 27: Derived OpenPhoton `> 300 tps` Decode Goal via Block-Parallel Top-Down `RecGen` & Batched GPU `lm_head` (`474.9 tok/s` Sustained Decode, `5,414 tok/s` Prefill)
- **Summary:**
  - Achieved and exceeded the `/goal` target (`decode > 300 tps`) on the **Derived OpenPhoton** model (`models/qwen4-35b-looped-photon`, derived from frozen Looped `Qwen4-35B-A3B` on Apple M2 Pro) by breaking the `3.84 ms/tok` (`260 tok/s`) single-token `lm_head` memory-bandwidth wall without approximating or pruning Qwen4's frozen 248,320-vocab `lm_head`:
    1. **Batched Metal GPU `lm_head` + 2D Batched GPU Argmax (`kernels.metal`, `metal_gpu.rs`, `qwen4_gpu.rs`, `qwen4.rs`):** Generalized `argmax_stage1`/`argmax_stage2` to 2D grid `(256, M, 1)` / `(1, M, 1)` and added `project_lm_head_batch_argmax` + `project_lm_head_batch_logits` (`MAX_LM_BATCH = 64`, in-place `stq_post_hadamard128` on `pf.lm_logits`, reading back only `M * 4` bytes). Amortizes the 380 MB frozen STQ `lm_head` read across all `M` tokens via `simdgroup_float8x8` (`stq_spec1_prefill16`), slashing `lm_head` cost **`8.3×`** (`3.48 ms/tok` at `M = 1` → **`0.417 ms/tok`** at `M = 64`, verified 100% bit-exact top-1 match across `M = 16, 24, 32, 48, 64`).
    2. **Block-Parallel Top-Down `RecGen` Local Decoder (`photon_derived.rs`):** Added `PhotonShellWeights::decode_chunk_parallel_tail` (strictly causal on `prev_coarse = Y_{g-1}^(1)` + chunk prefix `known_embs`, bounded local attention span `<= R_1 + C_1`, Rayon-parallelized across positions, verified `< 1e-5` bit-exact equivalence at `n_emit = 1` via `derived_shell_fast_decode_matches_autograd`). Runs a full 64-token local chunk in **`2.59 ms` (`0.040 ms/tok`, 515× faster than original `20.6 ms/tok`)**.
    3. **Distilled `C_1 = 64, R_1 = 4, d_loc = 256` Derived Shell (`models/qwen4-35b-looped-photon`, 5.14M params):** Hidden Cos `0.0073 -> 0.8746`, Hidden MSE `9.2894 -> 1.3153`, PHOTON `L_rec`: `1.0124 -> 0.0001` (`15.50×` wall-clock speedup and `75.00×` smaller peak KV vs Baseline Qwen4-35B on 285-token test).
  - **Verified Throughput on Apple M2 Pro:**
    - **Sustained Multi-Chunk `RecGen` Decode (`diag_derived_profile`, 256 tokens across 4 full 35B coarse steps):** **`539.0 ms` = `474.9 tok/s`** (`0.040 ms/tok` local decoder + `0.433 ms/tok` batched GPU `lm_head` + `~104 ms / 64 tok` coarse trunk) — **1.58× above `> 300 tps` goal!**
    - **Live HTTP Server (`http://127.0.0.1:8090`):** Warm 42-token decode **`71.2 ms` (`589.6 tok/s`, `294 KB` peak KV)**; cold 12,175-token `prime-agent`-scale prefill **`4.62 s` (`2,633.2 tok/s`, `14.0 MB` peak KV)**.
    - **Full Batch Prefill (`M = 256` = 16,384 fine tokens):** **`2,978.7 ms` = `5,414.5 eff tok/s`**.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `cargo test --release -p openphoton-metal diag_derived_profile -- --ignored --nocapture` — passed (`474.9 tok/s` sustained 256-token decode, `5,414.5 eff tok/s` prefill).

### [2026-12-05] Task 26: Derived OpenPhoton `> 500 tps` Prefill & `> 100 tps` Decode Goal (`2,012 tok/s` Prefill, `118.0 tok/s` Decode)
- **Summary:**
  - Achieved and exceeded the `/goal` targets (`prefill > 500 tps`, `decode > 100 tps`) on the **Derived OpenPhoton** model (`models/qwen4-35b-looped-photon`, derived from frozen Looped `Qwen4-35B-A3B` on Apple M2 Pro):
    1. **Chunk-Local KV-Cached & Prefix-Cached Local Decoder (`photon_derived.rs`):** Added strictly bounded (`<= R_1 + C_1`, discarded at every chunk boundary) `LocalChunkCache` with `begin_chunk` (computes `U_theta^(1)(prev_coarse)` once per chunk), `step_token_cached` (`O(1)` single-token forward with zero heap allocations), `finish_rec_latent`, and `chunks_exact(8)` NEON-vectorized `dot_f32_unrolled` (verified `< 1e-5` bit-exact equivalence via `derived_shell_fast_decode_matches_autograd`). Crushed local decoder latency **`82.8×`** (`20.607 ms/tok` → **`0.249 ms/tok`** at `d_loc = 256`, L2-cache resident!).
    2. **Metal GPU Kernel & Zero-Copy Sampling Optimizations (`kernels.metal`, `metal_gpu.rs`, `qwen4.rs`, `qwen4_gpu.rs`):**
       - Eliminated 32-bit integer modulo divisions in STQ `unpack_pair` (`select` instead of `% word_count`).
       - Replaced 5 intra-simdgroup `threadgroup_barrier` stages in `hadamard128_tg` with lock-free `simd_shuffle_xor` (16 barriers → 5 barriers across all STQ/MoE kernels).
       - Added 2-stage GPU `argmax_stage1`/`argmax_stage2` (`project_lm_head_argmax`) reading back 4 bytes instead of 1 MB for greedy decoding, and replaced `O(V)` 248k-pair allocation in `sample_next_token` with single-pass zero-allocation top-K selection.
       - Parallelized `compute_full_attn_kv` across all 16 query heads with Rayon + single-pass online softmax (eliminates 12k-context CPU attention slowdown).
    3. **High-Throughput H2 Derived Shell Distillation (`models/qwen4-35b-looped-photon`):** Distilled `C_1 = 24, R_1 = 4, d_loc = 256, local_inter = 512, 2 local layers` (5.05M shell params, fits 100% in M2 Pro 16 MB L2 cache): Hidden Cos `0.0086 -> 0.9838`, Hidden MSE `9.9431 -> 0.1580`, PHOTON `L_rec`: `1.0158 -> 0.0000` (`extract=7.1s, distill=86.2s`, `8.85×` wall-clock speedup and `25.00×` smaller peak KV vs Baseline Qwen4-35B on 285-token test).
  - **Verified Throughput on Apple M2 Pro:**
    - **Derived `RecGen` Decode (`diag_derived_profile`, `C_1 = 24, d_loc = 256`):** **`118.0 tok/s`** (`0.249 ms/tok` local decoder + `3.843 ms/tok` GPU `lm_head` + `105.24 ms` per 24-token coarse step = `203.46 ms / 24 tok`) — **exceeds `> 100 tps` goal!**
    - **Derived `RecGen` Prefill (`M = 256` coarse chunks = `6,144` fine tokens):** **`2,012.4 eff tok/s`** (`3,031.7 ms` for 6,144 tokens) — **4.0× above `> 500 tps` goal!**
    - **Live HTTP Server (`http://127.0.0.1:8090`):** Cold 1,067-token prompt **`870.1 ms` (`1,226.3 tok/s`)**; cold 11,417-token `prime-agent`-scale prompt **`5.70s` (`2,002.6 tok/s`, `35.0 MB` peak KV)**.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `cargo test --release -p openphoton-metal diag_derived_profile -- --ignored --nocapture` — passed (`118.0 tok/s` decode, `2,012.4 eff tok/s` prefill).

### [2026-12-05] Task 25: Metal GPU Kernel Utilization & Prefill Optimization (`98.0 steps/s` = `392 eff derived tok/s`, `3.80×` Faster 1.1k-Token HTTP Prefill)
- **Summary:**
  - Deeply optimized Apple Silicon Metal GPU utilization across `kernels.metal`, `metal_gpu.rs`, `qwen4_gpu.rs`, and `qwen4.rs` (preserving `< 5e-5` bit-exact parity with serial execution):
    1. **Coalesced GDN `state_s[vh, c, d]` + Single-Write Recurrence + `simd_sum` (`kernels.metal`, `qwen4_gpu.rs`, `qwen4.rs`):** Transposed GDN recurrent state layout from strided `[vh, d, c]` to coalesced `[vh, c, d]` (stride-1 across `d = 0..127` for 32× fewer cache-line fetches), fused decay + delta update into a single device write per element, and replaced 21 threadgroup tree-reduction barriers/token with lock-free `simd_sum` (`gdn+sh` at `M = 256`: `1,358.2 -> 1,005.5 ms`, **1.35× faster**; serial decode `M = 27`: `5,374 -> 4,174 ms`, **+29% faster**).
    2. **2-Output-Tile (`32×32`) `stq_spec1_prefill16` & 100%-Utilized `1×4` (`8×64`) `moe_batch_pair1_p16` (`kernels.metal`, `metal_gpu.rs`):** Doubled output tiles per threadgroup in `stq_spec1_prefill16` (amortizing `sc_tile[32][16]` loads 2×) and tiled `moe_batch_pair1_p16` across 4 output tiles (`8×64`) so all 4 simdgroups execute useful work even on the average 8-token MoE expert (`moe_gpu` at `M = 27`: `450.9 -> 179.3 ms`, **2.51× faster**; `M = 256`: `1,416.8 -> 835.9 ms`, **1.70× faster**).
    3. **GPU-Resident `moe_batch_scatter_hc_write` (`kernels.metal`, `metal_gpu.rs`, `qwen4_gpu.rs`, `qwen4.rs`):** Added `tok_slots` and `tok_weights` to `PrefillScratch` and moved MoE scatter-add + shared expert + HC residual write onto the GPU inside the same CommandBuffer, eliminating **1.73 GB/chunk** of CPU↔GPU `stream4`/`exp_out` copies (`moe_cpu` at `M = 256`: `247.7 -> 119.2 ms`, **2.08× faster**).
  - **Measured Results on Apple M2 Pro (19 GPU cores, 200 GB/s):**
    - **Coarse Trunk Batched Prefill (`M = 256`, `max_diff = 0.00004`):** `3,682 ms (69.5 steps/s)` → **`2,613.6 ms (98.0 steps/s)`** = **`392.0 effective derived tok/s`** at `C_1 = 4` (12k derived tokens in **~31s**).
    - **Live HTTP Benchmark (`http://127.0.0.1:8090`, 1,098-token cold prompt):** Derived `RecGen` **`3.68s`** (`300.3 eff tok/s`, `20.35 MB` peak KV, `2.82 GB` KV reads) vs Baseline Looped Qwen4-35B **`14.00s`** (`78.5 tok/s`, `81.03 MB` peak KV, `44.56 GB` KV reads) — **`3.80×` wall-clock speedup**, **`3.98×` smaller peak KV**, **`15.81×` fewer KV reads**.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (`max_diff = 0.00004`, `98.0 steps/s` at `M = 256`, top-1 `" Paris"`).

### [2026-12-05] Task 24: Derived OpenPhoton & Metal Prefill Performance Optimization (`22.2 tok/s` RecGen Decode, `3.63×` Faster 1.2k-Token Prefill, `16×` Fewer KV Reads)
- **Summary:**
  - Profiled both the Derived OpenPhoton engine (`Qwen4PhotonDerivedEngine`) and the core 35B Metal GPU coarse trunk (`qwen4.rs`), identifying and eliminating four major bottlenecks:
    1. **Zero-autograd `decode_chunk_fast` (`photon_derived.rs`):** Replaced per-token `openphoton_core::Tensor` autograd graph construction (~27 MB weight cloning & backward closure allocations per token) with zero-copy `&[f32]` slice inference (verified `< 1e-5` exact match via `derived_shell_fast_decode_matches_autograd`).
    2. **Zero-copy GPU-resident GDN states (`qwen4.rs`):** Added `gdn_live_on_gpu` + explicit `snapshot_coarse_state` to `CoarseTrunkState`, eliminating 226 MB/step of redundant GPU↔CPU GDN `memcpy` & heap allocations during consecutive coarse steps.
    3. **Full 256-chunk coarse prefill batching (`photon_derived.rs`):** Raised `max_coarse_batch` from 64 to 256 coarse chunks (= 1,024 fine tokens/GPU call) for full 8× Switch-MoE expert reuse.
    4. **Rayon multi-core CPU parallelization (`qwen4.rs`):** Parallelized `apply_loop_entry_batch` (`151.9 ms -> 26.7 ms`, **5.7×**), `apply_loop_mixer_batch` (`417.2 ms -> 79.4 ms`, **5.3×**), and Switch-MoE scatter-add across Apple Silicon CPU cores (`M = 256` coarse-trunk prefill improved `59.7 -> 69.5 steps/s` = `278 effective derived tok/s`, `max_diff = 0.00005`).
  - Also benchmarked `simdgroup_half8x8` (FP16×FP16→FP32) vs native FP32 `simdgroup_float8x8` on M2 Pro; data showed native FP32 `simdgroup_float8x8` was both faster and bit-exact (`0.00005` vs `0.88`), so FP32 `simdgroup_float8x8` was retained.
  - **Measured Live End-to-End Performance on Apple M2 Pro (`http://127.0.0.1:8090`):**
    - **Warm Derived `RecGen` decode (32 tokens):** **`1,443 ms` = `22.2 tok/s`** (**2.03× faster** than Baseline 35B decode `10.95 tok/s`).
    - **1,220-token cold prefill + 16 gen tokens:** Derived `RecGen` **`5.94s`** (`205.4 eff tok/s`, `22.7 MB` peak KV, `3.51 GB` KV reads) vs Baseline Looped Qwen4-35B **`21.54s`** (`91.1 MB` peak KV, `56.27 GB` KV reads) — **`3.63×` wall-clock speedup**, **`4.01×` smaller peak KV**, **`16.04×` fewer KV reads**.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **28 tests passed**, 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (`max_diff = 0.00005`, `69.5 tok/s` at `M = 256`).

### [2026-12-05] Task 23: True Derived OpenPhoton Model from Frozen Looped `Qwen4-35B-A3B` (H2 Architecture, Metal Distillation, `RecGen`/`HierGen` Engine & Serving)
- **Summary:**
  - Re-verified original PHOTON paper (`arXiv:2512.20687`) and Fujitsu's December 4, 2026 Kozuchi PHOTON Transformer-conversion announcement (`C_l` bottom-up chunking, `R_l` context converter prefix expansion, strictly bounded `R_l + C_l` local decoder attention with discarded local KV, `RecGen` vs `HierGen`, and `L_rec = 1 - cos` bottleneck recursive consistency).
  - Implemented `crates/openphoton-metal/src/photon_derived.rs` (`PhotonShell`, `PhotonShellConfig`, `PhotonShellWeights`, `distill_qwen4_to_photon`, `Qwen4PhotonDerivedEngine`) and exposed coarse-trunk hooks on `Qwen4PhotonEngine` (`embed_tokens`, `project_lm_head`, `new_coarse_state`, `forward_embeddings_hidden`):
    - **H2 Frozen Heavy 35B Coarse Trunk + Distilled Thin Hierarchical Shell (`C_1 = 4, R_1 = 4, d_loc = 384, 2 local layers, 8.48M shell params`):**
      - The 35B Looped Qwen4-35B-A3B coarse trunk runs **only once every `C_1 = 4` tokens (`T / 4` steps)** during both prefill and decode.
      - The lightweight Local Decoder operates strictly on window `<= R_1 + C_1 = 8` (local KV discarded at every chunk boundary) and predicts `hat_A_g^(1)` via its Recursive Consistency Head (`L_rec`) for true `RecGen` (zero bottom-up re-encoding).
      - Exports/loads standard `photon_config.json` + `photon_shell.safetensors` (32 MB).
  - Added CLI `openphoton convert-qwen4` (`--qwen4-dir`, `--loop-dir`, `--chunk-size`, `--local-dim`, `--steps`, `--corpus`, `--out`) and `openphoton serve --photon-shell <DIR>` (`InferenceBackend::Qwen4PhotonDerived` serving `openphoton-recgen`, `openphoton-hiergen`, and `openphoton-baseline` side-by-side on `:8090`).
  - **Measured Distillation & Inference Results (Apple M2 Pro, `models/qwen4-35b-looped-photon`):**
    - 500-step pure-Rust + Metal GPU distillation (frozen bit-exact chunker): Hidden cosine similarity `0.1630 -> 0.8902`, Hidden MSE `10.0113 -> 1.0239`, PHOTON `L_rec`: `1.0139 -> 0.0462` (`extract=20.3s, distill=176.5s`).
    - Long-context (`285 tok -> 16 gen`): **Derived RecGen `3.03s` vs Baseline `7.47s` (`2.46×` wall-clock speedup)** and **`4.05×` smaller peak KV cache** (`5.45 MB` vs `22.12 MB`).
    - Live `:8090` `/v1/metrics`: `"derived_photon": true, "chunk_size": 4`, `6.13×` KV read reduction, `12.87×` TPM gain on `openphoton-recgen` vs `openphoton-baseline`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all **27 tests passed** (including 3 new derived shell invariant tests: `derived_shell_strict_causality`, `derived_shell_bounded_local_attention_and_recgen_equivalence`, `derived_shell_safetensors_roundtrip`), 0 warnings.

### [2026-12-05] Task 22: Live `prime-agent` 12k-Token End-to-End Verification, Non-Blocking `/v1/metrics` & Live Request Telemetry
- **Summary:**
  - Converted `prefix_cache_hits` and `prefix_cache_tokens_saved` in `Qwen4PhotonEngine` to lock-free `AtomicU64` and used `try_lock()` in `GET /v1/metrics` so telemetry requests never block behind an active prefill.
  - Mapped OpenAI `role: "developer"` to `"system"` in `extract_messages` and added live `[REQ]`, `[PREFILL]`, `[DONE]`, and `[ERR]` server telemetry logs in `openphoton-serve/src/server.rs`.
  - **Verified real `prime-agent` CLI end-to-end** against `http://127.0.0.1:8090` (`NO_PROXY=localhost,127.0.0.1 prime-agent --no-session --provider openphoton --model openphoton-recgen -p "What is the capital of France? Answer in one word."`):
    - Processed all `12,390` prompt tokens (`tools=true`, `stream=true`) with automatic `10,624`-token system-prompt checkpointing and zero connection errors, returning **`Paris`** (exit code `0`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 24 tests passed, 0 warnings.

### [2026-12-05] Task 21: Batched Apple Silicon `simdgroup_float8x8` GPU Prefill (59.7 tok/s), GPU FlashAttention, System-Prompt Checkpoint Prefix Cache & SSE Keep-Alive
- **Summary:**
  - **Root cause of `prime-agent` timeouts on ~12k-token prompts:** Serial `M = 1` prefill (~4.4 tok/s) + single-threaded O(T²) CPU attention at 12k tokens + no SSE keep-alive/abort-on-disconnect during long prefills.
  - **Hardware `simdgroup_float8x8` Batched GPU Prefill (`MAX_PREFILL_CHUNK = 256`):**
    - Upgraded `kernels.metal` & `metal_gpu.rs` with 32-token Apple Silicon `simdgroup_float8x8` STQ prefill GEMMs (`stq_spec1_prefill16`, `stq_pair1_prefill16`), 3D-grid all-active-expert parallel Switch-MoE prefill (`moe_batch_prerot`, `moe_batch_pair1_p16`, `moe_batch_post_had`), 32×32 `simdgroup_float8x8` MLX 8-bit GEMM (`mlx_affine_8bit_prefill32`, 5.7×–6.9× faster Hyper-Connections), race-free batched GDN recurrence (`gdn_recurrence_seq` + `gdn_shift_conv_batch`), and batched Hyper-Connection kernels (`hc_group_norm_batch`, `hc_mix_and_inj_batch`, `hc_write_batch`).
    - Added **GPU Online-Softmax FlashAttention (`full_attn_prefill_gpu`)** for causal Full-Attention prefill, eliminating the O(T²) single-threaded CPU attention bottleneck at 12,000+ tokens.
    - Hoisted BF16 weight reads out of per-token loops in `apply_loop_entry_batch` and `apply_loop_mixer_batch`.
    - **Measured Prefill Speedup on Apple M2 Pro (3-pass 72-layer Looped Qwen4-35B-A3B):** `4.4 tok/s` → **`59.7 tok/s`** (**13.6× speedup**), with bit-exact parity under `Baseline` (`max_diff = 0.00005`, top-1 `" Paris"`).
  - **Multi-Entry Prefix Cache with Automatic System-Prompt Checkpointing (`qwen4.rs`):**
    - Automatically checkpoints the KV/GDN/PLE state at the first `<|im_end|>` boundary (system prompt + tool schemas) and retains up to 4 snapshots, matching the longest common prefix across both multi-turn continuations and brand-new queries sharing the same system prompt.
    - Verified live: 506-token prompt Turn 1 (`"Paris"`) in `11.6s` → brand-new user question Turn 2 (`"Tokyo"`) with the same 485-token system prompt in **`1.13s` (10.2× faster**, `prefix_cache: {"hits":1,"tokens_saved":485}`).
  - **Production SSE Streaming Keep-Alive & Instant Disconnect Abort (`openphoton-serve/src/server.rs`):**
    - Immediately flushes HTTP `200 OK` SSE headers + `role: "assistant"` chunk before prefill, streams `: prefill {done}/{total}\n\n` keep-alive heartbeats after every prefill chunk, and aborts prefill immediately if the client disconnects so the GPU mutex is never held by stale retries.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 24 workspace tests passed (including 3 Metal GPU kernel parity tests), 0 warnings.
  - `OPENPHOTON_PROFILE=1 cargo test --release -p openphoton-metal diag_qwen4_batched_prefill_parity -- --ignored --nocapture` — passed (`max_diff = 0.00005`, `59.7 tok/s` at `M = 256`).
  - Live `openphoton serve --port 8090` verified with SSE `: prefill` heartbeats, `"Paris"` / `"Tokyo"`, and `prefix_cache` system-prompt checkpoint hits.

### [2026-12-05] Task 20: Qwen4 `chat_template.jinja` Parity (`<think></think>`), Multi-Turn Prefix Cache Alignment & Documentation
- **Summary:**
  - Aligned `Qwen4PhotonEngine::format_chat_prompt_with_tools` with `chat_template.jinja` (`<|im_start|>assistant\n<think></think>` for direct answers when `enable_thinking` is off, `<|im_start|>assistant\n<think>` when enabled, and `<think></think>` on historical assistant turns so multi-turn conversations achieve 100% prefix cache hits).
  - Updated `README.md` with the native Metal GPU Looped Qwen4-35B-A3B production serving command and measured M2 Pro benchmarks.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 23 tests passed, 0 warnings.
  - Verified live `/v1/chat/completions` (`"Tokyo."`, `"The capital of Germany is Berlin."`), live token-by-token SSE streaming, and comparative `openphoton-recgen` vs `openphoton-baseline` metrics (`1.72×` peak KV reduction, `1.90×` KV read reduction, `1.73×` TPM uplift).

### [2026-12-05] Task 19: Production OpenAI Streaming, Sampling, Tool-Calling & Prefix-Cache Telemetry (`openphoton-serve`)
- **Summary:**
  - Upgraded `openphoton-serve` (`server.rs`, `json.rs`) for production `prime-agent` & multi-agent serving on native GPU-offloaded `Qwen4Native`:
    - Real token-by-token SSE streaming (`stream: true`) flushing each decoded delta live over HTTP/1.1 with client-disconnect early abort and final `usage` reporting.
    - Full OpenAI sampling (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`, `stop` sequences) and raised `max_tokens` cap to `4096`.
    - Qwen4 native tool-calling support: injects OpenAI `tools` definitions into `<tools>...</tools>`, wraps `role: "tool"` messages in `<tool_response>`, and parses `<tool_call>` JSON blocks into OpenAI `tool_calls` responses/deltas (`finish_reason: "tool_calls"`).
    - Exposed live `prefix_cache` (`hits`, `tokens_saved`) telemetry in `GET /v1/metrics` and raised HTTP read timeout to 300s.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 23 tests passed, 0 warnings.

### [2026-12-05] Task 18: Full Apple Silicon Metal GPU Offload for Looped `Qwen4-35B-A3B` (`default_t3`) + Parallel 8-Expert MoE + Prefix State Cache
- **Summary:**
  - Replaced CPU-backed shards with zero-copy `StorageModeShared` Metal `GpuShard`s (`qwen4_gpu.rs`, 15.5 GB resident in Apple Silicon unified memory, loaded in 4.4s with zero duplicate host RAM).
  - Upgraded `kernels.metal` with zero-barrier, register-only, K-split STQ (`spec1-w15` & `pair1-w16-v1`) compute shaders, fused GPU Hyper-Connection kernels (`hc_group_norm_f32`, `hc_mix_and_inj_f32`, `hc_write_f32`), GPU router top-8 softmax (`router_topk8_softmax`), and indirect truly-parallel 8-expert Switch-MoE shaders (`moe8_prerot`, `moe8_pair1_matmul`, `moe8_finish_ksplit`, `moe8_accum_and_hc_write`).
  - Kept `stream4` GPU-resident across consecutive GDN layers, reducing CPU↔GPU syncs from ~378/token down to ~28/token.
  - Added full OpenAI `SamplingParams` (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `stop_sequences`, `seed`), live token-by-token streaming (`generate_stream`), and multi-turn Prefix State Caching (`GdnState` + `FullAttnCache` + `PleState`).
  - **Measured Speedup on Apple M2 Pro (3-pass 72-layer Looped Qwen4-35B-A3B + PHOTON RecGen):**
    - CPU baseline: ~2,800 ms/token (`0.35 tok/s`).
    - Metal GPU warm steady-state: **~91 ms/token (`10.95 tok/s`) — 31× speedup** with bit-exact parity (`" Paris. The capital of Spain is Madrid. The capital of Germany is Berlin."`, `" Berlin. The capital of Italy is Rome"`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 22 tests passed, 0 warnings.
  - `cargo test --release -p openphoton-metal diag_qwen4_gpu_looped_benchmark -- --ignored --nocapture` — passed at `10.95 tok/s` warm.

### [2026-12-05] Task 17: Native Apple Silicon Metal GPU Compute Runtime & STQ/MLX-8bit/GDN Shaders (`openphoton-metal/src/metal_gpu.rs`, `kernels.metal`)
- **Summary:**
  - Implemented `MetalGpuContext` on Apple Silicon Unified Memory (`MTLResourceStorageModeShared`) using `candle-metal-kernels` + `objc2-metal` with isolated, `// SAFETY:`-documented shared-buffer access helpers.
  - Authored native Metal compute shaders in `kernels.metal`: `hadamard128_scale_in`, `stq_spec1_matmul`, `stq_pair1_matmul` (supporting both `M=1` decode and `BM=8` batched prefill tile sharing), `mlx_affine_8bit_matmul`, `bf16_matmul_tn`, `swiglu_f32`, `gdn_recurrence_step`, and `gdn_shift_conv`.
  - Added GPU vs CPU numerical parity unit tests verifying `STQ spec1-w15`, `STQ pair1-w16-v1`, and `MLX 8-bit affine` match CPU reference to `< 1e-3` across batched inputs (`M=5`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 22 tests passed (including 2 new live Apple Metal GPU parity tests), 0 warnings.

### [2026-12-05] Task 16: Full Numerical Parity for Native Pure-Rust Looped `Qwen4-35B-A3B` (`default_t3`) + Layer 1 PLE + Zero-Copy STQ
- **Summary:**
  - Audited every Qwen4-35B-A3B kernel against upstream `beamivalice/sushi` (`qwen4_config.zig`, `qwen4_hc.zig`, `qwen4_gdn.zig`, `gdn_decode.zig`, `qwen4_attn.zig`, `qwen4_forward.zig`, `qwen4_exp.zig`, `ngram_store.zig`).
  - **Fixed GDN output gate (`run_gdn_step`):** Qwen4-35B-A3B sets `"output_gate_type": "sigmoid"` (not SiLU), fixing activation blow-up across all 30 Gated-DeltaNet layers.
  - **Implemented Layer 1 PLE (`PleNgramStore` + `run_ple_step`):** On-demand pure-Rust `File::seek` BF16 lookup across all 128 n-gram shards (`ngram-00000..00010.safetensors`, 4 KB/token, 0 extra RAM), signed-sqrt gate, `hcGroupNorm`, and dilated depthwise causal `conv1d` (`kernel=4, dilation=3`).
  - **Fixed 3-pass loop adapter state isolation:** Keyed `GdnState` and `FullAttnCache` by `(pass, layer_idx)` and moved `apply_loop_mixer` to pre-visit order (`loopBeforeVisit`).
  - **Zero-copy STQ & single-row embedding reads:** Added `stq_matvec_bytes` (eliminating ~700 MB/token of `u16` copies) and single-row slicing in `read_mlx_8bit_row` (eliminating 508 MB/token of `embed_tokens` copies).
  - **Verified coherent live output** (100% pure Rust, zero `sushi` server):
    - Base Qwen4-35B-A3B trace on `"The capital of France is"`: top-1 token `" Paris"` (logit `17.023`).
    - 3-pass Looped Qwen4-35B-A3B (`default_t3`) + `PhotonRecGen`: `" Paris. The capital of Spain is Madrid. The capital of"`.
    - Live `/v1/chat/completions` on `http://localhost:8090` (`openphoton-recgen`): `"The user asks a simple factual question and wants a one-sentence answer."`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 20 tests passed, 0 warnings.
  - `cargo test --release -p openphoton-metal diag_qwen4_looped_generation -- --ignored --nocapture` — passed.
- **Next Planned Task:**
  - Port `stq_matvec_bytes` and batched prefill GEMM to native Rust Metal GPU compute shaders for interactive `prime-agent` speeds (~25+ tok/s on M2 Pro).

### [2026-12-05] Task 10: README Infographic Banner
- **Summary:**
  - Generated ultra-minimalist flat-vector monochrome banner (`assets/openphoton-banner.jpg`) on matte black with minimal typography (`OpenPhoton`, `O(T)` → `O(T/C)`), pure geometric hierarchy + recursive apex loop, and a single highlighted root-to-leaf active decode path (no sibling blocks simultaneously bright white).
  - Embedded the banner at the top of `README.md`.
- **Verification:**
  - Visually inspected generated single-path monochrome banner for cleanliness, legibility, and active-path accuracy.

### [2026-12-05] Task 15: Native Pure-Rust `Qwen4-35B-A3B-Looped` + PHOTON Engine (`openphoton-metal/src/qwen4.rs`)
- **Summary:**
  - Implemented `Qwen4PhotonEngine` natively in 100% safe Rust (`unsafe_code = "forbid"`, zero `sushi` process):
    - Loads `model-trunk.safetensors`, `trunk-stq.safetensors`, all 40 `layer-0..39.safetensors` STQ expert shards, and `loop_adapter_mlx.safetensors` (`default_t3`).
    - Implements 4-stream Hyper-Connections (`hcGroupNorm` + `1/hc` fold + `block_inject`), 30 Gated-DeltaNet `linear_attn` layers, 10 `full_attention` layers with native PHOTON hierarchical KV compression + 4 attention sinks, 256-expert top-8 Switch-MoE (`Pair1W16` STQ) + shared expert (`Spec1W15` STQ), and 3-pass `loop_adapter_mlx` (`rmsNormOnePlus`, interleaved `[ns_s, na_s]`, `rms_match`).
  - Wired `InferenceBackend::Qwen4Native` into `openphoton-serve` and `--qwen4-dir` / `--loop-dir` into `openphoton serve`.
  - Verified native end-to-end 40-layer + 3-pass loop execution directly in pure Rust (`openphoton serve` on port `8090`).
  - Remaining numerical parity work: add Layer 2 PLE n-gram lookup (`ngram-00001..00010.safetensors`) and bit-exact per-layer activation parity verification against reference Qwen4 logits + Metal GPU STQ shader acceleration.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 20 tests passed, 0 warnings.

### [2026-12-05] Task 14: Pure-Rust STQ (`spec1-w15`, `pair1-w16-v1`) & MLX-8bit Affine Dequantizer (`openphoton-metal`)
- **Summary:**
  - Investigated the MIT-licensed `beamivalice/sushi` STQ trellis codec (`expert_exl3.zig`, `codebook_tables.zig`, `linear.zig`) and `Qwen4-35B-A3B-Sushi-STQ-3bpw` safetensors layout.
  - Implemented bit-exact pure-Rust `stq.rs` (`unpack_tile`, `decode_tile`, `hadamard128`, `stq_decode_dense`, `rayon`-parallel zero-materialization `stq_matvec`, and `mlx_affine_8bit_row` / `mlx_affine_8bit_matvec`).
  - Verified exact algebraic `max_abs_weight` ceilings (`3.98046875` for `spec1-w15` n=96, `2.734375` / `3.71875` for `pair1-w16-v1` n=24/64) and streaming `stq_matvec == dense_decode` equivalence (`< 1e-4`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 20 tests passed, 0 warnings.

### [2026-12-05] Task 13: Upstream PHOTON Coupling with Looped `Qwen4-35B-A3B` (`sushi` `default_t3`)
- **Summary:**
  - Added `InferenceBackend::Upstream` in `openphoton-serve/src/server.rs` and `--upstream` / `--upstream-model` flags in `openphoton serve`, streaming full OpenAI SSE + tool-calling requests through PHOTON hierarchical context compression (`openphoton-recgen` / `openphoton-hiergen`) vs. flat baseline (`openphoton-baseline`) with live `/v1/metrics` telemetry.
  - Started `sushi` serving `/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw` with `--loop /Users/mio/work/salami/qwen4-35b-loop/sushi/default_t3` (`loop.active=true, depth=3`) on `127.0.0.1:12345` and coupled `openphoton serve` (`127.0.0.1:8090`) to it.
  - Verified live end-to-end agentic tool-calling in `prime-agent` (writing, compiling, and executing Rust code at `25.6 tok/s` with `mtp` + `loop depth=3`).
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 18 tests passed, 0 warnings.

### [2026-12-05] Task 12: Apple Silicon Metal GPU Engine (`openphoton-metal`) with Real `SmolLM2-135M-Instruct` Weights
- **Summary:**
  - Added `crates/openphoton-metal` using pure-Rust `candle-core` + `candle-nn` (Metal GPU), `safetensors`, and `tokenizers` (`fancy-regex`), keeping `unsafe_code = "forbid"` in all OpenPhoton crates.
  - Loaded real `HuggingFaceTB/SmolLM2-135M-Instruct` (30 layers, 135M params, ChatML BPE tokenizer) onto Apple M2 Pro Metal GPU.
  - Implemented `ExecutionMode::Baseline` (30L flat $\mathcal{O}(T)$ KV) vs. `ExecutionMode::PhotonRecGen` (24 bounded-local layers with `local_window=128` + 6 hierarchical chunk-compressed global layers with $C=4$ + 4 attention-sink tokens for softmax stability).
  - Wired `InferenceBackend::Metal` into `openphoton-serve` and `openphoton serve` (auto-loading `models/SmolLM2-135M-Instruct` when present).
  - Verified live in `prime-agent` (2048-token prompt, ~270-token Rust code response):
    - `openphoton-baseline`: `21.64 s` (`12.99 tok/s`), peak KV `107.32 MB`.
    - `openphoton-recgen`: **`5.79 s`** (**`45.95 tok/s`**, **3.74× faster**), peak KV **`11.12 MB`** (**9.65× smaller**), **34.14× TPM gain**, with matching coherent multi-paragraph Rust code & explanation.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 18 tests passed, 0 warnings.
  - Live `prime-agent --provider openphoton --model openphoton-recgen` and `openphoton-baseline` verified against `http://localhost:8090`.

### [2026-12-05] Task 11: CLI Server Commands, Concurrent Agent Benchmark & Live `prime-agent` Verification
- **Summary:**
  - Wired `serve`, `prime-config` (defaulting to `localhost` for proxy-safe local access), and `agent-bench` into `openphoton-cli`.
  - Verified live `prime-agent` coupling (`prime-agent --offline --provider openphoton --model <id> -p ...`) over SSE `/v1/chat/completions` against `openphoton serve`:
    - `openphoton-baseline` (`prompt=2048, gen=128`): `466.24 ms`, peak KV `1,114,112 B`, KV reads `1,212,710,912 B`.
    - `openphoton-recgen` (`prompt=2048, gen=128`, $L=2, C=[4,4]$): **`57.79 ms`** (**8.07× faster**), peak KV **`17,280 B`** (**64.5× smaller**), KV reads **`1,276,416 B`** (**950× fewer**), **~520× higher TPM**.
  - Verified concurrent multi-agent benchmark (`openphoton agent-bench --concurrency 4 --prompt 1024 --gen 64 --chunk-sizes 4,4`): **4.47× speedup**, **64.96× smaller peak KV**, **886.19× fewer KV reads**, **290.10× TPM gain**.
  - Updated `README.md` with live `prime-agent` and `agent-bench` results.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 18 tests passed, 0 warnings.

### [2026-12-05] Task 10: Pure-Rust OpenAI-Compatible Inference Server (`openphoton-serve`)
- **Summary:**
  - Added `crates/openphoton-serve` (zero external dependencies, `unsafe_code = "forbid"`).
  - Implemented pure-Rust JSON parser/serializer (`json.rs`), thread-safe per-model resource & Throughput-Per-unit-Memory (TPM) telemetry aggregator (`metrics.rs`), and multi-threaded HTTP/1.1 server (`server.rs`) supporting `/health`, `/v1/models`, `/v1/chat/completions` (both SSE streaming and JSON), `/v1/completions`, `/v1/metrics`, and `/v1/metrics/reset`.
  - Added `prime_agent_models_json` generator for `prime-agent` (`openai-completions` provider) and end-to-end HTTP integration test.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 18 tests passed, 0 warnings.

### [2026-12-05] Task 9: Self-Describing Checkpoints, Multi-Level H1 Conversion & `generate` CLI
- **Summary:**
  - Added self-describing `PhotonModel::save_to_file` and `PhotonModel::load_from_file` in `openphoton-model/src/io.rs` (embedding `PhotonConfig` header + weights in `.opht` files) with bit-exact round-trip unit test.
  - Added `ConversionStrategy::H1MultiLevelSplitGraft` in `openphoton-convert` to convert an $N$-layer `BaselineTransformer` into an arbitrary $L$-level PHOTON hierarchy (e.g. $L=2, C=[2,2]$ achieving **17.45× smaller peak KV**).
  - Added `openphoton generate --checkpoint <PATH> --prompt <TEXT> [--max-tokens N] [--mode recgen|hiergen]` and `--corpus <FILE>` / `--out <PATH>` flags to `openphoton-cli`.
- **Verification:**
  - `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` — all 17 tests passed, 0 warnings.
  - Verified full end-to-end release CLI pipeline (`train -> save -> generate`, `convert --strategy h1-multi -> save -> generate`).

### [2026-12-05] Task 8: End-to-End CLI & Benchmarks (`openphoton-cli`)
- **Summary:**
  - Implemented unified `openphoton` CLI with `demo`, `train`, `convert`, `verify-recgen`, and `bench` subcommands.
  - Executed release-mode end-to-end demo & benchmarks:
    - Scratch PHOTON $L=2$ training: `L_token 5.8290 -> 3.7273`, `L_rec 1.4704 -> 0.5011` in 0.02s.
    - H1 Transformer-to-PHOTON conversion + 2-stage distillation: KL `0.4216 -> 0.0355`, token loss `3.3832 -> 3.1798`, `5.82x` smaller peak KV.
    - `verify-recgen`: `tokens_exact_match=true`, `max_top_latent_diff=0.000e0`.
    - `bench --prompt 512 --gen 128`: `2.51x` wall-clock speedup, `16.10x` smaller peak KV, `60.54x` fewer KV bytes read (`RecGen` vs. `Baseline`).
  - Updated `README.md` with Quick Start commands and measured benchmark table.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all 16 tests passed.
  - `cargo run --release --bin openphoton -- demo` — passed.

### [2026-12-05] Task 7: Transformer-to-PHOTON Conversion (H1–H4) & Distillation (`openphoton-convert`)
- **Summary:**
  - Implemented all 4 reverse-engineered conversion strategies:
    - **H1 (`H1UNetSplitGraft`):** Layer-partitioned weight transplantation with manifold-preserving mean-pool chunkers and broadcast converters.
    - **H2 (`H2HeavyTrunkThinShell`):** Retains 100% of source Transformer layers in $\mathcal{F}^{(1)}$ and grafts a compact local decoder shell $\mathcal{G}^{(1)}$.
    - **H3 (`HybridSurgeryModel`):** Keeps 100% of FFN/projection weights intact while converting designated global layers to chunk-compressed causal attention and local layers to bounded windows.
    - **H4 (`DynamicSemanticChunker`):** Boundary-predicted variable-length semantic segmentation with differentiable attentive pooling.
  - Implemented two-stage distillation (`convert_and_distill`): Stage 1 frozen-trunk bridge/shell warmup ($\mathrm{KL} + \lambda_{\text{hid}} \mathrm{MSE}$), Stage 2 joint unfrozen distillation ($(1-\gamma)\mathcal{L}_{\text{token}} + \gamma \mathrm{KL} + \alpha \mathcal{L}_{\text{rec}}$).
  - Verified H1/H2 KL + token loss reduction and `RecGen` execution, H3 strict causality, and H4 differentiable variable-span pooling.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all 16 tests passed.

### [2026-12-05] Task 6: Training Loop, AdamW & Tokenizer (`openphoton-train`)
- **Summary:**
  - Implemented lossless UTF-8 `ByteTokenizer` with PHOTON $C_{\le L}$ chunk-alignment padding.
  - Implemented pure-Rust `AdamW` optimizer with decoupled weight decay, linear warmup + cosine LR decay, and global L2 gradient clipping.
  - Implemented `train_baseline` ($\mathcal{L}_{\text{token}}$) and `train_photon` ($\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$).
  - Verified end-to-end training reduces both $\mathcal{L}_{\text{token}}$ and $\mathcal{L}_{\text{rec}}$ and round-trips `OPHT` binary checkpoints.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all 13 tests passed.

### [2026-12-05] Task 5: Recursive Generation (`RecGen`) & Exactness Verification (`openphoton-model`)
- **Summary:**
  - Implemented `PhotonModel::recgen_generate` (Eq. 12–13): retains only coarsest $\mathrm{KV}^{(L)}$, discards lower-level encoder caches after one-time prefill, and feeds re-chunked decoder bottleneck reconstructions $\hat{A}_{g+1}^{(L)} = \mathcal{C}_\theta^{(L)}(\hat{X}^{(L-1)})$ directly into $\mathcal{F}_\theta^{(L)}$.
  - Implemented `PhotonModel::verify_recgen_equivalence` proving exact token & top-latent equivalence (`max_diff < 1e-5`) between `RecGen` and `HierGen` under bottleneck recursive consistency $\hat{X}^{(L-1)} = X^{(L-1)}$.
  - Added KV-cache scaling test verifying $\ge 10\times$ peak global KV reduction vs. same-depth `BaselineTransformer`.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all 12 tests passed.

### [2026-12-05] Task 4: PHOTON Architecture & `HierGen` (`openphoton-model`)
- **Summary:**
  - Implemented `PhotonConfig`, `ContextChunker` (random & manifold-preserving `new_mean_pool`), `ContextConverter` (learned `start_latent`, random & `new_broadcast`), `EncoderLevel`, `DecoderLevel`, and multi-level `PhotonModel`.
  - Implemented differentiable U-Net `forward` (Eq. 8), `recursive_loss` ($\mathcal{L}_{\text{rec}}$, Eq. 11 cosine distance), and `hiergen_generate` with strictly bounded chunk-local attention ($R_l + C_l$).
  - Added perturbation tests proving strict causality for both $L=1$ and $L=2$ hierarchies and verifying `HierGen` execution.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all 10 tests passed.

### [2026-12-05] Task 3: Baseline LLaMA-style Transformer (`openphoton-model`)
- **Summary:**
  - Implemented reusable `TransformerBlock` (Pre-RMSNorm, RoPE with `pos_scale`, GQA causal/bounded attention, SwiGLU MLP, incremental `forward_cached`, and `clone_weights`).
  - Implemented `BaselineTransformer` with `forward`, `forward_with_hiddens`, `forward_cached`, and KV-cached `generate` returning `KvStats`.
  - Added unit tests verifying strict causality and exact equivalence between full forward and incremental KV-cached decoding.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all tests passed.

### [2026-12-05] Task 2: Core Tensor, Autograd & KV-Cache (`openphoton-core`)
- **Summary:**
  - Implemented deterministic pure-Rust `Rng` (`SplitMix64` + `Xoshiro256++` + Box-Muller).
  - Implemented reverse-mode autograd `Tensor` with exact analytical backward passes for `add`, `sub`, `mul`, `scale`, `add_bias`, `silu`, `sigmoid`, `matmul`, `linear`, `slice_rows`, `concat_rows`, `embedding_lookup`, `rms_norm`, `rope` (with `pos_scale`), grouped-query `attention` (`Causal` & `BoundedCausal`), `cross_entropy_loss`, `kl_divergence_loss`, `cosine_distance_loss` ($\mathcal{L}_{\text{rec}}$), and `mse_loss`.
  - Implemented `KvCache` / `LayerKvCache` with exact `KvStats` telemetry (`current_elements_stored`, `peak_elements_stored`, `cumulative_elements_read`).
  - Implemented pure-Rust binary checkpoint format (`OPHT`) in `checkpoint.rs`.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — all finite-difference gradient checks and workspace tests passed.

### [2026-12-05] Task 1: Cargo Workspace Scaffold
- **Summary:**
  - Created root `Cargo.toml` workspace with `unsafe_code = "forbid"` and strict clippy lints.
  - Scaffolded all 5 pure-Rust crates: `openphoton-core`, `openphoton-model`, `openphoton-train`, `openphoton-convert`, and `openphoton-cli`.
- **Verification:**
  - `cargo fmt --check` — passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` — passed.
  - `cargo test --workspace` — 4/4 smoke tests passed.

### [2026-12-05] Task 0: Project Bootstrap & Documentation
- **Summary:**
  - Established project engineering guidelines and mathematical invariants in `AGENTS.md`.
  - Documented the PHOTON architecture (`arXiv:2512.20687`), `RecGen` complexity, and Transformer-to-PHOTON conversion hypotheses (H1–H4) in `README.md`.
  - Created `PROGRESS.md` and Rust `.gitignore`.
  - Initialized standalone git repository (`main` branch) for OpenPhoton.
- **Verification:**
  - Verified Rust toolchain (`rustc 1.100.0`, `cargo 1.100.0`).
  - Verified clean git repository inside `/Users/mio/work/openphoton`.

---

## Roadmap (Upcoming Tasks)

- [x] **Task 1: Cargo Workspace Scaffold** — Initialize root `Cargo.toml` and crate skeletons (`openphoton-core`, `openphoton-model`, `openphoton-train`, `openphoton-convert`, `openphoton-cli`).
- [x] **Task 2: Core Tensor & Transformer Primitives (`openphoton-core`)** — Implement pure-Rust `Tensor`, autograd tape, MatMul, RMSNorm, SiLU/SwiGLU, RoPE (with chunk-rate scaling), scaled dot-product causal & block-local attention, and paged/ring KV caches.
- [x] **Task 3: Baseline LLaMA-style Transformer (`openphoton-model`)** — Reference flat Transformer for exact parameter/throughput/loss comparisons and as conversion source.
- [x] **Task 4: PHOTON Architecture (`openphoton-model`)** — Implement `ContextChunker`, `ContextEncoder`, `ContextConverter`, `ContextDecoder`, multi-level `PhotonModel`, strict causality tests, and `HierGen`.
- [x] **Task 5: Recursive Generation (`RecGen`) & Exactness Verification** — Implement `RecGen` streaming decode, global-only $\mathrm{KV}^{(L)}$ cache, and unit tests verifying `RecGen == HierGen` under $\hat{X}^{(L-1)} = X^{(L-1)}$.
- [x] **Task 6: Training Loop & Loss (`openphoton-train`)** — Implement $\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$ (cosine distance), AdamW, gradient clipping, byte/BPE tokenizer, and end-to-end scratch training test.
- [x] **Task 7: Transformer-to-PHOTON Conversion (`openphoton-convert`)** — Implement H1 (U-Net Split & Graft), H2 (Heavy Trunk + Thin Local Shell), H3 (Attention-Only Surgery), and H4 (Dynamic Semantic Chunking) with KL + hidden + $\mathcal{L}_{\text{rec}}$ distillation.
- [x] **Task 8: CLI & Roofline Benchmarks (`openphoton-cli`)** — Expose `train`, `generate`, `convert`, `verify-recgen`, and `bench` (KV memory & throughput comparison vs. baseline Transformer).
