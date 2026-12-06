---
name: openphoton-metal-perf
description: >-
  Use this skill when optimizing, profiling, debugging, or bisecting Apple Silicon
  Metal GPU kernels, decode/prefill throughput, or memory bandwidth in OpenPhoton
  (openphoton-metal / openphoton-serve), or when deploying and benchmarking changes
  live in prime-agent.
---

# OpenPhoton Metal GPU Performance & Bisect Runbook

## 1. Mandatory Before/After Benchmark Protocol

Always capture a clean baseline **before** editing and compare **after** every optimization batch:

1. **Stop any running `openphoton serve` daemon** first so two 18 GB mmap instances do not contend on 32 GB unified RAM.
2. **Run the 40L decode component profiler** (primary decode gate):
   ```bash
   OPENPHOTON_TOP_K=6 cargo test --release -p openphoton-metal --lib diag_decode_profile_40l -- --ignored --nocapture
   ```
3. **Run the 72L parity & prefill check** (`max_diff < 0.05` & exact top-1 `" Paris"`):
   ```bash
   OPENPHOTON_TOP_K=6 OPENPHOTON_PREFILL_TOP_K=6 cargo test --release -p openphoton-metal --lib diag_qwen4_batched_prefill_parity -- --ignored --nocapture
   ```
4. **Reject regressions immediately:** If `total ms/tok` or any component (`30x_GDN`, `10x_Full`, `40x_MoE`, `lm_head`) regresses, isolate and revert before committing.

## 2. Empirically Proven Apple Silicon (M2 Pro) Metal Guardrails

Do **not** re-introduce these known regressions:

- **No runtime divergent branches in STQ unpack:** Never add `if (u.fast64 != 0u)` or `packed_ushort4` branches inside `unpack_pair_fast` / `unpack_cw1_fast`. Always use branchless 2× `packed_ushort2` loads.
- **Cap STQ decode matmuls at 8 FP32 accumulators/TG (128 cols/TG):** Doubling `lm_head` to 16 accumulators (256 cols/TG) spills registers (`1.46 -> 4.69–8.14 ms/tok`). Keep `lm_head` on `pipe_stq_spec1` (`128` cols/TG).
- **Avoid dynamic vector indexing (`float4[g]`) in hot HC kernels:** In `hc_up_mix_f32` (`81×/tok`), load the single needed BF16 scale/bias `up_scales[(row0 + k) * 4u + g]` directly instead of loading `packed_ushort4` and indexing dynamically (`-4.14 ms/tok`).
- **Keep `half_sum_scaled` in `simdgroup_float8x8` prefill GEMMs:** Hoisting `* 4096.0f` (`half_sum_raw`) works cleanly in scalar FMA decode kernels, but degrades precision in `simdgroup_multiply_accumulate` prefill kernels (`stq_spec1_prefill16`, `moe_batch_pair1_p16`).
- **Use `packed_*` types for `.safetensors` buffers:** Offsets are not guaranteed 16-byte aligned; always use `packed_uint4`/`packed_uint2`/`packed_ushort4`/`packed_ushort2`.
- **Keep `exp_partials`, `partials`, and `GpuGdnState.state_s` in FP32.**
- **Always use `spec1_w15_params(n)`** — never hardcode STQ `mult`/`mask`.

## 3. Fast Git-Bisect Workflow for Throughput Regressions

When multi-commit drift is suspected:
```bash
for sha in <base_sha> <mid_sha> main; do
  echo "=== BENCH $sha ==="
  git checkout -q "$sha"
  OPENPHOTON_TOP_K=6 cargo test --release -p openphoton-metal --lib diag_decode_profile_40l -- --ignored --nocapture 2>&1 | grep -E "DECODE M=1|DECODE BREAKDOWN"
done
git checkout -q main
```

## 4. Release Build, Daemon Restart & Live `prime-agent` Verification

1. Build release binary:
   ```bash
   cargo build --release -p openphoton-cli
   ```
2. Launch daemon (`IsDaemon: true`):
   ```bash
   OPENPHOTON_TOP_K=6 OPENPHOTON_PREFILL_TOP_K=4 ./target/release/openphoton serve \
     --port 8090 \
     --qwen4-dir ~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw \
     --photon-shell models/qwen4-35b-looped-photon
   ```
3. Verify `/health` and sustained decode at 12.5k context in `prime-agent` (`NO_PROXY='*'`), then check server logs for post-prefill decode `tok/s`:
   ```bash
   NO_PROXY='*' curl -sf http://127.0.0.1:8090/health
   NO_PROXY='*' prime-agent --provider openphoton --model openphoton-recgen --thinking off \
     -p "Write a clear 150-word technical explanation of how Metal simdgroup_matrix and KV-cache compression reduce memory bandwidth during LLM decoding on Apple Silicon."
   ```
