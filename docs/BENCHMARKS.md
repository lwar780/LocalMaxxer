# Benchmarks: CUDA vs Vulkan A/B on the GTX 1050 Ti

This document describes how to run an A/B benchmark of the CUDA dense-GEMM path
against the Vulkan path on a GTX 1050 Ti, how to read the metrics, and how to
read the `cuda_gemm` skip entries in diaglog.

## Scope

- Hardware under test: NVIDIA GTX 1050 Ti (Pascal, compute capability 6.1, 4 GiB VRAM).
- The A/B compares two runs of the same model and prompt. Only the GPU route changes.
- CUDA is used only for dense f32 GEMMs. Quantized and bf16 weights, and shapes that
  do not match a dense GEMM, stay on Vulkan. Expect small or no A/B difference on
  quantized models. A skip is normal for those weights, not an error.

## Prerequisites

1. Build the engine in release mode from `engine/`:

   ```sh
   cd engine
   cargo build --release
   ```

   If the build fails on registry authentication, log in to the registry first
   (`cargo login --registry <name>`) or set the registry token environment variable.
2. Pick one GGUF model and keep it fixed for both runs. Record its file path and checksum.
3. Close other GPU-heavy applications. The 1050 Ti has 4 GiB VRAM, so other apps
   change the results.

## Switching the route

The route is selected with the `LMX_CUDA` environment variable:

| `LMX_CUDA` | Behavior                                                        |
|------------|-----------------------------------------------------------------|
| `off`      | CUDA dense GEMM disabled. Vulkan runs every GEMM.               |
| `on`       | CUDA dense GEMM preferred for eligible weights.                 |
| `auto`     | Default (unset, empty or `auto`). The planner decides.          |

Any other value logs an error under diaglog scope `cuda_prefill` and falls back to `auto`.

## A/B procedure

Run each leg twice and discard the first run (warm-up, page cache, shader compile).
Use the second run for the numbers.

1. Vulkan leg (baseline):

   ```sh
   LMX_CUDA=off ./target/release/<engine> bench /path/to/model.gguf --json > ab-vulkan.json
   ```

2. CUDA leg (candidate):

   ```sh
   LMX_CUDA=on ./target/release/<engine> bench /path/to/model.gguf --json > ab-cuda.json
   ```

3. Keep the same prompt, thread count and knobs for both legs. Pass knobs
   through the same flags on both commands. Without `--json`, the command prints
   human-readable text instead.

4. Compare the two JSON reports. The `tuner` module provides the comparison:

   - `tuner::compare_reports(&reference, &candidate) -> BenchDelta`: pure comparison of two
     `benchmark_report` JSON values. `reference` is the Vulkan run, `candidate` is the CUDA run.
   - `tuner::log_comparison(&reference, &candidate, "cuda vs vulkan")`: writes one entry to
     diaglog under scope `bench_ab`. It logs at `warn` when decode regressed, otherwise at `info`.
   - `tuner::compare_text(&delta)`: plain-text A/B summary.

   Wiring these into a CLI subcommand is outside this document. Until that exists,
   call them from a test or a small harness.

## Expected metrics

`bench --json` emits these fields (the same keys are used by the comparison):

| Field           | Meaning                                                             |
|-----------------|---------------------------------------------------------------------|
| `tok_s`         | Decode tokens per second (`tokens / decode_s`). Primary metric.     |
| `ttft_s`        | Time to first token, including prefill. Second metric.              |
| `load_s`        | Model load time. Informational, not part of the A/B verdict.       |
| `memory.ram_gb` | Peak process RAM (GiB). Informational.                              |
| `memory.vram_gb`| Peak VRAM (GiB). The CPU-only path reports 0.                        |
| `predicted_tok_s_low/high` | Planner prediction for the same model. Context only.     |

Acceptance guidance for a CUDA leg:

- `tok_s` must not fall more than 15% below the Vulkan leg. The comparison flags
  a regression beyond that threshold (`DECODE_REGRESSION_THRESHOLD = 0.15`).
- TTFT is reported as a percentage change. Positive means the CUDA first token is slower.
  TTFT is informational; it is not a pass/fail gate.
- Record both raw values (tok/s, TTFT) alongside the percentages. Do not report
  the percentage alone.

Fill in your own measured numbers. This document does not include reference
values for the 1050 Ti.

## Reading the regression warning

A `warn` entry under scope `bench_ab` reads like:

```
cuda vs vulkan: decode regression -18.4% exceeds 15% threshold (24.10 -> 19.66 tok/s)
```

This means decode on the candidate dropped more than 15% against the reference.
Check the following before concluding the CUDA route is slower:

1. Re-run both legs. Look for thermal throttling or another process using the GPU.
2. Confirm the model is dense f32 on the eligible path. Quantized models mostly
   stay on Vulkan, so the difference should be noise.
3. Check the `cuda_gemm` entries (next section) for a tripped route. A trip means
   CUDA failed partway and Vulkan ran the rest.

## Reading diaglog `cuda_gemm` skips

Diaglog is a bounded in-memory ring. Read it with the `diag_logs` IPC message,
filtered by `scope` set to `cuda_gemm`. The `n` field caps the count (default 200).

Entries come from `gpu.rs`. Each skip reason is logged once per process, so a
repeated reason does not repeat in the log.

| Level  | Message                                                              | Meaning                                                                                  |
|--------|----------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| `info` | `skip, using vulkan: weight is quantized or bf16, not dense f32`     | The weight is not dense f32. Expected for quantized models. This GEMM runs on Vulkan.    |
| `info` | `skip, using vulkan: shape does not match a dense GEMM`              | The weight's shape or stride is not a dense GEMM. Expected for some layers. Runs on Vulkan. |
| `error`| `gemm NxRxC failed, using <fallback>: <error>`                        | A CUDA call failed. The route is tripped for the rest of the process, so later GEMMs run on Vulkan. The error text follows the colon. |

Each `info` skip carries detail: `kind`, `rows`, `cols`, `n`. Use these to see which
layers skipped.

How to read a run:

- Only `skip` lines, no `error`: CUDA handled the eligible GEMMs. The rest are
  correctly on Vulkan. Compare `tok_s` as normal.
- An `error` line: the CUDA route is off for the rest of the process. Treat the
  candidate leg as Vulkan-only for this run, and do not use it as CUDA evidence.
  Restart the process and repeat.
- Many `skip` lines on a model you expected to be dense f32: the model is probably
  quantized. The A/B then tests almost nothing on CUDA.

## Recording results

For each A/B pair, record:

- Engine commit, model file name and checksum, prompt, thread count, `LMX_CUDA` value.
- Both `tok_s` and `ttft_s` values, and the percentage deltas.
- Whether the regression warning fired.
- Any `cuda_gemm` `error` line, and the skip reasons seen.

## Recording route switches in the A/B record

Each `cuda_gemm` route switch is logged as `info` `route switch <from> -> <to>` (`vulkan`, `cuda`).
The line is written when the engine that runs a dense GEMM changes between two consecutive GEMMs.
The detail holds `kind`, `rows`, `cols` and `n` for the GEMM that caused the change.

The current engine has no VRAM eviction in the CUDA weight cache (see SETUP.md, section 7).
So a switch does not come from an eviction. Record every switch, and explain it from the
weight kinds and shapes in its detail. Treat an unexplained switch as a finding to report.

For each leg, capture the `cuda_gemm` and `cuda_prefill` entries from the diaglog, with
`diag_logs` filtered by `scope` and `level`, or from stderr:

1. Scope `cuda_gemm`, all levels: the `route switch` lines, the `skip, using vulkan` lines, and any `error` line.
2. Scope `cuda_prefill`: the `prefill route=` line that sets the route for the leg.
3. Startup line: the `LMX_CUDA` and `LMX_MAX_BATCH` values and the effective `batch=` value.

Add these fields to the A/B record for each pair:

- `LMX_CUDA` and `LMX_MAX_BATCH` values for each leg, and the effective `batch=`.
- Count of `route switch` lines per leg, with the first and last switch detail (`kind`, `rows`, `cols`, `n`).
- Distinct `skip, using vulkan` reasons seen. Each reason is logged once per process, so repeats do not appear.
- Whether any `error` line appeared, and whether the route is tripped (`disabled for this process`).
- For the CUDA leg: the route line (`prefill route=cuda`) and whether any switch happened after the first GEMM of the prefill.

Use the switch counts to judge the route comparison. If the CUDA leg has switches and the
Vulkan leg has none, the timing difference may come from the route mix, not from the CUDA kernel
alone. Report the timing with the switch counts beside it.

## Max-speed A/B procedure

Use this procedure to compare batch width and the `max-speed` tuner preset on the GTX 1050 Ti (4 GiB).
It extends the route A/B above: keep `LMX_CUDA` fixed while you vary batching and tuning.

### Knobs under test

| Knob | Values | Source |
|------|--------|--------|
| `LMX_MAX_BATCH` | `1`, `2`, `auto` | `engine/src/runtime.rs` `max_batch()`. Default 2, clamped 1 to 8. `auto` is not a parsed value: it falls back to the default `2`. Treat "auto" as "variable unset", and record it as `unset` |
| `LM_TUNE_PRESET` | `balanced`, `max-speed` | `engine/src/tuner.rs` `ENV_KNOBS` |
| `LM_MAX_SPEED` | `0`, `1` | `engine/src/tuner.rs` `ENV_KNOBS`, CLI `--max-speed=` |

`LMX_MAX_BATCH` and the tuner knobs are independent. Set one per leg and keep the other fixed.

Batch legs (preset fixed at `balanced`):

1. `LMX_MAX_BATCH=1`: single-stream layout. This is the baseline. SETUP.md says to use it on 4 GiB.
2. `LMX_MAX_BATCH=2`: the default.
3. `LMX_MAX_BATCH` unset: "auto" in this table. Record the startup `batch=` value, which must read `2`.

Preset legs (`LMX_MAX_BATCH=1` fixed, so batching does not confound the preset):

4. `LM_TUNE_PRESET=balanced` (or `LM_MAX_SPEED=0`).
5. `LM_TUNE_PRESET=max-speed` (or `LM_MAX_SPEED=1`).

Run each leg from a cold start. Use the same model file, prompt, thread count and `LMX_CUDA` value
across legs. Run at least three repeats per leg and keep the order randomized or alternated.

### Diaglog scopes to capture

Scope names below are the ones the engine emits. `batch_sched` and `speed` are not engine scopes, so the table maps them to the real ones.

| Scope | What it shows | Where it comes from |
|-------|---------------|---------------------|
| `engine` | Continuous-batching scheduler line `continuous batching: up to N sequence(s) at once`. Use this in place of `batch_sched` | `ipc::log` routes to scope `engine` (`engine/src/ipc.rs`) |
| `engine` startup line | `batch=` and `LMX_MAX_BATCH=` values, with `cuda_policy` | `engine/src/runtime.rs` startup log, via `ipc::log` |
| `tuner` | Knob resolution, including `preset=` and `max_speed=` in the `tuning knobs:` line | `engine/src/tuner.rs` |
| `bench_ab` | The decode regression verdict (`warn` on regression, else `info`). Use this in place of `speed` | `BENCH_AB_SCOPE` in `engine/src/tuner.rs` |
| `cuda_gemm` | `route switch`, `skip, using vulkan`, `error`, `weight cache cap` | `CUDA_GEMM_SCOPE` in `engine/src/gpu.rs` |
| `cuda_prefill` | `prefill route=` line | `CUDA_SCOPE` in `engine/src/runtime.rs` |

Capture with `diag_logs` filtered by `scope`, or from stderr. Save the full ring for each leg, not just the filtered lines.

### Expected Pascal outcomes

These are predictions to test, not measured results.

- Decode is memory-bandwidth-bound on the 1050 Ti (about 112 GB/s). Each decoded token reads the
  weights once, so the batch width gives little decode speed-up. Expect `LMX_MAX_BATCH=2` to be close to
  `1` on single-turn decode, and to help only when two turns are active at once.
- Gains from batching should come from fewer drains of the GPU queue, not from faster kernels. A drain
  happens at the Vulkan-to-CUDA switch (`engine/src/gpu.rs`, `cuda_dense_mm`). So a leg with fewer
  `route switch` lines should show equal or better throughput. A leg with more switches is suspect.
- `max-speed` picks the fastest fitting pack by `tok_s_high` (`tuner.rs` `best_plan`). Expect it to pick a
  smaller or more aggressive variant. It may trade quality for speed, so record the chosen model variant
  and mode from the `tuner` scope.
- A `bench_ab` `warn` in any leg means decode regressed beyond the threshold. Treat that leg as a finding.

### Recording template

Copy this block for each leg. Fill all fields.

```
Leg:                   <name, e.g. batch-2 / max-speed-on>
Commit:                <engine commit>
Model:                 <file name, checksum>
Prompt / threads:      <prompt id>, <thread count>
LMX_CUDA:              <value>
LMX_MAX_BATCH:         <value or unset>; startup batch= <value>
LM_TUNE_PRESET:        <balanced | max-speed>; LM_MAX_SPEED <value>
Chosen plan:           <variant, mode, tok_s_high from tuner scope>
Prefill tok/s:         <r1, r2, r3>  median <x>
Decode tok/s:          <r1, r2, r3>  median <x>
route switch count:    <n>; first <kind rows cols n>; last <kind rows cols n>
skip reasons:         <distinct list>
error lines:          <none | list>; route tripped: <yes/no>
bench_ab verdict:      <info | warn>
Notes:                 <unexplained switches, VRAM or RSS observations>
```


## CPU-path speed A/B (pascal-4gb tier)

Goal: measure how RAM-streaming thread count and the expert cache move decode tok/s on the
Pascal 4 GB box when the model does not fit in VRAM or RAM. Target case: a 39 GB MoE model on
16 GB RAM, where expert weights stream from SSD and the CPU path is the bottleneck.

### Knobs under test

| Knob | CLI | Env | Notes |
|------|-----|-----|-------|
| Preset | `--preset=pascal-4gb` | `LMX_TUNE_PRESET=pascal-4gb` (or `LM_TUNE_PRESET`) | Alias of `max-speed`, threads = all logical CPUs, GPU expert cap 1.0 |
| RAM threads | `--threads=N` | `LM_THREADS=N` | Capped at the benchmarked thread count when a benchmark exists |
| Expert cache | `--gpu-expert-cap=F` | `LM_GPU_EXPERT_CAP=F` | Fraction of experts allowed in VRAM (0.05..1.0). 1.0 = default |
| Max speed | `--max-speed=1` | `LM_MAX_SPEED=1` | Implied by the pascal-4gb preset |

Note: there is no `LMX_EXPERT_CACHE_MB` knob in the engine. The expert cache is sized by the
GPU expert cap (`gpu-expert-cap`) and by the runtime VRAM ladder. On a CPU-only run the cap
has no effect, so for the CPU path only the thread count is a real variable today.

### Procedure

1. Run `check` with the baseline and confirm the report shows the active preset:
   `LocalMaxxer check --preset=balanced` and read `Active preset:` and `active_preset` in JSON.
2. Pin the machine: close heavy apps, plug in power, note free RAM and swap.
3. Baseline (balanced, auto threads): run the same fixed prompt and token count three times.
   Record the median decode tok/s.
4. Thread sweep: for N in {physical cores, logical cores}, run `--threads=N` three times each.
   Check `threads effective` in `check` output so the cap is visible.
5. Preset run: `LMX_TUNE_PRESET=pascal-4gb`, three runs. Confirm `alias of max-speed` in output.
6. Expert cache sweep (only when the GPU path is active): `LM_GPU_EXPERT_CAP` at 1.0, 0.5, 0.25,
   three runs each. Note any retry lines about "smaller expert cache" in diaglog.
7. Compare with `compare_reports` / `bench_ab`; a decode drop beyond the regression threshold is a warn.

### Expected tok/s movement (hypotheses, to be measured)

These are predictions to check, not measured results.

- Threads: moving from a low count (for example 4) to all logical threads should raise decode
  tok/s on the RAM-streaming share, but gains flatten once SSD reads dominate. Expect a
  single-digit to low-double-digit percent change, with diminishing returns past physical cores.
- Expert cache at 39 GB on 16 GB RAM: most experts must stream from SSD (tuner assumes about
  1.5 GB/s). Expect the cache change to move tok/s by a small amount, and to show as a cache
  hit-rate change in diaglog before it shows in tok/s.
- Any movement larger than about 20% either way is unexpected for this box. Re-run and check
  thermals and swap before recording it.

### Recording template

```
Date:                  <YYYY-MM-DD>
Box:                   Pascal GTX 1050 Ti 4 GB, <CPU model>, <physical>/<logical> cores, <RAM> GB
Model:                 <model id>, <size> GB, <quant>
Preset:                <balanced | pascal-4gb | max-speed>
Threads requested:     <auto | N>
Threads effective:     <N from check>
GPU expert cap:        <F>
Prompt / tokens:       <prompt id>, <n tokens>

Run          Decode tok/s    Prefill tok/s    RSS GB    Notes
baseline     <a> <b> <c>     <...>            <...>     <...>
threads=N    <a> <b> <c>     <...>            <...>     <...>
pascal-4gb   <a> <b> <c>     <...>            <...>     <...>
cap=F        <a> <b> <c>     <...>            <...>     <...>

Median decode delta vs baseline:  <+/- %>
Hit rate (diaglog, if cached):    <%>
Diaglog scopes captured:          tuner.check, speed, bench_ab
Verdict:                          <info | warn>
Notes:                            <swap, thermals, retries>
```
