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
