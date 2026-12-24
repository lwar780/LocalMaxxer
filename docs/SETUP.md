# LocalMaxxer Setup Guide — GTX 1050 Ti (4 GB) / Windows

## 1. Prerequisites
- Windows 10/11, NVIDIA driver ≥ 527 (tested path: 582.66).
- Rust toolchain (stable) with a working crates.io/registry token.
- Model: `qwen4` GGUF (iq3xs variant) in your models dir.

## 2. Build
```powershell
cd engine
cargo check                     # baseline, cuda feature OFF
cargo check --features cuda     # optional cuBLAS prefill (needs CUDA 12.9 toolkit; CUDA 13 dropped sm_61)
cargo build --release
```
If the registry returns 401, refresh your Artifactory token (`tarmac artifactory login cargo`).

## 3. Run
```powershell
lmx-engine check --bench        # hardware + tuner plan + benchmark
lmx-engine bench <model.gguf>   # load time, TTFT, decode tok/s, RSS
```

## 4. Key env knobs
| Var | Values | Effect |
|---|---|---|
| `LMX_CUDA` | `off`/`on`/`auto` | CUDA prefill route (auto = CUDA when available) |
| `LMX_MAX_BATCH` | 1–8 (default 2) | concurrent sequences interleaved; `1` restores single-stream layout |
| `LM_TUNE_PRESET` | `balanced`/`max-speed`/`low-vram` | tuner preset |
| `LMX_CATALOG` | path | external model catalog JSON |
| `LMX_KNOB_HELP` | `1` | dump knob help to diaglog |
| `--gguf <path>` | — | bypass catalog, load explicit file |

## 5. Diagnostics
- Engine prints `[diaglog LEVEL scope] msg | detail` to stderr; app shows a log panel.
- IPC: `diag_logs` request with `n`, `scope`, `level` filters; reply has `logs`, `fatal`.
- On any CUDA failure the route trips to Vulkan permanently and logs under `cuda_gemm`.

## 6. Iterate on failures
1. Reproduce, grab `diag_logs` tail + stderr.
2. Check `cuda_gemm` skip reasons (quantized/strided weights skip CUDA by design).
3. A/B with `LMX_CUDA=off` vs `on` — see docs/BENCHMARKS.md; expect decode ≈ equal on Pascal (bandwidth-bound), prefill gains only.

## 7. Pascal / 4GB notes

These notes cover the GTX 1050 Ti (Pascal, sm_61, 4 GiB VRAM).

**CUDA weight cache.** The CUDA dense-GEMM path uploads each dense f32 weight to device
memory the first time it is used, keyed by the weight's Vulkan device address. The copy stays
for the life of the process. The cache has no VRAM cap and no eviction in the current engine,
so the cached weights add to the Vulkan model's VRAM use. If a CUDA allocation or GEMM fails,
the route trips to Vulkan for the rest of the process (see section 5). Only the tuner budget
knobs below limit VRAM use.

**VRAM headroom.** `LM_VRAM_RESERVE_GIB` (or `--vram-reserve-gib=X`, range 0 to 16) holds back
X GiB from the tuner's VRAM budget. The `low-vram` value of `LM_TUNE_PRESET` selects the
low-memory preset. Use these before reducing the model.

**Expected `cuda_gemm` logs on 1050 Ti.**
- `info` `skip, using vulkan: weight is quantized or bf16, not dense f32`. Normal for quantized
  GGUF weights such as the iq3xs `qwen4` variant. Each distinct skip reason is logged once per process.
- `info` `skip, using vulkan: shape does not match a dense GEMM`. Normal for strided shapes.
- `info` `route switch vulkan -> cuda` or `route switch cuda -> vulkan`. Logged when consecutive
  dense GEMMs use different engines. Not a fault.
- `error` `gemm ... failed, using vulkan`. Not expected. The CUDA route is disabled for the
  rest of the process. The `cuda_prefill` scope then logs `disabled for this process after an earlier CUDA error`.
- At startup, `cuda_prefill` logs `prefill route=cuda` (ready) or `prefill route=fallback` with the reason.

**LMX_CUDA.** Keep the default `auto`. Use `off` for the Vulkan baseline in an A/B run. Use `on`
only for debugging: when CUDA is unavailable, `on` logs an error where `auto` falls back silently.
CUDA GEMMs need a build with `--features cuda` against the CUDA 12.9 toolkit (CUDA 13 dropped sm_61).
Without that feature, every prefill route is `fallback`, whatever `LMX_CUDA` is set to.

**LMX_MAX_BATCH.** The default is 2 and the value is clamped to 1 to 8. The startup log shows
the effective `batch=` value. On 4 GiB, use `1` for single-stream runs and for A/B baselines, so
that batch layout does not confound the route comparison. Raise it only after checking VRAM and
RSS under real load.

Windows CUDA build recipe (MSVC target, `dlltool` pitfall, glslang, deploy): see [BUILD_WINDOWS.md](BUILD_WINDOWS.md).
