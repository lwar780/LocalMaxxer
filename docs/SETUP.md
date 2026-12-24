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