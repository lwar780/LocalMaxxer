# LocalMaxxer Wishlist Roadmap

> Grounded engineering roadmap mapping the 10 wishlist areas to exact existing files, symbols, current behavior, proposed contracts, dependencies, phased execution order, and integration seams with **Batching**, **Visibility**, and **CudaPrefill**.

---

## Table of Contents

1. [Executive Summary & Dependency Graph](#executive-summary--dependency-graph)
2. [Current Architecture Baseline (Existing Files & Symbols)](#current-architecture-baseline-existing-files--symbols)
3. [What Batching, Visibility, and CudaPrefill Already Cover](#what-batching-visibility-and-cudaprefill-already-cover)
4. [Wishlist Area Breakdown (1–10)](#wishlist-area-breakdown-110)
   - [1. Custom Model/Variant Registration + Single `catalog.json` Schema](#1-custom-modelvariant-registration--single-catalogjson-schema)
   - [2. Engine Check/Introspection CLI & Clear Load Errors](#2-engine-checkintrospection-cli--clear-load-errors)
   - [3. Decouple `downloaded` from Hardcoded `catalog::MODELS`](#3-decouple-downloaded-from-hardcoded-catalogmodels)
   - [4. Local GGUF Import Workflow (Incl. Split Shards)](#4-local-gguf-import-workflow-incl-split-shards)
   - [5. External Config + `--gguf` / `--model-path` Flag](#5-external-config----gguf----model-path-flag)
   - [6. `verify-manifest` Tooling & Canonical `manifest.json` Format](#6-verify-manifest-tooling--canonical-manifestjson-format)
   - [7. UI Observability (Paths, Expected Files, Hello/Downloaded State, Copyable Error)](#7-ui-observability-paths-expected-files-hellodownloaded-state-copyable-error)
   - [8. Safe Dev/Debug Hooks (Log Panel, Diagnostic Bundle)](#8-safe-devdebug-hooks-log-panel-diagnostic-bundle)
   - [9. Low-VRAM Tuning Controls & Built-in Benchmark](#9-low-vram-tuning-controls--built-in-benchmark)
   - [10. Robust Download/Resume + Local Reconciliation](#10-robust-downloadresume--local-reconciliation)
5. [Phased Implementation Order](#phased-implementation-order)
6. [Cross-Cutting Risks & Non-Goals](#cross-cutting-risks--non-goals)

---

## Executive Summary & Dependency Graph

LocalMaxxer currently splits model metadata across two disconnected registries:
- **Engine (Rust):** compile-time `catalog::MODELS` (`&'static [ModelSpec]`) in `engine/src/catalog.rs`, read by `engine/src/main.rs`, `engine/src/runtime.rs`, and `engine/src/tuner.rs`.
- **App (Electron/TS):** compile-time `VARIANTS: VariantSpec[]` plus a separate user-data `catalog.json` sidecar of custom `VariantSpec[]` in `app/src/main/downloads.ts` (passed from `app/src/main/main.ts:114`).

The core architectural goal of this roadmap is to collapse both registries onto a single versioned `catalog.json` schema, make model discovery/loading filesystem- and manifest-driven, expose deterministic CLI/IPC introspection and errors, and surface those signals cleanly in the Electron UI by building on top of the **Visibility** diagnostics layer that is already in place.

```text
Phase 0 (Foundations — no breaking UI changes)
  [6] Canonical manifest.json + verify-manifest CLI
  [2] Engine check/introspection CLI + structured load errors
  [3] Decouple `hello.downloaded` from hardcoded catalog::MODELS

Phase 1 (Unified Registry & Direct Path Loading)
  [1] Single catalog.json schema (Rust + TS)  <── depends on [6]
  [5] External config + --gguf / --model-path  <── depends on [2], [3]

Phase 2 (Local Workflows & Reconciliation)
  [4] Local GGUF import workflow (incl. split shards)  <── depends on [1], [2], [6]
  [10] Robust download/resume + local reconciliation   <── depends on [6], [3]

Phase 3 (UI Observability & Safe Debug Tooling)
  [7] UI observability (paths, expected files, hello/downloaded, copyable error) <── depends on [1], [2], [3], [6]
  [8] Safe dev/debug hooks (log panel, diagnostic bundle)                        <── depends on Visibility baseline + [7]

Phase 4 (Performance & Low-VRAM Controls)
  [9] Low-VRAM tuning controls & built-in benchmark  <── depends on [2], [5], Batching, CudaPrefill
```

---

## Current Architecture Baseline (Existing Files & Symbols)

| Area | Existing File | Key Symbols | Current Behavior |
|------|--------------|-------------|------------------|
| Engine catalog | `engine/src/catalog.rs` | `ModelSpec`, `Variant`, `MODELS`, `Pack`, `PACKS`, `NATIVE_PACK` | Static compile-time slices (`qwen4-35b-a3b` with 4 variants `q4_k_m`, `ud_iq2_xxs`, `ud_q5_k_m`, `q8_0`; `lfm2.5-8b-a1b`; `PACKS` `max`/`quality`/`balanced`/`lite`/`tiny`; `NATIVE_PACK`). |
| Engine IPC & CLI | `engine/src/main.rs` | `hello()`, `error()`, `model_state()`, `load()`, `handle()`, `memory_report()` | `hello()` returns `type: "hello"`, `engine: "lmx-engine"`, `version`, `protocol`, `phase: 1`, `inference: true`. `handle("hello")` adds `downloaded` by filtering `catalog::MODELS` with `runtime::find_model_file(m.id)`. CLI subcommands include `serve`, `--parent-pid`, `pc`, `tts`, `image`, `probe`, `bench`, `simulate`, `inspect`, `meta`, `tensor-stats`, `generate`, `template`, `agent-prompt`, `turbo-train`, `turbo-data`, `bench-experts`, `dq-cmp`, `gpu-mv`, `--version`. |
| Engine discovery & runtime | `engine/src/runtime.rs` | `models_dir()`, `is_weights()`, `find_model_file()`, `find_variant()`, `load()`, `start_ram_warm()`, `warm()` | `models_dir()` checks `LMX_MODELS` env var, then walks up 4 parent directories from executable looking for `models/`, else falls back to `"models"`. `find_variant()` checks `prefer` dir, then `catalog::MODELS` dirs sorted by quality, then `root`, then subdirs of `root`. Skips `-of-` shards other than `-00001-of-`. |
| Engine GGUF parser | `engine/src/gguf.rs` | `Gguf::open()`, `Model::open()`, `split_pattern()`, `describe()`, `layer_pattern()` | Already handles split shards (`{prefix}{i:05}-of-{total:05}{suffix}`), records missing shards in `Model::missing`, and formats shard diagnostics in `describe()`. |
| Engine tuner | `engine/src/tuner.rs` | `Budget`, `Plan`, `Tier`, `from()`, `to_json()`, `hit_rate()`, `packs_for()`, `plan_model()`, `plan_variant()`, `context_max()`, `best_plan()`, `tier()`, `warnings()`, `recommend()`, `simulate()` | Hardcoded constants (`VRAM_RUNTIME_GIB = 0.75`, `RAM_RESERVED_GIB`, `STEP_FIXED_S`, `LAYER_SYNC_S`, `GPU_DENSE_EFF`, `GPU_EXPERT_EFF`, `CPU_EXPERT_EFF`, `CPU_ONLY_EFF`, `SSD_GBS`, `MAX_DISK_SHARE`). Iterates `catalog::MODELS` in `recommend()` and `simulate()`. |
| Engine GPU & IPC | `engine/src/hw/gpu.rs`, `engine/src/ipc.rs` | `GpuInfo`, `GpuStatus`, `ComputeBusy`, `compute_busy()`, `note_swaps()`, `status()`, `process_vram_usage()`, `ipc::gpu_status()`, `ipc::send()`, `ipc::read_frame()`, `ipc::log()` | Length-prefixed JSON framing (`MAX_FRAME = 16 MiB`). Logs go to stderr (`[level] msg`). `gpu_status` reports compute activity, VRAM used/total MB, and expert swap counters. |
| Engine CUDA prefill | `engine/src/cuda.rs`, `engine/Cargo.toml` | `available()`, `prefill_gemm()`, `PrefillGemm`, `CudaError`, `CudaResult` | Optional Cargo feature `cuda = ["dep:cudarc"]` (off by default). `cudarc = "=0.19.10"` with `dynamic-loading` and `cuda-12090` (preserves `sm_61` Pascal support). |
| App downloads | `app/src/main/downloads.ts` | `FileSpec`, `VariantSpec`, `VARIANTS`, `DlStatus`, `DlState`, `Downloads`, `extras()`, `saveExtras()`, `register()`, `scan()`, `repair()`, `start()`, `pause()`, `pauseAll()`, `remove()`, `readManifest()`, `writeManifest()`, `isVerified()`, `fetchFile()` | Reads/writes user-data `catalog.json` as `VariantSpec[]` (`app/src/main/main.ts:114`). Manages `manifest.json` per variant dir (`repo`, `revision`, `files[]` with `{file, bytes, sha256}`). Forks `dlworker.js` via Electron `utilityProcess`. |
| App download worker | `app/src/main/dlworker.ts` | `hashExisting()`, `stream()`, `run()` | Resumes `.part` files using HTTP `Range: bytes=<have>-`. Verifies pre-existing prefix via streaming SHA-256 (`hashExisting()`). Deletes `.part` on HTTP range reset or SHA-256 mismatch; atomically renames `.part` → final path on match. |
| App Hugging Face hub | `app/src/main/hub.ts` | `hubSearch()`, `repoListing()`, `quantVariants()`, `probeGguf()`, `headerFile()`, `friendly()` | Queries HF API for GGUF repos, extracts LFS OIDs (`sha256`) and sizes, groups split shards (`-\d{5}-of-\d{5}\.gguf`), probes remote GGUF headers, and picks `-00001-of-` as the header file. |
| App engine supervisor | `app/src/main/engine.ts` | `EngineProcess`, `start()`, `send()`, `stop()`, `killNow()`, `getLogs()`, `getLastError()`, `getLastHello()`, `buildDiagnosticBundle()` | Spawns `lmx-engine serve --parent-pid <pid>` (optionally wrapped in `systemd-run` on AppArmor-confined Linux). Tracks last hello, last error, and a 500-line FIFO log ring. |
| App diagnostics | `app/src/main/diagnostics.ts` | `LOG_CAPACITY`, `LogSource`, `LogEntry`, `EngineErrorRecord`, `DiagnosticBundle`, `LogRing`, `toJsonSafe()`, `runtimeVersions()`, `buildBundle()` | Schema v1 `DiagnosticBundle` capturing timestamp, platform, arch, `process.versions`, `os.release()`, `lastHello`, `lastError`, bounded `logs`, and caller-supplied `extra`. |
| App main & renderer | `app/src/main/main.ts`, `app/src/renderer/downloads.ts`, `app/src/renderer/app.ts` | `ALLOWED`, `downloads`, `initDownloads()`, `forModel()`, `variantsOf()`, `modelsFolder()`, `chooseFolder()`, `downloadLine()`, `downloadPanel()` | Renderer sends `{ type: 'hello' }` whenever a download completes (`app/src/renderer/downloads.ts:21`) to refresh engine state. `main.ts` logs engine lines to `path.join(app.getPath('userData'), 'engine.log')`. |

---

## What Batching, Visibility, and CudaPrefill Already Cover

These three subsystems are already present in the current working tree (or committed baseline) and must be **reused, not duplicated**:

### 1. Batching
- **Already covered:**
  - `engine/src/gmodel.rs`: batched GPU execution primitives and cache maintenance (`maintain_n()`, `prefill_chunk()`).
  - `engine/src/runtime.rs`: batched prompt prefill/decode loop controlled by `LMX_NOBATCH` and `LMX_CHUNK` (`engine/src/main.rs:898-899` shows the same knobs in CLI `generate`).
- **Integration seams for this roadmap:**
  - **Wishlist #5 (external config):** expose `batching: { enabled, max_chunk }` as typed config fields that override `LMX_NOBATCH` / `LMX_CHUNK`.
  - **Wishlist #9 (low-VRAM tuning & benchmark):** include prefill chunk size and batching toggle in the benchmark matrix and `tuner::Plan` output so low-VRAM GPUs can trade peak scratch memory for throughput cleanly.
  - **Wishlist #8 (diagnostics):** include effective `batched` and `prefill_chunk` values inside `DiagnosticBundle.extra` and `model_state`.

### 2. Visibility
- **Already covered:**
  - `app/src/main/diagnostics.ts`: `LogRing` (500-entry bounded FIFO, 4000-char line cap), `LogEntry`, `EngineErrorRecord`, `DiagnosticBundle` (`schema: 1`), `buildBundle()`, `toJsonSafe()`, `runtimeVersions()`.
  - `app/src/main/engine.ts`: `EngineProcess.getLogs()`, `getLastError()`, `getLastHello()`, `buildDiagnosticBundle(extra)`.
  - `engine/src/hw/gpu.rs` & `engine/src/ipc.rs`: `ComputeBusy`, `compute_busy()`, `note_swaps()`, `GpuStatus`, `status()`, and `ipc::gpu_status()` reply (already allowlisted in `app/src/main/main.ts:53` `ALLOWED`).
  - `app/src/renderer/app.ts`: UI wiring consuming status/error visibility updates.
- **Integration seams for this roadmap:**
  - **Wishlist #8 (safe dev/debug hooks):** do **not** create a second log buffer or bundle format. Add IPC handlers in `app/src/main/main.ts` that call `engine.getLogs()`, `engine.getLastError()`, `engine.getLastHello()`, and `engine.buildDiagnosticBundle(extra)` directly, enriching `extra` with active `modelsDir`, `catalog.json` path, per-variant `manifest.json` health, and latest `gpu_status`.
  - **Wishlist #7 (UI observability):** render `getLastHello()` (incl. resolved paths & `downloaded` list), `getLastError()` with a copy button, and `gpu_status` swap/VRAM metrics directly inside the UI.
  - **Wishlist #2 (engine errors):** emit structured JSON errors from `engine/src/main.rs` so `EngineProcess.lastErr` preserves error `code`, `path`, and remediation hint instead of a bare string.

### 3. CudaPrefill
- **Already covered:**
  - `engine/Cargo.toml`: optional `cuda = ["dep:cudarc"]` feature flag (`cudarc = "=0.19.10"`, `dynamic-loading`, `cuda-12090` keeping `sm_61` Pascal support). Off by default so builds never require the CUDA toolkit.
  - `engine/src/cuda.rs`: `available()`, `prefill_gemm()`, `PrefillGemm` (`new(ordinal)`, `ordinal()`, `sgemm(...)`), `CudaError`, `CudaResult`, plus a safe stub implementation when `feature = "cuda"` is disabled.
- **Integration seams for this roadmap:**
  - **Wishlist #2 (introspection CLI):** report `cuda_feature_compiled`, `cuda_available` (`cuda::available()`), and active prefill backend in `lmx-engine probe` / `check` and `hello`.
  - **Wishlist #5 (external config):** add `prefill_backend: "auto" | "vulkan" | "cuda" | "cpu"` so users can disable or force cuBLAS prefill without recompiling.
  - **Wishlist #9 (tuning & benchmark):** record prefill backend and tok/s in the built-in benchmark JSON so users on NVIDIA GPUs can compare Vulkan vs. CUDA prefill directly.

---

## Wishlist Area Breakdown (1–10)

### 1. Custom Model/Variant Registration + Single `catalog.json` Schema

- **Existing files & symbols:**
  - `engine/src/catalog.rs`: `ModelSpec`, `Variant`, `MODELS`, `Pack`, `PACKS`, `NATIVE_PACK`
  - `engine/src/tuner.rs`: `packs_for()`, `plan_variant()`, `recommend()`, `simulate()`
  - `engine/src/runtime.rs`: `find_variant()`, `load()`
  - `engine/src/main.rs`: `load()`, `handle("hello")`
  - `app/src/main/downloads.ts`: `FileSpec`, `VariantSpec`, `VARIANTS`, `extras()`, `saveExtras()`, `register()`, `all()`
  - `app/src/main/main.ts`: line 114 (`new Downloads(modelsDir, () => path.join(app.getPath('userData'), 'catalog.json'))`)
  - `app/src/main/hub.ts`: `quantVariants()`, `probeGguf()`
- **Current behavior:**
  - Engine only knows compile-time `catalog::MODELS` (`&'static [ModelSpec]`).
  - App merges hardcoded `VARIANTS` with user-data `catalog.json` containing a flat `VariantSpec[]` array (no model-level metadata like `arch`, `layers`, `expert_count`, `max_context`, or `kv_kb_per_token`).
  - Custom models registered via `downloads.register(v)` (`app/src/main/main.ts:668`) are invisible to `engine/src/catalog.rs`, `tuner::best_plan()`, and `hello.downloaded`.
- **Proposed contract (`catalog.json`, schema v1):**
  ```json
  {
    "schema": 1,
    "updated_at": "2026-12-25T00:00:00Z",
    "models": [
      {
        "id": "qwen4-35b-a3b",
        "source": "builtin | custom | local",
        "arch": "qwen3moe",
        "name": "Qwen 4 35B-A3B",
        "layers": 40,
        "expert_count": 256,
        "expert_params": 32000000000,
        "body_params": 3000000000,
        "embed_params": 0,
        "max_context": 262144,
        "kv_kb_per_token": 0.0,
        "has_mtp": false,
        "variants": [
          {
            "id": "q4_k_m",
            "label": "Standard 4-bit",
            "note": "Q4_K_M from ggml-org",
            "dir": "ggml-org-Q4_K_M",
            "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
            "revision": "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
            "expert_bpw": 4.5,
            "body_bpw": 8.7,
            "download_gb": 32.9,
            "quality": 3,
            "files": [{ "path": "...", "bytes": 0, "sha256": "..." }]
          }
        ]
      }
    ]
  }
  ```
  - **Engine:** replace `&'static` reads with an owned `Catalog` loaded once at startup from `LMX_CATALOG` (or `<models_dir>/catalog.json` / user-data path passed by app), falling back to built-in `MODELS` seeds when missing. Keep `Pack` / `PACKS` / `NATIVE_PACK` as built-in defaults.
  - **App:** keep backward-compatible read migration for legacy flat `VariantSpec[]` arrays in `downloads.ts:extras()`.
- **Dependencies:** Wishlist #6 (canonical file entries).
- **Phase:** Phase 1.

---

### 2. Engine Check/Introspection CLI & Clear Load Errors

- **Existing files & symbols:**
  - `engine/src/main.rs`: CLI match block (lines 1149–1461), `error()`, `load()`, `hello()`
  - `engine/src/gguf.rs`: `Gguf::open()`, `Model::open()`, `describe()`
  - `engine/src/runtime.rs`: `models_dir()`, `find_variant()`, `load()`
  - `engine/src/hw/gpu.rs`: `probe()`, `GpuInfo::to_json()`
  - `engine/src/cuda.rs`: `available()`
- **Current behavior:**
  - CLI has `probe`, `inspect`, `meta`, `tensor-stats`, `--version`, `bench`, etc., but **no** `check` or `models` subcommand to validate whether a model ID, variant, or GGUF path can actually load.
  - `error(id, msg)` in `engine/src/main.rs:108-110` returns only `{ type: "error", id, message }` — no machine-readable `code`, `path`, `expected`, or `hint`.
- **Proposed CLI & IPC contract:**
  - CLI subcommands:
    - `lmx-engine check [--model <id> [--variant <v>] | --gguf <path>] [--json]`
      - Validates path existence, GGUF header magic/version, split-shard completeness (`Model::missing`), supported architecture, basic metadata keys, and available backends (`vulkan`, `cuda::available()`).
      - Exits `0` when loadable, non-zero with structured error codes (`MODEL_NOT_FOUND`, `MISSING_SHARD`, `BAD_GGUF`, `UNSUPPORTED_ARCH`, `MANIFEST_MISMATCH`, `INSUFFICIENT_MEMORY`).
    - `lmx-engine list-models [--json]`
      - Lists resolved `models_dir()`, `catalog.json` path (if loaded), and every discovered model/variant on disk with `status`, `primary_file`, `shards_present`, `shards_missing`, and `manifest_valid`.
  - IPC error extension (backward-compatible):
    ```json
    {
      "type": "error",
      "id": "...",
      "code": "MISSING_SHARD",
      "message": "Human-readable summary",
      "path": "/path/to/model",
      "expected": ["model-00002-of-00003.gguf"],
      "hint": "Resume download or import the missing shard."
    }
    ```
- **Dependencies:** None (foundation for #3, #4, #5, #7).
- **Phase:** Phase 0.

---

### 3. Decouple `downloaded` from Hardcoded `catalog::MODELS`

- **Existing files & symbols:**
  - `engine/src/main.rs:198-202`: `handle("hello")` computes `downloaded` exclusively via `catalog::MODELS.iter().filter(|m| runtime::find_model_file(m.id).is_some())`
  - `engine/src/runtime.rs:332-382`: `models_dir()`, `is_weights()`, `find_model_file()`, `find_variant()`
  - `app/src/renderer/downloads.ts:21`: sends `{ type: 'hello' }` when a download reaches `'done'`
- **Current behavior:**
  - Any custom or local model placed under `<models_dir>/<model_id>/` (even with valid GGUF weights and `manifest.json`) is **omitted** from `hello.downloaded` if `<model_id>` is not compiled into `catalog::MODELS`.
  - Conversely, `runtime::load()` (`engine/src/runtime.rs:407`) only resolves `used` variant ID via `catalog::MODELS`, returning `None` for custom variants.
- **Proposed contract:**
  - Add `runtime::scan_downloaded(root: &Path)` returning discovered entries directly from the filesystem (`<root>/<model_id>/<variant_dir>/*.gguf` and `<root>/<model_id>/*.gguf`), using `is_weights()` and skipping non-first split shards (`-of-` without `-00001-of-`).
  - Keep `hello.downloaded: string[]` (union of catalog + discovered IDs) for backward compatibility, and add `hello.discovered: DiscoveredModel[]`:
    ```json
    {
      "model": "my-custom-moe",
      "variant": "q4_k_m",
      "dir": "my-custom-moe/q4_k_m",
      "path": "/models/my-custom-moe/q4_k_m/model-00001-of-00002.gguf",
      "shards": { "present": 2, "missing": 0 },
      "has_manifest": true,
      "source": "catalog | custom | local"
    }
    ```
  - Update `hello()` to also report `models_dir` and `catalog_path`.
- **Dependencies:** Wishlist #2 (shared validation helpers).
- **Phase:** Phase 0.

---

### 4. Local GGUF Import Workflow (Incl. Split Shards)

- **Existing files & symbols:**
  - `engine/src/gguf.rs`: `Model::open()`, `split_pattern()`, `Gguf::open()`
  - `app/src/main/hub.ts`: `quantVariants()`, `probeGguf()`, `headerFile()`, `friendly()` (reusable regex `-\d{5}-of-\d{5}\.gguf$`)
  - `app/src/main/downloads.ts`: `Downloads.register()`, `writeManifest()`, `scan()`
  - `app/src/main/main.ts`: IPC handlers for model folder & downloads
- **Current behavior:**
  - Users can only add custom models from Hugging Face via `hubSearch` / `repoListing` / `quantVariants` (`app/src/main/main.ts:668`).
  - There is no IPC handler, file-picker workflow, or CLI helper to import a local `.gguf` file or split-shard set (`-00001-of-0000N.gguf`) from disk.
- **Proposed workflow & contract:**
  - **Discovery:** user picks any single `.gguf` file or directory. If filename matches `-\d{5}-of-(\d{5})\.gguf$`, automatically expand to all sibling shards `00001..N` using the same rule as `engine/src/gguf.rs:split_pattern()`.
  - **Validation:** run `lmx-engine check --gguf <first_shard> --json` (from Wishlist #2) before registering, catching missing shards, non-GGUF files, or unsupported architectures upfront.
  - **Import mode:** support **link/reference** (zero-copy; stores absolute path in `catalog.json` entry) and **copy** into `<models_dir>/<model_id>/<variant_dir>/`.
  - **Manifest & registration:** compute SHA-256 (or mark `sha256: null, imported: true` when user opts for fast reference import), write canonical `manifest.json` (`source: "local"`), register in `catalog.json`, and emit `{ type: 'hello' }` refresh.
  - **IPC handler:** `import:local-gguf` in `app/src/main/main.ts`.
- **Dependencies:** Wishlist #1 (`catalog.json`), #2 (`check --gguf`), #6 (`manifest.json` format).
- **Phase:** Phase 2.

---

### 5. External Config + `--gguf` / `--model-path` Flag

- **Existing files & symbols:**
  - `engine/src/main.rs`: CLI args (`serve`, `--parent-pid`, `generate`), env vars (`LMX_THREADS`, `LMX_ALLCORES`, `LMX_CTX`, `LMX_CPU`, `LMX_TURBO`, `LMX_NOBATCH`, `LMX_CHUNK`, `LMX_SPEC`, `LMX_MTP`, `LMX_MODELS`)
  - `engine/src/runtime.rs`: `models_dir()`, `load()`
  - `engine/src/cuda.rs`: `available()`
  - `app/src/main/engine.ts`: `EngineProcess` constructor `(exe, env)` and `args = ['serve', '--parent-pid', String(process.pid)]`
- **Current behavior:**
  - Engine behavior is configured via ~20 scattered `LMX_*` environment variables.
  - There is no external config file (`config.json`) loaded by the engine, and no `--gguf <path>` / `--model-path <path>` CLI flag to load an arbitrary GGUF directly (bypassing `models_dir()` lookup).
- **Proposed config & CLI contract:**
  - Precedence (highest wins): **CLI flags > `LMX_*` env vars > external `config.json` > built-in defaults**.
  - CLI flags (accepted by `serve`, `generate`, `check`):
    - `--config <path>` — path to external JSON config (default: `<userData>/config.json` passed by Electron, or platform config dir).
    - `--models-dir <path>` — overrides `LMX_MODELS`.
    - `--catalog <path>` — overrides `LMX_CATALOG`.
    - `--gguf <path>` (alias `--model-path <path>`) — load a specific GGUF (or first shard of split model) directly, bypassing catalog/dir discovery.
  - Config schema (`config.json`, schema v1):
    ```json
    {
      "schema": 1,
      "models_dir": null,
      "catalog_path": null,
      "default_context": 32768,
      "threads": null,
      "prefill_backend": "auto",
      "batching": { "enabled": true, "max_chunk": null },
      "low_vram": { "vram_reserve_gib": null, "ram_reserve_gib": null, "turbo": true }
    }
    ```
  - IPC `load` message adds optional `"path": "<abs gguf path>"` for direct loading from the UI without modifying `models_dir`.
- **Dependencies:** Wishlist #2 (`check`), #3 (bypass catalog lookup).
- **Phase:** Phase 1.

---

### 6. `verify-manifest` Tooling & Canonical `manifest.json` Format

- **Existing files & symbols:**
  - `app/src/main/downloads.ts`: `readManifest()` (lines 235–244), `writeManifest()` (lines 245–250), `isVerified()` (lines 252–256), `repair()` (lines 282–297)
  - `app/src/main/dlworker.ts`: `hashExisting()`, `run()`
- **Current behavior:**
  - `manifest.json` is currently written **only** by the Electron app with shape `{ repo, revision, files: [{ file, bytes, sha256 }] }`.
  - The Rust engine never reads or validates `manifest.json`.
  - There is no CLI tool to generate, inspect, or verify a `manifest.json` outside Electron.
- **Proposed canonical `manifest.json` (schema v1):**
  ```json
  {
    "schema": 1,
    "model": "qwen4-35b-a3b",
    "variant": "q4_k_m",
    "source": "huggingface | local",
    "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
    "revision": "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
    "created_at": "2026-12-25T00:00:00Z",
    "files": [
      { "file": "model-00001-of-00002.gguf", "bytes": 1234567890, "sha256": "..." }
    ]
  }
  ```
  - Keep `repo`, `revision`, and `files[]` at top level so existing `downloads.ts:readManifest()` stays compatible with minimal updates (treat missing `schema` as v0).
  - Add CLI subcommand `lmx-engine verify-manifest <dir|manifest.json> [--fast] [--json]`:
    - `--fast`: checks file existence + exact byte size only.
    - Default: streams SHA-256 verification of every listed file and flags unexpected extra `.gguf` / stale `.part` files.
    - Exits `0` only when all entries match; returns structured `{ ok, missing[], size_mismatch[], hash_mismatch[], extra_files[] }`.
- **Dependencies:** None (foundation for #1, #4, #10).
- **Phase:** Phase 0.

---

### 7. UI Observability (Paths, Expected Files, Hello/Downloaded State, Copyable Error)

- **Existing files & symbols:**
  - `app/src/renderer/downloads.ts`: `downloadPanel()`, `downloadLine()`, `modelsFolder()`, `forModel()`, `variantsOf()`
  - `app/src/main/downloads.ts`: `DlState`, `scan()`
  - `app/src/main/engine.ts`: `getLastHello()`, `getLastError()`
  - `app/src/main/main.ts`: `downloads` handlers, `toUI()`
- **Current behavior:**
  - `downloadPanel()` displays progress bar, speed/ETA, and a single `dl-line` text summary (`downloadLine()`).
  - Users cannot see:
    - the exact resolved `models_dir`, per-variant folder path, or `catalog.json` path;
    - the list of expected files (`FileSpec[]`) with present/missing/`.part`/verified badges;
    - the engine's raw `hello` response (`downloaded`, `discovered`, `models_dir`, `version`, `protocol`);
    - a copy-to-clipboard button on load/download errors.
- **Proposed UI additions:**
  - **Model/Variant details drawer** (collapsible, inside `downloadPanel()` or Settings):
    - Resolved paths (`models_dir`, variant folder with "Open folder" button, `catalog.json`, `manifest.json`).
    - Expected file table: `filename`, expected `bytes`, disk state (`verified` / `partial (.part)` / `missing` / `mismatch`).
  - **Engine state strip** (Settings / Status):
    - Shows `hello.version`, `hello.protocol`, `hello.models_dir`, `hello.downloaded` count, `hello.discovered` list, and live `gpu_status` VRAM + swap hit rate (from Visibility baseline).
  - **Copyable error banner:**
    - Displays `message`, `code`, `path`, and `hint` (from Wishlist #2) with a one-click "Copy error" button and "Open diagnostic bundle" link (Wishlist #8).
- **Dependencies:** Wishlist #1, #2, #3, #6; builds on Visibility baseline.
- **Phase:** Phase 3.

---

### 8. Safe Dev/Debug Hooks (Log Panel, Diagnostic Bundle)

- **Existing files & symbols (already built in Visibility baseline):**
  - `app/src/main/diagnostics.ts`: `LogRing`, `LOG_CAPACITY` (500), `DiagnosticBundle` (`schema: 1`), `buildBundle()`, `toJsonSafe()`, `runtimeVersions()`
  - `app/src/main/engine.ts`: `getLogs()`, `getLastError()`, `getLastHello()`, `buildDiagnosticBundle(extra)`
  - `app/src/main/main.ts`: writes engine logs to `path.join(app.getPath('userData'), 'engine.log')`
- **Gap vs. full wishlist:**
  - The main-process ring buffer and bundle builder already exist, **but** there is no renderer-facing IPC surface to view logs, clear/pause log streaming, redact user paths, or export the `DiagnosticBundle` to disk / clipboard.
- **Proposed contract (IPC + UI, no duplicate ring buffer):**
  - IPC handlers in `app/src/main/main.ts`:
    - `diag:logs` → returns `engine.getLogs()`
    - `diag:bundle` → calls `engine.buildDiagnosticBundle(extra)` where `extra` contains `{ modelsDir, catalogPath, configPath, downloadStates, gpuStatus, cudaAvailable, prefillBackend, batching }`
    - `diag:export` → opens save dialog and writes pretty-printed JSON bundle (with optional path-redaction toggle replacing `$HOME` / username with `~`)
  - UI **Diagnostics / Log Panel** (gated behind Settings → Advanced / Developer):
    - Filterable by `source` (`stderr` | `stdout` | `status` | `engine`).
    - Buttons: **Copy logs**, **Export Diagnostic Bundle (.json)**, **Re-send `hello`**, **Run `check`**.
    - Safety: read-only by default; **never** includes API keys, vault contents, chat prompts, or model weights.
- **Dependencies:** Visibility baseline (`app/src/main/diagnostics.ts`, `engine.ts`), Wishlist #7.
- **Phase:** Phase 3.

---

### 9. Low-VRAM Tuning Controls & Built-in Benchmark

- **Existing files & symbols:**
  - `engine/src/tuner.rs`: `Budget`, `Plan`, `VRAM_RUNTIME_GIB`, `RAM_RESERVED_GIB`, `GPU_DENSE_EFF`, `GPU_EXPERT_EFF`, `CPU_EXPERT_EFF`, `CPU_ONLY_EFF`, `SSD_GBS`, `MAX_DISK_SHARE`, `context_max()`, `recommend()`, `simulate()`
  - `engine/src/main.rs`: `handle("bench")` (line 220), CLI `bench` (line 1262), `bench-experts` (line 1430)
  - `engine/src/gmodel.rs`: `prefill_chunk()`, `maintain_n()`
  - `engine/src/cuda.rs`: `available()`, `prefill_gemm()`
  - `engine/src/hw/gpu.rs`: `bench()`, `GpuBench`, `GpuStatus`
- **Current behavior:**
  - `tuner::Budget` constants (`VRAM_RUNTIME_GIB = 0.75`, `RAM_RESERVED_GIB = 7.75`) are hardcoded.
  - `bench` measures raw hardware bandwidth (`hw::gpu::bench`), not end-to-end model prefill/decode across different chunk/reserve/backend settings.
  - Low-VRAM users cannot tune reserve headroom, prefill chunk size, or toggle CUDA vs. Vulkan prefill from the UI or `config.json`.
- **Proposed controls & benchmark contract:**
  - **Tunable parameters** (persisted in `config.json`, passed via `load` IPC / CLI):
    - `vram_reserve_gib` (overrides `VRAM_RUNTIME_GIB`)
    - `ram_reserve_gib` (overrides `RAM_RESERVED_GIB`)
    - `prefill_chunk` (overrides `LMX_CHUNK`; ties directly into **Batching**)
    - `batching_enabled` (overrides `LMX_NOBATCH`)
    - `prefill_backend` (`auto | vulkan | cuda | cpu`; ties directly into **CudaPrefill**)
    - `turbo` (boolean; already supported by `turbo_of()` in `engine/src/main.rs:145`)
  - **Built-in end-to-end benchmark** (`lmx-engine bench-model --model <id>|--gguf <path> [--matrix] [--json]`):
    - Runs short deterministic prefill + decode passes and outputs `{ backend, prefill_chunk, batched, prefill_tok_s, decode_tok_s, vram_peak_mb, swap_hits, swap_misses, swaps }`.
    - Stores last result per model/hardware fingerprint so `tuner::recommend()` can calibrate instead of relying solely on theoretical efficiency constants.
- **Dependencies:** Wishlist #2, #5; **Batching** and **CudaPrefill** seams.
- **Phase:** Phase 4.

---

### 10. Robust Download/Resume + Local Reconciliation

- **Existing files & symbols:**
  - `app/src/main/downloads.ts`: `scan()`, `start()`, `repair()`, `readManifest()`, `writeManifest()`, `isVerified()`, `fetchFile()`
  - `app/src/main/dlworker.ts`: `hashExisting()`, `stream()`, `run()`
- **Current behavior:**
  - `dlworker.ts` already supports HTTP `Range` resume and streaming SHA-256 verification of `.part` prefixes.
  - Weak spots:
    1. Transient network drops abort immediately with no automatic retry/backoff.
    2. If a user copies complete files manually into a variant directory (or deletes a file externally), `scan()` does not reconcile local files against `manifest.json` / `FileSpec[]` unless `repair()` is triggered explicitly.
    3. `dlworker.ts` deletes the entire `.part` file on server range reset or final SHA-256 mismatch without offering a "verify existing files" pass or preserving diagnostic metadata in the error message.
- **Proposed improvements:**
  - **Bounded retry with exponential backoff** in `dlworker.ts:stream()` for retryable network errors / HTTP `429`/`502`/`503`/`504` (respecting `Retry-After` and user abort).
  - **Local reconciliation pass** (`Downloads.reconcile(model, variant)`):
    - Compares on-disk directory against `FileSpec[]` and `manifest.json`.
    - Marks already-complete valid files as verified without re-downloading.
    - Detects orphaned `.part` / stale files and reports them in `DlState` (surfaced by Wishlist #7).
    - Uses `verify-manifest` (Wishlist #6) for parity with CLI verification.
  - **Disk-space preflight** before starting large downloads (`statfs` check before writing `.part`).
  - **Structured failure metadata** propagated back from `dlworker.ts` (HTTP status, bytes received, expected bytes, `.part` path) so Wishlist #7 & #8 show actionable copyable errors.
- **Dependencies:** Wishlist #6 (`manifest.json` + `verify-manifest`), #3 (unified discovery).
- **Phase:** Phase 2.

---

## Phased Implementation Order

| Phase | Items | Primary Files Touched (Future Work) | Exit Criteria |
|-------|-------|-------------------------------------|---------------|
| **Phase 0: Foundations** | #6, #2, #3 | `engine/src/main.rs`, `engine/src/runtime.rs`, `engine/src/gguf.rs`, `app/src/main/downloads.ts` | `lmx-engine verify-manifest`, `lmx-engine check`, and `lmx-engine list-models` work on real & split GGUFs. `hello.downloaded` / `hello.discovered` find non-catalog models. Structured error JSON emitted on load failure. |
| **Phase 1: Unified Registry & Direct Paths** | #1, #5 | `engine/src/catalog.rs`, `engine/src/tuner.rs`, `engine/src/main.rs`, `app/src/main/downloads.ts`, `app/src/main/engine.ts` | Single v1 `catalog.json` read by both Rust and TS (with migration for legacy `VariantSpec[]`). `--config` and `--gguf` / `--model-path` work in `serve`, `generate`, and `check`. |
| **Phase 2: Local Workflows & Reconciliation** | #4, #10 | `app/src/main/hub.ts`, `app/src/main/downloads.ts`, `app/src/main/dlworker.ts`, `app/src/main/main.ts` | Users can import local single or split-shard `.gguf` files (copy or reference). Download worker retries transient errors and reconciles pre-existing local files cleanly. |
| **Phase 3: UI Observability & Debug Hooks** | #7, #8 | `app/src/main/main.ts`, `app/src/renderer/downloads.ts`, `app/src/renderer/app.ts` | UI displays paths, expected-file status table, `hello`/`downloaded` state, copyable structured errors, log viewer, and Diagnostic Bundle export (reusing `app/src/main/diagnostics.ts`). |
| **Phase 4: Performance & Low-VRAM Controls** | #9 | `engine/src/tuner.rs`, `engine/src/main.rs`, `engine/src/gmodel.rs`, `engine/src/cuda.rs` | Reserve/chunk/batching/prefill-backend controls configurable via `config.json` & UI. Built-in `bench-model` reports prefill/decode tok/s, peak VRAM, and swap counters. |

---

## Cross-Cutting Risks & Non-Goals

- **Backward compatibility:**
  - `hello.downloaded: string[]` must remain a string array even after `hello.discovered` is added.
  - Legacy `catalog.json` (`VariantSpec[]`) and legacy `manifest.json` (without `schema: 1`) must continue to load cleanly with migration-on-read.
  - IPC `error` messages must always keep `type`, `id`, and `message`.
- **Single source of truth for diagnostics:**
  - Never add a second log ring buffer or competing bundle format alongside `app/src/main/diagnostics.ts` (`DiagnosticBundle` schema v1).
- **Security & privacy:**
  - Path arguments from IPC (`prefer`, `variant`, `--gguf`, `import:local-gguf`) must be validated against traversal where directory-scoped, mirroring `engine/src/runtime.rs:362`.
  - Exported diagnostic bundles must never include vault secrets, API keys, or prompt/chat contents.
- **CUDA optionality:**
  - `engine/Cargo.toml` feature `cuda` stays **off by default** and pinned to `cuda-12090` while `sm_61` (Pascal) is supported; all CLI/IPC/UI features must work identically on stub builds.
- **Non-goals for this roadmap:**
  - Rewriting the Electron UI framework or changing the length-prefixed JSON IPC framing in `engine/src/ipc.rs`.
  - Adding multi-node/distributed inference or non-GGUF weight formats.
