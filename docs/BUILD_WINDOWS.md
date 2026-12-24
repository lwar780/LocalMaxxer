# Building LocalMaxxer on Windows (CUDA-enabled engine)

Official recipe for building `lmx-engine.exe` with the optional cuBLAS prefill path on a
GTX 1050 Ti (Pascal, sm_61, 4 GiB VRAM). Grounded in the field report from the Windows
build machine. The CPU/Vulkan-only build is covered in the README; this page covers the
`--features cuda` build and its toolchain pitfalls.

## 0. Prerequisites

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 x64 |
| NVIDIA driver | 527 or newer (tested: 582.66) |
| Visual Studio | 2022 Build Tools with the C++ workload (MSVC linker, Windows SDK). Already installed on the reference machine. |
| Rust | rustup with the stable channel |
| CUDA toolkit | 12.9 (see section 2) |
| Vulkan SDK | Provides `glslangValidator.exe` (see section 3) |
| Model | `qwen4` GGUF (iq3xs variant) in your models directory |

## 1. Use the MSVC Rust target (required for CUDA builds)

The default rustup host on the reference machine is the GNU toolchain:

```
stable-x86_64-pc-windows-gnu
```

Do not build the CUDA feature with it. The GNU toolchain invokes `dlltool.exe` while
linking, and that step fails for this build.

**Pitfall: `dlltool.exe` fails under `*-windows-gnu`.** The error appears at link time, not
at compile time. The build reaches the link step of `lmx-engine` and stops with a
`dlltool` failure. Do not work around it by editing PATH, copying `dlltool.exe`, or changing
the linker. Switch to the MSVC target instead.

Add the MSVC target once:

```powershell
rustup target add x86_64-pc-windows-msvc
```

## 2. Build the CUDA-enabled engine

Run from the repository root:

```powershell
cd engine
cargo build --release --features cuda --target x86_64-pc-windows-msvc
```

The output is written to a target-specific directory, not `target\release`:

```
engine\target\x86_64-pc-windows-msvc\release\lmx-engine.exe
```

Use that path in section 5.

### 2a. CUDA version pin: sm_61 needs CUDA 12.9

The `cuda` feature is pinned in `engine/Cargo.toml`:

```toml
cudarc = { version = "=0.19.10", optional = true, default-features = false,
           features = ["std", "driver", "cublas", "dynamic-loading", "cuda-12090"] }
```

- `cuda-12090` binds to the CUDA 12.9 API.
- The GTX 1050 Ti is Pascal (sm_61). CUDA 13.x dropped sm_61, so a CUDA 13 toolkit cannot
  serve this GPU.
- Do not bump `cudarc` or the `cuda-12090` feature while sm_61 is supported.
- `dynamic-loading` means `libcuda` and `libcublas` are loaded at runtime. The build does not
  need the CUDA toolkit on the path to compile, but the runtime needs a driver that provides
  those libraries.

Without `--features cuda`, every prefill route reports `fallback`, whatever `LMX_CUDA` is set to.

## 3. Point the build at glslang (`LMX_GLSLANG`)

The engine compiles its Vulkan shaders at build time with glslang. Set `LMX_GLSLANG` to the
full path of the executable before building. Example for a local glslang extraction:

```powershell
$env:LMX_GLSLANG = "C:\Users\<you>\AppData\Local\Temp\glslang-ex\bin\glslang.exe"
```

Use the `glslangValidator.exe` from the Vulkan SDK if you do not have a standalone glslang:

```powershell
$env:LMX_GLSLANG = "C:\VulkanSDK\<version>\Bin\glslangValidator.exe"
```

Set the variable in the same PowerShell session as the `cargo build` command. If it is unset or
points to a missing file, the build fails with a message asking for `LMX_GLSLANG`.

## 4. Full build sequence

```powershell
$env:LMX_GLSLANG = "C:\Users\<you>\AppData\Local\Temp\glslang-ex\bin\glslang.exe"
cd engine
cargo build --release --features cuda --target x86_64-pc-windows-msvc
cd ..\app
npm ci
npm run build
```

Check the engine before deploying it:

```powershell
engine\target\x86_64-pc-windows-msvc\release\lmx-engine.exe simulate 6.8 16 272 45 13
```

At startup the engine logs `prefill route=cuda` when the CUDA path is ready, or
`prefill route=fallback` with the reason. See `docs/SETUP.md` section 5 for the full log
reference.

## 5. Deploy the engine to `resources/engine`

The packaged app loads the engine from `resources\engine\lmx-engine.exe`. Replace it with the
new build and keep the previous binary as `lmx-engine.exe.bak`, so you can roll back.

```powershell
$app    = "<path to the installed LocalMaxxer>"   # folder that contains LocalMaxxer.exe
$dst    = Join-Path $app "resources\engine"
$new    = "engine\target\x86_64-pc-windows-msvc\release\lmx-engine.exe"
$target = Join-Path $dst "lmx-engine.exe"

if (Test-Path $target) {
  Copy-Item $target (Join-Path $dst "lmx-engine.exe.bak") -Force   # backup of the current engine
}
Copy-Item $new $target -Force
```

Rollback, if the new engine misbehaves:

```powershell
Copy-Item (Join-Path $dst "lmx-engine.exe.bak") $target -Force
```

Close LocalMaxxer before copying. Windows locks a running `lmx-engine.exe`, and the copy fails
while the engine is loaded.

## 6. Verification checklist

- [ ] `rustup target add x86_64-pc-windows-msvc` completed.
- [ ] Build used `--target x86_64-pc-windows-msvc`, not the gnu host, and linked without a `dlltool` error.
- [ ] CUDA toolkit is 12.9. Nothing in the build bumps `cuda-12090`.
- [ ] `LMX_GLSLANG` points to an existing glslang executable.
- [ ] Startup log shows `prefill route=cuda` (or `fallback` with a known reason).
- [ ] Previous engine saved as `lmx-engine.exe.bak` before the copy.

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `dlltool.exe` error at link time | Built with the gnu host toolchain | Use `--target x86_64-pc-windows-msvc` (section 1) |
| Every prefill route is `fallback` | Built without `--features cuda` | Rebuild with the feature flag (section 2) |
| Build asks for `LMX_GLSLANG` | Variable unset or path wrong | Set it to an existing glslang executable (section 3) |
| CUDA errors on sm_61 after a toolkit upgrade | CUDA 13 toolkit in use | Install CUDA 12.9; keep `cuda-12090` pinned |
| `Copy-Item` access denied on deploy | Engine still running | Quit LocalMaxxer, then copy again |

## References

- `docs/SETUP.md` sections 2 and 7: GTX 1050 Ti build and Pascal/4 GiB notes.
- `engine/Cargo.toml`: `cuda` feature and `cudarc` pin.
- `scripts/package-windows.ps1`: packaging script that builds the engine and stages `resources\engine`.
