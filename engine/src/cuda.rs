//! CUDA prefill path: dense f32 GEMM on cuBLAS, behind the Cargo feature `cuda`.
//!
//! # Build
//! - Off by default. Enable with `cargo build --features cuda`.
//! - With the feature off this module is a stub: [`available`] returns `false` and
//!   every entry point returns [`CudaError::Unavailable`]. No cudarc code is compiled.
//! - The feature uses cudarc with `dynamic-loading`, so libcuda and libcublas are
//!   opened at runtime and building needs no CUDA toolkit. A host with no NVIDIA
//!   driver just reports `available() == false`.
//! - Windows: `prepare_dlls` runs before the first load. It adds the CUDA 12.x bin folder
//!   to the DLL search path and logs every DLL it probed (scope `cuda_dlls`). A 13.x-only
//!   install is reported as a warning, because this build loads `cublas64_12.dll` only.
//!
//! # Target
//! - GPU: sm_61 (Pascal: GTX 1060/1070/1080, Titan X Pascal, Quadro P-series).
//!   [`available`] accepts any device with compute capability >= [`MIN_COMPUTE_CAPABILITY`]
//!   (6.1), since only SGEMM is used.
//! - Toolkit: CUDA 12.9 (`cuda-12090` cudarc bindings). CUDA 13.0 removed offline
//!   compilation and library support for Maxwell, Pascal and Volta (sm_61 included),
//!   so the cuBLAS build must stay on the 12.x line while sm_61 is a supported target.
//!   Do not move this feature to a 13.x bindings version unless sm_61 is dropped.
//!
//! # Semantics
//! [`prefill_gemm`] computes, row-major and without transposition:
//!
//! ```text
//! C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]
//! ```
//!
//! Slices are dense and contiguous: `a.len() == m*k`, `b.len() == k*n`, `c.len() == m*n`.
//! When `beta == 0` the old contents of `c` are not read.
//!
//! # Cost model
//! Each call copies A and B host-to-device and C back device-to-host (C is also copied
//! up when `beta != 0`). This is a correct baseline, not a fast path. A device-resident
//! weight cache and device-resident activations are needed before it can beat the
//! Vulkan path.
//!
//! # Integration
//! `runtime.rs` is the only caller. At model load it runs a 3x5x4 probe through
//! [`prefill_gemm`] against a CPU reference (`cuda_probe`), and `prefill_gemm_first` routes
//! dense GEMMs here with the Vulkan path as fallback. No dense GEMM is routed yet: the
//! prefill matmuls live in `gmodel.rs`/`gpu.rs` on device buffers. `main.rs` declares `mod cuda;`.
#![allow(dead_code)] // PrefillGemm::ordinal and TOOLKIT_TARGET have no callers yet

use std::fmt;
use std::path::{Path, PathBuf};

#[cfg(feature = "cuda")]
use std::sync::{Arc, LazyLock, Mutex};

#[cfg(feature = "cuda")]
use cudarc::cublas::safe::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "cuda")]
use cudarc::cublas::sys::cublasOperation_t;
#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaContext, CudaStream};

/// CUDA toolkit line the cuBLAS build targets. See the module docs for why it is not 13.x.
pub const TOOLKIT_TARGET: &str = "12.9";

/// Lowest (major, minor) compute capability accepted by [`available`] and [`PrefillGemm::new`].
pub const MIN_COMPUTE_CAPABILITY: (i32, i32) = (6, 1);

#[cfg(feature = "cuda")]
const NO_GPU: &str = "no usable NVIDIA GPU (need sm_61 or newer, CUDA 12.x driver and cuBLAS)";
#[cfg(not(feature = "cuda"))]
const NO_GPU: &str = "built without the `cuda` feature";

/// Errors from the CUDA prefill path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// No usable device or library, or the feature is not compiled in.
    Unavailable(String),
    /// Caller passed shapes or slice lengths that do not match.
    InvalidArgument(String),
    /// A driver or cuBLAS call failed after the device was accepted.
    Driver(String),
}

pub type CudaResult<T> = Result<T, CudaError>;

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(why) => write!(f, "CUDA unavailable: {why}"),
            Self::InvalidArgument(why) => write!(f, "invalid argument: {why}"),
            Self::Driver(why) => write!(f, "CUDA error: {why}"),
        }
    }
}

impl std::error::Error for CudaError {}

/// True when a usable CUDA device (compute capability >= 6.1) and cuBLAS are present.
/// Always false when built without the `cuda` feature.
#[cfg(feature = "cuda")]
pub fn available() -> bool {
    shared().is_ok()
}

/// Always false when built without the `cuda` feature.
#[cfg(not(feature = "cuda"))]
pub fn available() -> bool {
    false
}

/// Row-major f32 GEMM with a process-wide handle on device 0.
///
/// Computes `C = alpha * A * B + beta * C` for `A: m x k`, `B: k x n`, `C: m x n`.
/// Returns [`CudaError::InvalidArgument`] on shape mismatch, and
/// [`CudaError::Unavailable`] when no usable device exists.
#[allow(clippy::too_many_arguments)]
pub fn prefill_gemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) -> CudaResult<()> {
    check_dims(m, n, k, a.len(), b.len(), c.len())?;
    #[cfg(feature = "cuda")]
    {
        let gemm = shared()?
            .lock()
            .map_err(|_| CudaError::Driver("cuBLAS handle mutex poisoned".to_string()))?;
        gemm.sgemm(m, n, k, alpha, a, b, beta, c)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (alpha, beta);
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }
}

/// Dense f32 weight resident on the CUDA device, stored transposed (`cols x rows`, row-major)
/// so it is the `B` operand of `Y = X · Wᵀ`. Created once per weight and reused by every GEMM.
#[cfg(feature = "cuda")]
pub struct DeviceWeight {
    rows: usize,
    cols: usize,
    buf: cudarc::driver::safe::CudaSlice<f32>,
}

/// Stub: cannot be constructed, because [`PrefillGemm::upload_weight_t`] always fails.
#[cfg(not(feature = "cuda"))]
pub struct DeviceWeight {
    _private: (),
}

impl DeviceWeight {
    /// Output rows (`W` rows, i.e. GEMM `n`) and input columns (GEMM `k`).
    #[cfg(feature = "cuda")]
    pub fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Stub: never called with a real weight.
    #[cfg(not(feature = "cuda"))]
    pub fn dims(&self) -> (usize, usize) {
        (0, 0)
    }
}

/// Uploads a transposed dense weight (`cols x rows`, row-major) to device 0 via the shared handle.
pub fn upload_weight_t(rows: usize, cols: usize, wt: &[f32]) -> CudaResult<DeviceWeight> {
    #[cfg(feature = "cuda")]
    {
        shared()?
            .lock()
            .map_err(|_| CudaError::Driver("cuBLAS handle mutex poisoned".to_string()))?
            .upload_weight_t(rows, cols, wt)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, cols, wt);
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }
}

/// `C = alpha * A * Wᵀ + beta * C` with a device-resident `Wᵀ`. See [`PrefillGemm::sgemm_wt`].
#[allow(clippy::too_many_arguments)]
pub fn prefill_gemm_wt(m: usize, alpha: f32, a: &[f32], w: &DeviceWeight, beta: f32, c: &mut [f32]) -> CudaResult<()> {
    #[cfg(feature = "cuda")]
    {
        let gemm = shared()?
            .lock()
            .map_err(|_| CudaError::Driver("cuBLAS handle mutex poisoned".to_string()))?;
        gemm.sgemm_wt(m, alpha, a, w, beta, c)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (m, alpha, a, w, beta, c);
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }
}

/// A CUDA device with its own stream and cuBLAS handle. Use one per device; the
/// free [`prefill_gemm`] function manages a shared instance for device 0.
#[cfg(feature = "cuda")]
pub struct PrefillGemm {
    ordinal: usize,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
}

/// Stub: cannot be constructed, because [`PrefillGemm::new`] always fails.
#[cfg(not(feature = "cuda"))]
pub struct PrefillGemm {
    _private: (),
}

#[cfg(feature = "cuda")]
impl PrefillGemm {
    /// Opens device `ordinal`, checks it is at least sm_61, and creates a cuBLAS handle.
    pub fn new(ordinal: usize) -> CudaResult<Self> {
        // DLL discovery comes first: it sets the loader search path that cudarc's dlopen uses.
        let dlls = prepare_dlls();
        // Missing libcuda/libcublas may surface as a panic inside cudarc's dynamic loader
        // rather than an Err. Catch it so a GPU-less host degrades to "unavailable".
        std::panic::catch_unwind(|| Self::init(ordinal)).unwrap_or_else(|_| {
            Err(CudaError::Unavailable(format!(
                "CUDA driver or cuBLAS library could not be loaded. {}",
                dlls.hint
            )))
        })
    }

    fn init(ordinal: usize) -> CudaResult<Self> {
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| CudaError::Unavailable(format!("device {ordinal}: {e:?}")))?;
        let (major, minor) = ctx.compute_capability().map_err(drv)?;
        let (min_major, min_minor) = MIN_COMPUTE_CAPABILITY;
        if (major, minor) < MIN_COMPUTE_CAPABILITY {
            return Err(CudaError::Unavailable(format!(
                "device {ordinal} is sm_{major}{minor}; need sm_{min_major}{min_minor} or newer"
            )));
        }
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(drv)?;
        Ok(Self { ordinal, stream, blas })
    }

    /// Device ordinal this instance was created for.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Row-major `C = alpha * A * B + beta * C`. See [`prefill_gemm`] for the layout.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) -> CudaResult<()> {
        check_dims(m, n, k, a.len(), b.len(), c.len())?;
        let s = &self.stream;
        let a_dev = s.clone_htod(a).map_err(drv)?;
        let b_dev = s.clone_htod(b).map_err(drv)?;
        // With beta == 0 cuBLAS never reads C, so skip the upload.
        let mut c_dev = if beta == 0.0 {
            s.alloc_zeros::<f32>(m * n).map_err(drv)?
        } else {
            s.clone_htod(&*c).map_err(drv)?
        };

        // cuBLAS is column-major. A row-major buffer read as column-major is its
        // transpose, so row-major C = A*B is column-major Cᵀ = Bᵀ*Aᵀ. Pass B first,
        // A second, and swap m and n. Leading dimensions are the row-major row lengths.
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: n as i32,
            ldb: k as i32,
            beta,
            ldc: n as i32,
        };
        // SAFETY: a_dev, b_dev and c_dev are live allocations on `self.stream`, the
        // stream this handle was bound to in `init`. The result is read back with
        // clone_dtoh on that same stream below, so the GEMM is ordered before the copy.
        let gemm = unsafe { self.blas.gemm(cfg, &b_dev, &a_dev, &mut c_dev) };
        gemm.map_err(drv)?;

        let out = s.clone_dtoh(&c_dev).map_err(drv)?;
        c.copy_from_slice(&out);
        Ok(())
    }

    /// Copies a transposed dense weight (`cols x rows`, row-major, i.e. Wᵀ) to device memory.
    /// The host slice is not kept; the caller may drop it once this returns.
    pub fn upload_weight_t(&self, rows: usize, cols: usize, wt: &[f32]) -> CudaResult<DeviceWeight> {
        if rows == 0 || cols == 0 || wt.len() != rows * cols {
            return Err(CudaError::InvalidArgument(format!(
                "weight {rows}x{cols} does not match {} elements",
                wt.len()
            )));
        }
        let buf = self.stream.clone_htod(wt).map_err(drv)?;
        Ok(DeviceWeight { rows, cols, buf })
    }

    /// Row-major `C = alpha * A * Wᵀ + beta * C` where Wᵀ (`cols x rows`) is already on the
    /// device. `A: m x cols`, `C: m x rows`. Only A and C cross the bus on each call.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_wt(
        &self,
        m: usize,
        alpha: f32,
        a: &[f32],
        w: &DeviceWeight,
        beta: f32,
        c: &mut [f32],
    ) -> CudaResult<()> {
        let (n, k) = (w.rows, w.cols);
        check_dims(m, n, k, a.len(), k * n, c.len())?;
        let s = &self.stream;
        let a_dev = s.clone_htod(a).map_err(drv)?;
        let mut c_dev = if beta == 0.0 {
            s.alloc_zeros::<f32>(m * n).map_err(drv)?
        } else {
            s.clone_htod(&*c).map_err(drv)?
        };
        // Same row-major to column-major mapping as `sgemm`: B operand first, m and n swapped.
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: n as i32,
            ldb: k as i32,
            beta,
            ldc: n as i32,
        };
        // SAFETY: w.buf was allocated on `self.stream` by `upload_weight_t` on this same
        // handle (`shared()` is the only constructor path used), and a_dev/c_dev live on it too.
        let gemm = unsafe { self.blas.gemm(cfg, &w.buf, &a_dev, &mut c_dev) };
        gemm.map_err(drv)?;
        let out = s.clone_dtoh(&c_dev).map_err(drv)?;
        c.copy_from_slice(&out);
        Ok(())
    }
}

#[cfg(not(feature = "cuda"))]
impl PrefillGemm {
    pub fn new(_ordinal: usize) -> CudaResult<Self> {
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }

    pub fn ordinal(&self) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        _alpha: f32,
        a: &[f32],
        b: &[f32],
        _beta: f32,
        c: &mut [f32],
    ) -> CudaResult<()> {
        check_dims(m, n, k, a.len(), b.len(), c.len())?;
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }

    /// Stub: always fails, so no [`DeviceWeight`] is ever created without the feature.
    pub fn upload_weight_t(&self, _rows: usize, _cols: usize, _wt: &[f32]) -> CudaResult<DeviceWeight> {
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }

    /// Stub: always fails.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_wt(&self, _m: usize, _alpha: f32, _a: &[f32], _w: &DeviceWeight, _beta: f32, _c: &mut [f32]) -> CudaResult<()> {
        Err(CudaError::Unavailable(NO_GPU.to_string()))
    }
}

/// Process-wide device-0 handle. The Mutex serializes calls, since one cuBLAS handle
/// must not be used from two threads at once. Init failure is cached, so later calls
/// fail fast instead of retrying the driver.
#[cfg(feature = "cuda")]
fn shared() -> CudaResult<&'static Mutex<PrefillGemm>> {
    static SHARED: LazyLock<Result<Mutex<PrefillGemm>, CudaError>> =
        LazyLock::new(|| PrefillGemm::new(0).map(Mutex::new));
    match &*SHARED {
        Ok(handle) => Ok(handle),
        Err(e) => Err(e.clone()),
    }
}

#[cfg(feature = "cuda")]
fn drv<E: fmt::Debug>(e: E) -> CudaError {
    CudaError::Driver(format!("{e:?}"))
}

/// Shape and length checks shared by every entry point, in both builds.
fn check_dims(m: usize, n: usize, k: usize, a_len: usize, b_len: usize, c_len: usize) -> CudaResult<()> {
    if m == 0 || n == 0 || k == 0 {
        return Err(CudaError::InvalidArgument("m, n and k must be non-zero".to_string()));
    }
    if [m, n, k].iter().any(|&d| d > i32::MAX as usize) {
        return Err(CudaError::InvalidArgument(
            "m, n and k must fit in i32 (cuBLAS limit)".to_string(),
        ));
    }
    let expected = [
        ("a", a_len, m.checked_mul(k)),
        ("b", b_len, k.checked_mul(n)),
        ("c", c_len, m.checked_mul(n)),
    ];
    for (name, got, want) in expected {
        match want {
            Some(w) if w == got => {}
            Some(w) => {
                return Err(CudaError::InvalidArgument(format!(
                    "{name} has {got} elements, expected {w}"
                )))
            }
            None => {
                return Err(CudaError::InvalidArgument(
                    "matrix size overflows usize".to_string(),
                ))
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Windows DLL discovery
// ---------------------------------------------------------------------------
//
// cudarc's `cuda-12090` build opens `cublas64_12.dll` by bare name through libloading,
// which uses the standard Windows search order. A host with only CUDA 13.x has
// `cublas64_13.dll`, which this build never asks for, so CUDA used to fail silently.
// Discovery finds the 12.x DLLs on disk, adds their folder to the process DLL search
// path (`SetDllDirectoryW`, which affects the whole process), and logs every path it
// probed under the `cuda_dlls` diaglog scope. It runs once, before the first cuBLAS load.

/// Diaglog scope for every DLL discovery line.
const DLL_SCOPE: &str = "cuda_dlls";

/// Default NVIDIA toolkit root. Each install is a `vMAJOR.MINOR` folder with a `bin` inside.
const TOOLKIT_ROOT: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA";

/// A cuBLAS DLL this crate may load, tagged with its CUDA major line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DllSpec {
    pub major: u32,
    pub name: &'static str,
}

/// cuBLAS DLLs to probe in each folder, 12.x first. `cublas64_*` is the entry point and
/// `cublasLt64_*` is its dependency.
const CUBLAS_DLLS: [DllSpec; 4] = [
    DllSpec { major: 12, name: "cublas64_12.dll" },
    DllSpec { major: 12, name: "cublasLt64_12.dll" },
    DllSpec { major: 13, name: "cublas64_13.dll" },
    DllSpec { major: 13, name: "cublasLt64_13.dll" },
];

/// Driver DLL. It lives in System32 and is probed for the log only.
const DRIVER_DLL: &str = "nvcuda.dll";

/// One folder on the DLL search list, with the reason it is there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchDir {
    pub label: String,
    pub path: PathBuf,
}

/// Host facts the planner reads. Plain data, so tests can build it without touching the machine.
#[derive(Debug, Clone, Default)]
pub struct SearchInputs {
    /// Folder of the running executable.
    pub exe_dir: Option<PathBuf>,
    /// Process environment as `(key, value)` pairs. Lookups ignore ASCII case.
    pub env: Vec<(String, String)>,
    /// Root of the NVIDIA toolkit installs.
    pub toolkit_root: Option<PathBuf>,
    /// `%LOCALAPPDATA%`, where per-user Python installs keep torch and nvidia-cublas wheels.
    pub local_app_data: Option<PathBuf>,
}

impl SearchInputs {
    /// Facts from the running process.
    pub fn from_host() -> Self {
        Self {
            exe_dir: std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)),
            env: std::env::vars_os()
                .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
                .collect(),
            toolkit_root: Some(PathBuf::from(TOOLKIT_ROOT)),
            local_app_data: std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
        }
    }

    /// Non-empty environment value, matched without regard to ASCII case.
    fn var(&self, key: &str) -> Option<&str> {
        self.env
            .iter()
            .find(|(k, v)| k.eq_ignore_ascii_case(key) && !v.is_empty())
            .map(|(_, v)| v.as_str())
    }
}

/// Ordered DLL search folders: the exe folder, `CUDA_PATH*` installs, toolkit installs
/// (newest first), then `TORCH_LIB_DIR`, `LLAMA_CPP_DIR`, and per-user Python torch and
/// nvidia-cublas folders. A folder listed twice keeps its first label.
pub fn plan_search_dirs(inp: &SearchInputs) -> Vec<SearchDir> {
    let mut dirs = Vec::new();
    if let Some(exe) = &inp.exe_dir {
        dirs.push(SearchDir { label: "exe".into(), path: exe.clone() });
    }

    let mut cuda_env: Vec<&(String, String)> = inp
        .env
        .iter()
        .filter(|(k, v)| k.to_ascii_uppercase().starts_with("CUDA_PATH") && !v.is_empty())
        .collect();
    cuda_env.sort_by(|a, b| a.0.cmp(&b.0));
    for (key, value) in cuda_env {
        dirs.push(SearchDir { label: key.clone(), path: Path::new(value).join("bin") });
    }

    if let Some(root) = &inp.toolkit_root {
        for (name, install) in toolkit_installs(root) {
            dirs.push(SearchDir { label: format!("toolkit {name}"), path: install.join("bin") });
        }
    }

    if let Some(torch) = inp.var("TORCH_LIB_DIR") {
        dirs.push(SearchDir { label: "TORCH_LIB_DIR".into(), path: PathBuf::from(torch) });
    }
    if let Some(llama) = inp.var("LLAMA_CPP_DIR") {
        dirs.push(SearchDir { label: "LLAMA_CPP_DIR".into(), path: PathBuf::from(llama) });
    }
    if let Some(local) = &inp.local_app_data {
        for py in python_installs(&local.join("Programs").join("Python")) {
            let site = py.join("Lib").join("site-packages");
            dirs.push(SearchDir { label: "torch".into(), path: site.join("torch").join("lib") });
            dirs.push(SearchDir {
                label: "nvidia-cublas".into(),
                path: site.join("nvidia").join("cublas").join("bin"),
            });
        }
    }

    dedupe(dirs)
}

/// Drops repeated folders (case-insensitive path match), keeping the first label.
fn dedupe(dirs: Vec<SearchDir>) -> Vec<SearchDir> {
    let mut seen = std::collections::HashSet::new();
    dirs.into_iter()
        .filter(|d| seen.insert(d.path.to_string_lossy().to_ascii_lowercase()))
        .collect()
}

/// Installs under the toolkit root, named `vMAJOR.MINOR`, newest first.
fn toolkit_installs(root: &Path) -> Vec<(String, PathBuf)> {
    versioned_children(root, "v")
}

/// Python installs under `Programs\Python`, named `PythonNNN`, newest first.
fn python_installs(root: &Path) -> Vec<PathBuf> {
    versioned_children(root, "Python").into_iter().map(|(_, p)| p).collect()
}

/// Subfolders named `<prefix><dotted numbers>`, newest first. An unreadable root gives an empty list.
fn versioned_children(root: &Path, prefix: &str) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found: Vec<(Vec<u32>, String, PathBuf)> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let key = numeric_key(name.strip_prefix(prefix)?)?;
            Some((key, name, e.path()))
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, name, path)| (name, path)).collect()
}

/// `"12.9"` gives `[12, 9]`. None if any dot-separated part is not a number.
fn numeric_key(s: &str) -> Option<Vec<u32>> {
    s.split('.').map(|part| part.parse::<u32>().ok()).collect()
}

/// One DLL path checked during discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub label: String,
    pub path: PathBuf,
    pub name: &'static str,
    /// CUDA major line, or `None` for the driver.
    pub major: Option<u32>,
    pub found: bool,
}

/// Checks every cuBLAS DLL in every folder, in search-list order (4 probes per folder).
pub fn probe_cublas(dirs: &[SearchDir]) -> Vec<Probe> {
    dirs.iter()
        .flat_map(|dir| {
            CUBLAS_DLLS.iter().map(move |spec| {
                let path = dir.path.join(spec.name);
                Probe {
                    label: dir.label.clone(),
                    found: path.is_file(),
                    path,
                    name: spec.name,
                    major: Some(spec.major),
                }
            })
        })
        .collect()
}

/// Checks for the driver DLL in System32.
fn probe_driver(inp: &SearchInputs) -> Probe {
    let root = inp.var("SystemRoot").unwrap_or(r"C:\Windows");
    let path = Path::new(root).join("System32").join(DRIVER_DLL);
    Probe { label: "driver".into(), found: path.is_file(), path, name: DRIVER_DLL, major: None }
}

/// The cuBLAS copy to load: the first 12.x `cublas64_12.dll` in search order, else the
/// first 13.x copy. None when neither is present.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub major: u32,
    pub label: String,
    pub dir: PathBuf,
}

pub fn choose(probes: &[Probe]) -> Option<Selection> {
    [12, 13].into_iter().find_map(|major| {
        probes
            .iter()
            .find(|p| p.found && p.major == Some(major) && p.name.starts_with("cublas64_"))
            .map(|p| Selection {
                major,
                label: p.label.clone(),
                dir: p.path.parent().map(Path::to_path_buf).unwrap_or_default(),
            })
    })
}

/// Outcome of DLL discovery.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct DllReport {
    /// The cuBLAS copy chosen, if any.
    pub selection: Option<Selection>,
    /// Why cuBLAS may not load. Used as the tail of the `Unavailable` error text.
    pub hint: String,
}

/// Runs DLL discovery once per process and returns its result. The first call probes the
/// host, writes the `cuda_dlls` diaglog lines, and registers the 12.x folder. Later calls
/// return the cached result. Call it at startup to get the log early.
#[cfg(feature = "cuda")]
pub fn prepare_dlls() -> &'static DllReport {
    static REPORT: LazyLock<DllReport> = LazyLock::new(|| run_discovery(&SearchInputs::from_host()));
    &REPORT
}

#[cfg(feature = "cuda")]
fn run_discovery(inp: &SearchInputs) -> DllReport {
    use crate::diaglog::log;
    use crate::json::Json;

    if !cfg!(windows) {
        return DllReport { selection: None, hint: String::new() };
    }

    let dirs = plan_search_dirs(inp);
    let mut probes = probe_cublas(&dirs);
    probes.push(probe_driver(inp));
    let selection = choose(&probes);

    // One entry per folder: "[label] folder: name=found name=missing ...".
    let groups: Vec<String> = probes
        .chunk_by(|a, b| a.path.parent() == b.path.parent())
        .map(|group| {
            let folder = group[0].path.parent().map(|d| d.display().to_string()).unwrap_or_default();
            let files: Vec<String> = group
                .iter()
                .map(|p| format!("{}={}", p.name, if p.found { "found" } else { "missing" }))
                .collect();
            format!("[{}] {folder}: {}", group[0].label, files.join(" "))
        })
        .collect();
    log("info", DLL_SCOPE, format!("probed {} DLL paths: {}", probes.len(), groups.join("; ")), Json::Null);

    match &selection {
        Some(sel) if sel.major == 12 => {
            let beside_exe = inp.exe_dir.as_deref() == Some(sel.dir.as_path());
            let registered = beside_exe || set_dll_directory(&sel.dir);
            let folder = sel.dir.display();
            if registered {
                let place = if beside_exe { " (beside the exe)" } else { "" };
                log("info", DLL_SCOPE, format!("using cuBLAS 12.x from {folder} [{}]{place}", sel.label), Json::Null);
            } else {
                log("warn", DLL_SCOPE, format!("cuBLAS 12.x found in {folder} but SetDllDirectoryW failed; cuBLAS may not load"), Json::Null);
            }
            DllReport {
                selection: selection.clone(),
                hint: format!("cuBLAS 12.x was found in {folder} but did not load; see the cuda_dlls log lines."),
            }
        }
        Some(sel) => {
            let folder = sel.dir.display();
            log(
                "warn",
                DLL_SCOPE,
                format!(
                    "found cublas64_13.dll in {folder}, but this build (cudarc cuda-12090) only loads cublas64_12.dll. \
                     CUDA stays unavailable and the engine falls back to Vulkan. Fix: install the CUDA 12.x toolkit, \
                     or copy cublas64_12.dll and cublasLt64_12.dll beside the exe."
                ),
                Json::Null,
            );
            DllReport {
                selection: selection.clone(),
                hint: "Only cuBLAS 13.x (cublas64_13.dll) was found; this build needs cublas64_12.dll (CUDA 12.x).".into(),
            }
        }
        None => {
            log(
                "warn",
                DLL_SCOPE,
                "no cublas64_12.dll or cublas64_13.dll in any probed folder; CUDA stays unavailable and the engine falls back to Vulkan",
                Json::Null,
            );
            DllReport {
                selection: None,
                hint: "No cublas64_12.dll or cublas64_13.dll was found on the DLL search path.".into(),
            }
        }
    }
}

/// Adds `dir` to the process DLL search path, so the name-only loads in cudarc find it.
#[cfg(all(feature = "cuda", windows))]
fn set_dll_directory(dir: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    unsafe extern "system" {
        fn SetDllDirectoryW(path_name: *const u16) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    unsafe { SetDllDirectoryW(wide.as_ptr()) != 0 }
}

#[cfg(all(feature = "cuda", not(windows)))]
fn set_dll_directory(_dir: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_checks() {
        assert!(check_dims(2, 3, 4, 8, 12, 6).is_ok());
        assert!(check_dims(0, 3, 4, 0, 12, 0).is_err());
        assert!(check_dims(2, 3, 4, 7, 12, 6).is_err());
        assert!(check_dims(2, 3, 4, 8, 11, 6).is_err());
        assert!(check_dims(2, 3, 4, 8, 12, 5).is_err());
        assert!(check_dims(usize::MAX, 2, 2, 0, 0, 0).is_err());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn stub_reports_unavailable() {
        assert!(!available());
        assert!(PrefillGemm::new(0).is_err());
        let a = [1.0f32; 4];
        let b = [1.0f32; 4];
        let mut c = [0.0f32; 4];
        match prefill_gemm(2, 2, 2, 1.0, &a, &b, 0.0, &mut c) {
            Err(CudaError::Unavailable(_)) => {}
            other => panic!("expected Unavailable, got {other:?}"),
        }
        // Shape errors are reported before availability.
        assert!(matches!(
            prefill_gemm(2, 2, 2, 1.0, &a[..3], &b, 0.0, &mut c),
            Err(CudaError::InvalidArgument(_))
        ));
    }
}

#[cfg(test)]
mod dll_discovery_tests {
    use super::*;
    use std::fs;

    /// Scratch folder under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("lmx-cuda-dll-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn sub(&self, rel: &str) -> PathBuf {
            let p = self.0.join(rel);
            fs::create_dir_all(&p).unwrap();
            p
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn touch(dir: &Path, name: &str) {
        fs::write(dir.join(name), b"").unwrap();
    }

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn toolkit_folders_sort_newest_first_and_skip_non_versions() {
        let root = Scratch::new("sort");
        for v in ["v12.0", "v12.9", "v13.4", "v9.2", "vendor", "notes"] {
            root.sub(v);
        }
        let names: Vec<String> = versioned_children(&root.0, "v").into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["v13.4", "v12.9", "v12.0", "v9.2"]);
    }

    #[test]
    fn plan_order_is_exe_then_cuda_path_then_toolkit_then_torch() {
        let s = Scratch::new("plan");
        let exe = s.sub("app");
        let cuda_path = s.sub("cuda-env");
        s.sub("toolkit/v12.9/bin");
        s.sub("toolkit/v13.4/bin");
        s.sub("local/Programs/Python/Python312/Lib/site-packages/torch/lib");
        s.sub("local/Programs/Python/Python311/Lib/site-packages/torch/lib");
        let inp = SearchInputs {
            exe_dir: Some(exe.clone()),
            env: env(&[
                ("CUDA_PATH", cuda_path.to_str().unwrap()),
                ("CUDA_PATH_V13_4", ""),
                // Same folder as the exe: must be dropped as a duplicate.
                ("llama_cpp_dir", exe.to_str().unwrap()),
            ]),
            toolkit_root: Some(s.0.join("toolkit")),
            local_app_data: Some(s.0.join("local")),
        };
        let dirs = plan_search_dirs(&inp);
        let labels: Vec<&str> = dirs.iter().map(|d| d.label.as_str()).collect();
        assert_eq!(
            labels,
            ["exe", "CUDA_PATH", "toolkit v13.4", "toolkit v12.9", "torch", "nvidia-cublas", "torch", "nvidia-cublas"]
        );
        assert_eq!(dirs[1].path, cuda_path.join("bin"));
        assert!(dirs[4].path.ends_with(Path::new("Python312").join("Lib").join("site-packages").join("torch").join("lib")));
    }

    #[test]
    fn probe_reports_found_and_missing_per_folder() {
        let s = Scratch::new("probe");
        let tk12 = s.sub("tk12");
        touch(&tk12, "cublas64_12.dll");
        let probes = probe_cublas(&[SearchDir { label: "tk12".into(), path: tk12.clone() }]);
        assert_eq!(probes.len(), CUBLAS_DLLS.len());
        let found: Vec<&str> = probes.iter().filter(|p| p.found).map(|p| p.name).collect();
        assert_eq!(found, ["cublas64_12.dll"]);
        assert!(probes.iter().all(|p| p.label == "tk12" && p.path.parent() == Some(tk12.as_path())));
    }

    #[test]
    fn twelve_x_wins_over_thirteen_x_in_any_order() {
        let s = Scratch::new("prefer");
        let exe = s.sub("app");
        let tk13 = s.sub("tk13");
        let tk12 = s.sub("tk12");
        touch(&exe, "cublas64_13.dll");
        touch(&tk13, "cublas64_13.dll");
        touch(&tk12, "cublas64_12.dll");
        touch(&tk12, "cublasLt64_12.dll");
        let dirs = vec![
            SearchDir { label: "exe".into(), path: exe },
            SearchDir { label: "tk13".into(), path: tk13 },
            SearchDir { label: "tk12".into(), path: tk12.clone() },
        ];
        let sel = choose(&probe_cublas(&dirs)).expect("a cuBLAS copy should be selected");
        assert_eq!((sel.major, sel.label.as_str(), sel.dir), (12, "tk12", tk12));
    }

    #[test]
    fn thirteen_only_is_selected_so_the_caller_can_warn() {
        let s = Scratch::new("only13");
        let tk13 = s.sub("tk13");
        touch(&tk13, "cublas64_13.dll");
        let sel = choose(&probe_cublas(&[SearchDir { label: "tk13".into(), path: tk13 }]));
        assert_eq!(sel.map(|x| x.major), Some(13));
    }

    #[test]
    fn nothing_found_selects_nothing() {
        let s = Scratch::new("none");
        let probes = probe_cublas(&[SearchDir { label: "empty".into(), path: s.sub("empty") }]);
        assert!(probes.iter().all(|p| !p.found));
        assert_eq!(choose(&probes), None);
    }
}


// ---------------------------------------------------------------------------
// Resident expert cache: a bounded GPU-memory pool of expert weight blobs.
// ---------------------------------------------------------------------------

/// Default device-memory budget for the resident expert pool (MiB).
pub const RESIDENT_DEFAULT_MB: u64 = 1536;

/// Opaque device pointer (CUdeviceptr) to a resident expert blob. Valid only until the
/// blob is evicted; the pool may evict on any later [`resident_get_or_copy`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    /// Raw CUdeviceptr value.
    pub fn as_raw(self) -> u64 {
        self.0
    }
}

/// Byte budget from `LMX_CUDA_RESIDENT_MB` (default [`RESIDENT_DEFAULT_MB`]).
pub fn resident_budget_bytes() -> u64 {
    let mb = std::env::var("LMX_CUDA_RESIDENT_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(RESIDENT_DEFAULT_MB);
    mb.saturating_mul(1 << 20)
}

/// Bounded LRU bookkeeping, independent of CUDA so it can be unit-tested on any host.
/// Values are dropped (freeing device memory) when evicted.
pub(crate) struct LruPool<V> {
    cap: u64,
    used: u64,
    tick: u64,
    map: std::collections::HashMap<(u32, u32), LruSlot<V>>,
    hits: u64,
    misses: u64,
}

struct LruSlot<V> {
    val: V,
    bytes: u64,
    last: u64,
}

impl<V> LruPool<V> {
    pub(crate) fn new(cap: u64) -> Self {
        Self { cap, used: 0, tick: 0, map: Default::default(), hits: 0, misses: 0 }
    }

    /// Returns the cached value for `key`, or runs `make` (after evicting least-recently-used
    /// entries until `bytes` fits) and caches its result. `Ok(None)` when `bytes` alone
    /// exceeds the whole capacity, so it can never be resident.
    pub(crate) fn get_or_insert<E>(
        &mut self,
        key: (u32, u32),
        bytes: u64,
        make: impl FnOnce() -> Result<V, E>,
    ) -> Result<Option<&V>, E> {
        self.tick += 1;
        let now = self.tick;
        if let Some(slot) = self.map.get_mut(&key) {
            slot.last = now;
            self.hits += 1;
        } else {
            if bytes > self.cap {
                return Ok(None);
            }
            while self.used + bytes > self.cap {
                let victim = self
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.last)
                    .map(|(k, _)| *k)
                    .expect("used > 0 implies a resident entry");
                if let Some(slot) = self.map.remove(&victim) {
                    self.used -= slot.bytes;
                }
            }
            let val = make()?;
            self.misses += 1;
            self.used += bytes;
            self.map.insert(key, LruSlot { val, bytes, last: now });
        }
        Ok(self.map.get(&key).map(|s| &s.val))
    }

    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn hits_misses(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

#[cfg(feature = "cuda")]
static RESIDENT: LazyLock<Mutex<LruPool<cudarc::driver::safe::CudaSlice<u8>>>> =
    LazyLock::new(|| {
        let cap = resident_budget_bytes();
        crate::diaglog::log(
            "info",
            "cuda_resident",
            format!("pool budget {} MiB (LMX_CUDA_RESIDENT_MB)", cap >> 20),
            crate::json::Json::Null,
        );
        Mutex::new(LruPool::new(cap))
    });

/// Returns the device pointer of the expert blob `key`, uploading `bytes` on a miss (evicting
/// least-recently-used blobs to make room). `None` when the CUDA build is off, no usable GPU
/// is present, the upload fails, or the blob is larger than the whole pool.
#[cfg(feature = "cuda")]
pub fn resident_get_or_copy(key: (u32, u32), bytes: &[u8]) -> Option<DevicePtr> {
    use cudarc::driver::safe::DevicePtr as _;
    let gemm = shared().ok()?;
    let mut pool = RESIDENT.lock().unwrap_or_else(|e| e.into_inner());
    let n = bytes.len() as u64;
    let res = pool.get_or_insert(key, n, || {
        let stream = gemm
            .lock()
            .map_err(|_| CudaError::Driver("cuBLAS handle mutex poisoned".to_string()))?
            .stream
            .clone();
        stream.clone_htod(bytes).map_err(drv)
    });
    match res {
        Ok(Some(slot)) => {
            let stream = gemm.lock().ok()?.stream.clone();
            let (ptr, _sync) = slot.device_ptr(&stream);
            Some(DevicePtr(ptr))
        }
        Ok(None) => {
            crate::diaglog::log(
                "warn",
                "cuda_resident",
                format!("blob {}:{} ({} bytes) exceeds resident pool; not cached", key.0, key.1, n),
                crate::json::Json::Null,
            );
            None
        }
        Err(e) => {
            crate::diaglog::log(
                "warn",
                "cuda_resident",
                format!("upload {}:{} failed: {e}", key.0, key.1),
                crate::json::Json::Null,
            );
            None
        }
    }
}

/// Stub when built without the `cuda` feature: never resident.
#[cfg(not(feature = "cuda"))]
pub fn resident_get_or_copy(key: (u32, u32), bytes: &[u8]) -> Option<DevicePtr> {
    let _ = (key, bytes);
    None
}

/// `(hits, misses)` of the resident pool since process start. `(0, 0)` when not built with `cuda`.
#[cfg(feature = "cuda")]
pub fn stats() -> (u64, u64) {
    RESIDENT.lock().unwrap_or_else(|e| e.into_inner()).hits_misses()
}

/// Stub when built without the `cuda` feature.
#[cfg(not(feature = "cuda"))]
pub fn stats() -> (u64, u64) {
    (0, 0)
}

#[cfg(test)]
mod resident_tests {
    use super::LruPool;

    #[test]
    fn evicts_least_recently_used() {
        let mut p: LruPool<u32> = LruPool::new(30);
        let ok = |v: u32| move || Ok::<_, ()>(v);
        p.get_or_insert((0, 1), 10, ok(1)).unwrap();
        p.get_or_insert((0, 2), 10, ok(2)).unwrap();
        p.get_or_insert((0, 3), 10, ok(3)).unwrap();
        // Touch 1 so 2 becomes the LRU victim.
        assert_eq!(p.get_or_insert((0, 1), 10, ok(9)).unwrap(), Some(&1));
        // Inserting 4 must evict 2 only.
        p.get_or_insert((0, 4), 10, ok(4)).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p.used(), 30);
        assert_eq!(p.hits_misses(), (1, 4));
        assert_eq!(p.get_or_insert((0, 2), 10, ok(22)).unwrap(), Some(&22)); // miss, reloads
        assert_eq!(p.hits_misses(), (1, 5));
    }

    #[test]
    fn oversize_blob_is_not_cached() {
        let mut p: LruPool<u32> = LruPool::new(8);
        let r = p.get_or_insert((1, 1), 9, || Ok::<_, ()>(7)).unwrap();
        assert!(r.is_none());
        assert_eq!(p.len(), 0);
        assert_eq!(p.used(), 0);
    }

    #[test]
    fn failed_make_leaves_no_entry() {
        let mut p: LruPool<u32> = LruPool::new(16);
        assert!(p.get_or_insert((2, 2), 8, || Err::<u32, _>("boom")).is_err());
        assert_eq!(p.len(), 0);
        assert_eq!(p.used(), 0);
    }
}
