//! CUDA prefill path: dense f32 GEMM on cuBLAS, behind the Cargo feature `cuda`.
//!
//! # Build
//! - Off by default. Enable with `cargo build --features cuda`.
//! - With the feature off this module is a stub: [`available`] returns `false` and
//!   every entry point returns [`CudaError::Unavailable`]. No cudarc code is compiled.
//! - The feature uses cudarc with `dynamic-loading`, so libcuda and libcublas are
//!   opened at runtime and building needs no CUDA toolkit. A host with no NVIDIA
//!   driver just reports `available() == false`.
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
        // Missing libcuda/libcublas may surface as a panic inside cudarc's dynamic loader
        // rather than an Err. Catch it so a GPU-less host degrades to "unavailable".
        std::panic::catch_unwind(|| Self::init(ordinal)).unwrap_or_else(|_| {
            Err(CudaError::Unavailable(
                "CUDA driver or cuBLAS library could not be loaded".to_string(),
            ))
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
