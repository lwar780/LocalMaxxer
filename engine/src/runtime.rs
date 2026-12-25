use crate::gguf;
use crate::gmodel::{GSession, GpuModel};
use crate::ipc;
use crate::cuda;
use crate::diaglog;
use crate::json::Json;
use crate::model;
use crate::tokenizer::{self, ChatMessage, Effort, StreamDecoder};
use crate::tools;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub struct Engine {
    pub model: Arc<model::Model>,
    pub gpu: std::sync::Mutex<Option<GpuState>>,
    pub tok: tokenizer::Tokenizer,
    usage_path: PathBuf,
    pub turbo: bool,
    pub seq_cap: usize,
    /// CUDA-first prefill route for this load. Read once a dense GEMM hook exists (see the
    /// NOT WIRED YET note near `plan_prefill`).
    #[allow(dead_code)]
    pub prefill: PrefillPlan,
    /// Where the weights live for this load and why. See the offload mode section.
    #[allow(dead_code)]
    pub offload: OffloadPlan,
}

fn read_usage(path: &Path, n_layer: usize, n_expert: usize) -> Option<Vec<f32>> {
    let b = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            diaglog::log("warn", "models", format!("expert usage {} unreadable: {e}; expert cache starts cold", path.display()), Json::Null);
            return None;
        }
    };
    let header_ok = b.len() >= 8 && u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize == n_layer && u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize == n_expert;
    if !header_ok || b.len() != 8 + n_layer * n_expert * 4 {
        diaglog::log("warn", "models", format!("expert usage {} ignored: header or size does not match {n_layer} layers x {n_expert} experts", path.display()), Json::Null);
        return None;
    }
    let v: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    v.iter().all(|x| x.is_finite() && *x >= 0.0).then_some(v)
}

fn write_usage(path: &Path, n_layer: usize, n_expert: usize, v: &[f32]) {
    let mut b = Vec::with_capacity(8 + v.len() * 4);
    b.extend_from_slice(&(n_layer as u32).to_le_bytes());
    b.extend_from_slice(&(n_expert as u32).to_le_bytes());
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, &b).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

impl Engine {
    pub fn save_usage(&self) {
        let snapshot = self.gpu.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.model.usage());
        if let Some((nl, ne, v)) = snapshot {
            write_usage(&self.usage_path, nl, ne, &v);
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let snapshot = self.gpu.get_mut().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.model.usage());
        if let Some((nl, ne, v)) = snapshot {
            write_usage(&self.usage_path, nl, ne, &v);
        }
    }
}

pub static WARMING: AtomicBool = AtomicBool::new(false);

struct Warming;

impl Drop for Warming {
    fn drop(&mut self) {
        WARMING.store(false, Ordering::Relaxed);
    }
}

pub fn start_ram_warm(e: &Engine) {
    let mut gpu = e.gpu.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(st) = gpu.as_mut() {
        st.model.start_warm_reported();
    }
}

pub fn warm(engine: std::sync::Weak<Engine>) {
    let _on = Warming;
    let t0 = std::time::Instant::now();
    let mut total = 0;
    loop {
        let Some(e) = engine.upgrade() else { return };
        let mut gpu = e.gpu.lock().unwrap_or_else(|p| p.into_inner());
        let Some(st) = gpu.as_mut() else { return };
        let filled = st.model.warm_step(24).unwrap_or(0);
        total += filled;
        if filled == 0 {
            ipc::log("info", format!("gpu cache filled with {total} experts in {:.1}s", t0.elapsed().as_secs_f64()));
            return;
        }
        drop(gpu);
        drop(e);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Prefix-reuse contexts of one sequence bank (see `GpuState::prepare`).
#[derive(Default)]
struct Ctx {
    live: Option<(GSession, Vec<u32>)>,
    snap: Option<(GSession, Vec<u32>)>,
    base: Option<(GSession, Vec<u32>)>,
}

/// The GPU and its sequence banks. `live`, `snap` and `base` are the contexts of the ACTIVE bank
/// (`cur`). The other banks' contexts are parked in `parked` and swapped in by `select`, together
/// with the device handles (`GpuModel::activate`).
pub struct GpuState {
    pub model: GpuModel,
    live: Option<(GSession, Vec<u32>)>,
    snap: Option<(GSession, Vec<u32>)>,
    base: Option<(GSession, Vec<u32>)>,
    cur: usize,
    parked: Vec<Ctx>,
    used: Vec<u64>,
    tick: u64,
}

impl GpuState {
    pub fn new(model: GpuModel) -> GpuState {
        let n = model.bank_count();
        GpuState {
            model,
            live: None,
            snap: None,
            base: None,
            cur: 0,
            parked: (0..n).map(|_| Ctx::default()).collect(),
            used: vec![0; n],
            tick: 0,
        }
    }

    /// Makes sequence bank `i` the active one. Its prefix contexts are swapped in, the previous
    /// bank's are parked, and the device handles follow (`GpuModel::activate`).
    fn select(&mut self, i: usize) {
        if i == self.cur || i >= self.parked.len() {
            return;
        }
        let incoming = std::mem::take(&mut self.parked[i]);
        let outgoing = Ctx {
            live: std::mem::replace(&mut self.live, incoming.live),
            snap: std::mem::replace(&mut self.snap, incoming.snap),
            base: std::mem::replace(&mut self.base, incoming.base),
        };
        self.parked[self.cur] = outgoing;
        self.model.activate(i);
        self.cur = i;
    }

    fn touch(&mut self, i: usize) {
        self.tick += 1;
        if let Some(u) = self.used.get_mut(i) {
            *u = self.tick;
        }
    }

    /// Longest cached prefix of `ids` that bank `i` can restore.
    fn reuse(&self, i: usize, ids: &[u32]) -> usize {
        let (live, snap, base) = if i == self.cur { (&self.live, &self.snap, &self.base) } else { (&self.parked[i].live, &self.parked[i].snap, &self.parked[i].base) };
        [live, snap, base].iter().filter_map(|c| c.as_ref()).filter(|e| e.1.len() < ids.len() && ids.starts_with(&e.1)).map(|e| e.1.len()).max().unwrap_or(0)
    }

    /// Longest reusable prefix of `ids` over all banks. Ranks waiting turns for admission.
    fn warm_score(&self, ids: &[u32]) -> usize {
        (0..self.parked.len()).map(|i| self.reuse(i, ids)).max().unwrap_or(0)
    }
    /// Chooses the bank for a new turn: the one with the longest reusable prefix, otherwise the
    /// least recently used. Banks in `claimed` belong to running turns and are skipped.
    fn pick(&self, ids: &[u32], claimed: &[usize]) -> Option<usize> {
        (0..self.parked.len()).filter(|i| !claimed.contains(i)).max_by_key(|&i| (self.reuse(i, ids), std::cmp::Reverse(self.used[i])))
    }
    fn prepare(&mut self, ids: &[u32]) -> Result<usize, String> {
        let usable = |c: &[u32]| c.len() < ids.len() && ids.starts_with(c);
        if let Some((_, c)) = &self.live {
            if usable(c) {
                let n = c.len();
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.snap.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.base.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore_base()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        self.live = None;
        self.snap = None;
        self.base = None;
        let s = self.model.session()?;
        self.live = Some((s, Vec::new()));
        Ok(0)
    }

    fn keep(&mut self, from: usize, ids: &[u32]) {
        let ok = |t: &[u32]| t.len() <= from || ids.starts_with(t);
        if self.snap.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.snap = None;
        }
        if self.base.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.base = None;
        }
    }

    fn has_base(&self, prefix: &[u32]) -> bool {
        self.base.as_ref().map(|(_, c)| c.as_slice() == prefix).unwrap_or(false)
    }

    fn mark_base(&mut self) -> Result<(), String> {
        self.model.snapshot_base()?;
        self.base = self.live.clone();
        Ok(())
    }

    fn feed(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        match self.model.forward_batch(s, toks, want) {
            Ok(r) => {
                c.extend_from_slice(toks);
                self.model.maintain_n(toks.len(), swaps)?;
                Ok(r)
            }
            Err(e) => {
                self.live = None;
                Err(e)
            }
        }
    }

    fn spec(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64) -> Result<(Vec<u32>, u32), String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let greedy = params.temp <= 0.0;
        let (cands, hp) = self.model.draft_cands(anchor, s.pos)?;
        let dr = self.model.drafter.as_ref().ok_or("no drafter")?;
        let (d, qs) = if greedy { (dr.walk(anchor, &cands, &hp, true), Vec::new()) } else { dr.walk_sample(anchor, &cands, &hp, params.temp, params.top_p, rng) };
        let k = k.min(d.len());
        let mut toks = Vec::with_capacity(k + 1);
        toks.push(anchor);
        toks.extend_from_slice(&d[..k]);
        let before = s.clone();
        let lg = match self.model.forward_verify(s, &toks, false) {
            Ok(v) => v,
            Err(e) => {
                self.live = None;
                return Err(e);
            }
        };
        let vocab = lg.len() / toks.len();
        let mut acc = 0;
        let next = loop {
            let row = &lg[acc * vocab..(acc + 1) * vocab];
            if acc == k {
                break model::sample(row, params.temp, params.top_k, params.top_p, rng);
            }
            if greedy {
                let t = model::argmax(row);
                if t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            }
            let p = model::sample_dist(row, params.temp, params.top_k, params.top_p);
            let pd = p.iter().find(|x| x.0 == d[acc]).map(|x| x.1).unwrap_or(0.0);
            let qd = qs[acc].iter().find(|x| x.0 == d[acc]).map(|x| x.1).unwrap_or(1.0).max(1e-9);
            if model::uniform(rng) < (pd / qd).min(1.0) {
                acc += 1;
                continue;
            }
            let res: Vec<(u32, f32)> = p.iter().map(|&(t, pt)| (t, (pt - qs[acc].iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or(0.0)).max(0.0))).collect();
            let z: f32 = res.iter().map(|r| r.1).sum();
            break if z > 1e-9 { model::draw(&res.iter().map(|&(t, v)| (t, v / z)).collect::<Vec<_>>(), rng) } else { model::draw(&p, rng) };
        };
        if acc < k {
            self.model.rollback_to(s, &before, &toks, acc)?;
        }
        c.extend_from_slice(&toks[..=acc]);
        self.model.maintain_n(acc + 1, 3)?;
        Ok((d[..acc].to_vec(), next))
    }
    fn check(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64) -> Result<(Vec<u32>, u32), String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let mut toks = Vec::with_capacity(guess.len() + 1);
        toks.push(anchor);
        toks.extend_from_slice(guess);
        let before = s.clone();
        let lg = match self.model.forward_verify(s, &toks, false) {
            Ok(v) => v,
            Err(e) => {
                self.live = None;
                return Err(e);
            }
        };
        let vocab = lg.len() / toks.len();
        let mut acc = 0;
        let next = loop {
            let t = model::sample(&lg[acc * vocab..(acc + 1) * vocab], params.temp, params.top_k, params.top_p, rng);
            if acc == guess.len() || t != guess[acc] {
                break t;
            }
            acc += 1;
        };
        if acc < guess.len() {
            self.model.rollback_to(s, &before, &toks, acc)?;
        }
        c.extend_from_slice(&toks[..=acc]);
        self.model.maintain_n(acc + 1, 3)?;
        Ok((guess[..acc].to_vec(), next))
    }

    fn mark(&mut self) -> Result<(), String> {
        self.snap = None;
        self.model.snapshot()?;
        self.snap = self.live.clone();
        Ok(())
    }
}

pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LMX_MODELS") {
        return PathBuf::from(p);
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let mut candidates = Vec::new();
    if let Some(dir) = exe.parent() {
        candidates.push(dir.join("models"));
        let mut up = dir.to_path_buf();
        for _ in 0..4 {
            if let Some(p) = up.parent() {
                up = p.to_path_buf();
                candidates.push(up.join("models"));
            }
        }
    }
    candidates.into_iter().find(|p| p.is_dir()).unwrap_or_else(|| PathBuf::from("models"))
}

fn is_weights(name: &str) -> bool {
    name.ends_with(".gguf") && !name.starts_with("mtp-") && !name.starts_with("mmproj")
}

pub fn find_model_file(id: &str) -> Option<PathBuf> {
    find_variant(id, None)
}

pub fn find_variant(id: &str, prefer: Option<&str>) -> Option<PathBuf> {
    let root = models_dir().join(id);
    let mut dirs = Vec::new();
    if let Some(p) = prefer.filter(|p| !p.is_empty() && !p.contains(['/', '\\', ':']) && p != &"..") {
        if root.join(p).is_dir() {
            dirs.push(root.join(p));
        }
    }
    if let Some(spec) = crate::catalog::models().iter().find(|m| m.id == id) {
        let mut vs: Vec<&crate::catalog::Variant> = spec.variants.iter().collect();
        vs.sort_by_key(|v| (Some(v.id) != prefer, std::cmp::Reverse(v.quality)));
        dirs.extend(vs.iter().map(|v| root.join(v.dir)));
    }
    dirs.push(root.clone());
    match std::fs::read_dir(&root) {
        Ok(rd) => dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir())),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => diaglog::log("warn", "models", format!("cannot list {}: {e}", root.display()), Json::Null),
        Err(_) => {}
    }
    for d in dirs {
        let rd = match std::fs::read_dir(&d) {
            Ok(rd) => rd,
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                diaglog::log("warn", "models", format!("cannot list {}: {e}", d.display()), Json::Null);
                continue;
            }
            Err(_) => continue,
        };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).map(is_weights).unwrap_or(false)).collect();
        files.sort();
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.contains("-of-") && !name.contains("-00001-of-") {
                continue;
            }
            match gguf::Model::open(&f) {
                Ok(m) => {
                    if m.missing.is_empty() && m.shards.iter().all(|s| s.complete) {
                        return Some(f);
                    }
                    diaglog::log("warn", "models", format!("skipping {}: incomplete (missing shards or tensors)", f.display()), Json::Null);
                }
                Err(e) => diaglog::log("warn", "models", format!("skipping {}: cannot open GGUF: {e}", f.display()), Json::Null),
            }
        }
    }
    None
}

pub fn drafter_dir(id: &str) -> Option<PathBuf> {
    if std::env::var("LMX_NOTURBO").is_ok() {
        return None;
    }
    let rd = std::fs::read_dir(models_dir().join(id)).ok()?;
    rd.flatten().map(|e| e.path()).find(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).map(|n| n == "turbo").unwrap_or(false) && p.join("model.safetensors").is_file() && p.join("config.json").is_file())
}

static EXPLICIT_GGUF: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Pin the engine to one GGUF given by `--gguf` / `--model-path`. The header is checked first.
/// Once set, `resolve` and `load` use this file and skip the catalog lookup.
pub fn set_explicit_gguf(path: PathBuf) -> Result<(), String> {
    let ver = match crate::local_models::check_gguf_header(&path) {
        Ok(v) => v,
        Err(e) => {
            diaglog::log("error", "models", format!("explicit GGUF {} rejected: {e}", path.display()), Json::Null);
            return Err(format!("--gguf {}: {e}", path.display()));
        }
    };
    diaglog::log("info", "models", format!("using explicit GGUF {} (version {ver}); catalog lookup skipped", path.display()), Json::Null);
    EXPLICIT_GGUF.set(path.clone()).map_err(|_| {
        let msg = format!("explicit GGUF already set; ignoring {}", path.display());
        diaglog::log("error", "models", msg.as_str(), Json::Null);
        msg
    })
}

/// Choose the GGUF to load for `id`: the explicit file if one was set, else the best downloaded
/// variant from the catalog or a local manifest. The variant id is returned when known.
/// A missing model returns the `explain_missing` report, which is also written to diaglog.
pub fn resolve(id: &str, prefer: Option<&str>) -> Result<(PathBuf, Option<String>), String> {
    if let Some(p) = EXPLICIT_GGUF.get() {
        return Ok((p.clone(), None));
    }
    if let Some(p) = find_variant(id, prefer) {
        let used = variant_id_of(id, &p);
        return Ok((p, used));
    }
    let why = crate::local_models::explain_missing(&models_dir(), id, prefer);
    diaglog::log("warn", "models", why.as_str(), crate::json::Json::Null);
    Err(format!("{id} is not downloaded: {why}"))
}

/// Variant id for a GGUF at `<models>/<id>/<dir>/...`, from the catalog or a local manifest.
fn variant_id_of(id: &str, path: &Path) -> Option<String> {
    let dir = path.parent()?.file_name()?.to_str()?;
    if let Some(v) = crate::catalog::models().iter().find(|m| m.id == id).and_then(|m| m.variants.iter().find(|v| v.dir == dir)) {
        return Some(v.id.to_string());
    }
    crate::local_models::discover_local(&models_dir()).into_iter().find(|v| v.model_id == id && v.dir == dir).map(|v| v.id)
}

/// Model ids with at least one loadable GGUF: catalog models first, then local-only models.
pub fn downloaded_ids() -> Vec<String> {
    let mut ids: Vec<String> = crate::catalog::models().iter().filter(|m| find_model_file(m.id).is_some()).map(|m| m.id.to_string()).collect();
    for v in crate::local_models::discover_local(&models_dir()) {
        if !ids.contains(&v.model_id) && find_model_file(&v.model_id).is_some() {
            ids.push(v.model_id.clone());
        }
    }
    ids
}

/// Local variants found under the models dir, with manifest verification, for the hello message.
pub fn local_variant_report() -> Vec<crate::json::Json> {
    use crate::json::Json;
    let root = models_dir();
    crate::local_models::discover_local(&root)
        .into_iter()
        .map(|v| {
            let dir = root.join(&v.model_id).join(&v.dir);
            let verified = crate::local_models::verify_manifest(&dir).ok();
            Json::obj().set("model", v.model_id.as_str()).set("variant", v.id.as_str()).set("dir", dir.display().to_string()).set("verified", verified)
        })
        .collect()
}

/// Log the models dir, local variant count and catalog size. Call once at startup.
pub fn log_startup() {
    let root = models_dir();
    let n = crate::local_models::discover_local(&root).len();
    let msg = format!("models dir {} has {n} local variant(s); catalog has {} model(s)", root.display(), crate::catalog::models().len());
    if cfg!(feature = "cuda") {
        let _ = cuda::prepare_dlls();
    }
    diaglog::log("info", "models", msg.as_str(), Json::Null);
    let explicit = EXPLICIT_GGUF.get().map(|p| p.display().to_string());
    let cuda_raw = std::env::var("LMX_CUDA").ok();
    let (cuda_policy, cuda_note) = match CudaFirst::parse(cuda_raw.as_deref()) {
        Ok(p) => (p.as_str(), "ok"),
        Err(_) => ("auto", "invalid LMX_CUDA, auto used"),
    };
    let batch_raw = std::env::var("LMX_MAX_BATCH").ok();
    let summary = format!(
        "startup: gguf={} cuda_policy={cuda_policy} ({cuda_note}) cuda_compiled={} batch={} (LMX_MAX_BATCH={}) catalog_entries={}",
        explicit.as_deref().unwrap_or("none (catalog lookup)"),
        cfg!(feature = "cuda"),
        max_batch(),
        batch_raw.as_deref().unwrap_or("unset"),
        crate::catalog::models().len(),
    );
    diaglog::log(
        "info",
        "models",
        summary.as_str(),
        Json::obj()
            .set("explicit_gguf", explicit.clone().unwrap_or_default())
            .set("cuda_policy", cuda_policy)
            .set("cuda_note", cuda_note)
            .set("cuda_compiled", cfg!(feature = "cuda"))
            .set("max_batch", max_batch().to_string())
            .set("models_dir", root.display().to_string()),
    );
    let vram_note = match free_vram_bytes() {
        Some(b) => format!("{:.2} GB", b as f64 / 1e9),
        None => "unknown".to_string(),
    };
    diaglog::log(
        "info",
        CUDA_SCOPE,
        format!("startup: LMX_CUDA effective mode={cuda_policy} ({cuda_note}), free VRAM {vram_note}"),
        Json::obj().set("cuda_policy", cuda_policy).set("cuda_note", cuda_note).set("free_vram_gb", free_vram_bytes().map(|b| b as f64 / 1e9)),
    );
}

/// Logs a failed load stage with the file it failed on, and returns the message for the caller.
fn load_fail(path: &Path, stage: &str, e: &str) -> String {
    let msg = format!("{stage} failed for {}: {e}", path.display());
    diaglog::log("error", "models", msg.as_str(), Json::Null);
    msg
}

// ---- Offload mode ----------------------------------------------------------------------------
//
// Where the weights live for one load:
// - `Vulkan`: dense and expert weights are resident on the GPU (gmodel.rs).
// - `PartialOffload`: the Vulkan path was wanted and is unavailable. The device probe failed,
//   the GPU load failed, the VRAM budget fell below the minimum viable size, or `LMX_NO_VULKAN=1`
//   forced it. Weights stay on the CPU and requests run on the CPU path.
// - `Cpu`: no GPU path was attempted (`LMX_CPU`, or no discrete GPU).
// Every load logs its mode under diaglog scope `partial_offload`, with the reason. The mode is
// fixed for the life of an Engine. A GPU error while serving is logged by `run` and does not
// change the mode.
//
// The minimum viable VRAM (`min_viable_vram`) is the floor for the GPU load retry loop. The loop
// shrinks the expert cache in `VRAM_CUT_STEP` steps while the budget stays at or above the floor,
// so a GPU that is short on memory serves with a small cache instead of dropping to the CPU.
// Dense weights, KV, the safety margin and a minimal expert cache are all counted.
//
// NOT WIRED: CUDA prefill GEMMs on the CPU path. The CPU prefill runs `model::Session::forward`
// per token (model.rs), so a GEMM hook has to go there. The plan still records the CUDA route in
// the mode log.

pub const OFFLOAD_SCOPE: &str = "partial_offload";
/// Expert-cache shrink per retry when a GPU load does not fit.
const VRAM_CUT_STEP: u64 = 384 << 20;
/// Upper bound on GPU load attempts per load, so a shrinking budget cannot loop for long.
const MAX_GPU_ATTEMPTS: usize = 8;
/// Expert cache floor, in tokens of routing (`n_used` experts per token).
const MIN_CACHE_TOKENS: usize = 2;

/// Where the weights are for one load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadMode {
    Vulkan,
    PartialOffload,
    Cpu,
}

impl OffloadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            OffloadMode::Vulkan => "vulkan",
            OffloadMode::PartialOffload => "partial_offload",
            OffloadMode::Cpu => "cpu",
        }
    }
}

/// The mode chosen for one load, with its reason. Stored on `Engine`.
#[derive(Clone, Debug)]
#[allow(dead_code)] // read once a status surface shows the mode
pub struct OffloadPlan {
    pub mode: OffloadMode,
    pub reason: String,
    pub min_viable_vram: u64,
}

/// `LMX_NO_VULKAN` forces the degraded path when it is exactly `1`.
fn no_vulkan_forced(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "1")
}

/// Whether a GPU load is attempted: `Ok((device index, usable VRAM bytes))`, or the mode and
/// reason for skipping it.
fn gpu_entry() -> Result<(usize, u64), (OffloadMode, String)> {
    if std::env::var("LMX_CPU").is_ok() {
        return Err((OffloadMode::Cpu, "LMX_CPU set".to_string()));
    }
    if no_vulkan_forced(std::env::var("LMX_NO_VULKAN").ok().as_deref()) {
        return Err((OffloadMode::PartialOffload, "LMX_NO_VULKAN=1 forces the degraded path".to_string()));
    }
    let probe = crate::hw::probe();
    match probe.primary_gpu().filter(|g| g.discrete).map(|g| (g.index, g.usable_vram_bytes())) {
        Some(dev) => Ok(dev),
        None => match probe.gpu_error.as_ref() {
            Some(e) => Err((OffloadMode::PartialOffload, format!("Vulkan device probe failed: {e}"))),
            None => Err((OffloadMode::Cpu, "no discrete GPU in the hardware probe".to_string())),
        },
    }
}

/// Honest free device-local VRAM on the primary GPU: usable heap minus driver-reported use, capped by
/// `LMX_VRAM_CAP_MB`. `None` when the driver does not report usage.
fn honest_free_vram() -> Option<u64> {
    if let Some(clamped) = crate::gpu::clamped_vram_budget() {
        return Some(clamped);
    }
    let probe = crate::hw::probe();
    let g = probe.primary_gpu()?;
    let used = g.vram_used_bytes?;
    Some(crate::gpu::vram_budget_cap(g.usable_vram_bytes().saturating_sub(used)))
}

/// Skips the GPU load attempts when honest free VRAM is below the minimum viable floor. `Some(reason)`
/// means skip; it is logged under `partial_offload` so the caller can drop straight to degraded mode.
fn preflight_skip(floor: u64) -> Option<String> {
    let free = honest_free_vram()?;
    if free >= floor {
        return None;
    }
    let cap = crate::gpu::vram_cap_bytes();
    let cap_note = if cap > 0 { format!(", {}={} MiB", crate::gpu::VRAM_CAP_ENV, cap >> 20) } else { String::new() };
    let reason = format!("honest free VRAM {:.2} GB below minimum viable {:.2} GB{cap_note}; skipped GPU load attempts", free as f64 / 1e9, floor as f64 / 1e9);
    diaglog::log("warn", OFFLOAD_SCOPE, format!("preflight: {reason}"), Json::obj().set("free_vram_gb", free as f64 / 1e9).set("min_viable_vram_gb", floor as f64 / 1e9));
    Some(reason)
}

/// The expert-cache cut to try after a failed GPU load, or `None` when the attempt limit is reached
/// or the next budget would fall below `floor`. `attempts` counts the load just made.
fn next_cut(full: u64, cut: u64, attempts: usize, floor: u64) -> Option<u64> {
    let next = cut + VRAM_CUT_STEP;
    (attempts < MAX_GPU_ATTEMPTS && full.saturating_sub(next) >= floor).then_some(next)
}

/// Smallest VRAM budget the GPU path runs with. It counts the dense weights (every tensor except
/// the expert stacks and the host-side embeddings), KV for `context` tokens at 2 bytes per K and V
/// element (an upper bound, gmodel.rs stores KV smaller), the safety margin (`LMX_MARGIN_MB`, same
/// default as gmodel.rs), and an expert cache of `MIN_CACHE_TOKENS` tokens of routing.
pub fn min_viable_vram(cpu: &model::Model, context: usize) -> u64 {
    let c = &cpu.cfg;
    let mut dense = 0u64;
    let mut exps_by_layer: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    for (name, w) in cpu.weights() {
        let bytes = w.bytes().len() as u64;
        if name.contains("_exps.") {
            let layer = name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|s| s.parse::<usize>().ok());
            if let Some(l) = layer {
                *exps_by_layer.entry(l).or_default() += bytes;
            }
        } else if name != "token_embd.weight" && name != "per_layer_token_embd.weight" {
            dense += bytes;
        }
    }
    let kv_row: u64 = (0..c.n_layer)
        .filter(|&l| c.full_attn.get(l).copied().unwrap_or(true))
        .map(|l| {
            let nkv = c.kv_heads.get(l).copied().unwrap_or(c.n_kv);
            let hd = c.head_dims.get(l).copied().unwrap_or(c.head_dim);
            (nkv * hd * 2 * 2) as u64
        })
        .sum();
    let kv = kv_row * context as u64;
    let margin = std::env::var("LMX_MARGIN_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(if cfg!(target_os = "linux") { 800 } else { 400 }) << 20;
    let per_expert = exps_by_layer.values().copied().max().unwrap_or(0) / c.n_expert.max(1) as u64;
    let cache = per_expert * (c.n_used * MIN_CACHE_TOKENS) as u64;
    dense + kv + margin + cache
}

/// Loads the Vulkan GPU path on device `index`, shrinking the expert cache while the budget stays
/// at or above `floor`. `Ok((state, drafter attached))`, or the reason the GPU path is unavailable.
fn load_vulkan(model: &Arc<model::Model>, (index, full): (usize, u64), tdir: Option<&Path>, context: usize, usage_path: &Path, floor: u64) -> Result<(GpuState, bool), String> {
    let mut cut: u64 = 0;
    let mut attempts = 0usize;
    loop {
        let budget = crate::gpu::vram_budget_cap(full.saturating_sub(cut));
        attempts += 1;
        let next = next_cut(full, cut, attempts, floor);
        match GpuModel::load(Arc::clone(model), index, context, budget, tdir.is_some()) {
            Ok(mut g) => {
                ipc::log("info", format!("GPU: {:.2} GB in VRAM, {} expert cache slots, budget {:.2} GB, context {context}", g.g.vram_used as f64 / 1e9, g.cached_experts().1, budget as f64 / 1e9));
                let mut active = false;
                if let Some(dir) = tdir {
                    match g.attach_drafter(dir) {
                        Ok(()) => {
                            active = true;
                            ipc::log("info", format!("turbo drafter loaded from {}", dir.display()))
                        }
                        Err(e) if next.is_some() && e.contains("allocat") => {
                            ipc::log("info", format!("turbo drafter did not fit ({e}), reloading with a smaller expert cache"));
                            drop(g);
                            cut = next.unwrap_or(cut);
                            continue;
                        }
                        Err(e) => {
                            if e.contains("DEVICE_LOST") || e.contains("device lost") {
                                ipc::log("warn", format!("turbo drafter attach failed with device loss ({e}); continuing without drafter"));
                            } else {
                                ipc::log("info", format!("turbo drafter unavailable: {e}"));
                            }
                        }
                    }
                }
                if let Some(v) = read_usage(usage_path, model.cfg.n_layer, model.cfg.n_expert) {
                    g.set_usage(&v);
                }
                return Ok((GpuState::new(g), active));
            }
            Err(e) if next.is_some() && e.contains("allocat") => {
                ipc::log("info", format!("GPU load did not fit ({e}), retrying with a smaller expert cache"));
                cut = next.unwrap_or(cut);
            }
            Err(e) if e.contains("allocat") => {
                let why = format!("GPU load did not fit at budget {:.2} GB (minimum viable {:.2} GB, {attempts} attempt(s)): {e}", budget as f64 / 1e9, floor as f64 / 1e9);
                ipc::log("info", format!("GPU path unavailable: {why}"));
                return Err(why);
            }
            Err(e) => {
                ipc::log("info", format!("GPU path unavailable: {e}"));
                return Err(format!("Vulkan load failed: {e}"));
            }
        }
    }
}

/// Logs the mode chosen for this load and the prefill route planned with it. Degraded mode logs at warn.
fn log_offload(plan: &OffloadPlan, prefill: &PrefillPlan) {
    let level = if plan.mode == OffloadMode::PartialOffload { "warn" } else { "info" };
    let gb = plan.min_viable_vram as f64 / 1e9;
    diaglog::log(
        level,
        OFFLOAD_SCOPE,
        format!("mode {}: {} (prefill route={}, fallback={}; min viable VRAM {gb:.2} GB)", plan.mode.as_str(), plan.reason, prefill.route.as_str(), prefill.fallback),
        Json::obj()
            .set("mode", plan.mode.as_str())
            .set("reason", plan.reason.as_str())
            .set("prefill_route", prefill.route.as_str())
            .set("prefill_fallback", prefill.fallback)
            .set("min_viable_vram_gb", gb),
    );
}

/// Resolves the turbo (drafter) flag for a load. `LMX_TURBO=0` (also false/no/off) always disables it.
/// Otherwise an explicit request is honored; when it is absent, turbo defaults on iff max-speed is active
/// and a drafter dir exists. Max-speed inactive keeps turbo off. Decision is logged under scope `speed`.
fn effective_turbo(id: &str, requested: bool) -> bool {
    let env = std::env::var("LMX_TURBO").ok().map(|v| v.trim().to_ascii_lowercase());
    if matches!(env.as_deref(), Some("0" | "false" | "no" | "off")) {
        diaglog::log("info", "speed", format!("turbo off for {id}: LMX_TURBO=0"), Json::Null);
        return false;
    }
    if requested {
        diaglog::log("info", "speed", format!("turbo on for {id}: explicitly requested"), Json::Null);
        return true;
    }
    if !speed_active() {
        diaglog::log("info", "speed", format!("turbo off for {id}: max-speed inactive (set LMX_TUNE_PRESET or LMX_MAX_SPEED=1)"), Json::Null);
        return false;
    }
    let found = drafter_dir(id).is_some();
    diaglog::log("info", "speed", format!("turbo default {} for {id}: max-speed active, drafter {}", if found { "on" } else { "off" }, if found { "found" } else { "missing" }), Json::Null);
    found
}

pub fn load(id: &str, threads: usize, context: usize, prefer: Option<&str>, turbo: bool) -> Result<(Engine, Option<String>), String> {
    let turbo = effective_turbo(id, turbo);
    let tdir = if turbo { drafter_dir(id) } else { None };
    if turbo && tdir.is_none() {
        let checked = models_dir().join(id).join("turbo");
        diaglog::log("info", "models", format!("turbo requested but no drafter at {} (needs model.safetensors and config.json); loading without it", checked.display()), Json::Null);
    }
    let (path, used) = resolve(id, prefer)?;
    ipc::log("info", format!("loading {}", path.display()));
    let usage_path = path.parent().map(|p| p.join("expert-usage.bin")).unwrap_or_else(|| PathBuf::from("expert-usage.bin"));
    let gf = gguf::Gguf::open(&path).map_err(|e| load_fail(&path, "GGUF header read", &e))?;
    let tok = tokenizer::Tokenizer::from_gguf(&gf).map_err(|e| load_fail(&path, "tokenizer build", &e))?;
    let model = Arc::new(model::Model::load(Path::new(&path), threads).map_err(|e| load_fail(&path, "weight load", &e))?);
    let floor = min_viable_vram(&model, context);
    let (gpu, active, offload) = match gpu_entry() {
        Err((mode, reason)) => (None, false, OffloadPlan { mode, reason, min_viable_vram: floor }),
        Ok(dev) => match preflight_skip(floor) {
            Some(reason) => (None, false, OffloadPlan { mode: OffloadMode::PartialOffload, reason, min_viable_vram: floor }),
            None => match load_vulkan(&model, dev, tdir.as_deref(), context, &usage_path, floor) {
                Ok((st, act)) => (Some(st), act, OffloadPlan { mode: OffloadMode::Vulkan, reason: "weights resident in VRAM".to_string(), min_viable_vram: floor }),
                Err(reason) => (None, false, OffloadPlan { mode: OffloadMode::PartialOffload, reason, min_viable_vram: floor }),
            },
        },
    };
    let seq_cap = gpu.as_ref().map(|st| st.model.bank_count()).unwrap_or_else(max_batch);
    ipc::log("info", format!("continuous batching: up to {seq_cap} sequence(s) at once"));
    let prefill = plan_prefill(CudaFirst::from_env(), gpu.is_some());
    log_offload(&offload, &prefill);
    Ok((Engine { model, gpu: std::sync::Mutex::new(gpu), tok, usage_path, turbo: active, seq_cap, prefill, offload }, used))
}

// ---- CUDA-first dense prefill GEMM ------------------------------------------------------
//
// Every diaglog line in this section uses scope `cuda_prefill`.
// `LMX_CUDA` picks the policy. `auto` (default) tries CUDA when `cuda::available()`. `on` does
// the same, but logs at error level when CUDA cannot be used. `off` never tries CUDA. Every
// policy degrades to the existing path (Vulkan when a GPU model is loaded, otherwise CPU).
// Nothing here fails a request. Without the `cuda` cargo feature, planning is silent and the
// route is always the fallback, so the default build behaves as before.
//
// NOT WIRED YET: no dense GEMM calls `prefill_gemm_first`. The prefill matmuls run inside
// `GpuModel::forward_batch` (gmodel.rs, Vulkan, device-resident buffers), and `cuda::prefill_gemm`
// takes host slices. Wiring needs a GEMM-level hook in gmodel.rs/gpu.rs, which this section does
// not touch. Only the plan, the load-time probe, and the dispatcher exist.

const CUDA_SCOPE: &str = "cuda_prefill";

/// `LMX_CUDA` policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaFirst {
    Off,
    On,
    Auto,
}

impl CudaFirst {
    /// Parses an `LMX_CUDA` value. Unset, empty and `auto` give `Auto`. Any other unknown value
    /// is returned as `Err` with its trimmed text.
    pub fn parse(raw: Option<&str>) -> Result<CudaFirst, String> {
        let s = raw.unwrap_or("").trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            Ok(CudaFirst::Auto)
        } else if s.eq_ignore_ascii_case("on") {
            Ok(CudaFirst::On)
        } else if s.eq_ignore_ascii_case("off") {
            Ok(CudaFirst::Off)
        } else {
            Err(s.to_string())
        }
    }

    /// Reads `LMX_CUDA`. An unknown value is logged and treated as `auto`.
    pub fn from_env() -> CudaFirst {
        let raw = std::env::var("LMX_CUDA").ok();
        CudaFirst::parse(raw.as_deref()).unwrap_or_else(|bad| {
            diaglog::log(
                "error",
                CUDA_SCOPE,
                format!("LMX_CUDA={bad:?} is not off, on or auto; using auto"),
                Json::Null,
            );
            CudaFirst::Auto
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CudaFirst::Off => "off",
            CudaFirst::On => "on",
            CudaFirst::Auto => "auto",
        }
    }
}

/// Where dense prefill GEMMs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillRoute {
    Cuda,
    /// The existing path: Vulkan when a GPU model is loaded, otherwise CPU.
    Fallback,
}

impl PrefillRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            PrefillRoute::Cuda => "cuda",
            PrefillRoute::Fallback => "fallback",
        }
    }
}

/// The route chosen for one loaded model. Stored on `Engine`.
#[derive(Clone, Debug)]
#[allow(dead_code)] // policy and reason are read once a dense GEMM hook exists
pub struct PrefillPlan {
    pub route: PrefillRoute,
    pub policy: CudaFirst,
    /// Name of the existing path that serves `Fallback`: "vulkan" or "cpu".
    pub fallback: &'static str,
    /// Why this route was chosen. Same text as the diaglog line.
    pub reason: String,
}

/// Set by the first failing CUDA call in this process. Later calls go straight to the fallback,
/// so a broken driver logs once instead of once per matmul.
static CUDA_TRIPPED: AtomicBool = AtomicBool::new(false);

/// Free VRAM in bytes on the primary GPU, from the load-time hardware probe. `None` when the
/// driver does not report usage (VK_EXT_memory_budget missing).
fn free_vram_bytes() -> Option<u64> {
    let probe = crate::hw::probe();
    let (budget, used, heap) = probe.primary_gpu().map(|g| (g.vram_budget_bytes, g.vram_used_bytes, g.vram_bytes))?;
    let cap = budget.filter(|b| *b > 0).unwrap_or(heap);
    used.map(|u| cap.saturating_sub(u))
}

/// Below this much free VRAM the CUDA route is skipped; dense prefill stays on the fallback path.
const VRAM_FLOOR_BYTES: u64 = 1 << 30;

/// Chooses the prefill route for a model that was just loaded, and logs the choice.
/// `gpu_loaded` tells whether a Vulkan GPU model is active. It only names the fallback.
#[allow(dead_code)] // integration pending, see the NOT WIRED YET note above
pub fn plan_prefill(policy: CudaFirst, gpu_loaded: bool) -> PrefillPlan {
    let fallback = if gpu_loaded { "vulkan" } else { "cpu" };
    if !cfg!(feature = "cuda") {
        // Default build: nothing to decide and nothing to log.
        return PrefillPlan {
            route: PrefillRoute::Fallback,
            policy,
            fallback,
            reason: "cuda feature not compiled in".to_string(),
        };
    }
    let (route, reason, level) = if policy == CudaFirst::Off {
        (PrefillRoute::Fallback, "LMX_CUDA=off".to_string(), "info")
    } else if CUDA_TRIPPED.load(Ordering::Relaxed) {
        (
            PrefillRoute::Fallback,
            "disabled for this process after an earlier CUDA error".to_string(),
            "info",
        )
    } else if let Some(free) = free_vram_bytes().filter(|f| *f < VRAM_FLOOR_BYTES) {
        (
            PrefillRoute::Fallback,
            format!("free VRAM {:.2} GB below 1 GB floor", free as f64 / 1e9),
            "warn",
        )
    } else if !cuda::available() {
        let level = if policy == CudaFirst::On {
            "error"
        } else {
            "info"
        };
        (
            PrefillRoute::Fallback,
            "no usable CUDA device or cuBLAS on this host".to_string(),
            level,
        )
    } else {
        match cuda_probe() {
            Ok(()) => (
                PrefillRoute::Cuda,
                format!("CUDA device ready, LMX_CUDA={}", policy.as_str()),
                "info",
            ),
            Err(e) => (
                PrefillRoute::Fallback,
                format!("CUDA probe failed: {e}"),
                "error",
            ),
        }
    };
    diaglog::log(
        level,
        CUDA_SCOPE,
        format!(
            "prefill route={} fallback={}: {reason}",
            route.as_str(),
            fallback
        ),
        Json::obj()
            .set("policy", policy.as_str())
            .set("route", route.as_str())
            .set("fallback", fallback),
    );
    PrefillPlan {
        route,
        policy,
        fallback,
        reason,
    }
}

/// One 3x5x4 GEMM on the device, checked against a CPU reference. This proves the device, the
/// cuBLAS handle and the row-major layout work before the route is trusted. Returns the exact error text.
fn cuda_probe() -> Result<(), String> {
    let (m, n, k) = (3usize, 5usize, 4usize);
    let (alpha, beta) = (1.5f32, 0.5f32);
    let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.25 - 1.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32 * 0.5 - 1.5).collect();
    let c0 = vec![0.25f32; m * n];
    let mut got = c0.clone();
    cuda::prefill_gemm(m, n, k, alpha, &a, &b, beta, &mut got).map_err(|e| e.to_string())?;
    for i in 0..m {
        for j in 0..n {
            let dot: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            let want = alpha * dot + beta * c0[i * n + j];
            let have = got[i * n + j];
            if (have - want).abs() > 1e-3 * (1.0 + want.abs()) {
                return Err(format!(
                    "result mismatch at [{i},{j}]: device {have}, cpu {want}"
                ));
            }
        }
    }
    Ok(())
}

/// Dense prefill GEMM, CUDA first, with the contract of `cuda::prefill_gemm`: row-major
/// `C = alpha * A * B + beta * C`. `fallback` must compute the same result into `c` through the
/// existing path. It runs when the plan routes to `Fallback`, or when this CUDA call fails. A failed
/// CUDA call leaves `c` untouched. Every CUDA failure is logged with its exact error, and CUDA stays
/// disabled for the rest of the process. Only the fallback's error is ever returned.
#[allow(clippy::too_many_arguments, dead_code)] // integration pending, see the NOT WIRED YET note above
pub fn prefill_gemm_first(
    plan: &PrefillPlan,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
    fallback: impl FnOnce(&mut [f32]) -> Result<(), String>,
) -> Result<(), String> {
    if plan.route == PrefillRoute::Cuda && !CUDA_TRIPPED.load(Ordering::Relaxed) {
        match cuda::prefill_gemm(m, n, k, alpha, a, b, beta, c) {
            Ok(()) => return Ok(()),
            Err(e) => {
                CUDA_TRIPPED.store(true, Ordering::Relaxed);
                diaglog::log(
                    "error",
                    CUDA_SCOPE,
                    format!("gemm {m}x{n}x{k} failed, using {}: {e}", plan.fallback),
                    Json::obj()
                        .set("m", m)
                        .set("n", n)
                        .set("k", k)
                        .set("error", e.to_string())
                        .set("fallback", plan.fallback),
                );
            }
        }
    }
    fallback(c)
}

static MULTIROW_NOTED: AtomicBool = AtomicBool::new(false);

/// `model::Model::dense_prefill_mm` needs a multi-row batch, and the CPU prefill path
/// (`run`, no GPU model) feeds one token per forward. So the CUDA dense route cannot take
/// effect there. This only logs, once per process, and changes no behavior. Scope `cuda_model`.
fn note_multirow_unavailable(plan: &PrefillPlan) {
    if plan.route != PrefillRoute::Cuda {
        return;
    }
    if !MULTIROW_NOTED.swap(true, Ordering::Relaxed) {
        diaglog::log(
            "info",
            "cuda_model",
            "multi-row prefill not available: CPU prefill is per-token, dense_prefill_mm not called",
            Json::Null,
        );
    }
}

#[cfg(test)]
mod cuda_prefill_tests {
    use super::*;

    fn plan(route: PrefillRoute) -> PrefillPlan {
        PrefillPlan {
            route,
            policy: CudaFirst::Auto,
            fallback: "cpu",
            reason: String::new(),
        }
    }

    #[test]
    fn lmx_cuda_values_parse() {
        assert_eq!(CudaFirst::parse(None), Ok(CudaFirst::Auto));
        assert_eq!(CudaFirst::parse(Some("")), Ok(CudaFirst::Auto));
        assert_eq!(CudaFirst::parse(Some(" Auto ")), Ok(CudaFirst::Auto));
        assert_eq!(CudaFirst::parse(Some("ON")), Ok(CudaFirst::On));
        assert_eq!(CudaFirst::parse(Some("off")), Ok(CudaFirst::Off));
        assert_eq!(CudaFirst::parse(Some("maybe")), Err("maybe".to_string()));
    }

    #[test]
    fn fallback_route_runs_fallback_and_returns_its_error() {
        let (a, b) = ([1.0f32, 2.0], [3.0f32, 4.0]);
        let mut c = [0.0f32];
        prefill_gemm_first(
            &plan(PrefillRoute::Fallback),
            1,
            1,
            2,
            1.0,
            &a,
            &b,
            0.0,
            &mut c,
            |c| {
                c[0] = 11.0;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(c[0], 11.0);
        let err = prefill_gemm_first(
            &plan(PrefillRoute::Fallback),
            1,
            1,
            2,
            1.0,
            &a,
            &b,
            0.0,
            &mut c,
            |_| Err("boom".to_string()),
        );
        assert_eq!(err, Err("boom".to_string()));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn default_build_plans_fallback_silently() {
        for policy in [CudaFirst::Off, CudaFirst::On, CudaFirst::Auto] {
            let p = plan_prefill(policy, true);
            assert_eq!(p.route, PrefillRoute::Fallback);
            assert_eq!(p.fallback, "vulkan");
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_failure_falls_back_without_touching_c() {
        // The feature-off stub always fails, which exercises the failure path. The stub also
        // leaves c alone, so the fallback sees the original values.
        let (a, b) = ([1.0f32, 2.0], [3.0f32, 4.0]);
        let mut c = [5.0f32];
        prefill_gemm_first(
            &plan(PrefillRoute::Cuda),
            1,
            1,
            2,
            1.0,
            &a,
            &b,
            1.0,
            &mut c,
            |c| {
                c[0] += 11.0;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(c[0], 16.0);
        assert!(CUDA_TRIPPED.load(Ordering::Relaxed));
    }
}
pub const PREFILL_SWAPS_PER_TOKEN: usize = 4;
const LFM_QUICK_THINK: usize = 160;

#[derive(Clone)]
pub struct GenParams {
    pub effort: Effort,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub think_limit: usize,
    pub no_tools: bool,
    pub act_first: bool,
    pub copy_ahead: bool,
}

impl GenParams {
    pub fn for_effort(effort: Effort, max_tokens: usize) -> GenParams {
        if effort == Effort::Off {
            GenParams { effort, temp: 0.7, top_k: 20, top_p: 0.8, max_tokens, think_limit: 0, no_tools: false, act_first: false, copy_ahead: false }
        } else {
            GenParams { effort, temp: 1.0, top_k: 20, top_p: 0.95, max_tokens, think_limit: 0, no_tools: false, act_first: false, copy_ahead: false }
        }
    }
}

fn run(gpu: &mut Option<GpuState>, cpu: &model::Model, s: &mut model::Session, ts: &[u32], want: bool, swaps: usize) -> Option<Vec<f32>> {
    match gpu.as_mut() {
        Some(st) => st.feed(ts, want, swaps).unwrap_or_else(|e| {
            ipc::log("error", format!("GPU forward failed: {e}"));
            None
        }),
        None => {
            let mut r = None;
            for (i, &t) in ts.iter().enumerate() {
                r = cpu.forward(s, t, want && i + 1 == ts.len());
            }
            r
        }
    }
}

pub enum AgentMsg {
    Decision { call: String, allow: bool, always: bool },
    Output { call: String, ok: bool, text: String, title: Option<String>, model: Option<String>, path: Option<String>, added: usize, removed: usize },
    Answer { call: String, text: String },
}

impl AgentMsg {
    fn call(&self) -> &str {
        match self {
            AgentMsg::Decision { call, .. } | AgentMsg::Output { call, .. } | AgentMsg::Answer { call, .. } => call,
        }
    }
}

struct Turn {
    text: String,
    reasoning: String,
    calls: Vec<tokenizer::ToolCall>,
    n: usize,
    cancelled: bool,
    full: bool,
    prompt: usize,
    reused: usize,
    ttft_ms: f64,
    secs: f64,
}

fn seen_before(all: &[u32], most: usize) -> Vec<u32> {
    let n = all.len();
    for len in [4usize, 3, 2] {
        if n <= len {
            continue;
        }
        let tail = &all[n - len..];
        if let Some(j) = (0..n - len).rev().find(|&j| &all[j..j + len] == tail) {
            return all[j + len..(j + len + most).min(n)].to_vec();
        }
    }
    Vec::new()
}

/// Free VRAM below which only one sequence bank is allocated, so the expert cache keeps the rest.
const BATCH_FREE_1_BYTES: u64 = 1 << 30;
/// Free VRAM needed before the max-speed preset allows four sequence banks.
const BATCH_FREE_MAX_SPEED_BYTES: u64 = 4 << 30;

/// Largest number of chat turns that run at once. The GPU keeps one sequence bank per slot. MLA
/// models keep one bank, so they get one slot. `LMX_MAX_BATCH` (1..=8) overrides the automatic
/// choice. The choice is made once, on first use, and logged to diaglog scope `batch_sched`.
pub fn max_batch() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let (cap, reason) = batch_cap_decision();
        diaglog::log("info", "batch_sched", format!("batch cap {cap}: {reason}"), Json::obj().set("cap", cap));
        cap
    })
}

/// The batch cap and why. Rules, in order:
/// - LMX_MAX_BATCH set and numeric: use it, clamped to 1..=8.
/// - free VRAM unknown: 2 (the old default).
/// - free < 1 GiB: 1. Free < 2 GiB: 2.
/// - max-speed preset and free >= 4 GiB: 4. Otherwise: 2.
fn batch_cap_decision() -> (usize, String) {
    if let Some(v) = std::env::var("LMX_MAX_BATCH").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return (v.clamp(1, 8), format!("LMX_MAX_BATCH={v}"));
    }
    let Some(free) = free_vram_bytes() else {
        return (2, "free VRAM unknown, default 2".to_string());
    };
    let gib = free as f64 / (1u64 << 30) as f64;
    if free < BATCH_FREE_1_BYTES {
        (1, format!("free VRAM {gib:.2} GiB below 1 GiB"))
    } else if free < 2 << 30 {
        (2, format!("free VRAM {gib:.2} GiB below 2 GiB"))
    } else if free >= BATCH_FREE_MAX_SPEED_BYTES && crate::tuner::env_knobs().max_speed {
        (4, format!("max-speed preset, free VRAM {gib:.2} GiB"))
    } else {
        (2, format!("free VRAM {gib:.2} GiB"))
    }
}

// ---- Continuous batching ---------------------------------------------------------------------
//
// A chat turn is a `Job`, a resumable state machine. Each `Job::step` does ONE unit of GPU work:
// Start (claim a sequence bank, reuse the longest cached prefix, queue the prefill), one prefill
// chunk, the base snapshot, the final snapshot with the first logits, the sampler setup, or one
// generated token (a speculative step when the drafter is on). Between steps a job holds no GPU
// lock, so other turns run in between.
//
// The scheduler is process-wide (`SCHED`):
// - admit: turns enter FIFO. At most `Engine::seq_cap` run at once. That is the number of
//   sequence banks on the GPU, so an admitted turn can always claim one.
// - claim / claimed_by: an admitted turn claims its bank in its first step. Bank picking never
//   hands a claimed bank to another turn, or to prime and pc_prime.
// - step_begin / step_end: one GPU step at a time. Ready turns are granted round-robin in
//   admission order, starting after the last granted turn, so two turns alternate token by
//   token. A turn cancelled while it waits leaves at once. With one turn the grant is immediate
//   and the path is the single-request path, split into steps.
// - exclusive: prime and pc_prime run a whole prefill on the GPU. They block new grants and wait
//   for the step in flight, so no turn sees its bank change under it.
//
// Per sequence on the GPU: the `SeqBank` in gmodel.rs (recurrent state, snapshots, KV page tables,
// block index keys, checkpoints), and the prefix contexts parked in `GpuState`.
// Shared: expert weights, the expert slot pool (KV pages included, owned per bank), the expert
// swap pipeline and usage counters, and the drafter. The drafter state is only a speculation
// hint, and every draft is verified by the target model, so sharing it can lower the acceptance
// rate but cannot change the output.
//
// Not done: one GPU dispatch that carries token rows from several sequences. Attention and the
// recurrent layers still run per sequence, so steps interleave rather than fuse.

/// A turn waiting for a slot. `warm` is its reusable prefix length on the best bank when it queued.
struct Waiter {
    id: u64,
    warm: usize,
    since: std::time::Instant,
}

/// A waiter older than this is served in arrival order, whatever its warmth. Keeps cold turns from starving.
const WARM_GRACE: std::time::Duration = std::time::Duration::from_millis(1500);

struct SchedState {
    next: u64,
    queue: std::collections::VecDeque<Waiter>,
    active: Vec<u64>,
    ready: Vec<u64>,
    last: u64,
    stepping: bool,
    exclusive: bool,
    banks: Vec<(u64, usize)>,
}

static SCHED: std::sync::Mutex<SchedState> = std::sync::Mutex::new(SchedState {
    next: 1,
    queue: std::collections::VecDeque::new(),
    active: Vec::new(),
    ready: Vec::new(),
    last: 0,
    stepping: false,
    exclusive: false,
    banks: Vec::new(),
});
static SCHED_CV: std::sync::Condvar = std::sync::Condvar::new();

fn sched() -> std::sync::MutexGuard<'static, SchedState> {
    SCHED.lock().unwrap_or_else(|e| e.into_inner())
}

fn sched_wait(g: std::sync::MutexGuard<'static, SchedState>) -> std::sync::MutexGuard<'static, SchedState> {
    match SCHED_CV.wait_timeout(g, std::time::Duration::from_millis(50)) {
        Ok((g, _)) => g,
        Err(e) => e.into_inner().0,
    }
}

/// The waiter to admit next. A young waiter with a reusable prefix goes first, the one with the
/// longest prefix (ties: earliest arrival). Otherwise, and once the oldest waiter has aged past
/// `WARM_GRACE`, the oldest waiter goes first.
fn next_admit(q: &std::collections::VecDeque<Waiter>) -> Option<u64> {
    let front = q.front()?;
    let now = std::time::Instant::now();
    if now.duration_since(front.since) >= WARM_GRACE {
        return Some(front.id);
    }
    q.iter()
        .filter(|w| w.warm > 0 && now.duration_since(w.since) < WARM_GRACE)
        .max_by_key(|w| (w.warm, std::cmp::Reverse(w.since)))
        .map(|w| w.id)
        .or(Some(front.id))
}

/// Waits for a slot. `warm` ranks the turn against other waiters (0 = cold). Returns None if the
/// turn was cancelled while it queued.
fn admit(cancel: &AtomicBool, cap: usize, warm: usize) -> Option<u64> {
    let mut s = sched();
    let id = s.next;
    s.next += 1;
    s.queue.push_back(Waiter { id, warm, since: std::time::Instant::now() });
    loop {
        if s.active.len() < cap.max(1) && next_admit(&s.queue) == Some(id) {
            let older = s.queue.front().map(|w| w.id).filter(|&f| f != id);
            s.queue.retain(|w| w.id != id);
            s.active.push(id);
            let depth = s.queue.len();
            drop(s);
            if let Some(cold) = older {
                diaglog::log(
                    "info",
                    "batch_sched",
                    format!("admit seq {id} (reusable prefix {warm} tokens) ahead of older waiter {cold}"),
                    Json::obj().set("seq", id).set("warm_tokens", warm).set("waiting", depth),
                );
            }
            return Some(id);
        }
        if cancel.load(Ordering::Relaxed) {
            s.queue.retain(|w| w.id != id);
            SCHED_CV.notify_all();
            return None;
        }
        s = sched_wait(s);
    }
}

/// Removes a finished turn from the scheduler and releases its bank claim.
fn leave(id: u64) {
    let mut s = sched();
    s.active.retain(|&a| a != id);
    s.ready.retain(|&r| r != id);
    s.banks.retain(|e| e.0 != id);
    SCHED_CV.notify_all();
}

struct Admission(u64);

impl Drop for Admission {
    fn drop(&mut self) {
        leave(self.0);
    }
}

fn claim(seq: u64, bank: usize) {
    sched().banks.push((seq, bank));
}

/// Banks claimed by turns other than `seq`.
fn claimed_by(seq: u64) -> Vec<usize> {
    sched().banks.iter().filter(|e| e.0 != seq).map(|e| e.1).collect()
}

/// The turn that gets the next step: the first ready turn after the last granted one.
fn next_ready(s: &SchedState) -> Option<u64> {
    let n = s.active.len();
    if n == 0 {
        return None;
    }
    let start = s.active.iter().position(|&a| a == s.last).map(|p| p + 1).unwrap_or(0);
    (0..n).map(|k| s.active[(start + k) % n]).find(|a| s.ready.contains(a))
}

/// Blocks until it is `id`'s turn to run one GPU step. Returns false if cancelled meanwhile.
fn step_begin(id: u64, cancel: &AtomicBool) -> bool {
    let mut s = sched();
    s.ready.push(id);
    loop {
        if cancel.load(Ordering::Relaxed) {
            s.ready.retain(|&r| r != id);
            SCHED_CV.notify_all();
            return false;
        }
        if !s.stepping && !s.exclusive && next_ready(&s) == Some(id) {
            s.ready.retain(|&r| r != id);
            s.stepping = true;
            s.last = id;
            return true;
        }
        s = sched_wait(s);
    }
}

fn step_end() {
    let mut s = sched();
    s.stepping = false;
    SCHED_CV.notify_all();
}

/// Ends a step when dropped, including on early return.
struct StepEnd;

impl Drop for StepEnd {
    fn drop(&mut self) {
        step_end();
    }
}

/// Runs `f` with the GPU to itself: waits for the step in flight, keeps new steps out, and hands
/// `f` the banks that running turns own. `prime` and `pc_prime` use it.
fn exclusive<T>(f: impl FnOnce(&[usize]) -> T) -> T {
    {
        let mut s = sched();
        while s.exclusive {
            s = sched_wait(s);
        }
        s.exclusive = true;
        while s.stepping {
            s = sched_wait(s);
        }
    }
    struct End;
    impl Drop for End {
        fn drop(&mut self) {
            let mut s = sched();
            s.exclusive = false;
            SCHED_CV.notify_all();
        }
    }
    let _end = End;
    let claimed = claimed_by(0);
    f(&claimed)
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Start,
    Prefill,
    Mark,
    Setup,
    Gen,
    Over,
}

#[derive(PartialEq)]
enum Flow {
    Continue,
    Done,
}

enum Pre {
    Chunk(usize, usize),
    Base,
}

fn pick_tok(bans: &[u32], params: &GenParams, lg: &[f32], rng: &mut u64) -> u32 {
    if bans.iter().all(|&b| b as usize >= lg.len()) {
        return model::sample(lg, params.temp, params.top_k, params.top_p, rng);
    }
    let mut v = lg.to_vec();
    for &b in bans {
        if (b as usize) < v.len() {
            v[b as usize] = f32::NEG_INFINITY;
        }
    }
    model::sample(&v, params.temp, params.top_k, params.top_p, rng)
}

/// One chat turn, resumable between GPU steps. The phases map onto the single-request path:
/// `start` is its prefix reuse and prefill set-up, `gen_step` is its token loop, and `finish` is
/// its epilogue (flush, tool-call parsing, the turn record).
struct Job<'a> {
    id: &'a str,
    ids: &'a [u32],
    params: &'a GenParams,
    cancel: &'a AtomicBool,
    base_len: usize,
    seq: u64,
    start: Instant,
    first: Instant,
    bank: Option<usize>,
    cpu: model::Session,
    out: Out<'a>,
    stops: Vec<u32>,
    bans: Vec<u32>,
    phase: Phase,
    pre: std::collections::VecDeque<Pre>,
    cancelled: bool,
    reused: usize,
    max_tokens: usize,
    logits: Option<Vec<f32>>,
    ttft_ms: f64,
    rng: u64,
    think_limit: usize,
    think_cut: Option<u32>,
    has_df: bool,
    ema: f32,
    cool: usize,
    rate_s: f64,
    rate_p: f64,
    tries: usize,
    next: Option<u32>,
    written: Vec<u32>,
}

impl<'a> Job<'a> {
    fn new(engine: &'a Engine, id: &'a str, ids: &'a [u32], params: &'a GenParams, cancel: &'a AtomicBool, base_len: usize, seq: u64) -> Job<'a> {
        let tok = &engine.tok;
        let start = Instant::now();
        let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>", "<|user|>", "<|observation|>", "<turn|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
        let gemma = tok.style == tokenizer::ChatStyle::Gemma;
        let think_end = if gemma { tok.special("<channel|>") } else { tok.special("</think>") };
        let out = Out {
            id,
            tok,
            dec: StreamDecoder::default(),
            pending: String::new(),
            pending_n: 0,
            n: 0,
            thinking: params.effort != Effort::Off && think_end.is_some() && !matches!(tok.style, tokenizer::ChatStyle::QwenPlain | tokenizer::ChatStyle::Harmony | tokenizer::ChatStyle::ThinkPlain | tokenizer::ChatStyle::Gemma),
            think_end,
            think_start: if gemma { tok.special("<|channel>") } else { tok.special("<think>") },
            skip_line: false,
            call_sent: 0,
            harmony: if tok.style == tokenizer::ChatStyle::Harmony { ["<|channel|>", "<|message|>", "<|end|>", "<|start|>"].iter().map(|s| tok.special(s)).collect::<Option<Vec<u32>>>().map(|v| [v[0], v[1], v[2], v[3]]) } else { None },
            hmode: 1,
            hchan: String::new(),
            last_flush: Instant::now(),
            raw: String::new(),
            reasoning: String::new(),
            think_n: 0,
            call: None,
            calls: Vec::new(),
            tc: if tok.lfm_tools { (tok.special("<|tool_call_start|>"), tok.special("<|tool_call_end|>")) } else { (tok.special("<tool_call>"), tok.special("</tool_call>")) },
            lfm: tok.lfm_tools,
        };
        let mut bans: Vec<u32> = Vec::new();
        if params.effort == Effort::Off && tok.style == tokenizer::ChatStyle::ThinkPlain && !tok.lfm_tools {
            bans.extend(tok.special("<think>"));
        }
        if params.no_tools {
            bans.extend(tok.special("<tool_call>"));
            bans.extend(tok.special("<|tool_call_start|>"));
        }
        Job {
            id,
            ids,
            params,
            cancel,
            base_len,
            seq,
            start,
            first: start,
            bank: None,
            cpu: engine.model.session(),
            out,
            stops,
            bans,
            phase: Phase::Start,
            pre: std::collections::VecDeque::new(),
            cancelled: false,
            reused: 0,
            max_tokens: 0,
            logits: None,
            ttft_ms: 0.0,
            rng: 0,
            think_limit: 0,
            think_cut: None,
            has_df: false,
            ema: 3.0,
            cool: 0,
            rate_s: 0.0,
            rate_p: 0.0,
            tries: 0,
            next: None,
            written: Vec::new(),
        }
    }

    /// Performs one unit of work. Returns Done when the turn has finished.
    fn step(&mut self, engine: &Engine, gpu: &mut Option<GpuState>) -> Result<Flow, String> {
        if let (Some(st), Some(b)) = (gpu.as_mut(), self.bank) {
            st.select(b);
        }
        let flow = match self.phase {
            Phase::Start => {
                self.start(gpu)?;
                Flow::Continue
            }
            Phase::Prefill => self.prefill_step(engine, gpu),
            Phase::Mark => {
                self.mark_step(engine, gpu);
                Flow::Continue
            }
            Phase::Setup => {
                self.setup_step(engine, gpu);
                Flow::Continue
            }
            Phase::Gen => self.gen_step(engine, gpu)?,
            Phase::Over => Flow::Done,
        };
        if flow == Flow::Done {
            if let Some(st) = gpu.as_mut() {
                if let Some(r) = st.model.g.prof_report() {
                    ipc::log("info", r);
                }
            }
        }
        Ok(flow)
    }

    /// Context check, bank claim, prefix reuse, and the prefill queue.
    fn start(&mut self, gpu: &mut Option<GpuState>) -> Result<(), String> {
        let ids = self.ids;
        let max_t = gpu.as_ref().map(|st| st.model.max_t);
        if let Some(limit) = max_t {
            if ids.len() + 16 > limit {
                return Err(format!("This chat is {} tokens long, which is more than the context length of {} tokens. Compact the chat, raise the context length, or start a new chat.", ids.len(), limit));
            }
        }
        self.max_tokens = self.params.max_tokens.min(max_t.map(|m| m.saturating_sub(ids.len() + 8)).unwrap_or(usize::MAX));
        if let Some(st) = gpu.as_mut() {
            let claimed = claimed_by(self.seq);
            let Some(b) = st.pick(ids, &claimed) else { return Err("no free sequence bank on the GPU".into()) };
            st.select(b);
            st.touch(b);
            claim(self.seq, b);
            self.bank = Some(b);
        }
        let reused = match gpu.as_mut() {
            Some(st) => st.prepare(ids).unwrap_or_else(|e| {
                ipc::log("error", format!("GPU session failed: {e}"));
                0
            }),
            None => 0,
        };
        self.reused = reused;
        ipc::send(&Json::obj().set("type", "gen_start").set("id", self.id).set("prompt_tokens", ids.len()).set("prefilled_tokens", reused));
        let chunk = gpu.as_ref().map(|st| st.model.prefill_chunk()).unwrap_or(1);
        let end = ids.len() - 1;
        let split = if self.base_len > reused && self.base_len <= end && gpu.as_ref().map(|st| !st.has_base(&ids[..self.base_len])).unwrap_or(false) { self.base_len } else { reused };
        for (a, b) in [(reused, split), (split, end)] {
            let mut at = a;
            while at < b {
                let to = (at + chunk).min(b);
                self.pre.push_back(Pre::Chunk(at, to));
                at = to;
            }
            if a == reused && split > reused {
                self.pre.push_back(Pre::Base);
            }
        }
        self.phase = Phase::Prefill;
        Ok(())
    }

    fn prefill_step(&mut self, engine: &Engine, gpu: &mut Option<GpuState>) -> Flow {
        if self.cancel.load(Ordering::Relaxed) {
            self.cancelled = true;
            self.pre.clear();
            self.phase = Phase::Over;
            return Flow::Continue;
        }
        match self.pre.pop_front() {
            Some(Pre::Chunk(a, b)) => {
                // CUDA-first integration point, NOT WIRED: this chunk runs the Vulkan forward
                // (gmodel.rs forward_batch). Dense GEMMs should go through `prefill_gemm_first`
                // with `engine.prefill` once gmodel.rs exposes a GEMM-level hook. Skipped: the
                // per-GEMM CUDA route (see `plan_prefill`). Scope: `cuda_prefill`.
                if gpu.is_none() {
                    note_multirow_unavailable(&engine.prefill);
                }
                run(gpu, &engine.model, &mut self.cpu, &self.ids[a..b], false, PREFILL_SWAPS_PER_TOKEN * (b - a));
            }
            Some(Pre::Base) => {
                if let Some(st) = gpu.as_mut() {
                    if let Err(e) = st.mark_base() {
                        ipc::log("error", format!("GPU base snapshot failed: {e}"));
                    }
                }
            }
            None => {
                // Prefill complete: if the route was CUDA, reset its per-prefill route tracking.
                if engine.prefill.route == PrefillRoute::Cuda {
                    crate::gpu::cuda_gemm_prefill_end();
                }
                self.phase = Phase::Mark;
            }
        }
        Flow::Continue
    }

    fn mark_step(&mut self, engine: &Engine, gpu: &mut Option<GpuState>) {
        if let Some(st) = gpu.as_mut() {
            if let Err(e) = st.mark() {
                ipc::log("error", format!("GPU snapshot failed: {e}"));
            }
        }
        let last = self.ids.len() - 1;
        self.logits = run(gpu, &engine.model, &mut self.cpu, &self.ids[last..], true, 3);
        self.ttft_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        self.phase = Phase::Setup;
    }

    /// Sampler and token-loop state, the first token, and the speculative-decoding flags.
    fn setup_step(&mut self, engine: &Engine, gpu: &mut Option<GpuState>) {
        let tok = &engine.tok;
        let params = self.params;
        self.first = Instant::now();
        let mut rng = (self.start.elapsed().as_nanos() as u64) ^ 0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 32;
        let has_df = gpu.as_ref().map(|st| st.model.drafter.is_some()).unwrap_or(false);
        self.cool = if has_df { 3 } else { 0 };
        self.ema = 3.0;
        self.has_df = has_df && !params.no_tools;
        let think_limit = if tok.lfm_tools && params.effort == Effort::Off {
            if params.think_limit == 0 {
                LFM_QUICK_THINK
            } else {
                params.think_limit.min(LFM_QUICK_THINK)
            }
        } else {
            params.think_limit
        };
        self.think_limit = think_limit;
        self.think_cut = if self.out.harmony.is_none() && think_limit > 0 { self.out.think_end } else { None };
        self.next = self.logits.as_ref().map(|lg| pick_tok(&self.bans, params, lg, &mut rng));
        if let (true, true, Some(tc)) = (params.act_first, self.next.is_some(), self.out.tc.0) {
            let mut lead = vec![tc];
            if !self.out.lfm {
                lead.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
            }
            let end = lead.pop();
            if !lead.is_empty() {
                for &t in &lead {
                    self.out.push(t);
                }
                run(gpu, &engine.model, &mut self.cpu, &lead, false, 3);
            }
            self.next = end;
        }
        self.written = if params.copy_ahead && self.has_df { self.ids.to_vec() } else { Vec::new() };
        if let (false, Some(tc)) = (self.written.is_empty(), self.out.call.as_ref().and(self.out.tc.0)) {
            self.written.push(tc);
            if !self.out.lfm {
                self.written.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
                self.written.pop();
            }
        }
        self.rng = rng;
        self.phase = Phase::Gen;
    }

    /// One iteration of the token loop: a plain step, a speculative step, or a guess check.
    fn gen_step(&mut self, engine: &Engine, gpu: &mut Option<GpuState>) -> Result<Flow, String> {
        let max_tokens = self.max_tokens;
        if self.cancelled || self.out.n >= max_tokens {
            return Ok(Flow::Done);
        }
        let Some(mut t) = self.next else { return Ok(Flow::Done) };
        if let Some(te) = self.think_cut {
            if self.out.thinking && self.out.think_n >= self.think_limit {
                t = te;
            }
        }
        if self.stops.contains(&t) {
            return Ok(Flow::Done);
        }
        self.out.push(t);
        if self.cancel.load(Ordering::Relaxed) {
            self.cancelled = true;
            return Ok(Flow::Done);
        }
        let left = max_tokens - self.out.n;
        if left == 0 {
            return Ok(Flow::Done);
        }
        if !self.written.is_empty() {
            self.written.push(t);
            let guess = if self.out.call.is_some() { seen_before(&self.written, left.min(7)) } else { Vec::new() };
            if guess.len() >= 2 {
                let st = gpu.as_mut().ok_or("no GPU session")?;
                match st.check(t, &guess, self.params, &mut self.rng) {
                    Ok((acc, nt)) => {
                        for &a in &acc {
                            if self.stops.contains(&a) {
                                return Ok(Flow::Done);
                            }
                            self.out.push(a);
                            self.written.push(a);
                        }
                        self.next = Some(nt);
                    }
                    Err(e) => {
                        ipc::log("error", format!("GPU forward failed: {e}"));
                        self.next = None;
                    }
                }
                return Ok(Flow::Continue);
            }
        }
        if self.has_df && self.cool == 0 {
            let k = (if self.ema > 4.0 {
                7
            } else if self.ema > 2.5 {
                5
            } else if self.ema > 1.2 {
                3
            } else {
                2
            })
            .min(left);
            let st = gpu.as_mut().ok_or("no GPU session")?;
            let ts = Instant::now();
            match st.spec(t, k, self.params, &mut self.rng) {
                Ok((acc, nt)) => {
                    let dt = ts.elapsed().as_secs_f64();
                    self.ema = 0.7 * self.ema + 0.3 * acc.len() as f32;
                    let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                    self.rate_s = if self.tries == 0 { r } else { 0.75 * self.rate_s + 0.25 * r };
                    self.tries += 1;
                    if self.tries >= 3 && self.rate_p > 0.0 && self.rate_s < self.rate_p {
                        self.cool = 24;
                        self.tries = 0;
                    }
                    for &a in &acc {
                        if self.stops.contains(&a) {
                            return Ok(Flow::Done);
                        }
                        self.out.push(a);
                        if !self.written.is_empty() {
                            self.written.push(a);
                        }
                    }
                    self.next = Some(nt);
                }
                Err(e) => {
                    ipc::log("error", format!("GPU forward failed: {e}"));
                    self.next = None;
                }
            }
            return Ok(Flow::Continue);
        }
        let ts = Instant::now();
        let lg = run(gpu, &engine.model, &mut self.cpu, &[t], true, 3);
        let dt = ts.elapsed().as_secs_f64();
        self.rate_p = if self.rate_p == 0.0 { 1.0 / dt.max(1e-6) } else { 0.8 * self.rate_p + 0.2 / dt.max(1e-6) };
        let mut rng = self.rng;
        self.next = lg.as_ref().map(|lg| pick_tok(&self.bans, self.params, lg, &mut rng));
        self.rng = rng;
        if self.cool > 0 {
            self.cool -= 1;
            if self.cool == 0 {
                self.ema = self.ema.max(1.5);
            }
        }
        Ok(Flow::Continue)
    }

    /// Flushes the output and parses tool calls. Turns the job into its `Turn` record.
    fn finish(mut self) -> Turn {
        self.out.flush();
        if let Some(buf) = self.out.call.take() {
            if self.out.lfm {
                let calls = parse_lfm_calls(&buf);
                self.out.calls.extend(calls);
            } else if let Some(c) = parse_call(&buf) {
                self.out.calls.push(c);
            }
        }
        let n = self.out.n;
        let full = !self.cancelled && n >= self.max_tokens && self.max_tokens < self.params.max_tokens;
        Turn {
            text: self.out.raw,
            reasoning: self.out.reasoning,
            calls: self.out.calls,
            n,
            cancelled: self.cancelled,
            full,
            prompt: self.ids.len(),
            reused: self.reused,
            ttft_ms: self.ttft_ms,
            secs: self.first.elapsed().as_secs_f64(),
        }
    }
}

fn run_turn(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &AtomicBool, base_len: usize) -> Result<Turn, String> {
    // Warmth only matters when turns can wait for each other. With one slot the path is unchanged.
    let warm = if engine.seq_cap > 1 {
        engine.gpu.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.warm_score(ids)).unwrap_or(0)
    } else {
        0
    };
    let seq = match admit(cancel, engine.seq_cap, warm) {
        Some(seq) => seq,
        None => {
            let mut job = Job::new(engine, id, ids, params, cancel, base_len, 0);
            job.cancelled = true;
            return Ok(job.finish());
        }
    };
    let _slot = Admission(seq);
    let mut job = Job::new(engine, id, ids, params, cancel, base_len, seq);
    loop {
        if !step_begin(seq, cancel) {
            job.cancelled = true;
            break;
        }
        let flow = {
            let _end = StepEnd;
            let mut gpu = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
            job.step(engine, &mut gpu)?
        };
        if flow == Flow::Done {
            break;
        }
    }
    engine.save_usage();
    Ok(job.finish())
}

fn done_json(t: &Turn, total_n: usize, secs: f64, ttft: f64) -> Json {
    Json::obj()
        .set("tokens", total_n)
        .set("context_full", t.full)
        .set("context_used", t.prompt + t.n)
        .set("ttft_ms", ttft)
        .set("tok_s", if total_n > 1 { (total_n - 1) as f64 / secs.max(1e-9) } else { 0.0 })
        .set("prompt_tokens", t.prompt)
        .set("prefilled_tokens", t.reused)
}

pub static PRIME_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn prime(engine: &Engine, effort: Effort, video: bool) -> Result<bool, String> {
    let mut base = vec![ChatMessage::new("system", tools::STATIC_PROMPT)];
    if video {
        base.push(ChatMessage::new("system", tools::VIDEO_SKILL));
    }
    let ids = tokenizer::chat_prompt_full(&engine.tok, &base, effort, Some(&tools::schema()), false)?;
    PRIME_STOP.store(false, Ordering::Relaxed);
    exclusive(|claimed: &[usize]| -> Result<bool, String> {
        let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = g.as_mut() else { return Ok(false) };
        let Some(b) = st.pick(&ids, claimed) else { return Ok(false) };
        st.select(b);
        st.touch(b);
        if st.has_base(&ids) || PRIME_STOP.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let mut probe = ids.clone();
        probe.push(0);
        let reused = st.prepare(&probe)?;
        let chunk = st.model.prefill_chunk().min(8).max(1);
        for ch in ids[reused.min(ids.len())..].chunks(chunk) {
            if PRIME_STOP.load(Ordering::Relaxed) {
                return Ok(false);
            }
            st.feed(ch, false, PREFILL_SWAPS_PER_TOKEN * ch.len())?;
        }
        st.mark_base()?;
        Ok(true)
    })
}

pub fn generate(engine: Arc<Engine>, id: String, messages: Vec<ChatMessage>, params: GenParams, cancel: Arc<AtomicBool>) {
    let _perf = crate::os::perf_hold();
    let ids = match tokenizer::chat_prompt(&engine.tok, &messages, params.effort) {
        Ok(ids) => ids,
        Err(e) => {
            ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
            return;
        }
    };
    match run_turn(&engine, &id, &ids, &params, &cancel, 0) {
        Ok(t) => ipc::send(&Json::obj().set("type", "done").set("id", &id).set("cancelled", t.cancelled).set("stats", done_json(&t, t.n, t.secs, t.ttft_ms))),
        Err(e) => ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e)),
    }
}

fn wait_for(rx: &std::sync::mpsc::Receiver<AgentMsg>, call: &str, cancel: &AtomicBool) -> Option<AgentMsg> {
    wait_until(rx, call, cancel, None)
}

fn wait_until(rx: &std::sync::mpsc::Receiver<AgentMsg>, call: &str, cancel: &AtomicBool, deadline: Option<Instant>) -> Option<AgentMsg> {
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(m) if m.call() == call => return Some(m),
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::Relaxed) || deadline.map(|d| Instant::now() >= d).unwrap_or(false) {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

fn skip_tool(id: &str, cid: &str, call: &tokenizer::ToolCall, title: &str, model_text: &str) -> tools::ToolOut {
    ipc::send(&Json::obj().set("type", "tool_call").set("id", id).set("call", cid).set("name", call.name.as_str()).set("kind", tools::kind(&call.name)).set("label", tools::label(&call.name)).set("args", args_json(call)));
    ipc::send(&Json::obj().set("type", "tool_result").set("id", id).set("call", cid).set("ok", false).set("title", title).set("detail", "").set("model", model_text).set("ms", 0u64));
    tools::ToolOut::err(title, model_text)
}

fn args_json(c: &tokenizer::ToolCall) -> Json {
    let mut j = Json::obj();
    for (k, v) in c.args.iter().filter(|(k, _)| k != "brief") {
        j.push(k, v.as_str());
    }
    j
}

fn run_tool(id: &str, cid: &str, call: &tokenizer::ToolCall, cfg: &tools::AgentCfg, always: &mut std::collections::HashSet<String>, rx: &std::sync::mpsc::Receiver<AgentMsg>, cancel: &AtomicBool, focus: &str) -> tools::ToolOut {
    let base = || Json::obj().set("id", id).set("call", cid).set("name", call.name.as_str()).set("kind", tools::kind(&call.name)).set("label", tools::label(&call.name)).set("args", args_json(call));
    ipc::send(&base().set("type", "tool_call"));
    if tools::needs_approval(call, cfg) && !always.contains(&call.name) {
        ipc::send(&base().set("type", "tool_ask").set("preview", tools::preview(call, cfg)));
        match wait_for(rx, cid, cancel) {
            Some(AgentMsg::Decision { allow: true, always: a, .. }) => {
                if a {
                    always.insert(call.name.clone());
                }
            }
            _ => {
                let o = tools::ToolOut::denied(tools::label(&call.name));
                ipc::send(&Json::obj().set("type", "tool_result").set("id", id).set("call", cid).set("ok", false).set("denied", true).set("title", o.title.as_str()).set("detail", "").set("model", o.model.as_str()));
                return o;
            }
        }
    }
    ipc::send(&Json::obj().set("type", "tool_start").set("id", id).set("call", cid));
    let t0 = Instant::now();
    let out = if call.name == "ask" || call.name == "ask_user" {
        ipc::send(&base().set("type", "tool_question").set("question", tools::arg(call, "question").unwrap_or("")));
        match wait_for(rx, cid, cancel) {
            Some(AgentMsg::Answer { text, .. }) => tools::ToolOut { ok: true, model: format!("The user answered: {text}"), title: "You answered".into(), detail: text, path: None, added: 0, removed: 0 },
            _ => tools::ToolOut::err("No answer", "The user did not answer."),
        }
    } else if tools::is_delegated(call) {
        let doc_path = if call.name == "browser" { None } else { tools::arg(call, "path").map(|p| tools::resolve(cfg, p).display().to_string()) };
        ipc::send(&base().set("type", "tool_exec").set("workspace", cfg.workspace.display().to_string()).set("resolved", doc_path.as_deref()).set("focus", focus));
        let slow = tools::arg(call, "action").map(|a| a.trim().eq_ignore_ascii_case("download")).unwrap_or(false);
        let limit = if call.name == "video" { 1500 } else if slow { 200 } else { 75 };
        match wait_until(rx, cid, cancel, Some(Instant::now() + std::time::Duration::from_secs(limit))) {
            Some(AgentMsg::Output { ok, text, title, model, path, added, removed, .. }) => {
                let title = title.unwrap_or_else(|| match tools::arg(call, "action").unwrap_or(call.name.as_str()) {
                    "search" | "web_search" => format!("Searched the web for “{}”", tools::arg(call, "query").unwrap_or("")),
                    _ => format!("Opened {}", tools::arg(call, "url").unwrap_or("")),
                });
                let model_text = if text.chars().count() > 6_000 { format!("{}…", &text[..text.char_indices().nth(6_000).map(|x| x.0).unwrap_or(text.len())]) } else { text.clone() };
                let model_text = model.unwrap_or(model_text);
                tools::ToolOut { ok, model: if ok { model_text } else { format!("Error: {text}") }, title, detail: text, path, added, removed }
            }
            _ if cancel.load(Ordering::Relaxed) => tools::ToolOut::err("Stopped", "The action was stopped."),
            _ => tools::ToolOut::err("No response in time", "The browser did not respond in time. Try a different page or answer with what you have."),
        }
    } else {
        tools::run_local(call, cfg)
    };
    ipc::send(
        &Json::obj()
            .set("type", "tool_result")
            .set("id", id)
            .set("call", cid)
            .set("ok", out.ok)
            .set("title", out.title.as_str())
            .set("detail", out.detail.as_str())
            .set("model", out.model.as_str())
            .set("path", out.path.clone())
            .set("added", out.added)
            .set("removed", out.removed)
            .set("ms", t0.elapsed().as_millis() as u64),
    );
    out
}

struct PcGuard(Arc<AtomicBool>, u64);

impl PcGuard {
    fn start(cancel: &Arc<AtomicBool>) -> PcGuard {
        let s = crate::desktop::arm();
        crate::desktop::cursor(s, true);
        let done = Arc::new(AtomicBool::new(false));
        let (c, d) = (Arc::clone(cancel), Arc::clone(&done));
        std::thread::spawn(move || {
            while !d.load(Ordering::Relaxed) && crate::desktop::current(s) {
                if crate::desktop::STOP.load(Ordering::Relaxed) {
                    c.store(true, Ordering::Relaxed);
                }
                if c.load(Ordering::Relaxed) {
                    crate::desktop::STOP.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            if !crate::desktop::current(s) {
                c.store(true, Ordering::Relaxed);
            }
        });
        PcGuard(done, s)
    }
}

impl Drop for PcGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        crate::desktop::cursor(self.1, false);
        crate::desktop::disarm(self.1);
    }
}

fn compact_views(messages: &mut [ChatMessage]) {
    let mark = crate::desktop::MARK;
    let idx: Vec<usize> = messages.iter().enumerate().filter(|(_, m)| m.content.contains(mark)).map(|(i, _)| i).collect();
    if idx.len() < 2 || messages.iter().map(|m| m.content.len()).sum::<usize>() < 40_000 {
        return;
    }
    for &i in &idx[..idx.len() - 1] {
        let c = &messages[i].content;
        let at = c.find(mark).unwrap_or(0);
        let task = c.rfind(PC_TASK).filter(|t| *t > at).map(|t| c[t..].to_string()).unwrap_or_default();
        messages[i].content = format!("{}(older screen, no longer listed)\n{task}", &c[..at]);
    }
}

const PC_TASK: &str = "[Task] ";

struct PcSession {
    key: String,
    messages: Vec<ChatMessage>,
    pending: String,
}

static PC_SESSION: std::sync::Mutex<Option<PcSession>> = std::sync::Mutex::new(None);
const PC_SESSION_CHARS: usize = 16_000;
const STUCK_HINT: usize = 4;
const STUCK_STOP: usize = 12;
const SAME_STOP: usize = 5;

impl PcSession {
    fn open(key: &str, notes: &[ChatMessage]) -> PcSession {
        let view = crate::desktop::look().unwrap_or_else(|e| format!("The screen could not be read: {e}"));
        let mut messages = vec![ChatMessage::new("system", format!("{}\n\n{}", tools::PC_PROMPT, tools::pc_context()))];
        messages.extend(notes.iter().filter(|m| m.role == "system").cloned());
        PcSession { key: key.to_string(), messages, pending: format!("[Screen now] {view}") }
    }

    fn current(key: &str, notes: &[ChatMessage], slot: &mut Option<PcSession>) -> PcSession {
        let size = |s: &PcSession| s.pending.len() + s.messages.iter().skip(1).map(|m| m.content.len()).sum::<usize>();
        match slot.take().filter(|s| !key.is_empty() && s.key == key && size(s) < PC_SESSION_CHARS) {
            Some(mut s) => {
                if let Ok(Some(t)) = crate::desktop::since() {
                    let gap = if s.pending.is_empty() { "" } else { "\n" };
                    s.pending.push_str(&format!("{gap}[Screen changed] {t}"));
                }
                s
            }
            None => PcSession::open(key, notes),
        }
    }

    fn with(&self, rest: &str) -> Vec<ChatMessage> {
        let mut m = self.messages.clone();
        let gap = if self.pending.is_empty() { "" } else { "\n" };
        m.push(ChatMessage::new("user", format!("{}{gap}{rest}", self.pending)));
        m
    }
}

static PRIME_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn pc_prime(engine: &Engine, key: &str, notes: Vec<ChatMessage>, effort: Effort) -> Result<(usize, usize), String> {
    let seq = PRIME_SEQ.fetch_add(1, Ordering::SeqCst) + 1;
    PRIME_STOP.store(false, Ordering::SeqCst);
    let t0 = Instant::now();
    while WARMING.load(Ordering::Relaxed) && t0.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    let tools_json = tools::pc_schema();
    let (a, b, base) = {
        let mut slot = PC_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let s = PcSession::current(key, &notes, &mut slot);
        let (one, two) = (s.with("[Task] a"), s.with("[Screen changed] b"));
        *slot = Some(s);
        let ids = |m: &[ChatMessage]| tokenizer::chat_prompt_with(&engine.tok, m, effort, Some(&tools_json));
        (ids(&one)?, ids(&two)?, tokenizer::chat_prompt_full(&engine.tok, &one[..1], effort, Some(&tools_json), false)?.len())
    };
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let ids = &a[..n];    let stop = || PRIME_STOP.load(Ordering::SeqCst) || PRIME_SEQ.load(Ordering::SeqCst) != seq;
    exclusive(|claimed: &[usize]| -> Result<(usize, usize), String> {
        let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = g.as_mut() else { return Ok((0, 0)) };
        if stop() {
            return Ok((0, n));
        }
        let Some(b) = st.pick(ids, claimed) else { return Ok((0, n)) };
        st.select(b);
        st.touch(b);
        let mut probe = ids.to_vec();
        probe.push(0);
        let start = st.prepare(&probe)?;
        let chunk = st.model.prefill_chunk();
        let mut at = start;
        for (end, is_base) in [(base.min(n), true), (n, false)] {
            while at < end {
                if stop() {
                    return Ok((at - start, n));
                }
                let to = (at + chunk).min(end);
                st.feed(&ids[at..to], false, PREFILL_SWAPS_PER_TOKEN * (to - at))?;
                at = to;
            }
            if is_base && start < end {
                st.mark_base()?;
            }
        }
        if start <= base {
            st.mark()?;
        }
        Ok((n - start, n))
    })
}

fn claims_done(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    !t.ends_with('?') && ["done", "opened", "typed", "clicked", "pressed", "created", "started", "launched", "closed", "saved", "added", "moved", "searched", "navigated", "switched", "went to", "i've ", "i have ", "is open", "is now", "are now", "now open", "completed", "finished"].iter().any(|w| t.contains(w))
}
pub fn generate_agent(engine: Arc<Engine>, id: String, mut messages: Vec<ChatMessage>, params: GenParams, cancel: Arc<AtomicBool>, cfg: tools::AgentCfg, rx: std::sync::mpsc::Receiver<AgentMsg>) {
    let _perf = crate::os::perf_hold();
    let tools_json = if cfg.pc { tools::pc_schema() } else { tools::schema() };
    let video_skill = !cfg.pc && (cfg.video || tools::wants_video(&messages));
    let first_turn = !messages.iter().any(|m| m.role == "assistant");
    let seed = format!("{}{}", cfg.workspace.display(), messages.iter().find(|m| m.role == "user").map(|m| m.content.as_str()).unwrap_or(""));
    let _pc_guard = if cfg.pc { Some(PcGuard::start(&cancel)) } else { None };
    let base_n = if cfg.pc {
        if cfg.session.is_empty() {
            let s = PcSession::open("", &[]);
            let at = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
            if let Some(u) = messages.get_mut(at) {
                u.content = format!("{}\n{PC_TASK}{}", s.pending, u.content);
            }
            messages.insert(0, s.messages[0].clone());
        } else {
            let task = messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
            let s = PcSession::current(&cfg.session, &messages, &mut PC_SESSION.lock().unwrap_or_else(|e| e.into_inner()));
            messages = s.with(&format!("{PC_TASK}{task}"));
        }
        if first_turn {
            ipc::send(&Json::obj().set("type", "skill").set("id", &id).set("name", "pc").set("label", "PC Maxxer"));
        }
        1
    } else if video_skill {
        messages.insert(0, ChatMessage::new("system", tools::STATIC_PROMPT));
        messages.insert(1, ChatMessage::new("system", tools::VIDEO_SKILL));
        messages.insert(2, ChatMessage::new("system", &format!("{} {}", tools::system_prompt(&cfg), tools::video_look(&seed))));
        if first_turn {
            ipc::send(&Json::obj().set("type", "skill").set("id", &id).set("name", "video").set("label", "Video maker"));
        }
        2
    } else {
        messages.insert(0, ChatMessage::new("system", tools::STATIC_PROMPT));
        messages.insert(1, ChatMessage::new("system", tools::system_prompt(&cfg)));
        1
    };
    let base_len = tokenizer::chat_prompt_full(&engine.tok, &messages[..base_n], params.effort, Some(&tools_json), false).map(|v| v.len()).unwrap_or(0);
    let mut always: std::collections::HashSet<String> = cfg.allow.iter().cloned().collect();
    let (mut total_n, mut secs, mut ttft) = (0usize, 0f64, None::<f64>);
    let (mut files, mut added, mut removed, mut actions) = (std::collections::HashSet::new(), 0usize, 0usize, 0usize);
    let mut last: Option<Turn> = None;
    let started = Instant::now();
    let (mut web_used, mut force_answer) = (0usize, false);
    let question: String = messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.chars().take(400).collect()).unwrap_or_default();
    let (mut worked, mut trouble, mut nudged, mut nudged_now) = (false, String::new(), false, false);
    let mut repeat = (String::new(), 0usize);
    let mut seen: std::collections::HashMap<String, (String, usize)> = std::collections::HashMap::new();
    let mut stuck = 0usize;
    let mut agreed = false;
    let mut query = String::new();
    let research_over = |used: usize| used >= cfg.web_max || started.elapsed().as_secs() >= cfg.web_secs;
    let step_think = if params.think_limit == 0 { 0 } else { (params.think_limit * 3 / 8).max(params.think_limit.min(1000)) };
    for step in 0..(if cfg.pc { 80 } else { 40 }) {
        if cfg.pc {
            compact_views(&mut messages);
        }
        let mut params = params.clone();
        params.no_tools = force_answer;
        params.think_limit = step_think;
        if cfg.pc {
            params.temp = if step == 0 { 0.0 } else { 0.3 };
            params.copy_ahead = true;
            params.act_first = step == 0 || nudged_now;
            nudged_now = false;
        }
        let ids = match tokenizer::chat_prompt_with(&engine.tok, &messages, params.effort, Some(&tools_json)) {
            Ok(ids) => ids,
            Err(e) => {
                ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
                return;
            }
        };
        let turn = match run_turn(&engine, &id, &ids, &params, &cancel, base_len) {
            Ok(t) => t,
            Err(e) => {
                ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
                return;
            }
        };
        total_n += turn.n;
        secs += turn.secs;
        ttft.get_or_insert(turn.ttft_ms);
        let mut cm = ChatMessage::new("assistant", turn.text.trim());
        cm.reasoning = turn.reasoning.trim().to_string();
        cm.tool_calls = turn.calls.clone();
        messages.push(cm);
        let retry = cfg.pc && !nudged && turn.calls.is_empty() && !turn.cancelled && !turn.full && (!worked || !trouble.is_empty()) && claims_done(&turn.text);
        ipc::send(&Json::obj().set("type", "turn_end").set("id", &id).set("step", step).set("calls", turn.calls.len()).set("retry", retry));
        if retry && !cancel.load(Ordering::Relaxed) {
            nudged = true;
            nudged_now = true;
            let why = if trouble.is_empty() { "You have not used the computer tool for this task yet, so nothing happened on the computer.".to_string() } else { format!("The last action did not work: {trouble}") };
            messages.push(ChatMessage::new("user", format!("[Check] {why} Do it now with the computer tool. If it cannot be done, say that it did not work.")));
            last = Some(turn);
            continue;
        }
        let stop = turn.cancelled || turn.calls.is_empty() || turn.full || force_answer;
        if !stop {
            let (mut refused, mut ran) = (0usize, 0usize);
            let mut broke = false;
            for (k, call) in turn.calls.iter().enumerate() {
                let cid = format!("{id}.{step}.{k}");
                if broke {
                    messages.push(ChatMessage::new("tool", "Not done, because the step before it did not work."));
                    continue;
                }
                let more = cfg.pc && call.name == "computer" && turn.calls.get(k + 1).map(|c| c.name == "computer").unwrap_or(false);
                let unasked = cfg.pc && !agreed && tools::arg(call, "confirmed").is_some();
                let joined = if more || unasked {
                    let mut c = call.clone();
                    if unasked {
                        c.args.retain(|(k, _)| k != "confirmed");
                    }
                    if more {
                        c.args.push(("brief".into(), "true".into()));
                    }
                    Some(c)
                } else {
                    None
                };
                let call = joined.as_ref().unwrap_or(call);
                let asked = if cfg.pc && call.name == "computer" && tools::arg(call, "action").map(|a| a.trim().eq_ignore_ascii_case("ask")).unwrap_or(false) {
                    let q = tools::arg(call, "question").or(tools::arg(call, "text")).unwrap_or("Should I go on?").to_string();
                    Some(tokenizer::ToolCall { name: "ask".into(), args: vec![("question".into(), q)] })
                } else {
                    None
                };
                let call = asked.as_ref().unwrap_or(call);
                let web = tools::kind(&call.name) == "web";
                if web && research_over(web_used) {
                    refused += 1;
                    let o = skip_tool(&id, &cid, call, "Research limit reached", "The research limit is reached, so this was not run. Do not search or browse again. Answer the user now with what you found, and say briefly what you could not confirm.");
                    messages.push(ChatMessage::new("tool", o.model));
                    continue;
                }
                if web {
                    if let Some(q) = tools::arg(call, "query").filter(|q| !q.trim().is_empty()) {
                        query = q.trim().chars().take(200).collect();
                    }
                }
                let focus = format!("{query} {question}");
                let mut o = run_tool(&id, &cid, call, &cfg, &mut always, &rx, &cancel, focus.trim());
                ran += 1;
                if cfg.pc && call.name == "ask" {
                    agreed = o.ok;
                }
                if cfg.pc && call.name == "computer" {
                    if o.ok {
                        let looked = matches!(tools::arg(call, "action").unwrap_or("look").trim().to_lowercase().as_str(), "look" | "wait" | "move");
                        worked = worked || !looked;
                        if !looked {
                            trouble.clear();
                        }
                    } else {
                        trouble = o.model.chars().take(300).collect();
                        broke = true;
                    }
                    let this = format!("{:?}", call.args);
                    repeat = if this == repeat.0 && (!o.ok || o.model.contains(crate::desktop::SAME)) { (this, repeat.1 + 1) } else { (this, 0) };
                    if repeat.1 > 0 {
                        o.model.push_str("\n[You did exactly this before and it changed nothing. Do something different, or tell the user it did not work.]");
                    }
                }
                if web {
                    web_used += 1;
                    if research_over(web_used) {
                        o.model.push_str("\n\n[Research limit reached. Answer the user now with what you found. Do not search or browse again.]");
                    } else {
                        o.model.push_str(&format!("\n\n[Web lookups used: {web_used} of {}. Answer as soon as you have enough.]", cfg.web_max));
                    }
                }
                if !cfg.pc && !web && call.name != "ask" && call.name != "ask_user" {
                    let same = seen.entry(format!("{}{:?}", call.name, call.args)).or_insert_with(|| (String::new(), 0));
                    if same.0 == o.model {
                        same.1 += 1;
                    } else {
                        *same = (o.model.clone(), 1);
                    }
                    let times = same.1;
                    if o.ok && (o.added + o.removed > 0 || call.name == "video") {
                        stuck = 0;
                    } else if !o.ok {
                        stuck += 1;
                    }
                    if stuck >= STUCK_STOP || (!o.ok && times >= SAME_STOP) {
                        force_answer = true;
                        o.model.push_str("\n\n[Too many steps in a row did not work, so the tools are now off. Tell the user in two or three plain sentences what went wrong and what you would try next. Do not say it is done.]");
                    } else if stuck > 0 && stuck % STUCK_HINT == 0 && !o.ok {
                        o.model.push_str(&format!("\n\n[{stuck} steps in a row did not work. Stop repeating this. Read the first error again, look at the lines before the one it names, or write that whole part of the file again in a simpler way.]"));
                    } else if times > 1 && !o.ok {
                        o.model.push_str("\n\n[You already did exactly this and got the same result. Doing it again will not help: change something else first.]");
                    }
                }
                actions += 1;
                if let Some(p) = &o.path {
                    if o.added + o.removed > 0 {
                        files.insert(p.clone());
                    }
                }
                added += o.added;
                removed += o.removed;
                messages.push(ChatMessage::new("tool", o.model));
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
            }
            if refused > 0 && ran == 0 {
                force_answer = true;
            }
        }
        let cancelled = turn.cancelled || cancel.load(Ordering::Relaxed);
        last = Some(turn);
        if stop || cancelled {
            break;
        }
    }
    let Some(t) = last else { return };
    if cfg.pc && !cfg.session.is_empty() {
        let pending = if cancel.load(Ordering::Relaxed) { "[The user stopped the last task.]".to_string() } else { String::new() };
        *PC_SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(PcSession { key: cfg.session.clone(), messages, pending });
    }
    let mut stats = done_json(&t, total_n, secs, ttft.unwrap_or(0.0));
    stats.push("actions", actions);
    stats.push("files_changed", files.len());
    stats.push("lines_added", added);
    stats.push("lines_removed", removed);
    ipc::send(&Json::obj().set("type", "done").set("id", &id).set("cancelled", t.cancelled || cancel.load(Ordering::Relaxed)).set("stats", stats));
}

struct Out<'a> {
    id: &'a str,
    tok: &'a tokenizer::Tokenizer,
    dec: StreamDecoder,
    pending: String,
    pending_n: usize,
    n: usize,
    thinking: bool,
    think_end: Option<u32>,
    think_start: Option<u32>,
    skip_line: bool,
    call_sent: usize,
    harmony: Option<[u32; 4]>,
    hmode: u8,
    hchan: String,
    last_flush: Instant,
    raw: String,
    reasoning: String,
    think_n: usize,
    call: Option<String>,
    calls: Vec<tokenizer::ToolCall>,
    tc: (Option<u32>, Option<u32>),
    lfm: bool,
}

impl Out<'_> {
    fn push(&mut self, t: u32) {
        self.n += 1;
        if self.tc.0.is_some() && Some(t) == self.tc.0 {
            self.flush();
            self.call = Some(String::new());
            self.call_sent = 0;
            self.last_flush = Instant::now();
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "start"));
            return;
        }
        if let Some(buf) = self.call.as_mut() {
            if Some(t) == self.tc.1 {
                let s = std::mem::take(buf);
                self.call = None;
                if self.lfm {
                    self.calls.extend(parse_lfm_calls(&s));
                } else if let Some(c) = parse_call(&s) {
                    self.calls.push(c);
                }
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "end"));
                return;
            }
            buf.push_str(&self.dec.push(self.tok, t));
            if self.last_flush.elapsed().as_millis() >= 50 {
                let name = if self.lfm {
                    let b = buf.trim_start().trim_start_matches('[').trim_start();
                    b.find('(').map(|e| b[..e].trim().to_string()).filter(|n| !n.is_empty())
                } else {
                    buf.find("<function=").and_then(|i| buf[i + 10..].find('>').map(|e| buf[i + 10..i + 10 + e].to_string()))
                };
                let mut from = self.call_sent.min(buf.len());
                while !buf.is_char_boundary(from) {
                    from -= 1;
                }
                let delta = buf[from..].to_string();
                self.call_sent = buf.len();
                self.last_flush = Instant::now();
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", buf.len()).set("name", name).set("delta", delta));
            }
            return;
        }
        if let Some([chan, msg, end, start]) = self.harmony {
            if t == chan {
                self.hmode = 2;
                self.hchan.clear();
                return;
            }
            if t == msg {
                self.hmode = 0;
                let analysis = self.hchan.trim().starts_with("analysis");
                if analysis != self.thinking {
                    self.flush();
                }
                self.thinking = analysis;
                return;
            }
            if t == end {
                if self.thinking {
                    ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
                    self.pending_n = 0;
                    self.thinking = false;
                    self.last_flush = Instant::now();
                } else {
                    self.flush();
                }
                self.hmode = 1;
                return;
            }
            if t == start {
                self.hmode = 1;
                return;
            }
            if self.hmode == 2 {
                let piece = self.dec.push(self.tok, t);
                self.hchan.push_str(&piece);
                return;
            }
            if self.hmode == 1 {
                let _ = self.dec.push(self.tok, t);
                return;
            }
        }
        if !self.thinking && Some(t) == self.think_start && self.think_end.is_some() && self.raw.trim().is_empty() {
            self.thinking = true;
            self.skip_line = self.tok.style == tokenizer::ChatStyle::Gemma;
            return;
        }
        if self.skip_line {
            let piece = self.dec.push(self.tok, t);
            if piece.contains('\n') {
                self.skip_line = false;
            }
            return;
        }
        if self.thinking && Some(t) == self.think_end {
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
            self.pending_n = 0;
            self.thinking = false;
            self.last_flush = Instant::now();
            return;
        }
        let piece = self.dec.push(self.tok, t);
        if self.thinking {
            self.reasoning.push_str(&piece);
            self.think_n += 1;
        } else {
            self.raw.push_str(&piece);
        }
        self.pending.push_str(&piece);
        self.pending_n += 1;
        if self.last_flush.elapsed().as_millis() >= 16 || self.n == 1 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending_n > 0 {
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n).set("think", self.thinking));
            self.pending_n = 0;
            self.last_flush = Instant::now();
        }
    }
}
pub fn parse_messages(msg: &Json) -> Vec<ChatMessage> {
    if let Some(arr) = msg.get("messages").and_then(|m| m.as_arr()) {
        let out: Vec<ChatMessage> = arr
            .iter()
            .filter_map(|m| {
                let role = m.str_of("role")?;
                if !matches!(role, "user" | "assistant" | "system" | "tool") {
                    return None;
                }
                let mut cm = ChatMessage::new(role, m.str_of("content").unwrap_or(""));
                cm.reasoning = m.str_of("reasoning").unwrap_or("").to_string();
                if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_arr()) {
                    for c in calls {
                        let Some(name) = c.str_of("name") else { continue };
                        let mut args = Vec::new();
                        if let Some(Json::Obj(kv)) = c.get("args") {
                            for (k, v) in kv {
                                let s = match v {
                                    Json::Str(s) => s.clone(),
                                    other => other.to_string(),
                                };
                                args.push((k.clone(), s));
                            }
                        }
                        cm.tool_calls.push(tokenizer::ToolCall { name: name.to_string(), args });
                    }
                }
                Some(cm)
            })
            .collect();
        if !out.is_empty() {
            return out;
        }
    }
    vec![ChatMessage::new("user", msg.str_of("prompt").unwrap_or(""))]
}

fn json_arg(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::Str(s) => Some(s.clone()),
        Json::Bool(b) => Some(b.to_string()),
        Json::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("{}", *n as i64)),
        other => Some(other.to_string()),
    }
}

fn json_calls(j: &Json, out: &mut Vec<tokenizer::ToolCall>) {
    match j {
        Json::Arr(items) => items.iter().for_each(|i| json_calls(i, out)),
        Json::Obj(_) => {
            let f = j.get("function").filter(|f| matches!(f, Json::Obj(_))).unwrap_or(j);
            let Some(name) = f.str_of("name") else { return };
            let mut args = Vec::new();
            let a = f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args"));
            let parsed = match a {
                Some(Json::Str(s)) => crate::json::parse(s).ok(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(Json::Obj(kv)) = parsed {
                for (k, v) in kv {
                    if let Some(s) = json_arg(&v) {
                        args.push((k, s));
                    }
                }
            }
            out.push(tokenizer::ToolCall { name: name.to_string(), args });
        }
        _ => {}
    }
}

struct Py<'a> {
    b: &'a [u8],
    i: usize,
}

impl Py<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }
    fn ident(&mut self) -> String {
        let s = self.i;
        while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'-') {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.b[s..self.i]).into_owned()
    }
    fn string(&mut self) -> Option<String> {
        let q = self.peek()?;
        let triple = self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..]);
        self.i += if triple { 3 } else { 1 };
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.peek()?;
            if c == q && (!triple || self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..])) {
                self.i += if triple { 3 } else { 1 };
                return Some(String::from_utf8_lossy(&out).into_owned());
            }
            if c == b'\\' {
                self.i += 1;
                let e = self.peek()?;
                self.i += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'0' => out.push(0),
                    b'\\' | b'\'' | b'"' => out.push(e),
                    b'\n' => {}
                    b'u' | b'x' => {
                        let n = if e == b'u' { 4 } else { 2 };
                        let hex = self.b.get(self.i..self.i + n).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
                        match hex.and_then(char::from_u32) {
                            Some(ch) => {
                                self.i += n;
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            None => out.extend_from_slice(&[b'\\', e]),
                        }
                    }
                    other => out.extend_from_slice(&[b'\\', other]),
                }
                continue;
            }
            out.push(c);
            self.i += 1;
        }
    }
    fn bracket(&mut self) -> Option<String> {
        let s = self.i;
        let mut depth = 0i32;
        while let Some(c) = self.peek() {
            match c {
                b'\'' | b'"' => {
                    self.string()?;
                    continue;
                }
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i += 1;
                        break;
                    }
                }
                _ => {}
            }
            self.i += 1;
        }
        let raw = String::from_utf8_lossy(&self.b[s..self.i]).into_owned();
        let fixed = raw.replace('\'', "\"").replace("True", "true").replace("False", "false").replace("None", "null");
        Some(crate::json::parse(&fixed).map(|j| j.to_string()).unwrap_or(raw))
    }
    fn value(&mut self) -> Option<Option<String>> {
        let c = self.peek()?;
        if c == b'\'' || c == b'"' {
            return self.string().map(Some);
        }
        if matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B') && matches!(self.b.get(self.i + 1), Some(b'\'' | b'"')) {
            self.i += 1;
            return self.string().map(Some);
        }
        if c == b'[' || c == b'{' {
            return self.bracket().map(Some);
        }
        let s = self.i;
        while matches!(self.peek(), Some(c) if !matches!(c, b',' | b')' | b']')) {
            self.i += 1;
        }
        let w = String::from_utf8_lossy(&self.b[s..self.i]).trim().to_string();
        Some(match w.as_str() {
            "None" | "null" => None,
            "True" | "true" => Some("true".into()),
            "False" | "false" => Some("false".into()),
            _ => Some(w),
        })
    }
}

pub fn parse_lfm_calls(s: &str) -> Vec<tokenizer::ToolCall> {
    let t = s.trim();
    let mut out = Vec::new();
    let body = t.trim_start_matches('[').trim_start();
    if body.starts_with('{') {
        if let Ok(j) = crate::json::parse(t) {
            json_calls(&j, &mut out);
            return out;
        }
    }
    let mut p = Py { b: t.as_bytes(), i: 0 };
    p.ws();
    if p.peek() == Some(b'[') {
        p.i += 1;
    }
    loop {
        p.ws();
        match p.peek() {
            None | Some(b']') => break,
            Some(b',') => {
                p.i += 1;
                continue;
            }
            _ => {}
        }
        let name = p.ident();
        p.ws();
        if name.is_empty() || p.peek() != Some(b'(') {
            break;
        }
        p.i += 1;
        let mut args: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        let mut closed = false;
        loop {
            p.ws();
            match p.peek() {
                None => break,
                Some(b')') => {
                    p.i += 1;
                    closed = true;
                    break;
                }
                Some(b',') => {
                    p.i += 1;
                    continue;
                }
                _ => {}
            }
            let save = p.i;
            let key = p.ident();
            p.ws();
            let key = if !key.is_empty() && p.peek() == Some(b'=') {
                p.i += 1;
                p.ws();
                key
            } else {
                p.i = save;
                let k = tools::positional(&name, pos).unwrap_or("value").to_string();
                pos += 1;
                k
            };
            let before = p.i;
            match p.value() {
                Some(Some(v)) => args.push((key, v)),
                Some(None) => {}
                None => break,
            }
            if p.i == before {
                p.i += 1;
            }
        }
        out.push(tokenizer::ToolCall { name, args });
        if !closed {
            break;
        }
    }
    out
}

pub fn parse_call(s: &str) -> Option<tokenizer::ToolCall> {
    let f = s.find("<function=")?;
    let rest = &s[f + 10..];
    let e = rest.find('>')?;
    let name = rest[..e].trim().to_string();
    let mut body = &rest[e + 1..];
    let mut args = Vec::new();
    while let Some(p) = body.find("<parameter=") {
        let r = &body[p + 11..];
        let Some(e) = r.find('>') else { break };
        let key = r[..e].trim().to_string();
        let r2 = &r[e + 1..];
        let end = r2.find("</parameter>").or_else(|| r2.find("<parameter=")).or_else(|| r2.find("</function>")).unwrap_or(r2.len());
        let mut v = &r2[..end];
        if let Some(x) = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')) {
            v = x;
        }
        if let Some(x) = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')) {
            v = x;
        }
        args.push((key, v.to_string()));
        body = &r2[end..];
    }
    (!name.is_empty()).then_some(tokenizer::ToolCall { name, args })
}

// ---------------------------------------------------------------------------
// Max-speed decode: thread selection, RAM hot-expert LRU cache, 'speed' logging.
// Everything here is inert unless max-speed is active, so default behavior is unchanged.
// ---------------------------------------------------------------------------

/// Default RAM budget for the hot-expert cache (MiB), overridable via `LMX_EXPERT_CACHE_MB`.
pub const EXPERT_CACHE_MB_DEFAULT: usize = 3072;

/// Max-speed is active when the tuner/gpu scheduler reports it, or when the `LMX_MAX_SPEED`
/// alias is set to a truthy value (`1`, `true`, `yes`, `on`).
pub fn speed_active() -> bool {
    if crate::gpu::max_speed_active() {
        return true;
    }
    std::env::var("LMX_MAX_SPEED")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Decode thread count. Max-speed uses every logical CPU; otherwise the caller's compute-thread count.
/// Logs the chosen count under scope `speed` when max-speed changes it.
pub fn decode_threads(compute_threads: usize) -> usize {
    if !speed_active() {
        return compute_threads;
    }
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(compute_threads);
    let chosen = logical.max(compute_threads).max(1);
    diaglog::log("info", "speed", format!("decode threads: {chosen} (logical CPUs {logical}, compute threads {compute_threads})"), Json::Null);
    chosen
}

/// Creates the hot-expert cache when max-speed is active; `None` otherwise (no behavior change).
pub fn expert_cache_from_env() -> Option<ExpertRamCache> {
    if !speed_active() {
        return None;
    }
    let mb = std::env::var("LMX_EXPERT_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(EXPERT_CACHE_MB_DEFAULT);
    Some(ExpertRamCache::new(mb.saturating_mul(1 << 20)))
}

/// Bounded RAM LRU of expert weight blobs keyed by (layer, expert).
/// Eviction removes the least-recently-used entry until the new entry fits. Entries larger than
/// the whole budget are passed through uncached. Recency is a monotonic tick; eviction scans for the
/// minimum, which is cheap for the few hundred experts a decode touches.
pub struct ExpertRamCache {
    cap_bytes: usize,
    used_bytes: usize,
    tick: u64,
    map: std::collections::HashMap<(u32, u32), (u64, Arc<[u8]>)>,
    hits: u64,
    misses: u64,
}

impl ExpertRamCache {
    pub fn new(cap_bytes: usize) -> Self {
        Self { cap_bytes, used_bytes: 0, tick: 0, map: Default::default(), hits: 0, misses: 0 }
    }

    /// Returns the cached blob for `key`, or runs `load`, caches its result, and returns it.
    pub fn get_or_load<F>(&mut self, key: (u32, u32), load: F) -> Result<Arc<[u8]>, String>
    where
        F: FnOnce() -> Result<Arc<[u8]>, String>,
    {
        self.tick += 1;
        if let Some((t, blob)) = self.map.get_mut(&key) {
            *t = self.tick;
            self.hits += 1;
            return Ok(blob.clone());
        }
        self.misses += 1;
        let blob = load()?;
        let size = blob.len();
        if size > self.cap_bytes {
            return Ok(blob);
        }
        while self.used_bytes + size > self.cap_bytes {
            let Some(victim) = self.map.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| *k) else { break };
            if let Some((_, old)) = self.map.remove(&victim) {
                self.used_bytes -= old.len();
            }
        }
        self.used_bytes += size;
        self.map.insert(key, (self.tick, blob.clone()));
        Ok(blob)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns (hits, misses) since the last call and resets the per-decode counters.
    /// Logs the hit rate under scope `speed`. Call once at the end of each decode.
    pub fn take_decode_stats(&mut self) -> (u64, u64) {
        let (h, m) = (self.hits, self.misses);
        self.hits = 0;
        self.misses = 0;
        let total = h + m;
        let rate = if total == 0 { 0.0 } else { h as f64 / total as f64 };
        diaglog::log(
            "info",
            "speed",
            format!("expert cache: hits {h} misses {m} hit-rate {:.1}% resident {} MiB", rate * 100.0, self.used_bytes >> 20),
            Json::Null,
        );
        (h, m)
    }
}

#[cfg(test)]
mod expert_cache_tests {
    use super::*;

    fn blob(n: usize) -> Arc<[u8]> {
        vec![0u8; n].into()
    }

    #[test]
    fn hit_skips_load_and_lru_evicts_oldest() {
        let mut c = ExpertRamCache::new(300);
        let mut loads = 0;
        for k in [(0, 0), (0, 1), (0, 2)] {
            c.get_or_load(k, || {
                loads += 1;
                Ok(blob(100))
            })
            .unwrap();
        }
        // (0,0) is oldest; touching it makes (0,1) the LRU victim.
        c.get_or_load((0, 0), || panic!("should hit")).unwrap();
        c.get_or_load((0, 3), || {
            loads += 1;
            Ok(blob(100))
        })
        .unwrap();
        assert_eq!(loads, 4);
        assert_eq!(c.len(), 3);
        assert!(c.used_bytes() <= 300);
        let (h, m) = c.take_decode_stats();
        assert_eq!((h, m), (1, 4));
        assert_eq!(c.take_decode_stats(), (0, 0));
    }

    #[test]
    fn oversize_blob_is_not_cached() {
        let mut c = ExpertRamCache::new(10);
        c.get_or_load((1, 1), || Ok(blob(100))).unwrap();
        assert!(c.is_empty());
    }
}

#[cfg(test)]
mod offload_mode_tests {
    use super::*;

    #[test]
    fn lmx_no_vulkan_forces_only_on_exact_one() {
        assert!(no_vulkan_forced(Some("1")));
        assert!(no_vulkan_forced(Some(" 1 ")));
        assert!(!no_vulkan_forced(Some("0")));
        assert!(!no_vulkan_forced(Some("yes")));
        assert!(!no_vulkan_forced(None));
    }

    #[test]
    fn retry_cut_follows_the_floor() {
        let full = 4u64 << 30;
        let floor = 1u64 << 30;
        // A 3072 MiB cut leaves exactly the floor: allowed. A 3456 MiB cut leaves less: refused.
        assert_eq!(next_cut(full, 2688 << 20, 2, floor), Some(3072 << 20));
        assert_eq!(next_cut(full, 3072 << 20, 3, floor), None);
    }

    #[test]
    fn retry_cut_stops_at_the_attempt_limit() {
        let full = u64::MAX / 2;
        assert!(next_cut(full, 0, MAX_GPU_ATTEMPTS - 1, 0).is_some());
        assert_eq!(next_cut(full, 0, MAX_GPU_ATTEMPTS, 0), None);
    }

    #[test]
    fn mode_names_are_stable() {
        assert_eq!(OffloadMode::Vulkan.as_str(), "vulkan");
        assert_eq!(OffloadMode::PartialOffload.as_str(), "partial_offload");
        assert_eq!(OffloadMode::Cpu.as_str(), "cpu");
    }
}
