// Planner / tuner. Maps hardware + benchmark numbers onto model packs and
// predicts speeds. Also owns the tuning knobs (presets, threads, GPU offload)
// and the `check` / `benchmark` report builders.
//
// Pure functions only, except diaglog logging. The wiring into main.rs (CLI
// subcommands `check` and `bench`) lands in a follow-up wave; the public API
// is listed in the knobs/report sections below.
#![allow(dead_code)]

use crate::catalog::{self, ModelSpec, Pack};
use crate::diaglog;
use crate::hw::{BenchReport, HwReport};
use crate::json::Json;
use std::time::Instant;

const GIB: f64 = 1073741824.0;

// ---------------------------------------------------------------------------
// Tuning knobs
// ---------------------------------------------------------------------------

/// Presets, in the order they are listed in help output.
pub const PRESETS: &[&str] = &["balanced", "max-speed", "low-vram", "pascal-4gb"];

/// (environment variable, knob key). CLI flags use the same key: `--threads=4`.
pub const ENV_KNOBS: &[(&str, &str)] = &[
    ("LM_TUNE_PRESET", "preset"),
    ("LMX_TUNE_PRESET", "preset"),
    ("LM_MAX_SPEED", "max-speed"),
    ("LM_THREADS", "threads"),
    ("LM_VRAM_RESERVE_GIB", "vram-reserve-gib"),
    ("LM_GPU_EXPERT_CAP", "gpu-expert-cap"),
];

/// Effective tuning configuration. Build with `resolve_knobs` (env + CLI) or
/// `env_knobs` (env only).
#[derive(Clone, Debug)]
pub struct Knobs {
    /// "balanced" | "max-speed" | "low-vram".
    pub preset: &'static str,
    /// Pick the fastest fitting plan instead of the highest-quality one.
    pub max_speed: bool,
    /// CPU threads for RAM streaming. None = use the benchmarked thread count.
    pub threads: Option<usize>,
    /// GiB of VRAM held back for the desktop/compositor, on top of the runtime reserve.
    pub vram_reserve_gib: f64,
    /// Fraction (0.05..=1.0) of experts allowed to live in VRAM. 1.0 = no cap.
    pub gpu_expert_cap: f64,
    /// Where each active setting came from, for diagnostics.
    pub sources: Vec<String>,
}

fn preset_knobs(name: &'static str) -> Knobs {
    let (preset, max_speed, threads, reserve, cap) = match name {
        "max-speed" => ("max-speed", true, None, 0.0, 1.0),
        // Low-VRAM: hold back 1 GiB for the desktop, keep at most half the
        // experts in VRAM (rest stream from RAM), and use 4 RAM threads so the
        // CPU side does not starve the GPU driver.
        "low-vram" => ("low-vram", false, Some(4), 1.0, 0.5),
        // Pascal 4 GB alias: max-speed scheduling, every logical CPU thread for
        // RAM streaming, and the engine's default expert cache (no GPU cap).
        "pascal-4gb" => ("pascal-4gb", true, Some(logical_threads()), 0.0, 1.0),
        _ => ("balanced", false, None, 0.0, 1.0),
    };
    Knobs {
        preset,
        max_speed,
        threads,
        vram_reserve_gib: reserve,
        gpu_expert_cap: cap,
        sources: Vec::new(),
    }
}

/// Logical CPU threads visible to the process (1 if unknown).
fn logical_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The preset this name is an alias of, if any. Alias presets reuse that preset's behaviour.
pub fn preset_alias_of(name: &str) -> Option<&'static str> {
    match name {
        "pascal-4gb" => Some("max-speed"),
        _ => None,
    }
}

/// Active preset plus the effective thread and cache settings, for `check` reports.
pub fn preset_json(k: &Knobs, b: &Budget) -> Json {
    Json::obj()
        .set("name", k.preset)
        .set("alias_of", match preset_alias_of(k.preset) {
            Some(a) => Json::from(a),
            None => Json::Null,
        })
        .set("max_speed", k.max_speed)
        .set("threads_requested", k.threads.map(|t| t as f64))
        .set("threads_effective", if b.threads == 0 { None } else { Some(b.threads as f64) })
        .set("gpu_expert_cap", k.gpu_expert_cap)
        .set("vram_reserve_gib", k.vram_reserve_gib)
}

impl Default for Knobs {
    fn default() -> Self {
        preset_knobs("balanced")
    }
}

impl Knobs {
    /// True when no knob deviates from the balanced defaults.
    pub fn is_default(&self) -> bool {
        self.preset == "balanced" && !self.max_speed && self.threads.is_none() && self.vram_reserve_gib == 0.0 && self.gpu_expert_cap == 1.0
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("preset", self.preset)
            .set("max_speed", self.max_speed)
            .set("threads", self.threads.map(|t| t as f64))
            .set("vram_reserve_gb", self.vram_reserve_gib)
            .set("gpu_expert_cap", self.gpu_expert_cap)
            .set("default", self.is_default())
            .set("sources", self.sources.iter().map(|s| Json::from(s.as_str())).collect::<Vec<Json>>())
    }
}

fn parse_bool(s: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!("expected 0/1, got {s:?}")),
    }
}

fn parse_f64(s: &str, lo: f64, hi: f64) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= lo && *x <= hi)
        .ok_or_else(|| format!("expected a number in [{lo}, {hi}], got {s:?}"))
}

/// Resolve knobs from the environment, then CLI args (`--key[=value]`).
/// Precedence: preset (last wins) sets the base; each explicit override then
/// replaces that field. CLI beats env. Unknown args are ignored so the caller
/// can pass its whole argv.
pub fn resolve_knobs(args: &[String]) -> Result<Knobs, String> {
    let mut items: Vec<(String, String, String)> = Vec::new();
    for (env, key) in ENV_KNOBS {
        if let Ok(v) = std::env::var(env) {
            let v = v.trim();
            if !v.is_empty() {
                items.push((key.to_string(), v.to_string(), format!("env {env}")));
            }
        }
    }
    for a in args {
        let Some(rest) = a.strip_prefix("--") else { continue };
        let (key, value) = match rest.split_once('=') {
            Some((k, v)) => (k, v.to_string()),
            None => (rest, "1".to_string()),
        };
        if ENV_KNOBS.iter().any(|(_, k)| *k == key) {
            items.push((key.to_string(), value, format!("cli --{key}")));
        }
    }

    let preset_name = items
        .iter()
        .rev()
        .find(|(k, _, _)| k == "preset")
        .map(|(_, v, _)| v.clone())
        .unwrap_or_else(|| "balanced".to_string());
    let preset: &'static str = PRESETS
        .iter()
        .copied()
        .find(|p| *p == preset_name)
        .ok_or_else(|| format!("unknown preset {preset_name:?}; expected one of {}", PRESETS.join(", ")))?;

    let mut k = preset_knobs(preset);
    k.sources.push(format!("preset {preset}"));
    for (key, value, src) in &items {
        match key.as_str() {
            "preset" => continue,
            "max-speed" => k.max_speed = parse_bool(value).map_err(|e| format!("{src}: {e}"))?,
            "threads" => {
                let n: usize = value
                    .parse()
                    .ok()
                    .filter(|n: &usize| *n >= 1)
                    .ok_or_else(|| format!("{src}: threads must be a whole number >= 1, got {value:?}"))?;
                k.threads = Some(n);
            }
            "vram-reserve-gib" => k.vram_reserve_gib = parse_f64(value, 0.0, 16.0).map_err(|e| format!("{src}: {e}"))?,
            "gpu-expert-cap" => k.gpu_expert_cap = parse_f64(value, 0.05, 1.0).map_err(|e| format!("{src}: {e}"))?,
            _ => {}
        }
        k.sources.push(format!("{src}={value}"));
    }
    Ok(k)
}

/// Knobs from the environment only. Bad values are logged and ignored.
pub fn env_knobs() -> Knobs {
    match resolve_knobs(&[]) {
        Ok(k) => k,
        Err(e) => {
            diaglog::log("warn", "tuner", format!("ignoring tuning env: {e}"), Json::obj());
            Knobs::default()
        }
    }
}

/// Log the active knobs to diaglog. No-op when everything is default.
pub fn log_knobs(k: &Knobs, scope: &str) {
    if k.is_default() {
        return;
    }
    diaglog::log(
        "info",
        scope,
        format!(
            "tuning knobs: preset={} max_speed={} threads={} vram_reserve={:.2}GiB gpu_expert_cap={:.2}",
            k.preset,
            k.max_speed,
            k.threads.map(|t| t.to_string()).unwrap_or_else(|| "auto".into()),
            k.vram_reserve_gib,
            k.gpu_expert_cap
        ),
        k.to_json(),
    );
}

/// Human-readable help for the knobs. Suitable for `--help` output.
pub fn knobs_help() -> String {
    let mut s = String::from("Tuning knobs (CLI flag or env var; CLI wins):\n");
    s.push_str("  --preset=NAME       LM_TUNE_PRESET   balanced (default) | max-speed | low-vram\n");
    s.push_str("  --max-speed[=0|1]   LM_MAX_SPEED     pick the fastest fitting plan instead of the best quality\n");
    s.push_str("  --threads=N         LM_THREADS       RAM streaming threads (default: benchmarked count)\n");
    s.push_str("  --vram-reserve-gib=X LM_VRAM_RESERVE_GIB  hold back X GiB of VRAM (0..16)\n");
    s.push_str("  --gpu-expert-cap=F  LM_GPU_EXPERT_CAP  max fraction of experts in VRAM (0.05..1.0)\n");
    s.push_str("Presets:\n");
    s.push_str("  balanced   defaults\n");
    s.push_str("  max-speed  fastest fitting plan\n");
    s.push_str("  low-vram   reserve 1 GiB VRAM, cap experts in VRAM at 50%, 4 threads\n");
    s.push_str("  pascal-4gb alias of max-speed: all logical threads, default expert cache (GPU cap 1.0). Also LMX_TUNE_PRESET=pascal-4gb\n");
    s
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Budget {
    pub cpu_only: bool,
    pub usable_vram_gib: f64,
    pub ram_total_gib: f64,
    pub ram_budget_gib: f64,
    pub gpu_bw_gbs: f64,
    pub ram_bw_gbs: f64,
    pub pcie_gbs: f64,
    pub measured: bool,
    /// RAM streaming threads in effect (0 = unknown / not benchmarked).
    pub threads: usize,
    pub max_speed: bool,
    pub gpu_expert_cap: f64,
    pub vram_reserve_gib: f64,
}

const VRAM_RUNTIME_GIB: f64 = 0.75;
const RAM_RESERVED_GIB: f64 = 4.5 + 1.5 + 1.0 + 0.75;
const STEP_FIXED_S: f64 = 0.0015;
const LAYER_SYNC_S: f64 = 0.00012;
const GPU_DENSE_EFF: f64 = 0.85;
const GPU_EXPERT_EFF: f64 = 0.5;
const CPU_EXPERT_EFF: f64 = 0.45;
const CPU_ONLY_EFF: f64 = 0.32;
const SSD_GBS: f64 = 1.5;
const MAX_DISK_SHARE: f64 = 0.06;

impl Budget {
    pub fn from(hw: &HwReport, bench: Option<&BenchReport>) -> Budget {
        Budget::with_knobs(hw, bench, &Knobs::default())
    }

    /// Budget with tuning knobs applied: VRAM reserve, expert residency cap,
    /// max-speed flag and RAM thread count (scales RAM bandwidth).
    pub fn with_knobs(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs) -> Budget {
        let gpu = hw.primary_gpu().filter(|g| g.discrete);
        let usable_raw_gib = gpu.map(|g| g.usable_vram_bytes() as f64 / GIB).unwrap_or(0.0);
        let usable_vram_gib = (usable_raw_gib - k.vram_reserve_gib).max(0.0);
        let cpu_only = gpu.is_none() || usable_vram_gib < 2.5;
        let ram_total_gib = hw.ram.total_bytes as f64 / GIB;

        let est_ram_bw = {
            let mts = hw.ram.speed_mts() as f64;
            if mts > 0.0 { mts * 16.0 / 1000.0 * 0.75 } else { 30.0 }
        };
        let gb = bench.and_then(|b| b.gpu.as_ref());

        let bench_threads = bench.map(|b| b.ram_threads.max(1)).unwrap_or(0);
        let threads = match (k.threads, bench_threads) {
            (Some(t), 0) => t,
            (Some(t), bt) => t.min(bt),
            (None, bt) => bt,
        };
        let ram_bw_full = bench.map(|b| b.ram_read_gbs).filter(|v| *v > 1.0).unwrap_or(est_ram_bw);
        // Scale RAM bandwidth between the 1-thread and full-thread measurements.
        let ram_bw_gbs = match bench {
            Some(b) if bench_threads > 1 && threads < bench_threads => {
                let one = b.ram_read_gbs_1t.max(0.5).min(ram_bw_full);
                if threads <= 1 {
                    one
                } else {
                    let f = (threads - 1) as f64 / (bench_threads - 1) as f64;
                    one + (ram_bw_full - one) * f
                }
            }
            _ => ram_bw_full,
        };

        Budget {
            cpu_only,
            usable_vram_gib,
            ram_total_gib,
            ram_budget_gib: (ram_total_gib - RAM_RESERVED_GIB).max(2.0),
            gpu_bw_gbs: gb.map(|g| g.vram_bw_gbs).filter(|v| *v > 1.0).unwrap_or(250.0),
            ram_bw_gbs,
            pcie_gbs: gb.map(|g| g.h2d_gbs).filter(|v| *v > 0.1).unwrap_or(12.0),
            measured: bench.is_some(),
            threads,
            max_speed: k.max_speed,
            gpu_expert_cap: k.gpu_expert_cap,
            vram_reserve_gib: k.vram_reserve_gib,
        }
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("cpu_only", self.cpu_only)
            .set("usable_vram_gb", self.usable_vram_gib)
            .set("ram_total_gb", self.ram_total_gib)
            .set("ram_budget_gb", self.ram_budget_gib)
            .set("gpu_bw_gbs", self.gpu_bw_gbs)
            .set("ram_bw_gbs", self.ram_bw_gbs)
            .set("pcie_gbs", self.pcie_gbs)
            .set("measured", self.measured)
            .set("threads", if self.threads == 0 { None } else { Some(self.threads as f64) })
            .set("max_speed", self.max_speed)
            .set("gpu_expert_cap", self.gpu_expert_cap)
            .set("vram_reserve_gb", self.vram_reserve_gib)
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub pack_id: &'static str,
    pub pack_label: &'static str,
    pub pack_note: &'static str,
    pub pack_rank: u8,
    pub mode: &'static str,
    pub vram_cache_gib: f64,
    pub experts_resident: u32,
    pub residency: f64,
    pub hit_rate: f64,
    pub ram_needed_gib: f64,
    pub vram_needed_gib: f64,
    pub download_gb: f64,
    pub tok_s_low: f64,
    pub tok_s_high: f64,
    pub tok_s_ceiling: f64,
    pub prefill_8k_s: f64,
}

pub fn hit_rate(residency: f64, dynamic: bool) -> f64 {
    let h = 1.0 - (1.0 - residency.clamp(0.0, 1.0)).powf(3.9);
    (h + if dynamic { 0.03 } else { 0.0 }).min(if residency >= 1.0 { 1.0 } else { 0.97 })
}

fn packs_for(m: &ModelSpec) -> Vec<Pack> {
    match m.native_expert_bpw {
        Some(_) => vec![catalog::NATIVE_PACK],
        None => catalog::PACKS.to_vec(),
    }
}

pub fn plan_model(m: &ModelSpec, pack: &Pack, b: &Budget) -> Option<Plan> {
    let expert_params_each = m.expert_params / m.expert_count as f64;
    let n = m.expert_count as f64;
    let download_gb = (n * expert_params_each * (pack.hot_bpw + if pack.hot_bpw != pack.cold_bpw { pack.cold_bpw } else { 0.0 }) / 8.0 + m.body_params * pack.body_bpw / 8.0 + m.embed_params * 4.5 / 8.0) / 1e9 + m.side_table_gb;
    estimate(m, pack.hot_bpw, pack.cold_bpw, pack.body_bpw, download_gb, (pack.id, pack.label, pack.note, pack.rank), b)
}

pub fn plan_variant(m: &ModelSpec, v: &catalog::Variant, b: &Budget) -> Option<Plan> {
    estimate(m, v.expert_bpw, v.expert_bpw, v.body_bpw, v.download_gb, (v.id, v.label, v.note, 3), b)
}

fn estimate(m: &ModelSpec, hot_bpw: f64, cold_bpw: f64, body_bpw: f64, download_gb: f64, id: (&'static str, &'static str, &'static str, u8), b: &Budget) -> Option<Plan> {
    let bytes = |params: f64, bpw: f64| params * bpw / 8.0;
    let expert_params_each = m.expert_params / m.expert_count as f64;
    let hot_each = bytes(expert_params_each, hot_bpw);
    let cold_each = bytes(expert_params_each, cold_bpw);
    let body = bytes(m.body_params, body_bpw);
    let embed = bytes(m.embed_params, 4.5);
    let n = m.expert_count as f64;
    let routed_hot = bytes(m.routed_params_per_token, hot_bpw);
    let routed_cold = bytes(m.routed_params_per_token, cold_bpw);
    let sync = m.layers as f64 * LAYER_SYNC_S;
    let (pack_id, pack_label, pack_note, pack_rank) = id;

    if b.cpu_only {
        let ram_needed = (n * cold_each + body + embed) / GIB;
        let ram_share = (b.ram_budget_gib * GIB - body - embed).max(0.0) / (n * cold_each);
        let disk_share = 1.0 - hit_rate(ram_share.min(1.0), false);
        if ram_share < 0.25 || disk_share > MAX_DISK_SHARE {
            return None;
        }
        let step = (routed_cold * (1.0 - disk_share) + body) / 1e9 / (b.ram_bw_gbs * CPU_ONLY_EFF) + disk_share * routed_cold / 1e9 / SSD_GBS + STEP_FIXED_S;
        let ceil = 1.0 / step;
        return Some(Plan {
            pack_id,
            pack_label,
            pack_note,
            pack_rank,
            mode: if disk_share > 0.001 { "cpu-disk" } else { "cpu-only" },
            vram_cache_gib: 0.0,
            experts_resident: 0,
            residency: 0.0,
            hit_rate: 0.0,
            ram_needed_gib: ram_needed.min(b.ram_budget_gib),
            vram_needed_gib: 0.0,
            download_gb,
            tok_s_low: ceil * 0.75,
            tok_s_high: ceil,
            tok_s_ceiling: ceil,
            prefill_8k_s: 8192.0 / 40.0,
        });
    }

    let vram_for_model = b.usable_vram_gib - VRAM_RUNTIME_GIB - m.kv_gb_32k;
    let cache_gib = vram_for_model - body / GIB;
    if cache_gib < 0.0 {
        return None;
    }
    // GPU offload knob: never keep more than gpu_expert_cap of the experts in VRAM.
    let resident = ((cache_gib * GIB) / hot_each).floor().min(n).min((n * b.gpu_expert_cap).floor());
    let residency = resident / n;
    let ram_slots = ((b.ram_budget_gib * GIB - embed).max(0.0) / cold_each).min(n);
    let dynamic = ram_slots >= n;
    let ram_reach = if dynamic { 1.0 } else { ((resident + ram_slots) / n).min(1.0) };
    let h_gpu = hit_rate(residency, dynamic);
    let h_mem = hit_rate(ram_reach, false).max(h_gpu);
    let disk_share = 1.0 - h_mem;
    if residency < 1.0 && disk_share > MAX_DISK_SHARE {
        return None;
    }
    let mode = if residency >= 1.0 {
        "all-in-vram"
    } else if dynamic {
        "dynamic-cache"
    } else if disk_share > 0.001 {
        "disk-assisted"
    } else {
        "per-chat-cache"
    };
    let ram_needed = if residency >= 1.0 { embed / GIB } else { ((ram_slots * cold_each) + embed) / GIB };

    let dense_s = body / 1e9 / (b.gpu_bw_gbs * GPU_DENSE_EFF);
    let hits_s = h_gpu * routed_hot / 1e9 / (b.gpu_bw_gbs * GPU_EXPERT_EFF);
    let cpu_s = (h_mem - h_gpu) * routed_cold / 1e9 / (b.ram_bw_gbs * CPU_EXPERT_EFF) + disk_share * routed_cold / 1e9 / SSD_GBS;
    let step = dense_s + hits_s.max(cpu_s) + sync + STEP_FIXED_S;
    let ceil = 1.0 / step;

    let stream_gb = (n - resident) * hot_each / 1e9;
    let prefill_8k_s = 4.0 * stream_gb / b.pcie_gbs.max(0.5) + 8192.0 * (m.routed_params_per_token + m.body_params) * 2.0 / 1e12 / 4.0;

    Some(Plan {
        pack_id,
        pack_label,
        pack_note,
        pack_rank,
        mode,
        vram_cache_gib: cache_gib,
        experts_resident: resident as u32,
        residency,
        hit_rate: h_gpu,
        ram_needed_gib: ram_needed,
        vram_needed_gib: VRAM_RUNTIME_GIB + m.kv_gb_32k + body / GIB + resident * hot_each / GIB,
        download_gb,
        tok_s_low: ceil * 0.75,
        tok_s_high: ceil,
        tok_s_ceiling: ceil,
        prefill_8k_s,
    })
}

pub fn context_max(m: &ModelSpec, p: Option<&Plan>, b: &Budget) -> u32 {
    let per_token = m.kv_kb_per_token * 1024.0;
    let room = match p {
        Some(p) if !b.cpu_only => (b.usable_vram_gib - (p.vram_needed_gib - p.vram_cache_gib) - 1.0).max(0.0) * GIB,
        Some(_) => (b.ram_budget_gib - p.map(|p| p.ram_needed_gib).unwrap_or(0.0) - 1.0).max(0.0) * GIB,
        None => 0.0,
    };
    let fit = ((room / per_token) as u64).min(m.max_context as u64);
    const STEPS: [u64; 13] = [4096, 8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576];
    STEPS.iter().copied().filter(|s| *s <= fit).max().unwrap_or(4096) as u32
}

/// Pack-level guards shared by the default and max-speed selectors.
fn pack_acceptable(p: &Pack, plan: &Plan, b: &Budget) -> bool {
    if !b.cpu_only && plan.residency < 0.08 && p.rank > 1 {
        return false;
    }
    if p.id == "max" && (b.cpu_only || plan.residency < 0.5) {
        return false;
    }
    true
}

pub fn best_plan(m: &ModelSpec, b: &Budget) -> Option<Plan> {
    if !m.variants.is_empty() {
        let plans: Vec<(u8, Plan)> = m.variants.iter().filter_map(|v| plan_variant(m, v, b).map(|p| (v.quality, p))).collect();
        if b.max_speed {
            return plans.into_iter().map(|(_, p)| p).max_by(|x, y| x.tok_s_high.total_cmp(&y.tok_s_high));
        }
        let roomy = plans.iter().filter(|(_, p)| p.mode != "disk-assisted").max_by_key(|(q, _)| *q).map(|(_, p)| p.clone());
        return roomy.or_else(|| plans.into_iter().map(|(_, p)| p).max_by(|x, y| x.tok_s_high.total_cmp(&y.tok_s_high)));
    }
    let mut packs = packs_for(m);
    packs.sort_by(|x, y| y.rank.cmp(&x.rank));
    if b.max_speed {
        return packs
            .iter()
            .filter_map(|p| plan_model(m, p, b).filter(|plan| pack_acceptable(p, plan, b)))
            .max_by(|x, y| x.tok_s_high.total_cmp(&y.tok_s_high));
    }
    for p in &packs {
        if let Some(plan) = plan_model(m, p, b) {
            if pack_acceptable(p, &plan, b) {
                return Some(plan);
            }
        }
    }
    None
}

pub struct Tier {
    pub gpu_class: &'static str,
    pub headline: String,
    pub primary_target: bool,
}

pub fn tier(hw: &HwReport, b: &Budget) -> Tier {
    let vram = hw.primary_gpu().filter(|g| g.discrete).map(|g| g.vram_bytes as f64 / GIB).unwrap_or(0.0);
    let gpu_class = if b.cpu_only {
        "cpu"
    } else if vram < 5.0 {
        "4gb"
    } else if vram < 7.0 {
        "6gb"
    } else if vram < 10.5 {
        "8gb"
    } else if vram < 14.0 {
        "12gb"
    } else {
        "16gb+"
    };
    let ram = (hw.ram.installed_bytes as f64 / GIB).round();
    let headline = match gpu_class {
        "cpu" => format!("CPU-only PC · {ram:.0}GB RAM"),
        c => format!("{} GPU · {ram:.0}GB RAM", c.to_uppercase()),
    };
    Tier { gpu_class, headline, primary_target: gpu_class == "8gb" }
}

fn warnings(hw: &HwReport, b: &Budget) -> Vec<Json> {
    let mut w = Vec::new();
    let mut add = |level: &str, title: &str, text: String| {
        w.push(Json::obj().set("level", level).set("title", title).set("text", text));
    };
    if b.measured && !b.cpu_only && b.pcie_gbs < 9.0 {
        add(
            "info",
            "Narrow GPU link",
            format!(
                "Your GPU uploads at ~{:.1} GB/s (typical of PCIe 3.0 x8). Chat speed is mostly unaffected, but pasting long documents loads slower.",
                b.pcie_gbs
            ),
        );
    }
    if b.measured && b.ram_bw_gbs < 35.0 {
        add(
            "tip",
            "RAM is the speed limit",
            format!(
                "Measured RAM read speed is ~{:.0} GB/s. On 8GB GPUs, token speed scales almost directly with RAM speed — enabling XMP/DOCP in BIOS can help.",
                b.ram_bw_gbs
            ),
        );
    }
    if hw.ram.mismatched_sticks() {
        add(
            "tip",
            "Mismatched RAM sticks",
            "Your memory sticks are different sizes, so part of your RAM runs in single-channel mode at half speed.".to_string(),
        );
    }
    if b.ram_total_gib < 15.0 {
        add("warn", "Less than 16GB RAM", "Only the smallest packs fit. Close other apps before chatting.".to_string());
    }
    if let Some(g) = hw.primary_gpu() {
        if g.vram_budget_bytes.is_some() && g.discrete {
            let others = g.vram_bytes.saturating_sub(g.usable_vram_bytes()) as f64 / GIB;
            if others > 1.5 {
                add("info", "VRAM in use by other apps", format!("About {others:.1}GB of VRAM is taken by Windows and open apps. Closing games or GPU-heavy apps frees more room for experts."));
            }
        }
        if g.vendor_id == 0x1002 && g.coop_matrix_ext && !g.coop_matrix_usable() {
            add("info", "No matrix cores on this GPU", "Your Radeon has no matrix units, so LocalMaxxer uses its fast int8 dot-product path instead (and ignores the driver's emulated matrix mode).".to_string());
        }
        if g.vendor_id == 0x10DE {
            add("info", "NVIDIA GPU", "Running on Vulkan today; the CUDA fast path arrives in a later phase.".to_string());
        }
    }
    w
}

/// Recommendation using env-derived knobs (see `env_knobs`).
pub fn recommend(hw: &HwReport, bench: Option<&BenchReport>) -> Json {
    recommend_with(hw, bench, &env_knobs())
}

/// Recommendation with explicit knobs (e.g. resolved from CLI args).
pub fn recommend_with(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs) -> Json {
    log_knobs(k, "tuner.recommend");
    let b = Budget::with_knobs(hw, bench, k);
    let t = tier(hw, &b);
    let mut models: Vec<(ModelSpec, Option<Plan>)> = catalog::models().iter().map(|m| (*m, best_plan(m, &b))).collect();

    let best = models
        .iter()
        .filter(|(_, p)| p.as_ref().map(|p| (p.tok_s_low + p.tok_s_high) / 2.0 >= 18.0).unwrap_or(false))
        .max_by_key(|(m, p)| (m.smarts, p.as_ref().map(|p| p.pack_rank).unwrap_or(0)))
        .map(|(m, _)| m.id);
    let best_speed = models.iter().find(|(m, _)| Some(m.id) == best).and_then(|(_, p)| p.as_ref()).map(|p| p.tok_s_high).unwrap_or(0.0);
    let fastest = models
        .iter()
        .filter_map(|(m, p)| p.as_ref().map(|p| (m.id, p.tok_s_high)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|(id, s)| Some(*id) != best && *s >= best_speed * 1.1)
        .map(|(id, _)| id);

    models.sort_by(|(ma, pa), (mb, pb)| pb.is_some().cmp(&pa.is_some()).then(mb.smarts.cmp(&ma.smarts)));

    let list: Vec<Json> = models
        .iter()
        .map(|(m, p)| {
            let mut j = Json::obj()
                .set("id", m.id)
                .set("name", m.name)
                .set("short", m.short)
                .set("maker", m.maker)
                .set("released", m.released)
                .set("context", m.context)
                .set("blurb", m.blurb)
                .set("aa_index", m.aa_index)
                .set("available_in", m.phase)
                .set("mtp", m.has_mtp)
                .set("turbo", crate::runtime::drafter_dir(m.id).is_some())
                .set("arch", m.arch)
                .set("runs", crate::model::SUPPORTED.contains(&m.arch))
                .set("tools", matches!(m.arch, "qwen4exp" | "qwen35moe" | "qwen3moe" | "lfm2moe"))
                .set("fits", p.is_some())
                .set("best", Some(m.id) == best)
                .set("fastest", Some(m.id) == fastest);
            j.push("context_max_model", m.max_context as u64);
            j.push("context_max", context_max(m, p.as_ref(), &b) as u64);
            j.push("kv_kb_per_token", m.kv_kb_per_token);
            let vs: Vec<Json> = m
                .variants
                .iter()
                .map(|v| {
                    let p = plan_variant(m, v, &b);
                    Json::obj()
                        .set("id", v.id)
                        .set("label", v.label)
                        .set("download_gb", v.download_gb)
                        .set("fits", p.as_ref().map(|p| p.mode != "disk-assisted").unwrap_or(false))
                        .set("tok_s", p.as_ref().map(|p| p.tok_s_high))
                })
                .collect();
            j.push("variants", vs);
            if let Some(p) = p {
                j.push(
                    "plan",
                    Json::obj()
                        .set("pack", p.pack_id)
                        .set("pack_label", p.pack_label)
                        .set("pack_note", p.pack_note)
                        .set("mode", p.mode)
                        .set("tok_s_low", p.tok_s_low)
                        .set("tok_s_high", p.tok_s_high)
                        .set("tok_s_ceiling", p.tok_s_ceiling)
                        .set("hit_rate", p.hit_rate)
                        .set("experts_resident", p.experts_resident)
                        .set("residency", p.residency)
                        .set("vram_cache_gb", p.vram_cache_gib)
                        .set("vram_needed_gb", p.vram_needed_gib)
                        .set("ram_needed_gb", p.ram_needed_gib)
                        .set("download_gb", p.download_gb)
                        .set("prefill_8k_s", p.prefill_8k_s),
                );
            }
            j
        })
        .collect();

    Json::obj()
        .set("tier", Json::obj().set("gpu_class", t.gpu_class).set("headline", t.headline).set("primary_target", t.primary_target))
        .set("budget", b.to_json())
        .set("knobs", k.to_json())
        .set("warnings", warnings(hw, &b))
        .set("models", list)
        .set(
            "estimate_note",
            "Speeds come from LocalMaxxer's cost model, calibrated on real runs of the engine and scaled by your measured RAM, VRAM and PCIe speeds.",
        )
}

// ---------------------------------------------------------------------------
// Explanations and `check` report
// ---------------------------------------------------------------------------

fn explain_item(field: &str, value: String, why: String) -> Json {
    Json::obj().set("field", field).set("value", value).set("why", why)
}

/// Why each plan field has the value it does. One entry per plan field.
pub fn explain_plan(m: &ModelSpec, p: &Plan, b: &Budget) -> Vec<Json> {
    let n = m.expert_count;
    let pack_why = if !m.variants.is_empty() {
        "A fixed variant. Picked as the highest-quality variant that streams no experts from SSD (fastest fitting variant if none do).".to_string()
    } else if b.max_speed {
        "max-speed: the fastest pack whose residency and disk guards pass.".to_string()
    } else {
        "Highest-rank pack that passes the guards (residency >= 8% unless it is the base pack, and no disk-streaming overflow). Lower packs are used only when higher ones do not fit.".to_string()
    };
    let mode_why = match p.mode {
        "all-in-vram" => "Every expert fits in VRAM after the dense body and 32K KV cache.".to_string(),
        "dynamic-cache" => "RAM holds all cold experts, so the VRAM cache is refreshed on demand.".to_string(),
        "disk-assisted" => "Not all experts fit in VRAM or RAM; the rest stream from SSD.".to_string(),
        "per-chat-cache" => "Experts split across VRAM and RAM; the VRAM cache is kept per chat.".to_string(),
        "cpu-only" => "No usable discrete GPU (or under 2.5 GiB VRAM after reserve): experts run from RAM.".to_string(),
        "cpu-disk" => "No usable discrete GPU, and RAM cannot hold every expert, so some stream from SSD.".to_string(),
        other => format!("Mode {other}."),
    };
    let cap_note = if b.gpu_expert_cap < 1.0 { format!(", capped at {:.0}% by gpu-expert-cap", b.gpu_expert_cap * 100.0) } else { String::new() };
    vec![
        explain_item("pack", p.pack_label.to_string(), pack_why),
        explain_item("mode", p.mode.to_string(), mode_why),
        explain_item(
            "experts_resident",
            format!("{}/{}", p.experts_resident, n),
            format!("VRAM cache of {:.2} GiB divided by one hot expert, rounded down, and capped at all experts{cap_note}.", p.vram_cache_gib),
        ),
        explain_item(
            "residency",
            format!("{:.0}%", p.residency * 100.0),
            "experts_resident / expert_count.".to_string(),
        ),
        explain_item(
            "hit_rate",
            format!("{:.0}%", p.hit_rate * 100.0),
            "Share of routed-expert reads served from VRAM: 1 - (1 - residency)^3.9, +3% when dynamic, capped at 97% unless fully resident.".to_string(),
        ),
        explain_item(
            "vram_cache_gb",
            format!("{:.2}", p.vram_cache_gib),
            format!(
                "Usable VRAM {:.2} GiB - runtime {:.2} - KV cache at 32K {:.2} - dense body.",
                b.usable_vram_gib, VRAM_RUNTIME_GIB, m.kv_gb_32k
            ),
        ),
        explain_item(
            "ram_needed_gb",
            format!("{:.2}", p.ram_needed_gib),
            format!("Cold experts that fit the RAM budget of {:.1} GiB (total {:.1} minus {:.2} reserved), plus embeddings.", b.ram_budget_gib, b.ram_total_gib, RAM_RESERVED_GIB),
        ),
        explain_item(
            "tok_s",
            format!("{:.1}-{:.1}", p.tok_s_low, p.tok_s_high),
            format!(
                "Bandwidth model: dense read at {:.0} GB/s x {:.2} + max(VRAM hits, RAM misses) + layer sync + fixed overhead. Low = 75% of high.",
                b.gpu_bw_gbs, GPU_DENSE_EFF
            ),
        ),
        explain_item(
            "ram_bw",
            format!("{:.1} GB/s", b.ram_bw_gbs),
            if b.threads == 0 {
                "Estimated from RAM speed (not benchmarked).".to_string()
            } else {
                format!("Measured RAM read bandwidth scaled for {} thread(s).", b.threads)
            },
        ),
        explain_item(
            "prefill_8k_s",
            format!("{:.0}s", p.prefill_8k_s),
            format!("An 8K prompt streams missing experts over PCIe at {:.1} GB/s, plus compute.", b.pcie_gbs),
        ),
        explain_item(
            "download_gb",
            format!("{:.1}", p.download_gb),
            "Pack bit-widths applied to hot and cold experts, dense body, and embeddings.".to_string(),
        ),
    ]
}

fn plan_json(p: &Plan) -> Json {
    Json::obj()
        .set("pack", p.pack_id)
        .set("pack_label", p.pack_label)
        .set("mode", p.mode)
        .set("tok_s_low", p.tok_s_low)
        .set("tok_s_high", p.tok_s_high)
        .set("experts_resident", p.experts_resident)
        .set("residency", p.residency)
        .set("vram_cache_gb", p.vram_cache_gib)
        .set("ram_needed_gb", p.ram_needed_gib)
        .set("download_gb", p.download_gb)
}

/// Pushes the resolved knobs into the GPU scheduler (gpu.rs). Logs under scope `speed` when
/// max-speed is on. Only scheduling changes; no numerical behaviour depends on it.
pub fn apply_to_gpu(k: &Knobs) {
    crate::gpu::set_max_speed(k.max_speed);
    if k.max_speed {
        diaglog::log("info", "speed", format!("max-speed knob active: {}", crate::gpu::speed_changes().join("; ")), crate::gpu::decode_settings());
    }
}

/// `check` subcommand report: hardware, tier, budget, knobs, and for every
/// catalog model the chosen plan with a per-field explanation.
pub fn check_report(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs) -> Json {
    apply_to_gpu(k);
    log_knobs(k, "tuner.check");
    let b = Budget::with_knobs(hw, bench, k);
    let t = tier(hw, &b);
    let models: Vec<Json> = catalog::models()
        .iter()
        .map(|m| {
            let p = best_plan(m, &b);
            let mut j = Json::obj().set("id", m.id).set("name", m.name).set("fits", p.is_some());
            match &p {
                Some(p) => {
                    j.push("plan", plan_json(p));
                    j.push("context_max", context_max(m, Some(p), &b) as u64);
                    j.push("why", explain_plan(m, p, &b));
                }
                None => {
                    j.push("reason", "No pack passes the VRAM, RAM and SSD-streaming guards with this budget.");
                }
            }
            j
        })
        .collect();
    Json::obj()
        .set("tier", Json::obj().set("gpu_class", t.gpu_class).set("headline", t.headline))
        .set("hardware", hw.to_json())
        .set("benchmarked", bench.is_some())
        .set("budget", b.to_json())
        .set("decode_path", crate::gpu::decode_settings())
        .set("active_preset", preset_json(k, &b))
        .set("models", models)
}

/// Plain-text version of `check_report`, for terminal output.
pub fn check_text(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs) -> String {
    let b = Budget::with_knobs(hw, bench, k);
    let t = tier(hw, &b);
    let mut s = String::new();
    s.push_str(&format!("LocalMaxxer check: {}\n", t.headline));
    s.push_str(&format!(
        "  VRAM usable {:.2} GiB (reserve {:.2}), RAM {:.1} GiB (budget {:.1}), GPU BW {:.0} GB/s, RAM BW {:.1} GB/s, PCIe {:.1} GB/s{}\n",
        b.usable_vram_gib,
        b.vram_reserve_gib,
        b.ram_total_gib,
        b.ram_budget_gib,
        b.gpu_bw_gbs,
        b.ram_bw_gbs,
        b.pcie_gbs,
        if b.measured { "" } else { "  (not benchmarked: estimates)" }
    ));
    let alias = preset_alias_of(k.preset).map(|a| format!(" (alias of {a})")).unwrap_or_default();
    s.push_str(&format!(
        "  Active preset: {}{} · max_speed={} · threads requested={} effective={} · GPU expert cap {:.2}{}\n",
        k.preset,
        alias,
        k.max_speed,
        k.threads.map(|t| t.to_string()).unwrap_or_else(|| "auto".into()),
        if b.threads == 0 { "auto".to_string() } else { b.threads.to_string() },
        k.gpu_expert_cap,
        if k.gpu_expert_cap >= 1.0 { " (no cap, default)" } else { "" }
    ));
    for m in catalog::models() {
        match best_plan(m, &b) {
            Some(p) => {
                s.push_str(&format!(
                    "\n{} -> {} [{}] {:.1}-{:.1} tok/s, experts on GPU {}/{}\n",
                    m.name, p.pack_label, p.mode, p.tok_s_low, p.tok_s_high, p.experts_resident, m.expert_count
                ));
                for e in explain_plan(m, &p, &b) {
                    s.push_str(&format!(
                        "    {:<17} = {:<12} {}\n",
                        e.str_of("field").unwrap_or(""),
                        e.str_of("value").unwrap_or(""),
                        e.str_of("why").unwrap_or("")
                    ));
                }
            }
            None => s.push_str(&format!("\n{}: does not fit this budget\n", m.name)),
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Benchmark report
// ---------------------------------------------------------------------------

/// Measurements from one real generation run. Filled by the caller.
#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub model_id: String,
    pub pack_id: String,
    /// Threads used for the run (0 = auto).
    pub threads: usize,
    /// Model load wall time, seconds.
    pub load_s: f64,
    /// Time to first token, seconds (prefill included).
    pub ttft_s: f64,
    /// Generated tokens, excluding the first (decode phase).
    pub tokens: u64,
    /// Decode wall time, seconds.
    pub decode_s: f64,
    /// Peak process RAM and VRAM in GiB (0 = not measured).
    pub ram_gib: f64,
    pub vram_gib: f64,
}

impl GenStats {
    pub fn tok_s(&self) -> f64 {
        if self.decode_s > 0.0 { self.tokens as f64 / self.decode_s } else { 0.0 }
    }
}

/// Run `f` and return its value with elapsed seconds.
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let v = f();
    (v, t.elapsed().as_secs_f64())
}

/// Resident set size of this process in GiB, via `ps`. None if unavailable.
pub fn self_rss_gib() -> Option<f64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", pid.as_str()]).output().ok()?;
    let kb: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb * 1024.0 / GIB)
}

/// `benchmark` report: measured tok/s, TTFT, load time and memory, next to
/// the planner's prediction for the same model. Also logged to diaglog.
pub fn benchmark_report(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs, g: &GenStats) -> Json {
    let b = Budget::with_knobs(hw, bench, k);
    let tok = g.tok_s();
    let pred = catalog::models().iter().find(|m| m.id == g.model_id.as_str()).and_then(|m| best_plan(m, &b));
    let ratio = pred.as_ref().filter(|p| p.tok_s_high > 0.0).map(|p| tok / p.tok_s_high);
    let j = Json::obj()
        .set("model", g.model_id.as_str())
        .set("pack", g.pack_id.as_str())
        .set("threads", if g.threads == 0 { None } else { Some(g.threads as f64) })
        .set("tokens", g.tokens as f64)
        .set("decode_s", g.decode_s)
        .set("tok_s", tok)
        .set("ttft_s", g.ttft_s)
        .set("load_s", g.load_s)
        .set("memory", Json::obj().set("ram_gb", g.ram_gib).set("vram_gb", g.vram_gib))
        .set("predicted_tok_s_low", pred.as_ref().map(|p| p.tok_s_low))
        .set("predicted_tok_s_high", pred.as_ref().map(|p| p.tok_s_high))
        .set("measured_vs_predicted", ratio)
        .set("knobs", k.to_json())
        .set("budget", b.to_json());
    diaglog::log(
        "info",
        "bench",
        format!("benchmark {}: {:.2} tok/s, TTFT {:.2}s, load {:.2}s", g.model_id, tok, g.ttft_s, g.load_s),
        Json::obj().set("tok_s", tok).set("ttft_s", g.ttft_s).set("load_s", g.load_s).set("ram_gb", g.ram_gib).set("vram_gb", g.vram_gib),
    );
    j
}

/// Plain-text version of `benchmark_report`.
pub fn benchmark_text(hw: &HwReport, bench: Option<&BenchReport>, k: &Knobs, g: &GenStats) -> String {
    let b = Budget::with_knobs(hw, bench, k);
    let pred = catalog::models().iter().find(|m| m.id == g.model_id.as_str()).and_then(|m| best_plan(m, &b));
    let mut s = format!("Benchmark: {} [{}]\n", g.model_id, if g.pack_id.is_empty() { "-" } else { g.pack_id.as_str() });
    s.push_str(&format!("  tok/s     {:.2}  ({} tokens in {:.2}s)\n", g.tok_s(), g.tokens, g.decode_s));
    s.push_str(&format!("  TTFT      {:.2}s\n", g.ttft_s));
    s.push_str(&format!("  load      {:.2}s\n", g.load_s));
    if g.ram_gib > 0.0 || g.vram_gib > 0.0 {
        s.push_str(&format!("  memory    RAM {:.2} GiB, VRAM {:.2} GiB\n", g.ram_gib, g.vram_gib));
    } else {
        s.push_str("  memory    not measured\n");
    }
    s.push_str(&format!("  threads   {}\n", if g.threads == 0 { "auto".to_string() } else { g.threads.to_string() }));
    match pred {
        Some(p) => s.push_str(&format!("  predicted {:.1}-{:.1} tok/s ({} / {})\n", p.tok_s_low, p.tok_s_high, p.pack_label, p.mode)),
        None => s.push_str("  predicted does not fit this budget\n"),
    }
    s
}

// ---------------------------------------------------------------------------
// Simulation (unchanged behavior)
// ---------------------------------------------------------------------------

pub fn simulate(vram: f64, ram: f64, gpu_bw: f64, ram_bw: f64, pcie: f64) -> String {
    let b = Budget {
        cpu_only: vram < 2.5,
        usable_vram_gib: vram,
        ram_total_gib: ram,
        ram_budget_gib: (ram - RAM_RESERVED_GIB).max(2.0),
        gpu_bw_gbs: gpu_bw,
        ram_bw_gbs: ram_bw,
        pcie_gbs: pcie,
        measured: true,
        threads: 0,
        max_speed: false,
        gpu_expert_cap: 1.0,
        vram_reserve_gib: 0.0,
    };
    let mut out = format!(
        "Simulated PC: {vram:.1} GB usable VRAM ({gpu_bw:.0} GB/s), {ram:.0} GB RAM ({ram_bw:.0} GB/s, {:.1} GB for models), PCIe {pcie:.1} GB/s\n",
        b.ram_budget_gib
    );
    for m in catalog::models() {
        match best_plan(m, &b) {
            Some(p) => out.push_str(&format!(
                "  {:<18} {:<9} {:<15} {:>4.0}-{:<4.0} tok/s  experts on GPU {:>3.0}% (hits ~{:>2.0}%)  RAM {:>4.1} GB  8K paste ~{:.0}s\n",
                m.name, p.pack_label, p.mode, p.tok_s_low, p.tok_s_high, p.residency * 100.0, p.hit_rate * 100.0, p.ram_needed_gib, p.prefill_8k_s
            )),
            None => out.push_str(&format!("  {:<18} does not fit\n", m.name)),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// A/B benchmark comparison (e.g. CUDA vs Vulkan) with a decode regression guard
// ---------------------------------------------------------------------------

/// Decode throughput drop vs the reference (as a fraction) that raises a warning.
pub const DECODE_REGRESSION_THRESHOLD: f64 = 0.15;

/// diaglog scope used for A/B comparison entries.
pub const BENCH_AB_SCOPE: &str = "bench_ab";

/// Difference between a reference and a candidate `benchmark_report` (JSON from `benchmark_report`).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchDelta {
    pub model: String,
    pub ref_tok_s: f64,
    pub cand_tok_s: f64,
    /// (cand - ref) / ref * 100. None when the reference has no decode speed.
    pub tok_s_delta_pct: Option<f64>,
    pub ref_ttft_s: f64,
    pub cand_ttft_s: f64,
    /// (cand - ref) / ref * 100. Positive means the candidate's first token is slower.
    pub ttft_delta_pct: Option<f64>,
    /// True when the candidate decodes more than `DECODE_REGRESSION_THRESHOLD` slower than the reference.
    pub decode_regressed: bool,
}

/// True when `cand_tok_s` is more than `DECODE_REGRESSION_THRESHOLD` below `ref_tok_s`.
/// A reference of zero or less never counts as a regression.
pub fn decode_regressed(ref_tok_s: f64, cand_tok_s: f64) -> bool {
    ref_tok_s > 0.0 && cand_tok_s < ref_tok_s * (1.0 - DECODE_REGRESSION_THRESHOLD)
}

fn pct_delta(reference: f64, candidate: f64) -> Option<f64> {
    (reference > 0.0).then(|| (candidate - reference) / reference * 100.0)
}

/// Compare two `benchmark_report` JSON values. `reference` is the baseline (for example Vulkan),
/// `candidate` is the run under test (for example CUDA). Missing numbers read as 0.
pub fn compare_reports(reference: &Json, candidate: &Json) -> BenchDelta {
    let ref_tok_s = reference.num_of("tok_s").unwrap_or(0.0);
    let cand_tok_s = candidate.num_of("tok_s").unwrap_or(0.0);
    let ref_ttft_s = reference.num_of("ttft_s").unwrap_or(0.0);
    let cand_ttft_s = candidate.num_of("ttft_s").unwrap_or(0.0);
    BenchDelta {
        model: candidate
            .str_of("model")
            .or_else(|| reference.str_of("model"))
            .unwrap_or("")
            .to_string(),
        ref_tok_s,
        cand_tok_s,
        tok_s_delta_pct: pct_delta(ref_tok_s, cand_tok_s),
        ref_ttft_s,
        cand_ttft_s,
        ttft_delta_pct: pct_delta(ref_ttft_s, cand_ttft_s),
        decode_regressed: decode_regressed(ref_tok_s, cand_tok_s),
    }
}

impl BenchDelta {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("model", self.model.as_str())
            .set("ref_tok_s", self.ref_tok_s)
            .set("cand_tok_s", self.cand_tok_s)
            .set("tok_s_delta_pct", self.tok_s_delta_pct)
            .set("ref_ttft_s", self.ref_ttft_s)
            .set("cand_ttft_s", self.cand_ttft_s)
            .set("ttft_delta_pct", self.ttft_delta_pct)
            .set("decode_regressed", self.decode_regressed)
            .set("threshold_pct", DECODE_REGRESSION_THRESHOLD * 100.0)
    }
}

/// Log an A/B comparison to diaglog under `BENCH_AB_SCOPE`. `label` names the pair, for example
/// "cuda vs vulkan". A decode drop beyond the threshold logs at `warn`, everything else at `info`.
/// Returns the delta so callers can print or store it.
pub fn log_comparison(reference: &Json, candidate: &Json, label: &str) -> BenchDelta {
    let d = compare_reports(reference, candidate);
    let delta = d
        .tok_s_delta_pct
        .map(|p| format!("{p:+.1}%"))
        .unwrap_or_else(|| "n/a".to_string());
    let ttft = d
        .ttft_delta_pct
        .map(|p| format!("{p:+.1}%"))
        .unwrap_or_else(|| "n/a".to_string());
    if d.decode_regressed {
        diaglog::log(
            "warn",
            BENCH_AB_SCOPE,
            format!(
                "{label}: decode regression {delta} exceeds {:.0}% threshold ({:.2} -> {:.2} tok/s)",
                DECODE_REGRESSION_THRESHOLD * 100.0,
                d.ref_tok_s,
                d.cand_tok_s
            ),
            d.to_json(),
        );
    } else {
        diaglog::log(
            "info",
            BENCH_AB_SCOPE,
            format!(
                "{label}: decode {delta} ({:.2} -> {:.2} tok/s), TTFT {ttft}",
                d.ref_tok_s, d.cand_tok_s
            ),
            d.to_json(),
        );
    }
    d
}

/// Plain-text A/B summary of a comparison.
pub fn compare_text(d: &BenchDelta) -> String {
    let fmt = |p: Option<f64>| {
        p.map(|v| format!("{v:+.1}%"))
            .unwrap_or_else(|| "n/a".to_string())
    };
    let mut s = format!(
        "A/B: {}\n",
        if d.model.is_empty() {
            "-"
        } else {
            d.model.as_str()
        }
    );
    s.push_str(&format!(
        "  tok/s     {:.2} -> {:.2}  ({})\n",
        d.ref_tok_s,
        d.cand_tok_s,
        fmt(d.tok_s_delta_pct)
    ));
    s.push_str(&format!(
        "  TTFT      {:.2}s -> {:.2}s  ({})\n",
        d.ref_ttft_s,
        d.cand_ttft_s,
        fmt(d.ttft_delta_pct)
    ));
    if d.decode_regressed {
        s.push_str(&format!(
            "  WARNING   decode dropped more than {:.0}% vs reference\n",
            DECODE_REGRESSION_THRESHOLD * 100.0
        ));
    }
    s
}
