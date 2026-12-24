use crate::gpu::{self, Gpu, GpuWeight, Push};
use crate::model::Model;
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

pub const NB: usize = 256;
const DF_CK: u64 = 7;
const NBI: usize = 64;
const PIPE_MIN: usize = 32;
const ATTN_SPLIT: usize = 64;
const ZT: usize = 8;
const NSEL: usize = 512;
const MAX_KEYS: usize = NSEL * 4 + 4;
const KV_OWN: usize = usize::MAX;

#[derive(Clone, Copy)]
struct B {
    a: u64,
    b: vk::Buffer,
}

impl B {
    fn at(&self, floats: usize) -> u64 {
        self.a + (floats * 4) as u64
    }
}

#[derive(Clone)]
pub struct GSession {
    pub pos: usize,
    h1: u32,
    h2: u32,
}

/// Device handles one sequence owns. The kernels only read the handles installed in `GpuModel`
/// (conv, ssm, kc, vc, kblk, ikpart, ple_hist, state_bytes, snap_bufs, base_bufs, kv_slot,
/// kv_pages, ck). `GpuModel::activate` swaps the installed handles with a bank's, so switching
/// the sequence that owns the GPU costs no device copies. KV page contents live in the shared
/// slot pool; a bank only records which pool slots hold its pages.
struct SeqBank {
    conv: Vec<Option<B>>,
    ssm: Vec<Option<B>>,
    kc: Vec<Option<B>>,
    vc: Vec<Option<B>>,
    kblk: Vec<Option<B>>,
    ikpart: Vec<Option<B>>,
    ple_hist: B,
    state_bytes: Vec<(vk::Buffer, u64)>,
    snap_bufs: Vec<vk::Buffer>,
    base_bufs: Vec<vk::Buffer>,
    kv_slot: Vec<Vec<usize>>,
    kv_pages: usize,
    ck: HashMap<u64, (B, vk::Buffer, u64)>,
}

#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    r: usize,
    s: usize,
    rank: usize,
    qkvz: usize,
    ch: usize,
    d: usize,
    kh: usize,
    vh: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    ff: usize,
    ne: usize,
    nu: usize,
    pe: usize,
}

#[derive(Clone, Copy)]
struct Host {
    emb: usize,
    rope: usize,
    e: usize,
    routed: usize,
    meta: usize,
    meta_len: usize,
    pairs: usize,
    pw: usize,
    tp: usize,
    brope: usize,
}

pub struct GpuModel {
    pub g: Gpu,
    pub cpu: Arc<Model>,
    w: HashMap<String, GpuWeight>,
    sc: HashMap<&'static str, B>,
    conv: Vec<Option<B>>,
    ssm: Vec<Option<B>>,
    kc: Vec<Option<B>>,
    vc: Vec<Option<B>>,
    kblk: Vec<Option<B>>,
    ikpart: Vec<Option<B>>,
    idx: Option<(usize, usize)>,
    ple_hist: B,
    state_bytes: Vec<(vk::Buffer, u64)>,
    snap_bufs: Vec<vk::Buffer>,
    base_bufs: Vec<vk::Buffer>,
    hin: (u64, vk::Buffer, *mut u8),
    hout: (u64, vk::Buffer, *mut u8),
    dm: Dims,
    ho: Host,
    pub max_t: usize,
    pub t_gpu: f64,
    pub t_experts: f64,
    pub t_host: f64,
    t_fwd: f64,
    t_maint: f64,
    slow_calls: u64,
    t_slow: f64,
    slots: Vec<(u64, vk::Buffer, u64)>,
    slot_of: HashMap<usize, usize>,
    owner: Vec<Option<usize>>,
    slot_class: Vec<usize>,
    class_size: Vec<u64>,
    exp_ok: bool,
    exp_cap: usize,
    dense: Vec<bool>,
    rbias: u64,
    route_mode: u32,
    ebias: u64,
    mla_cache: Vec<Option<B>>,
    lscale: Vec<f32>,
    stream: Option<(u64, vk::Buffer, *mut u8)>,
    stream_cap: usize,
    streamed: u64,
    kv_pt: usize,
    kv_row: usize,
    kv_q8: bool,
    kv_page_bytes: u64,
    kv_pages: usize,
    kv_slot: Vec<Vec<usize>>,
    layer_class: Vec<usize>,
    counts: Vec<f32>,
    warm_stop: Arc<std::sync::atomic::AtomicBool>,
    cold: u32,
    exp_sizes: Vec<[usize; 3]>,
    exp_kind: Vec<[u32; 2]>,
    moe_x: Vec<bool>,
    grid: u64,
    pub hits: u64,
    pub misses: u64,
    pub swaps: u64,
    zs: Option<Zs>,
    defer_ple: bool,
    ple_req: (u32, u32, u32),
    bank: Option<Bank>,
    pipe: bool,
    pub mtp: bool,
    ck: HashMap<u64, (B, vk::Buffer, u64)>,
    ck_t: u32,
    ck_n: u32,
    want_argmax: bool,
    want_all: bool,
    pub lam: f32,
    pub prot: usize,
    pub draft_vocab: usize,
    pub drafter: Option<crate::turbo::Drafter>,
    pub tap_mode: u32,
    tap_row: usize,
    pub tap_layers: Vec<usize>,
    tap_buf: Option<B>,
    tap_rb: Option<(u64, vk::Buffer, *mut u8)>,
    pub head_all: bool,
    /// Device state of every sequence bank. The entry for the installed bank is `None`; its
    /// buffers are the fields above (see `activate` and `SeqBank`).
    seq_banks: Vec<Option<SeqBank>>,
    cur_bank: usize,
    xcache: Option<crate::runtime::ExpertRamCache>,
}

struct RawPtr(*mut u8);
unsafe impl Send for RawPtr {}
unsafe impl Sync for RawPtr {}

impl RawPtr {
    fn at(&self, off: usize) -> *mut u8 {
        unsafe { self.0.add(off) }
    }
}

struct Bank {
    sc: HashMap<&'static str, B>,
    hin: (u64, vk::Buffer, *mut u8),
    hout: (u64, vk::Buffer, *mut u8),
    stream: Option<(u64, vk::Buffer, *mut u8)>,
}

struct Zs {
    mail: (u64, vk::Buffer, *mut u8),
    slot_dev: B,
    tab: B,
    host_slot: Vec<u32>,
    dirty: bool,
    seq: u32,
    stride: usize,
    iters: u32,
    total: u32,
    cool: usize,
    redo: u64,
    guard: Vec<vk::Buffer>,
}

const ZS_DOOM: usize = 66;
const ZS_COOL: usize = 48;

unsafe impl Send for GpuModel {}
unsafe impl Sync for GpuModel {}

fn groups(n: usize, per: usize) -> u32 {
    n.div_ceil(per) as u32
}
/// Allocates the device buffers one sequence owns: recurrent state (conv/ssm and the PLE history)
/// with its snapshot and base copies, the KV page tables and block index keys of each attention
/// layer, and the MLA cache. MLA models run with one bank only, because their cache is not banked.
fn alloc_seq_bank(g: &mut Gpu, c: &crate::model::Config, dm: Dims, max_t: usize, sc_taps: usize, max_pages: usize, nblk: usize, ihd: usize, mtp: bool) -> Result<(SeqBank, Vec<Option<B>>), String> {
    let mut state_bytes = Vec::new();
    let mut conv = Vec::new();
    let mut ssm = Vec::new();
    let mut kc = Vec::new();
    let mut vc = Vec::new();
    let mut kblk = Vec::new();
    let mut ikpart = Vec::new();
    let mut mla_cache: Vec<Option<B>> = Vec::new();
    for l in 0..c.n_layer {
        if let Some((kvr, _, _)) = c.mla {
            let (a, b) = g.buffer((max_t * (kvr + c.rope_dims) * 2) as u64)?;
            mla_cache.push(Some(B { a, b }));
            conv.push(None);
            ssm.push(None);
            kc.push(None);
            vc.push(None);
            kblk.push(None);
            ikpart.push(None);
            continue;
        }
        mla_cache.push(None);
        if c.full_attn[l] {
            conv.push(None);
            ssm.push(None);
            let (ka, kb) = g.buffer((max_pages * 8) as u64)?;
            let (va, vb) = g.buffer((max_pages * 8) as u64)?;
            kc.push(Some(B { a: ka, b: kb }));
            vc.push(Some(B { a: va, b: vb }));
            let (ba, bb) = g.buffer((nblk * ihd * 2) as u64)?;
            kblk.push(Some(B { a: ba, b: bb }));
            let ps = (4 * ihd * 4) as u64;
            let (pa, pb) = g.buffer(ps)?;
            state_bytes.push((pb, ps));
            ikpart.push(Some(B { a: pa, b: pb }));
        } else {
            kblk.push(None);
            ikpart.push(None);
            let (cs, ss) = if c.shortconv[l] {
                ((sc_taps.saturating_sub(1).max(1) * dm.h * 4) as u64, 4u64)
            } else {
                ((c.conv_k.saturating_sub(1).max(1) * dm.ch * 4) as u64, (dm.vh * dm.d * dm.d * 4) as u64)
            };
            let (ca, cb) = g.buffer(cs)?;
            let (sa, sb) = g.buffer(ss)?;
            state_bytes.push((cb, cs));
            state_bytes.push((sb, ss));
            conv.push(Some(B { a: ca, b: cb }));
            ssm.push(Some(B { a: sa, b: sb }));
            kc.push(None);
            vc.push(None);
        }
    }
    if mtp {
        conv.push(None);
        ssm.push(None);
        let (ka, kb) = g.buffer((max_pages * 8) as u64)?;
        let (va, vb) = g.buffer((max_pages * 8) as u64)?;
        kc.push(Some(B { a: ka, b: kb }));
        vc.push(Some(B { a: va, b: vb }));
        let (ba, bb) = g.buffer((nblk * ihd * 2) as u64)?;
        kblk.push(Some(B { a: ba, b: bb }));
        let ps = (4 * ihd * 4) as u64;
        let (pa, pb) = g.buffer(ps)?;
        state_bytes.push((pb, ps));
        ikpart.push(Some(B { a: pa, b: pb }));
    }
    let hl = (3 * c.conv_k.saturating_sub(1).max(1) * dm.r * 4) as u64;
    let (pa, pb) = g.buffer(hl)?;
    state_bytes.push((pb, hl));
    let mut snap_bufs = Vec::with_capacity(state_bytes.len());
    let mut base_bufs = Vec::with_capacity(state_bytes.len());
    for &(_, n) in &state_bytes {
        snap_bufs.push(g.buffer(n)?.1);
        base_bufs.push(g.buffer(n)?.1);
    }
    let bank = SeqBank {
        conv,
        ssm,
        kc,
        vc,
        kblk,
        ikpart,
        ple_hist: B { a: pa, b: pb },
        state_bytes,
        snap_bufs,
        base_bufs,
        kv_slot: Vec::new(),
        kv_pages: 0,
        ck: HashMap::new(),
    };
    Ok((bank, mla_cache))
}

/// The (buffer, bytes) pairs whose rollback checkpoints a bank needs (speculative decoding).
fn ck_states(bank: &SeqBank, c: &crate::model::Config, dm: Dims, ihd: usize) -> Vec<(B, u64)> {
    let mut v = Vec::new();
    for l in 0..bank.conv.len() {
        if let Some(b) = bank.conv[l] {
            v.push((b, (c.conv_k.saturating_sub(1).max(1) * dm.ch * 4) as u64));
        }
        if let Some(b) = bank.ssm[l] {
            v.push((b, (dm.vh * dm.d * dm.d * 4) as u64));
        }
    }
    for b in bank.ikpart.iter().flatten() {
        v.push((*b, (4 * ihd * 4) as u64));
    }
    v.push((bank.ple_hist, (3 * c.conv_k.saturating_sub(1).max(1) * dm.r * 4) as u64));
    v
}

/// Allocates rollback checkpoints (`slots` copies of each state) for one bank.
fn alloc_ck(g: &mut Gpu, states: Vec<(B, u64)>, slots: u64) -> Result<HashMap<u64, (B, vk::Buffer, u64)>, String> {
    let mut m = HashMap::new();
    for (b, size) in states {
        let (ca, cb) = g.buffer(size * slots)?;
        m.insert(b.a, (B { a: ca, b: cb }, b.b, size));
    }
    Ok(m)
}

impl GpuModel {
    pub fn load(cpu: Arc<Model>, gpu_index: usize, max_t: usize, vram_budget: u64, draft: bool) -> Result<GpuModel, String> {
        if cpu.cfg.gemma && std::env::var("LMX_GEMMA_GPU").is_err() {
            return Err("Gemma 4 runs on the CPU until its GPU path is fixed".into());
        }
        let dense: Vec<bool> = (0..cpu.cfg.n_layer).map(|l| l < cpu.cfg.leading_dense || !cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_gate_inp.weight"))).collect();
        let Some(first_moe) = (0..cpu.cfg.n_layer).find(|&l| !dense[l]) else { return Err("this model has no expert layers".into()) };
        let moe_l = |l: usize| if dense[l] { first_moe } else { l };
        if cpu.cfg.ssm_dim != 128 && cpu.cfg.full_attn.iter().enumerate().any(|(l, f)| !f && !cpu.cfg.shortconv[l]) {
            return Err(format!("DeltaNet state size {} is not supported on the GPU yet", cpu.cfg.ssm_dim));
        }
        let mut g = Gpu::new(gpu_index)?;
        let mut w = HashMap::new();
        let mut names: Vec<&String> = cpu.weights().map(|(n, _)| n).collect();
        names.sort();
        let side8: u32 = std::env::var("LMX_SIDE8").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        for name in names {
            if name.contains("_exps.") || name == "per_layer_token_embd.weight" || name == "token_embd.weight" {
                continue;
            }
            let wt = cpu.weights().find(|(n, _)| *n == name).unwrap().1;
            let is_vec = wt.rows == 1 || name.contains("norm") || name.contains("conv1d") || name.ends_with("ssm_a") || name.ends_with("ssm_dt.bias");
            let gw = if is_vec {
                let v = wt.to_vec();
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                let (addr, buf, off) = g.arena_alloc(bytes.len() as u64)?;
                g.upload(buf, off, &bytes)?;
                GpuWeight { kind: "mv_f32", qs: addr, sc: 0, rows: wt.rows, cols: wt.cols }
            } else if name.ends_with("attn_k_b.weight") || name.ends_with("attn_v_b.weight") {
                gpu::upload_weight_q8(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            } else if wt.cols % 32 == 0 && ((wt.ty == 30 && side8 >= 1) || (wt.ty == 0 && side8 >= 2)) {
                gpu::upload_weight_q8(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            } else {
                gpu::upload_weight(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?
            };
            w.insert(name.clone(), gw);
            if !cfg!(windows) {
                cpu.release_mapped(wt);
            }
        }
        if !w.contains_key("output.weight") {
            let (_, wt) = cpu.weights().find(|(n, _)| *n == "token_embd.weight").ok_or("model has no output head")?;
            let gw = gpu::upload_weight(&mut g, wt.ty, wt.rows, wt.cols, wt.row_bytes(), wt.bytes())?;
            w.insert("output.weight".to_string(), gw);
        }
        if !w.contains_key("output_norm.weight") {
            if let Some(nw) = w.get("token_embd_norm.weight").copied() {
                w.insert("output_norm.weight".to_string(), nw);
            }
        }
        let c = &cpu.cfg;
        let dff = (0..c.n_layer).filter_map(|l| w.get(&format!("blk.{l}.ffn_gate.weight")).map(|g| g.rows)).max().unwrap_or(0);
        let sc_taps = (0..c.n_layer).filter_map(|l| w.get(&format!("blk.{l}.shortconv.conv.weight")).map(|g| g.cols)).max().unwrap_or(0);
        let bias_all: Vec<f32> = (0..c.n_layer)
            .flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.exp_probs_b.bias")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![0f32; c.n_expert]))
            .collect();
        let has_bias = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.exp_probs_b.bias")));
        let has_rbias = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_gate_inp.bias")));
        let has_escale = (0..c.n_layer).any(|l| cpu.weights().any(|(n, _)| *n == format!("blk.{l}.ffn_down_exps.scale")));
        let bias_all: Vec<f32> = if has_escale {
            (0..c.n_layer).flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_down_exps.scale")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![1f32; c.n_expert])).collect()
        } else {
            bias_all
        };
        if c.gemma {
            let inv = 1.0 / (c.hidden as f32).sqrt();
            for l in 0..c.n_layer {
                if let Some((_, sw)) = cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_gate_inp.scale")) {
                    let bytes: Vec<u8> = sw.to_vec().iter().flat_map(|v| (v * inv).to_le_bytes()).collect();
                    let (addr, buf, off) = g.arena_alloc(bytes.len() as u64)?;
                    g.upload(buf, off, &bytes)?;
                    w.insert(format!("blk.{l}.router_norm"), GpuWeight { kind: "mv_f32", qs: addr, sc: 0, rows: 1, cols: c.hidden });
                }
            }
        }
        let lscale: Vec<f32> = (0..c.n_layer).map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.layer_output_scale.weight")).map(|(_, w)| w.to_vec()[0]).unwrap_or(1.0)).collect();
        let bias_all: Vec<f32> = if has_rbias && !has_bias {
            (0..c.n_layer).flat_map(|l| cpu.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_gate_inp.bias")).map(|(_, b)| b.to_vec()).unwrap_or_else(|| vec![0f32; c.n_expert])).collect()
        } else {
            bias_all
        };
        let bias_bytes: Vec<u8> = bias_all.iter().flat_map(|f| f.to_le_bytes()).collect();
        let (rbias, rbuf, roff) = g.arena_alloc(bias_bytes.len().max(4) as u64)?;
        if !bias_bytes.is_empty() {
            g.upload(rbuf, roff, &bias_bytes)?;
        }
        let mut eb: Vec<u8> = Vec::new();
        if c.oai {
            for l in 0..c.n_layer {
                for e in 0..c.n_expert {
                    let b = cpu.bias3(l, e).unwrap_or_else(|| [vec![0f32; c.expert_ff], vec![0f32; c.expert_ff], vec![0f32; c.hidden]]);
                    for part in b.iter() {
                        eb.extend(part.iter().flat_map(|f| f.to_le_bytes()));
                    }
                }
            }
        }
        let (ebias, ebuf, eoff) = g.arena_alloc(eb.len().max(4) as u64)?;
        if !eb.is_empty() {
            g.upload(ebuf, eoff, &eb)?;
        }
        let route_mode = (c.sigmoid_gate as u32) | if has_bias { 2 } else { 0 } | if c.sigmoid_gate && !c.norm_topk { 4 } else { 0 } | if has_rbias && !has_bias && !has_escale { 8 } else { 0 } | if has_escale { 16 } else { 0 };
        let dm = Dims {
            h: c.hidden,
            r: c.hc * c.hidden,
            s: c.hc,
            rank: c.hc_rank,
            qkvz: 2 * c.k_heads * c.ssm_dim + 2 * c.v_heads * c.ssm_dim,
            ch: 2 * c.k_heads * c.ssm_dim + c.v_heads * c.ssm_dim,
            d: c.ssm_dim,
            kh: c.k_heads,
            vh: c.v_heads,
            nh: c.n_head,
            nkv: c.n_kv,
            hd: c.head_dim,
            rd: c.rope_freqs.len() * 2 + c.rope_freqs_swa.len() * 2,
            ff: c.expert_ff,
            ne: c.n_expert,
            nu: c.n_used,
            pe: c.ple_heads * c.ple_dim,
        };
        let al = w.iter().filter(|(n, _)| n.contains("hc_") && (n.ends_with("_down.weight") || n.ends_with("_down_inject.weight"))).map(|(_, g)| g.rows).max().unwrap_or(dm.rank).max(dm.rank);
        let sizes: Vec<(&'static str, usize)> = vec![
            ("x", dm.r),
            ("n", dm.r),
            ("a_att", al),
            ("a_ffn", al),
            ("a2", al),
            ("u", dm.r),
            ("m", dm.h),
            ("qkvz", dm.qkvz),
            ("ba", 2 * dm.vh),
            ("mixed", dm.ch),
            ("o", dm.vh * dm.d),
            ("y2", (dm.vh * dm.d).max(dm.nh * dm.hd)),
            ("y", dm.h),
            ("qg", 2 * dm.nh * dm.hd),
            ("kq", dm.nkv * dm.hd),
            ("vq", dm.nkv * dm.hd),
            ("q", dm.nh * dm.hd),
            ("gate", dm.nh * dm.hd),
            ("logits", dm.ne),
            ("gsh", dm.ff),
            ("ush", dm.ff),
            ("hmid", dm.ff),
            ("sg", 1),
            ("sh", dm.h),
            ("kp", dm.r),
            ("kn", dm.r),
            ("vp", dm.h),
            ("qn", dm.r),
            ("gp", dm.r),
            ("gn", dm.r),
            ("e", dm.pe),
            ("rope", dm.rd),
            ("routed", dm.h),
            ("bh", dm.nu * dm.ff),
            ("yexp", dm.nu * dm.h),
            ("amax", NB),
            ("mq", dm.h / 4),
            ("md", dm.h / 32),
            ("ms", dm.h / 32),
            ("hq", dm.nu * dm.ff / 4),
            ("hd", dm.nu * dm.ff / 32),
            ("hs", dm.nu * dm.ff / 32),
            ("dg", dff),
            ("du", dff),
            ("dmid", dff),
            ("qa", c.mla.map(|_| w.get("blk.0.attn_q_a.weight").map(|g| g.rows).unwrap_or(0)).unwrap_or(0)),
            ("qb", c.mla.map(|(_, nope, _)| c.n_head * (nope + c.rope_dims)).unwrap_or(0)),
            ("kva", c.mla.map(|(kvr, _, _)| kvr + c.rope_dims).unwrap_or(0)),
            ("qm", c.mla.map(|(kvr, _, _)| c.n_head * (kvr + c.rope_dims)).unwrap_or(0)),
            ("mctx", c.mla.map(|(kvr, _, _)| c.n_head * kvr).unwrap_or(0)),
            ("mo", c.mla.map(|(_, _, vd)| c.n_head * vd).unwrap_or(0)),
            ("bcx", if sc_taps > 0 { 3 * dm.h } else { 0 }),
            ("bx", if sc_taps > 0 { dm.h } else { 0 }),
            ("cv", if sc_taps > 0 { dm.h } else { 0 }),
        ];
        let mut sc = HashMap::new();
        for &(name, n) in &sizes {
            let (a, b) = g.buffer((NB * n.max(1) * 4) as u64)?;
            sc.insert(name, B { a, b });
        }
        let mut bank_sc: HashMap<&'static str, B> = HashMap::new();
        if std::env::var("LMX_NOPIPE").is_err() {
            for &(name, n) in &sizes {
                let (a, b) = g.buffer((NB * n.max(1) * 4) as u64)?;
                bank_sc.insert(name, B { a, b });
            }
        }
        let (a, b) = g.buffer((c.vocab.max(1) * 4) as u64)?;
        sc.insert("out", B { a, b });
        let first_attn = (0..c.n_layer).find(|&l| c.full_attn[l]).unwrap_or(0);
        let idx = match (w.get(&format!("blk.{first_attn}.indexer.q_proj.weight")), w.get(&format!("blk.{first_attn}.indexer.k_proj.weight"))) {
            (Some(q), Some(k)) if k.rows > 0 && q.rows % k.rows == 0 => Some((q.rows / k.rows, k.rows)),
            _ => None,
        };
        let max_t = if idx.is_some() || c.mla.is_some() || (dm.nh / dm.nkv.max(1) <= 8 && dm.hd <= 512) { max_t } else { max_t.min(MAX_KEYS) };
        let (ih, ihd) = idx.unwrap_or((1, 128));
        let nblk = max_t / 4 + 1;
        for (name, n) in [
            ("hh", dm.nu * dm.ff),
            ("yh", dm.h),
            ("part", dm.nh * (if idx.is_some() { MAX_KEYS } else { max_t }).div_ceil(ATTN_SPLIT) * (dm.hd + 2)),
            ("iq", NB * ih * ihd),
            ("ik", NB * ihd),
            ("pooled", (NB / 4 + 2) * ihd),
            ("isc", NBI * nblk),
            ("sel", NB * NSEL),
            ("brope_dev", (NB / 4 + 2) * dm.rd),
            ("eraw", 8 * dm.h),
            ("en", 8 * dm.h),
            ("hn", 8 * dm.r),
            ("cat", 16 * dm.r),
            ("xm", 8 * dm.r),
        ] {
            let (a, b) = g.buffer((n.max(1) * 4) as u64)?;
            sc.insert(name, B { a, b });
        }
        let np = NB * dm.nu;
        let (pairs, pw, tp) = (np * 8, np * 9, np * 10);
        let meta_len = np * 11;
        let (a, b) = g.buffer((meta_len * 4) as u64)?;
        sc.insert("meta", B { a, b });
        if !bank_sc.is_empty() {
            let (a, b) = g.buffer((meta_len * 4) as u64)?;
            bank_sc.insert("meta", B { a, b });
            for name in ["iq", "ik", "sel", "pooled", "brope_dev"] {
                if let Some(&B { b: _, .. }) = sc.get(name) {
                    let per = match name {
                        "iq" => NB * ih * ihd,
                        "ik" => NB * ihd,
                        "sel" => NB * NSEL,
                        "pooled" => (NB / 4 + 2) * ihd,
                        _ => (NB / 4 + 2) * dm.rd,
                    };
                    let (a, b) = g.buffer((per * 4) as u64)?;
                    bank_sc.insert(name, B { a, b });
                }
            }
        }
        let ho = Host {
            emb: 0,
            rope: NB * dm.r,
            e: NB * (dm.r + dm.rd),
            routed: NB * (dm.r + dm.rd + dm.pe),
            meta: NB * (dm.r + dm.rd + dm.pe + dm.h),
            meta_len,
            pairs,
            pw,
            tp,
            brope: NB * (dm.r + dm.rd + dm.pe + dm.h) + meta_len,
        };
        let kv_q8 = dm.hd % 64 == 0 && std::env::var("LMX_KVF16").is_err();
        let kv_row = (0..c.n_layer).map(|l| { let (hd, nkv) = if c.gemma { (c.head_dims[l], c.kv_heads[l]) } else { (dm.hd, dm.nkv) }; if kv_q8 { nkv * (hd + hd / 16) } else { nkv * hd * 2 } }).max().unwrap_or(0);
        let min_slot = (0..c.n_layer).map(|l| cpu.expert_bytes(moe_l(l), 0).iter().map(|p| p.len()).sum::<usize>()).min().unwrap_or(0);
        let kv_pt = ((min_slot.next_multiple_of(256) / (2 * kv_row)) / 4 * 4).max(64);
        let kv_page_bytes = (kv_pt * 2 * kv_row) as u64;
        let max_pages = max_t.div_ceil(kv_pt) + 1;
        let mtp = w.contains_key(&format!("blk.{}.nextn.eh_proj.weight", c.n_layer));
        let nbanks = if c.mla.is_some() { 1 } else { crate::runtime::max_batch() };
        let (bank0, mla_cache) = alloc_seq_bank(&mut g, c, dm, max_t, sc_taps, max_pages, nblk, ihd, mtp)?;
        let mut seq_banks: Vec<Option<SeqBank>> = vec![None];
        for _ in 1..nbanks {
            let (mut extra, _) = alloc_seq_bank(&mut g, c, dm, max_t, sc_taps, max_pages, nblk, ihd, mtp)?;
            if mtp || draft {
                extra.ck = alloc_ck(&mut g, ck_states(&extra, c, dm, ihd), if draft { DF_CK } else { 1 })?;
            }
            seq_banks.push(Some(extra));
        }
        let SeqBank { conv, ssm, kc, vc, kblk, ikpart, ple_hist, state_bytes, snap_bufs, base_bufs, .. } = bank0;
        let hin = g.host_buffer(((ho.brope + (NB / 4 + 2) * dm.rd) * 4) as u64)?;
        let bank_host = if bank_sc.is_empty() { None } else { Some((g.host_buffer(((ho.brope + (NB / 4 + 2) * dm.rd) * 4) as u64)?, g.readback_buffer(((NB * (dm.h + dm.ne) + c.vocab) * 4) as u64)?)) };
        let hout = g.readback_buffer(((NB * (dm.h + dm.ne) + c.vocab) * 4) as u64)?;
        let gpu_kind = |ty: u32| match ty {
            12 => Some(3u32),
            16 => Some(4),
            17 => Some(5),
            22 => Some(6),
            18 => Some(7),
            21 => Some(8),
            23 => Some(9),
            14 => Some(10),
            13 => Some(11),
            8 => Some(12),
            39 => Some(13),
            2 => Some(14),
            _ => None,
        };
        let mut exp_sizes = Vec::with_capacity(c.n_layer);
        let mut exp_kind = Vec::with_capacity(c.n_layer);
        let mut gpu_exp = true;
        for l in 0..c.n_layer {
            let ex = cpu.expert_bytes(moe_l(l), 0);
            exp_sizes.push([ex[0].len(), ex[1].len(), ex[2].len()]);
            let ty = cpu.expert_types(moe_l(l));
            match (gpu_kind(ty[0]), gpu_kind(ty[1]), gpu_kind(ty[2])) {
                (Some(a), Some(b), Some(d)) if a == b => exp_kind.push([a, d]),
                _ => {
                    gpu_exp = false;
                    exp_kind.push([0, 0]);
                }
            }
        }
        let mut gt = vec![0u32; 4356];
        for (i, v) in crate::iqgrid::IQ2XXS_GRID.iter().enumerate() {
            gt[2 * i] = *v as u32;
            gt[2 * i + 1] = (*v >> 32) as u32;
        }
        for (i, v) in crate::iqgrid::IQ2XS_GRID.iter().enumerate() {
            gt[512 + 2 * i] = *v as u32;
            gt[512 + 2 * i + 1] = (*v >> 32) as u32;
        }
        for (i, v) in crate::iqgrid::IQ2S_GRID.iter().enumerate() {
            gt[1536 + 2 * i] = *v as u32;
            gt[1536 + 2 * i + 1] = (*v >> 32) as u32;
        }
        gt[3584..3840].copy_from_slice(&crate::iqgrid::IQ3XXS_GRID);
        gt[3840..4352].copy_from_slice(&crate::iqgrid::IQ3S_GRID);
        for (i, k) in crate::quant::KVALUES_IQ4NL.iter().enumerate() {
            gt[4352 + i / 4] |= (*k as u8 as u32) << (8 * (i % 4));
        }
        let gbytes: Vec<u8> = gt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (grid, gbuf, goff) = g.arena_alloc(gbytes.len() as u64)?;
        g.upload(gbuf, goff, &gbytes)?;
        let layer_size: Vec<u64> = exp_sizes.iter().map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255).collect();
        let mut class_size = layer_size.clone();
        class_size.sort_unstable();
        class_size.dedup();
        let layer_class: Vec<usize> = layer_size.iter().map(|s| class_size.iter().position(|x| x == s).unwrap_or(0)).collect();
        let margin = std::env::var("LMX_MARGIN_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(if cfg!(target_os = "linux") { 800 } else { 400 }) << 20;
        let dfl_plan = draft;
        let mtp_extra = if mtp || dfl_plan { state_bytes.iter().map(|s| s.1).sum::<u64>() * if dfl_plan { DF_CK } else { 1 } + (8 * c.vocab * 4) as u64 } else { 0 } + if dfl_plan { 520u64 << 20 } else { 0 };
        let free = vram_budget.saturating_sub(g.vram_used + margin + mtp_extra);
        let cap = std::env::var("LMX_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        let n_attn = kc.iter().filter(|k| k.is_some()).count();
        let kv_need = n_attn * max_pages;
        let mut slots = Vec::new();
        let mut slot_class = Vec::new();
        if !gpu_exp || class_size.iter().all(|s| *s < kv_page_bytes) {
            class_size = vec![kv_page_bytes];
            for _ in 0..kv_need {
                slots.push(g.arena_alloc(kv_page_bytes)?);
                slot_class.push(0);
            }
        } else {
            for (ci, &cs) in class_size.iter().enumerate() {
                let lc = layer_class.iter().filter(|&&x| x == ci).count();
                let share = free * lc as u64 / c.n_layer as u64;
                let want = ((share / cs.max(1)) as usize).min(lc * c.n_expert);
                for _ in 0..want {
                    match g.arena_alloc(cs) {
                        Ok(s) => {
                            slots.push(s);
                            slot_class.push(ci);
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        let n = slots.len();
        let stream_slot = layer_size.iter().copied().max().unwrap_or(0) as usize;
        let stream_n = std::env::var("LMX_STREAM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(48);
        let stream_cap = stream_slot * stream_n;
        let stream = if gpu_exp && stream_cap > 0 { Some(g.host_buffer(stream_cap as u64)?) } else { None };
        let mut gm = GpuModel {
            g,
            cpu: Arc::clone(&cpu),
            w,
            sc,
            conv,
            ssm,
            kc,
            vc,
            kblk,
            ikpart,
            idx,
            ple_hist,
            state_bytes,
            snap_bufs,
            base_bufs,
            hin,
            hout,
            dm,
            ho,
            max_t,
            t_gpu: 0.0,
            t_experts: 0.0,
            t_host: 0.0,
            t_fwd: 0.0,
            t_maint: 0.0,
            slow_calls: 0,
            t_slow: 0.0,
            slots,
            slot_of: HashMap::new(),
            owner: vec![None; n],
            slot_class,
            layer_class,
            class_size,
            exp_ok: gpu_exp,
            exp_cap: cap,
            kv_pt,
            kv_row,
            kv_q8,
            kv_page_bytes,
            kv_pages: 0,
            kv_slot: Vec::new(),
            counts: vec![0.0; c.n_layer * c.n_expert],
            warm_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cold: 400,
            exp_sizes,
            exp_kind,
            moe_x: Vec::new(),
            grid,
            hits: 0,
            misses: 0,
            swaps: 0,
            zs: None,
            defer_ple: false,
            ple_req: (0, 0, 0),
            bank: None,
            pipe: false,
            mtp,
            ck: HashMap::new(),
            ck_t: u32::MAX,
            ck_n: 1,
            want_argmax: false,
            want_all: false,
            lam: std::env::var("LMX_CBIAS").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.2),
            prot: std::env::var("LMX_CPROT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(5),
            draft_vocab: std::env::var("LMX_DRAFTV").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536),
            drafter: None,
            tap_mode: match std::env::var("LMX_TAP").as_deref() { Ok("mean") => 1, Ok("s0") => 2, Ok("s1") => 3, Ok("s2") => 4, Ok("s3") => 5, _ => if cpu.cfg.hc <= 1 { 1 } else { 0 } },
            tap_row: 0,
            tap_layers: Vec::new(),
            tap_buf: None,
            tap_rb: None,
            head_all: false,
            dense,
            rbias,
            route_mode,
            ebias,
            mla_cache,
            lscale,
            stream,
            stream_cap,
            streamed: 0,
            seq_banks,
            cur_bank: 0,
            xcache: crate::runtime::expert_cache_from_env(),
        };
        gm.pick_head()?;
        if gpu_exp && n > 0 {
            gm.pick_moe()?;
        }
        if gpu_exp && n > 0 && std::env::var("LMX_NOZS").is_err() {
            let stride = (128 + 2 * dm.h + 63) & !63;
            let mail = gm.g.mailbox_buffer(((c.n_layer * ZT * stride + 64 + dm.pe) * 4) as u64)?;
            unsafe { std::ptr::write_bytes(mail.2, 0, (c.n_layer * ZT * stride + 64 + dm.pe) * 4) };
            let (sa, sb) = gm.g.buffer((c.n_layer * dm.ne * 4) as u64)?;
            let (aa, ab) = gm.g.buffer((n * 8) as u64)?;
            let (ta, tb) = gm.g.buffer((ZT * (8 + 8 * dm.nu) * 4) as u64)?;
            let addrs: Vec<u32> = gm.slots.iter().flat_map(|s| [s.0 as u32, (s.0 >> 32) as u32]).collect();
            gm.g.update_u32(ab, 0, &addrs);
            gm.g.fill_u32(sb, (c.n_layer * dm.ne * 4) as u64, u32::MAX);
            gm.g.submit_wait()?;
            gm.sc.insert("slot_addr", B { a: aa, b: ab });
            let mut iters = 1_000_000u32;
            let mut total = u32::MAX;
            let mut guard = Vec::new();
            if !cfg!(windows) {
                let probe = mail.0 + 400;
                let calib = 20_000u32;
                let p = Push::new().addr(probe).u32(u32::MAX).u32(calib).addr(probe + 8).u32(u32::MAX);
                let t0 = Instant::now();
                gm.g.dispatch("waitf", &p, 1);
                gm.g.submit_wait()?;
                let per = t0.elapsed().as_secs_f64() / calib as f64;
                iters = ((0.25 / per.max(1e-9)) as u64).clamp(20_000, 1_000_000) as u32;
                total = ((1.0 / per.max(1e-9)) as u64).clamp(80_000, 4_000_000) as u32;
                if let Some(v) = std::env::var("LMX_ZS_POLLS").ok().and_then(|v| v.parse::<u32>().ok()) {
                    iters = v.max(1);
                    total = iters.saturating_mul(4);
                }
                for i in 0..gm.state_bytes.len() {
                    let n = gm.state_bytes[i].1;
                    guard.push(gm.g.buffer(n)?.1);
                }
                crate::ipc::log("info", format!("gpu wait budget {iters} polls per wait, {total} per step ({:.2} us each)", per * 1e6));
            }
            gm.zs = Some(Zs { mail, slot_dev: B { a: sa, b: sb }, tab: B { a: ta, b: tb }, host_slot: vec![u32::MAX; c.n_layer * dm.ne], dirty: false, seq: 0, stride, iters, total, cool: 0, redo: 0, guard });
        }
        let dfl = draft;
        let ck_slots = if dfl { DF_CK } else { 1 };
        if gm.mtp || dfl {
            let ksz = (4 * ihd * 4) as u64;
            let mut states: Vec<(B, u64)> = Vec::new();
            for l in 0..gm.conv.len() {
                if let Some(b) = gm.conv[l] {
                    states.push((b, (c.conv_k.saturating_sub(1).max(1) * dm.ch * 4) as u64));
                }
                if let Some(b) = gm.ssm[l] {
                    states.push((b, (dm.vh * dm.d * dm.d * 4) as u64));
                }
            }
            for b in gm.ikpart.iter().flatten() {
                states.push((*b, ksz));
            }
            states.push((gm.ple_hist, (3 * c.conv_k.saturating_sub(1).max(1) * dm.r * 4) as u64));
            for (b, size) in states {
                let (ca, cb) = gm.g.buffer(size * ck_slots)?;
                gm.ck.insert(b.a, (B { a: ca, b: cb }, b.b, size));
            }
            let (oa, ob) = gm.g.buffer((8 * c.vocab * 4) as u64)?;
            gm.sc.insert("out", B { a: oa, b: ob });
            gm.hout = gm.g.readback_buffer(((NB * (dm.h + dm.ne) + 8 * c.vocab) * 4) as u64)?;
        }
        if let Some((bh, bo)) = bank_host {
            let mut full = gm.sc.clone();
            for (k, v) in bank_sc {
                full.insert(k, v);
            }
            let stream = if gm.stream.is_some() { Some(gm.g.host_buffer(gm.stream_cap as u64)?) } else { None };
            gm.bank = Some(Bank { sc: full, hin: bh, hout: bo, stream });
        }
        gm.reset()?;
        Ok(gm)
    }

    pub fn prefill_chunk(&self) -> usize {
        if self.bank.is_some() { 2 * NB } else { NB }
    }

    /// Number of sequence banks on the GPU (one per concurrent sequence slot).
    pub fn bank_count(&self) -> usize {
        self.seq_banks.len()
    }

    /// Makes sequence bank `i` the one the kernels use. Only the handles move: the bank's buffers
    /// become the installed ones and the previous bank's buffers go back into its slot. Nothing
    /// is copied on the device, so this is cheap enough to run before every step.
    pub fn activate(&mut self, i: usize) {
        if i == self.cur_bank || i >= self.seq_banks.len() {
            return;
        }
        let Some(incoming) = self.seq_banks[i].take() else { return };
        let outgoing = self.exchange_bank(incoming);
        self.seq_banks[self.cur_bank] = Some(outgoing);
        self.cur_bank = i;
    }

    fn exchange_bank(&mut self, b: SeqBank) -> SeqBank {
        SeqBank {
            conv: std::mem::replace(&mut self.conv, b.conv),
            ssm: std::mem::replace(&mut self.ssm, b.ssm),
            kc: std::mem::replace(&mut self.kc, b.kc),
            vc: std::mem::replace(&mut self.vc, b.vc),
            kblk: std::mem::replace(&mut self.kblk, b.kblk),
            ikpart: std::mem::replace(&mut self.ikpart, b.ikpart),
            ple_hist: std::mem::replace(&mut self.ple_hist, b.ple_hist),
            state_bytes: std::mem::replace(&mut self.state_bytes, b.state_bytes),
            snap_bufs: std::mem::replace(&mut self.snap_bufs, b.snap_bufs),
            base_bufs: std::mem::replace(&mut self.base_bufs, b.base_bufs),
            kv_slot: std::mem::replace(&mut self.kv_slot, b.kv_slot),
            kv_pages: std::mem::replace(&mut self.kv_pages, b.kv_pages),
            ck: std::mem::replace(&mut self.ck, b.ck),
        }
    }

    pub fn session(&mut self) -> Result<GSession, String> {
        self.release_kv();
        self.reset()?;
        let e = self.cpu.cfg.ple_eos;
        Ok(GSession { pos: 0, h1: e, h2: e })
    }

    fn reset(&mut self) -> Result<(), String> {
        let list = self.state_bytes.clone();
        for (b, n) in list {
            self.g.fill_zero(b, n);
        }
        self.g.submit_wait()
    }

    pub fn snapshot(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (src, n) = self.state_bytes[i];
            self.g.copy(src, 0, self.snap_bufs[i], 0, n);
        }
        self.g.submit_wait()
    }

    pub fn snapshot_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (src, n) = self.state_bytes[i];
            self.g.copy(src, 0, self.base_bufs[i], 0, n);
        }
        self.g.submit_wait()
    }

    pub fn restore_base(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (dst, n) = self.state_bytes[i];
            self.g.copy(self.base_bufs[i], 0, dst, 0, n);
        }
        self.g.submit_wait()
    }

    pub fn restore(&mut self) -> Result<(), String> {
        self.g.barrier();
        for i in 0..self.state_bytes.len() {
            let (dst, n) = self.state_bytes[i];
            self.g.copy(self.snap_bufs[i], 0, dst, 0, n);
        }
        self.g.submit_wait()
    }

    fn pick_head(&mut self) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        match std::env::var("LMX_MVX").as_deref() {
            Ok("0") => return Ok(gpu::MVX.store(false, Relaxed)),
            Ok("1") => return Ok(gpu::MVX.store(true, Relaxed)),
            _ => {}
        }
        let Some(head) = self.w.get("output.weight") else { return Ok(()) };
        let (rows, cols) = (head.rows, head.cols);
        if head.kind != "mv_q8" || rows < 2048 || cols > 4096 {
            return Ok(());
        }
        let xb: Vec<u8> = (0..cols).flat_map(|i| (((i % 11) as f32 - 5.0) * 0.03).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((cols * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ya, _) = self.g.buffer((rows * 4) as u64)?;
        let mut best = [f64::MAX; 2];
        for trial in 0..4 {
            for (i, on) in [false, true].into_iter().enumerate() {
                gpu::MVX.store(on, Relaxed);
                let t = Instant::now();
                for _ in 0..4 {
                    gpu::mv(&mut self.g, &self.w["output.weight"], xa, ya, 0, rows, false, 1.0);
                    self.g.barrier();
                }
                self.g.submit_wait()?;
                if trial > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 4.0);
                }
            }
        }
        let on = best[1] < best[0];
        gpu::MVX.store(on, Relaxed);
        eprintln!("dense kernels: {} ({:.3} ms new, {:.3} ms old for the output head)", if on { "new" } else { "old" }, best[1] * 1e3, best[0] * 1e3);
        Ok(())
    }

    fn pick_moe(&mut self) -> Result<(), String> {
        let (h, ff, nu) = (self.dm.h, self.dm.ff, self.dm.nu.clamp(1, 8));
        let forced = std::env::var("LMX_MOEK").ok();
        let mut pick: HashMap<[u32; 2], bool> = HashMap::new();
        for l in 0..self.exp_kind.len() {
            let k = self.exp_kind[l];
            if k == [0, 0] || pick.contains_key(&k) {
                continue;
            }
            let x = h <= 3072 && match forced.as_deref() {
                Some("old") => false,
                Some("new") => true,
                _ => {
                    let (to, tx) = self.time_moe(l, h, ff, nu)?;
                    eprintln!("expert kernels for types {k:?}: {} ({:.3} ms new, {:.3} ms old per layer)", if tx < to { "new" } else { "old" }, tx * 1e3, to * 1e3);
                    tx < to
                }
            };
            pick.insert(k, x);
        }
        self.moe_x = self.exp_kind.iter().map(|k| *pick.get(k).unwrap_or(&false)).collect();
        Ok(())
    }

    fn time_moe(&mut self, l: usize, h: usize, ff: usize, nu: usize) -> Result<(f64, f64), String> {
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let cls = self.layer_class[l];
        let pool: Vec<u64> = self.slots.iter().zip(&self.slot_class).filter(|(_, c)| **c == cls).map(|(s, _)| s.0).take(64).collect();
        if pool.is_empty() {
            return Ok((0.0, 0.0));
        }
        let batches = 8usize;
        let mut tab: Vec<u32> = Vec::with_capacity(batches * nu * 8);
        for i in 0..batches * nu {
            let base = pool[i % pool.len()];
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, 0, 0.125f32.to_bits()]);
        }
        let tb: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ta, tbuf) = self.g.buffer(tb.len() as u64)?;
        self.g.upload(tbuf, 0, &tb)?;
        let xb: Vec<u8> = (0..h).flat_map(|i| (((i % 13) as f32 - 6.0) * 0.05).to_le_bytes()).collect();
        let (xa, xbuf) = self.g.buffer((h * 4) as u64)?;
        self.g.upload(xbuf, 0, &xb)?;
        let (ha, _) = self.g.buffer((nu * ff * 4) as u64)?;
        let (ya, _) = self.g.buffer((h * 4) as u64)?;
        let (grid, eb, act, lne) = (self.grid, self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        let run = |g: &mut Gpu, x: bool, reps: usize| -> Result<f64, String> {
            let t = Instant::now();
            for r in 0..reps {
                let tr = ta + ((r % batches) * nu * 32) as u64;
                let p = Push::new().addr(tr).addr(xa).addr(ha).addr(tr).u32(h as u32).u32(ff as u32).u32(0).addr(grid).u32(kg).addr(eb).u32(act).u32(lne);
                if x {
                    g.dispatch2("moe1_gux", &p, ff.div_ceil(8) as u32, nu as u32);
                } else {
                    g.dispatch2("moe1_gu", &p, ff as u32, nu as u32);
                }
                g.barrier();
                let p = Push::new().addr(tr).addr(ha).addr(ya).addr(tr).u32(ff as u32).u32(h as u32).u32(nu as u32).u32(0).addr(grid).u32(kd).addr(eb).u32(act).u32(lne);
                g.dispatch(if x { "moe1_dnx" } else { "moe1_down" }, &p, h.div_ceil(16) as u32);
                g.barrier();
            }
            g.submit_wait()?;
            Ok(t.elapsed().as_secs_f64() / reps as f64)
        };
        run(&mut self.g, false, 4)?;
        run(&mut self.g, true, 4)?;
        let (mut to, mut tx) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            to = to.min(run(&mut self.g, false, 24)?);
            tx = tx.min(run(&mut self.g, true, 24)?);
        }
        Ok((to, tx))
    }

    fn s(&self, name: &str) -> B {
        *self.sc.get(name).unwrap_or_else(|| panic!("no scratch {name}"))
    }

    fn put_host(&mut self, at: usize, v: &[f32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut f32).add(at), v.len()) };
    }

    fn put_host_u32(&mut self, at: usize, v: &[u32]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.hin.2 as *mut u32).add(at), v.len()) };
    }

    fn mm(&mut self, name: &str, x: u64, y: u64, n: usize, x_stride: usize, bar: bool) {
        let wt = self.w.get(name).unwrap_or_else(|| panic!("missing GPU weight {name}"));
        let xs = if x_stride == 0 { wt.cols } else { x_stride };
        gpu::mm(&mut self.g, wt, x, y, n, xs);
        if bar {
            self.g.barrier();
        }
    }

    fn ew(&mut self, a: u64, b: u64, c: u64, y: u64, n: usize, op: u32, h: usize, alpha: f32) {
        let p = Push::new().addr(a).addr(b).addr(c).addr(y).u32(n as u32).u32(op).u32(h.max(1) as u32).f32(alpha);
        self.g.dispatch("ew", &p, groups(n, 256));
        self.g.barrier();
    }

    fn rms(&mut self, x: u64, w: &str, y: u64, total: usize, group: usize) {
        let wt = self.w.get(w).unwrap_or_else(|| panic!("missing {w}"));
        let wlen = (wt.rows * wt.cols) as u32;
        let p = Push::new().addr(x).addr(wt.qs).addr(y).u32(group as u32).u32(wlen).f32(self.cpu.cfg.eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    fn plain(&self) -> bool {
        self.cpu.cfg.hc <= 1 && !self.w.contains_key("output_hc_norm.weight")
    }

    fn hc(&mut self, prefix: &str, a: B, x: u64, n: usize) -> usize {
        let dm = self.dm;
        if self.plain() {
            let norm = if prefix.ends_with("hc_attn") { prefix.replace("hc_attn", "attn_norm.weight") } else { let pa = prefix.replace("hc_ffn", "post_attention_norm.weight"); if self.w.contains_key(&pa) { pa } else { prefix.replace("hc_ffn", "ffn_norm.weight") } };
            let m = self.s("m");
            self.rms(x, &norm, m.a, n * dm.h, dm.h);
            let _ = a;
            return 0;
        }
        let (nb, a2, u, m) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"));
        self.rms(x, &format!("{prefix}_norm.weight"), nb.a, n * dm.r, dm.h);
        let fused = format!("{prefix}_down_inject.weight");
        let down = if self.w.contains_key(&fused) { fused } else { format!("{prefix}_down.weight") };
        let al = self.w[&down].rows;
        self.mm(&down, nb.a, a.a, n, 0, true);
        self.ew(a.a, a.a, a.a, a2.a, n * al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("{prefix}_up.weight"), a2.a, u.a, n, al, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(n as u32);
        self.g.dispatch("hc_combine", &p, groups(n * dm.h, 256));
        self.g.barrier();
        al
    }

    fn write_back(&mut self, a: B, al: usize, n: usize) {
        let x = self.s("x").a;
        self.write_back_to(x, a, al, n);
    }

    fn write_back_to(&mut self, x: u64, a: B, al: usize, n: usize) {
        let dm = self.dm;
        let y = self.s("y");
        if self.plain() {
            self.ew(y.a, y.a, y.a, x, n * dm.h, 4, 1, 1.0);
            return;
        }
        let p = Push::new().addr(x).addr(a.a).addr(y.a).u32(dm.h as u32).u32(dm.s as u32).u32(dm.rank as u32).f32(dm.s as f32).u32(n as u32).u32(al as u32);
        self.g.dispatch("hc_write", &p, groups(n * dm.r, 256));
        self.g.barrier();
    }

    fn deltanet(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let conv_k = self.cpu.cfg.conv_k;
        let (m, qkvz, ba, mixed, o, y2, y) = (self.s("m"), self.s("qkvz"), self.s("ba"), self.s("mixed"), self.s("o"), self.s("y2"), self.s("y"));
        self.mm(&format!("blk.{l}.attn_qkv_gate.weight"), m.a, qkvz.a, n, 0, false);
        self.mm(&format!("blk.{l}.ssm_beta_alpha.weight"), m.a, ba.a, n, 0, true);
        let cw = self.w[&format!("blk.{l}.ssm_conv1d.weight")].qs;
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cw).addr(cs.a).addr(qkvz.a).addr(mixed.a).u32(dm.ch as u32).u32(conv_k as u32).u32(n as u32).u32(dm.qkvz as u32).u32(dm.ch as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(1);
        self.g.dispatch("conv_silu", &p, groups(dm.ch, 256));
        self.g.barrier();
        let p = Push::new().addr(mixed.a).u32(dm.d as u32).u32(dm.kh as u32).f32(1.0 / (dm.d as f32).sqrt()).u32((2 * dm.kh) as u32).u32(dm.ch as u32);
        self.g.dispatch("l2norm_heads", &p, (n * 2 * dm.kh) as u32);
        self.g.barrier();
        let ss = self.ssm[l].unwrap();
        let a_neg = self.w[&format!("blk.{l}.ssm_a")].qs;
        let dt = self.w[&format!("blk.{l}.ssm_dt.bias")].qs;
        let p = Push::new()
            .addr(ss.a)
            .addr(mixed.a)
            .addr(ba.a)
            .addr(a_neg)
            .addr(dt)
            .addr(o.a)
            .u32(dm.d as u32)
            .u32(dm.kh as u32)
            .u32(dm.vh as u32)
            .u32(n as u32)
            .u32(dm.ch as u32)
            .u32((2 * dm.vh) as u32)
            .u32((dm.vh * dm.d) as u32)
            .addr(self.ck_of(ss.a))
            .u32(self.ck_t)
            .u32(self.ck_n)
            .u32(self.ck_stride(ss.a));
        self.g.dispatch("gdn_step", &p, (dm.vh * dm.d / 32) as u32);
        self.g.barrier();
        let nw = self.w[&format!("blk.{l}.ssm_norm.weight")].qs;
        let p = Push::new().addr(o.a).addr(nw).addr(qkvz.at(dm.ch)).addr(y2.a).u32(dm.d as u32).f32(eps).u32(dm.vh as u32).u32((dm.vh * dm.d) as u32).u32(dm.qkvz as u32).u32(self.cpu.cfg.gate_silu as u32);
        self.g.dispatch("gated_norm", &p, (n * dm.vh) as u32);
        self.g.barrier();
        self.mm(&format!("blk.{l}.ssm_out.weight"), y2.a, y.a, n, 0, true);
    }

    fn shortconv(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let (m, bcx, bx, cv, y) = (self.s("m"), self.s("bcx"), self.s("bx"), self.s("cv"), self.s("y"));
        self.mm(&format!("blk.{l}.shortconv.in_proj.weight"), m.a, bcx.a, n, 0, true);
        self.ew(bcx.a, bcx.a, bcx.a, bx.a, n * dm.h, 11, dm.h, 1.0);
        let cwt = self.w[&format!("blk.{l}.shortconv.conv.weight")];
        let cs = self.conv[l].unwrap();
        let ckc = self.ck_of(cs.a);
        let p = Push::new().addr(cwt.qs).addr(cs.a).addr(bx.a).addr(cv.a).u32(dm.h as u32).u32(cwt.cols as u32).u32(n as u32).u32(dm.h as u32).u32(dm.h as u32).addr(ckc).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(cs.a)).u32(0);
        self.g.dispatch("conv_silu", &p, groups(dm.h, 256));
        self.g.barrier();
        self.ew(bcx.a, cv.a, cv.a, cv.a, n * dm.h, 12, dm.h, 1.0);
        self.mm(&format!("blk.{l}.shortconv.out_proj.weight"), cv.a, y.a, n, 0, true);
    }

    fn headmv(&mut self, name: &str, x: u64, y: u64, n: usize, nh: usize, x_tok: usize, x_head: usize, x_off: usize, y_tok: usize, y_head: usize, y_off: usize) {
        let wt = self.w[name];
        let rph = wt.rows / nh;
        let p = Push::new()
            .addr(wt.qs)
            .addr(wt.sc)
            .addr(x)
            .addr(y)
            .u32(wt.cols as u32)
            .u32(rph as u32)
            .u32(nh as u32)
            .u32(x_tok as u32)
            .u32(x_head as u32)
            .u32(x_off as u32)
            .u32(y_tok as u32)
            .u32(y_head as u32)
            .u32(y_off as u32);
        self.g.dispatch("headmv", &p, (n * nh * rph.div_ceil(64)) as u32);
        self.g.barrier();
    }

    fn mla(&mut self, l: usize, pos0: usize, n: usize) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let (kvr, nope, vd) = c.mla.unwrap();
        let (rd, nh) = (c.rope_dims, c.n_head);
        let qh = nope + rd;
        let row = kvr + rd;
        let (m, qa, qb, kva, qm, mctx, mo, rope, y) = (self.s("m"), self.s("qa"), self.s("qb"), self.s("kva"), self.s("qm"), self.s("mctx"), self.s("mo"), self.s("rope"), self.s("y"));
        let ql = self.w[&format!("blk.{l}.attn_q_a.weight")].rows;
        self.mm(&format!("blk.{l}.attn_q_a.weight"), m.a, qa.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_kv_a_mqa.weight"), m.a, kva.a, n, 0, true);
        self.rms(qa.a, &format!("blk.{l}.attn_q_a_norm.weight"), qa.a, n * ql, ql);
        self.mm(&format!("blk.{l}.attn_q_b.weight"), qa.a, qb.a, n, 0, true);
        let cache = self.mla_cache[l].unwrap();
        let nw = self.w[&format!("blk.{l}.attn_kv_a_norm.weight")].qs;
        let p = Push::new().addr(kva.a).addr(nw).addr(rope.a).addr(cache.a).addr(qb.a).addr(qm.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).u32(qh as u32).u32(nope as u32).f32(c.eps);
        self.g.dispatch("mla_prep", &p, n as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_k_b.weight"), qb.a, qm.a, n, nh, nh * qh, qh, 0, nh * row, row, 0);
        let p = Push::new().addr(qm.a).addr(cache.a).addr(mctx.a).u32(kvr as u32).u32(rd as u32).u32(pos0 as u32).u32(nh as u32).f32(1.0 / (qh as f32).sqrt());
        self.g.dispatch("attn_mla", &p, (n * nh) as u32);
        self.g.barrier();
        self.headmv(&format!("blk.{l}.attn_v_b.weight"), mctx.a, mo.a, n, nh, nh * kvr, kvr, 0, nh * vd, vd, 0);
        self.mm(&format!("blk.{l}.attn_output.weight"), mo.a, y.a, n, 0, true);
    }

    fn act_mode(&self) -> u32 {
        if self.cpu.cfg.oai { 1 } else if self.cpu.cfg.gemma { 2 } else { 0 }
    }

    fn ffn_back(&mut self, l: usize, al: usize, n: usize) {
        let a_ffn = self.s("a_ffn");
        if !self.cpu.cfg.gemma {
            self.write_back(a_ffn, al, n);
            return;
        }
        let h = self.dm.h;
        let (y, sh, x) = (self.s("y"), self.s("sh"), self.s("x"));
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm_2.weight"), y.a, n * h, h);
        self.ew(sh.a, sh.a, sh.a, y.a, n * h, 4, 1, 1.0);
        self.rms(y.a, &format!("blk.{l}.post_ffw_norm.weight"), y.a, n * h, h);
        self.write_back(a_ffn, al, n);
        let s = self.lscale[l];
        if s != 1.0 {
            self.ew(x.a, x.a, x.a, x.a, n * h, 15, 1, s);
        }
    }

    fn dense_ffn(&mut self, l: usize, n: usize) {
        let (m, dg, du, dmid, sh) = (self.s("m"), self.s("dg"), self.s("du"), self.s("dmid"), self.s("sh"));
        let dff = self.w[&format!("blk.{l}.ffn_gate.weight")].rows;
        self.mm(&format!("blk.{l}.ffn_gate.weight"), m.a, dg.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up.weight"), m.a, du.a, n, 0, true);
        self.ew(dg.a, du.a, du.a, dmid.a, n * dff, if self.cpu.cfg.gemma { 16 } else { 3 }, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down.weight"), dmid.a, sh.a, n, 0, true);
    }

    fn dense_out(&mut self, n: usize) {
        let (sh, y) = (self.s("sh"), self.s("y"));
        self.ew(sh.a, sh.a, sh.a, y.a, n * self.dm.h, 6, 1, 1.0);
    }

    fn attention(&mut self, l: usize, pos0: usize, n: usize) {
        let mut dm = self.dm;
        let eps = self.cpu.cfg.eps;
        let gemma = self.cpu.cfg.gemma;
        let (m, qg, kq, vq, q, gate, rope, sel, o, y) = (self.s("m"), self.s("qg"), self.s("kq"), self.s("vq"), self.s("q"), self.s("gate"), self.s("rope"), self.s("sel"), self.s("y2"), self.s("y"));
        let mut rope_a = rope.a;
        if gemma {
            dm.hd = self.cpu.cfg.head_dims[l];
            dm.nkv = self.cpu.cfg.kv_heads[l].max(1);
            let g = self.cpu.cfg.rope_freqs.len();
            if self.cpu.cfg.swa[l] && !self.cpu.cfg.rope_freqs_swa.is_empty() {
                dm.rd = 2 * self.cpu.cfg.rope_freqs_swa.len();
                rope_a = rope.a + (2 * g * 4) as u64;
            } else {
                dm.rd = 2 * g;
            }
        }
        let scale = if gemma { 1.0 } else { 1.0 / (dm.hd as f32).sqrt() };
        let has_v = self.w.contains_key(&format!("blk.{l}.attn_v.weight"));
        let vsrc = if has_v { vq.a } else { kq.a };
        self.mm(&format!("blk.{l}.attn_q.weight"), m.a, qg.a, n, 0, false);
        self.mm(&format!("blk.{l}.attn_k.weight"), m.a, kq.a, n, 0, false);
        let sparse = (pos0 + n - 1) / 4 > NSEL;
        if let Some((ih, ihd)) = self.idx {
            let (iq, ik) = (self.s("iq"), self.s("ik"));
            self.mm(&format!("blk.{l}.indexer.k_proj.weight"), m.a, ik.a, n, 0, false);
            if sparse {
                self.mm(&format!("blk.{l}.indexer.q_proj.weight"), m.a, iq.a, n, 0, false);
            }
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
            let (pooled, part, kb) = (self.s("pooled"), self.ikpart[l].unwrap(), self.kblk[l].unwrap());
            let p = Push::new().addr(ik.a).addr(part.a).addr(pooled.a).u32(pos0 as u32).u32(n as u32).u32(ihd as u32).addr(self.ck_of(part.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(part.a));
            self.g.dispatch("idx_pool", &p, 1);
            self.g.barrier();
            let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
            if b1 > b0 {
                let knw = self.w[&format!("blk.{l}.indexer.k_norm.weight")].qs;
                let br = self.s("brope_dev");
                let p = Push::new().addr(pooled.a).addr(knw).addr(br.a).addr(kb.a).u32(b0 as u32).u32(ihd as u32).u32(dm.rd as u32).f32(eps);
                self.g.dispatch("idx_blk", &p, (b1 - b0) as u32);
            }
            if sparse {
                let qnw = self.w[&format!("blk.{l}.indexer.q_norm.weight")].qs;
                let p = Push::new().addr(iq.a).addr(qnw).addr(rope.a).u32(ihd as u32).u32(ih as u32).u32((ih * ihd) as u32).u32(dm.rd as u32).f32(eps);
                self.g.dispatch("idx_prep", &p, (n * ih) as u32);
                self.g.barrier();
                let isc = self.s("isc");
                let stride = self.max_t / 4 + 1;
                let mut t0 = 0;
                while t0 < n {
                    let m_n = (n - t0).min(NBI);
                    let max_cb = (pos0 + t0 + m_n - 1) / 4;
                    let p = Push::new().addr(iq.at(t0 * ih * ihd)).addr(kb.a).addr(isc.a).u32((pos0 + t0) as u32).u32(NSEL as u32).u32(stride as u32).u32(ih as u32).u32(ihd as u32).u32((ih * ihd) as u32);
                    self.g.dispatch2("idx_score", &p, groups(max_cb, 256), m_n as u32);
                    self.g.barrier();
                    let p = Push::new().addr(isc.a).addr(sel.at(t0 * NSEL)).u32((pos0 + t0) as u32).u32(NSEL as u32).u32(stride as u32);
                    self.g.dispatch("idx_topk", &p, m_n as u32);
                    self.g.barrier();
                    t0 += m_n;
                }
            }
            self.g.barrier();
        } else if has_v {
            self.mm(&format!("blk.{l}.attn_v.weight"), m.a, vq.a, n, 0, true);
        } else {
            self.g.barrier();
        }
        for (bn, buf, len) in [("attn_q.bias", qg, self.w[&format!("blk.{l}.attn_q.weight")].rows), ("attn_k.bias", kq, dm.nkv * dm.hd), ("attn_v.bias", vq, dm.nkv * dm.hd)] {
            if let Some(b) = self.w.get(&format!("blk.{l}.{bn}")).map(|w| w.qs) {
                self.ew(buf.a, b, b, buf.a, n * len, 13, len, 1.0);
            }
        }
        let (kc, vc) = (self.kc[l].unwrap(), self.vc[l].unwrap());
        let donorm = self.w.contains_key(&format!("blk.{l}.attn_q_norm.weight"));
        let qn = self.w.get(&format!("blk.{l}.attn_q_norm.weight")).map(|w| w.qs).unwrap_or(qg.a);
        let kn = self.w.get(&format!("blk.{l}.attn_k_norm.weight")).map(|w| w.qs).unwrap_or(kq.a);
        let win = if self.cpu.cfg.swa[l] { self.cpu.cfg.window } else { 0 };
        let sinks = self.w.get(&format!("blk.{l}.attn_sinks.weight")).map(|w| w.qs);
        let p = Push::new()
            .addr(qg.a)
            .addr(kq.a)
            .addr(vsrc)
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(qn)
            .addr(kn)
            .addr(rope_a)
            .u32(pos0 as u32)
            .u32(dm.nh as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32(dm.rd as u32)
            .f32(eps)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32((self.w[&format!("blk.{l}.attn_q.weight")].rows == 2 * dm.nh * dm.hd) as u32)
            .u32(donorm as u32)
            .u32(gemma as u32)
            .u32(self.dm.rd as u32);
        self.g.dispatch("qk_rope", &p, (n * (dm.nh + dm.nkv)) as u32);
        self.g.barrier();
        let nsel = if self.idx.is_some() { NSEL } else { (u32::MAX / 8) as usize };
        let p = Push::new()
            .addr(q.a)
            .addr(gate.a)
            .addr(kc.a)
            .addr(vc.a)
            .addr(sel.a)
            .addr(o.a)
            .u32((pos0 + 1) as u32)
            .u32(dm.nkv as u32)
            .u32(dm.hd as u32)
            .u32((dm.nh / dm.nkv) as u32)
            .u32(nsel as u32)
            .f32(scale)
            .u32(dm.nh as u32)
            .u32(self.kv_pt as u32)
            .u32(self.kv_q8 as u32)
            .u32(win as u32)
            .addr(sinks.unwrap_or(q.a))
            .u32(sinks.is_some() as u32);
        if n == 1 {
            let part = self.s("part");
            let t_len = pos0 + 1;
            let sparse1 = pos0 / 4 > nsel;
            let mut nk = if sparse1 { nsel * 4 + (pos0 % 4) + 1 } else { t_len };
            let wk0 = if !sparse1 && win > 0 && t_len > win { t_len - win } else { 0 };
            nk -= wk0;
            let ns = nk.div_ceil(ATTN_SPLIT);
            let p = Push::new()
                .addr(q.a)
                .addr(kc.a)
                .addr(vc.a)
                .addr(part.a)
                .addr(sel.a)
                .u32(t_len as u32)
                .u32(dm.nkv as u32)
                .u32(dm.hd as u32)
                .u32((dm.nh / dm.nkv) as u32)
                .u32(ATTN_SPLIT as u32)
                .f32(scale)
                .u32(nsel as u32)
                .u32(self.kv_pt as u32)
                .u32(self.kv_q8 as u32)
                .u32(wk0 as u32);
            self.g.dispatch2("attn_dec", &p, dm.nh as u32, ns as u32);
            self.g.barrier();
            let p = Push::new().addr(part.a).addr(gate.a).addr(o.a).u32(dm.hd as u32).u32(ns as u32).addr(sinks.unwrap_or(part.a)).u32(sinks.is_some() as u32);
            self.g.dispatch("attn_comb", &p, dm.nh as u32);
        } else if dm.nh / dm.nkv <= 8 && dm.hd <= 512 && std::env::var("LMX_OLDATTN").is_err() {
            self.g.dispatch("attn_gqa", &p, (n * dm.nkv) as u32);
        } else {
            self.g.dispatch("attn", &p, (n * dm.nh) as u32);
        }
        self.g.barrier();
        self.mm(&format!("blk.{l}.attn_output.weight"), o.a, y.a, n, 0, true);
        if let Some(b) = self.w.get(&format!("blk.{l}.attn_output.bias")).map(|w| w.qs) {
            self.ew(y.a, b, b, y.a, n * dm.h, 13, dm.h, 1.0);
        }
    }

    fn ple(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let taps = self.cpu.cfg.conv_k;
        let (e, kp, kn, vp, qn, gp, gn, x) = (self.s("e"), self.s("kp"), self.s("kn"), self.s("vp"), self.s("qn"), self.s("gp"), self.s("gn"), self.s("x"));
        self.mm(&format!("blk.{l}.ple_key.weight"), e.a, kp.a, n, 0, false);
        self.mm(&format!("blk.{l}.ple_value.weight"), e.a, vp.a, n, 0, true);
        self.rms(kp.a, &format!("blk.{l}.ple_norm_key.weight"), kn.a, n * dm.r, dm.h);
        self.rms(x.a, &format!("blk.{l}.ple_norm_query.weight"), qn.a, n * dm.r, dm.h);
        let p = Push::new().addr(kn.a).addr(qn.a).addr(vp.a).addr(gp.a).u32(dm.h as u32).u32(dm.s as u32);
        self.g.dispatch("ple_gate", &p, (n * dm.s) as u32);
        self.g.barrier();
        self.rms(gp.a, &format!("blk.{l}.ple_norm_conv.weight"), gn.a, n * dm.r, dm.h);
        let cw = self.w[&format!("blk.{l}.ple_conv1d.weight")].qs;
        let p = Push::new().addr(gn.a).addr(self.ple_hist.a).addr(cw).addr(gp.a).addr(x.a).u32(dm.r as u32).u32(taps as u32).u32(3).u32(n as u32).addr(self.ck_of(self.ple_hist.a)).u32(self.ck_t).u32(self.ck_n).u32(self.ck_stride(self.ple_hist.a));
        self.g.dispatch("ple_conv", &p, groups(dm.r, 256));
        self.g.barrier();
    }

    fn experts_gpu(&mut self, l: usize, hits: &[(usize, f32)], m: u64, yh: B) {
        let (h, ff) = (self.dm.h, self.dm.ff);
        let ho = self.ho;
        let (hh, meta) = (self.s("hh"), self.s("meta"));
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let mut tab: Vec<u32> = Vec::with_capacity(hits.len() * 8);
        for &(slot, w) in hits {
            let base = self.slots[slot].0;
            let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
            let ex = self.owner[slot].map(|k| k % self.dm.ne).unwrap_or(0) as u32;
            tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, ex, w.to_bits()]);
        }
        let ext = (self.ebias, self.act_mode(), (l * self.dm.ne) as u32);
        self.put_host_u32(ho.meta, &tab);
        self.g.copy(self.hin.1, (ho.meta * 4) as u64, meta.b, 0, (tab.len() * 4) as u64);
        self.g.barrier();
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let p = Push::new().addr(meta.a).addr(m).addr(hh.a).addr(meta.a).u32(h as u32).u32(ff as u32).u32(0).addr(self.grid).u32(kg).addr(ext.0).u32(ext.1).u32(ext.2);
        if x {
            self.g.dispatch2("moe1_gux", &p, ff.div_ceil(8) as u32, hits.len() as u32);
        } else {
            self.g.dispatch2("moe1_gu", &p, ff as u32, hits.len() as u32);
        }
        self.g.barrier();
        let p = Push::new().addr(meta.a).addr(hh.a).addr(yh.a).addr(meta.a).u32(ff as u32).u32(h as u32).u32(hits.len() as u32).u32(0).addr(self.grid).u32(kd).addr(ext.0).u32(ext.1).u32(ext.2);
        self.g.dispatch(if x { "moe1_dnx" } else { "moe1_down" }, &p, h.div_ceil(16) as u32);
        self.g.barrier();
    }

    pub fn mtp_fill(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<(), String> {
        self.mtp_step(src_tok, tok, pos, false).map(|_| ())
    }

    pub fn mtp_draft(&mut self, src_tok: Option<usize>, tok: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.mtp_step(src_tok, tok, pos, true)
    }

    fn mtp_step(&mut self, src_tok: Option<usize>, tok: u32, pos: usize, want: bool) -> Result<Vec<f32>, String> {
        self.ensure_kv(pos + 1)?;
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let ml = c.n_layer;
        let emb = cpu.embed(tok);
        self.put_host(ho.emb, &emb);
        let half = dm.rd / 2;
        let mut rope = vec![0f32; dm.rd];
        for i in 0..half {
            let freq = c.rope_freqs[i];
            let (sn, cs) = (pos as f64 * freq).sin_cos();
            rope[i] = cs as f32 * c.rope_scale;
            rope[half + i] = sn as f32 * c.rope_scale;
        }
        self.put_host(ho.rope, &rope);
        let bdone = pos % 4 == 3;
        if bdone {
            let mut br = vec![0f32; dm.rd];
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * (pos / 4)) as f64 * freq).sin_cos();
                br[i] = cs as f32;
                br[half + i] = sn as f32;
            }
            self.put_host(ho.brope, &br);
        }
        let hb = self.hin.1;
        let (eraw, en, hn, cat, xm, x, rp) = (self.s("eraw"), self.s("en"), self.s("hn"), self.s("cat"), self.s("xm"), self.s("x"), self.s("rope"));
        let src_addr = match src_tok {
            Some(t) => x.at(t * dm.r),
            None => xm.a,
        };
        self.g.copy(hb, (ho.emb * 4) as u64, eraw.b, 0, (dm.h * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (dm.rd * 4) as u64);
        if bdone {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, (dm.rd * 4) as u64);
        }
        self.g.barrier();
        self.rms(eraw.a, &format!("blk.{ml}.nextn.enorm.weight"), en.a, dm.h, dm.h);
        self.rms(src_addr, &format!("blk.{ml}.nextn.hnorm.weight"), hn.a, dm.r, dm.h);
        let h_first = std::env::var("LMX_MTP_HFIRST").is_ok();
        let hb4 = (dm.h * 4) as u64;
        for s in 0..dm.s {
            let base = (s * 2 * dm.h * 4) as u64;
            let (eo, ho2) = if h_first { (base + hb4, base) } else { (base, base + hb4) };
            self.g.copy(en.b, 0, cat.b, eo, hb4);
            self.g.copy(hn.b, (s * dm.h * 4) as u64, cat.b, ho2, hb4);
        }
        self.g.barrier();
        self.mm(&format!("blk.{ml}.nextn.eh_proj.weight"), cat.a, xm.a, dm.s, 2 * dm.h, true);
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        let al = self.hc(&format!("blk.{ml}.hc_attn"), a_att, xm.a, 1);
        self.attention(ml, pos, 1);
        if !want {
            self.g.submit_wait()?;
            return Ok(Vec::new());
        }
        self.write_back_to(xm.a, a_att, al, 1);
        let al = self.hc(&format!("blk.{ml}.hc_ffn"), a_ffn, xm.a, 1);
        let (m, lg, gsh, ush, hm, sg, sh, rt, y) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"), self.s("routed"), self.s("y"));
        self.mm(&format!("blk.{ml}.ffn_gate_inp.weight"), m.a, lg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_inp_shexp.weight"), m.a, sg.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_gate_shexp.weight"), m.a, gsh.a, 1, 0, false);
        self.mm(&format!("blk.{ml}.ffn_up_shexp.weight"), m.a, ush.a, 1, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{ml}.ffn_down_shexp.weight"), hm.a, sh.a, 1, 0, true);
        let hout_b = self.hout.1;
        self.g.copy(m.b, 0, hout_b, 0, (dm.h * 4) as u64);
        self.g.copy(lg.b, 0, hout_b, (NB * dm.h * 4) as u64, (dm.ne * 4) as u64);
        self.g.submit_wait()?;
        let (mv, lv) = unsafe {
            let p = self.hout.2 as *const f32;
            (std::slice::from_raw_parts(p, dm.h).to_vec(), std::slice::from_raw_parts(p.add(NB * dm.h), dm.ne).to_vec())
        };
        let (idx, wts) = cpu.route(ml, &lv);
        let routed = cpu.experts_weighted(ml, &mv, &idx, &wts);
        self.put_host(ho.routed, &routed);
        self.g.copy(hb, (ho.routed * 4) as u64, rt.b, 0, (dm.h * 4) as u64);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        self.write_back_to(xm.a, a_ffn, al, 1);
        let (nb, a2, u, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("out"));
        self.rms(xm.a, &format!("blk.{ml}.nextn.hc_head_norm.weight"), nb.a, dm.r, dm.h);
        let dn = format!("blk.{ml}.nextn.hc_head_down.weight");
        let al = self.w[&dn].rows;
        self.mm(&dn, nb.a, a_att.a, 1, 0, true);
        self.ew(a_att.a, a_att.a, a_att.a, a2.a, al, 0, 1, 1.0 / dm.s as f32);
        self.mm(&format!("blk.{ml}.nextn.hc_head_up.weight"), a2.a, u.a, 1, 0, true);
        let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(1);
        self.g.dispatch("hc_combine", &p, groups(dm.h, 256));
        self.g.barrier();
        let dv = self.draft_vocab.min(c.vocab);
        let head = &self.w["output.weight"];
        gpu::mv(&mut self.g, head, m.a, out.a, 0, dv, false, 1.0);
        self.g.barrier();
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        self.g.copy(out.b, 0, hout_b, off, (dv * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), dv).to_vec() })
    }


    pub fn rollback_to_first(&mut self, sess: &mut GSession, before: &GSession, first: u32) -> Result<(), String> {
        self.g.barrier();
        let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
        for (src, dst, size) in list {
            self.g.copy(src, 0, dst, 0, size);
        }
        self.g.submit_wait()?;
        sess.pos = before.pos + 1;
        sess.h2 = before.h1;
        sess.h1 = first;
        Ok(())
    }

    fn ck_stride(&self, state: u64) -> u32 {
        self.ck.get(&state).map(|c| (c.2 / 4) as u32).unwrap_or(0)
    }

    pub fn forward_verify_argmax(&mut self, sess: &mut GSession, toks: &[u32]) -> Result<Vec<u32>, String> {
        Ok(self.forward_verify(sess, toks, true)?.iter().map(|v| *v as u32).collect())
    }

    pub fn forward_verify(&mut self, sess: &mut GSession, toks: &[u32], argmax: bool) -> Result<Vec<f32>, String> {
        if toks.len() > 1 + DF_CK as usize {
            return Err("too many tokens to verify".into());
        }
        self.ck_t = 0;
        self.ck_n = (toks.len() - 1).max(1) as u32;
        self.want_all = true;
        self.want_argmax = argmax;
        let r = self.forward_batch(sess, toks, true);
        self.ck_t = u32::MAX;
        self.ck_n = 1;
        self.want_all = false;
        self.want_argmax = false;
        r?.ok_or_else(|| "no logits".to_string())
    }

    pub fn rollback_to(&mut self, sess: &mut GSession, before: &GSession, toks: &[u32], k: usize) -> Result<(), String> {
        self.g.barrier();
        let list: Vec<(vk::Buffer, vk::Buffer, u64)> = self.ck.values().map(|(ck, dst, size)| (ck.b, *dst, *size)).collect();
        for (src, dst, size) in list {
            self.g.copy(src, size * k as u64, dst, 0, size);
        }
        self.g.submit_wait()?;
        sess.pos = before.pos + k + 1;
        let (mut h1, mut h2) = (before.h1, before.h2);
        for &t in &toks[..=k] {
            h2 = h1;
            h1 = t;
        }
        sess.h1 = h1;
        sess.h2 = h2;
        Ok(())
    }

    fn ck_of(&self, state: u64) -> u64 {
        self.ck.get(&state).map(|c| c.0.a).unwrap_or(state)
    }

    fn record_zs_moe(&mut self, l: usize, n: usize) {
        let dm = self.dm;
        let (m, lg, sg, sh, bh, yx, y, sa) = (self.s("m"), self.s("logits"), self.s("sg"), self.s("sh"), self.s("bh"), self.s("yexp"), self.s("y"), self.s("slot_addr"));
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let grid = self.grid;
        let x = self.moe_x.get(l).copied().unwrap_or(false);
        let z = self.zs.as_ref().unwrap();
        let ts = 8 + 8 * dm.nu;
        let (mail_l, slot_dev, tab, seq, stride, iters, total, doom) = (z.mail.0 + (l * ZT * z.stride * 4) as u64, z.slot_dev, z.tab, z.seq, z.stride, z.iters, z.total, z.mail.0 + (ZS_DOOM * 4) as u64);
        let p = Push::new()
            .addr(lg.a)
            .addr(m.a)
            .addr(slot_dev.a)
            .addr(sa.a)
            .addr(tab.a)
            .addr(mail_l)
            .u32(dm.ne as u32)
            .u32(dm.nu as u32)
            .u32(l as u32)
            .u32(dm.h as u32)
            .u32(seq)
            .u32(gs as u32)
            .u32((gs + us) as u32)
            .u32(ts as u32)
            .u32(stride as u32)
            .f32(self.lam)
            .u32(self.prot as u32)
            .addr(self.rbias)
            .u32(self.route_mode)
            .f32(self.cpu.cfg.expert_scale);
        self.g.dispatch("route1", &p, n as u32);
        self.g.barrier();
        for t in 0..n {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(m.at(t * dm.h)).addr(bh.at(t * dm.nu * dm.ff)).addr(tb).u32(dm.h as u32).u32(dm.ff as u32).u32(1).addr(grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            if x {
                self.g.dispatch2("moe1_gux", &p, dm.ff.div_ceil(8) as u32, dm.nu as u32);
            } else {
                self.g.dispatch2("moe1_gu", &p, dm.ff as u32, dm.nu as u32);
            }
        }
        self.g.barrier();
        for t in 0..n {
            let tb = tab.a + (t * ts * 4) as u64;
            let p = Push::new().addr(tb + 32).addr(bh.at(t * dm.nu * dm.ff)).addr(yx.at(t * dm.h)).addr(tb).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(1).addr(grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
            self.g.dispatch(if x { "moe1_dnx" } else { "moe1_down" }, &p, dm.h.div_ceil(16) as u32);
        }
        if std::env::var("LMX_ZSBAR").is_ok() {
            self.g.barrier();
        }
        let p = Push::new().addr(mail_l).addr(tab.a).u32(seq).u32(iters).u32(n as u32).u32(ts as u32).addr(doom).u32(total);
        self.g.dispatch("wait1", &p, 1);
        self.g.barrier();
        let routed = mail_l + ((128 + dm.h) * 4) as u64;
        let p = Push::new().addr(routed).addr(sg.a).addr(sh.a).addr(yx.a).addr(tab.a).addr(y.a).u32(dm.h as u32).u32(n as u32).u32(ts as u32).u32(stride as u32);
        self.g.dispatch("moe_fin", &p, groups(n * dm.h, 256));
        self.g.barrier();
    }

    fn serve_zs(&mut self, n: usize) -> Result<(), String> {
        let cpu = Arc::clone(&self.cpu);
        let (h, ne, nl, nu) = (self.dm.h, self.dm.ne, cpu.cfg.n_layer, self.dm.nu);
        let (base, stride, seq) = {
            let z = self.zs.as_ref().unwrap();
            (z.mail.2 as *mut u32, z.stride, z.seq)
        };
        if self.defer_ple {
            self.defer_ple = false;
            let th = Instant::now();
            let (t, h1, h2) = self.ple_req;
            let e = cpu.ple_embed_batch(&[t], h1, h2);
            let pb = unsafe { base.add(nl * ZT * stride) };
            for (i, v) in e.iter().enumerate() {
                unsafe { std::ptr::write_volatile(pb.add(64 + i), v.to_bits()) };
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            unsafe { std::ptr::write_volatile(pb, seq) };
            self.t_host += th.elapsed().as_secs_f64();
        }
        for l in 0..nl {
            if self.dense[l] {
                continue;
            }
            if unsafe { std::ptr::read_volatile(base.add(ZS_DOOM)) } == seq {
                return Ok(());
            }
            let lp = unsafe { base.add(l * ZT * stride) };
            let t0 = Instant::now();
            for t in 0..n {
                let mp = unsafe { lp.add(t * stride) };
                let mut spins = 0u32;
                while unsafe { std::ptr::read_volatile(mp) } != seq {
                    spins = spins.wrapping_add(1);
                    if spins % 4096 == 0 && t0.elapsed().as_secs_f64() > 10.0 {
                        return Err("the GPU stopped responding".into());
                    }
                    std::hint::spin_loop();
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            self.t_gpu += t0.elapsed().as_secs_f64();
            let rd = |t: usize, i: usize| unsafe { std::ptr::read_volatile(lp.add(t * stride + i)) };
            let mut by_e: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            for t in 0..n {
                for k in 0..nu {
                    let e = rd(t, 18 + k) as usize;
                    if e < ne {
                        self.counts[l * ne + e] += 1.0;
                    }
                }
                let nm = rd(t, 1) as usize;
                let h = rd(t, 26) as u64;
                self.hits += h;
                self.misses += nm as u64;
                crate::hw::gpu::note_swaps(h, nm as u64, 0);
                for k in 0..nm {
                    let e = rd(t, 2 + k) as usize;
                    let w = f32::from_bits(rd(t, 10 + k));
                    match by_e.iter_mut().find(|g| g.0 == e) {
                        Some(g) => g.1.push((t, w)),
                        None => by_e.push((e, vec![(t, w)])),
                    }
                }
            }
            if by_e.is_empty() {
                continue;
            }
            let t1 = Instant::now();
            let routed = if n == 1 {
                let idx: Vec<usize> = by_e.iter().map(|g| g.0).collect();
                let wts: Vec<f32> = by_e.iter().map(|g| g.1[0].1).collect();
                let mv: Vec<f32> = (0..h).map(|i| f32::from_bits(rd(0, 128 + i))).collect();
                cpu.experts_weighted(l, &mv, &idx, &wts)
            } else {
                let mut ms = vec![0f32; n * h];
                for t in 0..n {
                    for i in 0..h {
                        ms[t * h + i] = f32::from_bits(rd(t, 128 + i));
                    }
                }
                by_e.sort_by_key(|g| g.0);
                cpu.experts_batch(l, &ms, n, &by_e)
            };
            self.t_experts += t1.elapsed().as_secs_f64();
            for t in 0..n {
                for i in 0..h {
                    unsafe { std::ptr::write_volatile(lp.add(t * stride + 128 + h + i), routed[t * h + i].to_bits()) };
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            unsafe { std::ptr::write_volatile(lp.add(64), seq) };
        }
        Ok(())
    }
    fn ensure_kv(&mut self, end: usize) -> Result<(), String> {
        let need = end.div_ceil(self.kv_pt);
        if need <= self.kv_pages {
            return Ok(());
        }
        let layers: Vec<usize> = (0..self.kc.len()).filter(|&l| self.kc[l].is_some()).collect();
        while self.kv_pages < need {
            let p = self.kv_pages;
            let mut row = Vec::with_capacity(layers.len());
            for &l in &layers {
                let s = self.kv_take_slot()?;
                let base = self.slots[s].0;
                let vbase = base + (self.kv_pt * self.kv_row) as u64;
                let (kt, vt) = (self.kc[l].unwrap(), self.vc[l].unwrap());
                self.g.update_u32(kt.b, (p * 8) as u64, &[base as u32, (base >> 32) as u32]);
                self.g.update_u32(vt.b, (p * 8) as u64, &[vbase as u32, (vbase >> 32) as u32]);
                row.push(s);
            }
            self.kv_slot.push(row);
            self.kv_pages += 1;
        }
        self.g.barrier();
        Ok(())
    }

    fn kv_take_slot(&mut self) -> Result<usize, String> {
        let pb = self.kv_page_bytes;
        let fits = |m: &GpuModel, s: usize| m.class_size[m.slot_class[s]] >= pb;
        if let Some(s) = (0..self.owner.len()).find(|&s| self.owner[s].is_none() && fits(self, s)) {
            self.owner[s] = Some(KV_OWN);
            return Ok(s);
        }
        let victim = (0..self.owner.len())
            .filter(|&s| fits(self, s) && self.owner[s] != Some(KV_OWN))
            .min_by(|a, b| self.counts[self.owner[*a].unwrap()].total_cmp(&self.counts[self.owner[*b].unwrap()]));
        match victim {
            Some(s) => {
                let old = self.owner[s].unwrap();
                self.set_slot(old, None);
                self.owner[s] = Some(KV_OWN);
                Ok(s)
            }
            None => Err("this much context does not fit in GPU memory".into()),
        }
    }

    fn release_kv(&mut self) {
        for row in std::mem::take(&mut self.kv_slot) {
            for s in row {
                self.owner[s] = None;
            }
        }
        self.kv_pages = 0;
    }

    fn set_slot(&mut self, key: usize, slot: Option<usize>) {
        match slot {
            Some(s) => {
                self.slot_of.insert(key, s);
            }
            None => {
                self.slot_of.remove(&key);
            }
        }
        if let Some(z) = self.zs.as_mut() {
            z.host_slot[key] = slot.map(|s| s as u32).unwrap_or(u32::MAX);
            z.dirty = true;
        }
    }

    pub fn cached_experts(&self) -> (usize, usize) {
        (self.slot_of.len(), self.slots.len())
    }

    pub fn usage(&self) -> (usize, usize, Vec<f32>) {
        (self.cpu.cfg.n_layer, self.dm.ne, self.counts.clone())
    }

    pub fn set_usage(&mut self, v: &[f32]) {
        if v.len() == self.counts.len() {
            self.counts.copy_from_slice(v);
        }
    }

    pub fn warm_step(&mut self, max: usize) -> Result<usize, String> {
        if !self.exp_ok || self.slot_of.len() >= self.exp_cap {
            return Ok(0);
        }
        let max = max.min(self.exp_cap - self.slot_of.len());
        let mut free: Vec<Vec<usize>> = vec![Vec::new(); self.slot_class.iter().max().map(|m| m + 1).unwrap_or(0)];
        for (s, o) in self.owner.iter().enumerate().rev() {
            if o.is_none() {
                free[self.slot_class[s]].push(s);
            }
        }
        if free.iter().all(|f| f.is_empty()) {
            return Ok(0);
        }
        let ne = self.dm.ne;
        let mut cand: Vec<usize> = (0..self.counts.len()).filter(|k| !self.slot_of.contains_key(k) && !self.dense[k / ne]).collect();
        cand.sort_by(|a, b| self.counts[*b].total_cmp(&self.counts[*a]).then((a % ne).cmp(&(b % ne))).then(a.cmp(b)));
        let cpu = Arc::clone(&self.cpu);
        let mut picks: Vec<(usize, usize)> = Vec::new();
        let lookahead = self.prefetch_ahead(max);
        let mut ahead: Vec<usize> = Vec::new();
        for key in cand {
            if picks.len() < max && !free.iter().all(|f| f.is_empty()) {
                if let Some(slot) = free[self.layer_class[key / ne]].pop() {
                    picks.push((key, slot));
                    continue;
                }
            }
            if ahead.len() >= lookahead {
                break;
            }
            ahead.push(key);
        }
        let bytes: Vec<&[u8]> = picks.iter().map(|p| p.0).chain(ahead.iter().copied()).flat_map(|k| cpu.expert_bytes(k / ne, k % ne)).collect();
        crate::os::prefetch(&bytes);
        for &(key, slot) in &picks {
            let blob = self.expert_blob(&cpu, key / ne, key % ne)?;
            let parts = Self::expert_parts(&blob, &cpu, key / ne, key % ne);
            let (_, buf, off) = self.slots[slot];
            self.g.stage(buf, off, &parts)?;
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
        }
        self.g.flush_stage()?;
        for &(key, _) in &picks {
            crate::os::release(&cpu.expert_bytes(key / ne, key % ne));
        }
        Ok(picks.len())
    }

    /// Lookahead (experts hinted ahead of the current picks) for `warm_step`.
    /// Only when the RAM cache is active under max-speed: cached blobs are cheap to fetch, so the
    /// lookahead defaults to twice the per-step budget. `LMX_PREFETCH_AHEAD` overrides it (clamped to
    /// 1..=256, never below the budget). With the cache inactive the lookahead is exactly `max`, as before.
    fn prefetch_ahead(&self, max: usize) -> usize {
        if self.xcache.is_none() || !crate::runtime::speed_active() {
            return max;
        }
        let ahead = std::env::var("LMX_PREFETCH_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(max.saturating_mul(2))
            .clamp(1, 256)
            .max(max);
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::diaglog::log("info", "speed", format!("prefetch lookahead: {ahead} experts per step (budget {max}, RAM expert cache active)"), crate::json::Json::Null);
        }
        ahead
    }

    /// Expert blob via the RAM cache; `None` when the cache is disabled (direct mmap load).
    fn expert_blob(&mut self, cpu: &Model, l: usize, e: usize) -> Result<Option<Arc<[u8]>>, String> {
        let Some(cache) = self.xcache.as_mut() else { return Ok(None) };
        cache
            .get_or_load((l as u32, e as u32), || {
                let parts = cpu.expert_bytes(l, e);
                let mut blob = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
                for p in parts {
                    blob.extend_from_slice(p);
                }
                Ok(Arc::from(blob))
            })
            .map(Some)
    }

    /// Parts to stage for one expert: the cached blob as one contiguous part, or the mmap parts.
    fn expert_parts<'a>(blob: &'a Option<Arc<[u8]>>, cpu: &'a Model, l: usize, e: usize) -> Vec<&'a [u8]> {
        match blob {
            Some(b) => vec![&b[..]],
            None => cpu.expert_bytes(l, e).to_vec(),
        }
    }

    pub fn take_stats(&mut self, tokens: usize) -> String {
        let n = tokens.max(1) as f64;
        let s = format!(
            "forward {:.1} ms (submit {:.1} · fence {:.1} · GPU wait {:.1} · CPU experts {:.1} [{} slow calls, {:.0} ms] · host {:.1} · other {:.1}) · cache upkeep {:.1} ms per token · cache {}/{} · hit rate {:.0}% ({} hits, {} misses, {} streamed) · {} swaps · {} redone",
            self.t_fwd * 1000.0 / n,
            self.g.t_submit * 1000.0 / n,
            self.g.t_fence * 1000.0 / n,
            self.t_gpu * 1000.0 / n,
            self.t_experts * 1000.0 / n,
            self.slow_calls,
            self.t_slow * 1000.0,
            self.t_host * 1000.0 / n,
            (self.t_fwd - self.t_gpu - self.t_experts - self.t_host) * 1000.0 / n,
            self.t_maint * 1000.0 / n,
            self.slot_of.len(),
            self.slots.len(),
            100.0 * self.hits as f64 / (self.hits + self.misses).max(1) as f64,
            self.hits,
            self.misses,
            self.streamed,
            self.swaps,
            self.zs.as_ref().map(|z| z.redo).unwrap_or(0)
        );
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
        self.hits = 0;
        self.misses = 0;
        self.streamed = 0;
        self.swaps = 0;
        s
    }

    pub fn maintain_n(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let t0 = Instant::now();
        let r = self.maintain_inner(n_tok, max_swaps);
        self.t_maint += t0.elapsed().as_secs_f64();
        r
    }

    fn maintain_inner(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let decay = 0.995f32.powi(n_tok as i32);
        for c in self.counts.iter_mut() {
            *c *= decay;
        }
        if self.slots.is_empty() || max_swaps == 0 || !self.exp_ok {
            return Ok(());
        }
        let mut cand: Vec<(f32, usize)> = self.counts.iter().enumerate().filter(|(k, c)| **c > 0.5 && !self.slot_of.contains_key(k)).map(|(k, c)| (*c, k)).collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(max_swaps);
        let ne = self.dm.ne;
        let cpu = Arc::clone(&self.cpu);
        for (cnt, key) in cand {
            let kc = self.layer_class[key / ne];
            let room = self.slot_of.len() < self.exp_cap;
            let slot = match (0..self.owner.len()).find(|&s| room && self.owner[s].is_none() && self.slot_class[s] == kc) {
                Some(s) => s,
                None => {
                    let Some((vs, vc)) = self
                        .owner
                        .iter()
                        .enumerate()
                        .filter(|(s, o)| self.slot_class[*s] == kc && o.is_some() && *o != &Some(KV_OWN))
                        .map(|(s, o)| (s, self.counts[o.unwrap()]))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                    else {
                        continue;
                    };
                    if vc * 1.5 + 0.5 >= cnt {
                        continue;
                    }
                    let old = self.owner[vs].take().unwrap();
                    self.set_slot(old, None);
                    vs
                }
            };
            let blob = self.expert_blob(&cpu, key / ne, key % ne)?;
            let parts = Self::expert_parts(&blob, &cpu, key / ne, key % ne);
            let (_, buf, off) = self.slots[slot];
            self.g.stage(buf, off, &parts)?;
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
            self.swaps += 1;
            crate::hw::gpu::note_swaps(0, 0, 1);
        }
        self.g.flush_stage()
    }

    fn moe_batch(&mut self, l: usize, n: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(n);
            return Ok(());
        }
        let dm = self.dm;
        let ho = self.ho;
        let cpu = Arc::clone(&self.cpu);
        let mut by_e: Vec<Vec<(usize, f32)>> = vec![Vec::new(); dm.ne];
        for t in 0..n {
            let (idx, wts) = cpu.route_biased(l, &lv[t * dm.ne..(t + 1) * dm.ne], self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e)));
            for (k, &e) in idx.iter().enumerate() {
                by_e[e].push((t, wts[k]));
                self.counts[l * dm.ne + e] += 1.0;
            }
        }
        let mut tab: Vec<u32> = Vec::new();
        let mut pairs: Vec<u32> = Vec::new();
        let mut pw: Vec<f32> = Vec::new();
        let mut tp = vec![u32::MAX; n * dm.nu];
        let mut fill = vec![0usize; n];
        let mut miss: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let [gs, us, _] = self.exp_sizes[l];
        let [kg, kd] = self.exp_kind[l];
        let mut streamed: HashMap<usize, u64> = HashMap::new();
        if let Some((saddr, _, sptr)) = self.stream {
            let slot_bytes = self.exp_sizes[l].iter().sum::<usize>().next_multiple_of(256);
            let room = if slot_bytes > 0 { self.stream_cap / slot_bytes } else { 0 };
            let mut heavy: Vec<(usize, usize)> = by_e.iter().enumerate().filter(|(e, list)| list.len() >= 3 && !self.slot_of.contains_key(&(l * dm.ne + *e))).map(|(e, list)| (list.len(), e)).collect();
            heavy.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            heavy.truncate(room);
            if !heavy.is_empty() {
                let t0 = Instant::now();
                if self.cold > 0 {
                    let bytes: Vec<&[u8]> = heavy.iter().flat_map(|&(_, e)| cpu.expert_bytes(l, e)).collect();
                    crate::os::prefetch(&bytes);
                }
                let dst = RawPtr(sptr);
                let cpu2 = Arc::clone(&cpu);
                let blobs: Vec<Option<Arc<[u8]>>> = heavy.iter().map(|&(_, e)| self.expert_blob(&cpu, l, e)).collect::<Result<_, String>>()?;
                crate::pool::get().run(heavy.len(), |k| {
                    let e = heavy[k].1;
                    let mut off = k * slot_bytes;
                    for part in Self::expert_parts(&blobs[k], &cpu2, l, e) {
                        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), dst.at(off), part.len()) };
                        off += part.len();
                    }
                });
                for (k, &(_, e)) in heavy.iter().enumerate() {
                    streamed.insert(e, saddr + (k * slot_bytes) as u64);
                }
                self.t_host += t0.elapsed().as_secs_f64();
            }
        }
        for (e, list) in by_e.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            if let Some(&base) = streamed.get(&e) {
                self.streamed += list.len() as u64;
                let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                for chunk in list.chunks(64) {
                    tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                    for &(t, w) in chunk {
                        tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                        fill[t] += 1;
                        pairs.push(t as u32);
                        pw.push(w);
                    }
                }
                continue;
            }
            match self.slot_of.get(&(l * dm.ne + e)) {
                Some(&slot) => {
                    self.hits += list.len() as u64;
                    let base = self.slots[slot].0;
                    let (ga, ua, da) = (base, base + gs as u64, base + (gs + us) as u64);
                    for chunk in list.chunks(64) {
                        tab.extend_from_slice(&[ga as u32, (ga >> 32) as u32, ua as u32, (ua >> 32) as u32, da as u32, (da >> 32) as u32, pairs.len() as u32, chunk.len() as u32 | ((e as u32) << 16)]);
                        for &(t, w) in chunk {
                            tp[t * dm.nu + fill[t]] = pairs.len() as u32;
                            fill[t] += 1;
                            pairs.push(t as u32);
                            pw.push(w);
                        }
                    }
                }
                None => {
                    self.misses += list.len() as u64;
                    miss.push((e, list));
                }
            }
        }
        if self.cold > 0 && !miss.is_empty() {
            let bytes: Vec<&[u8]> = miss.iter().flat_map(|(e, _)| cpu.expert_bytes(l, *e)).collect();
            crate::os::prefetch(&bytes);
        }
        let items = tab.len() / 8;
        let (m, meta, bh, yexp) = (self.s("m"), self.s("meta"), self.s("bh"), self.s("yexp"));
        let hb = self.hin.1;
        if items > 0 {
            self.put_host_u32(ho.meta, &tab);
            self.put_host_u32(ho.meta + ho.pairs, &pairs);
            self.put_host(ho.meta + ho.pw, &pw);
            self.put_host_u32(ho.meta + ho.tp, &tp);
            self.g.copy(hb, (ho.meta * 4) as u64, meta.b, 0, (ho.meta_len * 4) as u64);
            self.g.barrier();
            let int8 = self.g.dot8 && std::env::var("LMX_DOT8").is_ok() && n > 8 && kg == 3 && kd == 3 && dm.h % 256 == 0 && dm.ff % 256 == 0 && self.act_mode() != 1;
            if int8 {
                let (mq, md, ms, hq, hd, hs) = (self.s("mq"), self.s("md"), self.s("ms"), self.s("hq"), self.s("hd"), self.s("hs"));
                let total = n * dm.h / 32;
                let p = Push::new().addr(m.a).addr(mq.a).addr(md.a).addr(ms.a).u32(dm.h as u32).u32(total as u32);
                self.g.dispatch("q8rows", &p, groups(total, 64));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(mq.a).addr(md.a).addr(ms.a).addr(meta.at(ho.pairs)).addr(bh.a).addr(meta.at(ho.pw)).u32(dm.h as u32).u32(dm.ff as u32).u32(1).u32(self.act_mode());
                self.g.dispatch2("moe_q8", &p, groups(dm.ff, 64), items as u32);
                self.g.barrier();
                let total = pairs.len() * dm.ff / 32;
                let p = Push::new().addr(bh.a).addr(hq.a).addr(hd.a).addr(hs.a).u32(dm.ff as u32).u32(total as u32);
                self.g.dispatch("q8rows", &p, groups(total, 64));
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(hq.a).addr(hd.a).addr(hs.a).addr(meta.at(ho.pairs)).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).u32(0).u32(0);
                self.g.dispatch2("moe_q8", &p, groups(dm.h, 64), items as u32);
                if !self.pipe {
                    self.g.submit()?;
                }
            }
            if !int8 {
                let p = Push::new().addr(meta.a).addr(m.a).addr(meta.at(ho.pairs)).addr(bh.a).u32(dm.h as u32).u32(dm.ff as u32).addr(self.grid).u32(kg).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                if n <= 8 {
                    self.g.dispatch2("moen_gu", &p, dm.ff as u32, items as u32);
                } else {
                    self.g.dispatch2("moe_gu", &p, groups(dm.ff, 64), items as u32);
                }
                self.g.barrier();
                let p = Push::new().addr(meta.a).addr(bh.a).addr(yexp.a).addr(meta.at(ho.pw)).u32(dm.ff as u32).u32(dm.h as u32).addr(self.grid).u32(kd).addr(self.ebias).u32(self.act_mode()).u32((l * dm.ne) as u32);
                if n <= 8 {
                    self.g.dispatch2("moen_down", &p, groups(dm.h, 4), items as u32);
                } else {
                    self.g.dispatch2("moe_down", &p, groups(dm.h, 64), items as u32);
                }
                if !self.pipe {
                    self.g.submit()?;
                }
            }
        }
        let t1 = Instant::now();
        let routed = cpu.experts_batch(l, mv, n, &miss);
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, miss.len());
        self.put_host(ho.routed, &routed);
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        self.g.copy(hb, (ho.routed * 4) as u64, rt.b, 0, (n * dm.h * 4) as u64);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, n * dm.h, 8, dm.h, 1.0);
        if items > 0 {
            let p = Push::new().addr(yexp.a).addr(meta.at(ho.tp)).addr(y.a).u32(dm.h as u32).u32(dm.nu as u32).u32(n as u32);
            self.g.dispatch("moe_combine", &p, groups(n * dm.h, 256));
            self.g.barrier();
        }
        Ok(())
    }

    fn mark_cold(&mut self, dt: f64, experts: usize) {
        if experts == 0 {
            return;
        }
        if dt > 0.004 * experts as f64 {
            self.cold = 400;
        } else {
            self.cold = self.cold.saturating_sub(1);
        }
    }

    fn moe_single(&mut self, l: usize, mv: &[f32], lv: &[f32]) -> Result<(), String> {
        if self.dense[l] {
            self.dense_out(1);
            return Ok(());
        }
        let dm = self.dm;
        let ho = self.ho;
        let cpu = Arc::clone(&self.cpu);
        let (idx, wts) = cpu.route_biased(l, lv, self.lam, self.prot, |e| self.slot_of.contains_key(&(l * dm.ne + e)));
        let mut hit_list = Vec::new();
        let mut miss_idx = Vec::new();
        let mut miss_w = Vec::new();
        for (k, &e) in idx.iter().enumerate() {
            let key = l * dm.ne + e;
            self.counts[key] += 1.0;
            match self.slot_of.get(&key) {
                Some(&slot) => hit_list.push((slot, wts[k])),
                None => {
                    miss_idx.push(e);
                    miss_w.push(wts[k]);
                }
            }
        }
        self.hits += hit_list.len() as u64;
        self.misses += miss_idx.len() as u64;
        if self.cold > 0 && !miss_idx.is_empty() {
            let bytes: Vec<&[u8]> = miss_idx.iter().flat_map(|&e| cpu.expert_bytes(l, e)).collect();
            crate::os::prefetch(&bytes);
        }
        let (m, yh) = (self.s("m"), self.s("yh"));
        if !hit_list.is_empty() {
            self.experts_gpu(l, &hit_list, m.a, yh);
            self.g.submit()?;
        }
        let t1 = Instant::now();
        let routed = if miss_idx.is_empty() { vec![0f32; dm.h] } else { cpu.experts_weighted(l, mv, &miss_idx, &miss_w) };
        let dt = t1.elapsed().as_secs_f64();
        self.t_experts += dt;
        self.mark_cold(dt, miss_idx.len());
        if dt > 0.002 {
            self.slow_calls += 1;
            self.t_slow += dt;
        }
        self.put_host(ho.routed, &routed);
        let (rt, sg, sh, y) = (self.s("routed"), self.s("sg"), self.s("sh"), self.s("y"));
        self.g.copy(self.hin.1, (ho.routed * 4) as u64, rt.b, 0, (dm.h * 4) as u64);
        self.g.barrier();
        self.ew(rt.a, sg.a, sh.a, y.a, dm.h, 8, dm.h, 1.0);
        if !hit_list.is_empty() {
            self.ew(yh.a, yh.a, yh.a, y.a, dm.h, 4, 1, 1.0);
        }
        Ok(())
    }

    pub fn forward_batch(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let t0 = Instant::now();
        let r = self.forward_inner(sess, toks, want_logits);
        self.t_fwd += t0.elapsed().as_secs_f64();
        // One decode step ends with logits requested: flush this step's expert-cache stats.
        if want_logits {
            if let Some(c) = self.xcache.as_mut() {
                let _ = c.take_decode_stats();
            }
        }
        r
    }

    fn forward_inner(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let n = toks.len();
        let cap = if self.bank.is_some() { 2 * NB } else { NB };
        if n == 0 || n > cap {
            return Err(format!("batch of {n} tokens is out of range"));
        }
        let pos0 = sess.pos;
        if pos0 + n > self.max_t {
            return Err(format!("context limit of {} tokens reached", self.max_t));
        }
        self.ensure_kv(pos0 + n)?;
        if n > NB || (n >= PIPE_MIN && self.bank.is_some() && std::env::var("LMX_NOPIPE").is_err()) {
            return self.forward_pipe(sess, toks, want_logits);
        }
        let defer = n == 1 && self.zs_live() && self.cpu.cfg.ple_layer.is_some() && std::env::var("LMX_NODEFER").is_err();
        self.prologue_ex(toks, pos0, sess.h1, sess.h2, defer);
        self.defer_ple = defer;
        self.ple_req = (toks[0], sess.h1, sess.h2);
        let x = self.s("x");
        self.forward_layers(sess, toks, want_logits, x)
    }

    fn prologue(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32) {
        self.prologue_ex(toks, pos0, h1, h2, false);
    }

    fn prologue_ex(&mut self, toks: &[u32], pos0: usize, h1: u32, h2: u32, defer_ple: bool) {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let ho = self.ho;
        let n = toks.len();
        let th = Instant::now();
        cpu.prefetch_embed(toks);
        for (t, &tok) in toks.iter().enumerate() {
            let emb = cpu.embed(tok);
            for k in 0..dm.s {
                self.put_host(ho.emb + t * dm.r + k * dm.h, &emb);
            }
        }
        let half = c.rope_freqs.len();
        let hs = c.rope_freqs_swa.len();
        let mut rope = vec![0f32; n * dm.rd];
        for t in 0..n {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((pos0 + t) as f64 * freq).sin_cos();
                rope[t * dm.rd + i] = cs as f32 * c.rope_scale;
                rope[t * dm.rd + half + i] = sn as f32 * c.rope_scale;
            }
            for i in 0..hs {
                let (sn, cs) = ((pos0 + t) as f64 * c.rope_freqs_swa[i]).sin_cos();
                rope[t * dm.rd + 2 * half + i] = cs as f32;
                rope[t * dm.rd + 2 * half + hs + i] = sn as f32;
            }
        }
        self.put_host(ho.rope, &rope);
        let (b0, b1) = (pos0 / 4, (pos0 + n) / 4);
        let mut brope = vec![0f32; (b1 - b0) * dm.rd];
        for (k, b) in (b0..b1).enumerate() {
            for i in 0..half {
                let freq = c.rope_freqs[i];
                let (sn, cs) = ((4 * b) as f64 * freq).sin_cos();
                brope[k * dm.rd + i] = cs as f32;
                brope[k * dm.rd + half + i] = sn as f32;
            }
        }
        self.put_host(ho.brope, &brope);
        if c.ple_layer.is_some() && !defer_ple {
            let e = cpu.ple_embed_batch(toks, h1, h2);
            self.put_host(ho.e, &e);
        }
        self.t_host += th.elapsed().as_secs_f64();
        let hb = self.hin.1;
        let (x, rp, eb) = (self.s("x"), self.s("rope"), self.s("e"));
        self.g.copy(hb, (ho.emb * 4) as u64, x.b, 0, (n * dm.r * 4) as u64);
        self.g.copy(hb, (ho.rope * 4) as u64, rp.b, 0, (n * dm.rd * 4) as u64);
        if b1 > b0 {
            let brd = self.s("brope_dev");
            self.g.copy(hb, (ho.brope * 4) as u64, brd.b, 0, ((b1 - b0) * dm.rd * 4) as u64);
        }
        if c.ple_layer.is_some() && !defer_ple {
            self.g.copy(hb, (ho.e * 4) as u64, eb.b, 0, (n * dm.pe * 4) as u64);
        }
        self.g.barrier();
    }

    fn layer_pre(&mut self, l: usize, pos0: usize, n: usize) -> usize {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let x = self.s("x");
        let (a_att, a_ffn) = (self.s("a_att"), self.s("a_ffn"));
        if Some(l) == c.ple_layer {
            if self.defer_ple {
                let z = self.zs.as_ref().unwrap();
                let off = (c.n_layer * ZT * z.stride * 4) as u64;
                let (mail_a, mail_b, seq) = (z.mail.0 + off, z.mail.1, z.seq);
                let p = Push::new().addr(mail_a).u32(seq).u32(z.iters).addr(z.mail.0 + (ZS_DOOM * 4) as u64).u32(z.total);
                self.g.dispatch("waitf", &p, 1);
                self.g.barrier();
                let eb = self.s("e");
                self.g.copy(mail_b, off + 256, eb.b, 0, (n * dm.pe * 4) as u64);
                self.g.barrier();
            }
            self.ple(l, n);
        }
        self.tap(l, n, false);
        let al = self.hc(&format!("blk.{l}.hc_attn"), a_att, x.a, n);
        self.tap(l, n, true);
        if c.mla.is_some() {
            self.mla(l, pos0, n);
        } else if c.shortconv[l] {
            self.shortconv(l, n);
        } else if c.full_attn[l] {
            self.attention(l, pos0, n);
        } else {
            self.deltanet(l, n);
        }
        if c.gemma {
            let y = self.s("y");
            self.rms(y.a, &format!("blk.{l}.post_attention_norm.weight"), y.a, n * dm.h, dm.h);
            self.write_back(a_att, al, n);
            let (m, lg, sg) = (self.s("m"), self.s("logits"), self.s("sg"));
            self.rms(x.a, &format!("blk.{l}.ffn_norm.weight"), m.a, n * dm.h, dm.h);
            self.dense_ffn(l, n);
            let sh = self.s("sh");
            self.rms(sh.a, &format!("blk.{l}.post_ffw_norm_1.weight"), sh.a, n * dm.h, dm.h);
            self.rms(x.a, &format!("blk.{l}.router_norm"), m.a, n * dm.h, dm.h);
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, -30.0);
            self.rms(x.a, &format!("blk.{l}.pre_ffw_norm_2.weight"), m.a, n * dm.h, dm.h);
            return al;
        }
        self.write_back(a_att, al, n);
        let al = self.hc(&format!("blk.{l}.hc_ffn"), a_ffn, x.a, n);
        if self.dense[l] {
            self.dense_ffn(l, n);
            return al;
        }
        let (m, lg, gsh, ush, hm, sg, sh) = (self.s("m"), self.s("logits"), self.s("gsh"), self.s("ush"), self.s("hmid"), self.s("sg"), self.s("sh"));
        if !self.w.contains_key(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, true);
            self.ew(sh.a, sh.a, sh.a, sh.a, n * dm.h, 10, 1, 0.0);
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 10, 1, 0.0);
            let _ = (gsh, ush, hm);
            return al;
        }
        self.mm(&format!("blk.{l}.ffn_gate_inp.weight"), m.a, lg.a, n, 0, false);
        if self.w.contains_key(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
            self.mm(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), m.a, sg.a, n, 0, false);
        } else {
            self.ew(sg.a, sg.a, sg.a, sg.a, n, 14, 1, 30.0);
        }
        self.mm(&format!("blk.{l}.ffn_gate_shexp.weight"), m.a, gsh.a, n, 0, false);
        self.mm(&format!("blk.{l}.ffn_up_shexp.weight"), m.a, ush.a, n, 0, true);
        self.ew(gsh.a, ush.a, ush.a, hm.a, n * dm.ff, 3, 1, 1.0);
        self.mm(&format!("blk.{l}.ffn_down_shexp.weight"), hm.a, sh.a, n, 0, true);
        al
    }

    fn layer_readout(&mut self, n: usize) {
        let dm = self.dm;
        let (m, lg) = (self.s("m"), self.s("logits"));
        let hout_b = self.hout.1;
        self.g.copy(m.b, 0, hout_b, 0, (n * dm.h * 4) as u64);
        self.g.copy(lg.b, 0, hout_b, (NB * dm.h * 4) as u64, (n * dm.ne * 4) as u64);
    }

    fn read_hout(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let dm = self.dm;
        unsafe {
            let p = self.hout.2 as *const f32;
            (std::slice::from_raw_parts(p, n * dm.h).to_vec(), std::slice::from_raw_parts(p.add(NB * dm.h), n * dm.ne).to_vec())
        }
    }

    fn swap_bank(&mut self) {
        if let Some(b) = self.bank.as_mut() {
            std::mem::swap(&mut self.sc, &mut b.sc);
            std::mem::swap(&mut self.hin, &mut b.hin);
            std::mem::swap(&mut self.hout, &mut b.hout);
            if b.stream.is_some() {
                std::mem::swap(&mut self.stream, &mut b.stream);
            }
        }
    }

    fn forward_pipe(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let cpu = Arc::clone(&self.cpu);
        let nl = cpu.cfg.n_layer;
        let n = toks.len();
        let na = n / 2;
        let (ta, tb) = (&toks[..na], &toks[na..]);
        let pos0 = sess.pos;
        let (h1a, h2a) = (sess.h1, sess.h2);
        let (mut h1b, mut h2b) = (h1a, h2a);
        for &t in ta {
            h2b = h1b;
            h1b = t;
        }
        self.pipe = true;
        if let Some(z) = self.zs.as_mut() {
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
        }
        self.prologue(ta, pos0, h1a, h2a);
        self.tap_row = 0;
        let mut al_a = self.layer_pre(0, pos0, na);
        self.layer_readout(na);
        let mut sa = self.g.submit_flip()?;
        self.swap_bank();
        self.g.barrier();
        self.prologue(tb, pos0 + na, h1b, h2b);
        self.tap_row = na;
        let mut al_b = self.layer_pre(0, pos0 + na, tb.len());
        self.layer_readout(tb.len());
        let mut sb = self.g.submit_flip()?;
        self.swap_bank();
        let result = (|| -> Result<(), String> {
            for l in 0..nl {
                let t0 = Instant::now();
                self.g.wait_slot(sa)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                let (mv, lv) = self.read_hout(na);
                self.g.barrier();
                self.moe_batch(l, na, &mv, &lv)?;
                self.ffn_back(l, al_a, na);
                if l + 1 < nl {
                    self.tap_row = 0;
                    al_a = self.layer_pre(l + 1, pos0, na);
                    self.layer_readout(na);
                }
                sa = self.g.submit_flip()?;
                self.swap_bank();
                let t0 = Instant::now();
                self.g.wait_slot(sb)?;
                self.t_gpu += t0.elapsed().as_secs_f64();
                let nb = tb.len();
                let (mv, lv) = self.read_hout(nb);
                self.g.barrier();
                self.moe_batch(l, nb, &mv, &lv)?;
                self.ffn_back(l, al_b, nb);
                if l + 1 < nl {
                    self.tap_row = na;
                    al_b = self.layer_pre(l + 1, pos0 + na, nb);
                    self.layer_readout(nb);
                }
                sb = self.g.submit_flip()?;
                self.swap_bank();
            }
            Ok(())
        })();
        self.pipe = false;
        self.g.wait_all()?;
        result?;
        if self.drafter.is_some() {
            self.draft_ctx(pos0, n);
            self.g.submit_wait()?;
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            return Ok(None);
        }
        if self.head_all {
            let mut la = self.output_head(na)?;
            self.swap_bank();
            let lb = self.output_head(tb.len());
            self.swap_bank();
            la.extend(lb?);
            return Ok(Some(la));
        }
        self.swap_bank();
        let logits = self.output_head(tb.len());
        self.swap_bank();
        logits.map(Some)
    }

    fn forward_layers(&mut self, sess: &mut GSession, toks: &[u32], want_logits: bool, x: B) -> Result<Option<Vec<f32>>, String> {
        let cpu = Arc::clone(&self.cpu);
        let c = &cpu.cfg;
        let dm = self.dm;
        let n = toks.len();
        let pos0 = sess.pos;
        let before = (sess.pos, sess.h1, sess.h2);
        let zs = n <= ZT && self.zs_live() && (n == 1 || std::env::var("LMX_NOZSN").is_err());
        let mut guarded = false;
        if let Some(z) = self.zs.as_mut() {
            if n <= ZT && z.cool > 0 {
                z.cool -= 1;
            }
            if z.dirty {
                let (b, data) = (z.slot_dev.b, z.host_slot.clone());
                z.dirty = false;
                self.g.update_u32(b, 0, &data);
                self.g.barrier();
            }
            if zs {
                z.seq = z.seq.wrapping_add(1).max(1);
                guarded = !z.guard.is_empty();
            }
        }
        if guarded {
            let guard = self.zs.as_ref().map(|z| z.guard.clone()).unwrap_or_default();
            for i in 0..self.state_bytes.len().min(guard.len()) {
                let (src, size) = self.state_bytes[i];
                self.g.copy(src, 0, guard[i], 0, size);
            }
            self.g.barrier();
        }
        for l in 0..c.n_layer {
            let al = self.layer_pre(l, pos0, n);
            if zs && self.dense[l] {
                self.dense_out(n);
                self.ffn_back(l, al, n);
                continue;
            }
            if zs {
                self.record_zs_moe(l, n);
                self.ffn_back(l, al, n);
                continue;
            }
            self.layer_readout(n);
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            let (mv, lv) = self.read_hout(n);
            if n == 1 {
                self.moe_single(l, &mv, &lv)?;
            } else {
                self.moe_batch(l, n, &mv, &lv)?;
            }
            self.ffn_back(l, al, n);
        }
        let _ = (dm, x);
        if self.drafter.is_some() {
            self.tap_row = 0;
            self.draft_ctx(pos0, n);
        }
        for &tok in toks {
            sess.h2 = sess.h1;
            sess.h1 = tok;
        }
        sess.pos += n;
        if !want_logits {
            if zs {
                self.g.submit()?;
                self.serve_zs(n)?;
            }
            let t0 = Instant::now();
            self.g.submit_wait()?;
            self.t_gpu += t0.elapsed().as_secs_f64();
            if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
                return self.forward_inner(sess, toks, want_logits);
            }
            return Ok(None);
        }
        let k = self.record_head(n);
        if zs {
            self.g.submit()?;
            self.serve_zs(n)?;
        }
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        if zs && self.zs_doomed() && self.zs_recover(sess, before, guarded)? {
            return self.forward_inner(sess, toks, want_logits);
        }
        Ok(Some(self.read_logits(k)))
    }

    fn zs_live(&self) -> bool {
        self.zs.as_ref().map(|z| z.cool == 0).unwrap_or(false)
    }

    fn zs_doomed(&self) -> bool {
        self.zs.as_ref().map(|z| unsafe { std::ptr::read_volatile((z.mail.2 as *const u32).add(ZS_DOOM)) } == z.seq).unwrap_or(false)
    }

    fn zs_recover(&mut self, sess: &mut GSession, before: (usize, u32, u32), guarded: bool) -> Result<bool, String> {
        let Some(z) = self.zs.as_mut() else {
            return Ok(false);
        };
        z.cool = ZS_COOL;
        z.redo += 1;
        if z.redo <= 3 {
            crate::ipc::log("info", format!("cpu experts were late for the gpu, redoing the step safely ({})", z.redo));
        }
        if !guarded {
            return Ok(false);
        }
        let guard = z.guard.clone();
        self.g.barrier();
        for i in 0..self.state_bytes.len().min(guard.len()) {
            let (dst, size) = self.state_bytes[i];
            self.g.copy(guard[i], 0, dst, 0, size);
        }
        self.g.submit_wait()?;
        sess.pos = before.0;
        sess.h1 = before.1;
        sess.h2 = before.2;
        Ok(true)
    }

    fn record_head(&mut self, n: usize) -> usize {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        let k = if self.head_all { n } else if self.want_all { n.min(8) } else { 1 };
        let (x, a_att) = (self.s("x"), self.s("a_att"));
        let xo = x.at((n - k) * dm.r);
        let (nb, a2, u, m, out) = (self.s("n"), self.s("a2"), self.s("u"), self.s("m"), self.s("out"));
        if self.plain() {
            self.rms(xo, "output_norm.weight", m.a, k * dm.h, dm.h);
        } else {
            self.rms(xo, "output_hc_norm.weight", nb.a, k * dm.r, dm.h);
            let al = self.w["output_hc_down.weight"].rows;
            self.mm("output_hc_down.weight", nb.a, a_att.a, k, 0, true);
            self.ew(a_att.a, a_att.a, a_att.a, a2.a, k * al, 0, 1, 1.0 / dm.s as f32);
            self.mm("output_hc_up.weight", a2.a, u.a, k, al, true);
            let p = Push::new().addr(u.a).addr(nb.a).addr(m.a).u32(dm.h as u32).u32(dm.s as u32).u32(k as u32);
            self.g.dispatch("hc_combine", &p, groups(k * dm.h, 256));
            self.g.barrier();
        }
        let off = (NB * (dm.h + dm.ne) * 4) as u64;
        let hout_b = self.hout.1;
        if self.head_all {
            let am = self.s("amax");
            let head = self.w["output.weight"];
            let mut c = 0;
            while c < k {
                let r = (k - c).min(8);
                gpu::mm(&mut self.g, &head, m.at(c * dm.h), out.a, r, dm.h);
                self.g.barrier();
                let p = Push::new().addr(out.a).addr(am.at(c)).u32(vocab as u32);
                self.g.dispatch("dmax", &p, r as u32);
                self.g.barrier();
                c += r;
            }
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
            return k;
        }
        self.mm("output.weight", m.a, out.a, k, 0, true);
        if self.want_argmax {
            let am = self.s("amax");
            let p = Push::new().addr(out.a).addr(am.a).u32(vocab as u32);
            self.g.dispatch("dmax", &p, k as u32);
            self.g.barrier();
            self.g.copy(am.b, 0, hout_b, off, (k * 4) as u64);
        } else {
            self.g.copy(out.b, 0, hout_b, off, (k * vocab * 4) as u64);
        }
        k
    }

    fn read_logits(&self, k: usize) -> Vec<f32> {
        let dm = self.dm;
        let vocab = self.cpu.cfg.vocab;
        if self.want_argmax {
            return unsafe { std::slice::from_raw_parts((self.hout.2 as *const u32).add(NB * (dm.h + dm.ne)), k) }.iter().map(|v| *v as f32).collect();
        }
        let mut v = unsafe { std::slice::from_raw_parts((self.hout.2 as *const f32).add(NB * (dm.h + dm.ne)), k * vocab).to_vec() };
        self.cpu.softcap(&mut v);
        v
    }

    fn output_head(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let k = self.record_head(n);
        let t0 = Instant::now();
        self.g.submit_wait()?;
        self.t_gpu += t0.elapsed().as_secs_f64();
        Ok(self.read_logits(k))
    }
}

impl GpuModel {
    pub fn attach_drafter(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let vocab = self.cpu.cfg.vocab;
        let dv = std::env::var("LMX_DVOCAB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536).min(vocab);
        let d = crate::turbo::Drafter::load(&mut self.g, dir, dv)?;
        self.tap_layers = d.cfg.taps.clone();
        self.tap_buf = Some(B { a: d.s["taps"].a, b: d.s["taps"].b });
        self.drafter = Some(d);
        Ok(())
    }

    pub fn datagen_mode(&mut self, on: bool) {
        self.head_all = on;
        self.want_argmax = on;
    }

    pub fn enable_taps(&mut self, layers: &[usize]) -> Result<(), String> {
        let bytes = (2 * NB * layers.len() * self.dm.h * 4) as u64;
        let (a, b) = self.g.buffer(bytes)?;
        self.tap_buf = Some(B { a, b });
        self.tap_rb = Some(self.g.readback_buffer(bytes)?);
        self.tap_layers = layers.to_vec();
        Ok(())
    }

    pub fn read_taps(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let (tb, rb) = (self.tap_buf.ok_or("taps are off")?, self.tap_rb.ok_or("taps are off")?);
        let len = n * self.tap_layers.len() * self.dm.h;
        self.g.barrier();
        self.g.copy(tb.b, 0, rb.1, 0, (len * 4) as u64);
        self.g.submit_wait()?;
        Ok(unsafe { std::slice::from_raw_parts(rb.2 as *const f32, len) }.to_vec())
    }

    fn tap(&mut self, l: usize, n: usize, after_mix: bool) {
        let Some(tb) = self.tap_buf else { return };
        if l == 0 || (self.tap_mode == 0) != after_mix {
            return;
        }
        let Some(idx) = self.tap_layers.iter().position(|&t| t + 1 == l) else { return };
        let (taps, nt) = (tb.a, self.tap_layers.len());
        let (x, m) = (self.s("x"), self.s("m"));
        let p = Push::new().addr(x.a).addr(m.a).addr(taps).u32(n as u32).u32(self.dm.h as u32).u32(self.dm.s as u32).u32(idx as u32).u32(nt as u32).u32(self.tap_mode).u32(self.tap_row as u32);
        self.g.dispatch("tap_cap", &p, groups(n * self.dm.h, 256));
        self.g.barrier();
    }

    fn rmsv(&mut self, x: u64, w: u64, wlen: usize, y: u64, total: usize, group: usize, eps: f32) {
        let p = Push::new().addr(x).addr(w).addr(y).u32(group as u32).u32(wlen as u32).f32(eps);
        self.g.dispatch("rmsnorm", &p, (total / group) as u32);
        self.g.barrier();
    }

    fn dmm(&mut self, name: &str, x: u64, y: u64, n: usize) {
        let w = self.drafter.as_ref().unwrap().w[name];
        gpu::mm(&mut self.g, &w, x, y, n, w.cols);
    }

    fn drope(&mut self, src: u64, vsrc: u64, rk: u64, rv: u64, heads: usize, pos0: usize, n: usize, write: bool, src_stride: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (hd, rope) = (d.cfg.hd, d.s["rope"].a);
        let p = Push::new()
            .addr(src)
            .addr(vsrc)
            .addr(rk)
            .addr(rv)
            .addr(rope)
            .u32(heads as u32)
            .u32(hd as u32)
            .u32(pos0 as u32)
            .u32((crate::turbo::RING - 1) as u32)
            .u32(write as u32)
            .u32(src_stride as u32)
            .u32(src_stride as u32);
        self.g.dispatch("drope", &p, (n * heads) as u32);
        self.g.barrier();
    }

    fn dconv(&mut self, x: u64, proj: u64, base: u64, y: u64, n: usize, side: u32) {
        let d = self.drafter.as_ref().unwrap();
        let (h, gs, taps, block) = (d.cfg.hidden, d.cfg.gsize, d.cfg.ctaps, d.cfg.block);
        let ps = 2 * taps * (h / gs);
        let p = Push::new().addr(x).addr(proj).addr(base).addr(y).u32(n as u32).u32(h as u32).u32(side).u32(gs as u32).u32(taps as u32).u32(block as u32).u32(ps as u32);
        self.g.dispatch("dconv", &p, groups(n * h, 256));
        self.g.barrier();
    }

    fn put_rope(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let rope = d.rope_rows(pos0, n);
        let off = 8 * d.cfg.hidden;
        let (hb, hp, rb) = (d.host.1, d.host.2, d.s["rope"].b);
        unsafe { std::ptr::copy_nonoverlapping(rope.as_ptr(), (hp as *mut f32).add(off), rope.len()) };
        self.g.copy(hb, (off * 4) as u64, rb, 0, (rope.len() * 4) as u64);
        self.g.barrier();
    }

    fn draft_ctx(&mut self, pos0: usize, n: usize) {
        let d = self.drafter.as_ref().unwrap();
        let (h, nkv, hd, nl, eps, nt) = (d.cfg.hidden, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.taps.len());
        let (taps, ctx, ctxn, kc, vc, kn) = (d.s["taps"].a, d.s["ctx"].a, d.s["ctxn"].a, d.s["kc"].a, d.s["vc"].a, d.s["kn"].a);
        let hn = d.v["hidden_norm.weight"];
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let kns: Vec<u64> = (0..nl).map(|i| d.v[&format!("layers.{i}.self_attn.k_norm.weight")]).collect();
        let _ = nt;
        self.put_rope(pos0, n);
        self.dmm("fc.weight", taps, ctx, n);
        self.g.barrier();
        self.rmsv(ctx, hn, h, ctxn, n * h, h, eps);
        for i in 0..nl {
            self.dmm(&format!("layers.{i}.self_attn.k_proj.weight"), ctxn, kc, n);
            self.dmm(&format!("layers.{i}.self_attn.v_proj.weight"), ctxn, vc, n);
            self.g.barrier();
            self.rmsv(kc, kns[i], hd, kn, n * nkv * hd, hd, eps);
            self.drope(kn, vc, rk[i], rv[i], nkv, pos0, n, true, nkv * hd);
        }
    }

    pub fn draft_block(&mut self, anchor: u32, pos: usize, use_sel: bool) -> Result<Vec<u32>, String> {
        let (cands, hpv) = self.draft_cands(anchor, pos)?;
        Ok(self.drafter.as_ref().unwrap().walk(anchor, &cands, &hpv, use_sel))
    }

    pub fn draft_cands(&mut self, anchor: u32, pos: usize) -> Result<(Vec<Vec<(u32, f32)>>, Vec<f32>), String> {
        let cpu = Arc::clone(&self.cpu);
        let d = self.drafter.as_ref().ok_or("no drafter attached")?;
        let (h, nh, nkv, hd, nl, eps, nb, mask, rank, topk, window, dv) = (d.cfg.hidden, d.cfg.nh, d.cfg.nkv, d.cfg.hd, d.cfg.layers, d.cfg.eps, d.cfg.block, d.cfg.mask, d.cfg.rank, d.cfg.topk, d.cfg.window, d.dv);
        let b = |k: &str| d.s[k].a;
        let (x, res, hn, hc, proj, q, qn, k, v, att, o, gate, up, act, hout, hf, logits, hp, kn) = (b("x"), b("res"), b("hn"), b("hc"), b("proj"), b("q"), b("qn"), b("k"), b("v"), b("att"), b("o"), b("gate"), b("up"), b("act"), b("hout"), b("hf"), b("logits"), b("hp"), b("kn"));
        let (xb, logits_b, hp_b) = (d.s["x"].b, d.s["logits"].b, d.s["hp"].b);
        let (hostb, hostp, rbb, rbp) = (d.host.1, d.host.2, d.rb.1, d.rb.2);
        let (rk, rv) = (d.ring_k.clone(), d.ring_v.clone());
        let vv = d.v.clone();
        let mut emb = cpu.embed(anchor);
        let me = match &d.mask_emb {
            Some(v) => v.clone(),
            None => cpu.embed(mask),
        };
        let (conv, sel) = (d.conv, d.sel);
        for _ in 1..nb {
            emb.extend_from_slice(&me);
        }
        unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hostp as *mut f32, emb.len()) };
        self.g.copy(hostb, 0, xb, 0, (emb.len() * 4) as u64);
        self.put_rope(pos, nb);
        for i in 0..nl {
            let pre = format!("layers.{i}.");
            if i == 0 {
                self.ew(x, x, x, res, nb * h, 6, 1, 1.0);
            } else {
                self.ew(hout, hout, hout, res, nb * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}input_layernorm.weight")], h, hn, nb * h, h, eps);
            let ain = if conv {
                self.dmm(&format!("{pre}attention_conv.kernel_projection.weight"), hn, proj, nb);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}self_attn.q_proj.weight"), ain, q, nb);
            self.dmm(&format!("{pre}self_attn.k_proj.weight"), ain, k, nb);
            self.dmm(&format!("{pre}self_attn.v_proj.weight"), ain, v, nb);
            self.g.barrier();
            self.rmsv(q, vv[&format!("{pre}self_attn.q_norm.weight")], hd, qn, nb * nh * hd, hd, eps);
            self.rmsv(k, vv[&format!("{pre}self_attn.k_norm.weight")], hd, kn, nb * nkv * hd, hd, eps);
            self.drope(qn, qn, qn, qn, nh, pos, nb, false, nh * hd);
            self.drope(kn, v, rk[i], rv[i], nkv, pos, nb, true, nkv * hd);
            let p = Push::new()
                .addr(qn)
                .addr(rk[i])
                .addr(rv[i])
                .addr(att)
                .u32(pos as u32)
                .u32(nh as u32)
                .u32(nkv as u32)
                .u32(hd as u32)
                .u32(window as u32)
                .u32((crate::turbo::RING - 1) as u32)
                .f32(1.0 / (hd as f32).sqrt());
            self.g.dispatch(if nh / nkv == 4 { "dattn4" } else { "dattn" }, &p, (nb * nkv) as u32);
            self.g.barrier();
            self.dmm(&format!("{pre}self_attn.o_proj.weight"), att, o, nb);
            self.g.barrier();
            if conv {
                self.dconv(o, proj, vv[&format!("{pre}attention_conv.base_kernel")], hc, nb, 1);
                self.ew(hc, hc, hc, res, nb * h, 4, 1, 1.0);
            } else {
                self.ew(o, o, o, res, nb * h, 4, 1, 1.0);
            }
            self.rmsv(res, vv[&format!("{pre}post_attention_layernorm.weight")], h, hn, nb * h, h, eps);
            let min = if conv {
                self.dmm(&format!("{pre}mlp_conv.kernel_projection.weight"), hn, proj, nb);
                self.g.barrier();
                self.dconv(hn, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hc, nb, 0);
                hc
            } else {
                hn
            };
            self.dmm(&format!("{pre}mlp.gate_proj.weight"), min, gate, nb);
            self.dmm(&format!("{pre}mlp.up_proj.weight"), min, up, nb);
            self.g.barrier();
            let ffn = self.drafter.as_ref().unwrap().cfg.ff;
            self.ew(gate, up, up, act, nb * ffn, 3, 1, 1.0);
            if conv {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, o, nb);
                self.g.barrier();
                self.dconv(o, proj, vv[&format!("{pre}mlp_conv.base_kernel")], hout, nb, 1);
            } else {
                self.dmm(&format!("{pre}mlp.down_proj.weight"), act, hout, nb);
                self.g.barrier();
            }
        }
        self.ew(hout, hout, hout, res, nb * h, 4, 1, 1.0);
        self.rmsv(res, vv["norm.weight"], h, hf, nb * h, h, eps);
        let head = GpuWeight { rows: dv, ..self.w["output.weight"] };
        gpu::mm(&mut self.g, &head, hf + (h * 4) as u64, logits, nb - 1, h);
        let rank = if sel { rank } else { 0 };
        if sel {
            self.dmm("candidate_selector.hidden_projection.weight", hf + (h * 4) as u64, hp, nb - 1);
        }
        self.g.barrier();
        self.g.copy(logits_b, 0, rbb, 0, ((nb - 1) * dv * 4) as u64);
        if sel {
            self.g.copy(hp_b, 0, rbb, ((nb - 1) * dv * 4) as u64, ((nb - 1) * rank * 4) as u64);
        }
        self.g.submit_wait()?;
        let lg = unsafe { std::slice::from_raw_parts(rbp as *const f32, (nb - 1) * dv) };
        let hpv = unsafe { std::slice::from_raw_parts((rbp as *const f32).add((nb - 1) * dv), (nb - 1) * rank) }.to_vec();
        let mut cands = Vec::with_capacity(nb - 1);
        for e in 0..nb - 1 {
            let row = &lg[e * dv..(e + 1) * dv];
            let mut idx: Vec<u32> = (0..dv as u32).collect();
            let kk = topk.min(dv);
            idx.select_nth_unstable_by(kk - 1, |a, b| row[*b as usize].total_cmp(&row[*a as usize]));
            let mut top: Vec<(u32, f32)> = idx[..kk].iter().map(|&i| (i, row[i as usize])).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            cands.push(top);
        }
        Ok((cands, hpv))
    }
}

static WARM_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_GEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARM_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn warm_msg(done: usize, total: usize, finished: bool) -> crate::json::Json {
    crate::json::Json::obj().set("type", "warm_progress").set("done", done).set("total", total).set("finished", finished)
}

fn warm_report_begin(total: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    WARM_DONE.store(0, Relaxed);
    WARM_TOTAL.store(total, Relaxed);
    WARM_ON.store(true, Relaxed);
    let gen = WARM_GEN.fetch_add(1, Relaxed) + 1;
    std::thread::spawn(move || loop {
        if WARM_GEN.load(Relaxed) != gen {
            return;
        }
        let on = WARM_ON.load(Relaxed);
        crate::ipc::send(&warm_msg(WARM_DONE.load(Relaxed), WARM_TOTAL.load(Relaxed), !on));
        if !on {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1000));
    });
}

fn warm_report_end() {
    WARM_ON.store(false, std::sync::atomic::Ordering::Relaxed);
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        self.warm_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl GpuModel {
    pub fn start_warm(&mut self, wait: bool) {
        self.start_warm_after(wait, 0, false);
    }

    pub fn start_warm_reported(&mut self) {
        self.start_warm_after(false, 0, true);
    }

    pub fn start_warm_after(&mut self, wait: bool, delay_secs: u64, report: bool) {
        if std::env::var("LMX_NOWARM").is_ok() {
            if report {
                warm_report_end();
            }
            return;
        }
        let cpu = Arc::clone(&self.cpu);
        let (nl, ne) = (cpu.cfg.n_layer, cpu.cfg.n_expert);
        let mut order: Vec<(f32, usize)> = (0..nl * ne).filter(|k| !self.slot_of.contains_key(k) && !self.dense[k / ne]).map(|k| (self.counts[k], k)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let order: Arc<Vec<usize>> = Arc::new(order.into_iter().map(|o| o.1).collect());
        if report {
            warm_report_begin(order.len());
        }
        self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        let total = crate::os::memory_status().map(|m| m.total).unwrap_or(0);
        let reserve = if cfg!(target_os = "linux") { (total / 6).max(3 << 30) } else { (total / 4).max(4 << 30) };
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = std::env::var("LMX_WARMT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (cpu, order, next, stop) = (Arc::clone(&cpu), Arc::clone(&order), Arc::clone(&next), Arc::clone(&self.warm_stop));
                std::thread::spawn(move || {
                    crate::os::background_priority();
                    let t0 = Instant::now();
                    while t0.elapsed().as_secs() < delay_secs {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= order.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if i % 16 == 0 && crate::os::memory_status().map(|m| m.avail < reserve).unwrap_or(true) {
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let k = order[i];
                        std::hint::black_box(crate::os::warm(&cpu.expert_bytes(k / ne, k % ne)));
                        if report {
                            WARM_DONE.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if w == 0 {
                        let got = next.load(std::sync::atomic::Ordering::Relaxed).min(order.len());
                        if report {
                            WARM_DONE.store(got, std::sync::atomic::Ordering::Relaxed);
                            warm_report_end();
                        }
                        crate::ipc::log("info", format!("ram warm-up stopped at {} of {} experts after {:.1}s", got, order.len(), t0.elapsed().as_secs_f64()));
                    }
                })
            })
            .collect();
        if wait {
            for h in handles {
                let _ = h.join();
            }
            if std::env::var("LMX_WARMLOG").is_ok() {
                eprintln!("warmed {} experts in {:.1}s", next.load(std::sync::atomic::Ordering::Relaxed).min(order.len()), t0.elapsed().as_secs_f64());
            }
            self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}