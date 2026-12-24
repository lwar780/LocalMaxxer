use crate::gguf;
use crate::kernels;
use crate::pool;
use crate::quant;
use std::sync::Mutex;

struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    unsafe fn write(&self, k: usize, v: f32) {
        *self.0.add(k) = v;
    }
}
use crate::os::MappedFile;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy)]
pub struct W {
    ptr: *const u8,
    pub ty: u32,
    pub cols: usize,
    pub rows: usize,
    row_bytes: usize,
    grp: usize,
    gstride: usize,
}

unsafe impl Send for W {}
unsafe impl Sync for W {}

impl W {
    fn phys(&self, r: usize) -> usize {
        if self.grp == 0 { r } else { (r / self.grp) * self.gstride + r % self.grp }
    }

    fn row(&self, r: usize) -> &[u8] {
        assert!(r < self.rows, "row {r} out of {}", self.rows);
        unsafe { std::slice::from_raw_parts(self.ptr.add(self.phys(r) * self.row_bytes), self.row_bytes) }
    }

    pub fn rows_slice(&self, r0: usize, n: usize) -> &[u8] {
        assert!(r0 + n <= self.rows && (self.grp == 0 || (r0 % self.grp) + n <= self.grp));
        unsafe { std::slice::from_raw_parts(self.ptr.add(self.phys(r0) * self.row_bytes), n * self.row_bytes) }
    }

    fn row_into(&self, r: usize, out: &mut [f32]) {
        quant::dequantize(self.ty, self.row(r), self.cols, out).expect("dequantize");
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.rows * self.row_bytes) }
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.row_into(r, &mut v[r * self.cols..(r + 1) * self.cols]);
        }
        v
    }
}

pub const SUPPORTED: &[&str] = &["qwen4exp", "qwen35moe", "qwen3moe", "lfm2moe", "gpt-oss", "deepseek2", "gemma4"];

pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub expert_ff: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub ssm_dim: usize,
    pub conv_k: usize,
    pub full_attn: Vec<bool>,
    pub ple_layer: Option<usize>,
    pub ple_heads: usize,
    pub ple_dim: usize,
    pub ple_mult: [u64; 3],
    pub ple_off: Vec<u64>,
    pub ple_mod: Vec<u64>,
    pub ple_eos: u32,
    pub vocab: usize,
    pub gate_silu: bool,
    pub kv_heads: Vec<usize>,
    pub shortconv: Vec<bool>,
    pub leading_dense: usize,
    pub sigmoid_gate: bool,
    pub norm_topk: bool,
    pub expert_scale: f32,
    pub swa: Vec<bool>,
    pub window: usize,
    pub rope_freqs: Vec<f64>,
    pub rope_scale: f32,
    pub oai: bool,
    pub mla: Option<(usize, usize, usize)>,
    pub gemma: bool,
    pub head_dims: Vec<usize>,
    pub rope_freqs_swa: Vec<f64>,
    pub softcap: f32,
    pub embed_scale: f32,
}

pub struct Model {
    _maps: Vec<MappedFile>,
    _owned: Vec<Vec<u8>>,
    pub cfg: Config,
    t: HashMap<String, W>,
    pub threads: usize,
    exp_bias: Vec<Option<Vec<f32>>>,
    router_bias: Vec<Option<Vec<f32>>>,
    router_scale: Vec<Option<Vec<f32>>>,
    exp_scale: Vec<Option<Vec<f32>>>,
}

fn meta_u(g: &gguf::Gguf, arch: &str, key: &str) -> Result<usize, String> {
    g.u64(&format!("{arch}.{key}")).map(|v| v as usize).ok_or(format!("metadata {arch}.{key} missing"))
}

fn meta_arr_u64(g: &gguf::Gguf, key: &str) -> Vec<u64> {
    g.get(key).and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default()
}

impl Model {
    pub fn load(path: &Path, threads: usize) -> Result<Model, String> {
        let gm = gguf::Model::open(path)?;
        if !gm.missing.is_empty() || gm.shards.iter().any(|s| !s.complete) {
            return Err("model files are not fully downloaded yet".into());
        }
        let meta = gm.meta();
        let arch = meta.str("general.architecture").ok_or("architecture missing")?.to_string();
        if !SUPPORTED.contains(&arch.as_str()) {
            return Err(format!("architecture '{arch}' is not supported yet"));
        }
        let plain = arch != "qwen4exp";
        let mut maps = Vec::new();
        let mut t = HashMap::new();
        for s in &gm.shards {
            let map = MappedFile::open(&s.path)?;
            for ti in &s.tensors {
                if !quant::supported(ti.ggml_type) {
                    return Err(format!("tensor {} uses unsupported type {}", ti.name, ti.type_name()));
                }
                let (_, blk, bsz) = gguf::type_info(ti.ggml_type).unwrap();
                let cols = ti.dims[0] as usize;
                let rows = (ti.n_elements / ti.dims[0]) as usize;
                let row_bytes = (ti.dims[0] / blk * bsz) as usize;
                let start = (s.data_offset + ti.offset) as usize;
                let ptr = unsafe { map.bytes().as_ptr().add(start) };
                t.insert(ti.name.clone(), W { ptr, ty: ti.ggml_type, cols, rows, row_bytes, grp: 0, gstride: 0 });
            }
            maps.push(map);
        }
        for name in ["per_layer_token_embd.weight", "token_embd.weight"] {
            if let Some(w) = t.get(name) {
                crate::os::random_access(&[w.bytes()]);
            }
        }
        let mut owned: Vec<Vec<u8>> = Vec::new();
        if plain {
            let n_layer = meta.get(&format!("{arch}.block_count")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            for l in 0..n_layer {
                for (parts, fused) in [(["attn_qkv", "attn_gate"], "attn_qkv_gate"), (["ssm_beta", "ssm_alpha"], "ssm_beta_alpha")] {
                    let names: Vec<String> = parts.iter().map(|p| format!("blk.{l}.{p}.weight")).collect();
                    let (Some(a), Some(b)) = (t.get(&names[0]).copied(), t.get(&names[1]).copied()) else { continue };
                    if a.ty != b.ty || a.cols != b.cols {
                        return Err(format!("layer {l}: {} and {} have different formats", names[0], names[1]));
                    }
                    let mut buf = Vec::with_capacity(a.bytes().len() + b.bytes().len());
                    buf.extend_from_slice(a.bytes());
                    buf.extend_from_slice(b.bytes());
                    let ptr = buf.as_ptr();
                    owned.push(buf);
                    t.insert(format!("blk.{l}.{fused}.weight"), W { ptr, ty: a.ty, cols: a.cols, rows: a.rows + b.rows, row_bytes: a.row_bytes, grp: 0, gstride: 0 });
                    for nm in &names {
                        t.remove(nm);
                    }
                }
            }
        }
        let a = arch.as_str();
        let n_blocks = meta_u(meta, a, "block_count")?.saturating_sub(meta_u(meta, a, "nextn_predict_layers").unwrap_or(0));
        let extra: Vec<String> = t.keys().filter(|k| k.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()).map(|n| n >= n_blocks).unwrap_or(false)).cloned().collect();
        for k in extra {
            t.remove(&k);
        }
        let eff = meta_u(meta, a, "expert_feed_forward_length").unwrap_or(0);
        for l in 0..n_blocks {
            if let Some(gu) = t.remove(&format!("blk.{l}.ffn_gate_up_exps.weight")) {
                if eff == 0 || gu.rows % (2 * eff) != 0 {
                    return Err("fused expert tensor has an unexpected shape".into());
                }
                let half = gu.rows / 2;
                t.insert(format!("blk.{l}.ffn_gate_exps.weight"), W { rows: half, grp: eff, gstride: 2 * eff, ..gu });
                t.insert(format!("blk.{l}.ffn_up_exps.weight"), W { ptr: unsafe { gu.ptr.add(eff * gu.row_bytes) }, rows: half, grp: eff, gstride: 2 * eff, ..gu });
            }
        }
        let kv_arr = meta_arr_u64(meta, &format!("{a}.attention.head_count_kv"));
        let kv_heads: Vec<usize> = if kv_arr.len() >= n_blocks { kv_arr.iter().take(n_blocks).map(|v| *v as usize).collect() } else { vec![meta_u(meta, a, "attention.head_count_kv")?; n_blocks] };
        let n_head = meta_u(meta, a, "attention.head_count")?;
        let hidden = meta_u(meta, a, "embedding_length")?;
        let head_dim = meta_u(meta, a, "attention.key_length").unwrap_or(hidden / n_head.max(1));
        let shortconv: Vec<bool> = (0..n_blocks).map(|l| t.contains_key(&format!("blk.{l}.shortconv.conv.weight"))).collect();
        let gating = meta_u(meta, a, "expert_gating_func").unwrap_or(1);
        let exp_bias: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.exp_probs_b.bias")).map(|w| w.to_vec())).collect();
        let router_bias: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.ffn_gate_inp.bias")).map(|w| w.to_vec())).collect();
        let window = meta_u(meta, a, "attention.sliding_window").unwrap_or(0);
        let pattern: Vec<bool> = meta.get(&format!("{a}.attention.sliding_window_pattern")).and_then(|v| v.as_arr()).map(|arr| arr.iter().map(|v| v.as_u64() == Some(1)).collect()).unwrap_or_default();
        let swa: Vec<bool> = (0..n_blocks).map(|l| if pattern.len() >= n_blocks { pattern[l] } else { window > 0 && a == "gpt-oss" && l % 2 == 0 }).collect();
        let head_dims: Vec<usize> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.attn_q_norm.weight")).filter(|_| a == "gemma4").map(|w| w.cols * w.rows).unwrap_or(head_dim)).collect();
        let router_scale: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.ffn_gate_inp.scale")).map(|w| w.to_vec())).collect();
        let exp_scale: Vec<Option<Vec<f32>>> = (0..n_blocks).map(|l| t.get(&format!("blk.{l}.ffn_down_exps.scale")).map(|w| w.to_vec())).collect();
        let swa_base = meta.get(&format!("{a}.rope.freq_base_swa")).and_then(|v| v.as_f64()).unwrap_or(10000.0);
        let swa_rd = meta_u(meta, a, "rope.dimension_count_swa").unwrap_or(0);
        let rope_freqs_swa: Vec<f64> = (0..swa_rd / 2).map(|i| swa_base.powf(-2.0 * i as f64 / swa_rd as f64)).collect();
        let rope_base = meta.get(&format!("{a}.rope.freq_base")).and_then(|v| v.as_f64()).unwrap_or(1e7);
        let rd = meta_u(meta, a, "rope.dimension_count").unwrap_or(head_dim);
        let mut rope_freqs: Vec<f64> = (0..rd / 2).map(|i| rope_base.powf(-2.0 * i as f64 / rd as f64)).collect();
        let mut rope_scale = 1.0f32;
        if meta.str(&format!("{a}.rope.scaling.type")) == Some("yarn") {
            let fget = |k: &str, d: f64| meta.get(&format!("{a}.rope.scaling.{k}")).and_then(|v| v.as_f64()).unwrap_or(d);
            let factor = fget("factor", 1.0);
            let orig = fget("original_context_length", 4096.0);
            let (bf, bs) = (fget("yarn_beta_fast", 32.0), fget("yarn_beta_slow", 1.0));
            if factor > 1.0 {
                let corr = |rot: f64| (rd as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * rope_base.ln());
                let low = corr(bf).max(0.0);
                let mut high = corr(bs).min(rd as f64 - 1.0);
                if (high - low).abs() < 1e-9 {
                    high += 0.001;
                }
                for (i, fr) in rope_freqs.iter_mut().enumerate() {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extrap = 1.0 - ramp;
                    *fr = *fr / factor * (1.0 - extrap) + *fr * extrap;
                }
                rope_scale = (0.1 * factor.ln() + 1.0) as f32;
            }
        }
        if let Some(ff) = t.get("rope_freqs.weight") {
            for (fr, f) in rope_freqs.iter_mut().zip(ff.to_vec()) {
                if f != 0.0 {
                    *fr /= f as f64;
                }
            }
        }
        let bf16_round = |v: f32| f32::from_bits((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) & 0xFFFF_0000);
        let recurrent: Vec<bool> = match meta.get(&format!("{a}.attention.recurrent_layers")).and_then(|v| v.as_arr()) {
            Some(arr) => arr.iter().map(|v| v.as_u64() == Some(1)).collect(),
            None if plain => (0..n_blocks).map(|l| shortconv[l] || kv_heads[l] == 0).collect(),
            None => return Err("recurrent_layers missing".into()),
        };
        let ple_layers = meta_arr_u64(meta, &format!("{a}.ple.layers"));
        let mult = meta_arr_u64(meta, &format!("{a}.ple.layer_multipliers"));
        let opt = |key: &str, d: usize| -> Result<usize, String> { if plain { Ok(meta_u(meta, a, key).unwrap_or(d)) } else { meta_u(meta, a, key) } };
        let ngram = opt("ple.ngram_size", 1)?;
        let per = opt("ple.heads_per_ngram", 0)?;
        let cfg = Config {
            n_layer: n_blocks,
            hidden,
            n_head,
            n_kv: kv_heads.iter().copied().max().unwrap_or(0),
            head_dim,
            rope_dims: opt("rope.dimension_count", head_dim)?,
            eps: meta.get(&format!("{a}.attention.layer_norm_rms_epsilon")).and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            n_expert: meta_u(meta, a, "expert_count")?,
            n_used: meta_u(meta, a, "expert_used_count")?,
            expert_ff: meta_u(meta, a, "expert_feed_forward_length")?,
            hc: opt("hyper_connection.count", 1)?,
            hc_rank: opt("hyper_connection.low_rank", 0)?,
            k_heads: opt("ssm.group_count", 0)?,
            v_heads: opt("ssm.time_step_rank", 0)?,
            ssm_dim: opt("ssm.state_size", 0)?,
            conv_k: opt("ssm.conv_kernel", 0)?,
            full_attn: recurrent.iter().map(|r| !r).collect(),
            ple_layer: ple_layers.first().map(|v| *v as usize),
            ple_heads: per * (ngram - 1),
            ple_dim: opt("embedding_length_per_layer_input", 0)?,
            ple_mult: [mult.first().copied().unwrap_or(0), mult.get(1).copied().unwrap_or(0), mult.get(2).copied().unwrap_or(0)],
            ple_off: meta_arr_u64(meta, &format!("{a}.ple.head_offsets")),
            ple_mod: meta_arr_u64(meta, &format!("{a}.ple.head_vocab_sizes")),
            ple_eos: opt("ple.eos_token_id", 0)? as u32,
            vocab: t.get("output.weight").or_else(|| t.get("token_embd.weight")).map(|w: &W| w.rows).unwrap_or(0),
            gate_silu: plain && std::env::var("LMX_GATE_SIGMOID").is_err(),
            kv_heads,
            shortconv,
            leading_dense: meta_u(meta, a, "leading_dense_block_count").unwrap_or(0),
            sigmoid_gate: gating == 2,
            norm_topk: meta.get(&format!("{a}.expert_weights_norm")).and_then(|v| v.as_u64()).map(|v| v != 0).unwrap_or(true),
            expert_scale: meta.get(&format!("{a}.expert_weights_scale")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            swa,
            window,
            rope_freqs,
            rope_scale,
            oai: a == "gpt-oss",
            mla: if t.contains_key("blk.0.attn_kv_a_mqa.weight") {
                let kvr = meta_u(meta, a, "attention.kv_lora_rank")?;
                let vd = meta_u(meta, a, "attention.value_length_mla").unwrap_or(128);
                let kl = meta_u(meta, a, "attention.key_length_mla").unwrap_or(192);
                Some((kvr, kl.saturating_sub(rd), vd))
            } else {
                None
            },
            gemma: a == "gemma4",
            head_dims,
            rope_freqs_swa,
            softcap: meta.get(&format!("{a}.final_logit_softcapping")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            embed_scale: if a == "gemma4" { bf16_round((hidden as f32).sqrt()) } else { 1.0 },
        };
        Ok(Model { _maps: maps, _owned: owned, cfg, t, threads: threads.max(1), exp_bias, router_bias, router_scale, exp_scale })
    }

    pub fn attach(&mut self, path: &Path) -> Result<usize, String> {
        let g = gguf::Gguf::open(path)?;
        let map = MappedFile::open(path)?;
        let mut added = 0;
        for ti in &g.tensors {
            if !ti.name.starts_with("blk.") || self.t.contains_key(&ti.name) {
                continue;
            }
            if !quant::supported(ti.ggml_type) {
                return Err(format!("tensor {} uses unsupported type {}", ti.name, ti.type_name()));
            }
            let (_, blk, bsz) = gguf::type_info(ti.ggml_type).unwrap();
            let cols = ti.dims[0] as usize;
            let rows = (ti.n_elements / ti.dims[0]) as usize;
            let row_bytes = (ti.dims[0] / blk * bsz) as usize;
            let start = (g.data_offset + ti.offset) as usize;
            if start + rows * row_bytes > map.bytes().len() {
                return Err(format!("tensor {} is outside the file", ti.name));
            }
            let ptr = unsafe { map.bytes().as_ptr().add(start) };
            self.t.insert(ti.name.clone(), W { ptr, ty: ti.ggml_type, cols, rows, row_bytes, grp: 0, gstride: 0 });
            added += 1;
        }
        self._maps.push(map);
        Ok(added)
    }

    fn w(&self, name: &str) -> &W {
        self.t.get(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    pub fn weights(&self) -> impl Iterator<Item = (&String, &W)> {
        self.t.iter()
    }

    pub fn release_mapped(&self, w: &W) {
        let b = w.bytes();
        let (s, e) = (b.as_ptr() as usize, b.as_ptr() as usize + b.len());
        let mapped = self._maps.iter().any(|m| {
            let mb = m.bytes();
            let ms = mb.as_ptr() as usize;
            s >= ms && e <= ms + mb.len()
        });
        if mapped {
            crate::os::release(&[b]);
        }
    }

    pub fn embed(&self, tok: u32) -> Vec<f32> {
        let mut e = vec![0f32; self.cfg.hidden];
        self.w("token_embd.weight").row_into(tok as usize, &mut e);
        if self.cfg.embed_scale != 1.0 {
            e.iter_mut().for_each(|v| *v *= self.cfg.embed_scale);
        }
        e
    }

    pub fn prefetch_embed(&self, toks: &[u32]) {
        if cfg!(windows) || toks.len() < 2 {
            return;
        }
        let w = self.w("token_embd.weight");
        let parts: Vec<&[u8]> = toks.iter().filter(|&&t| (t as usize) < w.rows).map(|&t| w.row(t as usize)).collect();
        crate::os::prefetch(&parts);
    }

    pub fn softcap(&self, logits: &mut [f32]) {
        let c = self.cfg.softcap;
        if c > 0.0 {
            logits.iter_mut().for_each(|v| *v = c * (*v / c).tanh());
        }
    }

    pub fn router_input(&self, l: usize, x: &[f32]) -> Option<Vec<f32>> {
        let sc = self.router_scale.get(l)?.as_ref()?;
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let r = 1.0 / (ms + self.cfg.eps).sqrt() / (self.cfg.hidden as f32).sqrt();
        Some(x.iter().zip(sc).map(|(v, s)| v * r * s).collect())
    }

    pub fn ple_embed_batch(&self, toks: &[u32], h1: u32, h2: u32) -> Vec<f32> {
        let c = &self.cfg;
        let eos = c.ple_eos as u64;
        let mut keys = Vec::with_capacity(toks.len());
        let (mut p1, mut p2) = (h1, h2);
        for &tok in toks {
            let t1 = p1 as u64;
            let t2 = if t1 == eos { eos } else { p2 as u64 };
            let xb = (tok as u64).wrapping_mul(c.ple_mult[0]) ^ t1.wrapping_mul(c.ple_mult[1]);
            let xt = xb ^ t2.wrapping_mul(c.ple_mult[2]);
            keys.push((xb, xt));
            p2 = p1;
            p1 = tok;
        }
        let table = self.w("per_layer_token_embd.weight");
        let dim = c.ple_dim;
        let nh = c.ple_heads;
        let per = nh * dim;
        let mut e = vec![0f32; toks.len() * per];
        let ptr = OutPtr(e.as_mut_ptr());
        let rows: Vec<usize> = (0..toks.len() * nh)
            .map(|task| {
                let (t, g) = (task / nh, task % nh);
                let xv = if g < nh / 2 { keys[t].0 } else { keys[t].1 };
                ((xv % c.ple_mod[g]) + c.ple_off[g]) as usize
            })
            .collect();
        if !cfg!(windows) {
            let parts: Vec<&[u8]> = rows.iter().map(|&r| table.row(r)).collect();
            crate::os::prefetch(&parts);
        }
        pool::get().run(toks.len() * nh, |task| {
            let (t, g) = (task / nh, task % nh);
            let mut tmp = vec![0f32; dim];
            table.row_into(rows[task], &mut tmp);
            for (i, v) in tmp.into_iter().enumerate() {
                unsafe { ptr.write(t * per + g * dim + i, v) };
            }
        });
        e
    }

    pub fn route(&self, l: usize, logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        self.route_biased(l, logits, 0.0, 0, |_| false)
    }

    pub fn route_biased(&self, l: usize, logits: &[f32], lam: f32, prot: usize, resident: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<f32>) {
        let c = &self.cfg;
        let biased: Vec<f32>;
        let logits = match self.router_bias.get(l).and_then(|b| b.as_ref()) {
            Some(rb) => {
                biased = logits.iter().zip(rb).map(|(a, b)| a + b).collect();
                &biased[..]
            }
            None => logits,
        };
        let p: Vec<f32> = if c.sigmoid_gate {
            logits.iter().map(|x| sigmoid(*x)).collect()
        } else {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            logits.iter().map(|x| (x - mx).exp()).collect()
        };
        let bias = self.exp_bias.get(l).and_then(|b| b.as_ref());
        let score: Vec<f32> = match bias {
            Some(b) => p.iter().zip(b).map(|(a, b)| a + b).collect(),
            None if c.sigmoid_gate => p.clone(),
            None => logits.to_vec(),
        };
        let mx = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mn = score.iter().cloned().fold(f32::INFINITY, f32::min);
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
        let b = lam * (mx - mn);
        let keep = prot.min(c.n_used);
        if b > 0.0 && keep < c.n_used {
            let s = |e: usize| if resident(e) { score[e] + b } else { score[e] };
            idx[keep..].sort_by(|x, y| s(*y).total_cmp(&s(*x)).then(x.cmp(y)));
        }
        idx.truncate(c.n_used);
        let sel: f32 = idx.iter().map(|&i| p[i]).sum();
        let norm = if c.norm_topk || !c.sigmoid_gate { sel.max(1e-20) } else { 1.0 };
        let es = self.exp_scale.get(l).and_then(|v| v.as_ref());
        let weights = idx.iter().map(|&i| p[i] / norm * c.expert_scale * es.map(|s| s[i]).unwrap_or(1.0)).collect();
        (idx, weights)
    }


    pub fn expert_types(&self, l: usize) -> [u32; 3] {
        [self.wl(l, "ffn_gate_exps.weight").ty, self.wl(l, "ffn_up_exps.weight").ty, self.wl(l, "ffn_down_exps.weight").ty]
    }

    pub fn expert_bytes(&self, l: usize, e: usize) -> [&[u8]; 3] {
        let ff = self.cfg.expert_ff;
        let hid = self.cfg.hidden;
        let g = self.wl(l, "ffn_gate_exps.weight");
        let u = self.wl(l, "ffn_up_exps.weight");
        let d = self.wl(l, "ffn_down_exps.weight");
        [g.rows_slice(e * ff, ff), u.rows_slice(e * ff, ff), d.rows_slice(e * hid, hid)]
    }

    pub fn experts_weighted(&self, l: usize, m: &[f32], idx: &[usize], weights: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let gate_w = self.wl(l, "ffn_gate_exps.weight");
        let up_w = self.wl(l, "ffn_up_exps.weight");
        let down_w = self.wl(l, "ffn_down_exps.weight");
        let ff = c.expert_ff;
        let hid = c.hidden;
        let ne = idx.len();
        if ne == 0 {
            return vec![0f32; hid];
        }
        let pool = pool::get();
        let qm = if kernels::needs_q8(gate_w.ty) && !kernels::k_path(gate_w.ty, hid) { Some(kernels::quantize(m)) } else { None };
        let qk = if kernels::k_path(gate_w.ty, hid) && kernels::k_path(up_w.ty, hid) { Some(kernels::quantize_k(m)) } else { None };
        let eb: Vec<Option<[Vec<f32>; 3]>> = idx.iter().map(|&e| self.bias3(l, e)).collect();
        let mut mid = vec![0f32; ne * ff];
        let chunk1 = 32usize;
        let per1 = ff.div_ceil(chunk1);
        let mid_ptr = OutPtr(mid.as_mut_ptr());
        pool.run(ne * per1, |t| {
            let k = t / per1;
            let e = idx[k];
            let start = (t % per1) * chunk1;
            let end = (start + chunk1).min(ff);
            let mut scratch = Vec::new();
            for r in start..end {
                let (g, u) = match qk.as_ref() {
                    Some(q) => (kernels::dot_k(gate_w.ty, gate_w.row(e * ff + r), q), kernels::dot_k(up_w.ty, up_w.row(e * ff + r), q)),
                    None => (kernels::dot_row(gate_w.ty, gate_w.row(e * ff + r), m, qm.as_ref(), &mut scratch), kernels::dot_row(up_w.ty, up_w.row(e * ff + r), m, qm.as_ref(), &mut scratch)),
                };
                let (g, u) = match &eb[k] {
                    Some(b) => (g + b[0][r], u + b[1][r]),
                    None => (g, u),
                };
                unsafe { mid_ptr.write(k * ff + r, self.act(g, u)) };
            }
        });
        let dk = kernels::k_path(down_w.ty, ff);
        let qmid: Vec<Option<kernels::Q8Act>> = (0..ne).map(|k| if kernels::needs_q8(down_w.ty) && !dk { Some(kernels::quantize(&mid[k * ff..(k + 1) * ff])) } else { None }).collect();
        let qmidk: Vec<Option<kernels::Q8K>> = (0..ne).map(|k| if dk { Some(kernels::quantize_k(&mid[k * ff..(k + 1) * ff])) } else { None }).collect();
        let mut outs = vec![0f32; ne * hid];
        let chunk2 = 64usize;
        let per2 = hid.div_ceil(chunk2);
        let out_ptr = OutPtr(outs.as_mut_ptr());
        pool.run(ne * per2, |t| {
            let k = t / per2;
            let e = idx[k];
            let start = (t % per2) * chunk2;
            let end = (start + chunk2).min(hid);
            let x = &mid[k * ff..(k + 1) * ff];
            let mut scratch = Vec::new();
            for r in start..end {
                let v = match qmidk[k].as_ref() {
                    Some(q) => kernels::dot_k(down_w.ty, down_w.row(e * hid + r), q),
                    None => kernels::dot_row(down_w.ty, down_w.row(e * hid + r), x, qmid[k].as_ref(), &mut scratch),
                };
                let v = v + eb[k].as_ref().map(|b| b[2][r]).unwrap_or(0.0);
                unsafe { out_ptr.write(k * hid + r, v) };
            }
        });
        let mut y = vec![0f32; hid];
        for k in 0..ne {
            let w = weights[k];
            for i in 0..hid {
                y[i] += w * outs[k * hid + i];
            }
        }
        y
    }

    pub fn experts_batch(&self, l: usize, ms: &[f32], n_tok: usize, groups: &[(usize, Vec<(usize, f32)>)]) -> Vec<f32> {
        let c = &self.cfg;
        let (ff, hid) = (c.expert_ff, c.hidden);
        let mut y = vec![0f32; n_tok * hid];
        if groups.is_empty() {
            return y;
        }
        let gate_w = self.wl(l, "ffn_gate_exps.weight");
        let up_w = self.wl(l, "ffn_up_exps.weight");
        let down_w = self.wl(l, "ffn_down_exps.weight");
        let pool = pool::get();
        let mut used = vec![false; n_tok];
        for (_, list) in groups {
            for &(t, _) in list {
                used[t] = true;
            }
        }
        let kp = kernels::k_path(gate_w.ty, hid) && kernels::k_path(up_w.ty, hid);
        let qx: Vec<Option<kernels::Q8Act>> = (0..n_tok).map(|t| if used[t] && !kp && kernels::needs_q8(gate_w.ty) { Some(kernels::quantize(&ms[t * hid..(t + 1) * hid])) } else { None }).collect();
        let qxk: Vec<Option<kernels::Q8K>> = (0..n_tok).map(|t| if used[t] && kp { Some(kernels::quantize_k(&ms[t * hid..(t + 1) * hid])) } else { None }).collect();
        let mut offs = Vec::with_capacity(groups.len());
        let mut np = 0usize;
        for (_, list) in groups {
            offs.push(np);
            np += list.len();
        }
        let eb: Vec<Option<[Vec<f32>; 3]>> = groups.iter().map(|(e, _)| self.bias3(l, *e)).collect();
        let mut mid = vec![0f32; np * ff];
        let chunk1 = 32usize;
        let per1 = ff.div_ceil(chunk1);
        let mid_ptr = OutPtr(mid.as_mut_ptr());
        pool.run(groups.len() * per1, |task| {
            let gi = task / per1;
            let (e, list) = &groups[gi];
            let start = (task % per1) * chunk1;
            let end = (start + chunk1).min(ff);
            let mut scratch = Vec::new();
            let xs: Vec<&[f32]> = list.iter().map(|&(t, _)| &ms[t * hid..(t + 1) * hid]).collect();
            let qs: Vec<Option<&kernels::Q8Act>> = list.iter().map(|&(t, _)| qx[t].as_ref()).collect();
            let qks: Vec<&kernels::Q8K> = if kp { list.iter().map(|&(t, _)| qxk[t].as_ref().unwrap()).collect() } else { Vec::new() };
            let mut gv = vec![0f32; list.len()];
            let mut uv = vec![0f32; list.len()];
            for r in start..end {
                if kp {
                    kernels::dot_k_multi(gate_w.ty, gate_w.row(e * ff + r), &qks, &mut gv);
                    kernels::dot_k_multi(up_w.ty, up_w.row(e * ff + r), &qks, &mut uv);
                } else {
                    kernels::dot_rows_multi(gate_w.ty, gate_w.row(e * ff + r), &xs, &qs, &mut gv, &mut scratch);
                    kernels::dot_rows_multi(up_w.ty, up_w.row(e * ff + r), &xs, &qs, &mut uv, &mut scratch);
                }
                let (bg, bu) = eb[gi].as_ref().map(|b| (b[0][r], b[1][r])).unwrap_or((0.0, 0.0));
                for pi in 0..list.len() {
                    unsafe { mid_ptr.write((offs[gi] + pi) * ff + r, self.act(gv[pi] + bg, uv[pi] + bu)) };
                }
            }
        });
        let dkp = kernels::k_path(down_w.ty, ff);
        let qmid: Vec<Option<kernels::Q8Act>> = (0..np).map(|p| if !dkp && kernels::needs_q8(down_w.ty) { Some(kernels::quantize(&mid[p * ff..(p + 1) * ff])) } else { None }).collect();
        let qmidk: Vec<Option<kernels::Q8K>> = (0..np).map(|p| if dkp { Some(kernels::quantize_k(&mid[p * ff..(p + 1) * ff])) } else { None }).collect();
        let chunk2 = 128usize;
        let per2 = hid.div_ceil(chunk2);
        let mut outs = vec![0f32; np * hid];
        let out_ptr = OutPtr(outs.as_mut_ptr());
        pool.run(groups.len() * per2, |task| {
            let gi = task / per2;
            let (e, list) = &groups[gi];
            let start = (task % per2) * chunk2;
            let end = (start + chunk2).min(hid);
            let mut scratch = Vec::new();
            let xs: Vec<&[f32]> = (0..list.len()).map(|pi| &mid[(offs[gi] + pi) * ff..(offs[gi] + pi + 1) * ff]).collect();
            let qs: Vec<Option<&kernels::Q8Act>> = (0..list.len()).map(|pi| qmid[offs[gi] + pi].as_ref()).collect();
            let qks: Vec<&kernels::Q8K> = if dkp { (0..list.len()).map(|pi| qmidk[offs[gi] + pi].as_ref().unwrap()).collect() } else { Vec::new() };
            let mut dv = vec![0f32; list.len()];
            for r in start..end {
                if dkp {
                    kernels::dot_k_multi(down_w.ty, down_w.row(e * hid + r), &qks, &mut dv);
                } else {
                    kernels::dot_rows_multi(down_w.ty, down_w.row(e * hid + r), &xs, &qs, &mut dv, &mut scratch);
                }
                let bd = eb[gi].as_ref().map(|b| b[2][r]).unwrap_or(0.0);
                for pi in 0..list.len() {
                    unsafe { out_ptr.write((offs[gi] + pi) * hid + r, dv[pi] + bd) };
                }
            }
        });
        for (gi, (_, list)) in groups.iter().enumerate() {
            for (pi, &(t, w)) in list.iter().enumerate() {
                let src = &outs[(offs[gi] + pi) * hid..(offs[gi] + pi + 1) * hid];
                for (d, s) in y[t * hid..(t + 1) * hid].iter_mut().zip(src) {
                    *d += w * s;
                }
            }
        }
        y
    }
    fn wl(&self, l: usize, name: &str) -> &W {
        self.w(&format!("blk.{l}.{name}"))
    }

    fn has(&self, name: &str) -> bool {
        self.t.contains_key(name)
    }

    fn mv(&self, w: &W, x: &[f32]) -> Vec<f32> {
        self.mv_rows(w, x, 0, w.rows, true)
    }

    fn mv_rows(&self, w: &W, x: &[f32], first: usize, n: usize, parallel: bool) -> Vec<f32> {
        assert_eq!(x.len(), w.cols, "input width mismatch");
        let qx = if kernels::needs_q8(w.ty) { Some(kernels::quantize(x)) } else { None };
        let mut out = vec![0f32; n];
        if !parallel || n * w.cols < 1 << 16 {
            let mut scratch = Vec::new();
            for (k, o) in out.iter_mut().enumerate() {
                *o = kernels::dot_row(w.ty, w.row(first + k), x, qx.as_ref(), &mut scratch);
            }
            return out;
        }
        let pool = pool::get();
        let tasks = (pool.size() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        let ptr = OutPtr(out.as_mut_ptr());
        let qref = qx.as_ref();
        pool.run(tasks, |t| {
            let start = t * chunk;
            let end = (start + chunk).min(n);
            let mut scratch = Vec::new();
            for k in start..end {
                let v = kernels::dot_row(w.ty, w.row(first + k), x, qref, &mut scratch);
                unsafe { ptr.write(k, v) };
            }
        });
        out
    }

    fn norm_groups(&self, x: &[f32], w: &W, group: usize) -> Vec<f32> {
        let wv = w.to_vec();
        let mut y = vec![0f32; x.len()];
        for (gi, chunk) in x.chunks(group).enumerate() {
            let ms = chunk.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let r = 1.0 / (ms + self.cfg.eps).sqrt();
            for (i, v) in chunk.iter().enumerate() {
                let idx = gi * group + i;
                y[idx] = v * r * wv[idx % wv.len()];
            }
        }
        y
    }

    fn hc_mix(&self, x: &[f32], prefix: &str, inject: bool) -> (Vec<f32>, Vec<f32>) {
        let h = self.cfg.hidden;
        let s = self.cfg.hc;
        let rank = self.cfg.hc_rank;
        let n = self.norm_groups(x, self.w(&format!("{prefix}_norm.weight")), h);
        let fused = format!("{prefix}_down_inject.weight");
        let (down_w, down_first) = if self.has(&fused) { (self.w(&fused), 0) } else { (self.w(&format!("{prefix}_down.weight")), 0) };
        let mut a = self.mv_rows(down_w, &n, down_first, rank, true);
        for v in a.iter_mut() {
            *v = silu(*v / s as f32);
        }
        let u: Vec<f32> = self.mv(self.w(&format!("{prefix}_up.weight")), &a).into_iter().map(sigmoid).collect();
        let mut mixed = vec![0f32; h];
        for st in 0..s {
            for i in 0..h {
                mixed[i] += u[st * h + i] * n[st * h + i];
            }
        }
        for v in mixed.iter_mut() {
            *v /= s as f32;
        }
        let c = if inject {
            let raw = if self.has(&fused) {
                self.mv_rows(self.w(&fused), &n, rank, s, false)
            } else {
                self.mv(self.w(&format!("{prefix}_inject.weight")), &n)
            };
            raw.into_iter().map(|v| 2.0 * sigmoid(v / s as f32)).collect()
        } else {
            Vec::new()
        };
        (mixed, c)
    }

    fn ple(&self, x: &mut [f32], s: &mut Session, tok: u32) {
        let c = &self.cfg;
        let l = c.ple_layer.unwrap();
        let eos = c.ple_eos as u64;
        let t0 = tok as u64;
        let t1 = s.h1 as u64;
        let t2 = if s.h1 as u64 == eos { eos } else { s.h2 as u64 };
        let xb = t0.wrapping_mul(c.ple_mult[0]) ^ t1.wrapping_mul(c.ple_mult[1]);
        let xt = xb ^ t2.wrapping_mul(c.ple_mult[2]);
        let table = self.w("per_layer_token_embd.weight");
        let mut e = vec![0f32; c.ple_heads * c.ple_dim];
        for g in 0..c.ple_heads {
            let xv = if g < c.ple_heads / 2 { xb } else { xt };
            let row = (xv % c.ple_mod[g]) + c.ple_off[g];
            table.row_into(row as usize, &mut e[g * c.ple_dim..(g + 1) * c.ple_dim]);
        }
        let h = c.hidden;
        let k = self.mv(self.wl(l, "ple_key.weight"), &e);
        let kn = self.norm_groups(&k, self.wl(l, "ple_norm_key.weight"), h);
        let v = self.mv(self.wl(l, "ple_value.weight"), &e);
        let qn = self.norm_groups(x, self.wl(l, "ple_norm_query.weight"), h);
        let mut gate = vec![0f32; c.hc * h];
        for st in 0..c.hc {
            let mut g = dot(&kn[st * h..(st + 1) * h], &qn[st * h..(st + 1) * h]) / (h as f32).sqrt();
            g = g.signum() * g.abs().max(1e-6).sqrt();
            let sg = sigmoid(g);
            for i in 0..h {
                gate[st * h + i] = sg * v[i];
            }
        }
        let gn = self.norm_groups(&gate, self.wl(l, "ple_norm_conv.weight"), h);
        let cw = self.wl(l, "ple_conv1d.weight").to_vec();
        let taps = cw.len() / gn.len();
        let hist = &s.ple_hist;
        let lagged = |lag: usize, ch: usize| -> f32 {
            if lag == 0 {
                gn[ch]
            } else if hist.len() >= lag {
                hist[hist.len() - lag][ch]
            } else {
                0.0
            }
        };
        let mut conv = vec![0f32; gn.len()];
        for (ch, o) in conv.iter_mut().enumerate() {
            let mut acc = 0f32;
            for j in 0..taps {
                acc += cw[ch * taps + j] * lagged(3 * (taps - 1 - j), ch);
            }
            *o = silu(acc);
        }
        s.ple_hist.push(gn);
        if s.ple_hist.len() > 3 * (taps - 1) {
            s.ple_hist.remove(0);
        }
        for i in 0..x.len() {
            x[i] += gate[i] + conv[i];
        }
    }

    fn deltanet(&self, l: usize, m: &[f32], s: &mut Session) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.ssm_dim;
        let qk = c.k_heads * d;
        let vdim = c.v_heads * d;
        let ch = 2 * qk + vdim;
        let qkvz = self.mv(self.wl(l, "attn_qkv_gate.weight"), m);
        let ba = self.mv(self.wl(l, "ssm_beta_alpha.weight"), m);
        let cw = self.wl(l, "ssm_conv1d.weight").to_vec();
        let k = c.conv_k;
        let st = s.conv[l].get_or_insert_with(|| vec![0f32; (k - 1) * ch]);
        let mut mixed = vec![0f32; ch];
        for chn in 0..ch {
            let mut acc = cw[chn * k + k - 1] * qkvz[chn];
            for j in 0..k - 1 {
                acc += cw[chn * k + j] * st[j * ch + chn];
            }
            mixed[chn] = silu(acc);
        }
        st.copy_within(ch.., 0);
        st[(k - 2) * ch..].copy_from_slice(&qkvz[..ch]);
        let mut q = mixed[..qk].to_vec();
        let mut kk = mixed[qk..2 * qk].to_vec();
        let v = &mixed[2 * qk..];
        let z = &qkvz[ch..ch + vdim];
        let qscale = 1.0 / (d as f32).sqrt();
        for hd in 0..c.k_heads {
            let qs = &mut q[hd * d..(hd + 1) * d];
            let nq = 1.0 / (qs.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            qs.iter_mut().for_each(|x| *x *= nq * qscale);
            let ks = &mut kk[hd * d..(hd + 1) * d];
            let nk = 1.0 / (ks.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            ks.iter_mut().for_each(|x| *x *= nk);
        }
        let a_neg = self.wl(l, "ssm_a").to_vec();
        let dt_name = format!("blk.{l}.ssm_dt.bias");
        let dtb = if self.has(&dt_name) { self.w(&dt_name).to_vec() } else { self.wl(l, "ssm_dt.weight").to_vec() };
        let nw = self.wl(l, "ssm_norm.weight").to_vec();
        let state = s.ssm[l].get_or_insert_with(|| vec![0f32; c.v_heads * d * d]);
        let mut out = vec![0f32; vdim];
        for n in 0..c.v_heads {
            let kh = n % c.k_heads;
            let qh = &q[kh * d..(kh + 1) * d];
            let khv = &kk[kh * d..(kh + 1) * d];
            let vh = &v[n * d..(n + 1) * d];
            let beta = sigmoid(ba[n]);
            let g = a_neg[n] * softplus(ba[c.v_heads + n] + dtb[n]);
            let decay = g.exp();
            let sm = &mut state[n * d * d..(n + 1) * d * d];
            sm.iter_mut().for_each(|x| *x *= decay);
            let mut kv = vec![0f32; d];
            for i in 0..d {
                let ki = khv[i];
                let row = &sm[i * d..(i + 1) * d];
                for j in 0..d {
                    kv[j] += row[j] * ki;
                }
            }
            let delta: Vec<f32> = (0..d).map(|j| beta * (vh[j] - kv[j])).collect();
            let mut o = vec![0f32; d];
            for i in 0..d {
                let ki = khv[i];
                let qi = qh[i];
                let row = &mut sm[i * d..(i + 1) * d];
                for j in 0..d {
                    row[j] += ki * delta[j];
                    o[j] += row[j] * qi;
                }
            }
            let ms = o.iter().map(|x| x * x).sum::<f32>() / d as f32;
            let r = 1.0 / (ms + c.eps).sqrt();
            for j in 0..d {
                let zg = z[n * d + j];
                out[n * d + j] = nw[j % nw.len()] * o[j] * r * if c.gate_silu { silu(zg) } else { sigmoid(zg) };
            }
        }
        self.mv(self.wl(l, "ssm_out.weight"), &out)
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let half = self.cfg.rope_dims / 2;
        let ms = self.cfg.rope_scale as f64;
        for i in 0..half {
            let freq = self.cfg.rope_freqs[i];
            let (sn, cs) = (pos as f64 * freq).sin_cos();
            let (sn, cs) = (sn * ms, cs * ms);
            let (x1, x2) = (x[i] as f64, x[i + half] as f64);
            x[i] = (x1 * cs - x2 * sn) as f32;
            x[i + half] = (x2 * cs + x1 * sn) as f32;
        }
    }

    fn rope_i(&self, x: &mut [f32], pos: usize) {
        let half = self.cfg.rope_dims / 2;
        let ms = self.cfg.rope_scale as f64;
        for i in 0..half {
            let (sn, cs) = (pos as f64 * self.cfg.rope_freqs[i]).sin_cos();
            let (sn, cs) = (sn * ms, cs * ms);
            let (x1, x2) = (x[2 * i] as f64, x[2 * i + 1] as f64);
            x[2 * i] = (x1 * cs - x2 * sn) as f32;
            x[2 * i + 1] = (x2 * cs + x1 * sn) as f32;
        }
    }

    fn mla(&self, l: usize, m: &[f32], s: &mut Session) -> Vec<f32> {
        let c = &self.cfg;
        let (kvr, nope, vd) = c.mla.unwrap();
        let rd = c.rope_dims;
        let nh = c.n_head;
        let qh = nope + rd;
        let pos = s.pos;
        let qa = self.mv(self.wl(l, "attn_q_a.weight"), m);
        let qa = self.norm_groups(&qa, self.wl(l, "attn_q_a_norm.weight"), qa.len());
        let mut q = self.mv(self.wl(l, "attn_q_b.weight"), &qa);
        let kva = self.mv(self.wl(l, "attn_kv_a_mqa.weight"), m);
        let mut entry = self.norm_groups(&kva[..kvr], self.wl(l, "attn_kv_a_norm.weight"), kvr);
        let mut kpe = kva[kvr..kvr + rd].to_vec();
        self.rope_i(&mut kpe, pos);
        entry.extend_from_slice(&kpe);
        let row = kvr + rd;
        s.kc[l].get_or_insert_with(Vec::new).extend_from_slice(&entry);
        let kc = s.kc[l].as_ref().unwrap();
        let t_len = kc.len() / row;
        let kb = self.wl(l, "attn_k_b.weight");
        let vb = self.wl(l, "attn_v_b.weight");
        let scale = 1.0 / (qh as f32).sqrt();
        let mut out = vec![0f32; nh * vd];
        let mut scores = vec![0f32; t_len];
        for h in 0..nh {
            let (qn, qp) = q[h * qh..(h + 1) * qh].split_at_mut(nope);
            self.rope_i(qp, pos);
            let qabs = self.mv_rows(kb, qn, h * kvr, kvr, true);
            let mut mx = f32::NEG_INFINITY;
            for t in 0..t_len {
                let kt = &kc[t * row..(t + 1) * row];
                scores[t] = (dot(&qabs, &kt[..kvr]) + dot(qp, &kt[kvr..])) * scale;
                mx = mx.max(scores[t]);
            }
            let mut sum = 0f32;
            for sc in scores.iter_mut() {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            let mut ctx = vec![0f32; kvr];
            for t in 0..t_len {
                let p = scores[t] / sum;
                for (a, b) in ctx.iter_mut().zip(&kc[t * row..t * row + kvr]) {
                    *a += p * b;
                }
            }
            let o = self.mv_rows(vb, &ctx, h * vd, vd, true);
            out[h * vd..(h + 1) * vd].copy_from_slice(&o);
        }
        self.mv(self.wl(l, "attn_output.weight"), &out)
    }

    fn bias_add(&self, l: usize, name: &str, y: &mut [f32]) {
        if let Some(b) = self.t.get(&format!("blk.{l}.{name}")) {
            for (v, bv) in y.iter_mut().zip(b.to_vec()) {
                *v += bv;
            }
        }
    }

    pub fn act(&self, g: f32, u: f32) -> f32 {
        if self.cfg.gemma {
            let x3 = g * g * g;
            return 0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044_715 * x3)).tanh()) * u;
        }
        if self.cfg.oai {
            let g = g.min(7.0);
            let u = u.clamp(-7.0, 7.0);
            g * sigmoid(1.702 * g) * (u + 1.0)
        } else {
            silu(g) * u
        }
    }

    pub fn bias3(&self, l: usize, e: usize) -> Option<[Vec<f32>; 3]> {
        Some([self.exp_bias_row(l, "ffn_gate_exps.bias", e)?, self.exp_bias_row(l, "ffn_up_exps.bias", e)?, self.exp_bias_row(l, "ffn_down_exps.bias", e)?])
    }

    fn exp_bias_row(&self, l: usize, name: &str, e: usize) -> Option<Vec<f32>> {
        self.t.get(&format!("blk.{l}.{name}")).map(|w| {
            let mut v = vec![0f32; w.cols];
            w.row_into(e, &mut v);
            v
        })
    }

    fn shortconv(&self, l: usize, m: &[f32], s: &mut Session) -> Vec<f32> {
        let h = self.cfg.hidden;
        let bcx = self.mv(self.wl(l, "shortconv.in_proj.weight"), m);
        let w = self.wl(l, "shortconv.conv.weight");
        let taps = w.cols;
        let wv = w.to_vec();
        let bx: Vec<f32> = (0..h).map(|i| bcx[i] * bcx[2 * h + i]).collect();
        let st = s.conv[l].get_or_insert_with(|| vec![0f32; (taps - 1) * h]);
        let mut y = vec![0f32; h];
        for ch in 0..h {
            let mut acc = wv[ch * taps + taps - 1] * bx[ch];
            for j in 0..taps - 1 {
                acc += wv[ch * taps + j] * st[j * h + ch];
            }
            y[ch] = bcx[h + ch] * acc;
        }
        if taps > 1 {
            st.copy_within(h.., 0);
            let last = (taps - 2) * h;
            st[last..last + h].copy_from_slice(&bx);
        }
        self.mv(self.wl(l, "shortconv.out_proj.weight"), &y)
    }

    fn rope_with(x: &mut [f32], freqs: &[f64], pos: usize) {
        let half = freqs.len();
        for i in 0..half {
            let (sn, cs) = (pos as f64 * freqs[i]).sin_cos();
            let (x1, x2) = (x[i] as f64, x[i + half] as f64);
            x[i] = (x1 * cs - x2 * sn) as f32;
            x[i + half] = (x2 * cs + x1 * sn) as f32;
        }
    }

    fn attention_gemma(&self, l: usize, m: &[f32], s: &mut Session) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, nkv, nh) = (c.head_dims[l], c.kv_heads[l].max(1), c.n_head);
        let mut q = self.mv(self.wl(l, "attn_q.weight"), m);
        let mut k = self.mv(self.wl(l, "attn_k.weight"), m);
        let mut v = if self.has(&format!("blk.{l}.attn_v.weight")) { self.mv(self.wl(l, "attn_v.weight"), m) } else { k.clone() };
        let qn = self.wl(l, "attn_q_norm.weight").to_vec();
        let kn = self.wl(l, "attn_k_norm.weight").to_vec();
        let freqs = if c.swa[l] && !c.rope_freqs_swa.is_empty() { &c.rope_freqs_swa } else { &c.rope_freqs };
        let pos = s.pos;
        for h in 0..nh {
            let qh = &mut q[h * hd..(h + 1) * hd];
            let tmp = qh.to_vec();
            rms_into(&tmp, &qn, c.eps, qh);
            Self::rope_with(qh, freqs, pos);
        }
        let ones = vec![1f32; hd];
        for h in 0..nkv {
            let kh = &mut k[h * hd..(h + 1) * hd];
            let tmp = kh.to_vec();
            rms_into(&tmp, &kn, c.eps, kh);
            Self::rope_with(kh, freqs, pos);
            let vh = &mut v[h * hd..(h + 1) * hd];
            let tmp = vh.to_vec();
            rms_into(&tmp, &ones, c.eps, vh);
        }
        s.kc[l].get_or_insert_with(Vec::new).extend_from_slice(&k);
        s.vc[l].get_or_insert_with(Vec::new).extend_from_slice(&v);
        let kc = s.kc[l].as_ref().unwrap();
        let vc = s.vc[l].as_ref().unwrap();
        let t_len = kc.len() / (nkv * hd);
        let t0 = if c.swa[l] && c.window > 0 { t_len.saturating_sub(c.window) } else { 0 };
        let group = nh / nkv;
        let mut out = vec![0f32; nh * hd];
        let mut scores = vec![0f32; t_len];
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for t in t0..t_len {
                scores[t] = dot(qh, &kc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd]);
                mx = mx.max(scores[t]);
            }
            let mut sum = 0f32;
            for sc in scores[t0..t_len].iter_mut() {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            let oh = &mut out[h * hd..(h + 1) * hd];
            for t in t0..t_len {
                let p = scores[t] / sum;
                let vt = &vc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                for d in 0..hd {
                    oh[d] += p * vt[d];
                }
            }
        }
        self.mv(self.wl(l, "attn_output.weight"), &out)
    }

    fn gemma_ffn(&self, l: usize, r: &[f32]) -> Vec<f32> {
        let h = self.cfg.hidden;
        let d = self.dense_ffn(l, &self.norm_groups(r, self.wl(l, "ffn_norm.weight"), h));
        let d = self.norm_groups(&d, self.wl(l, "post_ffw_norm_1.weight"), h);
        let xr = self.router_input(l, r).unwrap_or_else(|| r.to_vec());
        let logits = self.mv(self.wl(l, "ffn_gate_inp.weight"), &xr);
        let (idx, wts) = self.route(l, &logits);
        let me = self.norm_groups(r, self.wl(l, "pre_ffw_norm_2.weight"), h);
        let e = self.experts_weighted(l, &me, &idx, &wts);
        let e = self.norm_groups(&e, self.wl(l, "post_ffw_norm_2.weight"), h);
        let sum: Vec<f32> = d.iter().zip(&e).map(|(a, b)| a + b).collect();
        self.norm_groups(&sum, self.wl(l, "post_ffw_norm.weight"), h)
    }

    fn dense_ffn(&self, l: usize, m: &[f32]) -> Vec<f32> {
        let g = self.mv(self.wl(l, "ffn_gate.weight"), m);
        let u = self.mv(self.wl(l, "ffn_up.weight"), m);
        let mid: Vec<f32> = g.iter().zip(&u).map(|(a, b)| self.act(*a, *b)).collect();
        self.mv(self.wl(l, "ffn_down.weight"), &mid)
    }

    fn attention(&self, l: usize, m: &[f32], s: &mut Session) -> Vec<f32> {
        let c = &self.cfg;
        let hd = c.head_dim;
        let n_kv = c.kv_heads[l].max(1);
        let mut qg = self.mv(self.wl(l, "attn_q.weight"), m);
        let mut k = self.mv(self.wl(l, "attn_k.weight"), m);
        let mut v = self.mv(self.wl(l, "attn_v.weight"), m);
        self.bias_add(l, "attn_q.bias", &mut qg);
        self.bias_add(l, "attn_k.bias", &mut k);
        self.bias_add(l, "attn_v.bias", &mut v);
        let qn = self.t.get(&format!("blk.{l}.attn_q_norm.weight")).map(|w| w.to_vec());
        let kn = self.t.get(&format!("blk.{l}.attn_k_norm.weight")).map(|w| w.to_vec());
        let sinks = self.t.get(&format!("blk.{l}.attn_sinks.weight")).map(|w| w.to_vec());
        let pos = s.pos;
        let mut q = vec![0f32; c.n_head * hd];
        let mut gate = vec![0f32; c.n_head * hd];
        let gated = qg.len() == 2 * c.n_head * hd;
        let qs = if gated { 2 * hd } else { hd };
        for h in 0..c.n_head {
            let src = &qg[h * qs..(h + 1) * qs];
            let qh = &mut q[h * hd..(h + 1) * hd];
            match &qn {
                Some(w) => rms_into(&src[..hd], w, c.eps, qh),
                None => qh.copy_from_slice(&src[..hd]),
            }
            self.rope(qh, pos);
            if gated {
                gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
            } else {
                gate[h * hd..(h + 1) * hd].fill(30.0);
            }
        }
        for h in 0..n_kv {
            let kh = &mut k[h * hd..(h + 1) * hd];
            if let Some(w) = &kn {
                let tmp = kh.to_vec();
                rms_into(&tmp, w, c.eps, kh);
            }
            self.rope(kh, pos);
        }
        let kc = s.kc[l].get_or_insert_with(Vec::new);
        kc.extend_from_slice(&k);
        let vc = s.vc[l].get_or_insert_with(Vec::new);
        vc.extend_from_slice(&v);
        let kc = s.kc[l].as_ref().unwrap();
        let vc = s.vc[l].as_ref().unwrap();
        let t_len = kc.len() / (n_kv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = c.n_head / n_kv;
        let mut out = vec![0f32; c.n_head * hd];
        let mut scores = vec![0f32; t_len];
        let t0 = if c.swa[l] && c.window > 0 { t_len.saturating_sub(c.window) } else { 0 };
        for h in 0..c.n_head {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for t in t0..t_len {
                let kt = &kc[(t * n_kv + kvh) * hd..(t * n_kv + kvh + 1) * hd];
                scores[t] = dot(qh, kt) * scale;
                mx = mx.max(scores[t]);
            }
            let sink = sinks.as_ref().map(|s| s[h]);
            if let Some(sv) = sink {
                mx = mx.max(sv);
            }
            let mut sum = sink.map(|sv| (sv - mx).exp()).unwrap_or(0.0);
            for sc in scores[t0..t_len].iter_mut() {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            let oh = &mut out[h * hd..(h + 1) * hd];
            for t in t0..t_len {
                let p = scores[t] / sum;
                let vt = &vc[(t * n_kv + kvh) * hd..(t * n_kv + kvh + 1) * hd];
                for dd in 0..hd {
                    oh[dd] += p * vt[dd];
                }
            }
            for dd in 0..hd {
                oh[dd] *= sigmoid(gate[h * hd + dd]);
            }
        }
        let mut o = self.mv(self.wl(l, "attn_output.weight"), &out);
        self.bias_add(l, "attn_output.bias", &mut o);
        o
    }

    fn moe(&self, l: usize, m: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        if l < c.leading_dense || !self.has(&format!("blk.{l}.ffn_gate_inp.weight")) {
            return self.dense_ffn(l, m);
        }
        let logits = self.mv(self.wl(l, "ffn_gate_inp.weight"), m);
        let (idx, wts) = self.route(l, &logits);
        let gate_w = self.wl(l, "ffn_gate_exps.weight");
        let up_w = self.wl(l, "ffn_up_exps.weight");
        let down_w = self.wl(l, "ffn_down_exps.weight");
        let ff = c.expert_ff;
        let hid = c.hidden;
        let slots: Vec<Mutex<Vec<f32>>> = idx.iter().map(|_| Mutex::new(Vec::new())).collect();
        let eb: Vec<Option<[Vec<f32>; 3]>> = idx.iter().map(|&e| self.bias3(l, e)).collect();
        pool::get().run(idx.len(), |k| {
            let e = idx[k];
            let g = self.mv_rows(gate_w, m, e * ff, ff, false);
            let u = self.mv_rows(up_w, m, e * ff, ff, false);
            *slots[k].lock().unwrap() = (0..ff).map(|r| match &eb[k] {
                Some(b) => self.act(g[r] + b[0][r], u[r] + b[1][r]),
                None => self.act(g[r], u[r]),
            }).collect();
        });
        let mids: Vec<Vec<f32>> = slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
        let outs_slots: Vec<Mutex<Vec<f32>>> = idx.iter().map(|_| Mutex::new(Vec::new())).collect();
        pool::get().run(idx.len(), |k| {
            let mut o = self.mv_rows(down_w, &mids[k], idx[k] * hid, hid, false);
            if let Some(b) = &eb[k] {
                o.iter_mut().zip(&b[2]).for_each(|(a, b)| *a += b);
            }
            *outs_slots[k].lock().unwrap() = o;
        });
        let outs: Vec<Vec<f32>> = outs_slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
        let mut y = vec![0f32; hid];
        for (k, _) in idx.iter().enumerate() {
            let w = wts[k];
            for i in 0..hid {
                y[i] += w * outs[k][i];
            }
        }
        if !self.has(&format!("blk.{l}.ffn_gate_shexp.weight")) {
            return y;
        }
        let g = self.mv(self.wl(l, "ffn_gate_shexp.weight"), m);
        let u = self.mv(self.wl(l, "ffn_up_shexp.weight"), m);
        let hmid: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
        let sh = self.mv(self.wl(l, "ffn_down_shexp.weight"), &hmid);
        let sg = if self.has(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) { sigmoid(self.mv(self.wl(l, "ffn_gate_inp_shexp.weight"), m)[0]) } else { 1.0 };
        for i in 0..hid {
            y[i] += sg * sh[i];
        }
        y
    }

    pub fn forward(&self, s: &mut Session, tok: u32, want_logits: bool) -> Option<Vec<f32>> {
        let c = &self.cfg;
        let h = c.hidden;
        let e = self.embed(tok);
        let mut x = Vec::with_capacity(c.hc * h);
        for _ in 0..c.hc {
            x.extend_from_slice(&e);
        }
        for l in 0..c.n_layer {
            if c.gemma {
                let m = self.norm_groups(&x, self.wl(l, "attn_norm.weight"), h);
                let a = self.attention_gemma(l, &m, s);
                let a = self.norm_groups(&a, self.wl(l, "post_attention_norm.weight"), h);
                x.iter_mut().zip(&a).for_each(|(p, q)| *p += q);
                let f = self.gemma_ffn(l, &x);
                let ls = self.t.get(&format!("blk.{l}.layer_output_scale.weight")).map(|w| w.to_vec()[0]).unwrap_or(1.0);
                x.iter_mut().zip(&f).for_each(|(p, q)| *p = (*p + q) * ls);
                continue;
            }
            if c.hc <= 1 && !self.has(&format!("blk.{l}.hc_attn_norm.weight")) {
                let m = self.norm_groups(&x, self.wl(l, "attn_norm.weight"), h);
                let y = if c.shortconv[l] { self.shortconv(l, &m, s) } else if c.mla.is_some() { self.mla(l, &m, s) } else if c.full_attn[l] { self.attention(l, &m, s) } else { self.deltanet(l, &m, s) };
                x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                let fnorm = if self.has(&format!("blk.{l}.post_attention_norm.weight")) { "post_attention_norm.weight" } else { "ffn_norm.weight" };
                let m = self.norm_groups(&x, self.wl(l, fnorm), h);
                let y = self.moe(l, &m);
                x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                continue;
            }
            if Some(l) == c.ple_layer {
                self.ple(&mut x, s, tok);
            }
            let (m, cc) = self.hc_mix(&x, &format!("blk.{l}.hc_attn"), true);
            let y = if c.full_attn[l] { self.attention(l, &m, s) } else { self.deltanet(l, &m, s) };
            for st in 0..c.hc {
                for i in 0..h {
                    x[st * h + i] += cc[st] * y[i];
                }
            }
            let (m, cc) = self.hc_mix(&x, &format!("blk.{l}.hc_ffn"), true);
            let y = self.moe(l, &m);
            for st in 0..c.hc {
                for i in 0..h {
                    x[st * h + i] += cc[st] * y[i];
                }
            }
        }
        s.h2 = s.h1;
        s.h1 = tok;
        s.pos += 1;
        if !want_logits {
            return None;
        }
        let m = if self.has("output_hc_norm.weight") {
            self.hc_mix(&x, "output_hc", false).0
        } else {
            self.norm_groups(&x, self.w(if self.has("output_norm.weight") { "output_norm.weight" } else { "token_embd_norm.weight" }), h)
        };
        let mut logits = self.mv(self.w(if self.has("output.weight") { "output.weight" } else { "token_embd.weight" }), &m);
        self.softcap(&mut logits);
        Some(logits)
    }

    pub fn session(&self) -> Session {
        let n = self.cfg.n_layer;
        Session {
            pos: 0,
            h1: self.cfg.ple_eos,
            h2: self.cfg.ple_eos,
            ple_hist: Vec::new(),
            conv: (0..n).map(|_| None).collect(),
            ssm: (0..n).map(|_| None).collect(),
            kc: (0..n).map(|_| None).collect(),
            vc: (0..n).map(|_| None).collect(),
            cuda: CudaGemmState::default(),
        }
    }
}

pub struct Session {
    pub pos: usize,
    h1: u32,
    h2: u32,
    ple_hist: Vec<Vec<f32>>,
    conv: Vec<Option<Vec<f32>>>,
    ssm: Vec<Option<Vec<f32>>>,
    kc: Vec<Option<Vec<f32>>>,
    vc: Vec<Option<Vec<f32>>>,
    cuda: CudaGemmState,
}

// ---- CUDA dense prefill GEMM hook (diaglog scope `cuda_model`) ---------------------------------
//
// Eligible: a dense F32 weight with a `PrefillRoute::Cuda` plan. The GEMM is
// `Y[m x rows] = X[m x cols] * W^T`, run as `cuda::prefill_gemm(m, rows, cols, X, Wt)` with `Wt`
// the transposed weight (built per call). Any CUDA error switches this session to the CPU kernel
// for good. Quantized weights and other shapes stay on the CPU, logged at most a few times per
// session. `Model::forward` (decode) never calls this.

const CUDA_MODEL_SCOPE: &str = "cuda_model";
const CUDA_MODEL_SKIP_LOG_CAP: u32 = 3;
const GGML_TYPE_F32: u32 = 0;

/// Per-session CUDA state. `off` is sticky once a CUDA call fails.
#[derive(Default)]
pub struct CudaGemmState {
    off: bool,
    skips: u32,
}

/// Why a dense GEMM cannot go to CUDA, or `None` when it is eligible.
fn cuda_gemm_skip_reason(ty: u32, m: usize, rows: usize, cols: usize) -> Option<&'static str> {
    if ty != GGML_TYPE_F32 {
        return Some("weight is not dense f32");
    }
    if m == 0 || rows == 0 || cols == 0 {
        return Some("empty shape");
    }
    None
}

impl Model {
    fn mm_cpu(&self, w: &W, xs: &[f32], m: usize) -> Vec<f32> {
        let k = w.cols;
        let mut out = Vec::with_capacity(m * w.rows);
        for t in 0..m {
            out.extend(self.mv(w, &xs[t * k..(t + 1) * k]));
        }
        out
    }

    /// `m` token rows (`xs` is `m x w.cols`, row-major) against weight `w`, giving `m x w.rows`.
    /// CUDA only when `plan` routes to CUDA and the session has not tripped. Otherwise, or on any
    /// CUDA failure, the CPU kernel computes the same result.
    #[allow(dead_code)] // wired once a batched prefill layer calls it; see report
    pub fn dense_prefill_mm(&self, s: &mut Session, plan: &crate::runtime::PrefillPlan, w: &W, xs: &[f32], m: usize) -> Vec<f32> {
        use crate::json::Json;
        if plan.route != crate::runtime::PrefillRoute::Cuda || s.cuda.off {
            return self.mm_cpu(w, xs, m);
        }
        let (rows, cols) = (w.rows, w.cols);
        if let Some(reason) = cuda_gemm_skip_reason(w.ty, m, rows, cols) {
            if s.cuda.skips < CUDA_MODEL_SKIP_LOG_CAP {
                s.cuda.skips += 1;
                crate::diaglog::log(
                    "info",
                    CUDA_MODEL_SCOPE,
                    format!("skip {m}x{rows}x{cols}: {reason}, cpu"),
                    Json::obj().set("m", m).set("rows", rows).set("cols", cols).set("ty", w.ty as usize),
                );
            }
            return self.mm_cpu(w, xs, m);
        }
        // Wt[k x n] with k = cols, n = rows: Wt[c * rows + r] = W[r][c].
        let mut wt = vec![0f32; rows * cols];
        for r in 0..rows {
            for (c, v) in w.row(r).chunks_exact(4).enumerate() {
                wt[c * rows + r] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            }
        }
        let mut c = vec![0f32; m * rows];
        match crate::cuda::prefill_gemm(m, rows, cols, 1.0, &xs[..m * cols], &wt, 0.0, &mut c) {
            Ok(()) => c,
            Err(e) => {
                s.cuda.off = true;
                crate::diaglog::log(
                    "error",
                    CUDA_MODEL_SCOPE,
                    format!("gemm {m}x{rows}x{cols} failed, session on cpu: {e}"),
                    Json::obj().set("m", m).set("rows", rows).set("cols", cols).set("error", e.to_string()),
                );
                self.mm_cpu(w, xs, m)
            }
        }
    }
}

#[cfg(test)]
mod cuda_gemm_tests {
    use super::*;

    #[test]
    fn shape_match_accepts_dense_f32_only() {
        assert_eq!(cuda_gemm_skip_reason(GGML_TYPE_F32, 4, 8, 16), None);
        assert!(cuda_gemm_skip_reason(12, 4, 8, 16).is_some());
        assert!(cuda_gemm_skip_reason(GGML_TYPE_F32, 0, 8, 16).is_some());
        assert!(cuda_gemm_skip_reason(GGML_TYPE_F32, 4, 0, 16).is_some());
    }
}

fn rms_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * r * w[i % w.len()];
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let chunks = a.len() / 8;
    for k in 0..chunks {
        for j in 0..8 {
            acc[j] += a[k * 8 + j] * b[k * 8 + j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

pub fn sample(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    draw(&sample_dist(logits, temp, top_k, top_p), rng)
}

pub fn sample_dist(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f32)> {
    if temp <= 0.0 {
        return vec![(argmax(logits), 1.0)];
    }
    let k = top_k.clamp(1, logits.len());
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |a, b| logits[*b].total_cmp(&logits[*a]));
        idx.truncate(k);
    }
    idx.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let mx = logits[idx[0]];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - mx) / temp).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    let mut cum = 0f32;
    let mut keep = probs.len();
    for (k, p) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            keep = k + 1;
            break;
        }
    }
    let total: f32 = probs[..keep].iter().sum();
    (0..keep).map(|k| (idx[k] as u32, probs[k] / total)).collect()
}

pub fn uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng >> 11) as f32 / (1u64 << 53) as f32
}

pub fn draw(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let r = uniform(rng);
    let mut acc = 0f32;
    for &(t, p) in dist {
        acc += p;
        if r <= acc {
            return t;
        }
    }
    dist.last().map(|d| d.0).unwrap_or(0)
}
