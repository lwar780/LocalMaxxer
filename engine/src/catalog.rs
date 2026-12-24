use crate::json::{self, Json};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub arch: &'static str,
    pub name: &'static str,
    pub short: &'static str,
    pub maker: &'static str,
    pub released: &'static str,
    pub context: &'static str,
    pub blurb: &'static str,
    pub aa_index: Option<f64>,
    pub smarts: u8,
    pub expert_params: f64,
    pub expert_count: u32,
    pub routed_params_per_token: f64,
    pub body_params: f64,
    pub embed_params: f64,
    pub side_table_gb: f64,
    pub kv_gb_32k: f64,
    pub native_expert_bpw: Option<f64>,
    pub has_mtp: bool,
    pub phase: &'static str,
    pub layers: u32,
    pub variants: &'static [Variant],
    pub kv_kb_per_token: f64,
    pub max_context: u32,
}

#[derive(Clone, Copy)]
pub struct Variant {
    pub id: &'static str,
    pub label: &'static str,
    pub note: &'static str,
    pub expert_bpw: f64,
    pub body_bpw: f64,
    pub download_gb: f64,
    pub dir: &'static str,
    pub quality: u8,
    /// Companion shard tag (e.g. "ngram"): the variant's dir holds a main shard set plus one
    /// companion GGUF carrying this tag in its filename. None = plain single set.
    pub companion: Option<&'static str>,
}

pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "qwen4-35b-a3b",
        arch: "qwen4exp",
        name: "Qwen4 35B-A3B",
        short: "Qwen 4",
        maker: "Qwen (Alibaba)",
        released: "2026-12-04",
        context: "1M tokens",
        blurb: "Newest Qwen. Best open model under 150B on the AA index. Text, code and agents.",
        aa_index: Some(25.0),
        smarts: 4,
        expert_params: 32.2e9,
        expert_count: 40 * 256,
        routed_params_per_token: 1.008e9,
        body_params: 1.95e9,
        embed_params: 0.51e9,
        side_table_gb: 11.0,
        kv_gb_32k: 0.45,
        native_expert_bpw: None,
        has_mtp: true,
        phase: "Phase 4",
        layers: 40,
        kv_kb_per_token: 11.5,
        max_context: 1 << 20,
        variants: &[
            Variant { id: "q4_k_m", label: "Standard 4-bit", note: "Q4_K_M from ggml-org", expert_bpw: 4.5, body_bpw: 8.7, download_gb: 32.9, dir: "ggml-org-Q4_K_M", quality: 3, companion: None },
            Variant { id: "ud_iq2_xxs", label: "Compact 2-bit", note: "UD-IQ2_XXS from Unsloth, made for 16 GB RAM", expert_bpw: 2.31, body_bpw: 8.5, download_gb: 23.4, dir: "unsloth-UD-IQ2_XXS", quality: 1, companion: None },
            Variant { id: "ud_q5_k_m", label: "High 5-bit", note: "UD-Q5_K_M from Unsloth, made for 32 GB RAM", expert_bpw: 5.6, body_bpw: 8.5, download_gb: 42.4, dir: "unsloth-UD-Q5_K_M", quality: 4, companion: None },
            Variant { id: "ud_iq3_xxs_ngram", label: "3-bit + n-gram", note: "UD-IQ3_XXS main shard plus Q8_0 n-gram companion, one variant", expert_bpw: 3.06, body_bpw: 8.5, download_gb: 0.0, dir: "unsloth-UD-IQ3_XXS", quality: 2, companion: Some("ngram") },
            Variant { id: "q8_0", label: "Near-lossless 8-bit", note: "Q8_0 from ggml-org, made for 64 GB RAM", expert_bpw: 8.5, body_bpw: 8.5, download_gb: 49.0, dir: "ggml-org-Q8_0", quality: 5, companion: None },
        ],
    },
    ModelSpec {
        id: "lfm2.5-8b-a1b",
        arch: "lfm2moe",
        name: "LFM2.5 8B-A1B",
        short: "LFM2.5",
        maker: "Liquid AI",
        released: "2026",
        context: "128K tokens",
        blurb: "Tiny and very fast. Fits small PCs, best for quick everyday tasks.",
        aa_index: None,
        smarts: 1,
        expert_params: 7.75e9,
        expert_count: 22 * 32,
        routed_params_per_token: 0.97e9,
        body_params: 0.5e9,
        embed_params: 0.26e9,
        side_table_gb: 0.0,
        kv_gb_32k: 0.4,
        native_expert_bpw: None,
        has_mtp: false,
        phase: "v1.x",
        layers: 24,
        kv_kb_per_token: 12.0,
        max_context: 128000,
        variants: &[],
    },
];

#[derive(Clone, Copy)]
pub struct Pack {
    pub id: &'static str,
    pub label: &'static str,
    pub hot_bpw: f64,
    pub cold_bpw: f64,
    pub body_bpw: f64,
    pub rank: u8,
    pub note: &'static str,
}

pub const PACKS: &[Pack] = &[
    Pack { id: "max", label: "Max", hot_bpw: 6.0, cold_bpw: 6.0, body_bpw: 6.5, rank: 4, note: "Near full precision" },
    Pack { id: "quality", label: "Quality", hot_bpw: 4.5, cold_bpw: 4.5, body_bpw: 5.5, rank: 3, note: "Standard 4-bit quality" },
    Pack { id: "balanced", label: "Balanced", hot_bpw: 4.5, cold_bpw: 3.5, body_bpw: 5.0, rank: 2, note: "Hot experts 4.5-bit, rare ones 3.5-bit" },
    Pack { id: "lite", label: "Lite", hot_bpw: 4.5, cold_bpw: 2.75, body_bpw: 5.0, rank: 1, note: "Built for 16GB RAM: rare experts squeezed hardest" },
    Pack { id: "tiny", label: "Tiny", hot_bpw: 3.0, cold_bpw: 2.25, body_bpw: 4.5, rank: 0, note: "Last resort for very small PCs; noticeable quality loss" },
];

pub const NATIVE_PACK: Pack = Pack { id: "native", label: "Native 4-bit", hot_bpw: 4.25, cold_bpw: 4.25, body_bpw: 5.5, rank: 3, note: "Official MXFP4 release" };

// ---------- external catalog ----------

static ACTIVE: OnceLock<Vec<ModelSpec>> = OnceLock::new();

/// Active catalog: built-in `MODELS`, plus external entries installed by `init`.
/// Read this instead of `MODELS` so external catalogs take effect.
pub fn models() -> &'static [ModelSpec] {
    ACTIVE.get_or_init(|| MODELS.to_vec()).as_slice()
}

/// Load an external JSON catalog and make it the active catalog.
/// Must run before the first `models()` call; a second call returns an error.
/// An entry whose `id` matches a built-in model overrides only the fields it sets
/// (variants, if given, replace the whole list). Other entries are added.
/// Returns the number of external entries read.
pub fn init(path: &Path) -> Result<usize, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read: {e}"))?;
    let ext = parse_external(&text)?;
    let n = ext.len();
    let mut all = MODELS.to_vec();
    for m in ext {
        match all.iter_mut().find(|b| b.id == m.id) {
            Some(slot) => *slot = m,
            None => all.push(m),
        }
    }
    ACTIVE.set(all).map_err(|_| "catalog already initialised".to_string())?;
    Ok(n)
}

/// Parse a catalog document: a JSON array of models, or an object with a `models` array.
pub fn parse_external(text: &str) -> Result<Vec<ModelSpec>, String> {
    let root = json::parse(text)?;
    let list = root
        .as_arr()
        .or_else(|| root.get("models").and_then(|m| m.as_arr()))
        .ok_or("expected a JSON array or an object with a \"models\" array")?;
    list.iter()
        .enumerate()
        .map(|(i, j)| {
            let id = j.str_of("id").filter(|s| !s.is_empty()).ok_or_else(|| format!("entry {i} has no \"id\""))?;
            let base = MODELS.iter().find(|b| b.id == id).copied();
            parse_model(j, id, base).map_err(|e| format!("model {id:?}: {e}"))
        })
        .collect()
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_owned().into_boxed_str())
}

fn parse_model(j: &Json, id: &str, base: Option<ModelSpec>) -> Result<ModelSpec, String> {
    let mut m = base.unwrap_or(ModelSpec {
        id: leak(id),
        arch: "",
        name: leak(id),
        short: leak(id),
        maker: "",
        released: "",
        context: "",
        blurb: "",
        aa_index: None,
        smarts: 0,
        expert_params: 0.0,
        expert_count: 0,
        routed_params_per_token: 0.0,
        body_params: 0.0,
        embed_params: 0.0,
        side_table_gb: 0.0,
        kv_gb_32k: 0.0,
        native_expert_bpw: None,
        has_mtp: false,
        phase: "",
        layers: 0,
        variants: &[],
        kv_kb_per_token: 0.0,
        max_context: 0,
    });
    macro_rules! text {
        ($($f:ident),*) => { $( if let Some(v) = j.str_of(stringify!($f)) { m.$f = leak(v); } )* };
    }
    macro_rules! num {
        ($($f:ident),*) => { $( if let Some(v) = j.num_of(stringify!($f)) { m.$f = v as _; } )* };
    }
    text!(arch, name, short, maker, released, context, blurb, phase);
    num!(smarts, expert_params, expert_count, routed_params_per_token, body_params, embed_params, side_table_gb, kv_gb_32k, layers, kv_kb_per_token, max_context);
    if let Some(v) = j.get("aa_index") {
        m.aa_index = v.as_f64();
    }
    if let Some(v) = j.get("native_expert_bpw") {
        m.native_expert_bpw = v.as_f64();
    }
    if let Some(v) = j.bool_of("has_mtp") {
        m.has_mtp = v;
    }
    if let Some(arr) = j.get("variants").and_then(|v| v.as_arr()) {
        let vs = arr.iter().map(parse_variant).collect::<Result<Vec<_>, _>>()?;
        m.variants = Box::leak(vs.into_boxed_slice());
    }
    if m.variants.is_empty() {
        return Err("no variants (each needs \"id\" and \"dir\")".into());
    }
    Ok(m)
}

fn parse_variant(j: &Json) -> Result<Variant, String> {
    let id = j.str_of("id").filter(|s| !s.is_empty()).ok_or("variant needs \"id\"")?;
    let dir = j.str_of("dir").filter(|s| !s.is_empty()).ok_or("variant needs \"dir\"")?;
    Ok(Variant {
        id: leak(id),
        label: leak(j.str_of("label").unwrap_or(id)),
        note: leak(j.str_of("note").unwrap_or("")),
        expert_bpw: j.num_of("expert_bpw").unwrap_or(0.0),
        body_bpw: j.num_of("body_bpw").unwrap_or(0.0),
        download_gb: j.num_of("download_gb").unwrap_or(0.0),
        dir: leak(dir),
        quality: j.num_of("quality").unwrap_or(0.0).clamp(0.0, 255.0) as u8,
        companion: j.str_of("companion").filter(|s| !s.is_empty()).map(leak),
    })
}

#[cfg(test)]
mod pair_catalog_tests {
    use super::*;

    #[test]
    fn external_catalog_pair_variant_carries_companion() {
        let text = r#"[{"id":"qwen4-35b-a3b","variants":[{"id":"pair3","dir":"unsloth-UD-IQ3_XXS","companion":"ngram"},{"id":"plain","dir":"x"}]}]"#;
        let models = parse_external(text).unwrap();
        let v = models[0].variants;
        assert_eq!(v[0].companion, Some("ngram"));
        assert_eq!(v[1].companion, None);
    }

    #[test]
    fn builtin_iq3_pair_entry_present() {
        let m = MODELS.iter().find(|m| m.id == "qwen4-35b-a3b").unwrap();
        let v = m.variants.iter().find(|v| v.id == "ud_iq3_xxs_ngram").unwrap();
        assert_eq!((v.dir, v.companion), ("unsloth-UD-IQ3_XXS", Some("ngram")));
    }
}
