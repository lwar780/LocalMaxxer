//! First-class local model catalog.
//!
//! - Canonical `LocalVariant` / `LocalCatalog` types, parsed from JSON with `crate::json`.
//! - `discover_local` scans `<models>/<model>/` for catalog files and per-variant manifests.
//! - `verify_manifest` checks shard presence, sizes, GGUF headers, split-set completeness and optional SHA-256, with human-readable reasons.
//! - `explain_missing` renders the exact checked paths and the failing condition.
//! - `parse_explicit_gguf_arg` reads `--gguf` / `--model-path` overrides.
//!
//! std + `crate::json` only. SHA-256 is computed in-tree (no hash dep). Split sets are matched by llama.cpp naming (`<stem>-NNNNN-of-NNNNN.gguf`).
//! Not yet wired into main.rs / runtime.rs.
#![allow(dead_code)]

use crate::json::{self, Json};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Per-variant manifest written by the downloader: `<models>/<model>/<dir>/manifest.json`.
pub const MANIFEST_FILE: &str = "manifest.json";
/// Catalog files accepted at model level (`<models>/<model>/`) or variant level (`<.../<dir>/`).
pub const CATALOG_FILES: [&str; 2] = ["catalog.json", "models.json"];

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSIONS: std::ops::RangeInclusive<u32> = 2..=3;

/// Compatibility flags for a variant. Defaults: runnable GGUF, not auxiliary, no RAM floor.
#[derive(Clone, Debug, PartialEq)]
pub struct Compat {
    pub gguf: bool,
    pub auxiliary: bool,
    pub min_ram_gb: Option<f64>,
}

impl Default for Compat {
    fn default() -> Self {
        Compat {
            gguf: true,
            auxiliary: false,
            min_ram_gb: None,
        }
    }
}

/// One downloadable/local quantisation of a model.
/// `files`, `expected_sizes` and `sha256` are parallel arrays of equal length.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalVariant {
    pub id: String,
    pub model_id: String,
    pub quant_label: String,
    /// Directory name relative to `<models>/<model_id>/`.
    pub dir: String,
    pub files: Vec<String>,
    pub expected_sizes: Vec<u64>,
    pub sha256: Vec<Option<String>>,
    pub compat: Compat,
}

/// A model family and its variants.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalCatalog {
    pub model_id: String,
    pub variants: Vec<LocalVariant>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FileStatus {
    Ok,
    Missing,
    SizeMismatch { expected: u64, actual: u64 },
    BadGguf(String),
    /// Full-file SHA-256 differs from the manifest digest (both lowercase hex).
    DigestMismatch { expected: String, actual: String },
    Unreadable(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct FileCheck {
    pub name: String,
    pub path: PathBuf,
    pub status: FileStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ManifestReport {
    pub dir: PathBuf,
    pub files: Vec<FileCheck>,
    /// One human-readable line per failing condition. Empty means verified.
    pub problems: Vec<String>,
    /// Sum of manifest sizes over all listed files.
    pub expected_bytes: u64,
    /// Sum of on-disk sizes over listed files that exist.
    pub actual_bytes: u64,
}

impl ManifestReport {
    pub fn ok(&self) -> bool {
        self.problems.is_empty()
    }
}

// ---------- validation helpers ----------

fn safe_component(s: &str) -> bool {
    !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', '\0'])
}

fn u64_of(j: &Json) -> Option<u64> {
    let n = j.as_f64()?;
    (n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n <= 9_007_199_254_740_992.0)
        .then_some(n as u64)
}

fn parse_sha(s: &str) -> Result<String, String> {
    if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(s.to_ascii_lowercase())
    } else {
        Err(format!("sha256 must be 64 hex characters, got {s:?}"))
    }
}

fn name_of(p: &Path) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string()
}

fn read_json(path: &Path) -> Result<Json, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    json::parse(text.trim_start_matches('\u{feff}'))
        .map_err(|e| format!("{} is not valid JSON: {e}", path.display()))
}

fn sorted_subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect(),
        Err(_) => Vec::new(),
    };
    out.sort();
    out
}

// ---------- JSON parsing ----------

impl LocalVariant {
    /// Parse one variant object: `{id, model_id?, quant_label?, dir?, files, expected_sizes, sha256?, compat?}`.
    /// `quant_label` defaults to `id`, `dir` defaults to `id`, `model_id` defaults to `default_model_id`.
    pub fn from_json(j: &Json, default_model_id: &str) -> Result<Self, String> {
        let id = j
            .str_of("id")
            .ok_or("variant is missing \"id\"")?
            .to_string();
        if !safe_component(&id) {
            return Err(format!("variant id {id:?} must be a plain name"));
        }
        let model_id = j
            .str_of("model_id")
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model_id)
            .to_string();
        if !safe_component(&model_id) {
            return Err(format!(
                "variant {id}: model_id {model_id:?} must be a plain name"
            ));
        }
        let quant_label = j.str_of("quant_label").unwrap_or(&id).to_string();
        let dir = j.str_of("dir").unwrap_or(&id).to_string();
        if !safe_component(&dir) {
            return Err(format!("variant {id}: dir {dir:?} must be a plain name"));
        }
        let files: Vec<String> = match j.get("files").and_then(Json::as_arr) {
            Some(a) if !a.is_empty() => a
                .iter()
                .map(|f| {
                    f.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| format!("variant {id}: file names must be strings"))
                })
                .collect::<Result<_, _>>()?,
            _ => return Err(format!("variant {id}: \"files\" must be a non-empty array")),
        };
        if let Some(bad) = files.iter().find(|f| !safe_component(f)) {
            return Err(format!(
                "variant {id}: file {bad:?} must be a plain file name"
            ));
        }
        let expected_sizes: Vec<u64> = match j.get("expected_sizes").and_then(Json::as_arr) {
            Some(a) => a
                .iter()
                .map(|s| {
                    u64_of(s).ok_or_else(|| {
                        format!("variant {id}: expected_sizes must be non-negative integers")
                    })
                })
                .collect::<Result<_, _>>()?,
            None => return Err(format!("variant {id}: \"expected_sizes\" is required")),
        };
        if expected_sizes.len() != files.len() {
            return Err(format!(
                "variant {id}: expected_sizes has {} entries for {} files",
                expected_sizes.len(),
                files.len()
            ));
        }
        let sha256: Vec<Option<String>> = match j.get("sha256") {
            None | Some(Json::Null) => vec![None; files.len()],
            Some(Json::Arr(a)) if a.len() == files.len() => a
                .iter()
                .map(|h| match h {
                    Json::Null => Ok(None),
                    Json::Str(s) => parse_sha(s).map(Some),
                    _ => Err(format!(
                        "variant {id}: sha256 entries must be strings or null"
                    )),
                })
                .collect::<Result<_, _>>()?,
            Some(_) => {
                return Err(format!(
                    "variant {id}: sha256 must be an array matching files"
                ))
            }
        };
        let compat = match j.get("compat") {
            Some(c) if matches!(c, Json::Obj(_)) => Compat {
                gguf: c.bool_of("gguf").unwrap_or(true),
                auxiliary: c.bool_of("auxiliary").unwrap_or(false),
                min_ram_gb: c.num_of("min_ram_gb"),
            },
            _ => Compat::default(),
        };
        Ok(LocalVariant {
            id,
            model_id,
            quant_label,
            dir,
            files,
            expected_sizes,
            sha256,
            compat,
        })
    }
}

impl LocalCatalog {
    /// Parse a model-level catalog: `{model_id?, variants:[...]}` or a bare array of variants.
    pub fn parse(text: &str, default_model_id: &str) -> Result<Self, String> {
        let j = json::parse(text.trim_start_matches('\u{feff}'))?;
        let (model_id, items): (String, &[Json]) = match &j {
            Json::Arr(a) => (default_model_id.to_string(), a.as_slice()),
            Json::Obj(_) => {
                let mid = j
                    .str_of("model_id")
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_model_id)
                    .to_string();
                let arr = j
                    .get("variants")
                    .and_then(Json::as_arr)
                    .ok_or("catalog is missing a \"variants\" array")?;
                (mid, arr)
            }
            _ => return Err("catalog must be an object or array".to_string()),
        };
        if !safe_component(&model_id) {
            return Err(format!("model_id {model_id:?} must be a plain name"));
        }
        let variants = items
            .iter()
            .map(|v| LocalVariant::from_json(v, &model_id))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(LocalCatalog { model_id, variants })
    }
}

/// Variant from a downloader `manifest.json`: `{files:[{file, bytes, sha256?}]}`.
fn variant_from_manifest(text: &str, model_id: &str, id: &str) -> Result<LocalVariant, String> {
    let j = json::parse(text.trim_start_matches('\u{feff}'))?;
    let entries = j
        .get("files")
        .and_then(Json::as_arr)
        .ok_or("manifest.json: \"files\" must be an array")?;
    let mut files = Vec::with_capacity(entries.len());
    let mut expected_sizes = Vec::with_capacity(entries.len());
    let mut sha256 = Vec::with_capacity(entries.len());
    for e in entries {
        let name = e
            .str_of("file")
            .ok_or("manifest.json: entry is missing \"file\"")?;
        if !safe_component(name) {
            return Err(format!(
                "manifest.json: file {name:?} must be a plain file name"
            ));
        }
        let bytes = e
            .get("bytes")
            .and_then(u64_of)
            .ok_or_else(|| format!("manifest.json: {name} is missing \"bytes\""))?;
        let sha = match e.str_of("sha256") {
            Some(s) => Some(parse_sha(s)?),
            None => None,
        };
        files.push(name.to_string());
        expected_sizes.push(bytes);
        sha256.push(sha);
    }
    if files.is_empty() {
        return Err("manifest.json: no files listed".to_string());
    }
    Ok(LocalVariant {
        id: id.to_string(),
        model_id: model_id.to_string(),
        quant_label: id.to_string(),
        dir: id.to_string(),
        files,
        expected_sizes,
        sha256,
        compat: Compat::default(),
    })
}

/// Load the variant that lives in `<models>/<model>/<dir>/`: a variant-level catalog file
/// (single variant object) wins over the downloader's `manifest.json`.
fn load_variant_dir(dir: &Path, model_id: &str) -> Result<LocalVariant, String> {
    let id = name_of(dir);
    for name in CATALOG_FILES {
        let p = dir.join(name);
        if p.is_file() {
            let j = read_json(&p)?;
            return LocalVariant::from_json(&j, model_id);
        }
    }
    let m = dir.join(MANIFEST_FILE);
    if m.is_file() {
        let text =
            fs::read_to_string(&m).map_err(|e| format!("cannot read {}: {e}", m.display()))?;
        return variant_from_manifest(&text, model_id, &id);
    }
    Err(format!(
        "no {MANIFEST_FILE} or catalog file in {}",
        dir.display()
    ))
}

/// Model-level catalog in `<models>/<model>/`, if any parses.
fn read_model_catalog(model_dir: &Path, model_id: &str) -> Option<LocalCatalog> {
    for name in CATALOG_FILES {
        let p = model_dir.join(name);
        if p.is_file() {
            let text = fs::read_to_string(&p).ok()?;
            return LocalCatalog::parse(&text, model_id).ok();
        }
    }
    None
}

// ---------- discovery ----------

/// Scan `<models_dir>/<model>/` for model-level catalogs and per-variant manifests.
/// Catalog entries win over same-`dir` manifests. Bad entries are skipped. Output is sorted by path.
pub fn discover_local(models_dir: &Path) -> Vec<LocalVariant> {
    let mut out = Vec::new();
    for model_dir in sorted_subdirs(models_dir) {
        let model_id = name_of(&model_dir);
        if !safe_component(&model_id) {
            continue;
        }
        let mut claimed: Vec<String> = Vec::new();
        if let Some(cat) = read_model_catalog(&model_dir, &model_id) {
            for v in cat.variants {
                claimed.push(v.dir.clone());
                out.push(v);
            }
        }
        for vdir in sorted_subdirs(&model_dir) {
            let dname = name_of(&vdir);
            if !safe_component(&dname) || claimed.contains(&dname) {
                continue;
            }
            if let Ok(v) = load_variant_dir(&vdir, &model_id) {
                out.push(v);
            }
        }
    }
    out
}

// ---------- verification ----------

/// Read the first 8 bytes and check the GGUF magic and version (2 or 3). Returns the version.
pub fn check_gguf_header(path: &Path) -> Result<u32, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("cannot open: {e}"))?;
    let mut head = Vec::with_capacity(8);
    (&mut f)
        .take(8)
        .read_to_end(&mut head)
        .map_err(|e| format!("cannot read header: {e}"))?;
    if head.len() < 8 {
        return Err(format!(
            "file is {} bytes, shorter than the 8-byte GGUF header (magic + version)",
            head.len()
        ));
    }
    if &head[0..4] != GGUF_MAGIC {
        let shown: String = head[0..4]
            .iter()
            .map(|&b| if b.is_ascii_graphic() { b as char } else { '.' })
            .collect();
        return Err(format!(
            "bad magic at offset 0: bytes are {:02x?} (\"{shown}\"), expected 47 47 55 46 (\"GGUF\"); not a GGUF file, or an HTML/error page saved as .gguf",
            &head[0..4]
        ));
    }
    let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if !GGUF_VERSIONS.contains(&version) {
        return Err(format!(
            "unsupported GGUF version {version} at offset 4: accepted versions are 2..=3"
        ));
    }
    Ok(version)
}

fn is_gguf_name(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".gguf")
}

fn check_file(dir: &Path, name: &str, expected: u64, sha: Option<&str>) -> FileCheck {
    let path = dir.join(name);
    let status = match fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => FileStatus::Missing,
        Err(e) => FileStatus::Unreadable(e.to_string()),
        Ok(md) if !md.is_file() => FileStatus::Unreadable("not a regular file".to_string()),
        Ok(md) if md.len() != expected => FileStatus::SizeMismatch {
            expected,
            actual: md.len(),
        },
        Ok(_) => {
            let header = if is_gguf_name(name) { check_gguf_header(&path).err() } else { None };
            match (header, sha) {
                (Some(why), _) => FileStatus::BadGguf(why),
                (None, None) => FileStatus::Ok,
                (None, Some(want)) => match sha256_file(&path) {
                    Ok(got) if got == want => FileStatus::Ok,
                    Ok(got) => FileStatus::DigestMismatch {
                        expected: want.to_string(),
                        actual: got,
                    },
                    Err(e) => FileStatus::Unreadable(e.to_string()),
                },
            }
        }
    };
    FileCheck {
        name: name.to_string(),
        path,
        status,
    }
}

fn reason(c: &FileCheck, expected: u64) -> String {
    let at = c.path.display();
    match &c.status {
        FileStatus::Ok => String::new(),
        FileStatus::Missing => format!("{} is missing: expected {at} ({expected} bytes)", c.name),
        FileStatus::SizeMismatch { expected, actual } if actual < expected => {
            format!("{} is truncated (download incomplete): {at} is {actual} bytes, expected {expected}", c.name)
        }
        FileStatus::SizeMismatch { expected, actual } => {
            format!(
                "{} has the wrong size: {at} is {actual} bytes, expected {expected}",
                c.name
            )
        }
        FileStatus::BadGguf(why) => format!("{} is not a valid GGUF file at {at}: {why}", c.name),
        FileStatus::Unreadable(why) => format!("{} cannot be read at {at}: {why}", c.name),
        FileStatus::DigestMismatch { expected, actual } => {
            format!("{} failed its SHA-256 check at {at}: expected {expected}, got {actual}", c.name)
        }
    }
}

fn verify_variant(dir: &Path, v: &LocalVariant) -> ManifestReport {
    let mut files = Vec::with_capacity(v.files.len());
    let mut problems = Vec::new();
    let mut expected_bytes: u64 = 0;
    let mut actual_bytes: u64 = 0;
    for (i, name) in v.files.iter().enumerate() {
        let expected = v.expected_sizes.get(i).copied().unwrap_or(0);
        let sha = v.sha256.get(i).and_then(|s| s.as_deref());
        let c = check_file(dir, name, expected, sha);
        expected_bytes = expected_bytes.saturating_add(expected);
        if let Ok(md) = fs::metadata(&c.path) {
            actual_bytes = actual_bytes.saturating_add(md.len());
        }
        if c.status != FileStatus::Ok {
            problems.push(reason(&c, expected));
        }
        files.push(c);
    }
    match pair_layout(&v.files) {
        Ok(layout) => problems.extend(pair_problems(&layout)),
        Err(e) => problems.push(format!("variant {}: {e}", v.id)),
    }
    ManifestReport {
        dir: dir.to_path_buf(),
        files,
        problems,
        expected_bytes,
        actual_bytes,
    }
}

/// Verify the files of the variant in `dir`. The expected list comes from the directory's
/// variant catalog file or `manifest.json`. SHA-256 is not recomputed (std-only).
pub fn verify_manifest(dir: &Path) -> ManifestReport {
    let model_id = dir.parent().map(name_of).unwrap_or_default();
    match load_variant_dir(dir, &model_id) {
        Ok(v) => verify_variant(dir, &v),
        Err(e) => ManifestReport {
            dir: dir.to_path_buf(),
            files: Vec::new(),
            problems: vec![e],
            expected_bytes: 0,
            actual_bytes: 0,
        },
    }
}

// ---------- explanations ----------

/// Explain why `model_id` (optionally one `variant`, matched by id or quant label) is not usable.
/// Lists the exact checked paths and the failing condition.
pub fn explain_missing(models_dir: &Path, model_id: &str, variant: Option<&str>) -> String {
    if !safe_component(model_id) {
        return format!("invalid model id {model_id:?}");
    }
    let model_dir = models_dir.join(model_id);
    let catalogs: Vec<String> = CATALOG_FILES
        .iter()
        .map(|c| model_dir.join(c).display().to_string())
        .collect();
    let checked = format!(
        "checked {} and {}/<variant>/{MANIFEST_FILE}",
        catalogs.join(", "),
        model_dir.display()
    );
    let known: Vec<LocalVariant> = discover_local(models_dir)
        .into_iter()
        .filter(|v| v.model_id == model_id)
        .collect();
    let names = known
        .iter()
        .map(|v| v.id.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    if !model_dir.is_dir() {
        return format!(
            "model {model_id:?} has no folder at {} ({checked})",
            model_dir.display()
        );
    }
    let Some(want) = variant else {
        if known.is_empty() {
            return format!(
                "no local manifest for model {model_id:?} under {} ({checked})",
                model_dir.display()
            );
        }
        return format!("model {model_id:?} needs a variant; available: {names}");
    };
    let Some(v) = known
        .iter()
        .find(|v| v.id == want || v.quant_label.eq_ignore_ascii_case(want))
    else {
        let avail = if names.is_empty() {
            "none".to_string()
        } else {
            names
        };
        return format!("variant {want:?} is not in the catalog for {model_id:?}; known variants: {avail} ({checked})");
    };
    let dir = model_dir.join(&v.dir);
    if !dir.is_dir() {
        return format!(
            "variant {want:?} directory is missing: {} (expected files: {})",
            dir.display(),
            v.files.join(", ")
        );
    }
    let report = verify_variant(&dir, v);
    if report.ok() {
        return format!("variant {want:?} verified OK at {}", dir.display());
    }
    let mut out = format!("variant {want:?} failed verification at {}:", dir.display());
    for p in &report.problems {
        out.push_str("\n  - ");
        out.push_str(p);
    }
    out
}

// ---------- CLI override ----------

/// Explicit GGUF path from `--gguf PATH`, `--gguf=PATH`, `--model-path PATH` or `--model-path=PATH`.
/// The first matching flag wins. A flag with no usable value yields `None`.
pub fn parse_explicit_gguf_arg(args: &[String]) -> Option<PathBuf> {
    const FLAGS: [&str; 2] = ["--gguf", "--model-path"];
    let non_empty = |s: &str| (!s.is_empty()).then(|| PathBuf::from(s));
    let mut it = args.iter();
    while let Some(a) = it.next() {
        for flag in FLAGS {
            if let Some(v) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
                return non_empty(v);
            }
            if a == flag {
                return it
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .and_then(|v| non_empty(v));
            }
        }
    }
    None
}

// ---------- split-shard sets ----------

/// A llama.cpp split shard name: `<stem>-<index>-of-<total>.gguf`, both numbers zero-padded.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitName {
    pub stem: String,
    pub index: u32,
    pub total: u32,
}

/// Parse `<stem>-NNNNN-of-NNNNN.gguf`. Returns None for any other name.
pub fn parse_split_name(name: &str) -> Option<SplitName> {
    let base = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    let of = base.rfind("-of-")?;
    let total_s = &base[of + 4..];
    let before = &base[..of];
    let idx_at = before.rfind('-')?;
    let idx_s = &before[idx_at + 1..];
    let stem = &before[..idx_at];
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if stem.is_empty() || !digits(idx_s) || !digits(total_s) {
        return None;
    }
    let index: u32 = idx_s.parse().ok()?;
    let total: u32 = total_s.parse().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some(SplitName {
        stem: stem.to_string(),
        index,
        total,
    })
}

/// Check that every split set among `names` is complete and self-consistent.
/// Non-split names are ignored. Returns one problem line per defect.
pub fn split_problems(names: &[String]) -> Vec<String> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<String, (u32, Vec<u32>)> = BTreeMap::new();
    let mut out = Vec::new();
    for n in names {
        let Some(s) = parse_split_name(n) else {
            continue;
        };
        let g = groups.entry(s.stem.clone()).or_insert((s.total, Vec::new()));
        if g.0 != s.total {
            out.push(format!(
                "split set {:?}: {n} declares {} shards but the set declares {}",
                s.stem, s.total, g.0
            ));
            continue;
        }
        g.1.push(s.index);
    }
    for (stem, (total, mut idx)) in groups {
        idx.sort_unstable();
        let dup = idx.windows(2).any(|w| w[0] == w[1]);
        let missing: Vec<String> = (1..=total)
            .filter(|i| idx.binary_search(i).is_err())
            .map(|i| format!("{i:05}-of-{total:05}"))
            .collect();
        if !missing.is_empty() {
            out.push(format!(
                "split set {stem:?} is incomplete: missing shard(s) {}",
                missing.join(", ")
            ));
        }
        if dup {
            out.push(format!("split set {stem:?} lists a shard index more than once"));
        }
    }
    out
}

// ---------- pair layout (main split set + optional companion shard) ----------

/// Filename tags that mark an auxiliary companion shard, matched as whole alphanumeric tokens
/// (e.g. `Model-Q8_0-ngram-00002-of-00002.gguf`). Companions keep their real name; nothing is renamed.
pub const COMPANION_TAGS: [&str; 1] = ["ngram"];

/// True for a `.gguf` file whose name carries a companion tag.
pub fn is_companion_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    is_gguf_name(name)
        && lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| COMPANION_TAGS.contains(&tok))
}

/// A variant's files split into its main shard set and at most one companion shard.
#[derive(Clone, Debug, PartialEq)]
pub struct PairLayout {
    pub main: Vec<String>,
    pub companion: Option<String>,
}

/// Split `files` into main shards and the optional companion. Fails when two companions are
/// listed or when no main shard is present.
pub fn pair_layout(files: &[String]) -> Result<PairLayout, String> {
    let (comp, main): (Vec<&String>, Vec<&String>) = files.iter().partition(|f| is_companion_name(f));
    if comp.len() > 1 {
        let names: Vec<&str> = comp.iter().map(|s| s.as_str()).collect();
        return Err(format!("more than one companion shard listed: {}", names.join(", ")));
    }
    if main.is_empty() {
        return Err("no main shard listed; only companion files are present".to_string());
    }
    Ok(PairLayout {
        main: main.into_iter().cloned().collect(),
        companion: comp.first().map(|s| (*s).clone()),
    })
}

/// Check a pair layout. With a split-named companion, the companion fills one slot of the main
/// set's declared total, so main + companion must cover `1..=total` exactly once. Without one,
/// the main set must be complete on its own.
pub fn pair_problems(layout: &PairLayout) -> Vec<String> {
    let Some(cname) = layout.companion.as_deref() else {
        return split_problems(&layout.main);
    };
    let Some(cs) = parse_split_name(cname) else {
        // Companion is a single standalone file: main set stands on its own.
        return split_problems(&layout.main);
    };
    let mut out = Vec::new();
    let mut idx = vec![cs.index];
    for m in &layout.main {
        match parse_split_name(m) {
            Some(s) if s.total == cs.total => idx.push(s.index),
            Some(s) => out.push(format!(
                "{m} declares {} shards but companion {cname} declares {}",
                s.total, cs.total
            )),
            None => out.push(format!(
                "main shard {m} is not a split shard, but companion {cname} is one"
            )),
        }
    }
    idx.sort_unstable();
    let dup = idx.windows(2).any(|w| w[0] == w[1]);
    if dup {
        out.push(format!(
            "companion {cname} reuses a shard index already used by a main shard"
        ));
    }
    let missing: Vec<String> = (1..=cs.total)
        .filter(|i| idx.binary_search(i).is_err())
        .map(|i| format!("{i:05}-of-{:05}", cs.total))
        .collect();
    if !missing.is_empty() {
        out.push(format!(
            "pair is incomplete: missing shard(s) {} (main {} + companion {cname})",
            missing.join(", "),
            layout.main.join(", ")
        ));
    }
    out
}

impl LocalVariant {
    /// Pair view of this variant's files: main shards plus optional companion.
    pub fn pair(&self) -> Result<PairLayout, String> {
        pair_layout(&self.files)
    }
}

// ---------- SHA-256 (std-only) ----------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_block(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, c) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut v = *h;
    for i in 0..64 {
        let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
        let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
        let t1 = v[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
        let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        let t2 = s0.wrapping_add(maj);
        v[7] = v[6];
        v[6] = v[5];
        v[5] = v[4];
        v[4] = v[3].wrapping_add(t1);
        v[3] = v[2];
        v[2] = v[1];
        v[1] = v[0];
        v[0] = t1.wrapping_add(t2);
    }
    for i in 0..8 {
        h[i] = h[i].wrapping_add(v[i]);
    }
}

/// Lowercase hex SHA-256 of a file, streamed in 1 MiB reads.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut buf = vec![0u8; 1 << 20];
    let mut pending: Vec<u8> = Vec::with_capacity(buf.len() + 64);
    let mut total: u64 = 0;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        pending.extend_from_slice(&buf[..n]);
        let full = pending.len() / 64 * 64;
        for block in pending[..full].chunks_exact(64) {
            sha256_block(&mut h, block);
        }
        pending.drain(..full);
    }
    pending.push(0x80);
    while pending.len() % 64 != 56 {
        pending.push(0);
    }
    pending.extend_from_slice(&total.wrapping_mul(8).to_be_bytes());
    for block in pending.chunks_exact(64) {
        sha256_block(&mut h, block);
    }
    Ok(h.iter().map(|w| format!("{w:08x}")).collect())
}

// ---------- manifest generation for imported GGUF dirs ----------

/// Options for generated manifests. `sha256` hashes every shard (slow for large models).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ManifestOpts {
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub quant_label: Option<String>,
    pub sha256: bool,
}

/// One GGUF file found in an imported directory.
#[derive(Clone, Debug, PartialEq)]
pub struct ScannedShard {
    pub file: String,
    pub bytes: u64,
    pub sha256: Option<String>,
}

/// List the `.gguf` files directly inside `dir`, sorted by name (split shards sort by index),
/// reading each size and validating its GGUF header. Fails on any invalid file or an incomplete split set.
pub fn scan_gguf_shards(dir: &Path, sha: bool) -> Result<Vec<ScannedShard>, String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .map(|e| name_of(&e.path()))
        .filter(|n| is_gguf_name(n) && safe_component(n))
        .collect();
    names.sort();
    if names.is_empty() {
        return Err(format!("no .gguf files in {}", dir.display()));
    }
    let problems = match pair_layout(&names) {
        Ok(layout) => pair_problems(&layout),
        Err(e) => vec![e],
    };
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let path = dir.join(&name);
        check_gguf_header(&path).map_err(|why| format!("{name} is not a valid GGUF file: {why}"))?;
        let bytes = fs::metadata(&path)
            .map_err(|e| format!("cannot stat {name}: {e}"))?
            .len();
        let sha256 = if sha {
            Some(sha256_file(&path).map_err(|e| format!("cannot hash {name}: {e}"))?)
        } else {
            None
        };
        out.push(ScannedShard {
            file: name,
            bytes,
            sha256,
        });
    }
    Ok(out)
}

fn shard_json(s: &ScannedShard) -> Json {
    let mut fields = vec![
        ("file".to_string(), Json::Str(s.file.clone())),
        ("bytes".to_string(), Json::Num(s.bytes as f64)),
    ];
    if let Some(h) = &s.sha256 {
        fields.push(("sha256".to_string(), Json::Str(h.clone())));
    }
    Json::Obj(fields)
}

/// Build downloader-style `manifest.json` text for `dir`: `{repo?, revision?, files:[{file, bytes, sha256?}]}`.
/// Read back by `verify_manifest` through `variant_from_manifest`. Does not write to disk.
pub fn build_manifest_json(dir: &Path, opts: &ManifestOpts) -> Result<String, String> {
    let shards = scan_gguf_shards(dir, opts.sha256)?;
    let mut fields = Vec::new();
    if let Some(r) = &opts.repo {
        fields.push(("repo".to_string(), Json::Str(r.clone())));
    }
    if let Some(r) = &opts.revision {
        fields.push(("revision".to_string(), Json::Str(r.clone())));
    }
    fields.push((
        "files".to_string(),
        Json::Arr(shards.iter().map(shard_json).collect()),
    ));
    Ok(format!("{}\n", Json::Obj(fields)))
}

/// Build a variant-level catalog object (`LocalVariant` schema, read by `load_variant_dir`):
/// `{id, model_id, quant_label, dir, files, expected_sizes, sha256, compat}`.
pub fn build_variant_catalog_json(dir: &Path, model_id: &str, opts: &ManifestOpts) -> Result<String, String> {
    if !safe_component(model_id) {
        return Err(format!("model_id {model_id:?} must be a plain name"));
    }
    let id = name_of(dir);
    let shards = scan_gguf_shards(dir, opts.sha256)?;
    let files = Json::Arr(shards.iter().map(|s| Json::Str(s.file.clone())).collect());
    let sizes = Json::Arr(shards.iter().map(|s| Json::Num(s.bytes as f64)).collect());
    let shas = if opts.sha256 {
        Json::Arr(
            shards
                .iter()
                .map(|s| s.sha256.clone().map(Json::Str).unwrap_or(Json::Null))
                .collect(),
        )
    } else {
        Json::Null
    };
    let quant = opts.quant_label.clone().unwrap_or_else(|| id.clone());
    let obj = Json::Obj(vec![
        ("id".to_string(), Json::Str(id.clone())),
        ("model_id".to_string(), Json::Str(model_id.to_string())),
        ("quant_label".to_string(), Json::Str(quant)),
        ("dir".to_string(), Json::Str(id)),
        ("files".to_string(), files),
        ("expected_sizes".to_string(), sizes),
        ("sha256".to_string(), shas),
        (
            "compat".to_string(),
            Json::Obj(vec![
                ("gguf".to_string(), Json::Bool(true)),
                ("auxiliary".to_string(), Json::Bool(false)),
            ]),
        ),
    ]);
    Ok(format!("{obj}\n"))
}

/// Generate `manifest.json` for `dir` and write it. Refuses to overwrite an existing manifest.
pub fn write_generated_manifest(dir: &Path, opts: &ManifestOpts) -> Result<PathBuf, String> {
    let target = dir.join(MANIFEST_FILE);
    if target.exists() {
        return Err(format!("{} already exists; refusing to overwrite", target.display()));
    }
    let text = build_manifest_json(dir, opts)?;
    fs::write(&target, text).map_err(|e| format!("cannot write {}: {e}", target.display()))?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lmx-local-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn gguf_bytes(len: usize) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.resize(len, 0);
        b
    }

    #[test]
    fn parses_catalog_and_defaults() {
        let c = LocalCatalog::parse(
            r#"{"model_id":"m1","variants":[{"id":"Q4","files":["a.gguf"],"expected_sizes":[16],"sha256":[null],"compat":{"min_ram_gb":8}}]}"#,
            "fallback",
        )
        .unwrap();
        assert_eq!(c.model_id, "m1");
        let v = &c.variants[0];
        assert_eq!((v.quant_label.as_str(), v.dir.as_str()), ("Q4", "Q4"));
        assert_eq!(v.expected_sizes, vec![16]);
        assert!(v.compat.gguf && !v.compat.auxiliary);
        assert_eq!(v.compat.min_ram_gb, Some(8.0));
    }

    #[test]
    fn rejects_mismatched_and_unsafe() {
        let bad_len = r#"{"id":"x","files":["a","b"],"expected_sizes":[1]}"#;
        assert!(LocalVariant::from_json(&json::parse(bad_len).unwrap(), "m").is_err());
        let traversal = r#"{"id":"x","files":["../a"],"expected_sizes":[1]}"#;
        assert!(LocalVariant::from_json(&json::parse(traversal).unwrap(), "m").is_err());
        let bad_sha = r#"{"id":"x","files":["a"],"expected_sizes":[1],"sha256":["abc"]}"#;
        assert!(LocalVariant::from_json(&json::parse(bad_sha).unwrap(), "m").is_err());
    }

    #[test]
    fn verify_reports_missing_truncated_and_bad_header() {
        let root = tmp("verify");
        let dir = root.join("m").join("Q4");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ok.gguf"), gguf_bytes(32)).unwrap();
        fs::write(dir.join("short.gguf"), gguf_bytes(10)).unwrap();
        fs::write(
            dir.join("html.gguf"),
            [b"<html>".as_slice(), &[b'x'; 22]].concat(),
        )
        .unwrap();
        let ok_sha = sha256_file(&dir.join("ok.gguf")).unwrap();
        fs::write(
            dir.join(MANIFEST_FILE),
            format!(r#"{{"repo":"r","revision":"v","files":[{{"file":"ok.gguf","bytes":32,"sha256":"{ok_sha}"}},{{"file":"short.gguf","bytes":32}},{{"file":"html.gguf","bytes":28}},{{"file":"gone.gguf","bytes":5}}]}}"#),
        )
        .unwrap();
        let r = verify_manifest(&dir);
        assert!(!r.ok());
        assert_eq!(r.problems.len(), 3, "{:?}", r.problems);
        assert!(r
            .problems
            .iter()
            .any(|p| p.contains("gone.gguf is missing")));
        assert!(r
            .problems
            .iter()
            .any(|p| p.contains("short.gguf is truncated")));
        assert!(r.problems.iter().any(|p| p.contains("not a valid GGUF")));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_and_explain() {
        let root = tmp("explain");
        let models = root.join("models");
        fs::create_dir_all(models.join("m1").join("Q4")).unwrap();
        fs::write(
            models.join("m1").join("catalog.json"),
            r#"[{"id":"Q4","files":["a.gguf"],"expected_sizes":[32]},{"id":"Q8","files":["b.gguf"],"expected_sizes":[9]}]"#,
        )
        .unwrap();
        let found = discover_local(&models);
        assert_eq!(found.len(), 2);
        let msg = explain_missing(&models, "m1", Some("Q4"));
        assert!(
            msg.contains("failed verification") && msg.contains("a.gguf is missing"),
            "{msg}"
        );
        let none = explain_missing(&models, "m1", Some("Q8"));
        assert!(none.contains("directory is missing"), "{none}");
        let unknown = explain_missing(&models, "m1", Some("Q2"));
        assert!(unknown.contains("not in the catalog"), "{unknown}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn explicit_gguf_args() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_explicit_gguf_arg(&a(&["--gguf", "/x.gguf"])),
            Some(PathBuf::from("/x.gguf"))
        );
        assert_eq!(
            parse_explicit_gguf_arg(&a(&["--model-path=/y.gguf"])),
            Some(PathBuf::from("/y.gguf"))
        );
        assert_eq!(parse_explicit_gguf_arg(&a(&["--gguf"])), None);
        assert_eq!(parse_explicit_gguf_arg(&a(&["--gguf", "--other"])), None);
        assert_eq!(parse_explicit_gguf_arg(&a(&["run", "--model", "x"])), None);
    }

    #[test]
    fn split_sets_generation_and_digest() {
        assert_eq!(
            parse_split_name("x-00002-of-00005.gguf"),
            Some(SplitName { stem: "x".into(), index: 2, total: 5 })
        );
        assert_eq!(parse_split_name("x-00006-of-00005.gguf"), None);
        assert_eq!(parse_split_name("plain.gguf"), None);

        let root = tmp("split");
        let dir = root.join("m").join("Q5");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("big-00001-of-00002.gguf"), gguf_bytes(40)).unwrap();
        fs::write(dir.join("big-00002-of-00002.gguf"), gguf_bytes(24)).unwrap();
        let opts = ManifestOpts {
            repo: Some("r".into()),
            revision: None,
            quant_label: None,
            sha256: true,
        };
        fs::write(dir.join(MANIFEST_FILE), build_manifest_json(&dir, &opts).unwrap()).unwrap();
        let r = verify_manifest(&dir);
        assert!(r.ok(), "{:?}", r.problems);
        assert_eq!((r.expected_bytes, r.actual_bytes), (64, 64));

        let cat = build_variant_catalog_json(&dir, "m", &opts).unwrap();
        let v = LocalVariant::from_json(&json::parse(&cat).unwrap(), "m").unwrap();
        assert_eq!(v.files.len(), 2);
        assert!(v.sha256.iter().all(|s| s.is_some()));

        let mut bad = gguf_bytes(40);
        bad[39] ^= 1;
        fs::write(dir.join("big-00001-of-00002.gguf"), bad).unwrap();
        let r = verify_manifest(&dir);
        assert!(r.problems.iter().any(|p| p.contains("SHA-256")), "{:?}", r.problems);
        fs::write(dir.join("big-00001-of-00002.gguf"), gguf_bytes(40)).unwrap();

        fs::remove_file(dir.join("big-00002-of-00002.gguf")).unwrap();
        let e = build_manifest_json(&dir, &ManifestOpts::default()).unwrap_err();
        assert!(e.contains("missing shard"), "{e}");
        let r = verify_manifest(&dir);
        assert!(r.problems.iter().any(|p| p.contains("is missing")), "{:?}", r.problems);
    }
}

#[cfg(test)]
mod pair_tests {
    use super::*;

    fn dir_with(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lmx-pair-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn gguf(len: usize) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.resize(len, 0);
        b
    }

    const MAIN: &str = "Model-UD-IQ3_XXS-00001-of-00002.gguf";
    const NGRAM: &str = "Model-Q8_0-ngram-00002-of-00002.gguf";

    #[test]
    fn companion_detected_by_token_not_substring() {
        assert!(is_companion_name(NGRAM));
        assert!(is_companion_name("x-NGRAM-q8.gguf"));
        assert!(!is_companion_name(MAIN));
        assert!(!is_companion_name("xngramx-00001-of-00002.gguf"));
        assert!(!is_companion_name("Model-ngram.bin"));
    }

    #[test]
    fn pair_layout_splits_main_and_companion() {
        let files = vec![NGRAM.to_string(), MAIN.to_string()];
        let l = pair_layout(&files).unwrap();
        assert_eq!(l.main, vec![MAIN.to_string()]);
        assert_eq!(l.companion.as_deref(), Some(NGRAM));
        assert!(pair_problems(&l).is_empty());
    }

    #[test]
    fn pair_layout_rejects_two_companions_and_no_main() {
        let two = vec![MAIN.to_string(), NGRAM.to_string(), "b-ngram.gguf".to_string()];
        assert!(pair_layout(&two).unwrap_err().contains("more than one companion"));
        let only = vec![NGRAM.to_string()];
        assert!(pair_layout(&only).unwrap_err().contains("no main shard"));
    }

    #[test]
    fn pair_problems_flag_missing_and_mismatched_totals() {
        let no_comp = PairLayout { main: vec![MAIN.to_string()], companion: None };
        let p = pair_problems(&no_comp);
        assert!(p.iter().any(|s| s.contains("missing shard(s) 00002-of-00002")), "{p:?}");
        let wrong_total = PairLayout {
            main: vec![MAIN.to_string()],
            companion: Some("Model-Q8_0-ngram-00002-of-00003.gguf".to_string()),
        };
        let p = pair_problems(&wrong_total);
        assert!(p.iter().any(|s| s.contains("declares 2 shards but companion")), "{p:?}");
    }

    #[test]
    fn verify_accepts_inplace_pair_and_reports_magic_and_size() {
        let root = dir_with("verify");
        let dir = root.join("qwen").join("unsloth-UD-IQ3_XXS");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(MAIN), gguf(64)).unwrap();
        fs::write(dir.join(NGRAM), gguf(48)).unwrap();
        let manifest = format!(
            r#"{{"files":[{{"file":"{MAIN}","bytes":64}},{{"file":"{NGRAM}","bytes":48}}]}}"#
        );
        fs::write(dir.join(MANIFEST_FILE), &manifest).unwrap();
        let r = verify_manifest(&dir);
        assert!(r.ok(), "{:?}", r.problems);
        assert_eq!(r.expected_bytes, 112);

        // Companion with wrong magic and a too-short companion: exact conditions surface.
        let mut html = b"<html>".to_vec();
        html.resize(48, b'.');
        fs::write(dir.join(NGRAM), html).unwrap();
        let r = verify_manifest(&dir);
        assert!(r.problems.iter().any(|p| p.contains("bad magic at offset 0") && p.contains("\"<htm\"")), "{:?}", r.problems);

        // A 3-byte companion fails the size check first (exact expected/actual in the message).
        fs::write(dir.join(NGRAM), b"GGU").unwrap();
        let r = verify_manifest(&dir);
        assert!(r.problems.iter().any(|p| p.contains("is truncated") && p.contains("is 3 bytes, expected 48")), "{:?}", r.problems);
        // Header-only check reports the short-header condition itself.
        let short = dir.join("short-header.gguf");
        fs::write(&short, b"GGU").unwrap();
        let err = check_gguf_header(&short).unwrap_err();
        assert!(err.contains("3 bytes, shorter than the 8-byte GGUF header"), "{err}");

        let mut bad_ver = b"GGUF".to_vec();
        bad_ver.extend_from_slice(&9u32.to_le_bytes());
        bad_ver.resize(48, 0);
        fs::write(dir.join(NGRAM), bad_ver).unwrap();
        let r = verify_manifest(&dir);
        assert!(r.problems.iter().any(|p| p.contains("unsupported GGUF version 9 at offset 4")), "{:?}", r.problems);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_parses_pair_and_variant_pair_view() {
        let v = variant_from_manifest(
            &format!(r#"{{"files":[{{"file":"{MAIN}","bytes":1}},{{"file":"{NGRAM}","bytes":2}}]}}"#),
            "m",
            "ud_iq3_xxs_ngram",
        )
        .unwrap();
        assert_eq!(v.expected_sizes, vec![1, 2]);
        let p = v.pair().unwrap();
        assert_eq!(p.companion.as_deref(), Some(NGRAM));
    }
}
