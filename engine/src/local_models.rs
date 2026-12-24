//! First-class local model catalog.
//!
//! - Canonical `LocalVariant` / `LocalCatalog` types, parsed from JSON with `crate::json`.
//! - `discover_local` scans `<models>/<model>/` for catalog files and per-variant manifests.
//! - `verify_manifest` checks shard presence, sizes and GGUF headers, with human-readable reasons.
//! - `explain_missing` renders the exact checked paths and the failing condition.
//! - `parse_explicit_gguf_arg` reads `--gguf` / `--model-path` overrides.
//!
//! std + `crate::json` only. SHA-256 is parsed and carried but not computed (no hash dep).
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
    let mut head = [0u8; 8];
    f.read_exact(&mut head)
        .map_err(|_| "file is shorter than the 8-byte GGUF header".to_string())?;
    if &head[0..4] != GGUF_MAGIC {
        return Err(
            "missing GGUF magic (not a GGUF file, or an HTML/error page saved as .gguf)"
                .to_string(),
        );
    }
    let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if !GGUF_VERSIONS.contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    Ok(version)
}

fn is_gguf_name(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".gguf")
}

fn check_file(dir: &Path, name: &str, expected: u64) -> FileCheck {
    let path = dir.join(name);
    let status = match fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => FileStatus::Missing,
        Err(e) => FileStatus::Unreadable(e.to_string()),
        Ok(md) if !md.is_file() => FileStatus::Unreadable("not a regular file".to_string()),
        Ok(md) if md.len() != expected => FileStatus::SizeMismatch {
            expected,
            actual: md.len(),
        },
        Ok(_) if is_gguf_name(name) => match check_gguf_header(&path) {
            Ok(_) => FileStatus::Ok,
            Err(why) => FileStatus::BadGguf(why),
        },
        Ok(_) => FileStatus::Ok,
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
    }
}

fn verify_variant(dir: &Path, v: &LocalVariant) -> ManifestReport {
    let mut files = Vec::with_capacity(v.files.len());
    let mut problems = Vec::new();
    for (i, name) in v.files.iter().enumerate() {
        let expected = v.expected_sizes.get(i).copied().unwrap_or(0);
        let c = check_file(dir, name, expected);
        if c.status != FileStatus::Ok {
            problems.push(reason(&c, expected));
        }
        files.push(c);
    }
    ManifestReport {
        dir: dir.to_path_buf(),
        files,
        problems,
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
        fs::write(
            dir.join(MANIFEST_FILE),
            r#"{"repo":"r","revision":"v","files":[{"file":"ok.gguf","bytes":32,"sha256":"4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0"},{"file":"short.gguf","bytes":32},{"file":"html.gguf","bytes":28},{"file":"gone.gguf","bytes":5}]}"#,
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
}
