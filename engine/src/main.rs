mod catalog;
mod cuda;
mod desktop;
mod diaglog;
mod turbo;
mod turbodata;
mod trainer;
mod tools;
mod gguf;
mod gmodel;
mod gpu;
mod hw;
mod image;
mod ipc;
mod iqgrid;
mod json;
mod kernels;
mod local_models;
mod model;
mod pool;
mod quant;
mod runtime;
mod tokenizer;
mod tuner;
mod tts;
mod whisper;
#[cfg(windows)]
#[path = "win32.rs"]
mod os;
#[cfg(not(windows))]
#[path = "posix.rs"]
mod os;

use json::Json;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const PROTOCOL: u32 = 1;

struct LoadedModel {
    id: String,
    variant: Option<String>,
    context: usize,
    turbo: bool,
    since: Instant,
    engine: Arc<runtime::Engine>,
}

pub fn compute_threads() -> usize {
    if let Some(n) = std::env::var("LMX_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
    let n = os::cpu_topology().map(|t| t.perf_cores as usize).unwrap_or(4).max(1);
    if std::env::var("LMX_ALLCORES").is_ok() {
        return n;
    }
    if n >= 6 {
        if cfg!(target_os = "linux") { n - 1 } else { n - 2 }
    } else if n >= 3 {
        n - 1
    } else {
        n
    }
}

struct State {
    hw: Option<hw::HwReport>,
    bench: Option<hw::BenchReport>,
    bench_running: bool,
    gens: HashMap<String, Arc<AtomicBool>>,
    agents: HashMap<String, std::sync::mpsc::Sender<runtime::AgentMsg>>,
    model: Option<LoadedModel>,
    last_activity: Instant,
    idle_unload_secs: u64,
}

impl Default for State {
    fn default() -> Self {
        State {
            hw: None,
            bench: None,
            bench_running: false,
            gens: HashMap::new(),
            agents: HashMap::new(),
            model: None,
            last_activity: Instant::now(),
            idle_unload_secs: 0,
        }
    }
}

type Shared = Arc<Mutex<State>>;

fn lock(s: &Shared) -> std::sync::MutexGuard<'_, State> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

fn hello() -> Json {
    Json::obj()
        .set("type", "hello")
        .set("engine", "lmx-engine")
        .set("version", VERSION)
        .set("protocol", PROTOCOL)
        .set("phase", 1)
        .set("inference", true)
}

fn error(id: Option<&str>, msg: impl Into<String>) -> Json {
    Json::obj().set("type", "error").set("id", id).set("message", msg.into())
}

fn ensure_hw(state: &Shared) -> hw::HwReport {
    if let Some(h) = lock(state).hw.clone() {
        return h;
    }
    let h = hw::probe();
    lock(state).hw = Some(h.clone());
    h
}

fn model_state(s: &State, reason: &str) -> Json {
    Json::obj()
        .set("type", "model_state")
        .set("loaded", s.model.is_some())
        .set("model", s.model.as_ref().map(|m| m.id.clone()))
        .set("loaded_secs", s.model.as_ref().map(|m| m.since.elapsed().as_secs()))
        .set("context", s.model.as_ref().map(|m| m.context))
        .set("variant", s.model.as_ref().and_then(|m| m.variant.clone()))
        .set("turbo", s.model.as_ref().map(|m| m.engine.turbo))
        .set("idle_unload_secs", s.idle_unload_secs)
        .set("image", image::ACTIVE.load(Ordering::SeqCst))
        .set("image_busy", image::BUSY.load(Ordering::SeqCst))
        .set("reason", reason)
}

fn unload(s: &mut State) -> bool {
    for flag in s.gens.values() {
        flag.store(true, Ordering::Relaxed);
    }
    s.model.take().is_some()
}

const DEFAULT_CONTEXT: usize = 32768;

fn turbo_of(msg: &Json) -> bool {
    msg.bool_of("turbo").unwrap_or(true)
}

fn context_of(msg: &Json) -> usize {
    msg.num_of("context").map(|v| (v as usize).clamp(2048, 1 << 20)).unwrap_or(DEFAULT_CONTEXT)
}

/// LMX_TURBO is off when unset or set to 0/false/no/off. Any other value is on.
fn lmx_turbo_value() -> Option<String> {
    let v = std::env::var("LMX_TURBO").ok()?.trim().to_string();
    (!matches!(v.to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off")).then_some(v)
}

/// Turbo draft mode requested by LMX_TURBO (boolean-on or a drafter path).
fn lmx_turbo_on() -> bool {
    lmx_turbo_value().is_some()
}

/// Drafter directory from LMX_TURBO when the value is a path (not a boolean word).
fn lmx_turbo_path() -> Option<String> {
    lmx_turbo_value().filter(|v| !matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn load(state: &Shared, id: &str, context: usize, variant: Option<&str>, turbo: bool) -> Result<(), String> {
    if lock(state).model.as_ref().map(|m| m.id == id && m.context == context && m.turbo == turbo && (variant.is_none() || m.variant.as_deref() == variant)).unwrap_or(false) {
        return Ok(());
    }
    if image::BUSY.load(Ordering::SeqCst) {
        return Err("An image is being made right now. Wait for it to finish, or stop it in the Image tab.".into());
    }
    unload(&mut lock(state));
    image::ACTIVE.store(false, Ordering::SeqCst);
    let prefer = {
        let h = ensure_hw(state);
        let bench = lock(state).bench.clone();
        let b = tuner::Budget::from(&h, bench.as_ref());
        variant.map(|v| v.to_string()).or_else(|| catalog::models().iter().find(|m| m.id == id).and_then(|m| tuner::best_plan(m, &b)).map(|p| p.pack_id.to_string()))
    };
    let (engine, used) = runtime::load(id, compute_threads(), context, prefer.as_deref(), turbo)?;
    let engine = Arc::new(engine);
    let weak = Arc::downgrade(&engine);
    runtime::start_ram_warm(&engine);
    runtime::WARMING.store(true, Ordering::Relaxed);
    std::thread::spawn(move || runtime::warm(weak));
    let mut s = lock(state);
    s.model = Some(LoadedModel { id: id.to_string(), variant: used, context, turbo, since: Instant::now(), engine });
    s.last_activity = Instant::now();
    Ok(())
}

fn memory_report(state: &Shared) -> Json {
    let (ws, _private) = os::process_memory().unwrap_or((0, 0));
    let gpu = ensure_hw(state).primary_gpu().map(|g| g.index);
    let vram = gpu.and_then(hw::gpu::process_vram_usage);
    let s = lock(state);
    Json::obj()
        .set("type", "memory")
        .set("ram_mb", ws as f64 / 1048576.0)
        .set("working_set_mb", ws as f64 / 1048576.0)
        .set("vram_mb", vram.map(|v| v as f64 / 1048576.0))
        .set("loaded", s.model.is_some())
        .set("model", s.model.as_ref().map(|m| m.id.clone()))
}

fn handle(msg: Json, state: &Shared) {
    let typ = msg.str_of("type").unwrap_or("").to_string();
    let id = msg.str_of("id").map(str::to_string);
    match typ.as_str() {
        "hello" => {
            let downloaded: Vec<Json> = runtime::downloaded_ids().iter().map(|id| Json::from(id.as_str())).collect();
            ipc::send(&hello().set("id", id.as_deref()).set("downloaded", downloaded).set("local_variants", runtime::local_variant_report()));
            ipc::send(&model_state(&lock(state), "status"));
        }

        "gpu_status" => {
            let st = lock(state);
            let gpu = st.hw.as_ref().and_then(|h| h.primary_gpu());
            let gs = hw::gpu::status(gpu);
            ipc::send(&ipc::gpu_status(&gs).set("id", id.as_deref()));
        }

        "diag_logs" => {
            let n = msg.num_of("n").map(|v| v as usize).unwrap_or(200).min(diaglog::CAPACITY);
            let scope = msg.str_of("scope");
            let level = msg.str_of("level");
            ipc::send(&ipc::diag_logs(n, scope, level).set("id", id.as_deref()));
        }

        "probe" => {
            let state = Arc::clone(state);
            std::thread::spawn(move || {
                let h = hw::probe();
                lock(&state).hw = Some(h.clone());
                let bench = lock(&state).bench.clone();
                ipc::send(
                    &Json::obj()
                        .set("type", "probe_result")
                        .set("id", id.as_deref())
                        .set("hw", h.to_json())
                        .set("plan", tuner::recommend(&h, bench.as_ref())),
                );
            });
        }

        "bench" => {
            {
                let mut s = lock(state);
                if s.bench_running {
                    ipc::send(&error(id.as_deref(), "benchmark already running"));
                    return;
                }
                s.bench_running = true;
            }
            let state = Arc::clone(state);
            std::thread::spawn(move || {
                let h = ensure_hw(&state);
                let idc = id.clone();
                let b = hw::bench(&h, |stage, frac| {
                    ipc::send(&Json::obj().set("type", "bench_progress").set("id", idc.as_deref()).set("stage", stage).set("progress", frac));
                });
                {
                    let mut s = lock(&state);
                    s.bench = Some(b.clone());
                    s.bench_running = false;
                }
                ipc::send(
                    &Json::obj()
                        .set("type", "bench_result")
                        .set("id", id.as_deref())
                        .set("bench", b.to_json())
                        .set("plan", tuner::recommend(&h, Some(&b))),
                );
            });
        }

        "recommend" => {
            let h = ensure_hw(state);
            let bench = lock(state).bench.clone();
            ipc::send(&Json::obj().set("type", "plan").set("id", id.as_deref()).set("plan", tuner::recommend(&h, bench.as_ref())));
        }

        "config" => {
            let mut s = lock(state);
            if let Some(secs) = msg.num_of("idle_unload_secs") {
                s.idle_unload_secs = secs.max(0.0) as u64;
            }
            ipc::send(&model_state(&s, "config"));
        }

        "load" => {
            let Some(model) = msg.str_of("model") else {
                ipc::send(&error(id.as_deref(), "load needs a model id"));
                return;
            };
            if let Err(e) = load(state, model, context_of(&msg), msg.str_of("variant"), turbo_of(&msg)) {
                ipc::send(&error(id.as_deref(), e));
            }
            ipc::send(&model_state(&lock(state), "user").set("id", id.as_deref()));
        }

        "transcribe" => {
            let pcm = whisper::b64(msg.str_of("pcm").unwrap_or(""));
            let variant = msg.str_of("variant").unwrap_or("").to_string();
            let lang = msg.str_of("lang").map(str::to_string);
            let rid = id.clone();
            std::thread::spawn(move || match whisper::run(&variant, &pcm, lang.as_deref(), compute_threads()) {
                Ok((text, l, ms)) => ipc::send(&Json::obj().set("type", "transcript").set("id", rid.as_deref()).set("text", text.as_str()).set("lang", l.as_str()).set("ms", ms)),
                Err(e) => ipc::send(&error(rid.as_deref(), e)),
            });
        }

        "tts" => {
            let voice = msg.str_of("voice").unwrap_or("us-male").to_string();
            let speed = msg.num_of("speed").unwrap_or(1.0) as f32;
            let dir = msg.str_of("dir").unwrap_or("").to_string();
            let lines: Vec<String> = msg.get("lines").and_then(|l| l.as_arr()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
            let files: Vec<String> = msg.get("files").and_then(|l| l.as_arr()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
            let rid = id.clone();
            std::thread::spawn(move || {
                let th = compute_threads();
                let mut out = Vec::new();
                for (i, line) in lines.iter().enumerate() {
                    match tts::speak(line, &voice, speed, th) {
                        Ok(sp) => {
                            let file = files.get(i).map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(&dir).join(format!("voice-{i}.wav")));
                            if let Err(e) = tts::wav(&file, &sp.audio) {
                                ipc::send(&error(rid.as_deref(), e));
                                return;
                            }
                            let words: Vec<Json> = sp.words.iter().map(|(w, a, b)| Json::Arr(vec![Json::from(w.as_str()), Json::from(*a), Json::from(*b)])).collect();
                            out.push(Json::obj().set("file", file.to_string_lossy().to_string()).set("dur", sp.audio.len() as f64 / tts::RATE as f64).set("words", words));
                            ipc::send(&Json::obj().set("type", "tts_progress").set("id", rid.as_deref()).set("done", (i + 1) as f64).set("total", lines.len() as f64));
                        }
                        Err(e) => {
                            ipc::send(&error(rid.as_deref(), e));
                            return;
                        }
                    }
                }
                ipc::send(&Json::obj().set("type", "tts_done").set("id", rid.as_deref()).set("lines", out));
            });
        }

        "prime" => {
            let effort = tokenizer::Effort::parse(msg.str_of("effort").unwrap_or("off")).unwrap_or(tokenizer::Effort::Off);
            let video = msg.bool_of("video").unwrap_or(false);
            let engine = lock(state).model.as_ref().map(|m| Arc::clone(&m.engine));
            if let Some(engine) = engine {
                std::thread::spawn(move || {
                    let t = Instant::now();
                    match runtime::prime(&engine, effort, video) {
                        Ok(true) => ipc::log("info", format!("tool prefix cached in {:.1}s", t.elapsed().as_secs_f64())),
                        Ok(false) => {}
                        Err(e) => ipc::log("error", format!("tool prefix cache failed: {e}")),
                    }
                });
            }
        }

        "pc_prime" => {
            let session = msg.str_of("session").unwrap_or("").to_string();
            let effort = tokenizer::Effort::parse(msg.str_of("effort").unwrap_or("off")).unwrap_or(tokenizer::Effort::Off);
            let messages = runtime::parse_messages(&msg);
            let engine = {
                let mut s = lock(state);
                s.last_activity = Instant::now();
                s.model.as_ref().map(|m| Arc::clone(&m.engine))
            };
            let shared = Arc::clone(state);
            std::thread::spawn(move || {
                let t = Instant::now();
                while !lock(&shared).gens.is_empty() && t.elapsed() < Duration::from_millis(1500) {
                    std::thread::sleep(Duration::from_millis(15));
                }
                let engine = engine.filter(|_| lock(&shared).gens.is_empty());
                let ok = match engine.map(|e| runtime::pc_prime(&e, &session, messages, effort)) {
                    Some(Ok((n, all))) => {
                        ipc::log("info", format!("screen read ahead: {n} of {all} tokens in {:.1}s", t.elapsed().as_secs_f64()));
                        true
                    }
                    Some(Err(e)) => {
                        ipc::log("error", format!("screen read ahead failed: {e}"));
                        false
                    }
                    None => false,
                };
                ipc::send(&Json::obj().set("type", "pc_primed").set("id", id.as_deref()).set("ok", ok).set("ms", t.elapsed().as_millis() as u64));
            });
        }

        "unload" => {
            if image::BUSY.load(Ordering::SeqCst) {
                ipc::send(&error(id.as_deref(), "An image is being made right now. Stop it first."));
                return;
            }
            let mut s = lock(state);
            unload(&mut s);
            image::ACTIVE.store(false, Ordering::SeqCst);
            ipc::send(&model_state(&s, "user").set("id", id.as_deref()));
        }

        "image_load" => {
            if !lock(state).gens.is_empty() {
                ipc::send(&error(id.as_deref(), "The chat is still answering. Load the image model when it is done."));
                return;
            }
            let mut s = lock(state);
            unload(&mut s);
            image::ACTIVE.store(image::files().is_some(), Ordering::SeqCst);
            ipc::send(&model_state(&s, "user").set("id", id.as_deref()));
        }

        "memory" => {
            let state = Arc::clone(state);
            std::thread::spawn(move || ipc::send(&memory_report(&state).set("id", id.as_deref())));
        }

        "image" => {
            let Some(iid) = id.clone() else {
                ipc::send(&error(None, "image needs an id"));
                return;
            };
            if !lock(state).gens.is_empty() {
                ipc::send(&error(Some(&iid), "The chat is still answering. Make the image when it is done."));
                return;
            }
            if image::BUSY.swap(true, Ordering::SeqCst) {
                ipc::send(&error(Some(&iid), "An image is already being made. Wait for it or stop it."));
                return;
            }
            image::CANCEL.store(false, Ordering::SeqCst);
            let job = image::Job {
                prompt: msg.str_of("prompt").unwrap_or("").to_string(),
                width: msg.num_of("width").unwrap_or(1024.0).max(0.0) as usize,
                height: msg.num_of("height").unwrap_or(1024.0).max(0.0) as usize,
                seed: msg.num_of("seed").map(|v| v.max(0.0) as u64).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7) % 4_294_967_291),
                out: std::path::PathBuf::from(msg.str_of("out").unwrap_or("")),
                variant: msg.str_of("variant").map(str::to_string),
                init: msg.str_of("init").filter(|s| !s.is_empty()).map(std::path::PathBuf::from),
                init_step: msg.num_of("init_step").unwrap_or(4.0).max(0.0) as usize,
                latent_out: msg.str_of("latent_out").filter(|s| !s.is_empty()).map(std::path::PathBuf::from),
            };
            if job.out.as_os_str().is_empty() {
                image::BUSY.store(false, Ordering::SeqCst);
                ipc::send(&error(Some(&iid), "image needs an output path"));
                return;
            }
            {
                let mut s = lock(state);
                unload(&mut s);
                image::ACTIVE.store(true, Ordering::SeqCst);
                ipc::send(&model_state(&s, "image"));
            }
            let gidx = ensure_hw(state).primary_gpu().map(|g| g.index);
            let st = Arc::clone(state);
            std::thread::spawn(move || {
                let r = match gidx {
                    Some(gi) => image::generate(&job, gi, &mut |stage, frac| ipc::send(&Json::obj().set("type", "image_progress").set("id", iid.as_str()).set("stage", stage).set("progress", frac as f64))),
                    None => Err("No graphics card was found.".to_string()),
                };
                image::BUSY.store(false, Ordering::SeqCst);
                ipc::send(&model_state(&lock(&st), "image"));
                match r {
                    Ok(d) => ipc::send(&Json::obj().set("type", "image_done").set("id", iid.as_str()).set("path", job.out.to_string_lossy().as_ref()).set("width", d.width).set("height", d.height).set("seed", d.seed as f64).set("ms", d.ms)),
                    Err(e) if e == "stopped" => ipc::send(&Json::obj().set("type", "image_done").set("id", iid.as_str()).set("cancelled", true)),
                    Err(e) => ipc::send(&error(Some(&iid), e)),
                }
            });
        }

        "image_stop" => {            image::CANCEL.store(true, Ordering::SeqCst);
        }

        "image_status" => {
            let f = image::files();
            ipc::send(&Json::obj().set("type", "image_status").set("id", id.as_deref()).set("ready", f.is_some()).set("busy", image::BUSY.load(Ordering::SeqCst)).set("dir", image::dir().to_string_lossy().as_ref()));
        }

        "generate" => {
            runtime::PRIME_STOP.store(true, std::sync::atomic::Ordering::SeqCst);
            let Some(gid) = id.clone() else {
                ipc::send(&error(None, "generate needs an id"));
                return;
            };
            if image::BUSY.load(Ordering::SeqCst) {
                ipc::send(&error(Some(&gid), "An image is being made right now. Wait for it to finish, then send your message again."));
                return;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            let wanted = msg.str_of("model").map(str::to_string);
            let want_variant = msg.str_of("variant").map(str::to_string);
            let mismatch = {
                let s = lock(state);
                match (&s.model, &wanted) {
                    (None, _) => true,
                    (Some(m), Some(w)) => &m.id != w || (want_variant.is_some() && m.variant != want_variant),
                    _ => false,
                }
            };
            if mismatch {
                let model = wanted.unwrap_or_else(|| "qwen4-35b-a3b".to_string());
                let r = load(state, &model, context_of(&msg), want_variant.as_deref(), turbo_of(&msg));
                ipc::send(&model_state(&lock(state), "auto"));
                if let Err(e) = r {
                    ipc::send(&error(Some(&gid), e));
                    return;
                }
            }
            let engine = {
                let mut s = lock(state);
                s.last_activity = Instant::now();
                let Some(engine) = s.model.as_ref().map(|m| Arc::clone(&m.engine)) else {
                    drop(s);
                    ipc::send(&error(Some(&gid), "The model is off."));
                    return;
                };
                s.gens.insert(gid.clone(), Arc::clone(&cancel));
                engine
            };
            let max_tokens = msg.num_of("max_tokens").map(|v| v as usize).unwrap_or(usize::MAX);
            let state = Arc::clone(state);
            let messages = runtime::parse_messages(&msg);
            let on_pc = msg.get("agent").and_then(|a| a.bool_of("pc")).unwrap_or(false);
            let effort = if on_pc { tokenizer::Effort::Off } else { msg.str_of("effort").and_then(tokenizer::Effort::parse).unwrap_or(tokenizer::Effort::Off) };
            let mut params = runtime::GenParams::for_effort(effort, max_tokens);
            params.think_limit = msg.num_of("think_limit").map(|v| v.max(0.0) as usize).unwrap_or(0);
            let agent = msg.get("agent").map(|a| {
                let mut cfg = tools::AgentCfg::new(a.str_of("workspace").map(std::path::PathBuf::from).filter(|p| p.is_dir()).unwrap_or_else(default_workspace));
                cfg.allow = a.get("allow").and_then(|v| v.as_arr()).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
                cfg.bypass = a.bool_of("bypass").unwrap_or(false);
                cfg.video = a.bool_of("video").unwrap_or(false);
                cfg.pc = a.bool_of("pc").unwrap_or(false);
                cfg.session = a.str_of("session").unwrap_or("").to_string();
                if cfg.pc {
                    cfg.video = false;
                    cfg.bypass = true;
                }
                if let Some(r) = a.get("research") {
                    cfg.web_max = r.num_of("lookups").map(|v| v.clamp(1.0, 100.0) as usize).unwrap_or(cfg.web_max);
                    cfg.web_secs = r.num_of("secs").map(|v| v.clamp(20.0, 7200.0) as u64).unwrap_or(cfg.web_secs);
                }
                cfg
            });
            let agent = agent.filter(|c| c.video || c.pc || tools::wants_tools(&messages));
            match agent {
                Some(cfg) => {
                    let (tx, rx) = std::sync::mpsc::channel();
                    lock(&state).agents.insert(gid.clone(), tx);
                    std::thread::spawn(move || {
                        runtime::generate_agent(engine, gid.clone(), messages, params, cancel, cfg, rx);
                        let mut s = lock(&state);
                        s.gens.remove(&gid);
                        s.agents.remove(&gid);
                        s.last_activity = Instant::now();
                    });
                }
                None => {
                    std::thread::spawn(move || {
                        runtime::generate(engine, gid.clone(), messages, params, cancel);
                        let mut s = lock(&state);
                        s.gens.remove(&gid);
                        s.last_activity = Instant::now();
                    });
                }
            }
        }

        "tool_decision" | "tool_output" | "tool_answer" => {
            let Some(call) = msg.str_of("call").map(str::to_string) else { return };
            let am = match typ.as_str() {
                "tool_decision" => runtime::AgentMsg::Decision { call, allow: msg.bool_of("allow").unwrap_or(false), always: msg.bool_of("always").unwrap_or(false) },
                "tool_output" => runtime::AgentMsg::Output { call, ok: msg.bool_of("ok").unwrap_or(false), text: msg.str_of("text").unwrap_or("").to_string(), title: msg.str_of("title").map(str::to_string), model: msg.str_of("model").map(str::to_string), path: msg.str_of("path").map(str::to_string), added: msg.num_of("added").unwrap_or(0.0) as usize, removed: msg.num_of("removed").unwrap_or(0.0) as usize },
                _ => runtime::AgentMsg::Answer { call, text: msg.str_of("text").unwrap_or("").to_string() },
            };
            if let Some(tx) = id.as_deref().and_then(|i| lock(state).agents.get(i).cloned()) {
                let _ = tx.send(am);
            }
        }

        "task_stop" => {
            let ok = msg.str_of("task").map(tools::stop_task).unwrap_or(false);
            ipc::send(&Json::obj().set("type", "task_stopped").set("id", id.as_deref()).set("ok", ok));
        }

        "task_output" => {
            let task = msg.str_of("task").unwrap_or("");
            ipc::send(&Json::obj().set("type", "task_output").set("id", id.as_deref()).set("task", task).set("text", tools::task_output(task)));
        }

        "cancel" => {
            if let Some(flag) = id.as_deref().and_then(|i| lock(state).gens.get(i).cloned()) {
                flag.store(true, Ordering::Relaxed);
            }
        }

        "shutdown" => {
            unload(&mut lock(state));
            std::process::exit(0);
        }

        other => ipc::send(&error(id.as_deref(), format!("unknown message type '{other}'"))),
    }
}

fn default_workspace() -> std::path::PathBuf {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from("."));
    let docs = home.join("Documents");
    let ws = if docs.is_dir() { docs.join("LocalMaxxer") } else { home.join("LocalMaxxer") };
    let _ = std::fs::create_dir_all(&ws);
    ws
}

fn spawn_idle_watch(state: Shared) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(2));
        let mut s = lock(&state);
        let limit = s.idle_unload_secs;
        if limit > 0 && s.model.is_some() && s.gens.is_empty() && s.last_activity.elapsed() >= Duration::from_secs(limit) {
            unload(&mut s);
            ipc::send(&model_state(&s, "idle"));
        }
    });
}

fn spawn_parent_watch(pid: u32) {
    std::thread::spawn(move || {
        os::wait_for_process_exit(pid);
        ipc::log("info", "app process exited; engine shutting down");
        std::process::exit(0);
    });
}

fn serve(parent_pid: Option<u32>) {
    ipc::log("info", format!("lmx-engine {VERSION} serving with {} compute threads", compute_threads()));
    runtime::log_startup();
    desktop::restore_cursor();
    if let Some(pid) = parent_pid {
        spawn_parent_watch(pid);
    }
    pool::init(runtime::decode_threads(compute_threads()));
    ipc::send(&hello());
    let state: Shared = Arc::new(Mutex::new(State::default()));
    spawn_idle_watch(Arc::clone(&state));
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    loop {
        match ipc::read_frame(&mut input) {
            Ok(Some(msg)) => handle(msg, &state),
            Ok(None) => break,
            Err(e) => {
                ipc::log("error", format!("bad frame from app: {e}"));
                break;
            }
        }
    }
    unload(&mut lock(&state));
    std::process::exit(0);
}

fn gpu_mv_cli(path: &str, name: &str, nb: usize) -> Result<(), String> {
    let gm = gguf::Model::open(path)?;
    let (shard, t) = gm.tensors().find(|(_, t)| t.name == name).ok_or(format!("no tensor {name}"))?;
    let map = os::MappedFile::open(&shard.path)?;
    let start = (shard.data_offset + t.offset) as usize;
    let data = &map.bytes()[start..start + t.n_bytes as usize];
    let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
    let cols = t.dims[0] as usize;
    let rows = (t.n_elements / t.dims[0]) as usize;
    let row_bytes = (t.dims[0] / blk * bsz) as usize;
    let hwr = hw::probe();
    let gidx = hwr.primary_gpu().map(|g| g.index).ok_or("no GPU")?;
    let mut g = gpu::Gpu::new(gidx)?;
    let t0 = std::time::Instant::now();
    let w = gpu::upload_weight(&mut g, t.ggml_type, rows, cols, row_bytes, data)?;
    eprintln!("{} on {}: {} x {} {} uploaded in {:.2}s", name, g.name, rows, cols, t.type_name(), t0.elapsed().as_secs_f64());
    let nb = nb.max(1);
    let xall: Vec<f32> = (0..cols * nb).map(|i| ((i as f32 * 0.7713).sin() * 0.5) + ((i % 7) as f32 - 3.0) * 0.05 + (i / cols) as f32 * 0.01).collect();
    let xb: Vec<u8> = xall.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (xa, xbuf) = g.buffer((cols * nb * 4) as u64)?;
    g.upload(xbuf, 0, &xb)?;
    let (ya, ybuf) = g.buffer((rows * nb * 4) as u64)?;
    if nb == 1 { gpu::mv(&mut g, &w, xa, ya, 0, rows, false, 1.0); } else { gpu::mm(&mut g, &w, xa, ya, nb, cols); }
    g.submit_wait()?;
    let yall = g.download_f32(ybuf, 0, rows * nb)?;
    for tk in 1..nb {
        let x = &xall[tk * cols..(tk + 1) * cols];
        let y = &yall[tk * rows..(tk + 1) * rows];
        let mut scratch = vec![0f32; cols];
        let (mut md, mut mr) = (0f64, 0f64);
        for r in 0..rows {
            quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut scratch)?;
            let refv: f64 = scratch.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum();
            md = md.max((refv - y[r] as f64).abs());
            mr = mr.max(refv.abs());
        }
        if tk == 1 || tk == nb - 1 { eprintln!("batch item {tk}: max |gpu - cpu| = {md:.3e} (relative {:.2e})", md / mr.max(1e-30)); }
    }
    let x = &xall[..cols];
    let y = &yall[..rows];
    let mut scratch = vec![0f32; cols];
    let (mut maxdiff, mut maxref) = (0f64, 0f64);
    for r in 0..rows {
        quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut scratch)?;
        let refv: f64 = scratch.iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
        maxdiff = maxdiff.max((refv - y[r] as f64).abs());
        maxref = maxref.max(refv.abs());
    }
    eprintln!("max |gpu - cpu| = {maxdiff:.3e} (largest output {maxref:.3e}, relative {:.2e})", maxdiff / maxref.max(1e-30));
    let reps = 30;
    let t1 = std::time::Instant::now();
    for _ in 0..reps {
        gpu::mv(&mut g, &w, xa, ya, 0, rows, false, 1.0);
        g.barrier();
    }
    g.submit_wait()?;
    let secs = t1.elapsed().as_secs_f64();
    let bytes = match w.kind {
        "mv_q8" => rows * cols + rows * (cols / 32) * 4,
        "mv_bf16" => rows * cols * 2,
        "mv_q4k" => rows * row_bytes,
        _ => rows * cols * 4,
    } as f64;
    eprintln!("{} per matvec ({:.1} MB) -> {:.0} GB/s effective", format!("{:.3} ms", secs * 1000.0 / reps as f64), bytes / 1e6, bytes * reps as f64 / secs / 1e9);
    Ok(())
}

fn generate_cli(path: &str, msg: &str, max_new: usize, effort: &str) -> Result<(), String> {
    use std::io::Write;
    let _perf = os::perf_hold();
    let threads = compute_threads();
    pool::init(threads);
    let t_load = std::time::Instant::now();
    let tok = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(path)?)?;
    let mut base_model = model::Model::load(std::path::Path::new(path), threads)?;
    if let Ok(p) = std::env::var("LMX_MTP") {
        let n = base_model.attach(std::path::Path::new(&p))?;
        eprintln!("attached {n} MTP tensors");
    }
    let model = std::sync::Arc::new(base_model);
    let mtp_probe = std::cell::Cell::new((None::<u32>, 0u64, 0u64));
    eprintln!("model mapped in {:.1}s ({} layers, {} experts, {} threads)", t_load.elapsed().as_secs_f64(), model.cfg.n_layer, model.cfg.n_expert, model.threads);
    if let Ok(v) = std::env::var("LMX_EXPBENCH") {
        let (ntok, nexp): (usize, usize) = match v.split_once('x') { Some((a, b)) => (a.parse().unwrap_or(8), b.parse().unwrap_or(14)), None => (8, 14) };
        let (h, ne, nl) = (model.cfg.hidden, model.cfg.n_expert, model.cfg.n_layer);
        let step = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };
        let mut seed = 12345u64;
        let ms: Vec<f32> = (0..ntok * h).map(|_| (step(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
        let mut plan: Vec<(usize, Vec<(usize, Vec<(usize, f32)>)>)> = Vec::new();
        seed = 777;
        for it in 0..80 {
            let l = it % nl;
            let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            while groups.len() < nexp {
                let e = (step(&mut seed) as usize) % ne;
                if groups.iter().any(|g| g.0 == e) {
                    continue;
                }
                let k = 1 + (step(&mut seed) as usize) % ntok.min(2);
                groups.push((e, (0..k).map(|j| ((e + j) % ntok, 0.1)).collect()));
            }
            groups.sort_by_key(|g| g.0);
            plan.push((l, groups));
        }
        let tys: Vec<String> = [0usize, 1, 20, 39].iter().map(|&l| ["gate", "up", "down"].iter().map(|k| model.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_{k}_exps.weight")).map(|(_, w)| w.ty.to_string()).unwrap_or_default()).collect::<Vec<_>>().join("/")).collect();
        eprintln!("expert types gate/up/down at layers 0,1,20,39: {:?}", tys);
        let pool = pool::get();
        for pass in 0..3 {
            let (mut secs, mut rsecs, mut bytes) = (0f64, 0f64, 0usize);
            for (l, groups) in &plan {
                let parts: Vec<&[u8]> = groups.iter().flat_map(|g| model.expert_bytes(*l, g.0)).collect();
                bytes += parts.iter().map(|p| p.len()).sum::<usize>();
                let t = std::time::Instant::now();
                let y = model.experts_batch(*l, &ms, ntok, groups);
                secs += t.elapsed().as_secs_f64();
                std::hint::black_box(y);
                let chunks: Vec<&[u8]> = parts.iter().flat_map(|p| p.chunks(64 * 1024)).collect();
                let sink = std::sync::atomic::AtomicU64::new(0);
                let t = std::time::Instant::now();
                pool.run(chunks.len(), |i| {
                    let c = chunks[i];
                    let mut acc = 0u64;
                    let mut o = 0;
                    while o + 8 <= c.len() {
                        acc = acc.wrapping_add(u64::from_le_bytes(c[o..o + 8].try_into().unwrap()));
                        o += 64;
                    }
                    sink.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                });
                rsecs += t.elapsed().as_secs_f64();
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
            }
            eprintln!("expert bench pass {pass} ({} threads): {ntok} tokens x {nexp} experts · experts {:.2} ms/layer = {:.1} GB/s · raw read {:.1} GB/s", pool.size(), secs * 1e3 / plan.len() as f64, bytes as f64 / secs / 1e9, bytes as f64 / rsecs / 1e9);
        }
        return Ok(());
    }    let use_gpu = std::env::var("LMX_CPU").is_err();
    let mut gm = if use_gpu {
        let probe = hw::probe();
        let gpu_info = probe.primary_gpu().filter(|g| g.discrete).map(|g| (g.index, g.usable_vram_bytes()));
        match gpu_info {
            Some((i, budget)) => {
                let t_up = std::time::Instant::now();
                let ctx = std::env::var("LMX_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32768);
                match gmodel::GpuModel::load(std::sync::Arc::clone(&model), i, ctx, budget, lmx_turbo_on()) {
                    Ok(mut g) => {
                        g.start_warm(std::env::var("LMX_WARMWAIT").is_ok());
                        eprintln!("GPU: {} · {:.2} GB in VRAM ({} expert cache slots) uploaded in {:.1}s", g.g.name, g.g.vram_used as f64 / 1e9, g.cached_experts().1, t_up.elapsed().as_secs_f64());
                        Some(g)
                    }
                    Err(e) => {
                        eprintln!("GPU unavailable ({e}); using CPU");
                        None
                    }
                }
            }
            None => None,
        }
    } else {
        None
    };
    if let (Some(g), Some(dir)) = (gm.as_mut(), lmx_turbo_path()) {
        let t = std::time::Instant::now();
        g.attach_drafter(std::path::Path::new(&dir))?;
        eprintln!("drafter attached in {:.1}s (tap mode {})", t.elapsed().as_secs_f64(), g.tap_mode);
    }
    let effort = tokenizer::Effort::parse(effort).ok_or("effort must be xhigh, high, low or off")?;
    let text = match msg.strip_prefix('@') {
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"))?,
        None => msg.to_string(),
    };
    let msgs = [tokenizer::ChatMessage::new("user", text)];
    let ids = tokenizer::chat_prompt(&tok, &msgs, effort)?;
    let reps = std::env::var("LMX_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
    for rep in 0..reps {
        if reps > 1 {
            eprintln!("--- run {}", rep + 1);
        }
        let mut s = model.session();
        let mut gs = match gm.as_mut() {
            Some(g) => {
                g.take_stats(1);
                Some(g.session()?)
            }
            None => None,
        };
        let spec = std::env::var("LMX_SPEC").is_ok() && gm.as_ref().map(|g| g.mtp).unwrap_or(false);
        let max_chunk = gm.as_ref().map(|g| g.prefill_chunk()).unwrap_or(gmodel::NB);
        let tb_on = gm.as_ref().map(|g| g.drafter.is_some()).unwrap_or(false);
        let tb_sel = std::env::var("LMX_NOSEL").is_err();
        let tb_log = std::cell::RefCell::new((Vec::<u32>::new(), Vec::<Vec<u32>>::new(), 0f64));
        let mut step = |ts: &[u32], want: bool, swaps: usize, report: Option<(&str, usize)>| -> Result<Option<Vec<f32>>, String> {
            match (gm.as_mut(), gs.as_mut()) {
                (Some(g), Some(gsess)) => {
                    if let Some((label, count)) = report {
                        eprintln!("{label}: {}", g.take_stats(count));
                        if let Some(r) = g.g.prof_report() {
                            eprintln!("{label} {r}");
                        }
                    }
                    if tb_on && ts.len() == 1 && swaps == 3 {
                        let t0 = std::time::Instant::now();
                        let d = g.draft_block(ts[0], gsess.pos, tb_sel)?;
                        let mut lg = tb_log.borrow_mut();
                        lg.0.push(ts[0]);
                        lg.1.push(d);
                        lg.2 += t0.elapsed().as_secs_f64();
                    }
                    let r = g.forward_batch(gsess, ts, want)?;
                    if g.mtp && ts.len() == 1 {
                        if let Some(lg) = r.as_ref() {
                            let actual = model::argmax(lg);
                            let (pending, mut tot, mut hit) = mtp_probe.get();
                            if let Some(pp) = pending {
                                tot += 1;
                                if pp == actual {
                                    hit += 1;
                                }
                            }
                            let d = g.mtp_draft(Some(0), actual, gsess.pos - 1 + std::env::var("LMX_MTP_SHIFT").map(|_| 1).unwrap_or(0))?;
                            mtp_probe.set((Some(model::argmax(&d)), tot, hit));
                        }
                    }
                    g.maintain_n(ts.len(), swaps)?;
                    Ok(r)
                }
                _ => {
                    let mut r = None;
                    for (i, &t) in ts.iter().enumerate() {
                        r = model.forward(&mut s, t, want && i + 1 == ts.len());
                    }
                    Ok(r)
                }
            }
        };
        if let Ok(pf) = std::env::var("LMX_PPL") {
            let text = std::fs::read_to_string(&pf).map_err(|e| format!("cannot read {pf}: {e}"))?;
            let ids = tok.encode(&text);
            let t0 = std::time::Instant::now();
            let (mut nll, mut top1, mut cnt) = (0f64, 0usize, 0usize);
            let mut lg = step(&ids[..1], true, 3, None)?;
            for i in 1..ids.len() {
                let l = lg.as_ref().ok_or("no logits")?;
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx as f64 + l.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln();
                nll += lse - l[ids[i] as usize] as f64;
                if model::argmax(l) == ids[i] {
                    top1 += 1;
                }
                cnt += 1;
                lg = step(&ids[i..i + 1], true, 3, None)?;
            }
            let secs = t0.elapsed().as_secs_f64();
            drop(step);
            eprintln!("ppl {:.4} · top-1 {:.1}% over {cnt} tokens · {:.2} tok/s", (nll / cnt.max(1) as f64).exp(), 100.0 * top1 as f64 / cnt.max(1) as f64, cnt as f64 / secs);
            if let Some(g) = gm.as_mut() {
                eprintln!("decode: {}", g.take_stats(cnt.max(1)));
            }
            continue;
        }
        let batched = std::env::var("LMX_NOBATCH").is_err();
        let nb = std::env::var("LMX_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(max_chunk).clamp(1, max_chunk);
        let (chunk, swaps) = if batched { (nb, runtime::PREFILL_SWAPS_PER_TOKEN * nb) } else { (1, 48) };
        let t_pre = std::time::Instant::now();
        let mut logits = None;
        let n_chunks = ids.len().div_ceil(chunk);
        for (i, ch) in ids.chunks(chunk).enumerate() {
            logits = step(ch, i + 1 == n_chunks, swaps, None)?;
        }
        let pre = t_pre.elapsed().as_secs_f64();
        eprintln!("prompt: {} tokens in {:.2}s ({:.1} tok/s, {})", ids.len(), pre, ids.len() as f64 / pre, if batched { "batched" } else { "token by token" });
        if let Some(lg) = logits.as_ref() {
            let mut top: Vec<(usize, f32)> = lg.iter().cloned().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("top logits: {}", top.iter().take(5).map(|(i, v)| format!("{i}:{v:.3}")).collect::<Vec<_>>().join(" "));
        }
        let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
        let mut dec = tokenizer::StreamDecoder::default();
        let t_gen = std::time::Instant::now();
        let pf0 = os::page_faults();
        let mut n = 0;
        let mut out = std::io::stdout();
        let mut spec_stats = (0u64, 0u64);
        let tspec = tb_on && std::env::var("LMX_TSPEC").is_ok();
        if tspec {
            drop(step);
            let (g, sess) = (gm.as_mut().unwrap(), gs.as_mut().unwrap());
            g.take_stats(ids.len());
            let first = logits.take().ok_or("no logits")?;
            let (k, tries, acc) = turbo_decode(g, sess, &tok, &stops, first, max_new, tb_sel, &mut dec, &mut out)?;
            n = k;
            spec_stats = (tries, acc);
        } else if spec {
            drop(step);
            let (g, sess) = (gm.as_mut().unwrap(), gs.as_mut().unwrap());
            eprintln!("prompt: {}", g.take_stats(ids.len()));
            let first = logits.take().ok_or("no logits")?;
            let (k, tries, acc) = spec_decode(g, sess, &tok, &stops, first, max_new, &mut dec, &mut out)?;
            n = k;
            spec_stats = (tries, acc);
        } else {
            while n < max_new {
                let next = model::argmax(logits.as_ref().ok_or("no logits")?);
                if stops.contains(&next) {
                    break;
                }
                let _ = write!(out, "{}", dec.push(&tok, next));
                let _ = out.flush();
                n += 1;
                logits = step(&[next], true, 3, if n == 1 { Some(("prompt", ids.len())) } else { None })?;
            }
            drop(step);
        }
        eprintln!("page faults during decode: {}", os::page_faults() - pf0);
        if tb_on {
            let lg = tb_log.borrow();
            let (fed, props) = (&lg.0, &lg.1);
            let (mut sum, mut cnt) = (0usize, 0usize);
            let mut per = [0usize; 8];
            for k in 0..fed.len() {
                if k + 7 >= fed.len() {
                    break;
                }
                let mut acc = 0;
                while acc < props[k].len() && fed[k + 1 + acc] == props[k][acc] {
                    acc += 1;
                }
                per[acc.min(7)] += 1;
                sum += 1 + acc;
                cnt += 1;
            }
            eprintln!("turbo: {:.2} tokens per verify pass over {cnt} drafts (selector {}) · draft {:.1} ms · accepted-count histogram {:?}", sum as f64 / cnt.max(1) as f64, if tb_sel { "on" } else { "off" }, lg.2 * 1e3 / props.len().max(1) as f64, per);
            if let Some(p) = props.first() {
                eprintln!("first draft: {:?} -> {:?}", tok.decode(p), tok.decode(&fed[1..fed.len().min(8)]));
            }
        }
        if spec_stats.0 > 0 {
            eprintln!("\nspeculation: {}/{} drafts accepted ({:.0}%), {:.2} tokens per verify pass", spec_stats.1, spec_stats.0, 100.0 * spec_stats.1 as f64 / spec_stats.0 as f64, n as f64 / spec_stats.0 as f64);
        }
        let gen = t_gen.elapsed().as_secs_f64();
        eprintln!("\ngenerated {n} tokens in {:.1}s ({:.2} tok/s, {})", gen, n as f64 / gen.max(1e-9), if gm.is_some() { "GPU + CPU experts" } else { "CPU" });
        if let Some(g) = gm.as_mut() {
            eprintln!("decode: {}", g.take_stats(n.max(1)));
            let (_, tot, hit) = mtp_probe.get();
            if tot > 0 {
                eprintln!("MTP probe: {hit}/{tot} next-but-one tokens predicted ({:.0}%)", 100.0 * hit as f64 / tot as f64);
            }
            if let Some(r) = g.g.prof_report() {
                eprintln!("decode ({n} tokens) {r}");
            }
        }
    }
    Ok(())
}

fn bench_experts(path: &str) -> Result<(), String> {
    let threads = compute_threads();
    pool::init(threads);
    let model = model::Model::load(std::path::Path::new(path), threads)?;
    let c = &model.cfg;
    let bytes: usize = model.expert_bytes(0, 0).iter().map(|b| b.len()).sum();
    let mut rng = 0x2545F4914F6CDD1Du64;
    let mut next = |m: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % m as u64) as usize
    };
    let m: Vec<f32> = (0..c.hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let nl = 10usize;
    for l in 0..nl {
        for e in 0..c.n_expert {
            std::hint::black_box(model.expert_bytes(l, e).iter().map(|b| b.iter().step_by(4096).fold(0u8, |a, x| a ^ x)).fold(0u8, |a, x| a ^ x));
        }
    }
    for k in [1usize, 2, 4, 8, 1, 2] {
        let reps = 800 / k;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let l = next(nl);
            let idx: Vec<usize> = (0..k).map(|_| next(c.n_expert)).collect();
            let w = vec![1.0 / k as f32; k];
            let _ = model.experts_weighted(l, &m, &idx, &w);
        }
        let dt = t0.elapsed().as_secs_f64();
        let gb = (reps * k * bytes) as f64 / 1e9;
        eprintln!("{k} experts per call: {:.3} ms per call, {:.1} GB/s ({} threads)", dt * 1e3 / reps as f64, gb / dt, threads);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn turbo_decode(g: &mut gmodel::GpuModel, sess: &mut gmodel::GSession, tok: &tokenizer::Tokenizer, stops: &[u32], first: Vec<f32>, max_new: usize, sel: bool, dec: &mut tokenizer::StreamDecoder, out: &mut std::io::Stdout) -> Result<(usize, u64, u64), String> {
    use std::io::Write;
    let kmax = std::env::var("LMX_DFK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7).clamp(1, 7);
    let mut n = 0usize;
    let (mut tries, mut acc_total) = (0u64, 0u64);
    let mut tm = [0f64; 3];
    let mut emit = |t: u32, n: &mut usize| {
        let _ = write!(out, "{}", dec.push(tok, t));
        let _ = out.flush();
        *n += 1;
    };
    let mut a = model::argmax(&first);
    if stops.contains(&a) {
        return Ok((0, 0, 0));
    }
    emit(a, &mut n);
    'outer: while n < max_new {
        let t0 = std::time::Instant::now();
        let d = g.draft_block(a, sess.pos, sel)?;
        let k = kmax.min(max_new - n);
        let mut toks = vec![a];
        toks.extend_from_slice(&d[..k]);
        let t1 = std::time::Instant::now();
        let before = sess.clone();
        let t = g.forward_verify_argmax(sess, &toks)?;
        g.maintain_n(toks.len(), 3)?;
        let t2 = std::time::Instant::now();
        let mut acc = 0;
        while acc < k && d[acc] == t[acc] {
            acc += 1;
        }
        if acc < k {
            g.rollback_to(sess, &before, &toks, acc)?;
        }
        tm[0] += (t1 - t0).as_secs_f64();
        tm[1] += (t2 - t1).as_secs_f64();
        tm[2] += t2.elapsed().as_secs_f64();
        tries += 1;
        acc_total += acc as u64;
        for &x in &d[..acc] {
            if stops.contains(&x) {
                break 'outer;
            }
            emit(x, &mut n);
        }
        a = t[acc];
        if stops.contains(&a) {
            break;
        }
        emit(a, &mut n);
    }
    let kk = tries.max(1) as f64;
    eprintln!("\nper verify pass: draft {:.1} ms · verify {:.1} ms · rollback {:.1} ms · {:.2} tokens per pass", tm[0] * 1e3 / kk, tm[1] * 1e3 / kk, tm[2] * 1e3 / kk, n as f64 / kk);
    Ok((n, tries, acc_total))
}

fn spec_decode(g: &mut gmodel::GpuModel, sess: &mut gmodel::GSession, tok: &tokenizer::Tokenizer, stops: &[u32], first: Vec<f32>, max_new: usize, dec: &mut tokenizer::StreamDecoder, out: &mut std::io::Stdout) -> Result<(usize, u64, u64), String> {
    use std::io::Write;
    let vocab = first.len();
    let mut n = 0usize;
    let (mut tries, mut acc) = (0u64, 0u64);
    let mut tm = [0f64; 4];
    let mut emit = |t: u32, n: &mut usize| {
        let _ = write!(out, "{}", dec.push(tok, t));
        let _ = out.flush();
        *n += 1;
    };
    let cur = model::argmax(&first);
    if stops.contains(&cur) {
        return Ok((0, 0, 0));
    }
    emit(cur, &mut n);
    let lg = g.forward_batch(sess, &[cur], true)?.ok_or("no logits")?;
    g.maintain_n(1, 3)?;
    let mut kq = 0usize;
    let mut a = model::argmax(&lg);
    while n < max_new && !stops.contains(&a) {
        emit(a, &mut n);
        let q = sess.pos - 1;
        let t0 = std::time::Instant::now();
        let d = model::argmax(&g.mtp_draft(Some(kq), a, q)?);
        let t1 = std::time::Instant::now();
        let before = sess.clone();
        let l = g.forward_verify(sess, &[a, d], false)?;
        g.maintain_n(2, 3)?;
        let t2 = std::time::Instant::now();
        tm[0] += (t1 - t0).as_secs_f64();
        tm[1] += (t2 - t1).as_secs_f64();
        tries += 1;
        let s0 = model::argmax(&l[..vocab]);
        if s0 == d {
            acc += 1;
            if stops.contains(&d) || n >= max_new {
                break;
            }
            emit(d, &mut n);
            let t3 = std::time::Instant::now();
            g.mtp_fill(Some(0), d, q + 1)?;
            tm[2] += t3.elapsed().as_secs_f64();
            a = model::argmax(&l[vocab..2 * vocab]);
            kq = 1;
        } else {
            let t3 = std::time::Instant::now();
            g.rollback_to_first(sess, &before, a)?;
            tm[3] += t3.elapsed().as_secs_f64();
            a = s0;
            kq = 0;
        }
    }
    let k = tries.max(1) as f64;
    eprintln!("
per verify pass: draft {:.1} ms · verify {:.1} ms · MTP fill {:.1} ms · rollback {:.1} ms", tm[0] * 1e3 / k, tm[1] * 1e3 / k, tm[2] * 1e3 / k, tm[3] * 1e3 / k);
    Ok((n, tries, acc))
}

/// Install the external model catalog: `LMX_CATALOG`, else `<models>/models.json` when present.
/// Failures are logged and the built-in catalog is kept.
fn init_catalog() {
    let path = std::env::var("LMX_CATALOG").ok().filter(|p| !p.is_empty()).map(std::path::PathBuf::from).or_else(|| {
        let p = runtime::models_dir().join("models.json");
        p.is_file().then_some(p)
    });
    let Some(path) = path else { return };
    match catalog::init(&path) {
        Ok(n) => diaglog::log("info", "catalog", format!("loaded {n} external model entr(y/ies) from {}", path.display()), Json::Null),
        Err(e) => diaglog::log("warn", "catalog", format!("ignored external catalog {}: {e}", path.display()), Json::Null),
    }
}

/// Parse tuning knobs from CLI flags and env; bad values exit with status 2.
fn knobs_or_exit(args: &[String]) -> tuner::Knobs {
    tuner::resolve_knobs(args).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    })
}

/// Run one short, timed CPU generation and return the measured stats.
/// Usage: `bench <model.gguf> [max_new=32] [--model=ID] [--prompt=TEXT]`.
fn measure_gen(path: &str, args: &[String], k: &tuner::Knobs) -> Result<tuner::GenStats, String> {
    let positional: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let max_new = positional.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(32).max(2);
    let prompt = args.iter().find_map(|a| a.strip_prefix("--prompt=")).unwrap_or("Write one sentence about the sea.").to_string();
    let file = std::path::Path::new(path);
    let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let model_id = args.iter().find_map(|a| a.strip_prefix("--model=")).map(str::to_string).unwrap_or_else(|| stem.clone());
    let threads = k.threads.unwrap_or_else(compute_threads);
    let _perf = os::perf_hold();
    pool::init(threads);
    // Load time covers tokenizer + weight mapping, as `generate_cli` reports it.
    let (loaded, load_s) = tuner::timed(|| -> Result<(tokenizer::Tokenizer, model::Model), String> {
        let tok = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(path)?)?;
        let m = model::Model::load(file, threads)?;
        Ok((tok, m))
    });
    let (tok, model) = loaded?;
    let ids = tok.encode(&prompt);
    if ids.is_empty() {
        return Err("prompt encoded to zero tokens".into());
    }
    let mut s = model.session();
    let t0 = std::time::Instant::now();
    let mut logits = None;
    for (i, &t) in ids.iter().enumerate() {
        logits = model.forward(&mut s, t, i + 1 == ids.len());
    }
    let mut next = model::argmax(&logits.ok_or("prefill produced no logits")?);
    let ttft_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let mut tokens = 0u64;
    for _ in 1..max_new {
        let Some(l) = model.forward(&mut s, next, true) else { break };
        next = model::argmax(&l);
        tokens += 1;
    }
    let decode_s = t1.elapsed().as_secs_f64();
    Ok(tuner::GenStats {
        model_id,
        pack_id: stem,
        threads,
        load_s,
        ttft_s,
        tokens,
        decode_s,
        ram_gib: tuner::self_rss_gib().unwrap_or(0.0),
        vram_gib: 0.0,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    init_catalog();
    if std::env::var("LMX_KNOB_HELP").as_deref() == Ok("1") {
        for line in tuner::knobs_help().lines() {
            diaglog::log("info", "tuner", line, Json::Null);
        }
    }
    if let Some(p) = local_models::parse_explicit_gguf_arg(&args) {
        if let Err(e) = runtime::set_explicit_gguf(p) {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
    let arg_f = |i: usize| args.get(i).and_then(|s| s.parse::<f64>().ok());
    // `--gguf` / `--model-path` before any subcommand means "serve, with this file pinned".
    let is_gguf_flag = |a: &str| a == "--gguf" || a == "--model-path" || a.starts_with("--gguf=") || a.starts_with("--model-path=");
    let first = args.first().map(String::as_str).filter(|a| !is_gguf_flag(*a));
    match first {
        None | Some("serve") | Some("--parent-pid") => {
            let pid = args.iter().position(|a| a == "--parent-pid").and_then(|i| args.get(i + 1)).and_then(|p| p.parse().ok());
            serve(pid);
        }
        Some("pc") => {
            desktop::arm();
            let mut calls = vec![tokenizer::ToolCall { name: "computer".into(), args: Vec::new() }];
            for a in args.iter().skip(1) {
                if a == "then" {
                    calls.push(tokenizer::ToolCall { name: "computer".into(), args: Vec::new() });
                } else if let Some((k, v)) = a.split_once('=') {
                    calls.last_mut().unwrap().args.push((k.to_string(), v.to_string()));
                } else {
                    calls.last_mut().unwrap().args.push(("action".into(), a.clone()));
                }
            }
            for call in calls.iter_mut() {
                if !call.args.iter().any(|(k, _)| k == "action") {
                    call.args.push(("action".into(), "look".into()));
                }
                if let Some(want) = call.args.iter().find(|(k, _)| k == "require").map(|(_, v)| v.clone()) {
                    let now = desktop::look().unwrap_or_default();
                    let first = now.lines().next().unwrap_or("").to_lowercase();
                    if !first.contains(&want.to_lowercase()) {
                        eprintln!("stopped: active window is not \"{want}\"\n{}", now.lines().next().unwrap_or(""));
                        std::process::exit(2);
                    }
                }
                let t0 = Instant::now();
                match desktop::act(call) {
                    Ok(text) => println!("{text}\n({} ms)\n", t0.elapsed().as_millis()),
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                }
            }
        }
        Some("tts") => {
            let (Some(voice), Some(out), Some(text)) = (args.get(1), args.get(2), args.get(3)) else {
                eprintln!("usage: lmx-engine tts <voice> <out.wav> <text> [check|phonemes]");
                std::process::exit(2);
            };
            let mode = args.get(4).map(String::as_str).unwrap_or("");
            if mode == "phonemes" {
                match tts::phonemes_of(text, voice) {
                    Ok(p) => println!("{p}"),
                    Err(e) => eprintln!("{e}"),
                }
                return;
            }
            let t0 = Instant::now();
            match tts::speak(text, voice, 1.0, compute_threads()) {
                Ok(sp) => {
                    let secs = sp.audio.len() as f64 / tts::RATE as f64;
                    let peak = sp.audio.iter().fold(0f32, |a, b| a.max(b.abs()));
                    let rms = (sp.audio.iter().map(|v| v * v).sum::<f32>() / sp.audio.len().max(1) as f32).sqrt();
                    println!("{secs:.2} s of audio in {} ms, peak {peak:.3}, rms {rms:.4}", t0.elapsed().as_millis());
                    for (w, a, b) in &sp.words {
                        println!("  {w} {a:.2}-{b:.2}");
                    }
                    if let Err(e) = tts::wav(std::path::Path::new(out), &sp.audio) {
                        eprintln!("{e}");
                    }
                    if mode == "check" {
                        match whisper::run("small", &tts::to_pcm16k(&sp.audio), Some("en"), compute_threads()) {
                            Ok((heard, _, _)) => println!("heard: {heard}"),
                            Err(e) => eprintln!("whisper: {e}"),
                        }
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        Some("image") => {
            let (Some(prompt), Some(out)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: lmx-engine image <prompt> <out.png> [width] [height] [seed]");
                std::process::exit(2);
            };
            let env_path = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
            let job = image::Job {
                prompt: prompt.clone(),
                width: arg_f(3).unwrap_or(1024.0) as usize,
                height: arg_f(4).unwrap_or(1024.0) as usize,
                seed: arg_f(5).unwrap_or(42.0) as u64,
                out: std::path::PathBuf::from(out),
                variant: args.get(6).cloned(),
                init: env_path("LMX_IMG_INIT"),
                init_step: std::env::var("LMX_IMG_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
                latent_out: env_path("LMX_IMG_LAT"),
            };
            let gi = hw::probe().primary_gpu().map(|g| g.index).unwrap_or(0);
            let mut last = String::new();
            match image::generate(&job, gi, &mut |stage, frac| {
                let s = format!("{stage} {:.0}%", frac * 100.0);
                if s != last {
                    eprintln!("[image] {s}");
                    last = s;
                }
            }) {
                Ok(d) => println!("saved {} ({}x{}, seed {}) in {:.1} s", out, d.width, d.height, d.seed, d.ms / 1000.0),
                Err(e) => {
                    eprintln!("image failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("check") => {
            let k = knobs_or_exit(&args);
            let h = hw::probe();
            let b = args.iter().any(|a| a == "--bench").then(|| {
                os::disable_power_throttling();
                hw::bench(&h, |stage, _| eprintln!("[bench] {stage}"))
            });
            if args.iter().any(|a| a == "--json") {
                println!("{}", tuner::check_report(&h, b.as_ref(), &k));
            } else {
                print!("{}", tuner::check_text(&h, b.as_ref(), &k));
            }
        }
        Some("probe") => {            let h = hw::probe();
            println!("{}", Json::obj().set("hw", h.to_json()).set("plan", tuner::recommend(&h, None)));
        }
        Some("bench") => {
            let k = knobs_or_exit(&args);
            os::disable_power_throttling();
            let h = hw::probe();
            let b = hw::bench(&h, |stage, _| eprintln!("[bench] {stage}"));
            match args.get(1).filter(|p| p.ends_with(".gguf")) {
                Some(path) => {
                    // Measured generation: benchmark_report compares it with the planner's prediction.
                    let g = measure_gen(path, &args, &k).unwrap_or_else(|e| {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    });
                    if args.iter().any(|a| a == "--json") {
                        println!("{}", tuner::benchmark_report(&h, Some(&b), &k, &g));
                    } else {
                        print!("{}", tuner::benchmark_text(&h, Some(&b), &k, &g));
                    }
                }
                None => println!("{}", Json::obj().set("hw", h.to_json()).set("bench", b.to_json()).set("plan", tuner::recommend_with(&h, Some(&b), &k))),
            }
        }
        Some("simulate") => match (arg_f(1), arg_f(2), arg_f(3), arg_f(4)) {
            (Some(v), Some(r), Some(g), Some(rb)) => print!("{}", tuner::simulate(v, r, g, rb, arg_f(5).unwrap_or(12.0))),
            _ => {
                eprintln!("usage: lmx-engine simulate <usable_vram_gib> <ram_gib> <gpu_bw_gbs> <ram_bw_gbs> [pcie_gbs]");
                std::process::exit(2);
            }
        },
        Some("inspect") => match args.get(1) {
            Some(p) => match gguf::Model::open(p) {
                Ok(m) => print!("{}", gguf::describe(&m)),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            },
            None => {
                eprintln!("usage: lmx-engine inspect <model.gguf | any shard>");
                std::process::exit(2);
            }
        },
        Some("meta") => match (args.get(1), args.get(2)) {
            (Some(p), Some(key)) => match gguf::Gguf::open(p) {
                Ok(g) => match g.get(key) {
                    Some(gguf::Value::Str(s)) => println!("{s}"),
                    Some(v) => println!("{}", v.brief()),
                    None => {
                        eprintln!("no key '{key}'");
                        std::process::exit(1);
                    }
                },
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            },
            _ => {
                eprintln!("usage: lmx-engine meta <file.gguf> <key>");
                std::process::exit(2);
            }
        },
        Some(cmd @ ("tokenize" | "chat-ids")) => {
            let (Some(p), Some(text)) = (args.get(1), args.get(if cmd == "tokenize" { 2 } else { 3 })) else {
                eprintln!("usage: lmx-engine tokenize <file.gguf> <text> | chat-ids <file.gguf> <effort> <message>");
                std::process::exit(2);
            };
            let t0 = std::time::Instant::now();
            let tok = match gguf::Gguf::open(p).and_then(|g| tokenizer::Tokenizer::from_gguf(&g)) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            eprintln!("vocab {} tokens loaded in {:.0} ms", tok.vocab_size(), t0.elapsed().as_secs_f64() * 1000.0);
            let ids = if cmd == "tokenize" {
                tok.encode(text)
            } else {
                let effort = args.get(2).and_then(|e| tokenizer::Effort::parse(e)).unwrap_or(tokenizer::Effort::High);
                let msgs = [tokenizer::ChatMessage::new("user", text.clone())];
                match tokenizer::chat_prompt(&tok, &msgs, effort) {
                    Ok(ids) => ids,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                }
            };
            for id in &ids {
                println!("{id:>6} {:?}", tok.decode(&[*id]));
            }
            eprintln!("{} tokens; round-trip {}", ids.len(), if cmd == "tokenize" && tok.decode(&ids) == *text { "exact" } else if cmd == "tokenize" { "MISMATCH" } else { "n/a" });
        }
        Some("tensor-stats") => {
            let Some(p) = args.get(1) else {
                eprintln!("usage: lmx-engine tensor-stats <shard.gguf> [name filter]");
                std::process::exit(2);
            };
            let filter = args.get(2).map(String::as_str).unwrap_or("");
            let g = match gguf::Gguf::open(p) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            let mut ts: Vec<&gguf::TensorInfo> = g.tensors.iter().filter(|t| t.name.contains(filter)).collect();
            ts.sort_by_key(|t| t.offset);
            for t in ts {
                let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
                let n_elems = (t.n_elements.min(4 << 20) / blk * blk) as usize;
                let n_bytes = (n_elems as u64 / blk * bsz) as usize;
                let start = g.data_offset + t.offset;
                if start + n_bytes as u64 > g.file_len {
                    println!("{:<44} {:<7} not downloaded yet", t.name, t.type_name());
                    continue;
                }
                let mut f = std::fs::File::open(&g.path).expect("open");
                use std::io::{Read, Seek, SeekFrom};
                let mut buf = vec![0u8; n_bytes];
                if f.seek(SeekFrom::Start(start)).and_then(|_| f.read_exact(&mut buf)).is_err() {
                    println!("{:<44} read failed", t.name);
                    continue;
                }
                let mut out = vec![0f32; n_elems];
                match quant::dequantize(t.ggml_type, &buf, n_elems, &mut out) {
                    Ok(()) => {
                        let s = quant::stats(&out);
                        println!(
                            "{:<44} {:<7} n={:<8} min={:>9.4} max={:>9.4} mean={:>9.5} std={:>8.5} nonfinite={}",
                            t.name, t.type_name(), s.n, s.min, s.max, s.mean, s.std, s.non_finite
                        );
                    }
                    Err(e) => println!("{:<44} {:<7} {e}", t.name, t.type_name()),
                }
            }
        }
        Some("generate") => {
            let (Some(p), Some(msg)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: lmx-engine generate <first-shard.gguf> <message> [max_new_tokens] [xhigh|high|low|off]");
                std::process::exit(2);
            };
            if let Err(e) = generate_cli(p, msg, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(48), args.get(4).map(String::as_str).unwrap_or("off")) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("template") => match args.get(1).map(gguf::Gguf::open) {
            Some(Ok(g)) => {
                println!("{}", g.str("tokenizer.chat_template").unwrap_or("(no chat template)"));
                if let Ok(t) = tokenizer::Tokenizer::from_gguf(&g) {
                    for s in ["<tool_call>", "</tool_call>", "<tool_response>", "<think>", "<|im_start|>"] {
                        eprintln!("{s} -> {:?}", t.special(s));
                    }
                }
            }
            Some(Err(e)) => eprintln!("error: {e}"),
            None => eprintln!("usage: lmx-engine template <gguf>"),
        },
        Some("agent-prompt") => match args.get(1).map(gguf::Gguf::open) {
            Some(Ok(g)) => {
                let t = tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
                let cfg = tools::AgentCfg::new(default_workspace());
                let msgs = [tokenizer::ChatMessage::new("system", tools::STATIC_PROMPT), tokenizer::ChatMessage::new("system", tools::system_prompt(&cfg)), tokenizer::ChatMessage::new("user", "List the files here.")];
                let plain = tokenizer::chat_prompt(&t, &msgs[2..], tokenizer::Effort::Off).map(|v| v.len()).unwrap_or(0);
                let base = tokenizer::chat_prompt_full(&t, &msgs[..1], tokenizer::Effort::Off, Some(&tools::schema()), false).map(|v| v.len()).unwrap_or(0);
                let full = tokenizer::chat_prompt_with(&t, &msgs, tokenizer::Effort::Off, Some(&tools::schema())).map(|v| v.len()).unwrap_or(0);
                println!("plain chat prompt: {plain} tokens · tools prompt: {full} tokens, of which {base} are cached once per model load");
            }
            _ => eprintln!("usage: lmx-engine agent-prompt <gguf>"),
        },
        Some("turbo-train") => {
            if let Err(e) = trainer::run(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("turbo-data") => {
            if let Err(e) = turbodata::run(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("bench-experts") => {
            let Some(p) = args.get(1) else {
                eprintln!("usage: lmx-engine bench-experts <gguf>");
                std::process::exit(2);
            };
            if let Err(e) = bench_experts(p) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("dq-cmp") => {
            let (Some(a), Some(b), Some(name)) = (args.get(1), args.get(2), args.get(3)) else {
                eprintln!("usage: lmx-engine dq-cmp <a.gguf> <b.gguf> <tensor name> [rows]");
                std::process::exit(2);
            };
            if let Err(e) = dq_cmp_cli(a, b, name, args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64)) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("gpu-mv") => {
            let (Some(p), Some(name)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: lmx-engine gpu-mv <shard.gguf> <tensor name>");
                std::process::exit(2);
            };
            if let Err(e) = gpu_mv_cli(p, name, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1)) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }

        Some("--version") => println!("lmx-engine {VERSION} (protocol {PROTOCOL})"),
        Some(other) => {
            eprintln!("unknown command '{other}'. Use: serve | probe | bench | simulate | --version");
            std::process::exit(2);
        }
    }
}

fn dq_cmp_cli(a: &str, b: &str, name: &str, nrows: usize) -> Result<(), String> {
    let load = |p: &str| -> Result<(Vec<f32>, String, usize, usize), String> {
        let gm = gguf::Model::open(p)?;
        let (shard, t) = gm.tensors().find(|(_, t)| t.name == name).ok_or(format!("no tensor {name} in {p}"))?;
        let map = os::MappedFile::open(&shard.path)?;
        let start = (shard.data_offset + t.offset) as usize;
        let data = &map.bytes()[start..start + t.n_bytes as usize];
        let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
        let cols = t.dims[0] as usize;
        let rows = (t.n_elements / t.dims[0]) as usize;
        let row_bytes = (t.dims[0] / blk * bsz) as usize;
        let take = nrows.min(rows);
        let step = (rows / take).max(1);
        let mut out = vec![0f32; take * cols];
        for k in 0..take {
            let r = k * step;
            quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut out[k * cols..(k + 1) * cols])?;
        }
        Ok((out, t.type_name().to_string(), cols, take))
    };
    let (x, ta, cols, take) = load(a)?;
    let (y, tb, cols_b, take_b) = load(b)?;
    if cols != cols_b || take != take_b {
        return Err(format!("shape differs: {cols}x{take} vs {cols_b}x{take_b}"));
    }
    let (mut worst, mut sum) = (1f64, 0f64);
    for k in 0..take {
        let (p, q) = (&x[k * cols..(k + 1) * cols], &y[k * cols..(k + 1) * cols]);
        let dot: f64 = p.iter().zip(q).map(|(u, v)| *u as f64 * *v as f64).sum();
        let na: f64 = p.iter().map(|u| (*u as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = q.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let cs = dot / (na * nb).max(1e-30);
        if cs < 0.9 && std::env::var("LMX_DQROWS").is_ok() {
            println!("  row {k}: cos {cs:.4} norms {na:.4} vs {nb:.4} first {:?} vs {:?}", &p[..4.min(cols)], &q[..4.min(cols)]);
        }
        worst = worst.min(cs);
        sum += cs;
    }
    let ra: f64 = x.iter().map(|u| (*u as f64).powi(2)).sum::<f64>().sqrt();
    let rb: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
    println!("{name}: {ta} vs {tb} · {take} rows · mean cos {:.4} · worst {:.4} · norm ratio {:.3}", sum / take as f64, worst, rb / ra.max(1e-30));
    Ok(())
}