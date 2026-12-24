use crate::json::Json;
use crate::os;
use ash::vk;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, Once};
use std::time::Instant;

#[derive(Clone, Default)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub discrete: bool,
    pub integrated: bool,
    pub api_version: String,
    pub driver: String,
    pub vram_bytes: u64,
    pub vram_budget_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    pub resizable_bar: bool,
    pub max_alloc_bytes: u64,
    pub subgroup_size: u32,
    pub int8_dot_accel: bool,
    pub int8_packed_mixed_accel: bool,
    pub coop_matrix_ext: bool,
    pub memory_budget_ext: bool,
    pub external_host_memory_ext: bool,
    pub has_compute_only_queue: bool,
    pub has_transfer_only_queue: bool,
}

impl GpuInfo {
    pub fn vendor(&self) -> &'static str {
        match self.vendor_id {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            _ => "Other",
        }
    }

    pub fn coop_matrix_usable(&self) -> bool {
        match self.vendor_id {
            0x10DE => self.coop_matrix_ext,
            0x1002 => self.coop_matrix_ext && self.int8_packed_mixed_accel,
            _ => false,
        }
    }

    pub fn kernel_path(&self) -> &'static str {
        if self.coop_matrix_usable() {
            "coopmat+int8dot"
        } else if self.int8_dot_accel {
            "int8dot"
        } else {
            "fp16/fp32"
        }
    }

    pub fn backend_plan(&self) -> &'static str {
        match self.vendor_id {
            0x10DE => "Vulkan now; CUDA fast path planned",
            _ => "Vulkan",
        }
    }

    pub fn usable_vram_bytes(&self) -> u64 {
        let heap = self.vram_bytes;
        match (self.vram_budget_bytes, self.vram_used_bytes) {
            (Some(b), _) if b > 0 => b.min(heap),
            _ => heap.saturating_sub(1 << 30),
        }
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("index", self.index)
            .set("name", &self.name)
            .set("vendor", self.vendor())
            .set("vendor_id", self.vendor_id)
            .set("device_id", self.device_id)
            .set("discrete", self.discrete)
            .set("integrated", self.integrated)
            .set("vulkan", &self.api_version)
            .set("driver", &self.driver)
            .set("vram_gb", self.vram_bytes as f64 / 1073741824.0)
            .set("vram_budget_gb", self.vram_budget_bytes.map(|b| b as f64 / 1073741824.0))
            .set("vram_used_gb", self.vram_used_bytes.map(|b| b as f64 / 1073741824.0))
            .set("usable_vram_gb", self.usable_vram_bytes() as f64 / 1073741824.0)
            .set("resizable_bar", self.resizable_bar)
            .set("max_alloc_gb", self.max_alloc_bytes as f64 / 1073741824.0)
            .set("subgroup_size", self.subgroup_size)
            .set("int8_dot_accel", self.int8_dot_accel)
            .set("int8_packed_mixed_accel", self.int8_packed_mixed_accel)
            .set("coop_matrix_ext", self.coop_matrix_ext)
            .set("coop_matrix_usable", self.coop_matrix_usable())
            .set("memory_budget_ext", self.memory_budget_ext)
            .set("external_host_memory_ext", self.external_host_memory_ext)
            .set("compute_queue", self.has_compute_only_queue)
            .set("transfer_queue", self.has_transfer_only_queue)
            .set("kernel_path", self.kernel_path())
            .set("backend", self.backend_plan())
            .set("active", selected_index() == Some(self.index))
    }
}

fn ver(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

fn cstr(r: Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    r.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default()
}

pub struct Vk {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub api: u32,
}

impl Vk {
    pub fn new() -> Result<Self, String> {
        let gipa = os::vulkan_get_instance_proc_addr().ok_or(if cfg!(windows) { "Vulkan loader (vulkan-1.dll) not found — update your GPU driver" } else if cfg!(target_os = "macos") { "Vulkan (MoltenVK) not found — reinstall LocalMaxxer or run: brew install molten-vk" } else { "Vulkan loader (libvulkan.so.1) not found — install your distro's Vulkan driver (e.g. mesa-vulkan-drivers)" })?;
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: std::mem::transmute::<*mut std::ffi::c_void, vk::PFN_vkGetInstanceProcAddr>(gipa),
            })
        };
        let inst_ver = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        if inst_ver < vk::API_VERSION_1_1 {
            return Err(format!("Vulkan {} is too old (need 1.1+)", ver(inst_ver)));
        }
        let api = inst_ver.min(vk::API_VERSION_1_3);
        let app = vk::ApplicationInfo::default()
            .application_name(c"LocalMaxxer")
            .application_version(1)
            .engine_name(c"lmx-engine")
            .engine_version(1)
            .api_version(api);
        let port = [c"VK_KHR_portability_enumeration".as_ptr()];
        let mut ci = vk::InstanceCreateInfo::default().application_info(&app);
        let has_port = cfg!(target_os = "macos")
            && unsafe { entry.enumerate_instance_extension_properties(None) }
                .map(|v| v.iter().any(|e| e.extension_name_as_c_str().map(|n| n == c"VK_KHR_portability_enumeration").unwrap_or(false)))
                .unwrap_or(false);
        if has_port {
            ci = ci.enabled_extension_names(&port).flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance = unsafe { entry.create_instance(&ci, None) }.map_err(|e| format!("vkCreateInstance failed: {e}"))?;
        Ok(Vk { _entry: entry, instance, api })
    }

    pub fn devices(&self) -> Vec<vk::PhysicalDevice> {
        unsafe { self.instance.enumerate_physical_devices() }.unwrap_or_default()
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

pub fn probe_device(vkc: &Vk, pd: vk::PhysicalDevice, index: usize) -> GpuInfo {
    let inst = &vkc.instance;
    let props = unsafe { inst.get_physical_device_properties(pd) };
    let exts = unsafe { inst.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    let has_ext = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));

    let mut g = GpuInfo {
        index,
        name: cstr(props.device_name_as_c_str()),
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
        integrated: props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        api_version: ver(props.api_version),
        coop_matrix_ext: has_ext(c"VK_KHR_cooperative_matrix"),
        memory_budget_ext: has_ext(c"VK_EXT_memory_budget"),
        external_host_memory_ext: has_ext(c"VK_EXT_external_memory_host"),
        ..Default::default()
    };

    let dev_api = props.api_version;
    if dev_api >= vk::API_VERSION_1_2 && vkc.api >= vk::API_VERSION_1_2 {
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let use13 = dev_api >= vk::API_VERSION_1_3 && vkc.api >= vk::API_VERSION_1_3;
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12);
            if use13 {
                p2 = p2.push_next(&mut p13);
            }
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        }
        g.subgroup_size = p11.subgroup_size;
        g.max_alloc_bytes = p11.max_memory_allocation_size;
        g.driver = format!("{} {}", cstr(p12.driver_name_as_c_str()), cstr(p12.driver_info_as_c_str())).trim().to_string();
        if use13 {
            g.int8_dot_accel = p13.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
                || p13.integer_dot_product8_bit_signed_accelerated == vk::TRUE;
            g.int8_packed_mixed_accel = p13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE;
        }
    }

    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mem = {
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default();
        if g.memory_budget_ext {
            mp2 = mp2.push_next(&mut budget);
        }
        unsafe { inst.get_physical_device_memory_properties2(pd, &mut mp2) };
        mp2.memory_properties
    };
    let mut vram_heap: Option<usize> = None;
    for i in 0..mem.memory_heap_count as usize {
        let h = mem.memory_heaps[i];
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && vram_heap.map(|j| h.size > mem.memory_heaps[j].size).unwrap_or(true) {
            vram_heap = Some(i);
        }
    }
    if let Some(h) = vram_heap {
        g.vram_bytes = mem.memory_heaps[h].size;
        if g.memory_budget_ext {
            g.vram_budget_bytes = Some(budget.heap_budget[h]);
            g.vram_used_bytes = Some(budget.heap_usage[h]);
        }
    }
    g.resizable_bar = (0..mem.memory_type_count as usize).any(|t| {
        let mt = mem.memory_types[t];
        mt.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)
            && mem.memory_heaps[mt.heap_index as usize].size > (1u64 << 30)
    });

    let fams = unsafe { inst.get_physical_device_queue_family_properties(pd) };
    g.has_compute_only_queue = fams.iter().any(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS));
    g.has_transfer_only_queue = fams
        .iter()
        .any(|f| f.queue_flags.contains(vk::QueueFlags::TRANSFER) && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
    g
}

pub fn process_vram_usage(gpu_index: usize) -> Option<u64> {
    let vkc = Vk::new().ok()?;
    let pd = *vkc.devices().get(gpu_index)?;
    let inst = &vkc.instance;
    let exts = unsafe { inst.enumerate_device_extension_properties(pd) }.ok()?;
    if !exts.iter().any(|e| e.extension_name_as_c_str().map(|n| n == c"VK_EXT_memory_budget").unwrap_or(false)) {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mem = {
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { inst.get_physical_device_memory_properties2(pd, &mut mp2) };
        mp2.memory_properties
    };
    let heap = (0..mem.memory_heap_count as usize)
        .filter(|&i| mem.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|&i| mem.memory_heaps[i].size)?;
    Some(budget.heap_usage[heap])
}

// Compute-queue activity and model-swap counters, read by `status()` for the UI.
// Process-wide and monotonic: reading never resets anything, so the stderr
// `take_stats` lines keep their existing behavior.
static COMPUTE_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static COMPUTE_SUBMITS: AtomicU64 = AtomicU64::new(0);
static LAST_COMPUTE_END_MS: AtomicU64 = AtomicU64::new(0);
static SWAP_HITS: AtomicU64 = AtomicU64::new(0);
static SWAP_MISSES: AtomicU64 = AtomicU64::new(0);
static SWAPS: AtomicU64 = AtomicU64::new(0);

// "Active" stays true this long after the last compute submit ends, so a
// UI poll every couple of seconds still sees short bursts.
const ACTIVE_WINDOW_MS: u64 = 1500;

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

fn epoch() -> Instant {
    *EPOCH
}

/// Hold one of these across a compute submit and its fence wait.
pub struct ComputeBusy(());

pub fn compute_busy() -> ComputeBusy {
    COMPUTE_INFLIGHT.fetch_add(1, Ordering::SeqCst);
    COMPUTE_SUBMITS.fetch_add(1, Ordering::SeqCst);
    ComputeBusy(())
}

impl Drop for ComputeBusy {
    fn drop(&mut self) {
        LAST_COMPUTE_END_MS.store(epoch().elapsed().as_millis() as u64, Ordering::SeqCst);
        COMPUTE_INFLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Add cumulative model-swap deltas. Call where the cache hit/miss/swap counters are incremented.
pub fn note_swaps(hits: u64, misses: u64, swaps: u64) {
    SWAP_HITS.fetch_add(hits, Ordering::SeqCst);
    SWAP_MISSES.fetch_add(misses, Ordering::SeqCst);
    SWAPS.fetch_add(swaps, Ordering::SeqCst);
}

#[derive(Clone, Default)]
pub struct GpuStatus {
    pub active: bool,
    pub inflight: u64,
    pub submits: u64,
    pub idle_ms: Option<u64>,
    pub gpu_name: Option<String>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub swap_hits: u64,
    pub swap_misses: u64,
    pub swaps: u64,
}

/// Snapshot for the UI. `gpu` is the primary device; VRAM usage is read from it.
pub fn status(gpu: Option<&GpuInfo>) -> GpuStatus {
    let inflight = COMPUTE_INFLIGHT.load(Ordering::SeqCst);
    let submits = COMPUTE_SUBMITS.load(Ordering::SeqCst);
    let now_ms = epoch().elapsed().as_millis() as u64;
    let idle_ms = match submits {
        0 => None,
        _ if inflight > 0 => Some(0),
        _ => Some(now_ms.saturating_sub(LAST_COMPUTE_END_MS.load(Ordering::SeqCst))),
    };
    GpuStatus {
        active: inflight > 0 || idle_ms.is_some_and(|ms| ms < ACTIVE_WINDOW_MS),
        inflight,
        submits,
        idle_ms,
        gpu_name: gpu.map(|g| g.name.clone()),
        vram_used_bytes: gpu.and_then(|g| process_vram_usage(g.index)),
        vram_total_bytes: gpu.map(|g| g.vram_bytes),
        swap_hits: SWAP_HITS.load(Ordering::SeqCst),
        swap_misses: SWAP_MISSES.load(Ordering::SeqCst),
        swaps: SWAPS.load(Ordering::SeqCst),
    }
}

const VK_SCOPE: &str = "vulkan";
static PROBE_LOG: Once = Once::new();
static SELECTED: Mutex<Option<Selection>> = Mutex::new(None);

/// The adapter Vulkan work is routed to, plus why it was chosen.
#[derive(Clone)]
pub struct Selection {
    pub index: usize,
    pub name: String,
    pub reason: String,
}

pub fn selection() -> Option<Selection> {
    SELECTED.lock().ok().and_then(|g| g.clone())
}

pub fn selected_index() -> Option<usize> {
    selection().map(|s| s.index)
}

pub fn selected_name() -> Option<String> {
    selection().map(|s| s.name)
}

fn set_selection(index: usize, name: &str, reason: &str) {
    if let Ok(mut g) = SELECTED.lock() {
        *g = Some(Selection { index, name: name.to_string(), reason: reason.to_string() });
    }
}

fn kind(g: &GpuInfo) -> &'static str {
    if g.discrete {
        "discrete"
    } else if g.integrated {
        "integrated"
    } else {
        "other"
    }
}

fn pick_reason(g: &GpuInfo) -> &'static str {
    if g.discrete {
        "discrete GPU preferred over integrated/other devices"
    } else if g.integrated {
        "no discrete GPU; integrated GPU is the best remaining candidate"
    } else {
        "no discrete or integrated GPU; other device type used"
    }
}

/// Preference order over enumerated devices (indices into `gpus`): discrete, then integrated,
/// then other; ties broken by larger VRAM, then by enumeration order (stable sort).
fn preference_order(gpus: &[GpuInfo]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..gpus.len()).collect();
    idx.sort_by_key(|&i| {
        let g = &gpus[i];
        let rank: u8 = if g.discrete {
            0
        } else if g.integrated {
            1
        } else {
            2
        };
        (rank, std::cmp::Reverse(g.vram_bytes))
    });
    idx
}

fn log_candidates(gpus: &[GpuInfo]) {
    if gpus.is_empty() {
        crate::diaglog::log("warn", VK_SCOPE, "no Vulkan physical devices enumerated", Json::Null);
        return;
    }
    for g in gpus {
        crate::diaglog::log(
            "info",
            VK_SCOPE,
            format!("candidate #{} {} [{}] vram {:.1} GiB driver {}", g.index, g.name, kind(g), g.vram_bytes as f64 / 1073741824.0, g.driver),
            Json::Null,
        );
    }
    let top = &gpus[0];
    crate::diaglog::log("info", VK_SCOPE, format!("selected #{} {}: {}", top.index, top.name, pick_reason(top)), Json::Null);
}

pub fn probe() -> Result<Vec<GpuInfo>, String> {
    let vkc = Vk::new().map_err(|e| {
        crate::diaglog::log("warn", VK_SCOPE, format!("Vulkan init failed: {e}"), Json::Null);
        e
    })?;
    let probed: Vec<GpuInfo> = vkc.devices().into_iter().enumerate().map(|(i, pd)| probe_device(&vkc, pd, i)).collect();
    let order = preference_order(&probed);
    let gpus: Vec<GpuInfo> = order.into_iter().map(|i| probed[i].clone()).collect();
    PROBE_LOG.call_once(|| log_candidates(&gpus));
    if selection().is_none() {
        if let Some(top) = gpus.first() {
            set_selection(top.index, &top.name, pick_reason(top));
        }
    }
    Ok(gpus)
}

#[derive(Clone, Default)]
pub struct GpuBench {
    pub vram_copy_gbs: f64,
    pub vram_bw_gbs: f64,
    pub h2d_gbs: f64,
    pub d2h_gbs: f64,
    pub h2d_queue: &'static str,
    pub buffer_mb: u64,
    pub device_index: usize,
    pub device_name: String,
}

impl GpuBench {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .set("vram_bw_gbs", self.vram_bw_gbs)
            .set("vram_copy_gbs", self.vram_copy_gbs)
            .set("h2d_gbs", self.h2d_gbs)
            .set("d2h_gbs", self.d2h_gbs)
            .set("h2d_queue", self.h2d_queue)
            .set("buffer_mb", self.buffer_mb)
            .set("device_index", self.device_index)
            .set("device", &self.device_name)
    }
}

struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
}

fn find_mem_type(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags) -> Option<u32> {
    let pick = |avoid: vk::MemoryPropertyFlags| {
        (0..mem.memory_type_count).find(|&i| {
            let f = mem.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
        })
    };
    pick(avoid).or_else(|| pick(vk::MemoryPropertyFlags::empty()))
}

/// Smallest buffer the bench retries down to after an allocation failure.
const MIN_BENCH_MB: u64 = 2;

/// Why one bench attempt on a device failed. Only `Alloc` triggers a smaller-buffer retry.
enum DevErr {
    Create(String),
    Alloc(String),
    Run(String),
}

impl From<String> for DevErr {
    fn from(e: String) -> Self {
        DevErr::Run(e)
    }
}

impl From<&str> for DevErr {
    fn from(e: &str) -> Self {
        DevErr::Run(e.to_string())
    }
}

impl DevErr {
    fn msg(&self) -> &str {
        match self {
            DevErr::Create(m) | DevErr::Alloc(m) | DevErr::Run(m) => m.as_str(),
        }
    }
}

pub fn bench(vkc: &Vk, gpu_index: usize, max_buffer_mb: u64) -> Result<GpuBench, String> {
    let inst = &vkc.instance;
    let pds = vkc.devices();
    if gpu_index >= pds.len() {
        return Err("GPU index out of range".into());
    }
    let infos: Vec<GpuInfo> = pds.iter().enumerate().map(|(i, &pd)| probe_device(vkc, pd, i)).collect();
    // Requested device first, then the remaining devices in preference order (discrete > integrated > other).
    let mut order = vec![gpu_index];
    order.extend(preference_order(&infos).into_iter().filter(|&i| i != gpu_index));
    let listing: Vec<String> = order.iter().map(|&i| format!("#{i} {}", infos[i].name)).collect();
    crate::diaglog::log("info", VK_SCOPE, format!("bench device order: {}", listing.join(" > ")), Json::Null);

    let mut failures: Vec<String> = Vec::new();
    for &i in &order {
        let name = infos[i].name.clone();
        let mut mb = max_buffer_mb.clamp(MIN_BENCH_MB, 512);
        loop {
            match run_on_device(inst, pds[i], i, &name, mb) {
                Ok(b) => {
                    let reason = if i == gpu_index { "requested device passed bench" } else { "fallback: earlier device failed to create or run" };
                    set_selection(i, &name, reason);
                    crate::diaglog::log("info", VK_SCOPE, format!("bench ok on #{i} {name} with {} MiB buffers ({reason})", b.buffer_mb), Json::Null);
                    return Ok(b);
                }
                Err(DevErr::Alloc(m)) if mb > MIN_BENCH_MB => {
                    let next = (mb / 2).max(MIN_BENCH_MB);
                    crate::diaglog::log("warn", VK_SCOPE, format!("allocation of {mb} MiB failed on #{i} {name}; retrying with {next} MiB: {m}"), Json::Null);
                    mb = next;
                }
                Err(e) => {
                    crate::diaglog::log("warn", VK_SCOPE, format!("bench failed on #{i} {name} at {mb} MiB: {}", e.msg()), Json::Null);
                    failures.push(format!("#{i} {name}: {}", e.msg()));
                    break;
                }
            }
        }
    }
    Err(format!("no Vulkan device could run the bench: {}", failures.join("; ")))
}

fn run_on_device(inst: &ash::Instance, pd: vk::PhysicalDevice, index: usize, name: &str, buf_mb: u64) -> Result<GpuBench, DevErr> {
    let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
    let fams = unsafe { inst.get_physical_device_queue_family_properties(pd) };

    let comp = fams
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .or_else(|| fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .ok_or("no compute queue")? as u32;
    let xfer = fams
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::TRANSFER) && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
        .map(|i| i as u32);

    let prio = [1.0f32];
    let mut qcis = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(comp).queue_priorities(&prio)];
    if let Some(x) = xfer {
        qcis.push(vk::DeviceQueueCreateInfo::default().queue_family_index(x).queue_priorities(&prio));
    }
    let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qcis);
    let dev = unsafe { inst.create_device(pd, &dci, None) }.map_err(|e| DevErr::Create(format!("vkCreateDevice failed: {e}")))?;

    let result = (|| -> Result<GpuBench, DevErr> {
        let families: Vec<u32> = std::iter::once(comp).chain(xfer).collect();
        let size: u64 = buf_mb.clamp(MIN_BENCH_MB, 512) << 20;

        let make = |props: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags| -> Result<Buf, DevErr> {
            let mut bci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
            bci = if families.len() > 1 {
                bci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families)
            } else {
                bci.sharing_mode(vk::SharingMode::EXCLUSIVE)
            };
            let buf = unsafe { dev.create_buffer(&bci, None) }.map_err(|e| format!("create_buffer: {e}"))?;
            let req = unsafe { dev.get_buffer_memory_requirements(buf) };
            let ti = find_mem_type(&mem, req.memory_type_bits, props, avoid).ok_or("no suitable memory type")?;
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti);
            let m = match unsafe { dev.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { dev.destroy_buffer(buf, None) };
                    return Err(DevErr::Alloc(format!("allocate_memory ({} MB) on #{index} {name}: {e}", size >> 20)));
                }
            };
            unsafe { dev.bind_buffer_memory(buf, m, 0) }.map_err(|e| format!("bind_buffer_memory: {e}"))?;
            Ok(Buf { buf, mem: m })
        };

        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let a = make(local, vk::MemoryPropertyFlags::HOST_VISIBLE)?;
        let b = make(local, vk::MemoryPropertyFlags::HOST_VISIBLE)?;
        let s = make(host, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let bufs = [&a, &b, &s];

        unsafe {
            let p = dev.map_memory(s.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| format!("map_memory: {e}"))? as *mut u64;
            for i in 0..(size / 8) as usize {
                *p.add(i) = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            dev.unmap_memory(s.mem);
        }

        let run = |family: u32, src: vk::Buffer, dst: vk::Buffer, reps: u32| -> Result<f64, String> {
            unsafe {
                let q = dev.get_device_queue(family, 0);
                let pool = dev
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
                    .map_err(|e| format!("command pool: {e}"))?;
                let cb = dev
                    .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
                    .map_err(|e| format!("command buffer: {e}"))?[0];
                let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
                dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .map_err(|e| format!("begin: {e}"))?;
                let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size }];
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
                for _ in 0..reps {
                    dev.cmd_copy_buffer(cb, src, dst, &region);
                    dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &barrier, &[], &[]);
                }
                dev.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
                let cbs = [cb];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                let t0 = Instant::now();
                dev.queue_submit(q, &submit, fence).map_err(|e| format!("submit: {e}"))?;
                dev.wait_for_fences(&[fence], true, 30_000_000_000).map_err(|e| format!("wait: {e}"))?;
                let secs = t0.elapsed().as_secs_f64();
                dev.destroy_fence(fence, None);
                dev.destroy_command_pool(pool, None);
                Ok(secs)
            }
        };

        let gbs = |bytes: f64, secs: f64| if secs > 0.0 { bytes / secs / 1e9 } else { 0.0 };
        let up_family = xfer.unwrap_or(comp);

        run(comp, s.buf, a.buf, 1)?;
        run(comp, a.buf, b.buf, 1)?;

        let reps_local = 8;
        let mut vram_copy = 0.0f64;
        for _ in 0..2 {
            let t = run(comp, a.buf, b.buf, reps_local)?;
            vram_copy = vram_copy.max(gbs((size * reps_local as u64) as f64, t));
        }
        let mut h2d = 0.0f64;
        let mut d2h = 0.0f64;
        for _ in 0..2 {
            h2d = h2d.max(gbs((size * 2) as f64, run(up_family, s.buf, a.buf, 2)?));
            d2h = d2h.max(gbs((size * 2) as f64, run(up_family, b.buf, s.buf, 2)?));
        }

        unsafe {
            dev.device_wait_idle().ok();
            for bb in bufs {
                dev.destroy_buffer(bb.buf, None);
                dev.free_memory(bb.mem, None);
            }
        }
        Ok(GpuBench {
            vram_copy_gbs: vram_copy,
            vram_bw_gbs: vram_copy * 2.0,
            h2d_gbs: h2d,
            d2h_gbs: d2h,
            h2d_queue: if xfer.is_some() { "dma" } else { "compute" },
            buffer_mb: size >> 20,
            device_index: index,
            device_name: name.to_string(),
        })
    })();
    unsafe { dev.destroy_device(None) };

    result
}
