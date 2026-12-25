use crate::hw::gpu::Vk;
use ash::vk;
use std::collections::HashMap;

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

pub struct Buf {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub addr: u64,
    pub ptr: *mut u8,
    pub size: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Mem {
    Device,
    Upload,
    Readback,
    Mailbox,
    /// Host-visible, non-device-local memory (system heap). Slower than VRAM, faster than CPU streaming.
    Shared,
}

impl Mem {
    fn label(self) -> &'static str {
        match self {
            Mem::Device => "device-local",
            Mem::Upload => "upload (host-visible)",
            Mem::Readback => "readback (host-visible)",
            Mem::Mailbox => "mailbox (host-visible)",
            Mem::Shared => "shared heap (host-visible, non-device-local)",
        }
    }
}

const ARENA_CHUNK: u64 = 1 << 30;
const STAGING: u64 = 64 << 20;

/// Diaglog scope for every device-allocation failure and split: `vulkan_alloc`.
pub const VK_ALLOC_SCOPE: &str = "vulkan_alloc";
/// Env knob: cap on total device-local allocations, in MiB. Unset, empty, 0, or unparseable means auto (no cap).
pub const VRAM_CAP_ENV: &str = "LMX_VRAM_CAP_MB";
static VRAM_CAP: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| match std::env::var(VRAM_CAP_ENV) {
    Err(_) => 0,
    Ok(v) if v.trim().is_empty() => 0,
    Ok(v) => match v.trim().parse::<u64>() {
        Ok(mb) => mb.saturating_mul(1 << 20),
        Err(_) => {
            crate::diaglog::log("warn", VK_ALLOC_SCOPE, format!("{VRAM_CAP_ENV}={v:?} is not a whole number of MiB; ignoring it (auto, no cap)"), crate::json::Json::Null);
            0
        }
    },
});

/// Device-local allocation cap in bytes from `LMX_VRAM_CAP_MB`; 0 means auto (no cap).
pub fn vram_cap_bytes() -> u64 {
    *VRAM_CAP
}

/// Env knob: `LMX_SHARED_HEAP=off` disables the shared-heap fallback for weight/expert buffers. Default on.
pub const SHARED_HEAP_ENV: &str = "LMX_SHARED_HEAP";
static SHARED_HEAP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| match std::env::var(SHARED_HEAP_ENV) {
    Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no" | "disable" | "disabled"),
    Err(_) => true,
});

/// Whether weight/expert buffers may fall back to the shared (host-visible, non-device-local) heap.
pub fn shared_heap_enabled() -> bool {
    *SHARED_HEAP
}

/// Memory types that are host-visible, host-coherent, and not device-local, as `(type index, heap index, heap bytes)`.
fn shared_heap_types(mem: &vk::PhysicalDeviceMemoryProperties) -> Vec<(u32, u32, u64)> {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    (0..mem.memory_type_count)
        .filter_map(|i| {
            let t = mem.memory_types[i as usize];
            let heap = mem.memory_heaps[t.heap_index as usize];
            let shared = t.property_flags.contains(want)
                && !t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            shared.then_some((i, t.heap_index, heap.size))
        })
        .collect()
}

/// Total bytes across device-local heaps.
fn device_local_bytes(mem: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    (0..mem.memory_heap_count as usize)
        .filter(|&h| mem.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| mem.memory_heaps[h].size)
        .sum()
}

/// Applies the knob to a discovered VRAM budget: `full` when auto, otherwise the smaller of the two.
/// Callers that size caches from a VRAM budget should pass their budget through this.
pub fn vram_budget_cap(full: u64) -> u64 {
    match vram_cap_bytes() {
        0 => full,
        c => full.min(c),
    }
}

/// Headroom kept free below the probed device-local budget (bytes).
const VRAM_CLAMP_MARGIN: u64 = 256 << 20;
/// Lowest usable planning budget after a clamp (bytes).
const VRAM_CLAMP_FLOOR: u64 = 256 << 20;
/// Heap usage (percent of heap size) at probe time above which the budget is clamped.
const VRAM_CLAMP_HIGH_PCT: u64 = 75;

/// Planning budget after clamping against live heap usage; 0 = no clamp was applied.
static CLAMPED_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Device indices whose vkCreateDevice returned VK_ERROR_INITIALIZATION_FAILED (-3); not retryable.
static DEAD_DEVICES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// The VRAM budget clamped against live heap usage at probe time, or `None` when no clamp applied.
/// runtime.rs reads this to size planning; it is never larger than the raw heap size.
pub fn clamped_vram_budget() -> Option<u64> {
    match CLAMPED_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        b => Some(b),
    }
}

/// Clamp math: when `used * 100 >= heap * VRAM_CLAMP_HIGH_PCT`, the budget is
/// `max(heap - used - VRAM_CLAMP_MARGIN, VRAM_CLAMP_FLOOR)`; otherwise no clamp (`None`).
pub fn clamp_vram_budget(heap: u64, used: u64) -> Option<u64> {
    if heap == 0 || used.saturating_mul(100) < heap.saturating_mul(VRAM_CLAMP_HIGH_PCT) {
        return None;
    }
    let free = heap.saturating_sub(used);
    Some(free.saturating_sub(VRAM_CLAMP_MARGIN).max(VRAM_CLAMP_FLOOR))
}

/// Whether a device index was marked dead (VK_ERROR_INITIALIZATION_FAILED) earlier in this process.
pub fn device_dead(index: usize) -> bool {
    DEAD_DEVICES.lock().map(|d| d.contains(&index)).unwrap_or(false)
}

fn mark_device_dead(index: usize) {
    if let Ok(mut d) = DEAD_DEVICES.lock() {
        if !d.contains(&index) {
            d.push(index);
        }
    }
}

/// Bitmask of device-local heap indices that hit `ERROR_OUT_OF_DEVICE_MEMORY` in this process.
/// When set and `shared_heap_enabled()`, subsequent allocations on that heap skip straight to
/// `Mem::Shared` if `device_pressure` indicates the device-local budget no longer has headroom.
static DEVICE_OOM_HEAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn device_oom_sticky(heap: u32) -> bool {
    heap < 64 && (DEVICE_OOM_HEAPS.load(std::sync::atomic::Ordering::Relaxed) & (1u64 << heap)) != 0
}

fn mark_device_oom_sticky(heap: u32) {
    if heap >= 64 || !shared_heap_enabled() {
        return;
    }
    let bit = 1u64 << heap;
    let prev = DEVICE_OOM_HEAPS.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
    if (prev & bit) == 0 {
        crate::diaglog::log(
            "info",
            VK_ALLOC_SCOPE,
            format!("shared_heap: device-local heap {heap} hit ERROR_OUT_OF_DEVICE_MEMORY; sticky fallback enabled for subsequent allocations on this heap"),
            crate::json::Json::obj().set("step", "shared_heap_sticky").set("heap", heap),
        );
    }
}

/// Probes the largest device-local heap via VK_EXT_memory_budget and clamps the planning budget when
/// heap usage is already high. Logs the clamp under VK_ALLOC_SCOPE.
fn probe_device_local_budget(inst: &ash::Instance, pd: vk::PhysicalDevice, mem: &vk::PhysicalDeviceMemoryProperties, budget_ext: bool, label: &str) {
    let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
    let Some((h, heap)) = heaps
        .iter()
        .enumerate()
        .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, h)| h.size)
    else {
        return;
    };
    if !budget_ext {
        return;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    {
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { inst.get_physical_device_memory_properties2(pd, &mut props2) };
    }
    let used = budget.heap_usage[h];
    if let Some(clamped) = clamp_vram_budget(heap.size, used) {
        CLAMPED_BUDGET.store(clamped, std::sync::atomic::Ordering::Relaxed);
        // Heap is already ~high at probe: pre-mark it sticky so allocs skip device-local
        // entirely. The OOM-then-fallback churn under WDDM pressure can trip DEVICE_LOST,
        // so we go straight to shared heap instead of ever touching device-local.
        mark_device_oom_sticky(h as u32);
        crate::diaglog::log(
            "warn",
            VK_ALLOC_SCOPE,
            format!(
                "planning VRAM budget clamped for {label}: heap {} of {:.2} MiB, in use {:.2} MiB at probe; budget {:.2} MiB = heap - used - {} MiB margin (floor {} MiB)",
                h,
                heap.size as f64 / 1048576.0,
                used as f64 / 1048576.0,
                clamped as f64 / 1048576.0,
                VRAM_CLAMP_MARGIN >> 20,
                VRAM_CLAMP_FLOOR >> 20
            ),
            crate::json::Json::obj().set("heap", h as u64).set("heap_bytes", heap.size).set("used_bytes", used).set("budget_bytes", clamped),
        );
    }
}

// Max-speed scheduling (tuner knob `max-speed`). It only changes how often the CPU waits on the GPU.
// It never changes which kernels run or what they read and write, so outputs are bit-identical.
// 0 = unset (fall back to the environment), 1 = forced off, 2 = forced on.
static SPEED_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static SPEED_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    let preset = std::env::var("LM_TUNE_PRESET").map(|v| v.eq_ignore_ascii_case("max-speed")).unwrap_or(false);
    preset || crate::tuner::env_knobs().max_speed
});
static SPEED_LOGGED: std::sync::Once = std::sync::Once::new();
const SPEED_SCOPE: &str = "speed";

/// Sets the max-speed scheduling mode from resolved knobs. Called by `tuner::apply_to_gpu`.
pub fn set_max_speed(on: bool) {
    SPEED_OVERRIDE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether max-speed scheduling is active: the resolved knob if one was set, else the environment.
pub fn max_speed_active() -> bool {
    match SPEED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *SPEED_ENV,
    }
}

/// Scheduling changes that max-speed applies on the Vulkan decode path, with their safety notes.
pub fn speed_changes() -> Vec<&'static str> {
    vec!["stage(): skip fence wait before writing an idle staging buffer; begin() still waits before recording, so GPU ordering is unchanged"]
}

/// Active decode-path settings for `check` and diagnostics.
pub fn decode_settings() -> crate::json::Json {
    let on = max_speed_active();
    let changes: Vec<crate::json::Json> = if on { speed_changes().into_iter().map(crate::json::Json::from).collect() } else { Vec::new() };
    crate::json::Json::obj()
        .set("route", "vulkan")
        .set("max_speed", on)
        .set("staging_mib", (STAGING >> 20) as f64)
        .set("stage_pre_wait", if on { "elided" } else { "fence wait" })
        .set("sync_all_barriers", std::env::var("LMX_SYNC").is_ok())
        .set("submit", "submit_wait per decode step; submit_flip double-buffer available")
        .set("changes", changes)
}

/// Logs once per process, under scope `speed`, that max-speed engaged on a Vulkan device.
fn announce_speed(device: &str) {
    if !max_speed_active() {
        return;
    }
    SPEED_LOGGED.call_once(|| {
        crate::diaglog::log("info", SPEED_SCOPE, format!("max-speed engaged on Vulkan device {device}: {}", speed_changes().join("; ")), decode_settings());
    });
}

pub struct Gpu {
    pub dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    alt: (vk::CommandBuffer, vk::Fence, bool),
    slot: usize,
    mem: vk::PhysicalDeviceMemoryProperties,
    layout: vk::PipelineLayout,
    pipes: HashMap<&'static str, vk::Pipeline>,
    staging: Option<Buf>,
    owned: Vec<Buf>,
    arena: Vec<(u64, u64, u64)>,
    shared_arena: Vec<(u64, u64, u64)>,
    pub name: String,
    pub vram_used: u64,
    recording: bool,
    pending: bool,
    stage_used: u64,
    pub t_submit: f64,
    pub t_fence: f64,
    sync_all: bool,
    pub coherent_amd: bool,
    pub dot8: bool,
    prof: Option<Prof>,
    pub mm_part: u64,
    pub mvi_q: u64,
    pub mvi_d: u64,
    pub mvi_s: u64,
    pub mvi_next: u64,
    tag: Option<&'static str>,
    _vkc: Vk,
}

struct Prof {
    pool: vk::QueryPool,
    cap: u32,
    period_ns: f64,
    names: Vec<&'static str>,
    totals: HashMap<&'static str, (f64, u64)>,
}

#[derive(Default)]
pub struct Push(Vec<u8>);

impl Push {
    pub fn new() -> Push {
        Push(Vec::with_capacity(64))
    }
    pub fn addr(mut self, a: u64) -> Push {
        while self.0.len() % 8 != 0 {
            self.0.push(0);
        }
        self.0.extend_from_slice(&a.to_le_bytes());
        self
    }
    pub fn u32(mut self, v: u32) -> Push {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(mut self, v: f32) -> Push {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

fn find_type(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags) -> Option<u32> {
    let pick = |avoid: vk::MemoryPropertyFlags| {
        (0..mem.memory_type_count).find(|&i| {
            let f = mem.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
        })
    };
    pick(avoid).or_else(|| pick(vk::MemoryPropertyFlags::empty()))
}

impl Gpu {
    pub fn new(index: usize) -> Result<Gpu, String> {
        if device_dead(index) {
            return Err(format!("GPU #{index} is marked DEAD earlier in this process (VK_ERROR_INITIALIZATION_FAILED is not retryable); skipping vkCreateDevice"));
        }
        if device_dead(usize::MAX) {
            return Err(format!("GPU #{index} skipped: a device-local OOM marked Vulkan residency DEAD earlier (WDDM budget unreliable)"));
        }
        let vkc = Vk::new().map_err(|e| format!("instance step failed before GPU #{index} was selected (Vulkan instance/loader): {e}"))?;
        let devices = vkc.devices();
        let pd = *devices.get(index).ok_or_else(|| format!("GPU #{index} not found: the Vulkan instance enumerates {} physical device(s)", devices.len()))?;
        let inst = &vkc.instance;
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let label = format!("device #{index} ({name})");
        let fams = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let qfam = fams
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or_else(|| format!("{label}: no compute queue family among {} queue families", fams.len()))? as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).storage_buffer8_bit_access(true).shader_int8(true);
        let core = vk::PhysicalDeviceFeatures::default().shader_int16(true);
        let exts = unsafe { inst.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let has_ext = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|c| c == n).unwrap_or(false));
        let coherent_amd = has_ext(vk::AMD_DEVICE_COHERENT_MEMORY_NAME);
        let budget_ext = has_ext(c"VK_EXT_memory_budget");
        let mut fcoh = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default().device_coherent_memory(true);
        let dot8 = {
            let mut q13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut qf = vk::PhysicalDeviceFeatures2::default().push_next(&mut q13);
            unsafe { inst.get_physical_device_features2(pd, &mut qf) };
            let _ = qf;
            q13.shader_integer_dot_product == vk::TRUE && props.api_version >= vk::make_api_version(0, 1, 3, 0) && std::env::var("LMX_NODOT8").is_err()
        };
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(true);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut f11).push_next(&mut f12);
        if dot8 {
            f2 = f2.push_next(&mut f13);
        }
        if coherent_amd {
            f2 = f2.push_next(&mut fcoh);
        }
        let mut ext_names = Vec::new();
        if coherent_amd {
            ext_names.push(vk::AMD_DEVICE_COHERENT_MEMORY_NAME.as_ptr());
        }
        if budget_ext {
            ext_names.push(c"VK_EXT_memory_budget".as_ptr());
        }
        if has_ext(c"VK_KHR_portability_subset") {
            ext_names.push(c"VK_KHR_portability_subset".as_ptr());
        }
        let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).push_next(&mut f2);
        if !ext_names.is_empty() {
            dci = dci.enabled_extension_names(&ext_names);
        }
        let n_ext = ext_names.len();
        let dev = match unsafe { inst.create_device(pd, &dci, None) } {
            Ok(d) => d,
            Err(e) => {
                let msg = format!("{label}: vkCreateDevice failed (instance ok; queue family {qfam}, {n_ext} device extension(s), dot8 {dot8}, coherent_amd {coherent_amd}): {e:?} (VkResult {})", e.as_raw());
                if e == vk::Result::ERROR_INITIALIZATION_FAILED {
                    mark_device_dead(index);
                    crate::diaglog::log(
                        "error",
                        VK_ALLOC_SCOPE,
                        format!("{label}: DEVICE DEAD: vkCreateDevice returned VK_ERROR_INITIALIZATION_FAILED (-3). This is not retryable; the device is marked dead and the fallback chain must move to the next device now."),
                        crate::json::Json::obj().set("device", index as u64).set("vk_result", e.as_raw() as i64).set("retryable", false),
                    );
                    return Err(format!("DEVICE DEAD (not retryable): {msg}"));
                }
                return Err(msg);
            }
        };
        let queue = unsafe { dev.get_device_queue(qfam, 0) };
        let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
        probe_device_local_budget(inst, pd, &mem, budget_ext, &label);
        let fail = |step: &str, e: vk::Result| format!("{label}: {step} failed after vkCreateDevice succeeded: {e:?} (VkResult {})", e.as_raw());
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.map_err(|e| fail("vkCreateCommandPool", e))?;
        let cbs = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2)) }.map_err(|e| fail("vkAllocateCommandBuffers", e))?;
        let cmd = cbs[0];
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| fail("vkCreateFence", e))?;
        let fence2 = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| fail("vkCreateFence (second)", e))?;
        let alt = (cbs[1], fence2, false);
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 128 }];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.map_err(|e| fail("vkCreatePipelineLayout", e))?;
        let mut g = Gpu { dev, queue, pool, cmd, fence, alt, slot: 0, mem, layout, pipes: HashMap::new(), staging: None, owned: Vec::new(), arena: Vec::new(), shared_arena: Vec::new(), name, vram_used: 0, recording: false, pending: false, stage_used: 0, t_submit: 0.0, t_fence: 0.0, sync_all: std::env::var("LMX_SYNC").is_ok(), coherent_amd, dot8, prof: None, mm_part: 0, mvi_q: 0, mvi_d: 0, mvi_s: 0, mvi_next: 0, tag: None, _vkc: vkc };
        g.log_shared_heap_types();
        if vram_cap_bytes() > 0 {
            crate::diaglog::log("info", VK_ALLOC_SCOPE, format!("{VRAM_CAP_ENV}={} MiB: device-local allocations capped for {label}", vram_cap_bytes() >> 20), crate::json::Json::Null);
        }
        g.staging = Some(g.alloc_raw(STAGING, Mem::Upload)?);
        g.mm_part = g.buffer(MM_PART)?.0;
        if std::env::var("LMX_PROF").is_ok() && fams[qfam as usize].timestamp_valid_bits > 0 {
            let cap = 65536u32;
            let pool = unsafe { g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap), None) }.map_err(|e| e.to_string())?;
            g.prof = Some(Prof { pool, cap, period_ns: props.limits.timestamp_period as f64, names: Vec::new(), totals: HashMap::new() });
        }
        for (n, spv) in [
            ("mv_q8", MV_Q8),
            ("mv_bf16", MV_BF16),
            ("mv_f32", MV_F32),
            ("rmsnorm", RMSNORM),
            ("ew", EW),
            ("hc_combine", HC_COMBINE),
            ("hc_write", HC_WRITE),
            ("conv_silu", CONV_SILU),
            ("l2norm_heads", L2NORM_HEADS),
            ("gdn_step", GDN_STEP),
            ("gated_norm", GATED_NORM),
            ("qk_rope", QK_ROPE),
            ("attn", ATTN),
            ("ple_gate", PLE_GATE),
            ("ple_conv", PLE_CONV),
            ("mv_q4k", MV_Q4K),
            ("mm", MM),
            ("moe_gu", MOE_GU),
            ("moe_down", MOE_DOWN),
            ("moe_combine", MOE_COMBINE),
            ("moe1_gu", MOE1_GU),
            ("moe1_down", MOE1_DOWN),
            ("moe1_gux", MOE1_GUX),
            ("moe1_dnx", MOE1_DNX),
            ("attn_dec", ATTN_DEC),
            ("attn_comb", ATTN_COMB),
            ("idx_prep", IDX_PREP),
            ("idx_pool", IDX_POOL),
            ("idx_blk", IDX_BLK),
            ("idx_score", IDX_SCORE),
            ("idx_topk", IDX_TOPK),
            ("route1", ROUTE1),
            ("headmv", HEADMV),
            ("mla_prep", MLA_PREP),
            ("attn_mla", ATTN_MLA),
            ("mvn", MVN),
            ("waitf", WAITF),
            ("mvr_q8", MVR_Q8),
            ("mvr_q8x", MVR_Q8X),
            ("mvr_q4k", MVR_Q4K),
            ("mvs_q8", MVS_Q8),
            ("mvs_q4k", MVS_Q4K),
            ("mvn4", MVN4),
            ("mvb_q8", MVB_Q8),
            ("t_gemm", T_GEMM),
            ("t_rms", T_RMS),
            ("t_colsum", T_COLSUM),
            ("t_attf", T_ATTF),
            ("t_attbq", T_ATTBQ),
            ("t_attbkv", T_ATTBKV),
            ("t_ew", T_EW),
            ("t_rope", T_ROPE),
            ("t_ce", T_CE),
            ("t_adam", T_ADAM),
            ("t_sumsq", T_SUMSQ),
            ("mvb_bf", MVB_BF),
            ("mvb_f32", MVB_F32),
            ("mvb_q4k", MVB_Q4K),
            ("mred", MRED),
            ("tap_cap", TAP_CAP),
            ("drope", DROPE),
            ("dattn", DATTN),
            ("dattn4", DATTN4),
            ("dconv", DCONV),
            ("dmax", DMAX),
            ("attn_gqa", ATTN_GQA),
            ("moen_gu", MOEN_GU),
            ("moen_down", MOEN_DOWN),
            ("wait1", WAIT1),
            ("moe_fin", MOE_FIN),
            ("q8rows", Q8ROWS),
        ] {
            g.add_pipeline(n, spv)?;
        }
        if g.dot8 && g.add_pipeline("moe_q8", MOE_Q8).is_err() {
            g.dot8 = false;
        }
        if g.dot8 && std::env::var("LMX_NOMVI").is_err() {
            for (n, spv) in [("mvi_l8", MVI_L8), ("mvi_l16", MVI_L16), ("mvi_l32", MVI_L32), ("mvi_l64", MVI_L64), ("mvi_l128", MVI_L128), ("mvi_l256", MVI_L256)] {
                g.add_pipeline(n, spv)?;
            }
            g.mvi_q = g.buffer(MVI_RING * MVI_SLOT)?.0;
            g.mvi_d = g.buffer(MVI_RING * 8 * 256 * 4)?.0;
            g.mvi_s = g.buffer(MVI_RING * 8 * 256 * 4)?.0;
        }
        announce_speed(&g.name);
        Ok(g)
    }

    pub fn add_pipeline(&mut self, name: &'static str, spv: &[u8]) -> Result<(), String> {
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        unsafe {
            let sm = self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| e.to_string())?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
            let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
            let res = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            self.dev.destroy_shader_module(sm, None);
            let p = res.map_err(|(_, e)| format!("pipeline {name}: {e}"))?[0];
            self.pipes.insert(name, p);
        }
        Ok(())
    }

    /// Creates one buffer and binds device memory to it, without dead-marking or falling back.
    /// Returns `Err((msg, true))` when `vkAllocateMemory` failed with `ERROR_OUT_OF_DEVICE_MEMORY`
    /// on a device-local allocation.
    fn alloc_raw_inner(&mut self, size: u64, kind: Mem) -> Result<Buf, (String, bool)> {
        let host = kind != Mem::Device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let bci = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { self.dev.create_buffer(&bci, None) }.map_err(|e| (self.alloc_fail(kind, size, "vkCreateBuffer", Some(e), None, 0), false))?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let Some(ti) = self.memory_type_for(kind, req.memory_type_bits) else {
            unsafe { self.dev.destroy_buffer(buf, None) };
            let msg = format!("no memory type for {size} B {} buffer (memory_type_bits {:#x})", kind.label(), req.memory_type_bits);
            crate::diaglog::log("error", VK_ALLOC_SCOPE, msg.clone(), crate::json::Json::obj().set("step", "memory type selection").set("kind", kind.label()).set("requested_bytes", size).set("memory_type_bits", req.memory_type_bits));
            return Err((msg, false));
        };
        let aligned = req.size;
        let cap = vram_cap_bytes();
        if !host && cap > 0 && self.vram_used.saturating_add(aligned) > cap {
            unsafe { self.dev.destroy_buffer(buf, None) };
            return Err((self.alloc_fail(kind, size, "LMX_VRAM_CAP_MB pre-check", None, Some(ti), aligned), false));
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(aligned).memory_type_index(ti).push_next(&mut flags);
        let mem = match unsafe { self.dev.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.dev.destroy_buffer(buf, None) };
                let oom = e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY && !host;
                return Err((self.alloc_fail(kind, size, "vkAllocateMemory", Some(e), Some(ti), aligned), oom));
            }
        };
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buf, mem, 0) } {
            unsafe {
                self.dev.free_memory(mem, None);
                self.dev.destroy_buffer(buf, None);
            }
            return Err((self.alloc_fail(kind, size, "vkBindBufferMemory", Some(e), Some(ti), aligned), false));
        }
        let addr = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let ptr = if host {
            match unsafe { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    unsafe {
                        self.dev.free_memory(mem, None);
                        self.dev.destroy_buffer(buf, None);
                    }
                    return Err((self.alloc_fail(kind, size, "vkMapMemory", Some(e), Some(ti), aligned), false));
                }
            }
        } else {
            std::ptr::null_mut()
        };
        if !host {
            self.vram_used += aligned;
        }
        Ok(Buf { buf, mem, addr, ptr, size })
    }

    /// Creates one buffer and binds device memory to it. Every failing step is logged under `vulkan_alloc`
    /// with its VkResult, allocation kind, size and heap. On a device-local OOM, attempts a shared-heap
    /// (host-visible, non-device-local) allocation before marking the device DEAD (unless `LMX_SHARED_HEAP=off`).
    /// The error text always contains "allocate", which the load ladder in runtime.rs matches to retry.
    fn alloc_raw(&mut self, size: u64, kind: Mem) -> Result<Buf, String> {
        if kind == Mem::Device && self.should_skip_device_alloc(size) {
            return self.alloc_shared_sticky(size);
        }
        match self.alloc_raw_inner(size, kind) {
            Ok(b) => Ok(b),
            Err((e, true)) => self.shared_fallback_or_die(size, e),
            Err((e, false)) => Err(e),
        }
    }

    /// Allocates directly on `Mem::Shared` after a sticky device-local OOM, keeping the
    /// per-allocation `shared_heap_fallback_ok` log without retrying the failing device-local call.
    fn alloc_shared_sticky(&mut self, size: u64) -> Result<Buf, String> {
        match self.alloc_raw_inner(size, Mem::Shared) {
            Ok(b) => {
                crate::diaglog::log(
                    "info",
                    VK_ALLOC_SCOPE,
                    format!("shared_heap: fallback succeeded for {:.1} MiB ({size} B) buffer; device stays alive", size as f64 / 1048576.0),
                    crate::json::Json::obj().set("step", "shared_heap_fallback_ok").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used),
                );
                Ok(b)
            }
            Err((shared_err, _)) => {
                mark_device_dead(usize::MAX);
                crate::diaglog::log(
                    "error",
                    VK_ALLOC_SCOPE,
                    format!("device-local allocation skipped after prior OOM at {:.1} MiB ({size} B) and shared-heap fallback failed while {} MiB reported in use — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                    crate::json::Json::obj().set("step", "shared_heap_fallback_failed").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used).set("shared_error", shared_err.clone()),
                );
                Err(format!("cannot allocate {size} B (device-local skipped after prior OOM); shared-heap fallback also failed: {shared_err}"))
            }
        }
    }

    /// On a device-local OOM for a direct buffer allocation, try `Mem::Shared` first and only mark
    /// the device DEAD if shared-heap fallback is disabled, unavailable, or also fails.
    fn shared_fallback_or_die(&mut self, size: u64, dev_err: String) -> Result<Buf, String> {
        if !shared_heap_enabled() {
            mark_device_dead(usize::MAX);
            crate::diaglog::log(
                "error",
                VK_ALLOC_SCOPE,
                format!("device-local OOM at {:.1} MiB ({size} B) while {} MiB reported in use; shared-heap fallback disabled by {SHARED_HEAP_ENV}=off — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                crate::json::Json::obj().set("step", "shared_heap_disabled").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used),
            );
            return Err(dev_err);
        }
        if self.shared_type_index().is_none() {
            mark_device_dead(usize::MAX);
            crate::diaglog::log(
                "error",
                VK_ALLOC_SCOPE,
                format!("device-local OOM at {:.1} MiB ({size} B) while {} MiB reported in use; no host-visible non-device-local memory type — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                crate::json::Json::obj().set("step", "shared_heap_unavailable").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used),
            );
            return Err(dev_err);
        }
        if let Some(heap) = self.device_heap_index() {
            mark_device_oom_sticky(heap);
        }
        crate::diaglog::log(
            "warn",
            VK_ALLOC_SCOPE,
            format!("shared_heap: device-local OOM at {:.1} MiB ({size} B); attempting host-visible non-device-local fallback before marking device DEAD", size as f64 / 1048576.0),
            crate::json::Json::obj().set("step", "shared_heap_fallback").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used),
        );
        match self.alloc_raw_inner(size, Mem::Shared) {
            Ok(b) => {
                crate::diaglog::log(
                    "info",
                    VK_ALLOC_SCOPE,
                    format!("shared_heap: fallback succeeded for {:.1} MiB ({size} B) buffer; device stays alive", size as f64 / 1048576.0),
                    crate::json::Json::obj().set("step", "shared_heap_fallback_ok").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used),
                );
                Ok(b)
            }
            Err((shared_err, _)) => {
                mark_device_dead(usize::MAX);
                crate::diaglog::log(
                    "error",
                    VK_ALLOC_SCOPE,
                    format!("device-local OOM at {:.1} MiB ({size} B) and shared-heap fallback failed while {} MiB reported in use — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                    crate::json::Json::obj().set("step", "shared_heap_fallback_failed").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used).set("shared_error", shared_err.clone()),
                );
                Err(format!("{dev_err}; shared-heap fallback also failed: {shared_err}"))
            }
        }
    }

    /// Picks the memory type for an allocation kind (same preference order as before).
    fn memory_type_for(&self, kind: Mem, bits: u32) -> Option<u32> {
        let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        match kind {
            Mem::Device => find_type(&self.mem, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE),
            Mem::Upload => find_type(&self.mem, bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL),
            Mem::Mailbox => find_type(&self.mem, bits, coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .filter(|&i| self.coherent_amd && self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD | vk::MemoryPropertyFlags::HOST_CACHED))
                .or_else(|| find_type(&self.mem, bits, coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD, vk::MemoryPropertyFlags::DEVICE_LOCAL).filter(|&i| self.coherent_amd && self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD)))
                .or_else(|| find_type(&self.mem, bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
            Mem::Shared => shared_heap_types(&self.mem)
                .into_iter()
                .find(|(i, _, _)| bits & (1 << i) != 0)
                .map(|(i, _, _)| i),
            Mem::Readback => find_type(&self.mem, bits, coherent | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .filter(|&i| self.mem.memory_types[i as usize].property_flags.contains(coherent | vk::MemoryPropertyFlags::HOST_CACHED))
                .or_else(|| find_type(&self.mem, bits, coherent, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
        }
    }

    /// Logs one failed allocation step under `vulkan_alloc` (level error) and returns the error text.
    /// `res` is the VkResult when a Vulkan call failed; `ty` is the memory type index when one was chosen.
    fn alloc_fail(&self, kind: Mem, size: u64, step: &str, res: Option<vk::Result>, ty: Option<u32>, aligned: u64) -> String {
        let heap = ty.map(|t| self.mem.memory_types[t as usize].heap_index);
        let heap_bytes = heap.map_or(0, |h| self.mem.memory_heaps[h as usize].size);
        let cap = vram_cap_bytes();
        let vk_part = match res {
            Some(r) => format!("VkResult {} ({r:?})", r.as_raw()),
            None => "no VkResult (rejected before vkAllocateMemory)".to_string(),
        };
        let cap_txt = if cap == 0 { "auto".to_string() } else { format!("{} MiB", cap >> 20) };
        let msg = format!(
            "allocate {:.2} MiB ({size} B, aligned {aligned} B, {} memory) failed at {step}: {vk_part}; memory type {}, heap {} of {:.2} MiB; device in use {:.2} MiB; {VRAM_CAP_ENV} {cap_txt}",
            size as f64 / 1048576.0,
            kind.label(),
            ty.map_or("n/a".to_string(), |t| t.to_string()),
            heap.map_or("n/a".to_string(), |h| h.to_string()),
            heap_bytes as f64 / 1048576.0,
            self.vram_used as f64 / 1048576.0,
        );
        let detail = crate::json::Json::obj()
            .set("step", step)
            .set("kind", kind.label())
            .set("requested_bytes", size)
            .set("aligned_bytes", aligned)
            .set("vk_result", res.map_or("none".to_string(), |r| format!("{r:?}")))
            .set("vk_result_code", res.map_or(crate::json::Json::Null, |r| crate::json::Json::from(r.as_raw())))
            .set("memory_type", ty.map_or(crate::json::Json::Null, |t| crate::json::Json::from(t)))
            .set("heap", heap.map_or(crate::json::Json::Null, |h| crate::json::Json::from(h)))
            .set("heap_bytes", heap_bytes)
            .set("device_in_use_bytes", self.vram_used)
            .set("cap_bytes", cap);
        crate::diaglog::log("error", VK_ALLOC_SCOPE, msg.clone(), detail);
        msg
    }

    /// Chunk allocation with halving fallback: when `want` does not fit, retry with half the size,
    /// recursively, never below `floor` (the request itself, since a smaller chunk could not hold it).
    /// Uses `alloc_raw_inner` so device-local OOMs do not dead-mark or grab oversized shared chunks
    /// while smaller device-local chunks may still fit.
    fn alloc_split(&mut self, kind: Mem, want: u64, floor: u64) -> Result<(Buf, u64), (String, bool)> {
        match self.alloc_raw_inner(want, kind) {
            Ok(b) => Ok((b, want)),
            Err((e, _)) if want > floor && e.contains("allocate") => {
                let next = (want / 2).max(floor);
                crate::diaglog::log(
                    "warn",
                    VK_ALLOC_SCOPE,
                    format!("{want} B chunk did not fit; splitting to {next} B (floor {floor} B)"),
                    crate::json::Json::obj().set("from_bytes", want).set("to_bytes", next).set("floor_bytes", floor),
                );
                self.alloc_split(kind, next, floor)
            }
            Err(e) => Err(e),
        }
    }

    pub fn buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer), String> {
        let b = self.alloc_raw(size.max(256), Mem::Device)?;
        let out = (b.addr, b.buf);
        self.owned.push(b);
        Ok(out)
    }

    pub fn host_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        let b = self.alloc_raw(size.max(256), Mem::Upload)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn mailbox_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        if std::env::var("LMX_MEMTYPES").is_ok() {
            for i in 0..self.mem.memory_type_count {
                eprintln!("memory type {i}: {:#x}", self.mem.memory_types[i as usize].property_flags.as_raw());
            }
        }
        let b = self.alloc_raw(size.max(256), Mem::Mailbox)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn readback_buffer(&mut self, size: u64) -> Result<(u64, vk::Buffer, *mut u8), String> {
        let b = self.alloc_raw(size.max(256), Mem::Readback)?;
        let out = (b.addr, b.buf, b.ptr);
        self.owned.push(b);
        Ok(out)
    }

    pub fn copy(&mut self, src: vk::Buffer, src_off: u64, dst: vk::Buffer, dst_off: u64, size: u64) {
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, src, dst, &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size }]);
        }
        self.stamp("copy");
    }

    pub fn update_u32(&mut self, dst: vk::Buffer, off: u64, data: &[u32]) {
        self.begin();
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        for (i, chunk) in bytes.chunks(65536).enumerate() {
            unsafe { self.dev.cmd_update_buffer(self.cmd, dst, off + (i * 65536) as u64, chunk) };
        }
    }

    pub fn fill_u32(&mut self, dst: vk::Buffer, size: u64, value: u32) {
        self.begin();
        unsafe {
            self.dev.cmd_fill_buffer(self.cmd, dst, 0, size, value);
        }
    }

    pub fn fill_zero(&mut self, dst: vk::Buffer, size: u64) {
        self.begin();
        unsafe {
            self.dev.cmd_fill_buffer(self.cmd, dst, 0, size, 0);
        }
    }

    /// Shared-heap type index (host-visible, non-device-local), if the device exposes one.
    fn shared_type_index(&self) -> Option<u32> {
        self.memory_type_for(Mem::Shared, u32::MAX)
    }

    /// Heap index of the device-local (non-host-visible) memory type, if the device exposes one.
    fn device_heap_index(&self) -> Option<u32> {
        let ti = self.memory_type_for(Mem::Device, u32::MAX)?;
        Some(self.mem.memory_types[ti as usize].heap_index)
    }

    /// True when a prior `ERROR_OUT_OF_DEVICE_MEMORY` on this device-local heap should skip
    /// straight to `Mem::Shared`. Never skips when `LMX_SHARED_HEAP=off`, when no shared type
    /// exists. Once a heap is sticky, all later device-local allocations on that heap skip it.
    fn should_skip_device_alloc(&self, size: u64) -> bool {
        let _ = size;
        if !shared_heap_enabled() || self.shared_type_index().is_none() {
            return false;
        }
        let Some(heap) = self.device_heap_index() else {
            return false;
        };
        device_oom_sticky(heap)
    }

    /// Logs the shared memory types found at init under `vulkan_alloc` / `shared_heap`.
    fn log_shared_heap_types(&self) {
        if !shared_heap_enabled() {
            crate::diaglog::log("info", VK_ALLOC_SCOPE, format!("shared_heap: disabled by {SHARED_HEAP_ENV}=off"), crate::json::Json::obj().set("step", "shared_heap"));
            return;
        }
        let types = shared_heap_types(&self.mem);
        if types.is_empty() {
            crate::diaglog::log("info", VK_ALLOC_SCOPE, "shared_heap: no host-visible non-device-local memory type; fallback unavailable".to_string(), crate::json::Json::obj().set("step", "shared_heap"));
        }
        for (ty, heap, size) in types {
            crate::diaglog::log(
                "info",
                VK_ALLOC_SCOPE,
                format!("shared_heap: memory type {ty} heap {heap} size {} MiB", size >> 20),
                crate::json::Json::obj().set("step", "shared_heap").set("memory_type", ty).set("heap", heap).set("heap_bytes", size),
            );
        }
    }

    /// True when device-local usage plus `size` would cross 90% of the device-local budget (or the VRAM cap).
    fn device_pressure(&self, size: u64) -> bool {
        let budget = device_local_bytes(&self.mem);
        let cap = vram_cap_bytes();
        let lim = if cap > 0 { cap.min(budget) } else { budget };
        lim > 0 && self.vram_used.saturating_add(size) > lim / 10 * 9
    }

    /// Returns a placement from an existing chunk of the given kind, if one has room.
    fn arena_hit(&mut self, kind: Mem, size: u64) -> Option<(u64, vk::Buffer, u64)> {
        let list = if kind == Mem::Shared { &mut self.shared_arena } else { &mut self.arena };
        for a in list.iter_mut() {
            if a.1 + size <= a.2 {
                let off = a.1;
                a.1 += size;
                let b = &self.owned[a.0 as usize];
                return Some((b.addr + off, b.buf, off));
            }
        }
        None
    }

    /// Places `size` bytes in a shared-heap chunk, allocating a new chunk when needed.
    fn arena_alloc_shared(&mut self, size: u64, why: &str) -> Result<(u64, vk::Buffer, u64), String> {
        if let Some(hit) = self.arena_hit(Mem::Shared, size) {
            return Ok(hit);
        }
        let heap = self.shared_type_index().map(|t| self.mem.memory_types[t as usize].heap_index).unwrap_or(u32::MAX);
        let (b, chunk) = self.alloc_split(Mem::Shared, ARENA_CHUNK.max(size), size).map_err(|(e, _)| e)?;
        let addr = b.addr;
        let buf = b.buf;
        crate::diaglog::log(
            "info",
            VK_ALLOC_SCOPE,
            format!("shared_heap: new {} MiB chunk in heap {heap} for {size} B weight buffer ({why})", chunk >> 20),
            crate::json::Json::obj().set("step", "shared_heap").set("size", size).set("chunk_bytes", chunk).set("heap", heap).set("reason", why),
        );
        self.owned.push(b);
        self.shared_arena.push(((self.owned.len() - 1) as u64, size, chunk));
        Ok((addr, buf, 0))
    }

    pub fn arena_alloc(&mut self, size: u64) -> Result<(u64, vk::Buffer, u64), String> {
        let size = (size + 255) & !255;
        if let Some(hit) = self.arena_hit(Mem::Device, size) {
            return Ok(hit);
        }
        let shared = shared_heap_enabled() && self.shared_type_index().is_some();
        if shared && self.device_pressure(size) {
            if let Ok(hit) = self.arena_alloc_shared(size, "device-local heap at high usage") {
                return Ok(hit);
            }
        }
        match self.alloc_split(Mem::Device, ARENA_CHUNK.max(size), size) {
            Ok((b, chunk)) => {
                let addr = b.addr;
                let buf = b.buf;
                self.owned.push(b);
                self.arena.push(((self.owned.len() - 1) as u64, size, chunk));
                Ok((addr, buf, 0))
            }
            Err((e, is_oom)) => {
                let reason = format!("device-local allocation failed: {e}");
                if shared {
                    if is_oom {
                        if let Some(heap) = self.device_heap_index() {
                            mark_device_oom_sticky(heap);
                        }
                    }
                    crate::diaglog::log(
                        "warn",
                        VK_ALLOC_SCOPE,
                        format!("shared_heap: attempting shared-heap fallback for {size} B arena request after {reason}"),
                        crate::json::Json::obj().set("step", "shared_heap_fallback").set("requested_bytes", size).set("oom", is_oom),
                    );
                    match self.arena_alloc_shared(size, &reason) {
                        Ok(hit) => Ok(hit),
                        Err(se) => {
                            if is_oom {
                                mark_device_dead(usize::MAX);
                                crate::diaglog::log(
                                    "error",
                                    VK_ALLOC_SCOPE,
                                    format!("device-local OOM at {:.1} MiB ({size} B) and shared-heap fallback failed while {} MiB reported in use — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                                    crate::json::Json::obj().set("step", "shared_heap_fallback_failed").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used).set("shared_error", se.clone()),
                                );
                            }
                            Err(format!("{e}; shared-heap fallback also failed: {se}"))
                        }
                    }
                } else {
                    if is_oom {
                        let skip_why = if !shared_heap_enabled() {
                            format!("disabled by {SHARED_HEAP_ENV}=off")
                        } else {
                            "no host-visible non-device-local memory type".to_string()
                        };
                        mark_device_dead(usize::MAX);
                        crate::diaglog::log(
                            "error",
                            VK_ALLOC_SCOPE,
                            format!("device-local OOM at {:.1} MiB ({size} B) while {} MiB reported in use; shared-heap fallback unavailable ({skip_why}) — device marked DEAD", size as f64 / 1048576.0, self.vram_used as f64 / 1048576.0),
                            crate::json::Json::obj().set("step", "shared_heap_unavailable").set("requested_bytes", size).set("device_in_use_bytes", self.vram_used).set("reason", skip_why),
                        );
                    }
                    Err(e)
                }
            }
        }
    }

    pub fn upload(&mut self, dst: vk::Buffer, dst_off: u64, data: &[u8]) -> Result<(), String> {
        self.flush_stage()?;
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let mut done = 0usize;
        while done < data.len() {
            let n = (data.len() - done).min(STAGING as usize);
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(done), sptr, n) };
            self.begin();
            unsafe {
                self.dev.cmd_copy_buffer(self.cmd, sbuf, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: dst_off + done as u64, size: n as u64 }]);
            }
            self.submit_wait()?;
            done += n;
        }
        Ok(())
    }

    pub fn download_f32(&mut self, src: vk::Buffer, src_off: u64, n: usize) -> Result<Vec<f32>, String> {
        self.flush_stage()?;
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let bytes = (n * 4) as u64;
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, src, sbuf, &[vk::BufferCopy { src_offset: src_off, dst_offset: 0, size: bytes }]);
        }
        self.submit_wait()?;
        let mut out = vec![0f32; n];
        unsafe { std::ptr::copy_nonoverlapping(sptr as *const f32, out.as_mut_ptr(), n) };
        Ok(out)
    }

    pub fn begin(&mut self) {
        if self.recording {
            return;
        }
        let _ = self.wait();
        unsafe {
            self.dev.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).ok();
            self.dev.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
            if let Some(p) = self.prof.as_mut() {
                p.names.clear();
                self.dev.cmd_reset_query_pool(self.cmd, p.pool, 0, p.cap);
                self.dev.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 0);
            }
        }
        self.recording = true;
    }

    fn stamp(&mut self, name: &'static str) {
        if let Some(p) = self.prof.as_mut() {
            let q = p.names.len() as u32 + 1;
            if q < p.cap {
                unsafe { self.dev.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, q) };
                p.names.push(name);
            }
        }
    }

    fn collect(&mut self) {
        if let Some(p) = self.prof.as_mut() {
            let n = p.names.len();
            if n == 0 {
                return;
            }
            let mut ts = vec![0u64; n + 1];
            let ok = unsafe { self.dev.get_query_pool_results(p.pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_ok();
            if ok {
                for i in 0..n {
                    let d = ts[i + 1].saturating_sub(ts[i]) as f64 * p.period_ns / 1e6;
                    let e = p.totals.entry(p.names[i]).or_insert((0.0, 0));
                    e.0 += d;
                    e.1 += 1;
                }
            }
            p.names.clear();
        }
    }

    pub fn prof_report(&mut self) -> Option<String> {
        let p = self.prof.as_mut()?;
        let mut v: Vec<(&'static str, (f64, u64))> = p.totals.drain().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let total: f64 = v.iter().map(|x| x.1 .0).sum();
        let mut s = format!("GPU busy {total:.1} ms total\n");
        for (name, (ms, n)) in v {
            s.push_str(&format!("  {name:<14} {ms:>9.1} ms  {n:>7} calls  {:>7.1} us avg\n", ms * 1000.0 / n.max(1) as f64));
        }
        Some(s)
    }

    pub fn tag_shape(&mut self, pipe: &str, rows: usize, cols: usize) {
        static NAMES: std::sync::Mutex<Vec<(String, &'static str)>> = std::sync::Mutex::new(Vec::new());
        if self.prof.is_none() {
            return;
        }
        let key = format!("{pipe} {rows}x{cols}");
        let mut v = NAMES.lock().unwrap();
        let s = match v.iter().find(|e| e.0 == key) {
            Some(e) => e.1,
            None => {
                let s: &'static str = Box::leak(key.clone().into_boxed_str());
                v.push((key, s));
                s
            }
        };
        self.tag = Some(s);
    }

    pub fn dispatch(&mut self, pipe: &str, push: &Push, groups: u32) {
        self.dispatch2(pipe, push, groups, 1);
    }

    pub fn dispatch2(&mut self, pipe: &str, push: &Push, gx: u32, gy: u32) {
        if gx == 0 || gy == 0 {
            return;
        }
        self.begin();
        let p = *self.pipes.get(pipe).unwrap_or_else(|| panic!("no pipeline {pipe}"));
        unsafe {
            self.dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, p);
            self.dev.cmd_push_constants(self.cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push.bytes());
            self.dev.cmd_dispatch(self.cmd, gx, gy, 1);
        }
        if self.prof.is_some() {
            let name = self.tag.take().unwrap_or_else(|| self.pipes.get_key_value(pipe).map(|(k, _)| *k).unwrap_or("?"));
            self.stamp(name);
        }
        if self.sync_all {
            self.barrier();
        }
    }

    pub fn stage(&mut self, dst: vk::Buffer, dst_off: u64, parts: &[&[u8]]) -> Result<(), String> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if total as u64 > STAGING {
            self.flush_stage()?;
            let mut off = dst_off;
            for p in parts {
                self.upload(dst, off, p)?;
                off += p.len() as u64;
            }
            return Ok(());
        }
        if self.stage_used + total as u64 > STAGING {
            self.flush_stage()?;
        }
        // Max-speed: the staging buffer is read only by copies inside a submit_wait'd flush, so it is
        // idle here even while a compute submit runs. Skip the fence wait; begin() below still waits
        // before recording the copy, so GPU ordering and the copied bytes are unchanged.
        if self.stage_used == 0 && !max_speed_active() {
            self.wait()?;
        }
        let (sbuf, sptr) = {
            let s = self.staging.as_ref().unwrap();
            (s.buf, s.ptr)
        };
        let mut at = self.stage_used as usize;
        for p in parts {
            unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), sptr.add(at), p.len()) };
            at += p.len();
        }
        self.begin();
        unsafe {
            self.dev.cmd_copy_buffer(self.cmd, sbuf, dst, &[vk::BufferCopy { src_offset: self.stage_used, dst_offset: dst_off, size: total as u64 }]);
        }
        self.stage_used = (at as u64 + 255) & !255;
        Ok(())
    }

    pub fn flush_stage(&mut self) -> Result<(), String> {
        if self.stage_used > 0 {
            self.submit_wait()?;
            self.stage_used = 0;
        }
        Ok(())
    }

    pub fn barrier(&mut self) {
        self.begin();
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)];
        unsafe {
            self.dev.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    pub fn submit(&mut self) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let busy = crate::hw::gpu::compute_busy();
        unsafe {
            self.dev.end_command_buffer(self.cmd).map_err(|e| e.to_string())?;
            let cbs = [self.cmd];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.dev.queue_submit(self.queue, &si, self.fence).map_err(|e| e.to_string())?;
        }
        self.recording = false;
        self.pending = true;
        drop(busy);
        Ok(())
    }

    pub fn wait(&mut self) -> Result<(), String> {
        if !self.pending {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        unsafe {
            self.dev.wait_for_fences(&[self.fence], true, 60_000_000_000).map_err(|e| e.to_string())?;
            self.dev.reset_fences(&[self.fence]).map_err(|e| e.to_string())?;
        }
        self.t_fence += t0.elapsed().as_secs_f64();
        self.pending = false;
        self.collect();
        Ok(())
    }

    pub fn submit_flip(&mut self) -> Result<usize, String> {
        self.submit()?;
        let done = self.slot;
        let (c, f, p) = self.alt;
        self.alt = (self.cmd, self.fence, self.pending);
        self.cmd = c;
        self.fence = f;
        self.pending = p;
        self.slot ^= 1;
        Ok(done)
    }

    pub fn wait_slot(&mut self, s: usize) -> Result<(), String> {
        if s == self.slot {
            return self.wait();
        }
        if self.alt.2 {
            let t0 = std::time::Instant::now();
            unsafe {
                self.dev.wait_for_fences(&[self.alt.1], true, 60_000_000_000).map_err(|e| e.to_string())?;
                self.dev.reset_fences(&[self.alt.1]).map_err(|e| e.to_string())?;
            }
            self.t_fence += t0.elapsed().as_secs_f64();
            self.alt.2 = false;
        }
        Ok(())
    }

    pub fn wait_all(&mut self) -> Result<(), String> {
        self.wait()?;
        let other = self.slot ^ 1;
        self.wait_slot(other)
    }

    pub fn submit_wait(&mut self) -> Result<(), String> {
        self.submit()?;
        self.wait()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.dev.device_wait_idle().ok();
            for p in self.pipes.values() {
                self.dev.destroy_pipeline(*p, None);
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
            if let Some(p) = self.prof.take() {
                self.dev.destroy_query_pool(p.pool, None);
            }
            for b in self.owned.drain(..).chain(self.staging.take()) {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_fence(self.alt.1, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}

#[derive(Clone, Copy)]
pub struct GpuWeight {
    pub kind: &'static str,
    pub qs: u64,
    pub sc: u64,
    pub rows: usize,
    pub cols: usize,
}

pub fn upload_weight(g: &mut Gpu, ty: u32, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    match ty {
        8 => {
            let nb = cols / 32;
            let mut qs = vec![0u8; rows * cols];
            let mut sc = vec![0u8; rows * nb * 4];
            for r in 0..rows {
                let row = &data[r * row_bytes..(r + 1) * row_bytes];
                for b in 0..nb {
                    let blk = &row[b * 34..b * 34 + 34];
                    let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    sc[(r * nb + b) * 4..(r * nb + b) * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    qs[r * cols + b * 32..r * cols + b * 32 + 32].copy_from_slice(&blk[2..34]);
                }
            }
            let (qa, qb, qo) = g.arena_alloc(qs.len() as u64)?;
            g.upload(qb, qo, &qs)?;
            let (sa, sb, so) = g.arena_alloc(sc.len() as u64)?;
            g.upload(sb, so, &sc)?;
            Ok(GpuWeight { kind: "mv_q8", qs: qa, sc: sa, rows, cols })
        }
        12 => {
            let (a, b, o) = g.arena_alloc(data.len() as u64)?;
            g.upload(b, o, data)?;
            Ok(GpuWeight { kind: "mv_q4k", qs: a, sc: 0, rows, cols })
        }
        30 | 0 => {
            let (a, b, o) = g.arena_alloc(data.len() as u64)?;
            g.upload(b, o, data)?;
            Ok(GpuWeight { kind: if ty == 30 { "mv_bf16" } else { "mv_f32" }, qs: a, sc: 0, rows, cols })
        }
        t if crate::quant::supported(t) && cols % 32 == 0 => upload_weight_q8(g, t, rows, cols, row_bytes, data),
        other => Err(format!("GPU upload of ggml type {other} not supported yet")),
    }
}

pub fn upload_weight_q8(g: &mut Gpu, t: u32, rows: usize, cols: usize, row_bytes: usize, data: &[u8]) -> Result<GpuWeight, String> {
    {
        {
            let nb = cols / 32;
            let mut qs = vec![0u8; rows * cols];
            let mut sc = vec![0u8; rows * nb * 4];
            let (qp, sp) = (RawOut(qs.as_mut_ptr()), RawOut(sc.as_mut_ptr()));
            let per = 512usize;
            crate::pool::get().run(rows.div_ceil(per), |task| {
                let mut f = vec![0f32; cols];
                for r in task * per..((task + 1) * per).min(rows) {
                    if crate::quant::dequantize(t, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut f).is_err() {
                        continue;
                    }
                    for b in 0..nb {
                        let blk = &f[b * 32..b * 32 + 32];
                        let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                        for (i, v) in blk.iter().enumerate() {
                            qp.put(r * cols + b * 32 + i, (v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                        }
                        for (k, byte) in d.to_le_bytes().into_iter().enumerate() {
                            sp.put((r * nb + b) * 4 + k, byte);
                        }
                    }
                }
            });
            let (qa, qb, qo) = g.arena_alloc(qs.len() as u64)?;
            g.upload(qb, qo, &qs)?;
            let (sa, sb, so) = g.arena_alloc(sc.len() as u64)?;
            g.upload(sb, so, &sc)?;
            Ok(GpuWeight { kind: "mv_q8", qs: qa, sc: sa, rows, cols })
        }
    }
}

struct RawOut(*mut u8);
unsafe impl Send for RawOut {}
unsafe impl Sync for RawOut {}

impl RawOut {
    fn put(&self, i: usize, v: u8) {
        unsafe { *self.0.add(i) = v };
    }
}

pub static MVX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn mv(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, first_row: usize, rows: usize, accumulate: bool, alpha: f32) {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let q = matches!(w.kind, "mv_q8" | "mv_q4k");
    let push = Push::new().addr(w.qs).addr(w.sc).addr(x).addr(y).u32(w.cols as u32).u32(first_row as u32).u32(accumulate as u32).f32(alpha);
    if !q || *OLD.get_or_init(|| std::env::var("LMX_OLDMV").is_ok()) {
        g.dispatch(w.kind, &push, rows as u32);
    } else if w.cols <= 512 {
        g.dispatch(if w.kind == "mv_q8" { "mvs_q8" } else { "mvs_q4k" }, &push.u32(rows as u32), rows.div_ceil(8) as u32);
    } else if rows >= 2048 && w.kind == "mv_q8" && w.cols <= 4096 && w.cols % 32 == 0 && w.qs % 16 == 0 && MVX.load(std::sync::atomic::Ordering::Relaxed) {
        g.dispatch("mvr_q8x", &push.u32(rows as u32), rows.div_ceil(64) as u32);
    } else if rows >= 2048 {
        g.dispatch(if w.kind == "mv_q8" { "mvr_q8" } else { "mvr_q4k" }, &push.u32(rows as u32), rows.div_ceil(8) as u32);
    } else {
        g.dispatch(w.kind, &push, rows as u32);
    }
}

const MM_PART: u64 = 8 << 20;
const MVI_RING: u64 = 8;
const MVI_SLOT: u64 = 8 * 8192;
const MM_TARGET_WG: usize = 192;

fn kind_id(kind: &str) -> u32 {
    match kind {
        "mv_q8" => 0,
        "mv_bf16" => 1,
        "mv_f32" => 2,
        "mv_q40" => 4,
        _ => 3,
    }
}

pub fn mm_int8(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    let pipe = match w.cols {
        256 => "mvi_l8",
        512 => "mvi_l16",
        1024 => "mvi_l32",
        2048 => "mvi_l64",
        4096 => "mvi_l128",
        8192 => "mvi_l256",
        _ => return false,
    };
    if g.mvi_q == 0 || w.kind != "mv_q8" || n > 8 || x_stride != w.cols {
        return false;
    }
    let nb = w.cols / 32;
    let rps = 256 / nb;
    let k = g.mvi_next % MVI_RING;
    g.mvi_next += 1;
    let (q, d, s) = (g.mvi_q + k * MVI_SLOT, g.mvi_d + k * 8 * 256 * 4, g.mvi_s + k * 8 * 256 * 4);
    let p = Push::new().addr(x).addr(q).addr(d).addr(s).u32(w.cols as u32).u32((n * nb) as u32);
    g.dispatch("q8rows", &p, (n * nb).div_ceil(64) as u32);
    g.barrier();
    let p = Push::new().addr(w.qs).addr(w.sc).addr(q).addr(d).addr(y).u32(w.cols as u32).u32(w.rows as u32).u32(n as u32).u32(w.rows as u32);
    g.tag_shape(pipe, w.rows, w.cols);
    g.dispatch(pipe, &p, w.rows.div_ceil(rps).min(224) as u32);
    true
}

pub fn mm_tiled(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize, y_stride: usize, accumulate: bool) {
    let push = Push::new()
        .addr(w.qs)
        .addr(w.sc)
        .addr(x)
        .addr(y)
        .u32(w.cols as u32)
        .u32(w.rows as u32)
        .u32(n as u32)
        .u32(x_stride as u32)
        .u32(y_stride as u32)
        .u32(kind_id(w.kind))
        .u32(accumulate as u32)
        .f32(1.0);
    let (gx, gy) = (w.rows.div_ceil(64), n.div_ceil(64));
    let mut y0 = 0usize;
    while y0 < gy {
        let cnt = (gy - y0).min(65535);
        let p = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x + (y0 * 64 * x_stride * 4) as u64)
            .addr(y + (y0 * 64 * y_stride * 4) as u64)
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32((n - y0 * 64).min(cnt * 64) as u32)
            .u32(x_stride as u32)
            .u32(y_stride as u32)
            .u32(kind_id(w.kind))
            .u32(accumulate as u32)
            .f32(1.0);
        g.dispatch2("mm", if y0 == 0 && cnt == gy { &push } else { &p }, gx as u32, cnt as u32);
        y0 += cnt;
    }
}

// CUDA-first dense prefill GEMM hook (policy: runtime::plan_prefill, LMX_CUDA). Only a dense
// f32 weight with a batched activation (n >= 2) can take the CUDA route. Decode GEMVs (n == 1),
// quantized or bf16 weights, and strided shapes stay on Vulkan; MoE never reaches this function.
// Any CUDA error trips the route for the rest of the process, logs under scope `cuda_gemm`,
// and the caller runs the existing Vulkan kernel.
const CUDA_GEMM_SCOPE: &str = "cuda_gemm";
static CUDA_GEMM_PLAN: std::sync::LazyLock<crate::runtime::PrefillPlan> =
    std::sync::LazyLock::new(|| crate::runtime::plan_prefill(crate::runtime::CudaFirst::from_env(), true));
static CUDA_GEMM_TRIPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CUDA_GEMM_SKIPS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
// Device-resident Wᵀ (cols x rows), keyed by the weight's Vulkan device address. Uploaded once per
// weight and kept under `CUDA_WEIGHT_CAP`; least-recently-used weights are dropped (freeing their
// VRAM) to make room. The host transpose buffer is dropped right after upload.
static CUDA_GEMM_WT: std::sync::Mutex<Option<ByteLru<u64, crate::cuda::DeviceWeight>>> = std::sync::Mutex::new(None);
// Byte budget for resident Wᵀ: half of the VRAM free at startup, leaving room for activations,
// cuBLAS workspace and the Vulkan side. Zero when no GPU is probed, so every CUDA GEMM is skipped.
static CUDA_WEIGHT_CAP: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    let cap = crate::hw::probe().primary_gpu().map_or(0, |g| weight_cache_cap(g.usable_vram_bytes(), g.vram_used_bytes));
    crate::diaglog::log("info", CUDA_GEMM_SCOPE, format!("weight cache cap {} MiB", cap >> 20), crate::json::Json::Null);
    cap
});

/// Weight-cache byte cap for a device with `usable` bytes, `used` of them already allocated.
fn weight_cache_cap(usable: u64, used: Option<u64>) -> u64 {
    usable.saturating_sub(used.unwrap_or(0)) / 2
}

/// Byte-capped LRU for device weights. Bookkeeping only: `make_room` returns the evicted keys and
/// drops their values; dropping a `DeviceWeight` frees its device buffer.
struct ByteLru<K, V> {
    cap: u64,
    used: u64,
    clock: u64,
    map: HashMap<K, LruEntry<V>>,
}

struct LruEntry<V> {
    val: V,
    bytes: u64,
    stamp: u64,
}

impl<K: Eq + std::hash::Hash + Copy, V> ByteLru<K, V> {
    fn new(cap: u64) -> Self {
        Self { cap, used: 0, clock: 0, map: HashMap::new() }
    }

    fn cap(&self) -> u64 {
        self.cap
    }

    fn used(&self) -> u64 {
        self.used
    }

    fn contains(&self, k: &K) -> bool {
        self.map.contains_key(k)
    }

    /// Marks `k` as most recently used and returns its value.
    fn get(&mut self, k: &K) -> Option<&V> {
        self.clock += 1;
        let stamp = self.clock;
        self.map.get_mut(k).map(|e| {
            e.stamp = stamp;
            &e.val
        })
    }

    fn remove(&mut self, k: &K) -> Option<V> {
        let e = self.map.remove(k)?;
        self.used -= e.bytes;
        Some(e.val)
    }

    /// Evicts least-recently-used entries until `bytes` more fit under the cap. Returns the evicted
    /// `(key, bytes)` pairs, oldest first. Errs with the cap, evicting nothing, when `bytes` alone exceeds it.
    fn make_room(&mut self, bytes: u64) -> Result<Vec<(K, u64)>, u64> {
        if bytes > self.cap {
            return Err(self.cap);
        }
        let mut evicted = Vec::new();
        while self.used + bytes > self.cap {
            let Some(victim) = self.map.iter().min_by_key(|(_, e)| e.stamp).map(|(k, _)| *k) else {
                break;
            };
            let e = self.map.remove(&victim).expect("victim is present");
            self.used -= e.bytes;
            evicted.push((victim, e.bytes));
        }
        Ok(evicted)
    }

    /// Inserts after a successful `make_room(bytes)`; replaces any existing entry for `k`.
    fn insert(&mut self, k: K, val: V, bytes: u64) {
        if let Some(old) = self.map.remove(&k) {
            self.used -= old.bytes;
        }
        self.clock += 1;
        self.used += bytes;
        self.map.insert(k, LruEntry { val, bytes, stamp: self.clock });
    }
}
// Last engine that ran a dense GEMM: 0 = none yet, 1 = Vulkan, 2 = CUDA. Used to log route switches.
static CUDA_GEMM_ROUTE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Records which engine ran a GEMM and logs a diaglog line when that changes. A CUDA->Vulkan or
/// Vulkan->CUDA switch is where the queue is drained (see `cuda_dense_mm`).
fn note_gemm_route(cuda: bool, w: &GpuWeight, n: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let now: u8 = if cuda { 2 } else { 1 };
    let prev = CUDA_GEMM_ROUTE.swap(now, Relaxed);
    if prev != now {
        let name = |r: u8| match r { 1 => "vulkan", 2 => "cuda", _ => "none" };
        crate::diaglog::log(
            "info",
            CUDA_GEMM_SCOPE,
            format!("route switch {} -> {}", name(prev), name(now)),
            crate::json::Json::obj().set("kind", w.kind).set("rows", w.rows).set("cols", w.cols).set("n", n),
        );
    }
}

/// Called when a prefill finishes. Work is already synchronous at this point (every CUDA GEMM
/// ends in a fenced submit), so this only resets route tracking so the next prefill logs fresh.
pub fn cuda_gemm_prefill_end() {
    CUDA_GEMM_ROUTE.store(0, std::sync::atomic::Ordering::Relaxed);
}

fn cuda_gemm_skip(reason: &'static str, w: &GpuWeight, n: usize) {
    let mut seen = CUDA_GEMM_SKIPS.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&reason) {
        return;
    }
    seen.push(reason);
    crate::diaglog::log(
        "info",
        CUDA_GEMM_SCOPE,
        format!("skip, using vulkan: {reason}"),
        crate::json::Json::obj().set("kind", w.kind).set("rows", w.rows).set("cols", w.cols).set("n", n),
    );
}

/// Device buffer and byte offset holding `[addr, addr + len)`, if one owned buffer contains it.
fn device_region(g: &Gpu, addr: u64, len: u64) -> Option<(vk::Buffer, u64)> {
    g.owned.iter().find(|b| addr >= b.addr && addr - b.addr + len <= b.size).map(|b| (b.buf, addr - b.addr))
}

/// Logs one debug line when `make_room` evicted resident weights.
fn log_evictions(evicted: &[(u64, u64)], used: u64, cap: u64) {
    if evicted.is_empty() {
        return;
    }
    let freed: u64 = evicted.iter().map(|e| e.1).sum();
    crate::diaglog::log(
        "debug",
        CUDA_GEMM_SCOPE,
        format!("evicted {} weight(s), freed {} MiB", evicted.len(), freed >> 20),
        crate::json::Json::obj()
            .set("evicted", evicted.len())
            .set("freed_bytes", freed)
            .set("used_bytes", used)
            .set("cap_bytes", cap),
    );
}

/// Dense f32 `Y = X · Wᵀ` through `cuda::prefill_gemm_wt`. Wᵀ lives on the device and is uploaded
/// once per weight. Resident weights stay under `CUDA_WEIGHT_CAP` (LRU eviction, see `ByteLru`).
/// Drain points per call: X readback (one fenced submit inside `download_f32`)
/// and Y writeback (one fenced submit per staging chunk inside `upload`). The old explicit
/// `submit_wait` before each readback was redundant with `begin()` and is gone.
fn cuda_dense_mm(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize) -> Result<(), String> {
    let (rows, cols) = (w.rows, w.cols);
    let need = (rows * cols * 4) as u64;
    let mut guard = CUDA_GEMM_WT.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.get_or_insert_with(|| ByteLru::new(*CUDA_WEIGHT_CAP));
    if cache.get(&w.qs).is_some_and(|dw| dw.dims() != (rows, cols)) {
        cache.remove(&w.qs);
    }
    if !cache.contains(&w.qs) {
        // Make room before allocating, so the peak never holds the evicted and new weight together.
        let evicted = cache
            .make_room(need)
            .map_err(|cap| format!("weight of {need} B exceeds cuda cache cap {cap} B"))?;
        log_evictions(&evicted, cache.used(), cache.cap());
        let (wb, woff) = device_region(g, w.qs, need).ok_or("weight outside device memory")?;
        let wr = g.download_f32(wb, woff, rows * cols)?;
        let mut wt = vec![0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                wt[c * rows + r] = wr[r * cols + c];
            }
        }
        let dw = crate::cuda::upload_weight_t(rows, cols, &wt).map_err(|e| e.to_string())?;
        cache.insert(w.qs, dw, need);
    }
    let dw = cache.get(&w.qs).ok_or("weight cache lost entry")?;
    let (xb, xoff) = device_region(g, x, (n * cols * 4) as u64).ok_or("activation outside device memory")?;
    let xh = g.download_f32(xb, xoff, n * cols)?;
    let mut yh = vec![0f32; n * rows];
    crate::cuda::prefill_gemm_wt(n, 1.0, &xh, dw, 0.0, &mut yh).map_err(|e| e.to_string())?;
    let (yb, yoff) = device_region(g, y, (n * rows * 4) as u64).ok_or("output outside device memory")?;
    let bytes: Vec<u8> = yh.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.upload(yb, yoff, &bytes)
}

/// Returns true when the CUDA route computed this GEMM. False means: run the Vulkan kernel.
fn try_cuda_dense_mm(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) -> bool {
    let plan = &*CUDA_GEMM_PLAN;
    if plan.route != crate::runtime::PrefillRoute::Cuda || CUDA_GEMM_TRIPPED.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if n < 2 {
        return false;
    }
    if w.kind != "mv_f32" {
        cuda_gemm_skip("weight is quantized or bf16, not dense f32", w, n);
        return false;
    }
    if w.rows == 0 || w.cols == 0 || (x_stride != 0 && x_stride != w.cols) {
        cuda_gemm_skip("shape does not match a dense GEMM", w, n);
        return false;
    }
    let need = (w.rows * w.cols * 4) as u64;
    if need > *CUDA_WEIGHT_CAP {
        cuda_gemm_skip("weight exceeds cuda vram cap", w, n);
        return false;
    }
    match cuda_dense_mm(g, w, x, y, n) {
        Ok(()) => true,
        Err(e) => {
            CUDA_GEMM_TRIPPED.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::diaglog::log(
                "error",
                CUDA_GEMM_SCOPE,
                format!("gemm {n}x{}x{} failed, using {}: {e}", w.rows, w.cols, plan.fallback),
                crate::json::Json::obj().set("error", e.to_string()).set("fallback", plan.fallback),
            );
            g.begin();
            false
        }
    }
}

pub fn mm(g: &mut Gpu, w: &GpuWeight, x: u64, y: u64, n: usize, x_stride: usize) {
    let cuda = try_cuda_dense_mm(g, w, x, y, n, x_stride);
    if n >= 2 {
        note_gemm_route(cuda, w, n);
    }
    if cuda {
        return;
    }
    if w.kind == "mv_q40" {
        mm_tiled(g, w, x, y, n, x_stride, w.rows, false);
        return;
    }
    if n == 1 {
        mv(g, w, x, y, 0, w.rows, false, 1.0);
        return;
    }
    static OLDN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static OLDB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let kid = kind_id(w.kind);
    if kid == 0 && mm_int8(g, w, x, y, n, x_stride) {
        return;
    }
    if n <= 8 && w.cols % 256 == 0 && !*OLDB.get_or_init(|| std::env::var("LMX_OLDMVB").is_ok()) {
        let (pipe, rpw) = match kid { 0 => ("mvb_q8", 32), 1 => ("mvb_bf", 64), 2 => ("mvb_f32", 32), _ => ("mvb_q4k", 32) };
        let wg_rows = w.rows.div_ceil(rpw);
        let chunks = w.cols / 512;
        let mut splits = 1usize;
        if chunks > 1 {
            splits = (MM_TARGET_WG.div_ceil(wg_rows)).min(chunks).min((MM_PART as usize / 4) / (8 * w.rows)).max(1);
        }
        let split_cols = chunks.max(1).div_ceil(splits) * 512;
        let splits = w.cols.div_ceil(split_cols);
        let push = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x)
            .addr(if splits > 1 { g.mm_part } else { y })
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32(n as u32)
            .u32(x_stride as u32)
            .u32(w.rows as u32)
            .u32(kid)
            .u32(split_cols.max(512) as u32)
            .u32((8 * w.rows) as u32);
        g.tag_shape(pipe, w.rows, w.cols);
        g.dispatch2(pipe, &push, wg_rows as u32, splits as u32);
        if splits > 1 {
            g.barrier();
            let p = Push::new().addr(g.mm_part).addr(y).u32((n * w.rows) as u32).u32(splits as u32).u32((8 * w.rows) as u32);
            g.dispatch("mred", &p, (n * w.rows).div_ceil(256) as u32);
        }
        return;
    }
    if n <= 8 && w.rows >= 2048 && w.cols >= 1024 && !*OLDN.get_or_init(|| std::env::var("LMX_OLDMVN").is_ok()) {
        let mut k0 = 0;
        while k0 < n {
            let cnt = (n - k0).min(4);
            let push = Push::new()
                .addr(w.qs)
                .addr(w.sc)
                .addr(x + (k0 * x_stride * 4) as u64)
                .addr(y + (k0 * w.rows * 4) as u64)
                .u32(w.cols as u32)
                .u32(w.rows as u32)
                .u32(cnt as u32)
                .u32(x_stride as u32)
                .u32(w.rows as u32)
                .u32(kind_id(w.kind))
                .u32(0)
                .f32(1.0);
            g.dispatch("mvn4", &push, w.rows.div_ceil(16) as u32);
            k0 += cnt;
        }
        return;
    }
    if n <= 8 {
        let push = Push::new()
            .addr(w.qs)
            .addr(w.sc)
            .addr(x)
            .addr(y)
            .u32(w.cols as u32)
            .u32(w.rows as u32)
            .u32(n as u32)
            .u32(x_stride as u32)
            .u32(w.rows as u32)
            .u32(kind_id(w.kind))
            .u32(0)
            .f32(1.0);
        g.dispatch("mvn", &push, w.rows as u32);
        return;
    }
    let push = Push::new()
        .addr(w.qs)
        .addr(w.sc)
        .addr(x)
        .addr(y)
        .u32(w.cols as u32)
        .u32(w.rows as u32)
        .u32(n as u32)
        .u32(x_stride as u32)
        .u32(w.rows as u32)
        .u32(kind_id(w.kind))
        .u32(0)
        .f32(1.0);
    g.dispatch2("mm", &push, w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32);
}
