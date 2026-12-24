import { Bench, HwReport, Plan, initEvents, on, send } from './api.js';
import { demoHw, demoPlan, withBits } from './tiers.js';
import { runMain } from './chat.js';
import { initDownloads } from './downloads.js';
import { h, icon, logo, pcMark, themeMark } from './dom.js';
import { lockScreen, setupPin } from './lock.js';
import { runOnboarding } from './onboarding.js';
import { initTips } from './tips.js';
import * as store from './store.js';
import { applyTheme, effectiveTheme, onTheme, setThemePref } from './theme.js';

const boxStyle = { margin: '0', padding: '8px', borderRadius: '6px', background: 'rgba(127,127,127,0.12)', fontFamily: 'ui-monospace, Menlo, monospace', fontSize: '11px', whiteSpace: 'pre-wrap', wordBreak: 'break-word', maxHeight: '180px', overflow: 'auto', userSelect: 'text' };
const btnStyle = { padding: '4px 10px', fontSize: '12px', cursor: 'pointer' };
interface DiagEntry { t: string; level: string; scope: string; msg: string; detail?: unknown }
interface DiagMsg { type?: unknown; logs?: unknown; lastHello?: unknown; lastError?: { t?: string; message?: string } | null; canceled?: boolean; path?: string; message?: string }
const fmtLog = (e: DiagEntry): string => `${e.t} [${e.level}] ${e.scope}: ${e.msg}${e.detail == null ? '' : ' ' + JSON.stringify(e.detail)}`;

/** Diagnostics panel: engine log ring (diag_logs), last hello, last error, copy and export. Opened from the titlebar or `lmx:diagnostics`. */
function diagnosticsPanel(): () => void {
  const logBox = h('pre', { style: boxStyle }, '');
  const helloBox = h('pre', { style: boxStyle }, '');
  const errBox = h('pre', { style: boxStyle }, '');
  const status = h('div', { style: { fontSize: '12px', opacity: '0.8', minHeight: '16px', marginTop: '8px' } }, '');
  let logText = '';
  let helloText = 'No hello yet.';
  let errText = 'No errors.';
  const say = (t: string) => { status.textContent = t; };
  const copy = (label: string, get: () => string) => h('button', { type: 'button', style: btnStyle, onclick: () => { void navigator.clipboard.writeText(get()).then(() => say(`${label} copied.`), () => say('Copy failed.')); } }, label);
  const section = (title: string, box: HTMLElement, copyLabel: string, get: () => string) => h('div', { style: { marginTop: '12px' } },
    h('div', { style: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '4px' } }, h('strong', { style: { fontSize: '13px' } }, title), copy(copyLabel, get)),
    box);
  const refreshAll = () => {
    say('Loading...');
    void send({ type: 'diag_state' });
    void send({ type: 'diag_logs', n: 500 }).then((ok) => { if (!ok) say('The engine is not running.'); });
  };
  const setOpen = (on: boolean) => {
    overlay.style.display = on ? 'flex' : 'none';
    if (on) refreshAll();
  };
  const close = h('button', { type: 'button', style: btnStyle, onclick: () => setOpen(false) }, 'Close');
  const refresh = h('button', { type: 'button', style: btnStyle, onclick: () => refreshAll() }, 'Refresh');
  const exportBtn = h('button', { type: 'button', style: btnStyle, onclick: () => { say('Exporting...'); void send({ type: 'diag_export' }); } }, 'Export diagnostics');
  const card = h('div', { role: 'dialog', 'aria-label': 'Diagnostics', style: { background: 'Canvas', color: 'CanvasText', width: 'min(720px, 92vw)', maxHeight: '86vh', overflow: 'auto', borderRadius: '12px', padding: '16px', boxShadow: '0 12px 40px rgba(0,0,0,0.4)' } },
    h('div', { style: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' } },
      h('h2', { style: { margin: '0', fontSize: '16px' } }, 'Diagnostics'),
      h('div', { style: { display: 'flex', gap: '8px' } }, refresh, exportBtn, close)),
    section('Engine log', logBox, 'Copy log', () => logText),
    section('Last hello', helloBox, 'Copy hello', () => helloText),
    section('Last error', errBox, 'Copy error', () => errText),
    status);
  const overlay = h('div', {
    style: { position: 'fixed', top: '0', left: '0', right: '0', bottom: '0', display: 'none', alignItems: 'center', justifyContent: 'center', background: 'rgba(0,0,0,0.45)', zIndex: '1000' },
    onclick: (e: MouseEvent) => { if (e.target === overlay) setOpen(false); },
  }, card);
  document.body.append(overlay);
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && overlay.style.display !== 'none') setOpen(false); });
  window.addEventListener('lmx:diagnostics', () => setOpen(true));
  on((raw: unknown) => {
    if (!raw || typeof raw !== 'object') return;
    const m = raw as DiagMsg;
    if (m.type === 'diag_logs') {
      const logs = Array.isArray(m.logs) ? (m.logs as DiagEntry[]) : [];
      logText = logs.map(fmtLog).join('\n');
      logBox.textContent = logText || '(no entries)';
      logBox.scrollTop = logBox.scrollHeight;
      say(`${logs.length} log entries.`);
    } else if (m.type === 'diag_state') {
      helloText = m.lastHello == null ? 'No hello yet.' : JSON.stringify(m.lastHello, null, 2);
      errText = m.lastError ? `${m.lastError.t}\n${m.lastError.message}` : 'No errors.';
      helloBox.textContent = helloText;
      errBox.textContent = errText;
    } else if (m.type === 'diag_exported') {
      say(m.canceled ? 'Export cancelled.' : `Saved ${m.path}`);
    } else if (m.type === 'diag_export_error') {
      say(`Export failed: ${m.message}`);
    }
  });
  return () => setOpen(true);
}

function titlebar(): HTMLElement {
  let loaded: string | null = null;
  let variant: string | null = null;
  let busy = false;
  let offline = false;
  let image = false;
  let imaging = false;
  let gpu: { active: boolean; gpu_name: string | null; vram_used_mb: number | null; swaps: number; swap_hits: number; swap_misses: number } | null = null;
  const pcIc = pcMark(18);
  pcIc.classList.add('dim');
  const pcBtn = h('button', { class: 'tb-btn tb-pc', type: 'button', 'data-tip': 'PC Maxxer (Voice): talk, and Qwen 4 uses your computer', 'aria-label': 'PC Maxxer (Voice)', onclick: () => window.dispatchEvent(new CustomEvent('lmx:pcvoice')) });
  const dot = h('span', { class: 'status-dot' });
  const label = h('span', { class: 'tb-label' }, 'No model loaded');
  const gpuTag = h('span', { class: 'tb-gpu', style: { fontSize: '11px', opacity: '0.75', marginLeft: '6px', whiteSpace: 'nowrap' } });

  const nameOf = (id: string | null) => {
    const plan = store.load<Plan | null>('plan', null);
    const m = plan?.models.find((x) => x.id === id);
    return m?.short ?? m?.name ?? id ?? '';
  };
  const render = () => {
    const on = !!loaded || image;
    pill.classList.toggle('ok', on && !offline);
    pill.classList.toggle('bad', offline);
    pill.classList.toggle('busy', busy || imaging);
    label.textContent = offline ? 'Engine offline' : imaging ? 'Making an image…' : busy ? 'Loading…' : loaded ? `${withBits(nameOf(loaded), variant)} loaded` : image ? 'Qwen-Image-2.1 loaded' : 'No model loaded';
    gpuTag.textContent = gpu && !offline ? `GPU ${gpu.active ? 'busy' : 'idle'}${gpu.vram_used_mb == null ? '' : ` · VRAM ${(gpu.vram_used_mb / 1024).toFixed(1)} GB`}` : '';
    gpuTag.title = gpu ? `${gpu.gpu_name ?? 'GPU'}: compute queue ${gpu.active ? 'active' : 'idle'}. Model swaps ${gpu.swaps} (cache hits ${gpu.swap_hits}, misses ${gpu.swap_misses}).` : '';
  };
  on((m) => {
    if (m.type === 'gpu_status') gpu = m;
    if (m.type === 'hello') offline = false;
    if (m.type === 'engine_status') offline = !m.running;
    if (m.type === 'model_state') {
      loaded = m.loaded ? (m.model as string) : null;
      variant = m.loaded ? ((m.variant as string | null) ?? null) : null;
      image = !!m.image && !m.loaded;
      imaging = !!m.image_busy;
      busy = false;
    }
    if (m.type === 'load_start') busy = true;
    if (m.type === 'image_progress') {
      imaging = true;
      image = true;
    }
    if (m.type === 'image_done') imaging = false;
    if (m.type === 'pc_voice') {
      pcIc.classList.toggle('dim', !m.on || !m.ready);
      pcBtn.classList.toggle('on', !!m.on && !!m.ready);
      pcBtn.classList.toggle('wait', !!m.on && !m.ready);
    }
    if (m.type === 'error') busy = false;
    render();
  });

  // GPU badge polls `gpu_status`, routed in engine/src/main.rs via ipc::gpu_status.
  const GPU_STATUS_ENABLED = true;
  if (GPU_STATUS_ENABLED) {
    setInterval(() => {
      if (!offline) void send({ type: 'gpu_status' });
    }, 2000);
  }
  window.lmx.status().then((s) => {
    if (s && !s.running && s.error) {
      offline = true;
      render();
    }
  });
  const openMenu = () => window.dispatchEvent(new CustomEvent('lmx:model-menu', { detail: pill }));
  const pill = h('div', {
    class: 'status-pill', role: 'button', tabindex: '0', title: 'Load or offload a model',
    onclick: openMenu,
    onkeydown: (e: KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openMenu();
      }
    },
  }, dot, label, gpuTag, h('span', { class: 'tb-chev' }, icon('chevron', 12)));

  const openDiag = diagnosticsPanel();
  const diagBtn = h('button', { class: 'tb-btn', type: 'button', 'data-tip': 'Diagnostics: engine log, last hello and error, export', 'aria-label': 'Diagnostics', onclick: () => openDiag() }, icon('alert', 16));
  const themeBtn = h('button', { class: 'tb-btn', type: 'button' }) as HTMLButtonElement;
  const renderTheme = () => {
    const t = effectiveTheme();
    themeBtn.replaceChildren(themeMark(t === 'dark'));
    themeBtn.dataset.tip = t === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    themeBtn.setAttribute('aria-label', themeBtn.dataset.tip);
  };
  themeBtn.addEventListener('click', () => setThemePref(effectiveTheme() === 'dark' ? 'light' : 'dark'));
  onTheme(renderTheme);
  renderTheme();
  render();
  void send({ type: 'hello' });
  pcBtn.append(pcIc);
  return h('header', { class: 'titlebar' }, h('div', { class: 'brand' }, logo(20), h('span', { class: 'brand-name' }, 'Local', h('b', null, 'Maxxer'))), h('div', { class: 'tb-spacer' }), pill, pcBtn, diagBtn, themeBtn);
}
document.documentElement.classList.add(`os-${window.lmx.platform === 'darwin' ? 'mac' : window.lmx.platform === 'win32' ? 'win' : 'linux'}`);

function setWindowIcon(): void {
  const img = new Image();
  img.onload = () => {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const g = c.getContext('2d');
    if (!g) return;
    g.drawImage(img, 0, 0, 256, 256);
    void window.lmx.setIcon(c.toDataURL('image/png'));
  };
  img.src = 'logo.svg';
}

async function boot(): Promise<void> {
  const restore = await window.lmx.lsRestore();
  if (restore) store.restorePlain(restore);
  applyTheme();
  initTips();
  initEvents();
  const shell = document.getElementById('shell')!;
  const root = h('div', { class: 'root' });
  shell.append(titlebar(), root);
  setWindowIcon();
  const lock = await window.lmx.lockState();
  if (lock?.enabled) store.useVault(await lockScreen(root, lock.max, lock.fails));
  void initDownloads();

  const start = (step: 'welcome' | 'scan') =>
    runOnboarding(root, step, (r) => {
      runMain(root, r, () => start('scan'));
    });

  const onboarded = store.load<boolean>('onboarded', false);
  const hw = store.load<HwReport | null>('hw', null);
  const plan = store.load<Plan | null>('plan', null);
  const bench = store.load<Bench | null>('bench', null);
  if (onboarded && hw && plan && !window.lmx.onboard) {
    runMain(root, { hw: demoHw(hw), bench, plan: demoPlan(plan), modelId: store.load<string | null>('model', null) }, () => start('scan'));
  } else {
    start('welcome');
  }
}

void boot();
