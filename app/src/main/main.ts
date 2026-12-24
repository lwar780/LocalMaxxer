import { buildBundle } from './diagnostics';
import { app, BrowserWindow, clipboard, ClipboardItem, dialog, ipcMain, Menu, nativeImage, powerSaveBlocker, protocol, session, shell, systemPreferences } from 'electron';
import { readAttachment } from './attach.js';
import { UpdateInfo, checkUpdate, installUpdate } from './update.js';
import * as crypto from 'node:crypto';
import * as fsSync from 'node:fs';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { AgentBrowser, SearchEngine } from './agentBrowser';
import { DocResult, readDoc, writeDoc } from './docs';
import { Downloads, VariantSpec } from './downloads';
import { GgufProbe, headerFile, hubSearch, probeGguf, quantVariants, repoListing } from './hub';
import { EngineProcess } from './engine';
import { PcOverlay } from './pcOverlay';
import { Vault, runPendingWipe, scheduleWipe, validPin } from './vault';
import { VideoMaker, VideoToolResult } from './video';

runPendingWipe();

const UI_ROOT = path.resolve(__dirname, '..', '..', 'ui');
const BAR_HEIGHT = 39;
const isColor = (c: unknown): c is string => typeof c === 'string' && /^#[0-9a-f]{6}$/i.test(c);
const themeColors = (): { bar: string; symbols: string; back: string } => {
  const css = fsSync.readFileSync(path.join(UI_ROOT, 'styles.css'), 'utf8');
  const pick = (name: string) => new RegExp(`--${name}:\\s*(#[0-9a-f]{6})`, 'i').exec(css)?.[1] ?? '#000000';
  return { bar: pick('sidebar'), symbols: pick('text-2'), back: pick('bg') };
};
const ORIGIN = 'lmx://app';
if (process.env.LMX_PROFILE) app.setPath('userData', path.resolve(process.env.LMX_PROFILE));

const CSP = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self' data: blob:",
  "media-src 'self' blob:",
  "font-src 'self'",
  "connect-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join('; ');

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.json': 'application/json',
  '.woff2': 'font/woff2',
};

const ALLOWED = new Set(['hello', 'probe', 'bench', 'recommend', 'generate', 'cancel', 'load', 'unload', 'memory', 'gpu_status', 'config', 'tool_decision', 'tool_answer', 'task_stop', 'task_output', 'prime', 'transcribe', 'image', 'image_stop', 'image_status', 'image_load', 'diag_logs']);

protocol.registerSchemesAsPrivileged([
  { scheme: 'lmx', privileges: { standard: true, secure: true, supportFetchAPI: true, codeCache: true, stream: true } },
  { scheme: 'lmxv', privileges: { standard: true, secure: true, supportFetchAPI: true } },
]);

let win: BrowserWindow | null = null;
let engine: EngineProcess | null = null;
let engineStatus: { running: boolean; error: string | null } = { running: false, error: null };
const engineWait = new Map<string, { types: string[]; done: (m: Record<string, unknown>) => void }>();
function engineRequest(msg: Record<string, unknown>, types: string[], ms: number): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const id = String(msg.id);
    if (!engine || !engine.send(msg)) return reject(new Error('The engine is not running.'));
    const timer = setTimeout(() => {
      engineWait.delete(id);
      reject(new Error('timed out'));
    }, ms);
    engineWait.set(id, { types, done: (m) => { clearTimeout(timer); resolve(m); } });
  });
}
const pcOverlay = new PcOverlay(ORIGIN, (m) => engine?.send(m) ?? false, engineRequest, (m) => toUI(m));

interface Settings {
  modelsDir?: string;
  agentBrowser?: 'hidden' | 'visible';
  agentSearch?: SearchEngine;
  agentWorkspace?: string;
  maxSpeed?: boolean;
}

function settingsFile(): string {
  return path.join(app.getPath('userData'), 'settings.json');
}

function loadSettings(): Settings {
  try {
    return JSON.parse(fsSync.readFileSync(settingsFile(), 'utf8')) as Settings;
  } catch {
    return {};
  }
}

function saveSettings(s: Settings): void {
  try {
    fsSync.mkdirSync(path.dirname(settingsFile()), { recursive: true });
    fsSync.writeFileSync(settingsFile(), JSON.stringify(s, null, 2));
  } catch {
  }
}

function defaultModelsDir(): string {
  if (!app.isPackaged) return process.env.LMX_MODELS ? path.resolve(process.env.LMX_MODELS) : path.resolve(__dirname, '..', '..', '..', 'models');
  if (process.platform === 'win32') return path.join(process.env.LOCALAPPDATA ?? app.getPath('userData'), 'LocalMaxxer', 'models');
  if (process.platform === 'darwin') return path.join(app.getPath('home'), 'Library', 'Application Support', 'LocalMaxxer', 'models');
  return path.join(process.env.XDG_DATA_HOME || path.join(app.getPath('home'), '.local', 'share'), 'LocalMaxxer', 'models');
}

let settings: Settings = {};
const modelsDir = (): string => settings.modelsDir ?? defaultModelsDir();
const downloads = new Downloads(modelsDir, () => path.join(app.getPath('userData'), 'catalog.json'));

const MODEL_REPOS: Record<string, { repos?: string[]; query?: string }> = {
  'qwen4-35b-a3b': { repos: ['unsloth/Qwen4-35B-A3B-GGUF', 'ggml-org/Qwen4-35B-A3B-GGUF'] },
  'lfm2.5-8b-a1b': { repos: ['LiquidAI/LFM2.5-8B-A1B-GGUF', 'unsloth/LFM2.5-8B-A1B-GGUF'] },
};
const TRUSTED = ['unsloth', 'ggml-org', 'bartowski', 'lmstudio-community', 'Qwen', 'google', 'openai', 'mradermacher'];
const repoCache = new Map<string, { at: number; model: string; sha: string; variants: VariantSpec[]; probe: GgufProbe | null; error?: string }>();

function hfModelId(repo: string): string {
  return `hf-${repo.toLowerCase().replace(/[^a-z0-9._-]+/g, '-')}`.slice(0, 80);
}

async function repoInfo(repo: string, model: string) {
  const hit = repoCache.get(repo);
  if (hit && hit.model === model && Date.now() - hit.at < 10 * 60_000) return hit;
  const listing = await repoListing(repo);
  const variants = quantVariants(model, listing);
  let probe: GgufProbe | null = null;
  let error: string | undefined;
  if (variants.length) {
    const mid = variants[Math.floor(variants.length / 2)];
    try {
      probe = await probeGguf(repo, listing.sha, headerFile(mid));
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  }
  const out = { at: Date.now(), model, sha: listing.sha, variants, probe, error };
  repoCache.set(repo, out);
  return out;
}
const agentBrowser = new AgentBrowser((s) => toUI({ type: 'browser_state', ...s }));
const vault = new Vault(() => app.getPath('userData'));
const videoMaker = new VideoMaker(UI_ROOT, () => path.join(app.getPath('userData'), 'video-thumbs'), path.join(__dirname, 'videoPreload.js'));
videoMaker.speaker = (voice, lines, files) => speak(voice, lines, files);

const saveDirs = new Map<string, string>();

function saveRoots(kind: 'Videos' | 'Images'): string[] {
  return ['home', 'documents', 'userData'].flatMap((n) => {
    try {
      return [path.join(app.getPath(n as 'home'), n === 'userData' ? 'saved' : 'LocalMaxxer', kind)];
    } catch {
      return [];
    }
  });
}

function saveDir(kind: 'Videos' | 'Images'): string {
  const known = saveDirs.get(kind);
  if (known && fsSync.existsSync(known)) return known;
  const roots = saveRoots(kind);
  for (const dir of roots) {
    const probe = path.join(dir, `.write-${process.pid}`);
    try {
      fsSync.mkdirSync(dir, { recursive: true });
      fsSync.writeFileSync(probe, 'ok');
      fsSync.rmSync(probe, { force: true });
      saveDirs.set(kind, dir);
      return dir;
    } catch {
    }
  }
  return roots[0];
}

const videosDir = (): string => saveDir('Videos');
const imagesDir = (): string => saveDir('Images');
const latentOf = (p: string): string => path.join(app.getPath('userData'), 'image-latents', `${path.basename(p, path.extname(p))}.lat`);

async function finishImage(m: { path: string; bytes?: number; thumb?: string }): Promise<void> {
  try {
    const img = nativeImage.createFromPath(m.path);
    if (img.isEmpty()) return;
    const png = img.toPNG();
    await fs.writeFile(m.path, png);
    m.bytes = png.length;
    const dir = path.join(app.getPath('userData'), 'image-thumbs');
    await fs.mkdir(dir, { recursive: true });
    const { width, height } = img.getSize();
    const thumb = path.join(dir, `${path.basename(m.path, path.extname(m.path))}.jpg`);
    await fs.writeFile(thumb, (width >= height ? img.resize({ width: 320, quality: 'good' }) : img.resize({ height: 320, quality: 'good' })).toJPEG(82));
    m.thumb = thumb;
  } catch {
  }
}

const videoProjectsDir = (): string => path.join(app.getPath('userData'), 'video-projects');

async function runVideoTool(m: { id: string; call: string; args?: Record<string, string>; workspace?: string }): Promise<void> {
  const a = m.args ?? {};
  const action = String(a.action ?? 'render').trim().toLowerCase();
  const ws = m.workspace && fsSync.existsSync(m.workspace) ? m.workspace : videosDir();
  const inProjects = path.resolve(ws).toLowerCase().startsWith(path.resolve(videoProjectsDir()).toLowerCase() + path.sep);
  let r: VideoToolResult;
  try {
    if (action === 'play' || action === 'open' || action === 'show') {
      const arg = String(a.path ?? '').trim().replace(/^["']|["']$/g, '');
      let p = path.resolve(ws, arg);
      if (!fsSync.existsSync(p)) p = path.resolve(videosDir(), path.basename(arg));
      const url = videoMaker.mediaUrl(ORIGIN, p);
      r = url ? { ok: true, text: `Opened ${path.basename(p)} in the player.`, title: `Opened ${path.basename(p)}`, path: p } : { ok: false, text: `${path.basename(p) || 'That'} is not a video file that exists. Render the script first.`, title: 'Video not found' };
      if (url) toUI({ type: 'video_open', id: m.id, path: p, url });
    } else {
      r = await videoMaker.render(String(a.path ?? a.script ?? ''), ws, (pct) => toUI({ type: 'video_progress', id: m.id, call: m.call, pct }), inProjects ? videosDir() : undefined, { size: FORMAT_SIZES[videoPrefs.fmt], format: videoPrefs.fmt, voice: videoPrefs.voice, sound: videoPrefs.sound !== 'off', length: videoPrefs.len === 'auto' ? undefined : Number(videoPrefs.len) });
      if (r.ok && r.video) toUI({ type: 'video_done', id: m.id, call: m.call, video: r.video, url: videoMaker.mediaUrl(ORIGIN, r.video.path), thumbUrl: r.video.thumb ? videoMaker.mediaUrl(ORIGIN, r.video.thumb) : null });
    }
  } catch (e) {
    r = { ok: false, text: `Rendering failed: ${e instanceof Error ? e.message : String(e)}`, title: 'Video not rendered' };
  }
  engine?.send({ type: 'tool_output', id: m.id, call: m.call, ok: r.ok, text: r.text, title: r.title, model: r.model, path: r.path, added: 0, removed: 0 });
}
let wiping = false;

async function panic(): Promise<string[]> {
  const targets = [app.getPath('userData'), ...downloads.modelDirs()];
  if (!settings.modelsDir && app.isPackaged) targets.push(defaultModelsDir());
  if (process.env.LMX_PANIC_DRYRUN) {
    console.log(`[panic] dry run, would erase:\n${targets.join('\n')}`);
    return targets;
  }
  if (wiping) return targets;
  wiping = true;
  vault.lock();
  engine?.stop();
  engine = null;
  agentBrowser.close();
  for (const s of [session.defaultSession, session.fromPartition('persist:lmx-agent')]) {
    await Promise.allSettled([s.clearStorageData(), s.clearCache()]);
  }
  scheduleWipe(targets);
  const helper = `
const fs = require('fs');
const { spawn } = require('child_process');
const job = JSON.parse(process.argv[process.argv.length - 1]);
const alive = () => { try { process.kill(job.pid, 0); return true; } catch { return false; } };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  for (let i = 0; i < 150 && alive(); i++) await wait(100);
  await wait(700);
  for (const t of job.targets) {
    for (let k = 0; k < 12; k++) {
      try { fs.rmSync(t, { recursive: true, force: true }); break; } catch { await wait(500); }
    }
  }
  spawn(job.exe, job.args, { detached: true, stdio: 'ignore' }).unref();
})();`;
  const payload = JSON.stringify({ pid: process.pid, targets, exe: process.execPath, args: process.argv.slice(1) });
  const { spawn } = await import('node:child_process');
  spawn(process.execPath, ['-e', helper, payload], { detached: true, stdio: 'ignore', windowsHide: true, env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' } }).unref();
  setTimeout(() => app.exit(0), 300);
  return targets;
}

function defaultWorkspace(): string {
  const dir = path.join(app.getPath('documents'), 'LocalMaxxer');
  try {
    fsSync.mkdirSync(dir, { recursive: true });
  } catch {
  }
  return dir;
}

async function runBrowserTool(m: { id: string; call: string; name: string; args?: Record<string, string>; workspace?: string; resolved?: string; focus?: string }): Promise<void> {
  let r: DocResult;
  const a = m.args ?? {};
  try {
    if ((m.name === 'read' || m.name === 'write') && m.resolved) {
      const num = (v?: string) => (v && Number.isFinite(Number(v)) ? Number(v) : undefined);
      r = m.name === 'read' ? readDoc(m.resolved, num(a.offset), num(a.limit)) : await writeDoc(m.resolved, a.content ?? '');
    } else {
      const args = m.name === 'web_search' ? { action: 'search', query: a.query ?? '' } : m.name === 'web_fetch' ? { action: 'open', url: a.url ?? '' } : a;
      const limit = String(args.action ?? '').toLowerCase() === 'download' ? 150_000 : 60_000;
      r = await Promise.race([
        agentBrowser.run(args, { workspace: m.workspace, focus: m.focus }),
        new Promise<DocResult>((resolve) => setTimeout(() => resolve({ ok: false, text: 'The page took too long and was skipped. Try another page or answer with what you have.', title: 'Page timed out' }), limit)),
      ]);
    }
  } catch (e) {
    r = { ok: false, text: e instanceof Error ? e.message : String(e), title: m.name === 'browser' ? 'Browser error' : 'File error' };
  }
  engine?.send({ type: 'tool_output', id: m.id, call: m.call, ok: r.ok, text: r.text, title: r.title, model: r.model, path: r.path, added: r.added ?? 0, removed: r.removed ?? 0 });
}
function enginePath(): string {
  if (process.env.LMX_ENGINE) return process.env.LMX_ENGINE;
  const exe = process.platform === 'win32' ? 'lmx-engine.exe' : 'lmx-engine';
  return app.isPackaged
    ? path.join(process.resourcesPath, 'engine', exe)
    : path.resolve(__dirname, '..', '..', '..', 'engine', 'target', 'release', exe);
}

function toUI(msg: unknown): void {
  if (win && !win.isDestroyed()) win.webContents.send('lmx:event', msg);
}

function fromOurUI(frameUrl: string | undefined): boolean {
  return typeof frameUrl === 'string' && frameUrl.startsWith(ORIGIN + '/');
}

async function serveUI(request: Request): Promise<Response> {
  const url = new URL(request.url);
  if (url.host !== 'app') return new Response('not found', { status: 404 });
  let rel = decodeURIComponent(url.pathname);
  if (rel.startsWith('/__media/')) return videoMaker.serveMedia(rel, request);
  if (rel === '/' || rel === '') rel = '/index.html';
  const file = path.resolve(UI_ROOT, '.' + rel);
  if (!file.startsWith(UI_ROOT + path.sep)) return new Response('forbidden', { status: 403 });
  try {
    const data = await fs.readFile(file);
    return new Response(data, {
      status: 200,
      headers: {
        'Content-Type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream',
        'Content-Security-Policy': CSP,
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-cache',
      },
    });
  } catch {
    return new Response('not found', { status: 404 });
  }
}

function createWindow(): void {
  const mac = process.platform === 'darwin';
  const first = themeColors();
  const iconFile = ['icon.ico', 'icon.png'].map((n) => path.resolve(__dirname, '..', '..', 'assets', n)).find((p) => fsSync.existsSync(p) && (process.platform === 'win32' || p.endsWith('.png')));
  win = new BrowserWindow({
    width: 1320,
    height: 860,
    minWidth: 980,
    minHeight: 660,
    show: false,
    title: 'LocalMaxxer',
    ...(iconFile ? { icon: iconFile } : {}),
    backgroundColor: first.back,
    titleBarStyle: mac ? 'hiddenInset' : 'hidden',
    ...(mac ? { trafficLightPosition: { x: 14, y: 13 } } : { titleBarOverlay: { color: first.bar, symbolColor: first.symbols, height: BAR_HEIGHT } }),
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      additionalArguments: [...(process.env.LMX_DEMO === '1' ? ['--lmx-demo'] : []), ...(process.env.LMX_ONBOARD === '1' ? ['--lmx-onboard'] : [])],
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      webviewTag: false,
      spellcheck: false,
      devTools: !app.isPackaged,
    },
  });
  win.once('ready-to-show', () => win?.show());
  const uiLog = path.join(app.getPath('userData'), 'ui.log');
  try {
    fsSync.writeFileSync(uiLog, '');
  } catch {
  }
  const note = (line: string) => {
    try {
      fsSync.appendFileSync(uiLog, `[${new Date().toISOString()}] ${line}\n`);
    } catch {
    }
  };
  win.webContents.on('console-message', (e) => {
    if (e.level === 'warning' || e.level === 'error') note(`${e.level}: ${e.message} (${e.sourceId}:${e.lineNumber})`);
  });
  win.webContents.on('render-process-gone', (_e, d) => note(`renderer gone: ${d.reason}`));
  win.webContents.on('unresponsive', () => note('renderer unresponsive'));
  agentBrowser.setHost(win);
  pcOverlay.setHost(win);
  win.on('closed', () => {
    agentBrowser.close();
    pcOverlay.setHost(null);
    pcOverlay.close();
    win = null;
  });
  void win.loadURL(`${ORIGIN}/index.html`);
}

const FORMAT_SIZES: Record<string, { width: number; height: number }> = { tiktok: { width: 1080, height: 1920 }, youtube: { width: 1920, height: 1080 }, square: { width: 1080, height: 1080 } };
const VOICE_IDS = new Set(['off', 'us-male', 'us-female', 'uk-male', 'uk-female']);
const videoPrefs = { fmt: 'tiktok', len: 'auto', sound: 'on', voice: 'off' };
const ttsWait = new Map<string, { resolve: (m: Record<string, unknown>) => void; reject: (e: string) => void }>();

function speak(voice: string, lines: string[], files: string[]): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    if (!engine) return reject('The engine is not running.');
    const id = `tts-${crypto.randomBytes(6).toString('hex')}`;
    const timer = setTimeout(() => {
      ttsWait.delete(id);
      reject('The narrator took too long.');
    }, 15 * 60 * 1000);
    ttsWait.set(id, {
      resolve: (m) => {
        clearTimeout(timer);
        resolve(m);
      },
      reject: (e) => {
        clearTimeout(timer);
        reject(e);
      },
    });
    engine.send({ type: 'tts', id, voice, lines, files });
  });
}

/** Fetches the engine's diaglog ring (`diag_logs`). Never throws: failures come back in `error` so the export still gets written. */
async function fetchEngineDiag(filter: { n?: number; scope?: string; level?: string } = {}): Promise<{ logs: unknown[]; fatal: unknown | null; error: string | null }> {
  if (!engine || !engineStatus.running) return { logs: [], fatal: null, error: 'The engine is not running.' };
  try {
    const id = `diag-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const r = await engineRequest({ type: 'diag_logs', id, n: 2000, ...filter }, ['diag_logs'], 3000);
    return { logs: Array.isArray(r.logs) ? r.logs : [], fatal: r.fatal ?? null, error: null };
  } catch (err) {
    return { logs: [], fatal: null, error: err instanceof Error ? err.message : String(err) };
  }
}

/** Writes the diagnostics bundle to a user-chosen JSON file. Replies with diag_exported or diag_export_error. */
async function exportDiagnostics(): Promise<void> {
  try {
    const engineDiag = await fetchEngineDiag();
    const extra: Record<string, unknown> = {
      appVersion: app.getVersion(),
      engineRunning: engineStatus.running,
      engineError: engineStatus.error,
      maxSpeed: !!settings.maxSpeed,
      engineDiaglog: engineDiag.logs,
      engineDiaglogError: engineDiag.error,
      lastFatal: engineDiag.fatal,
    };
    const bundle = engine ? engine.buildDiagnosticBundle(extra) : buildBundle({ lastHello: null, lastError: null, logs: [] }, extra);
    const opts = { title: 'Export diagnostics', defaultPath: path.join(app.getPath('downloads'), `localmaxxer-diagnostics-${new Date().toISOString().replace(/[:.]/g, '-')}.json`), filters: [{ name: 'JSON', extensions: ['json'] }] };
    const r = win && !win.isDestroyed() ? await dialog.showSaveDialog(win, opts) : await dialog.showSaveDialog(opts);
    if (r.canceled || !r.filePath) return toUI({ type: 'diag_exported', canceled: true });
    await fsSync.promises.writeFile(r.filePath, JSON.stringify(bundle, null, 2), { mode: 0o600 });
    toUI({ type: 'diag_exported', path: r.filePath });
  } catch (err) {
    toUI({ type: 'diag_export_error', message: err instanceof Error ? err.message : String(err) });
  }
}

function startEngine(): void {
  engine = new EngineProcess(enginePath(), { LMX_MODELS: modelsDir(), ...(settings.maxSpeed ? { LMX_ALLCORES: '1' } : { LMX_NOPIPE: '1' }) });
  engine.on('message', (m) => {
    if (m && typeof m === 'object') pcOverlay.engineMessage(m);
    if (m && typeof m.id === 'string' && ttsWait.has(m.id)) {
      const w = ttsWait.get(m.id);
      if (m.type === 'tts_done') {
        ttsWait.delete(m.id);
        w?.resolve(m);
      } else if (m.type === 'error') {
        ttsWait.delete(m.id);
        w?.reject(String(m.message ?? 'The narrator failed.'));
      }
      return;
    }
    if (m && typeof m.id === 'string' && engineWait.has(m.id)) {
      const w = engineWait.get(m.id)!;
      if (w.types.includes(String(m.type)) || m.type === 'error') {
        engineWait.delete(m.id);
        w.done(m);
      }
      return;
    }
    if (m && typeof m.id === 'string' && pcOverlay.owns(m.id)) {
      const hidden = pcOverlay.hides(m.id);
      pcOverlay.onEngine(m);
      if (hidden) return;
    }
    if (m && m.type === 'tool_exec') void (m.name === 'video' ? runVideoTool(m) : runBrowserTool(m));
    if (m && m.type === 'image_done' && typeof m.path === 'string') {
      void finishImage(m).then(() => toUI(m));
      return;
    }
    // Engine reports the adapter via gpu_status (gpu_name) but no active-backend field, so backend stays null.
    if (m && m.type === 'gpu_status') {
      toUI({ type: 'backend_status', adapter: typeof m.gpu_name === 'string' ? m.gpu_name : null, backend: null, vramTotalMb: typeof m.vram_total_mb === 'number' ? m.vram_total_mb : null });
    }
    // Vague load errors ("not downloaded yet", etc.) get the exact on-disk shard condition attached, copyable.
    if (m && m.type === 'error' && typeof m.message === 'string' && /not downloaded|failed to load|could not load|load failed|GGUF|magic|shard/i.test(m.message)) {
      const detail = downloads.damageReport();
      if (detail) {
        toUI({ ...m, detail: `Shard check:\n${detail}` });
        return;
      }
    }
    if (m && m.type === 'error' && typeof m.message === 'string' && m.message.startsWith('model-damaged:')) {
      const model = m.message.slice(14);
      toUI({ ...m, message: 'A model file on your drive is damaged. Checking the files now; a repair download button appears here in a minute or two.' });
      void downloads.repair(model);
      return;
    }
    toUI(m);
  });
  const logFile = path.join(app.getPath('userData'), 'engine.log');
  try {
    fsSync.writeFileSync(logFile, '');
  } catch {
  }
  engine.on('log', (line: string) => {
    console.log(`[engine] ${line}`);
    pcOverlay.engineLog(line);
    toUI({ type: 'diag_line', line });
    try {
      if (fsSync.statSync(logFile).size < 4_000_000) fsSync.appendFileSync(logFile, `[${new Date().toISOString()}] ${line}\n`);
    } catch {
    }
  });
  engine.on('status', (s: { running: boolean; error: string | null }) => {
    engineStatus = s;
    if (s.error) toUI({ type: 'diag_fatal', message: s.error });
    if (!s.running && pcOverlay.running()) pcOverlay.close();
    toUI({ type: 'engine_status', ...s });
  });
  engine.start();
}

app.setName('LocalMaxxer');
if (process.platform === 'win32') app.setAppUserModelId('LocalMaxxer');
app.commandLine.appendSwitch('disable-features', 'MediaRouter,DialMediaRouteProvider,CastMediaRouteProvider,WebRtcHideLocalIpsWithMdns,GlobalMediaControls');
app.commandLine.appendSwitch('force-webrtc-ip-handling-policy', 'disable_non_proxied_udp');
const PURGE_FLAG = (): string => path.join(app.getPath('userData'), 'purge-local-storage');
const RESTORE_FILE = (): string => path.join(app.getPath('userData'), 'restore-settings.json');
const BLOB_DIR = (): string => path.join(app.getPath('userData'), 'attachments');
const BLOB_ID = /^[a-z0-9_-]{6,48}$/i;
const blobFiles = (): string[] => {
  try {
    return fsSync.readdirSync(BLOB_DIR()).filter((n) => n.endsWith('.bin')).map((n) => path.join(BLOB_DIR(), n));
  } catch {
    return [];
  }
};
try {
  if (fsSync.existsSync(PURGE_FLAG())) {
    fsSync.rmSync(path.join(app.getPath('userData'), 'Local Storage'), { recursive: true, force: true });
    fsSync.rmSync(path.join(app.getPath('userData'), 'Session Storage'), { recursive: true, force: true });
    fsSync.rmSync(PURGE_FLAG(), { force: true });
  }
} catch {
}
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (win) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  });

  app.whenReady().then(() => {
    settings = loadSettings();
    agentBrowser.engine = settings.agentSearch ?? 'duckduckgo';
    protocol.handle('lmx', serveUI);
    videoMaker.init();
    ipcMain.handle('lmx:mediaUrl', (e, p: unknown) => (fromOurUI(e.senderFrame?.url) && typeof p === 'string' ? videoMaker.mediaUrl(ORIGIN, p) : null));
    ipcMain.handle('lmx:existing', (e, list: unknown) => (fromOurUI(e.senderFrame?.url) && Array.isArray(list) ? list.filter((p): p is string => typeof p === 'string' && fsSync.existsSync(p)) : []));
    ipcMain.handle('lmx:videosDir', (e) => (fromOurUI(e.senderFrame?.url) ? videosDir() : null));
ipcMain.handle('lmx:videoPrefs', (e, p: unknown) => {
  if (!fromOurUI(e.senderFrame?.url) || !p || typeof p !== 'object') return false;
  const q = p as { fmt?: unknown; len?: unknown; sound?: unknown; voice?: unknown };
  if (q.sound === 'on' || q.sound === 'off') videoPrefs.sound = q.sound;
  if (typeof q.len === 'string' && (q.len === 'auto' || (/^\d+$/.test(q.len) && Number(q.len) >= 1 && Number(q.len) <= 300))) videoPrefs.len = q.len;
  if (typeof q.fmt === 'string' && FORMAT_SIZES[q.fmt]) videoPrefs.fmt = q.fmt;
  if (typeof q.voice === 'string' && VOICE_IDS.has(q.voice)) videoPrefs.voice = q.voice;
  return true;
});
    ipcMain.handle('lmx:imagesDir', (e) => (fromOurUI(e.senderFrame?.url) ? imagesDir() : null));
    ipcMain.handle('lmx:copyImage', async (e, p: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof p !== 'string' || !/\.(png|jpe?g|webp)$/i.test(p) || !fsSync.existsSync(p)) return false;
      const img = nativeImage.createFromPath(p);
      if (img.isEmpty()) return false;
      try {
        await clipboard.write([new ClipboardItem({ 'image/png': new Blob([new Uint8Array(img.toPNG())], { type: 'image/png' }) })]);
        return true;
      } catch {
        return false;
      }
    });
    ipcMain.handle('lmx:deleteVideo', async (e, req: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !req || typeof req !== 'object') return 0;
      const { files, folder } = req as { files?: unknown; folder?: unknown };
      const under = (p: string, root: string) => path.resolve(p).toLowerCase().startsWith(path.resolve(root).toLowerCase() + path.sep);
      const thumbs = path.join(app.getPath('userData'), 'video-thumbs');
      let n = 0;
      for (const f of Array.isArray(files) ? files : []) {
        if (typeof f !== 'string' || !fsSync.existsSync(f)) continue;
        const ithumbs = path.join(app.getPath('userData'), 'image-thumbs');
        const ok = (saveRoots('Videos').some((d) => under(f, d)) && /\.(mp4|webm|m4v|mov)$/i.test(f)) || (saveRoots('Images').some((d) => under(f, d)) && /\.(png|jpe?g|webp)$/i.test(f)) || (under(f, thumbs) && /\.jpg$/i.test(f)) || (under(f, ithumbs) && /\.jpg$/i.test(f)) || under(f, videoProjectsDir());
        if (!ok) continue;
        try {
          if (under(f, thumbs) || under(f, ithumbs)) fsSync.rmSync(f, { force: true });
          else await shell.trashItem(path.resolve(f));
          if (/\.png$/i.test(f) && saveRoots('Images').some((d) => under(f, d))) fsSync.rmSync(latentOf(f), { force: true });
          n += 1;
        } catch {
        }
      }
      if (typeof folder === 'string' && under(folder, videoProjectsDir()) && fsSync.existsSync(folder)) {
        try {
          await shell.trashItem(path.resolve(folder));
          n += 1;
        } catch {
        }
      }
      return n;
    });
    ipcMain.handle('lmx:videoWorkspace', (e, id: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof id !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(id)) return null;
      const dir = path.join(videoProjectsDir(), id);
      try {
        fsSync.mkdirSync(dir, { recursive: true });
        return dir;
      } catch {
        return null;
      }
    });

    session.defaultSession.setPermissionRequestHandler((_wc, perm, cb, details) => {
      const audioOnly = perm === 'media' && ((details as { mediaTypes?: string[] }).mediaTypes ?? []).every((t) => t === 'audio');
      cb(audioOnly && (details.requestingUrl ?? '').startsWith(ORIGIN));
    });
    session.defaultSession.setPermissionCheckHandler((_wc, perm, origin) => perm === 'media' && (origin ?? '').startsWith(ORIGIN));

    ipcMain.handle('lmx:send', (e, msg: unknown) => {
      if (!fromOurUI(e.senderFrame?.url)) return false;
      if (!msg || typeof msg !== 'object') return false;
      const type = (msg as { type?: unknown }).type;
      if (type === 'diag_state') {
        const lastHello = engine?.getLastHello() ?? null;
        const lastError = engine?.getLastError() ?? null;
        void fetchEngineDiag({ n: 1 }).then((d) => toUI({ type: 'diag_state', lastHello, lastError, lastFatal: d.fatal, diagError: d.error }));
        return true;
      }
      if (type === 'diag_export') {
        void exportDiagnostics();
        return true;
      }
      if (typeof type !== 'string' || !ALLOWED.has(type)) return false;
      if (type === 'image') {
        const im = msg as Record<string, unknown>;
        if (typeof im.out === 'string' && im.out) im.latent_out = latentOf(im.out);
        if (typeof im.edit_of === 'string' && im.edit_of) {
          const l = latentOf(im.edit_of);
          if (fsSync.existsSync(l)) im.init = l;
        }
        delete im.edit_of;
      }
      if (type === 'generate') {
        const g = msg as { id?: unknown; agent?: { pc?: unknown } };
        if (g.agent?.pc === true && typeof g.id === 'string') {
          const ok = engine?.send(msg) ?? false;
          if (ok) pcOverlay.start(g.id);
          return ok;
        }
      }
      if (type === 'tool_answer') pcOverlay.answered((msg as { id?: unknown }).id);
      return engine?.send(msg) ?? false;
    });

    ipcMain.handle('lmx:status', (e) => (fromOurUI(e.senderFrame?.url) ? engineStatus : null));

    ipcMain.handle('lmx:downloads', async (e) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      return { dir: modelsDir(), items: await downloads.list() };
    });

    ipcMain.handle('lmx:hubSearch', async (e, q: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof q !== 'string' || q.length > 120) return null;
      try {
        return { hits: await hubSearch(q.trim() || 'MoE GGUF') };
      } catch (err) {
        return { error: err instanceof Error ? err.message : String(err) };
      }
    });

    ipcMain.handle('lmx:modelRepos', async (e, model: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof model !== 'string') return null;
      const spec = MODEL_REPOS[model];
      if (!spec) return { repos: [] };
      if (spec.repos) return { repos: spec.repos };
      try {
        const hits = await hubSearch(spec.query ?? model, 40);
        const ok = hits.filter((h) => TRUSTED.includes(h.repo.split('/')[0]) && /gguf/i.test(h.repo));
        return { repos: (ok.length ? ok : hits).slice(0, 4).map((h) => h.repo) };
      } catch (err) {
        return { repos: [], error: err instanceof Error ? err.message : String(err) };
      }
    });

    ipcMain.handle('lmx:hubRepo', async (e, repo: unknown, model: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof repo !== 'string' || !/^[\w.-]+\/[\w.-]+$/.test(repo)) return null;
      const id = typeof model === 'string' && model ? model : hfModelId(repo);
      try {
        const info = await repoInfo(repo, id);
        const states = await downloads.list();
        return {
          repo, model: id, probe: info.probe, error: info.error,
          variants: info.variants.map((v) => ({ id: v.id, label: v.label, note: v.note, bytes: v.files.reduce((s, f) => s + f.bytes, 0), parts: v.files.length, status: states.find((s) => s.model === id && s.variant === v.id)?.status ?? 'missing' })),
        };
      } catch (err) {
        return { repo, model: id, error: err instanceof Error ? err.message : String(err), variants: [], probe: null };
      }
    });

    ipcMain.handle('lmx:hubAdd', async (e, repo: unknown, variant: unknown, model: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof repo !== 'string' || typeof variant !== 'string') return { ok: false, error: 'bad request' };
      const id = typeof model === 'string' && model ? model : hfModelId(repo);
      try {
        const info = await repoInfo(repo, id);
        if (!info.probe?.moe) return { ok: false, error: 'LocalMaxxer only runs mixture-of-experts (MoE) models, and this one is not MoE.' };
        const v = info.variants.find((x) => x.id === variant);
        if (!v) return { ok: false, error: 'That version is no longer in the repository.' };
        downloads.register(v);
        void downloads.start(id, v.id);
        return { ok: true, model: id };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    });

    ipcMain.handle('lmx:download', async (e, req: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !req || typeof req !== 'object') return false;
      const { action, model, variant } = req as { action?: unknown; model?: unknown; variant?: unknown };
      if (typeof model !== 'string' || typeof variant !== 'string' || !downloads.find(model, variant)) return false;
      if (action === 'start') {
        void downloads.start(model, variant);
        if (variant !== 'turbo' && downloads.find(model, 'turbo')) void downloads.start(model, 'turbo');
      }
      else if (action === 'pause') downloads.pause(model, variant);
      else if (action === 'remove') {
        engine?.send({ type: 'unload' });
        await new Promise((r) => setTimeout(r, 1500));
        await downloads.remove(model, variant);
      } else return false;
      return true;
    });

    ipcMain.handle('lmx:theme', (e, colors: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !win || !colors || typeof colors !== 'object') return false;
      const { bar, symbols, back } = colors as Record<string, unknown>;
      if (!isColor(bar) || !isColor(symbols) || !isColor(back)) return false;
      if (process.platform !== 'darwin') win.setTitleBarOverlay({ color: bar, symbolColor: symbols, height: BAR_HEIGHT });
      win.setBackgroundColor(back);
      return true;
    });

    ipcMain.handle('lmx:agentSettings', (e, patch: unknown) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      if (patch && typeof patch === 'object') {
        const p = patch as { browser?: unknown; search?: unknown; workspace?: unknown };
        if (p.browser === 'hidden' || p.browser === 'visible') settings.agentBrowser = p.browser;
        if (p.search === 'duckduckgo' || p.search === 'bing' || p.search === 'brave') settings.agentSearch = p.search;
        if (typeof p.workspace === 'string' && fsSync.existsSync(p.workspace)) settings.agentWorkspace = p.workspace;
        saveSettings(settings);
      }
      agentBrowser.engine = settings.agentSearch ?? 'duckduckgo';
      return { browser: settings.agentBrowser ?? 'hidden', search: settings.agentSearch ?? 'duckduckgo', workspace: settings.agentWorkspace ?? defaultWorkspace() };
    });

    ipcMain.handle('lmx:perf', (e, patch: unknown) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      if (patch && typeof patch === 'object' && typeof (patch as { maxSpeed?: unknown }).maxSpeed === 'boolean') {
        const want = (patch as { maxSpeed: boolean }).maxSpeed;
        if (want !== !!settings.maxSpeed) {
          settings = { ...settings, maxSpeed: want };
          saveSettings(settings);
          const old = engine;
          engine = null;
          old?.removeAllListeners();
          old?.stop();
          setTimeout(startEngine, 900);
        }
      }
      return { maxSpeed: !!settings.maxSpeed };
    });

    ipcMain.handle('lmx:chooseWorkspace', async (e) => {
      if (!fromOurUI(e.senderFrame?.url) || !win) return null;
      const r = await dialog.showOpenDialog(win, { title: 'Choose the folder the agent works in', defaultPath: settings.agentWorkspace ?? defaultWorkspace(), properties: ['openDirectory', 'createDirectory'] });
      if (r.canceled || !r.filePaths[0]) return null;
      return r.filePaths[0];
    });

    ipcMain.handle('lmx:showAgentBrowser', (e) => fromOurUI(e.senderFrame?.url));

    ipcMain.handle('lmx:blobPut', (e, id: unknown, data: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof id !== 'string' || !BLOB_ID.test(id) || typeof data !== 'string') return false;
      if (vault.state().enabled && !vault.state().unlocked) return false;
      fsSync.mkdirSync(BLOB_DIR(), { recursive: true });
      fsSync.writeFileSync(path.join(BLOB_DIR(), `${id}.bin`), vault.seal(Buffer.from(data, 'utf8')));
      return true;
    });
    ipcMain.handle('lmx:blobGet', (e, id: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof id !== 'string' || !BLOB_ID.test(id)) return null;
      try {
        return vault.open(fsSync.readFileSync(path.join(BLOB_DIR(), `${id}.bin`)))?.toString('utf8') ?? null;
      } catch {
        return null;
      }
    });
    ipcMain.handle('lmx:blobDrop', (e, ids: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !Array.isArray(ids)) return false;
      for (const id of ids) if (typeof id === 'string' && BLOB_ID.test(id)) fsSync.rmSync(path.join(BLOB_DIR(), `${id}.bin`), { force: true });
      return true;
    });

    let lastUpdate: UpdateInfo | null = null;
    ipcMain.handle('lmx:updateCheck', async (e) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      lastUpdate = await checkUpdate();
      return lastUpdate;
    });
    ipcMain.handle('lmx:updateInstall', async (e) => {
      if (!fromOurUI(e.senderFrame?.url) || !lastUpdate) return 'Check for updates first.';
      return installUpdate(lastUpdate, (done, total) => toUI({ type: 'update_progress', done, total }));
    });

    ipcMain.handle('lmx:pickFiles', async (e) => {
      if (!fromOurUI(e.senderFrame?.url) || !win) return [];
      const r = await dialog.showOpenDialog(win, { title: 'Add files to the chat', properties: ['openFile', 'multiSelections'] });
      if (r.canceled) return [];
      return r.filePaths.slice(0, 20).map(readAttachment);
    });

    ipcMain.handle('lmx:readFiles', (e, paths: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !Array.isArray(paths)) return [];
      return paths.filter((p): p is string => typeof p === 'string' && path.isAbsolute(p)).slice(0, 20).map(readAttachment);
    });

    ipcMain.handle('lmx:lockState', (e) => (fromOurUI(e.senderFrame?.url) ? vault.state() : null));
    ipcMain.handle('lmx:unlock', (e, pin: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !validPin(pin)) return { ok: false, left: vault.state().max - vault.state().fails, wipe: false };
      const r = vault.unlock(pin);
      if (!r.ok && r.wipe) setTimeout(() => void panic(), 900);
      return r;
    });
    ipcMain.handle('lmx:lockEnable', (e, pin: unknown, data: unknown, plain: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !validPin(pin) || !data || typeof data !== 'object') return false;
      vault.enable(pin, data as Record<string, unknown>, blobFiles());
      fsSync.writeFileSync(RESTORE_FILE(), JSON.stringify(plain && typeof plain === 'object' ? plain : {}));
      fsSync.writeFileSync(PURGE_FLAG(), '1');
      setTimeout(() => {
        app.relaunch();
        app.exit(0);
      }, 1600);
      return true;
    });
    ipcMain.handle('lmx:lsRestore', (e) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      try {
        const v = JSON.parse(fsSync.readFileSync(RESTORE_FILE(), 'utf8')) as Record<string, string>;
        fsSync.rmSync(RESTORE_FILE(), { force: true });
        return v;
      } catch {
        return null;
      }
    });
    ipcMain.handle('lmx:lockDisable', (e, pin: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !validPin(pin)) return { ok: false, left: 0, wipe: false };
      const r = vault.disable(pin, blobFiles());
      if (!r.ok && r.wipe) setTimeout(() => void panic(), 900);
      return r;
    });
    ipcMain.handle('lmx:vaultSave', (e, data: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !data || typeof data !== 'object') return false;
      return vault.save(data as Record<string, unknown>);
    });
    ipcMain.handle('lmx:lockNow', (e) => {
      if (!fromOurUI(e.senderFrame?.url) || !vault.state().enabled) return false;
      vault.lock();
      agentBrowser.close();
      win?.webContents.reload();
      return true;
    });
    ipcMain.handle('lmx:panic', async (e) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      return panic();
    });

    let awake = -1;
    ipcMain.handle('lmx:keepAwake', (e, on: unknown) => {
      if (!fromOurUI(e.senderFrame?.url)) return false;
      if (on === true && awake < 0) awake = powerSaveBlocker.start('prevent-app-suspension');
      if (on !== true && awake >= 0) {
        powerSaveBlocker.stop(awake);
        awake = -1;
      }
      return true;
    });

    ipcMain.handle('lmx:browserBounds', (e, r: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !win) return false;
      const ok = r && typeof r === 'object' && ['x', 'y', 'width', 'height'].every((k) => typeof (r as Record<string, unknown>)[k] === 'number');
      agentBrowser.show(ok ? { x: Math.round((r as Electron.Rectangle).x), y: Math.round((r as Electron.Rectangle).y), width: Math.round((r as Electron.Rectangle).width), height: Math.round((r as Electron.Rectangle).height) } : null);
      return true;
    });

    ipcMain.handle('lmx:browserNav', (e, action: unknown, arg: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof action !== 'string') return false;
      return agentBrowser.userNav(action, typeof arg === 'number' || typeof arg === 'string' ? arg : undefined);
    });

    ipcMain.handle('lmx:showItem', (e, p: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof p !== 'string' || !fsSync.existsSync(p)) return false;
      shell.showItemInFolder(p);
      return true;
    });

    ipcMain.handle('lmx:pcPermission', (e) => {
      if (!fromOurUI(e.senderFrame?.url)) return null;
      const mac = process.platform === 'darwin';
      return {
        platform: process.platform,
        accessibility: mac ? systemPreferences.isTrustedAccessibilityClient(false) : true,
        microphone: mac ? systemPreferences.getMediaAccessStatus('microphone') : 'granted',
        wayland: process.platform === 'linux' && (process.env.XDG_SESSION_TYPE === 'wayland' || (!!process.env.WAYLAND_DISPLAY && !process.env.DISPLAY)),
      };
    });

    ipcMain.handle('lmx:pcPermissionAsk', async (e, kind: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || process.platform !== 'darwin') return false;
      const pane = (p: string) => void shell.openExternal(`x-apple.systempreferences:com.apple.preference.security?${p}`);
      if (kind === 'accessibility') {
        const ok = systemPreferences.isTrustedAccessibilityClient(true);
        if (!ok) pane('Privacy_Accessibility');
        return ok;
      }
      if (kind === 'microphone') return systemPreferences.askForMediaAccess('microphone');
      if (kind === 'input') {
        pane('Privacy_ListenEvent');
        return true;
      }
      return false;
    });

    ipcMain.handle('lmx:pcVoice', (e, cfg: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !cfg || typeof cfg !== 'object') return false;
      const c = cfg as { whisper?: unknown; lang?: unknown; mic?: unknown; gen?: { model?: unknown; variant?: unknown; context?: unknown; turbo?: unknown; think_limit?: unknown } };
      const g = c.gen ?? {};
      if (typeof c.whisper !== 'string' || !/^[\w.-]{1,40}$/.test(c.whisper) || typeof g.model !== 'string' || !/^[\w.-]{1,80}$/.test(g.model)) return false;
      return pcOverlay.startVoice({
        whisper: c.whisper,
        lang: typeof c.lang === 'string' ? c.lang.slice(0, 12) : 'auto',
        mic: typeof c.mic === 'string' ? c.mic.slice(0, 200) : 'default',
        gen: {
          model: g.model,
          variant: typeof g.variant === 'string' ? g.variant.slice(0, 80) : undefined,
          context: typeof g.context === 'number' && g.context > 0 ? Math.min(g.context, 1_048_576) : 32768,
          turbo: g.turbo === true,
          think_limit: typeof g.think_limit === 'number' ? g.think_limit : undefined,
        },
      });
    });

    ipcMain.handle('lmx:openMediaDir', async (e, kind: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || (kind !== 'videos' && kind !== 'images')) return false;
      const dir = kind === 'videos' ? videosDir() : imagesDir();
      try {
        fsSync.mkdirSync(dir, { recursive: true });
      } catch {
        return false;
      }
      return (await shell.openPath(dir)) === '';
    });

    ipcMain.handle('lmx:copy', (e, text: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || typeof text !== 'string' || text.length > 8_000_000) return false;
      clipboard.writeText(text);
      return true;
    });

    ipcMain.handle('lmx:reveal', async (e, req: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !req || typeof req !== 'object') return false;
      const { model, variant } = req as { model?: unknown; variant?: unknown };
      if (typeof model !== 'string' || typeof variant !== 'string') return false;
      const dir = downloads.folder(model, variant);
      if (!dir) return false;
      const target = fsSync.existsSync(dir) ? dir : modelsDir();
      return (await shell.openPath(target)) === '';
    });

    ipcMain.handle('lmx:chooseModelsDir', async (e) => {
      if (!fromOurUI(e.senderFrame?.url) || !win) return null;
      if (downloads.busy()) return { dir: modelsDir(), error: 'Pause downloads before changing the model folder.' };
      const r = await dialog.showOpenDialog(win, { title: 'Choose a folder for model files', defaultPath: modelsDir(), properties: ['openDirectory', 'createDirectory'] });
      if (r.canceled || !r.filePaths[0]) return { dir: modelsDir(), error: null };
      settings = { ...settings, modelsDir: r.filePaths[0] };
      saveSettings(settings);
      const old = engine;
      engine = null;
      old?.removeAllListeners();
      old?.stop();
      setTimeout(startEngine, 900);
      return { dir: modelsDir(), error: null };
    });

    downloads.on('state', (s) => toUI({ type: 'download', ...s }));

    ipcMain.handle('lmx:setIcon', (e, dataUrl: unknown) => {
      if (!fromOurUI(e.senderFrame?.url) || !win) return false;
      if (typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/png;base64,') || dataUrl.length > 2_000_000) return false;
      const img = nativeImage.createFromDataURL(dataUrl);
      if (img.isEmpty()) return false;
      win.setIcon(img);
      return true;
    });

    startEngine();
    createWindow();
    void downloads.list().then((items) => {
      for (const it of items) {
        if (it.variant === 'turbo' || it.status !== 'done' || !downloads.find(it.model, 'turbo')) continue;
        const t = items.find((x) => x.model === it.model && x.variant === 'turbo');
        if (!t || (t.status !== 'done' && t.status !== 'downloading')) void downloads.start(it.model, 'turbo');
      }
    }).catch(() => undefined);
  });

  app.on('web-contents-created', (_e, contents) => {
    contents.on('will-navigate', (ev, url) => {
      if (!url.startsWith(ORIGIN + '/')) ev.preventDefault();
    });
    contents.setWindowOpenHandler(() => ({ action: 'deny' }));
    contents.on('will-attach-webview', (ev) => ev.preventDefault());
    contents.on('context-menu', (_ev, p) => {
      const f = p.editFlags;
      const items: Electron.MenuItemConstructorOptions[] = [];
      if (p.isEditable) {
        items.push({ role: 'undo', enabled: f.canUndo }, { role: 'redo', enabled: f.canRedo }, { type: 'separator' });
        items.push({ role: 'cut', enabled: f.canCut }, { role: 'copy', enabled: f.canCopy }, { role: 'paste', enabled: f.canPaste }, { type: 'separator' }, { role: 'selectAll' });
      } else if (p.selectionText.trim()) {
        items.push({ role: 'copy' }, { type: 'separator' }, { role: 'selectAll' });
      } else {
        items.push({ role: 'selectAll' });
      }
      Menu.buildFromTemplate(items).popup();
    });  });

  app.on('before-quit', () => {
    downloads.pauseAll();
    agentBrowser.close();
    engine?.stop();
  });
  app.on('will-quit', () => engine?.killNow());
  app.on('window-all-closed', () => app.quit());
}
