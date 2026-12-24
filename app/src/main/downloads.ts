import { utilityProcess, UtilityProcess } from 'electron';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import * as fs from 'node:fs';
import * as fsp from 'node:fs/promises';
import * as path from 'node:path';

export interface FileSpec {
  path: string;
  bytes: number;
  sha256: string;
  url?: string;
}

export interface VariantSpec {
  model: string;
  id: string;
  label: string;
  note: string;
  repo: string;
  revision: string;
  dir: string;
  files: FileSpec[];
}

export const VARIANTS: VariantSpec[] = [
  {
    model: 'qwen4-35b-a3b',
    id: 'q4_k_m',
    label: 'Standard 4-bit',
    note: 'Q4_K_M from ggml-org',
    repo: 'ggml-org/Qwen4-35B-A3B-GGUF',
    revision: 'a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11',
    dir: 'ggml-org-Q4_K_M',
    files: [
      { path: 'Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf', bytes: 10948032, sha256: '3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c' },
      { path: 'Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf', bytes: 27989660224, sha256: '5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634' },
      { path: 'Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf', bytes: 4897230240, sha256: '70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7' },
    ],
  },
  {
    model: 'qwen4-35b-a3b',
    id: 'ud_iq2_xxs',
    label: 'Compact 2-bit',
    note: 'UD-IQ2_XXS from Unsloth, made for 16 GB RAM',
    repo: 'unsloth/Qwen4-35B-A3B-GGUF',
    revision: '252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c',
    dir: 'unsloth-UD-IQ2_XXS',
    files: [
      { path: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', bytes: 11876524128, sha256: 'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b' },
      { path: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf', bytes: 11520258240, sha256: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' },
    ],
  },
  {
    model: 'qwen4-35b-a3b',
    id: 'ud_q5_k_m',
    label: 'High 5-bit',
    note: 'UD-Q5_K_M from Unsloth, made for 32 GB RAM',
    repo: 'unsloth/Qwen4-35B-A3B-GGUF',
    revision: '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
    dir: 'unsloth-UD-Q5_K_M',
    files: [
      { path: 'UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf', bytes: 27017822816, sha256: 'c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d' },
      { path: 'UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf', bytes: 15360344256, sha256: '936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e' },
    ],
  },
  {
    model: 'qwen4-35b-a3b',
    id: 'q8_0',
    label: 'Near-lossless 8-bit',
    note: 'Q8_0 from ggml-org, made for 64 GB RAM',
    repo: 'ggml-org/Qwen4-35B-A3B-GGUF',
    revision: 'a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11',
    dir: 'ggml-org-Q8_0',
    files: [
      { path: 'Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf', bytes: 10948032, sha256: 'b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97' },
      { path: 'Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf', bytes: 42619392576, sha256: '3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7' },
      { path: 'Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf', bytes: 6373625248, sha256: '1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d' },
    ],
  },
];

const WHISPER = { repo: 'ggerganov/whisper.cpp', revision: '5359861c739e955e79d9a303bcbc70fb988958b1' };
VARIANTS.push(
  { model: 'whisper', id: 'base', label: 'Whisper Base', note: '148 MB · fastest, good for clear speech', ...WHISPER, dir: 'base', files: [{ path: 'ggml-base.bin', bytes: 147951465, sha256: '60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe' }] },
  { model: 'whisper', id: 'small', label: 'Whisper Small', note: '488 MB · more accurate, still quick', ...WHISPER, dir: 'small', files: [{ path: 'ggml-small.bin', bytes: 487601967, sha256: '1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b' }] },
  { model: 'whisper', id: 'turbo', label: 'Whisper Large v3 Turbo', note: '574 MB · most accurate, slower on CPU', ...WHISPER, dir: 'turbo', files: [{ path: 'ggml-large-v3-turbo-q5_0.bin', bytes: 574041195, sha256: '394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2' }] },
);

VARIANTS.push(
  { model: 'lfm2.5-8b-a1b', id: 'LiquidAI-Q4_K_M', label: 'Q4_K_M · 4-bit', note: 'Q4_K_M from LiquidAI · 5.2 GB', repo: 'LiquidAI/LFM2.5-8B-A1B-GGUF', revision: '49c14831707011e64d70b2ebd8462ba08d608434', dir: 'LiquidAI-Q4_K_M', files: [{ path: 'LFM2.5-8B-A1B-Q4_K_M.gguf', bytes: 5155564768, sha256: '4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0' }] },
);

VARIANTS.push(
  { model: 'qwen4-35b-a3b', id: 'turbo', label: 'Turbo drafter', note: '790 MB · speculative drafter (DFlash2)', repo: 'RadixArk/Qwen4-35B-A3B-Dflash2', revision: '162f0a55c9d0649a91eaf7d4514df15f6c5c95c8', dir: 'turbo', files: [{ path: 'config.json', bytes: 2072, sha256: '62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f' }, { path: 'model.safetensors', bytes: 790326352, sha256: '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d' }] },
);

VARIANTS.push(
  { model: 'qwen-image-2.1-turbo', id: 'dit', label: 'Image model · 4-bit', note: '4.2 GB · Qwen-Image-2.1 Turbo, made for 8 GB graphics cards', repo: 'unsloth/Qwen-Image-2.1-Turbo-GGUF', revision: 'bd53e520a64472adaff780da0b2f2d7eb1605e30', dir: 'dit', files: [{ path: 'qwen-image-2.1-turbo-Q4_K_M.gguf', bytes: 4199565120, sha256: '8940e8b522af886e0c0f5afddf720e82dd223cb9a43580b5f61c4d740452ac20' }] },
  { model: 'qwen-image-2.1-turbo', id: 'dit-q8', label: 'Image model · 8-bit', note: '7.6 GB · Qwen-Image-2.1 Turbo, sharper, for 12 GB graphics cards', repo: 'unsloth/Qwen-Image-2.1-Turbo-GGUF', revision: 'bd53e520a64472adaff780da0b2f2d7eb1605e30', dir: 'dit-q8', files: [{ path: 'qwen-image-2.1-turbo-Q8_0.gguf', bytes: 7640860480, sha256: '399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712' }] },
  { model: 'qwen-image-2.1-turbo', id: 'te', label: 'Prompt reader', note: '5.0 GB · Qwen3-VL 8B, 4-bit', repo: 'unsloth/Qwen3-VL-8B-Instruct-GGUF', revision: 'b93a7ee713758252c555be4210c00540df954dc2', dir: 'te', files: [{ path: 'Qwen3-VL-8B-Instruct-Q4_K_M.gguf', bytes: 5027785568, sha256: '108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89' }] },
  { model: 'qwen-image-2.1-turbo', id: 'vae', label: 'Image decoder', note: '676 MB · turns the result into pixels', repo: 'unsloth/Qwen-Image-2.1-FP8', revision: 'bb21a8ba7f0371c19ad1f72c82a5e8fc10f39939', dir: 'vae', files: [{ path: 'vae/qwen_image_2.1_vae_bf16.safetensors', bytes: 675508656, sha256: '71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c' }] },
);

const LEX = 'https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/';
VARIANTS.push({
  model: 'kokoro',
  id: 'v1',
  label: 'Narrator voices',
  note: '340 MB · US and UK, male and female, for videos',
  repo: 'hexgrad/Kokoro-82M',
  revision: 'f3ff3571791e39611d31c381e3a41a3af07b4987',
  dir: 'v1',
  files: [
    { path: 'kokoro-v1_0.pth', bytes: 327212226, sha256: '496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4' },
    { path: 'voices/am_michael.pt', bytes: 523435, sha256: '9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37' },
    { path: 'voices/af_heart.pt', bytes: 523425, sha256: '0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff' },
    { path: 'voices/bm_george.pt', bytes: 523430, sha256: 'f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b' },
    { path: 'voices/bf_emma.pt', bytes: 523420, sha256: 'd0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701' },
    { path: 'us_gold.json', bytes: 3000469, sha256: 'dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f', url: LEX + 'us_gold.json' },
    { path: 'us_silver.json', bytes: 3099517, sha256: 'de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475', url: LEX + 'us_silver.json' },
    { path: 'gb_gold.json', bytes: 2838552, sha256: '29e62f4b60261c88f7f3c2c7811ca3825978948090b72d2b27d565b729282f71', url: LEX + 'gb_gold.json' },
    { path: 'gb_silver.json', bytes: 3663898, sha256: '48131e2d92ccc41655f4543e87e0f938e71463eb5a54be7f0693bb712ebb6bce', url: LEX + 'gb_silver.json' },
  ],
});
export type DlStatus = 'missing' | 'downloading' | 'checking' | 'verifying' | 'paused' | 'done' | 'error';

export interface DlState {
  model: string;
  variant: string;
  label: string;
  note: string;
  status: DlStatus;
  done: number;
  total: number;
  speed: number;
  error: string | null;
  dir: string;
}

interface Manifest {
  repo: string;
  revision: string;
  files: { file: string; bytes: number; sha256: string }[];
}

const key = (v: VariantSpec) => `${v.model}/${v.id}`;
const total = (v: VariantSpec) => v.files.reduce((s, f) => s + f.bytes, 0);

function fileUrl(v: VariantSpec, f: FileSpec): string {
  return f.url ?? `https://huggingface.co/${v.repo}/resolve/${v.revision}/${f.path.split('/').map(encodeURIComponent).join('/')}`;
}

async function size(p: string): Promise<number> {
  try {
    return (await fsp.stat(p)).size;
  } catch {
    return -1;
  }
}

export class Downloads extends EventEmitter {
  private states = new Map<string, DlState>();
  private aborts = new Map<string, () => void>();
  private lastEmit = new Map<string, number>();
  private worker: UtilityProcess | null = null;
  private jobs = new Map<number, (m: { type?: string; status?: string; got?: number; speed?: number; ok?: boolean; aborted?: boolean; error?: string | null }) => void>();
  private jobSeq = 0;

  private extra: VariantSpec[] | null = null;

  constructor(private root: () => string, private catalogFile: () => string = () => '') {
    super();
  }

  private extras(): VariantSpec[] {
    if (this.extra) return this.extra;
    try {
      const raw = JSON.parse(fs.readFileSync(this.catalogFile(), 'utf8')) as VariantSpec[];
      this.extra = Array.isArray(raw) ? raw.filter((v) => v && typeof v.model === 'string' && typeof v.id === 'string' && Array.isArray(v.files)) : [];
    } catch {
      this.extra = [];
    }
    return this.extra;
  }

  private saveExtras(): void {
    try {
      fs.mkdirSync(path.dirname(this.catalogFile()), { recursive: true });
      fs.writeFileSync(this.catalogFile(), JSON.stringify(this.extras(), null, 1));
    } catch {
    }
  }

  all(): VariantSpec[] {
    return [...VARIANTS, ...this.extras().filter((e) => !VARIANTS.some((x) => x.model === e.model && x.id === e.id))];
  }

  register(v: VariantSpec): void {
    if (!/^[A-Za-z0-9._-]+$/.test(v.model) || !/^[A-Za-z0-9._-]+$/.test(v.id) || !/^[A-Za-z0-9._-]+$/.test(v.dir)) throw new Error('bad variant name');
    if (VARIANTS.some((x) => x.model === v.model && x.id === v.id)) return;
    const list = this.extras();
    const i = list.findIndex((x) => x.model === v.model && x.id === v.id);
    if (i >= 0) list[i] = v;
    else list.push(v);
    this.saveExtras();
  }

  unregister(model: string, variant: string): void {
    const list = this.extras();
    const i = list.findIndex((x) => x.model === model && x.id === variant);
    if (i >= 0) {
      list.splice(i, 1);
      this.saveExtras();
    }
  }

  modelDirs(): string[] {
    return [...new Set(this.all().map((v) => path.join(this.root(), v.model)))];
  }

  folder(model: string, variant: string): string | null {
    const v = this.find(model, variant);
    return v ? this.dirOf(v) : null;
  }

  find(model: string, variant: string): VariantSpec | undefined {
    return this.all().find((v) => v.model === model && v.id === variant);
  }

  private dirOf(v: VariantSpec): string {
    return path.join(this.root(), v.model, v.dir);
  }

  private async readManifest(v: VariantSpec): Promise<Manifest | null> {
    try {
      const raw = (await fsp.readFile(path.join(this.dirOf(v), 'manifest.json'), 'utf8')).replace(/^﻿/, '');
      const m = JSON.parse(raw) as Manifest;
      return m && Array.isArray(m.files) ? m : null;
    } catch {
      return null;
    }
  }

  private async writeManifest(v: VariantSpec, verified: FileSpec[]): Promise<void> {
    const m: Manifest = { repo: v.repo, revision: v.revision, files: verified.map((f) => ({ file: path.basename(f.path), bytes: f.bytes, sha256: f.sha256 })) };
    const tmp = path.join(this.dirOf(v), 'manifest.json.tmp');
    await fsp.writeFile(tmp, JSON.stringify(m, null, 2));
    await fsp.rename(tmp, path.join(this.dirOf(v), 'manifest.json'));
  }

  private async isVerified(v: VariantSpec, f: FileSpec, m: Manifest | null): Promise<boolean> {
    if (!m || !m.files.some((x) => x.file === path.basename(f.path) && x.sha256 === f.sha256 && x.bytes === f.bytes)) return false;
    return (await size(path.join(this.dirOf(v), path.basename(f.path)))) === f.bytes;
  }

  private base(v: VariantSpec): DlState {
    return { model: v.model, variant: v.id, label: v.label, note: v.note, status: 'missing', done: 0, total: total(v), speed: 0, error: null, dir: this.dirOf(v) };
  }

  async scan(v: VariantSpec): Promise<DlState> {
    const live = this.states.get(key(v));
    if (live && (live.status === 'downloading' || live.status === 'checking' || live.status === 'verifying')) return live;
    const m = await this.readManifest(v);
    let done = 0;
    let complete = true;
    for (const f of v.files) {
      if (await this.isVerified(v, f, m)) {
        done += f.bytes;
        continue;
      }
      complete = false;
      const part = await size(path.join(this.dirOf(v), path.basename(f.path) + '.part'));
      if (part > 0) done += Math.min(part, f.bytes);
    }
    let damage: string | null = null;
    if (!complete && live?.status !== 'error') {
      const damaged = shardIssues(this.dirOf(v), v.files.map((f) => ({ file: path.basename(f.path), bytes: f.bytes }))).filter((i) => i.condition !== 'missing');
      if (damaged.length > 0) damage = formatShardIssues(`${v.model}/${v.id}`, damaged);
    }
    const s = { ...this.base(v), done, status: (complete ? 'done' : done > 0 ? 'paused' : 'missing') as DlStatus, error: live?.status === 'error' ? live.error : damage };
    if (damage) s.status = 'error';
    if (live?.status === 'error' && !complete) s.status = 'error';
    this.states.set(key(v), s);
    return s;
  }

  async repair(model: string): Promise<string[]> {
    const bad: string[] = [];
    for (const v of this.all().filter((x) => x.model === model)) {
      for (const f of v.files) {
        const p = path.join(this.dirOf(v), path.basename(f.path));
        if ((await size(p)) <= 0) continue;
        const sum = await new Promise<string>((resolve) => {
          const hash = createHash('sha256');
          fs.createReadStream(p, { highWaterMark: 4 << 20 }).on('data', (c) => hash.update(c)).on('error', () => resolve('')).on('end', () => resolve(hash.digest('hex')));
        });
        if (sum === f.sha256) continue;
        bad.push(v.label);
        await fsp.rm(p, { force: true }).catch(() => {});
      }
      this.emitState(await this.scan(v), true);
    }
    return bad;
  }

  /** Copyable text listing every damaged shard (not merely absent) across all variants. Empty when none. */
  damageReport(): string {
    const lines: string[] = [];
    for (const v of this.all()) {
      const damaged = shardIssues(this.dirOf(v), v.files.map((f) => ({ file: path.basename(f.path), bytes: f.bytes }))).filter((i) => i.condition !== 'missing');
      if (damaged.length > 0) lines.push(formatShardIssues(`${v.model}/${v.id}`, damaged));
    }
    return lines.join('\n');
  }

  async list(): Promise<DlState[]> {
    const out: DlState[] = [];
    for (const v of this.all()) out.push(await this.scan(v));
    return out;
  }

  private emitState(s: DlState, force = false): void {
    const k = `${s.model}/${s.variant}`;
    const now = Date.now();
    if (!force && now - (this.lastEmit.get(k) ?? 0) < 250) return;
    this.lastEmit.set(k, now);
    this.emit('state', { ...s });
  }

  busy(): boolean {
    return [...this.states.values()].some((s) => s.status === 'downloading' || s.status === 'checking' || s.status === 'verifying');
  }

  pause(model: string, variant: string): void {
    this.aborts.get(`${model}/${variant}`)?.();
  }

  pauseAll(): void {
    for (const abort of this.aborts.values()) abort();
  }

  async remove(model: string, variant: string): Promise<void> {
    const v = this.find(model, variant);
    if (!v) return;
    this.pause(model, variant);
    let failed = false;
    for (const f of v.files) {
      const p = path.join(this.dirOf(v), path.basename(f.path));
      for (const target of [p, p + '.part']) {
        try {
          await fsp.rm(target, { force: true });
        } catch {
          failed = true;
        }
      }
    }
    if (!failed) {
      for (const extra of ['manifest.json', 'manifest.json.tmp', 'expert-usage.bin']) {
        await fsp.rm(path.join(this.dirOf(v), extra), { force: true }).catch(() => {});
      }
      await fsp.rmdir(this.dirOf(v)).catch(() => {});
      await fsp.rmdir(path.dirname(this.dirOf(v))).catch(() => {});
    }
    this.states.delete(key(v));
    const s = await this.scan(v);
    if (!failed && !VARIANTS.includes(v)) {
      this.unregister(model, variant);
      s.status = 'missing';
      this.emit('removed', { model, variant });
    }
    if (failed) {
      s.status = 'error';
      s.error = 'Some files are still in use. Turn the model off, then try again.';
    }
    this.emitState(s, true);
  }

  async start(model: string, variant: string): Promise<void> {
    const v = this.find(model, variant);
    if (!v) return;
    const k = key(v);
    const cur = this.states.get(k);
    if (cur && (cur.status === 'downloading' || cur.status === 'checking' || cur.status === 'verifying')) return;
    const s = await this.scan(v);
    if (s.status === 'done') {
      this.emitState(s, true);
      return;
    }
    s.status = 'downloading';
    s.speed = 0;
    s.error = null;
    this.emitState(s, true);
    let aborted = false;
    let abortCurrent: (() => void) | null = null;
    this.aborts.set(k, () => {
      aborted = true;
      abortCurrent?.();
    });
    const fail = (msg: string) => {
      s.status = aborted ? 'paused' : 'error';
      s.error = aborted ? null : msg;
      s.speed = 0;
      this.emitState(s, true);
    };
    try {
      await fsp.mkdir(this.dirOf(v), { recursive: true });
      const need = s.total - s.done;
      const st = await fsp.statfs(this.dirOf(v));
      const free = Number(st.bavail) * Number(st.bsize);
      if (free < need + 1e9) {
        fail(`Not enough disk space. This needs ${(need / 1e9).toFixed(1)} GB free and the drive has ${(free / 1e9).toFixed(1)} GB.`);
        return;
      }
      const m = await this.readManifest(v);
      const verified: FileSpec[] = [];
      let before = 0;
      for (const f of v.files) {
        if (aborted) break;
        if (await this.isVerified(v, f, m)) {
          verified.push(f);
          before += f.bytes;
          continue;
        }
        await this.fetchFile(v, f, s, before, (fn) => (abortCurrent = fn));
        if (aborted) break;
        verified.push(f);
        before += f.bytes;
        await this.writeManifest(v, verified);
      }
      if (aborted) {
        fail('');
        return;
      }
      s.status = 'done';
      s.done = s.total;
      s.speed = 0;
      s.error = null;
      this.emitState(s, true);
    } catch (e) {
      const err = e as NodeJS.ErrnoException;
      const denied = err.syscall === 'mkdir' || err.syscall === 'statfs' || err.code === 'EACCES' || err.code === 'EPERM' || err.code === 'UNKNOWN';
      fail(denied ? `LocalMaxxer could not write to ${path.dirname(this.dirOf(v))}. Choose another model folder in Settings, then try again.` : err.message || String(e));
    } finally {
      this.aborts.delete(k);
    }
  }

  private helper(): UtilityProcess {
    if (this.worker) return this.worker;
    const w = utilityProcess.fork(path.join(__dirname, 'dlworker.js'), [], { serviceName: 'LocalMaxxer Downloads', stdio: 'ignore' });
    w.on('message', (m: { id?: number; type?: string }) => {
      if (typeof m?.id === 'number') this.jobs.get(m.id)?.(m);
    });
    w.on('exit', () => {
      if (this.worker === w) this.worker = null;
      for (const cb of [...this.jobs.values()]) cb({ type: 'end', ok: false, aborted: false, error: 'The download helper stopped unexpectedly. Press Download to resume.' });
    });
    this.worker = w;
    return w;
  }

  private fetchFile(v: VariantSpec, f: FileSpec, s: DlState, before: number, setAbort: (fn: () => void) => void): Promise<void> {
    return new Promise((resolve, reject) => {
      const id = ++this.jobSeq;
      const w = this.helper();
      let settled = false;
      const finish = (err: Error | null) => {
        if (settled) return;
        settled = true;
        this.jobs.delete(id);
        if (err) reject(err);
        else resolve();
      };
      this.jobs.set(id, (m) => {
        if (m.type === 'progress') {
          const changed = s.status !== m.status;
          s.status = m.status as DlStatus;
          s.done = before + (m.got ?? 0);
          s.speed = m.speed ?? 0;
          if (changed) s.error = null;
          this.emitState(s, changed);
        } else if (m.type === 'end') {
          finish(m.ok || m.aborted ? null : new Error(m.error || 'The download failed. Press Download to retry.'));
        }
      });
      setAbort(() => w.postMessage({ type: 'abort', id }));
      const name = path.basename(f.path);
      w.postMessage({ type: 'fetch', job: { id, url: fileUrl(v, f), final: path.join(this.dirOf(v), name), name, bytes: f.bytes, sha256: f.sha256 } });
    });
  }
}

/** One file entry in a downloader `manifest.json` (`{ repo, revision, files: [{ file, bytes, sha256 }] }`). */
export interface LocalManifestFile {
  file: string;
  bytes: number;
  sha256?: string;
}

export interface LocalManifest {
  repo?: string;
  revision?: string;
  files: LocalManifestFile[];
}

/** A variant found on disk at `<modelsDir>/<model>/<dir>/manifest.json`, plus shard verification. */
export interface LocalVariantDisk {
  model: string;
  id: string;
  dir: string;
  files: LocalManifestFile[];
  /** Shards absent from the directory. */
  missing: string[];
  /** Shards whose on-disk size differs from the manifest (truncated or wrong). */
  sizeMismatch: string[];
  ok: boolean;
}

/** Parse and shape-check a manifest.json. Returns null when the shape does not match. */
export function parseLocalManifest(raw: string): LocalManifest | null {
  try {
    const m = JSON.parse(raw.replace(/^\uFEFF/, '')) as LocalManifest;
    if (!m || !Array.isArray(m.files) || m.files.length === 0) return null;
    const ok = m.files.every((f) => f && typeof f.file === 'string' && f.file.length > 0 && f.file !== '.' && f.file !== '..' && !/[\\/\0]/.test(f.file) && typeof f.bytes === 'number' && Number.isInteger(f.bytes) && f.bytes >= 0 && (f.sha256 === undefined || /^[0-9a-fA-F]{64}$/.test(f.sha256)));
    return ok ? m : null;
  } catch {
    return null;
  }
}

/** Check shard presence and sizes for one variant directory against its manifest entries. Sync, no hashing. */
export function verifyShards(dir: string, files: LocalManifestFile[]): { missing: string[]; sizeMismatch: string[]; ok: boolean } {
  const missing: string[] = [];
  const sizeMismatch: string[] = [];
  for (const f of files) {
    const p = path.join(dir, f.file);
    let actual: number;
    try {
      const st = fs.statSync(p);
      if (!st.isFile()) {
        missing.push(f.file);
        continue;
      }
      actual = st.size;
    } catch {
      missing.push(f.file);
      continue;
    }
    if (actual !== f.bytes) sizeMismatch.push(f.file);
  }
  return { missing, sizeMismatch, ok: missing.length === 0 && sizeMismatch.length === 0 };
}

/** One concrete reason a shard is unusable. `missing` is absent from disk, not damage. */
export type ShardCondition = 'missing' | 'size_mismatch' | 'truncated' | 'bad_magic' | 'bad_version';
export interface ShardIssue {
  file: string;
  condition: ShardCondition;
  detail: string;
}

const GGUF_MAGIC = 'GGUF';
const GGUF_VERSIONS = [2, 3];

/**
 * Inspect one shard on disk: presence, size against the manifest, then (for `.gguf`) the 8-byte
 * header magic and version. Returns null when the shard is usable. Reads at most 8 bytes. Sync.
 */
export function inspectShard(dir: string, file: string, expectedBytes: number): ShardIssue | null {
  const p = path.join(dir, file);
  let st: fs.Stats;
  try {
    st = fs.statSync(p);
  } catch {
    return { file, condition: 'missing', detail: 'not on disk' };
  }
  if (!st.isFile()) return { file, condition: 'missing', detail: 'path exists but is not a regular file' };
  if (st.size !== expectedBytes) {
    return { file, condition: 'size_mismatch', detail: `size ${st.size} B on disk, manifest expects ${expectedBytes} B` };
  }
  if (!/\.gguf$/i.test(file)) return null;
  let head = Buffer.alloc(8);
  let n = 0;
  try {
    const fd = fs.openSync(p, 'r');
    try {
      n = fs.readSync(fd, head, 0, 8, 0);
    } finally {
      fs.closeSync(fd);
    }
  } catch (e) {
    return { file, condition: 'truncated', detail: `unreadable: ${(e as Error).message}` };
  }
  if (n < 8) return { file, condition: 'truncated', detail: `${n} B on disk; a GGUF header needs 8 B` };
  const magic = head.toString('latin1', 0, 4);
  if (magic !== GGUF_MAGIC) {
    const shown = [...head.subarray(0, 4)].map((b) => (b >= 32 && b < 127 ? String.fromCharCode(b) : '.')).join('');
    return {
      file,
      condition: 'bad_magic',
      detail: `first 4 bytes "${shown}" (hex ${head.subarray(0, 4).toString('hex')}), expected "GGUF"; not a GGUF file, or an HTML/error page saved as .gguf`,
    };
  }
  const version = head.readUInt32LE(4);
  if (!GGUF_VERSIONS.includes(version)) {
    return { file, condition: 'bad_version', detail: `GGUF version ${version}, expected 2 or 3` };
  }
  return null;
}

/** Every shard in `files` that fails `inspectShard`, in manifest order. */
export function shardIssues(dir: string, files: { file: string; bytes: number }[]): ShardIssue[] {
  const out: ShardIssue[] = [];
  for (const f of files) {
    const issue = inspectShard(dir, f.file, f.bytes);
    if (issue) out.push(issue);
  }
  return out;
}

/** Copyable one-line-per-shard text. */
export function formatShardIssues(label: string, issues: ShardIssue[]): string {
  return issues.map((i) => `${label}: ${i.file}: ${i.condition.replace('_', ' ')} - ${i.detail}`).join('\n');
}

/**
 * Discover local variant manifests under `modelsDir` (`<model>/<dir>/manifest.json`) and verify
 * their shards. Unreadable or mis-shaped manifests are skipped. Existing exports are unchanged.
 */
export function discoverLocalVariants(modelsDir: string): LocalVariantDisk[] {
  const out: LocalVariantDisk[] = [];
  let models: fs.Dirent[];
  try {
    models = fs.readdirSync(modelsDir, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const model of models.filter((d) => d.isDirectory()).sort((a, b) => a.name.localeCompare(b.name))) {
    const modelPath = path.join(modelsDir, model.name);
    let dirs: fs.Dirent[];
    try {
      dirs = fs.readdirSync(modelPath, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const v of dirs.filter((d) => d.isDirectory()).sort((a, b) => a.name.localeCompare(b.name))) {
      const dir = path.join(modelPath, v.name);
      let m: LocalManifest | null = null;
      try {
        m = parseLocalManifest(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
      } catch {
        m = null;
      }
      if (!m) continue;
      const check = verifyShards(dir, m.files);
      out.push({ model: model.name, id: v.name, dir, files: m.files, ...check });
    }
  }
  return out;
}

/** A split-shard set (`<stem>-NNNNN-of-NNNNN.gguf`) with shard indices absent from the directory or manifest. */
export interface SplitIssue {
  stem: string;
  total: number;
  missing: string[];
}

const SPLIT_NAME = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i;

/** Completeness of every split set among `names`. Sets are keyed by stem and declared shard count. */
export function splitSetIssues(names: string[]): SplitIssue[] {
  const groups = new Map<string, { stem: string; total: number; idx: Set<number> }>();
  for (const n of names) {
    const m = SPLIT_NAME.exec(n);
    if (!m) continue;
    const stem = m[1];
    const index = Number(m[2]);
    const total = Number(m[3]);
    if (total < 1 || index < 1 || index > total) continue;
    const k = `${stem}|${total}`;
    let g = groups.get(k);
    if (!g) {
      g = { stem, total, idx: new Set<number>() };
      groups.set(k, g);
    }
    g.idx.add(index);
  }
  const out: SplitIssue[] = [];
  for (const g of groups.values()) {
    const missing: string[] = [];
    for (let i = 1; i <= g.total; i++) {
      if (!g.idx.has(i)) missing.push(`${String(i).padStart(5, '0')}-of-${String(g.total).padStart(5, '0')}`);
    }
    if (missing.length > 0) out.push({ stem: g.stem, total: g.total, missing });
  }
  return out;
}

/** Result of pointing the UI at an existing local directory. */
export interface LocalDirReconcile {
  dir: string;
  /** Parent folder name (the model). */
  model: string;
  /** Directory name (the variant id). */
  id: string;
  /** `manifest` when `manifest.json` parsed; `scan` when shards were inferred from `*.gguf` on disk. */
  source: 'manifest' | 'scan';
  files: LocalManifestFile[];
  /** Listed shards present on disk with the expected size. */
  present: string[];
  missing: string[];
  sizeMismatch: string[];
  /** `.gguf` files on disk that the manifest does not list. Reported only; they do not fail `ok`. */
  extra: string[];
  splitIssues: SplitIssue[];
  /** True when at least one shard is listed, nothing is missing or mis-sized, and every split set is complete. */
  ok: boolean;
}

/**
 * Point at an existing local variant directory and reconcile its shards against `manifest.json`
 * (or, without one, against the `.gguf` files present). Sync, no hashing. Returns null when `dir`
 * is not a readable directory.
 */
export function reconcileLocalDir(dir: string): LocalDirReconcile | null {
  const resolved = path.resolve(dir);
  let isDir = false;
  try {
    isDir = fs.statSync(resolved).isDirectory();
  } catch {
    isDir = false;
  }
  if (!isDir) return null;

  let onDisk: string[] = [];
  try {
    onDisk = fs
      .readdirSync(resolved, { withFileTypes: true })
      .filter((d) => d.isFile() && /\.gguf$/i.test(d.name))
      .map((d) => d.name)
      .sort();
  } catch {
    onDisk = [];
  }

  let manifest: LocalManifest | null = null;
  try {
    manifest = parseLocalManifest(fs.readFileSync(path.join(resolved, 'manifest.json'), 'utf8'));
  } catch {
    manifest = null;
  }

  let files: LocalManifestFile[];
  let source: 'manifest' | 'scan';
  if (manifest) {
    files = manifest.files;
    source = 'manifest';
  } else {
    files = onDisk.map((file) => {
      let bytes = 0;
      try {
        bytes = fs.statSync(path.join(resolved, file)).size;
      } catch {
        bytes = 0;
      }
      return { file, bytes };
    });
    source = 'scan';
  }

  const check = verifyShards(resolved, files);
  const listed = new Set(files.map((f) => f.file));
  const missing = new Set(check.missing);
  const splitIssues = splitSetIssues(files.map((f) => f.file));
  return {
    dir: resolved,
    model: path.basename(path.dirname(resolved)),
    id: path.basename(resolved),
    source,
    files,
    present: files.map((f) => f.file).filter((f) => !missing.has(f)),
    missing: check.missing,
    sizeMismatch: check.sizeMismatch,
    extra: onDisk.filter((f) => !listed.has(f)),
    splitIssues,
    ok: files.length > 0 && check.ok && splitIssues.length === 0,
  };
}
