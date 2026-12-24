import { spawn, ChildProcessWithoutNullStreams } from 'node:child_process';
import { EventEmitter } from 'node:events';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { LogRing, EngineErrorRecord, DiagnosticBundle, LogEntry, buildBundle, toJsonSafe } from './diagnostics';

const MAX_FRAME = 16 * 1024 * 1024;

const read = (p: string): string | null => {
  try {
    return fs.readFileSync(p, 'utf8').replace(/\0/g, '').trim();
  } catch {
    return null;
  }
};

const apparmorLabel = (): string => {
  const own = read('/proc/self/attr/apparmor/current');
  if (own !== null) return own;
  return read('/sys/module/apparmor/parameters/enabled') === 'Y' ? read('/proc/self/attr/current') ?? '' : '';
};

const onPath = (name: string): string | null => {
  for (const dir of (process.env.PATH ?? '/usr/bin:/bin').split(':')) {
    const p = path.join(dir || '.', name);
    try {
      fs.accessSync(p, fs.constants.X_OK);
      return p;
    } catch {
    }
  }
  return null;
};

const userSystemd = (): string | null => {
  if (process.platform !== 'linux') return null;
  const label = apparmorLabel();
  if (!label || label === 'unconfined') return null;
  const runtime = process.env.XDG_RUNTIME_DIR;
  if (!runtime || !fs.existsSync(path.join(runtime, 'systemd', 'private'))) return null;
  return onPath('systemd-run');
};

export class EngineProcess extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null;
  private buf: Buffer = Buffer.alloc(0);
  private restarts = 0;
  private stopping = false;
  private unit: string | null = null;
  private heard = false;
  private plain = false;
  private readonly ring = new LogRing();
  private lastHelloMsg: unknown | null = null;
  private lastErr: EngineErrorRecord | null = null;

  constructor(public readonly exe: string, private readonly env: Record<string, string> = {}) {
    super();
    this.on('status', (s: { running: boolean; error: string | null }) => {
      if (!s.error) return;
      this.lastErr = { t: new Date().toISOString(), message: s.error };
      this.ring.push('status', s.error);
    });
  }

  /** Snapshot of the recent engine stderr/stdout/status lines (oldest first, max 500). */
  getLogs(): LogEntry[] {
    return this.ring.snapshot();
  }

  getLastError(): EngineErrorRecord | null {
    return this.lastErr ? { ...this.lastErr } : null;
  }

  getLastHello(): unknown | null {
    return toJsonSafe(this.lastHelloMsg);
  }

  /** JSON-serializable diagnostics bundle; `extra` holds caller config/catalog/probe metadata. */
  buildDiagnosticBundle(extra: Record<string, unknown> = {}): DiagnosticBundle {
    return buildBundle({ lastHello: this.lastHelloMsg, lastError: this.getLastError(), logs: this.getLogs() }, extra);
  }

  private log(source: 'stderr' | 'stdout' | 'engine', line: string): void {
    this.ring.push(source, line);
    this.emit('log', line);
  }

  get running(): boolean {
    return this.child !== null;
  }

  start(): void {
    if (!fs.existsSync(this.exe)) {
      this.emit('status', { running: false, error: `Engine not found at ${this.exe}. Build it with tools\\dev.ps1.` });
      return;
    }
    this.stopping = false;
    this.heard = false;
    const env: Record<string, string | undefined> = { ...process.env, ...this.env };
    const args = ['serve', '--parent-pid', String(process.pid)];
    const runner = this.plain ? null : userSystemd();
    let child: ChildProcessWithoutNullStreams;
    if (runner) {
      const unit = `localmaxxer-engine-${process.pid}-${Date.now()}`;
      const pass = Object.entries(env)
        .filter((e): e is [string, string] => typeof e[1] === 'string' && /^[A-Za-z_][A-Za-z0-9_]*$/.test(e[0]) && !/[\n\0]/.test(e[1]))
        .map(([k, v]) => `--setenv=${k}=${v}`);
      child = spawn(runner, ['--user', '--pipe', '--quiet', '--collect', '--property=KillMode=process', `--unit=${unit}`, `--working-directory=${process.cwd()}`, ...pass, this.exe, ...args], { stdio: ['pipe', 'pipe', 'pipe'], env });
      this.unit = unit;
    } else {
      child = spawn(this.exe, args, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true, env });
      this.unit = null;
    }
    this.child = child;
    this.buf = Buffer.alloc(0);
    child.stdout.on('data', (d: Buffer) => this.onData(d));
    child.stderr.on('data', (d: Buffer) => {
      const text = d.toString('utf8').trimEnd();
      this.ring.pushChunk('stderr', text);
      this.emit('log', text);
    });
    child.on('error', (err) => this.emit('status', { running: false, error: String(err) }));
    child.on('exit', (code) => {
      this.child = null;
      if (this.unit && !this.heard && !this.stopping) {
        this.plain = true;
        this.log('engine', 'could not start the engine through systemd; starting it directly');
      }
      this.emit('status', { running: false, error: this.stopping ? null : `Engine exited (code ${code})` });
      if (!this.stopping && this.restarts < 5) {
        this.restarts += 1;
        setTimeout(() => this.start(), 400 * this.restarts);
      }
    });
    this.emit('status', { running: true, error: null });
  }

  private onData(chunk: Buffer): void {
    this.buf = this.buf.length ? Buffer.concat([this.buf, chunk]) : chunk;
    while (this.buf.length >= 4) {
      const n = this.buf.readUInt32LE(0);
      if (n > MAX_FRAME) {
        this.log('stdout', 'engine sent an oversized frame; restarting it');
        this.halt();
        return;
      }
      if (this.buf.length < 4 + n) break;
      this.heard = true;
      const body = this.buf.subarray(4, 4 + n).toString('utf8');
      this.buf = this.buf.subarray(4 + n);
      let msg: unknown;
      try {
        msg = JSON.parse(body);
      } catch {
        this.log('stdout', 'engine sent invalid JSON');
        continue;
      }
      const type = (msg as { type?: unknown } | null)?.type;
      if (type === 'hello') this.lastHelloMsg = toJsonSafe(msg);
      if (type === 'error') {
        this.lastErr = { t: new Date().toISOString(), message: String((msg as { message?: unknown }).message ?? 'error') };
        this.ring.push('stdout', `error: ${this.lastErr.message}`);
      }
      this.emit('message', msg);
    }
  }

  send(msg: unknown): boolean {
    if (!this.child) return false;
    const body = Buffer.from(JSON.stringify(msg), 'utf8');
    if (body.length > MAX_FRAME) return false;
    const head = Buffer.alloc(4);
    head.writeUInt32LE(body.length, 0);
    this.child.stdin.write(Buffer.concat([head, body]));
    return true;
  }

  stop(): void {
    this.stopping = true;
    const child = this.child;
    if (!child) return;
    this.send({ type: 'shutdown' });
    child.stdin.end();
    setTimeout(() => {
      if (child.exitCode === null) this.halt(child);
    }, 800);
  }

  killNow(): void {
    this.stopping = true;
    if (this.child && this.child.exitCode === null) this.halt();
  }

  private halt(child: ChildProcessWithoutNullStreams | null = this.child): void {
    if (this.unit) {
      const systemctl = onPath('systemctl');
      if (systemctl) spawn(systemctl, ['--user', 'kill', '--kill-whom=main', this.unit], { stdio: 'ignore' }).on('error', () => {});
    }
    child?.kill();
  }
}
