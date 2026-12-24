import * as os from 'node:os';

export const LOG_CAPACITY = 500;
const MAX_LINE = 4000;

export type LogSource = 'stderr' | 'stdout' | 'status' | 'engine';

export interface LogEntry {
  t: string;
  source: LogSource;
  line: string;
}

export interface EngineErrorRecord {
  t: string;
  message: string;
}

export interface DiagnosticBundle {
  schema: 1;
  timestamp: string;
  platform: NodeJS.Platform;
  arch: string;
  versions: Record<string, string>;
  osRelease: string;
  lastHello: unknown | null;
  lastError: EngineErrorRecord | null;
  logs: LogEntry[];
  extra: Record<string, unknown>;
}

/** Bounded FIFO of timestamped diagnostic lines. Oldest entries are dropped first. */
export class LogRing {
  private items: LogEntry[] = [];

  constructor(private readonly capacity: number = LOG_CAPACITY) {}

  /** Splits a chunk on newlines and records each non-empty line. */
  pushChunk(source: LogSource, chunk: string): void {
    for (const raw of chunk.split(/\r?\n/)) {
      const line = raw.replace(/\0/g, '').trimEnd();
      if (line) this.push(source, line);
    }
  }

  push(source: LogSource, line: string): void {
    const text = line.length > MAX_LINE ? `${line.slice(0, MAX_LINE)}…` : line;
    this.items.push({ t: new Date().toISOString(), source, line: text });
    if (this.items.length > this.capacity) this.items.splice(0, this.items.length - this.capacity);
  }

  snapshot(): LogEntry[] {
    return this.items.map((e) => ({ ...e }));
  }

  clear(): void {
    this.items = [];
  }
}

/** Converts arbitrary caller data into JSON-safe form. Cycles become "[Circular]", BigInt becomes string. */
export function toJsonSafe(value: unknown): unknown {
  const seen = new WeakSet<object>();
  try {
    const text = JSON.stringify(value ?? null, (_k, v: unknown) => {
      if (typeof v === 'bigint') return v.toString();
      if (typeof v === 'object' && v !== null) {
        if (seen.has(v)) return '[Circular]';
        seen.add(v);
      }
      return v;
    });
    return JSON.parse(text);
  } catch {
    return String(value);
  }
}

export function runtimeVersions(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.versions)) if (typeof v === 'string') out[k] = v;
  return out;
}

export function buildBundle(
  state: { lastHello: unknown | null; lastError: EngineErrorRecord | null; logs: LogEntry[] },
  extra: Record<string, unknown> = {},
): DiagnosticBundle {
  return {
    schema: 1,
    timestamp: new Date().toISOString(),
    platform: process.platform,
    arch: process.arch,
    versions: runtimeVersions(),
    osRelease: os.release(),
    lastHello: toJsonSafe(state.lastHello),
    lastError: state.lastError ? { ...state.lastError } : null,
    logs: state.logs,
    extra: toJsonSafe(extra) as Record<string, unknown>,
  };
}
