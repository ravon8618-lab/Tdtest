import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import express, { type Request, type Response } from "express";

const KIT_SPEC = [
  {
    filename: "server.py",
    relPath: path.join("python", "server.py"),
    title: "Servidor Local / Ponte H3",
    summary:
      "Servidor HTTP puro (sem FastAPI) que serve a interface compilada e a API do MiniMax-H3 com fila, histórico, CORS e autenticação por token.",
  },
  {
    filename: "engine.py",
    relPath: path.join("python", "engine.py"),
    title: "Motor MiniMax-H3 (Diffusers)",
    summary:
      "Motor com suporte a t2va, fl2va, ref2va e gancho configurável para MiniMax-H3-Image, com offload por blocos para GPUs menores.",
  },
  {
    filename: "requirements.txt",
    relPath: path.join("python", "requirements.txt"),
    title: "Dependências Python",
    summary: "Bibliotecas necessárias na máquina com GPU para executar o MiniMax-H3 real.",
  },
  {
    filename: "README.md",
    relPath: "README.md",
    title: "Guia do Repositório",
    summary: "Instruções para subir no GitHub e rodar no Kaggle com GPU ou localmente.",
  },
];

function readPythonKitFiles() {
  return KIT_SPEC.map((item) => {
    const fullPath = path.resolve(process.cwd(), item.relPath);
    const content = fs.existsSync(fullPath)
      ? fs.readFileSync(fullPath, "utf-8")
      : `# Arquivo não encontrado: ${item.relPath}`;
    return {
      filename: item.filename,
      title: item.title,
      summary: item.summary,
      content,
    };
  });
}

const PORT = 3000;
const FPS = 24;
const DATA_DIR = path.resolve(process.cwd(), "data");
const OUT_DIR = path.join(DATA_DIR, "outputs");
const UP_DIR = path.join(DATA_DIR, "uploads");
const HISTORY_FILE = path.join(OUT_DIR, "history.json");
const BRIDGE_FILE = path.join(DATA_DIR, "bridge.json");
const PREFS_FILE = path.join(DATA_DIR, "preferences.json");

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(UP_DIR, { recursive: true });

type GenerationMode = "t2va" | "fl2va" | "ref2va" | "image";

interface JobParams {
  mode: GenerationMode;
  prompt: string;
  seconds: number | null;
  width: number | null;
  height: number | null;
  frames: number | null;
  seed: number | null;
  seed_used: number | null;
  steps: number | null;
  guidance: number | null;
  lora: string | null;
  lora_scale: number | null;
  uploads: string[];
}

interface RefFileRecord {
  kind: "image" | "video" | "audio";
  name: string;
  path: string;
}

interface InternalJob {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  error?: string;
  result?: { file: string; kind: "video" | "image" };
  created: number;
  started?: number;
  finished?: number;
  params: JobParams;
  files: {
    image?: string;
    last_image?: string;
    refs?: RefFileRecord[];
  };
}

interface HistoryEntry {
  id: string;
  created: number;
  took: number;
  file: string;
  kind: "video" | "image";
  params: JobParams;
}

interface BridgeState {
  mode: "local" | "remote";
  remoteUrl: string;
  remoteToken: string;
}

function loadJson<T>(filePath: string, fallback: T): T {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf-8")) as T;
  } catch {
    return fallback;
  }
}

function saveJson(filePath: string, data: unknown): void {
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2), "utf-8");
}

const HISTORY: HistoryEntry[] = loadJson<HistoryEntry[]>(HISTORY_FILE, []);
let bridgeState: BridgeState = loadJson<BridgeState>(BRIDGE_FILE, {
  mode: "local",
  remoteUrl: "",
  remoteToken: "",
});
let preferencesState: Record<string, unknown> = loadJson<Record<string, unknown>>(PREFS_FILE, {});

const JOBS = new Map<string, InternalJob>();
const JOB_QUEUE: string[] = [];
let workerBusy = false;

function snapFrames(seconds: number): number {
  const target = Math.max(1, Math.round(seconds * FPS));
  const n = Math.max(0, Math.ceil((target - 5) / 17));
  return 17 * n + 5;
}

function snap32(value: number): number {
  return Math.max(32, Math.round(value / 32) * 32);
}

function pickSeed(seed: unknown): number {
  const parsed =
    seed === null || seed === undefined || seed === "" ? -1 : Number(seed);
  if (!Number.isFinite(parsed) || parsed < 0) {
    return crypto.randomInt(0, 2147483647);
  }
  return Math.floor(parsed);
}

function kindOf(name: string, mime: string): "image" | "video" | "audio" {
  const n = (name || "").toLowerCase();
  if ((mime || "").startsWith("video") || /\.(mp4|mov|webm|mkv)$/.test(n)) {
    return "video";
  }
  if ((mime || "").startsWith("audio") || /\.(wav|mp3|flac|m4a|ogg)$/.test(n)) {
    return "audio";
  }
  return "image";
}

function saveUpload(dataUrl: string, name: string | undefined, jobId: string): string {
  const m = dataUrl.match(/^data:([^;,]+)?(;base64)?,(.*)$/s);
  if (!m) {
    throw new Error("Arquivo enviado em formato inválido.");
  }
  const raw = Buffer.from(m[3], "base64");
  const rawExt = path.extname(name || "").toLowerCase().replace(/[^.a-z0-9]/g, "");
  const mimeExt =
    m[1]?.includes("png")
      ? ".png"
      : m[1]?.includes("jpeg") || m[1]?.includes("jpg")
        ? ".jpg"
        : m[1]?.includes("webp")
          ? ".webp"
          : m[1]?.includes("mp4")
            ? ".mp4"
            : m[1]?.includes("wav")
              ? ".wav"
              : m[1]?.includes("mp3")
                ? ".mp3"
                : ".bin";
  const ext = (rawExt || mimeExt).slice(0, 8) || ".bin";
  const outPath = path.join(UP_DIR, `${jobId}_${crypto.randomBytes(3).toString("hex")}${ext}`);
  fs.writeFileSync(outPath, raw);
  return outPath;
}

function runFfmpeg(args: string[]): Promise<void> {
  return new Promise((resolve, reject) => {
    const proc = spawn("ffmpeg", args, { stdio: ["ignore", "pipe", "pipe"] });
    let stderr = "";
    proc.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf-8");
    });
    proc.on("error", (err) => reject(err));
    proc.on("close", (code) => {
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(`ffmpeg falhou (código ${code}): ${stderr.slice(-400)}`));
      }
    });
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runLocalDemoJob(job: InternalJob): Promise<{ file: string; kind: "video" | "image" }> {
  const p = job.params;
  const seed = pickSeed(p.seed);
  p.seed_used = seed;

  if (p.mode === "image") {
    const w = snap32(p.width || 768);
    const h = snap32(p.height || 768);
    p.width = w;
    p.height = h;

    for (let i = 1; i <= 5; i++) {
      job.progress = i / 6;
      job.message = "compondo imagem (modo demo)…";
      await sleep(180);
    }

    const r1 = 30 + (seed % 110);
    const g1 = 45 + ((seed >> 5) % 100);
    const b1 = 90 + ((seed >> 10) % 130);
    const r2 = 80 + ((seed >> 3) % 130);
    const g2 = 60 + ((seed >> 7) % 110);
    const b2 = 50 + ((seed >> 12) % 140);

    const filename = `${job.id}.png`;
    const outPath = path.join(OUT_DIR, filename);

    const filter =
      `color=c=black:s=${w}x${h}:d=1,format=rgb24,` +
      `geq=r='clip(${r1}+(${r2 - r1})*X/W+18*sin(Y/36),0,255)':` +
      `g='clip(${g1}+(${g2 - g1})*Y/H+12*cos(X/42),0,255)':` +
      `b='clip(${b1}+(${b2 - b1})*(1-X/W),0,255)'`;

    await runFfmpeg(["-y", "-loglevel", "error", "-f", "lavfi", "-i", filter, "-frames:v", "1", outPath]);
    return { file: filename, kind: "image" };
  }

  const w = snap32(p.width || 480);
  const h = snap32(p.height || 288);
  const secs = Math.max(1, Math.min(15, Number(p.seconds || 5)));
  const frames = snapFrames(secs);
  p.width = w;
  p.height = h;
  p.frames = frames;

  for (let i = 1; i <= 6; i++) {
    job.progress = (i / 8) * 0.8;
    job.message = "renderizando quadros (modo demo)…";
    await sleep(220);
  }

  const filename = `${job.id}.mp4`;
  const outPath = path.join(OUT_DIR, filename);
  const freq = 220 + (seed % 260);

  const sourceImage =
    job.files.image ||
    job.files.last_image ||
    job.files.refs?.find((r) => r.kind === "image")?.path;

  if (sourceImage && fs.existsSync(sourceImage)) {
    const vf = `scale=${w}:${h}:force_original_aspect_ratio=decrease,pad=${w}:${h}:(ow-iw)/2:(oh-ih)/2:color=#101319,format=yuv420p`;
    await runFfmpeg([
      "-y",
      "-loglevel",
      "error",
      "-loop",
      "1",
      "-t",
      String(secs),
      "-i",
      sourceImage,
      "-f",
      "lavfi",
      "-i",
      `sine=frequency=${freq}:duration=${secs}`,
      "-vf",
      vf,
      "-r",
      String(FPS),
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-c:a",
      "aac",
      "-shortest",
      outPath,
    ]);
  } else {
    const hueShift = seed % 360;
    const vf = `hue=h=${hueShift}:s=0.85,format=yuv420p`;
    await runFfmpeg([
      "-y",
      "-loglevel",
      "error",
      "-f",
      "lavfi",
      "-i",
      `testsrc2=size=${w}x${h}:rate=${FPS}:duration=${secs}`,
      "-f",
      "lavfi",
      "-i",
      `sine=frequency=${freq}:duration=${secs}`,
      "-vf",
      vf,
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-c:a",
      "aac",
      "-shortest",
      outPath,
    ]);
  }

  return { file: filename, kind: "video" };
}

async function processQueue(): Promise<void> {
  if (workerBusy) return;
  const nextId = JOB_QUEUE.shift();
  if (!nextId) return;
  const job = JOBS.get(nextId);
  if (!job || job.status === "cancelled") {
    void processQueue();
    return;
  }

  workerBusy = true;
  job.status = "running";
  job.started = Date.now() / 1000;
  job.progress = 0.05;
  job.message = "iniciando…";

  try {
    const res = await runLocalDemoJob(job);
    job.status = "done";
    job.progress = 1;
    job.message = "pronto";
    job.result = res;
    job.finished = Date.now() / 1000;

    const entry: HistoryEntry = {
      id: job.id,
      created: job.created,
      took: Number((job.finished - job.started).toFixed(1)),
      file: res.file,
      kind: res.kind,
      params: job.params,
    };
    HISTORY.unshift(entry);
    saveJson(HISTORY_FILE, HISTORY);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    job.status = "error";
    job.error = msg;
    job.finished = Date.now() / 1000;
  } finally {
    workerBusy = false;
    void processQueue();
  }
}

function publicJob(job: InternalJob) {
  let queuePosition: number | null = null;
  if (job.status === "queued") {
    const waitingIds = JOB_QUEUE.filter((id) => JOBS.get(id)?.status === "queued");
    const idx = waitingIds.indexOf(job.id);
    queuePosition = idx >= 0 ? idx + 1 : 1;
  }
  return {
    id: job.id,
    status: job.status,
    progress: job.progress,
    message: job.message,
    error: job.error,
    result: job.result,
    created: job.created,
    started: job.started,
    finished: job.finished,
    params: job.params,
    queue_position: queuePosition,
  };
}

function listPublicJobs() {
  const all = Array.from(JOBS.values());
  const running = all.filter((j) => j.status === "running");
  const queued = all
    .filter((j) => j.status === "queued")
    .sort((a, b) => a.created - b.created);
  const finished = all
    .filter((j) => j.status === "done" || j.status === "error" || j.status === "cancelled")
    .sort((a, b) => (b.finished ?? b.created) - (a.finished ?? a.created))
    .slice(0, 40);
  return [...running, ...queued, ...finished].map(publicJob);
}

function normalizeBaseUrl(rawUrl: string): string {
  return rawUrl.trim().replace(/\/+$/, "");
}

function isValidHttpUrl(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

async function fetchRemote(
  baseUrl: string,
  token: string,
  targetPath: string,
  init: RequestInit = {}
): Promise<globalThis.Response> {
  const headers = new Headers(init.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
    headers.set("Cookie", `h3t=${token}`);
  }
  const url = `${normalizeBaseUrl(baseUrl)}${targetPath}`;
  return fetch(url, { ...init, headers });
}

function safeResolve(baseDir: string, rel: string): string | null {
  const clean = rel.replace(/^\/+/, "");
  const resolved = path.resolve(baseDir, clean);
  if (!resolved.startsWith(path.resolve(baseDir) + path.sep)) {
    return null;
  }
  return resolved;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "250mb" }));

  // Bridge configuration endpoints
  app.get("/api/bridge/config", (_req: Request, res: Response) => {
    res.json({
      mode: bridgeState.mode,
      remoteUrl: bridgeState.remoteUrl,
      hasToken: Boolean(bridgeState.remoteToken),
    });
  });

  app.post("/api/bridge/config", (req: Request, res: Response) => {
    const { mode, remoteUrl, remoteToken } = req.body as {
      mode?: "local" | "remote";
      remoteUrl?: string;
      remoteToken?: string;
    };
    const nextMode = mode === "remote" ? "remote" : "local";
    const cleanedUrl = normalizeBaseUrl(remoteUrl || "");

    if (nextMode === "remote" && !isValidHttpUrl(cleanedUrl)) {
      res.status(400).json({ error: "Informe uma URL HTTP/HTTPS válida para o servidor Python." });
      return;
    }

    bridgeState = {
      mode: nextMode,
      remoteUrl: cleanedUrl,
      remoteToken:
        remoteToken === undefined
          ? bridgeState.remoteToken
          : String(remoteToken).trim(),
    };
    saveJson(BRIDGE_FILE, bridgeState);
    res.json({
      mode: bridgeState.mode,
      remoteUrl: bridgeState.remoteUrl,
      hasToken: Boolean(bridgeState.remoteToken),
    });
  });

  app.post("/api/bridge/test", async (req: Request, res: Response) => {
    const { remoteUrl, remoteToken } = req.body as {
      remoteUrl?: string;
      remoteToken?: string;
    };
    const url = normalizeBaseUrl(remoteUrl || bridgeState.remoteUrl || "");
    const token =
      remoteToken !== undefined ? String(remoteToken).trim() : bridgeState.remoteToken;

    if (!isValidHttpUrl(url)) {
      res.status(400).json({ error: "URL inválida. Use o formato http://127.0.0.1:7860" });
      return;
    }

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 6000);
      const r = await fetchRemote(url, token, "/api/status", {
        signal: controller.signal,
      });
      clearTimeout(timeout);
      if (!r.ok) {
        const text = await r.text();
        res.status(r.status).json({
          error: `Servidor respondeu ${r.status}: ${text.slice(0, 200)}`,
        });
        return;
      }
      const data = await r.json();
      res.json({ ok: true, status: data });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(502).json({
        error: `Não foi possível alcançar ${url}: ${msg}`,
      });
    }
  });

  // Python kit inspection & downloads
  app.get("/api/python-kit", (_req: Request, res: Response) => {
    res.json(readPythonKitFiles());
  });

  app.get("/api/python-kit/download/:filename", (req: Request, res: Response) => {
    const item = readPythonKitFiles().find((f) => f.filename === req.params.filename);
    if (!item) {
      res.status(404).json({ error: "Arquivo não encontrado." });
      return;
    }
    res.setHeader("Content-Disposition", `attachment; filename="${item.filename}"`);
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.send(item.content);
  });

  app.get("/api/notebook/download", (_req: Request, res: Response) => {
    const nbPath = path.resolve(process.cwd(), "notebooks", "H3_Studio_Kaggle_Colab.ipynb");
    if (!fs.existsSync(nbPath)) {
      res.status(404).json({ error: "Notebook não encontrado." });
      return;
    }
    const raw = fs.readFileSync(nbPath, "utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="H3_Studio_Kaggle_Colab.ipynb"');
    res.setHeader("Content-Type", "application/x-ipynb+json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.send(raw);
  });

  // Status endpoint (local or remote proxy)
  app.get("/api/status", async (_req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/status"
        );
        const data = (await r.json()) as Record<string, unknown>;
        res.status(r.status).json({
          ...data,
          bridgeMode: "remote",
          remoteUrl: bridgeState.remoteUrl,
        });
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({
          engine: "offline",
          description: `Falha ao conectar no servidor remoto (${msg})`,
          busy: false,
          bridgeMode: "remote",
          remoteUrl: bridgeState.remoteUrl,
        });
        return;
      }
    }

    const busy = Array.from(JOBS.values()).some(
      (j) => j.status === "queued" || j.status === "running"
    );
    res.json({
      engine: "demo",
      description: "Motor local integrado (Demo com FFmpeg — sem necessidade de GPU)",
      repo: null,
      offload: null,
      busy,
      bridgeMode: "local",
    });
  });

  // Preferences persistence (appearance, zoom, studio draft)
  app.get("/api/preferences", async (_req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/preferences"
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }
    res.json(preferencesState);
  });

  app.put("/api/preferences", async (req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/preferences",
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(req.body),
          }
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }
    const body = req.body as Record<string, unknown>;
    if (!body || typeof body !== "object") {
      res.status(400).json({ error: "Formato inválido." });
      return;
    }
    if (body.appearance && typeof body.appearance === "object") {
      preferencesState = { ...preferencesState, appearance: body.appearance };
    }
    if (body.draft && typeof body.draft === "object") {
      preferencesState = { ...preferencesState, draft: body.draft };
    }
    saveJson(PREFS_FILE, preferencesState);
    res.json(preferencesState);
  });

  // History endpoint
  app.get("/api/history", async (_req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/history"
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: `Erro ao buscar histórico remoto: ${msg}` });
        return;
      }
    }
    res.json(HISTORY);
  });

  // Delete history entry
  app.delete("/api/history/:id", async (req: Request, res: Response) => {
    const id = String(req.params.id || "");
    if (!/^[a-f0-9]+$/i.test(id)) {
      res.status(400).json({ error: "ID inválido." });
      return;
    }

    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          `/api/history/${id}`,
          { method: "DELETE" }
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }

    const idx = HISTORY.findIndex((item) => item.id === id);
    if (idx >= 0) {
      const [removed] = HISTORY.splice(idx, 1);
      const filePath = safeResolve(OUT_DIR, removed.file);
      if (filePath && fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
      }
      saveJson(HISTORY_FILE, HISTORY);
    }
    res.json({ ok: true });
  });

  // Jobs queue listing, polling, and cancellation
  app.get("/api/jobs", async (_req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/jobs"
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }
    res.json(listPublicJobs());
  });

  app.get("/api/jobs/:id", async (req: Request, res: Response) => {
    const id = String(req.params.id || "");
    if (!/^[a-f0-9]+$/i.test(id)) {
      res.status(400).json({ error: "ID inválido." });
      return;
    }

    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          `/api/jobs/${id}`
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }

    const job = JOBS.get(id);
    if (!job) {
      res.status(404).json({ error: "Job não encontrado." });
      return;
    }
    res.json(publicJob(job));
  });

  app.delete("/api/jobs/:id", async (req: Request, res: Response) => {
    const id = String(req.params.id || "");
    if (!/^[a-f0-9]+$/i.test(id)) {
      res.status(400).json({ error: "ID inválido." });
      return;
    }

    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          `/api/jobs/${id}`,
          { method: "DELETE" }
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }

    const job = JOBS.get(id);
    if (!job) {
      res.status(404).json({ error: "Job não encontrado." });
      return;
    }
    if (job.status === "running") {
      res.status(409).json({ error: "Esta geração já está em execução e não pode ser removida." });
      return;
    }
    if (job.status === "queued") {
      job.status = "cancelled";
      job.message = "cancelado";
      job.finished = Date.now() / 1000;
      res.json({ ok: true, cancelled: true, job: publicJob(job) });
      return;
    }
    JOBS.delete(id);
    res.json({ ok: true, removed: true });
  });

  // Generate endpoint
  app.post("/api/generate", async (req: Request, res: Response) => {
    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          "/api/generate",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(req.body),
          }
        );
        const data = await r.json();
        res.status(r.status).json(data);
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: `Falha ao enviar para o servidor remoto: ${msg}` });
        return;
      }
    }

    try {
      const body = req.body as {
        mode?: GenerationMode;
        prompt?: string;
        seconds?: number | null;
        width?: number | null;
        height?: number | null;
        seed?: number | null;
        steps?: number | null;
        guidance?: number | null;
        lora?: string | null;
        lora_scale?: number | null;
        loras?: Array<{ source: string; scale: number }>;
        model?: string | null;
        sampler?: string | null;
        samples?: number | null;
        video_shift?: number | null;
        audio_shift?: number | null;
        image?: { name?: string; data: string };
        last_image?: { name?: string; data: string };
        refs?: Array<{ name?: string; type?: string; data: string }>;
      };

      const mode = body.mode;
      if (!mode || !["t2va", "fl2va", "ref2va", "image"].includes(mode)) {
        res.status(400).json({ error: "Modo de geração inválido." });
        return;
      }

      const prompt = (body.prompt || "").trim();
      if (!prompt) {
        res.status(400).json({ error: "Escreva um prompt antes de gerar." });
        return;
      }

      const jid = crypto.randomBytes(6).toString("hex");
      const files: InternalJob["files"] = {};
      const uploadNames: string[] = [];

      if (body.image?.data) {
        const saved = saveUpload(body.image.data, body.image.name, jid);
        files.image = saved;
        uploadNames.push(body.image.name || path.basename(saved));
      }
      if (body.last_image?.data) {
        const saved = saveUpload(body.last_image.data, body.last_image.name, jid);
        files.last_image = saved;
        uploadNames.push(body.last_image.name || path.basename(saved));
      }
      if (Array.isArray(body.refs) && body.refs.length > 0) {
        files.refs = body.refs.map((ref) => {
          const saved = saveUpload(ref.data, ref.name, jid);
          const name = ref.name || path.basename(saved);
          uploadNames.push(name);
          return {
            kind: kindOf(name, ref.type || ""),
            name,
            path: saved,
          };
        });
      }

      if (mode === "fl2va" && !files.image && !files.last_image) {
        res.status(400).json({ error: "Envie ao menos o primeiro ou o último quadro." });
        return;
      }
      if (mode === "ref2va" && (!files.refs || files.refs.length === 0)) {
        res.status(400).json({ error: "Envie ao menos uma referência (imagem, vídeo ou áudio)." });
        return;
      }

      const seconds = mode === "image" ? null : Number(body.seconds || 5);
      const job: InternalJob = {
        id: jid,
        status: "queued",
        progress: 0,
        message: "na fila",
        created: Date.now() / 1000,
        params: {
          mode,
          prompt,
          seconds,
          width: body.width ? snap32(body.width) : null,
          height: body.height ? snap32(body.height) : null,
          frames: seconds ? snapFrames(seconds) : null,
          seed: body.seed ?? -1,
          seed_used: null,
          steps: body.steps ?? null,
          guidance: body.guidance ?? null,
          lora: body.lora?.trim() || null,
          lora_scale: body.lora_scale ?? null,
          ...(Array.isArray(body.loras) ? { loras: body.loras } : {}),
          ...(body.model ? { model: body.model } : {}),
          ...(body.sampler ? { sampler: body.sampler } : {}),
          ...(typeof body.samples === "number" ? { samples: body.samples } : {}),
          ...(typeof body.video_shift === "number" ? { video_shift: body.video_shift } : {}),
          ...(typeof body.audio_shift === "number" ? { audio_shift: body.audio_shift } : {}),
          uploads: uploadNames,
        } as JobParams,
        files,
      };

      JOBS.set(jid, job);
      JOB_QUEUE.push(jid);
      void processQueue();

      res.json({ id: jid });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(400).json({ error: msg });
    }
  });

  // Output media streaming (local or remote proxy with Range support)
  app.get("/outputs/:filename", async (req: Request, res: Response) => {
    const filename = String(req.params.filename || "");
    if (!filename || filename === "history.json") {
      res.status(403).json({ error: "Acesso negado." });
      return;
    }

    if (bridgeState.mode === "remote" && bridgeState.remoteUrl) {
      try {
        const range = req.headers.range;
        const r = await fetchRemote(
          bridgeState.remoteUrl,
          bridgeState.remoteToken,
          `/outputs/${encodeURIComponent(filename)}`,
          range ? { headers: { Range: range } } : {}
        );
        res.status(r.status);
        const contentType = r.headers.get("content-type");
        const contentLength = r.headers.get("content-length");
        const contentRange = r.headers.get("content-range");
        const acceptRanges = r.headers.get("accept-ranges");
        if (contentType) res.setHeader("Content-Type", contentType);
        if (contentLength) res.setHeader("Content-Length", contentLength);
        if (contentRange) res.setHeader("Content-Range", contentRange);
        if (acceptRanges) res.setHeader("Accept-Ranges", acceptRanges);
        if (r.body) {
          Readable.fromWeb(r.body as Parameters<typeof Readable.fromWeb>[0]).pipe(res);
        } else {
          res.end();
        }
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.status(502).json({ error: msg });
        return;
      }
    }

    const filePath = safeResolve(OUT_DIR, filename);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: "Arquivo não encontrado." });
      return;
    }
    res.sendFile(filePath);
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`H3 Studio running on http://0.0.0.0:${PORT}`);
  });
}

void createServer();
