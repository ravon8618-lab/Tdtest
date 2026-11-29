import { strToU8, zipSync } from "fflate";
import type { PythonKitFile } from "../types";
import { engineFetch } from "./engineClient";

export const runtimeNotebook = "H3_Studio_Kaggle_Colab.ipynb";
const publishNotebook = "H3_Publicar_GitHub_Colab.ipynb";
const projectZipName = "H3-Studio-GitHub.zip";

const rawProjectFiles = import.meta.glob(
  [
    "/README.md",
    "/index.html",
    "/package.json",
    "/tsconfig.json",
    "/vite.config.ts",
    "/metadata.json",
    "/server.ts",
    "/.gitignore",
    "/python/server.py",
    "/python/engine.py",
    "/python/requirements.txt",
    "/notebooks/H3_Studio_Kaggle_Colab.ipynb",
    "/notebooks/H3_Publicar_GitHub_Colab.ipynb",
    "/src/**/*.ts",
    "/src/**/*.tsx",
    "/src/**/*.css",
  ],
  { query: "?raw", import: "default", eager: true }
) as Record<string, string>;

const KIT_SPEC: Array<{
  filename: string;
  key: string;
  title: string;
  summary: string;
}> = [
  {
    filename: "server.py",
    key: "/python/server.py",
    title: "Servidor Local / Ponte H3",
    summary:
      "Servidor HTTP puro (sem FastAPI) que serve a interface compilada e a API do MiniMax-H3 com fila, histórico, CORS e autenticação por token.",
  },
  {
    filename: "engine.py",
    key: "/python/engine.py",
    title: "Motor MiniMax-H3 (Wan2GP Tensor-Parallel)",
    summary:
      "Motor com suporte a t2va, fl2va e ref2va em INT8 ConvRot + Qwen3-VL GGUF com Tensor Parallel em 2x T4, VAE paralelo e fallback Diffusers.",
  },
  {
    filename: "requirements.txt",
    key: "/python/requirements.txt",
    title: "Dependências Python",
    summary: "Bibliotecas necessárias na máquina com GPU para executar o MiniMax-H3 real.",
  },
  {
    filename: "README.md",
    key: "/README.md",
    title: "Guia do Repositório",
    summary: "Instruções para subir no GitHub e rodar no Kaggle com GPU ou localmente.",
  },
];

export function downloadFile(filename: string, data: Blob): void {
  const url = URL.createObjectURL(data);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function readKit(): Promise<PythonKitFile[]> {
  try {
    const res = await engineFetch("/api/python-kit", {
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok && res.headers.get("content-type")?.includes("application/json")) {
      const data = (await res.json()) as PythonKitFile[];
      if (Array.isArray(data) && data.length > 0) {
        return data;
      }
    }
  } catch {
    // Fallback to bundled raw files
  }

  return KIT_SPEC.map((item) => ({
    filename: item.filename,
    title: item.title,
    summary: item.summary,
    content: rawProjectFiles[item.key] ?? `# Arquivo não encontrado: ${item.key.slice(1)}`,
  }));
}

export async function readNotebook(): Promise<string> {
  try {
    const res = await engineFetch("/api/notebook/download", {
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok) {
      const text = await res.text();
      const parsed = JSON.parse(text) as { cells?: unknown };
      if (parsed && Array.isArray(parsed.cells)) {
        return text;
      }
    }
  } catch {
    // Fallback to bundled raw notebook
  }

  const bundled = rawProjectFiles[`/notebooks/${runtimeNotebook}`];
  if (!bundled) {
    throw new Error("Notebook não encontrado.");
  }
  return bundled;
}

export async function downloadPublishNotebook(): Promise<void> {
  const raw = rawProjectFiles[`/notebooks/${publishNotebook}`];
  if (!raw) {
    throw new Error("Notebook de publicação não encontrado.");
  }
  downloadFile(
    publishNotebook,
    new Blob([raw], { type: "application/x-ipynb+json;charset=utf-8" })
  );
}

export async function downloadProjectZip(): Promise<void> {
  const entries: Record<string, Uint8Array> = {};
  for (const [key, content] of Object.entries(rawProjectFiles)) {
    const relPath = key.replace(/^\/+/, "");
    if (!relPath || typeof content !== "string") continue;
    entries[relPath] = strToU8(content);
  }

  if (Object.keys(entries).length === 0) {
    throw new Error("Nenhum arquivo de projeto disponível para compactar.");
  }

  const zipped = zipSync(entries, { level: 6 });
  downloadFile(
    projectZipName,
    new Blob([new Uint8Array(zipped)], { type: "application/zip" })
  );
}
