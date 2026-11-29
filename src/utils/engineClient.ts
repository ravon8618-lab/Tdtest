import type { EngineStatus, HistoryEntry } from "../types";

let connection: { origin: string; token: string } | null = null;

export function currentEngineUrl() {
  return connection?.origin ?? "";
}

export function disconnectEngine() {
  connection = null;
}

export async function connectEngine(value: string, token: string, save: boolean) {
  let url: URL;
  try {
    url = new URL(value.trim());
  } catch {
    throw new Error("Informe o link HTTPS do servidor Python.");
  }
  const local = ["127.0.0.1", "localhost", "[::1]"].includes(url.hostname);
  if ((url.protocol !== "https:" && !(local && url.protocol === "http:")) || url.username || url.password) {
    throw new Error("Use HTTPS para um motor remoto ou HTTP apenas no seu computador.");
  }
  const nextToken = token.trim() || url.searchParams.get("token") || (connection?.origin === url.origin ? connection.token : "");
  const headers = nextToken ? { Authorization: `Bearer ${nextToken}` } : undefined;
  let response: Response;
  try {
    response = await fetch(`${url.origin}/api/status`, { headers, redirect: "error", signal: AbortSignal.timeout(10000) });
  } catch {
    throw new Error("O servidor não respondeu. Confira se o notebook e o túnel ainda estão em execução.");
  }
  if (response.status === 401) throw new Error("Acesso negado. Cole o link completo da sessão ou informe o token atualizado.");
  if (!response.ok || !response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Esse endereço não retornou o status do Motor Python.");
  }
  const status = (await response.json()) as EngineStatus;
  if (status.bridgeMode !== "direct") throw new Error("O endereço precisa apontar diretamente para o servidor Python.");
  if (save) connection = { origin: url.origin, token: nextToken };
  return status;
}

export async function engineFetch(path: string, init?: RequestInit) {
  if (!connection) return fetch(path, init);
  const headers = new Headers(init?.headers);
  if (connection.token) headers.set("Authorization", `Bearer ${connection.token}`);
  return fetch(`${connection.origin}${path}`, { ...init, headers, redirect: "error" });
}

export function outputUrl(entry: HistoryEntry, download = false) {
  const fallback = `/outputs/${encodeURIComponent(entry.file)}`;
  const path = entry.mediaPath?.startsWith("/outputs/") ? entry.mediaPath : fallback;
  const query = download ? `${path.includes("?") ? "&" : "?"}download=1` : "";
  return `${connection?.origin ?? ""}${path}${query}`;
}
