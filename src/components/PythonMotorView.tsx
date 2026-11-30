import { useEffect, useState } from "react";
import { Check, Copy, Download, Palette } from "lucide-react";
import type { EngineStatus, PythonKitFile } from "../types";
import { connectEngine, currentEngineUrl, disconnectEngine } from "../utils/engineClient";
import { downloadFile, downloadProjectZip, downloadPublishNotebook, readKit, readNotebook, runtimeNotebook } from "../utils/projectDownload";

interface PythonMotorViewProps {
  status: EngineStatus;
  onConfigSaved: () => Promise<void>;
  onOpenAppearance: () => void;
}

function downloadBlobFile(filename: string, content: string, mimeType = "text/plain;charset=utf-8") {
  downloadFile(filename, new Blob([content], { type: mimeType }));
}

export function PythonMotorView({
  status,
  onConfigSaved,
  onOpenAppearance,
}: PythonMotorViewProps) {
  const [remoteUrl, setRemoteUrl] = useState(currentEngineUrl);
  const [remoteToken, setRemoteToken] = useState("");
  const [selectedMode, setSelectedMode] = useState<"local" | "remote">(status.engine === "demo" && !currentEngineUrl() ? "local" : "remote");

  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(
    null
  );

  const [kitFiles, setKitFiles] = useState<PythonKitFile[]>([]);
  const [activeFile, setActiveFile] = useState("server.py");
  const [copiedFile, setCopiedFile] = useState<string | null>(null);
  const [notebookBusy, setNotebookBusy] = useState(false);
  const [notebookCopied, setNotebookCopied] = useState(false);
  const [notebookError, setNotebookError] = useState<string | null>(null);
  const [kitError, setKitError] = useState(false);

  const isDirectPython = status.bridgeMode === "direct";

  useEffect(() => {
    void readKit().then(setKitFiles).catch(() => setKitError(true));
  }, []);

  const handleTest = async () => {
    setFeedback(null);
    setTesting(true);
    try {
      const data = await connectEngine(remoteUrl, remoteToken, false);
      const repo = data.repo ? ` · ${data.repo}` : "";
      setFeedback({
        kind: "ok",
        text: `Conexão confirmada! Motor ativo: ${data.engine}${repo}.`,
      });
    } catch (err) {
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : "Não foi possível conectar.",
      });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async () => {
    setFeedback(null);
    setSaving(true);
    try {
      if (selectedMode === "remote") {
        await connectEngine(remoteUrl, remoteToken, true);
        setRemoteUrl(currentEngineUrl());
        setRemoteToken("");
      } else {
        disconnectEngine();
        setRemoteUrl("");
        setRemoteToken("");
      }
      await onConfigSaved();
      setFeedback({
        kind: "ok",
        text:
          selectedMode === "remote"
            ? "Motor conectado nesta aba. Volte ao Estúdio para gerar."
            : "Sessão remota desconectada.",
      });
    } catch (err) {
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : "Erro ao salvar configuração.",
      });
    } finally {
      setSaving(false);
    }
  };

  const fetchValidatedNotebook = async (): Promise<string> => {
    const raw = await readNotebook();
    const parsed = JSON.parse(raw) as { cells?: unknown };
    if (!parsed || !Array.isArray(parsed.cells)) {
      throw new Error("O servidor não retornou um arquivo .ipynb válido.");
    }
    return raw;
  };

  const handleDownloadNotebook = async () => {
    setNotebookError(null);
    setNotebookBusy(true);
    try {
      const raw = await fetchValidatedNotebook();
      downloadBlobFile(
        runtimeNotebook,
        raw,
        "application/x-ipynb+json;charset=utf-8"
      );
    } catch (err) {
      setNotebookError(
        err instanceof Error ? err.message : "Não foi possível baixar o notebook."
      );
    } finally {
      setNotebookBusy(false);
    }
  };

  const handleProjectDownload = async (save: () => Promise<void>) => {
    setNotebookBusy(true);
    setNotebookError(null);
    try {
      await save();
    } catch {
      setNotebookError("Não foi possível preparar o download. Recarregue a página e tente novamente.");
    } finally {
      setNotebookBusy(false);
    }
  };

  const handleCopyNotebook = async () => {
    setNotebookError(null);
    setNotebookBusy(true);
    try {
      const raw = await fetchValidatedNotebook();
      await navigator.clipboard.writeText(raw);
      setNotebookCopied(true);
      window.setTimeout(() => setNotebookCopied(false), 1800);
    } catch (err) {
      setNotebookError(
        err instanceof Error ? err.message : "Não foi possível copiar o notebook."
      );
    } finally {
      setNotebookBusy(false);
    }
  };

  const currentKitFile =
    kitFiles.find((f) => f.filename === activeFile) || kitFiles[0] || null;

  const handleCopyCode = async () => {
    if (!currentKitFile) return;
    try {
      await navigator.clipboard.writeText(currentKitFile.content);
      setCopiedFile(currentKitFile.filename);
      window.setTimeout(() => setCopiedFile(null), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-[440px_1fr] gap-6 items-start">
      {/* Left: Engine Connection, Kaggle Notebook Download & Interface Preferences */}
      <div className="flex flex-col gap-6">
        <section className="border rounded-xl p-6 flex flex-col gap-5 h3-card">
          {isDirectPython ? (
            <>
              <div>
                <h1 className="font-display text-lg font-semibold" style={{ color: "var(--h3-text)" }}>
                  Servidor Python ativo (Notebook / GPU)
                </h1>
                <p className="text-sm mt-1 leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
                  Esta interface está rodando diretamente no servidor Python do seu ambiente com GPU, sem precisar de ponte ou ComfyUI.
                </p>
              </div>
              <div
                className="rounded-lg border p-4 flex flex-col gap-2 text-xs font-mono tabular-nums h3-surface-alt"
                style={{ color: "var(--h3-text-muted)" }}
              >
                <div>
                  motor: <span style={{ color: "var(--h3-text)" }}>{status.engine}</span>
                </div>
                {status.repo && (
                  <div>
                    repositório: <span style={{ color: "var(--h3-text)" }}>{status.repo}</span>
                  </div>
                )}
                {status.offload && (
                  <div>
                    offload: <span style={{ color: "var(--h3-text)" }}>{status.offload}</span>
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              <div>
                <h1 className="font-display text-lg font-semibold" style={{ color: "var(--h3-text)" }}>
                  Conexão do Motor H3
                </h1>
                <p className="text-sm mt-1 leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
                  Use o modo de demonstração integrado para testar o fluxo ou aponte o H3 Studio para o servidor Python rodando no Kaggle, Colab ou na sua GPU.
                </p>
              </div>

              <div className="grid grid-cols-2 gap-1.5 p-1 border rounded-lg h3-surface-alt">
                <button
                  type="button"
                  onClick={() => setSelectedMode("local")}
                  className={`px-3 py-2 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    selectedMode === "local" ? "h3-accent-btn" : ""
                  }`}
                  style={selectedMode !== "local" ? { color: "var(--h3-text-muted)" } : undefined}
                >
                  {status.engine === "demo" && !currentEngineUrl() ? "Demo local" : "Sem ponte"}
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedMode("remote")}
                  className={`px-3 py-2 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    selectedMode === "remote" ? "h3-accent-btn" : ""
                  }`}
                  style={selectedMode !== "remote" ? { color: "var(--h3-text-muted)" } : undefined}
                >
                  MiniMax-H3 (Python)
                </button>
              </div>

              {selectedMode === "remote" && (
                <div className="flex flex-col gap-4">
                  <div>
                    <label
                      htmlFor="remote-url"
                      className="block text-xs font-medium mb-1.5"
                      style={{ color: "var(--h3-text-muted)" }}
                    >
                      URL do notebook ou servidor Python
                    </label>
                    <input
                      id="remote-url"
                      type="url"
                      value={remoteUrl}
                      onChange={(e) => setRemoteUrl(e.target.value)}
                      placeholder="https://…trycloudflare.com"
                      autoComplete="off"
                      className="w-full rounded-lg border px-3 py-2 text-sm h3-input"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="remote-token"
                      className="block text-xs font-medium mb-1.5"
                      style={{ color: "var(--h3-text-muted)" }}
                    >
                      Token da sessão (se não estiver no link)
                    </label>
                    <input
                      id="remote-token"
                      type="password"
                      value={remoteToken}
                      onChange={(e) => setRemoteToken(e.target.value)}
                      placeholder="O token fica apenas nesta sessão"
                      autoComplete="off"
                      className="w-full rounded-lg border px-3 py-2 text-sm h3-input"
                    />
                  </div>
                </div>
              )}

              {feedback && (
                <div
                  className={`rounded-lg border p-3 text-xs leading-relaxed ${
                    feedback.kind === "ok"
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                      : "border-red-500/40 bg-red-500/10 text-red-400"
                  }`}
                >
                  {feedback.text}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2.5">
                {selectedMode === "remote" && (
                  <button
                    type="button"
                    disabled={testing || !remoteUrl.trim()}
                    onClick={() => void handleTest()}
                    className="px-4 py-2 rounded-lg text-xs font-medium border h3-surface-alt disabled:opacity-50 cursor-pointer"
                    style={{ color: "var(--h3-text)" }}
                  >
                    {testing ? "Testando…" : "Testar conexão"}
                  </button>
                )}
                <button
                  type="button"
                  disabled={saving || (selectedMode === "remote" && !remoteUrl.trim())}
                  onClick={() => void handleSave()}
                  className="px-4 py-2 rounded-lg text-xs font-semibold h3-accent-btn disabled:opacity-50 cursor-pointer"
                >
                  {saving ? "Aplicando…" : selectedMode === "remote" ? "Conectar nesta aba" : "Desconectar ponte"}
                </button>
              </div>

              <div
                className="pt-3 border-t text-xs leading-relaxed"
                style={{ borderColor: "var(--h3-border)", color: "var(--h3-text-muted)" }}
              >
                Estado atual:{" "}
                <span className="font-medium" style={{ color: "var(--h3-text)" }}>
                  {status.description}
                </span>
              </div>
            </>
          )}
        </section>

        <section className="border rounded-xl p-6 flex flex-col gap-3 h3-card">
          <div>
            <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Projeto, notebooks e GitHub
            </h2>
            <p className="text-xs mt-1 leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
              Baixe o código atualizado para rodar com GPU ou publicar no GitHub. O ZIP não inclui pesos, mídias ou credenciais.
            </p>
          </div>
          {notebookError && (
            <p className="text-xs text-red-500">{notebookError}</p>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={notebookBusy}
              onClick={() => void handleDownloadNotebook()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold h3-accent-btn whitespace-nowrap cursor-pointer disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{notebookBusy ? "Preparando…" : "Notebook GPU"}</span>
            </button>

            <button
              type="button"
              disabled={notebookBusy}
              onClick={() => void handleCopyNotebook()}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border h3-surface-alt whitespace-nowrap cursor-pointer disabled:opacity-50"
              style={{ color: "var(--h3-text)" }}
            >
              {notebookCopied ? (
                <Check className="w-3.5 h-3.5 text-emerald-500" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              <span>{notebookCopied ? "JSON copiado" : "Copiar JSON"}</span>
            </button>
            <button
              type="button"
              disabled={notebookBusy}
              onClick={() => void handleProjectDownload(downloadProjectZip)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" /> Baixar projeto ZIP
            </button>
            <button
              type="button"
              disabled={notebookBusy}
              onClick={() => void handleProjectDownload(downloadPublishNotebook)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer disabled:opacity-50"
              style={{ color: "var(--h3-text)" }}
            >
              <Download className="w-3.5 h-3.5" /> Notebook para publicar no GitHub
            </button>
          </div>
        </section>

        <section className="border rounded-xl p-6 flex items-center justify-between gap-4 h3-card">
          <div>
            <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Aparência, cores e zoom
            </h2>
            <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
              Personalize temas (AMOLED, Branco, Vidro, Glossy, Crimson), códigos #HEX e zoom.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenAppearance}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap shrink-0"
            style={{ color: "var(--h3-text)" }}
          >
            <Palette className="w-3.5 h-3.5" />
            <span>Abrir Aparência</span>
          </button>
        </section>
      </div>

      {/* Right: Standalone Python Kit Viewer & Downloader */}
      <section className="border rounded-xl p-6 flex flex-col gap-5 min-w-0 h3-card">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold" style={{ color: "var(--h3-text)" }}>
              Kit Python Independente (MiniMax-H3)
            </h2>
            <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
              Arquivos incluídos em <code className="font-mono">python/</code> no repositório para rodar localmente ou no Kaggle/Colab.
            </p>
          </div>

          {currentKitFile && (
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => void handleCopyCode()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                style={{ color: "var(--h3-text)" }}
              >
                {copiedFile === currentKitFile.filename ? (
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>
                  {copiedFile === currentKitFile.filename ? "Copiado" : "Copiar"}
                </span>
              </button>

              <button
                type="button"
                onClick={() =>
                  downloadBlobFile(currentKitFile.filename, currentKitFile.content)
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Baixar {currentKitFile.filename}</span>
              </button>
            </div>
          )}
        </div>

        {kitFiles.length > 0 && currentKitFile ? (
          <>
            <div className="flex items-center gap-1 p-1 border rounded-lg overflow-x-auto h3-surface-alt">
              {kitFiles.map((file) => {
                const active = file.filename === currentKitFile.filename;
                return (
                  <button
                    key={file.filename}
                    type="button"
                    onClick={() => setActiveFile(file.filename)}
                    className={`px-3 py-1.5 text-xs font-mono rounded-md whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      active ? "h3-accent-btn" : ""
                    }`}
                    style={!active ? { color: "var(--h3-text-muted)" } : undefined}
                  >
                    {file.filename}
                  </button>
                );
              })}
            </div>

            <p className="text-xs" style={{ color: "var(--h3-text-muted)" }}>
              <strong className="font-medium" style={{ color: "var(--h3-text)" }}>
                {currentKitFile.title}:
              </strong>{" "}
              {currentKitFile.summary}
            </p>

            <pre className="rounded-lg bg-neutral-950 text-[#D7DCE5] p-4 text-xs font-mono leading-relaxed overflow-auto max-h-[540px] border border-neutral-800">
              <code>{currentKitFile.content}</code>
            </pre>
          </>
        ) : (
          <p className="text-xs py-8" style={{ color: "var(--h3-text-muted)" }}>
            {kitError ? "Não foi possível carregar o kit. Recarregue a página." : "Carregando arquivos do repositório…"}
          </p>
        )}
      </section>
    </div>
  );
}
