import { useEffect, useState } from "react";
import { Check, Copy, Download, Moon, Sun } from "lucide-react";
import type { EngineStatus, PythonKitFile } from "../types";
import { connectEngine, currentEngineUrl, disconnectEngine } from "../utils/engineClient";
import { downloadFile, downloadProjectZip, downloadPublishNotebook, readKit, readNotebook, runtimeNotebook } from "../utils/projectDownload";

interface PythonMotorViewProps {
  status: EngineStatus;
  onConfigSaved: () => Promise<void>;
  theme: "dark" | "light";
  onToggleTheme: () => void;
}

function downloadBlobFile(filename: string, content: string, mimeType = "text/plain;charset=utf-8") {
  downloadFile(filename, new Blob([content], { type: mimeType }));
}

export function PythonMotorView({
  status,
  onConfigSaved,
  theme,
  onToggleTheme,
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
        <section className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl p-6 flex flex-col gap-5">
          {isDirectPython ? (
            <>
              <div>
                <h1 className="font-display text-lg font-semibold text-neutral-900 dark:text-[#F1F3F6]">
                  Servidor Python ativo (Notebook / GPU)
                </h1>
                <p className="text-sm text-neutral-500 dark:text-[#8E96A4] mt-1 leading-relaxed">
                  Esta interface está rodando diretamente no servidor Python do seu ambiente com GPU, sem precisar de ponte ou ComfyUI.
                </p>
              </div>
              <div className="rounded-lg bg-neutral-50 dark:bg-[#101218] border border-neutral-200 dark:border-[#232732] p-4 flex flex-col gap-2 text-xs font-mono tabular-nums text-neutral-600 dark:text-[#949BA8]">
                <div>
                  motor: <span className="text-neutral-900 dark:text-[#E8EBEF]">{status.engine}</span>
                </div>
                {status.repo && (
                  <div>
                    repositório: <span className="text-neutral-900 dark:text-[#E8EBEF]">{status.repo}</span>
                  </div>
                )}
                {status.offload && (
                  <div>
                    offload: <span className="text-neutral-900 dark:text-[#E8EBEF]">{status.offload}</span>
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              <div>
                <h1 className="font-display text-lg font-semibold text-neutral-900 dark:text-[#F1F3F6]">
                  Conexão do Motor H3
                </h1>
                <p className="text-sm text-neutral-500 dark:text-[#8E96A4] mt-1 leading-relaxed">
                  Use o modo de demonstração integrado para testar o fluxo ou aponte o H3 Studio para o servidor Python rodando no Kaggle, Colab ou na sua GPU.
                </p>
              </div>

              <div className="grid grid-cols-2 gap-1.5 p-1 bg-neutral-100 dark:bg-[#101218] border border-neutral-200 dark:border-[#232732] rounded-lg">
                <button
                  type="button"
                  onClick={() => setSelectedMode("local")}
                  className={`px-3 py-2 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    selectedMode === "local"
                      ? "bg-[#5B7CFA] text-white"
                      : "text-neutral-600 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-white"
                  }`}
                >
                  {status.engine === "demo" && !currentEngineUrl() ? "Demo local" : "Sem ponte"}
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedMode("remote")}
                  className={`px-3 py-2 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    selectedMode === "remote"
                      ? "bg-[#5B7CFA] text-white"
                      : "text-neutral-600 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-white"
                  }`}
                >
                  MiniMax-H3 (Python)
                </button>
              </div>

              {selectedMode === "remote" && (
                <div className="flex flex-col gap-4">
                  <div>
                    <label
                      htmlFor="remote-url"
                      className="block text-xs font-medium text-neutral-600 dark:text-[#949BA8] mb-1.5"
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
                      className="w-full rounded-lg bg-neutral-50 dark:bg-[#101218] border border-neutral-200 dark:border-[#262B37] px-3 py-2 text-sm text-neutral-900 dark:text-[#E8EBEF] focus:outline-2 focus:outline-[#5B7CFA]"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="remote-token"
                      className="block text-xs font-medium text-neutral-600 dark:text-[#949BA8] mb-1.5"
                    >
                      Token da sessão (se não estiver no link)
                    </label>
                    <input
                      id="remote-token"
                      type="password"
                      value={remoteToken}
                      onChange={(e) => setRemoteToken(e.target.value)}
                      placeholder="O token fica apenas nesta aba"
                      autoComplete="off"
                      className="w-full rounded-lg bg-neutral-50 dark:bg-[#101218] border border-neutral-200 dark:border-[#262B37] px-3 py-2 text-sm text-neutral-900 dark:text-[#E8EBEF] focus:outline-2 focus:outline-[#5B7CFA]"
                    />
                  </div>
                </div>
              )}

              {feedback && (
                <div
                  className={`rounded-lg border p-3 text-xs leading-relaxed ${
                    feedback.kind === "ok"
                      ? "border-emerald-300 dark:border-emerald-900/60 bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300"
                      : "border-red-300 dark:border-red-900/60 bg-red-50 dark:bg-red-950/30 text-red-700 dark:text-red-300"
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
                    className="px-4 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#2A303E] hover:border-[#5B7CFA] text-neutral-800 dark:text-[#E8EBEF] disabled:opacity-50 cursor-pointer"
                  >
                    {testing ? "Testando…" : "Testar conexão"}
                  </button>
                )}
                <button
                  type="button"
                  disabled={saving || (selectedMode === "remote" && !remoteUrl.trim())}
                  onClick={() => void handleSave()}
                  className="px-4 py-2 rounded-lg text-xs font-semibold bg-[#5B7CFA] hover:bg-[#4A6BE8] text-white disabled:opacity-50 cursor-pointer"
                >
                  {saving ? "Aplicando…" : selectedMode === "remote" ? "Conectar nesta aba" : "Desconectar ponte"}
                </button>
              </div>

              <div className="pt-3 border-t border-neutral-100 dark:border-[#20242E] text-xs text-neutral-500 dark:text-[#8E96A4] leading-relaxed">
                Estado atual:{" "}
                <span className="text-neutral-800 dark:text-[#DDE1E8] font-medium">
                  {status.description}
                </span>
              </div>
            </>
          )}
        </section>

          <section className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl p-6 flex flex-col gap-3">
            <div>
              <h2 className="font-display text-sm font-semibold text-neutral-900 dark:text-[#F1F3F6]">
                Projeto, notebooks e GitHub
              </h2>
              <p className="text-xs text-neutral-500 dark:text-[#8E96A4] mt-1 leading-relaxed">
                Baixe o código atualizado para rodar com GPU ou publicar no GitHub. O ZIP não inclui pesos, mídias ou credenciais.
              </p>
            </div>
            {notebookError && (
              <p className="text-xs text-red-600 dark:text-red-400">{notebookError}</p>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={notebookBusy}
                onClick={() => void handleDownloadNotebook()}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-[#5B7CFA] hover:bg-[#4A6BE8] text-white whitespace-nowrap cursor-pointer disabled:opacity-50"
              >
                <Download className="w-3.5 h-3.5" />
                <span>{notebookBusy ? "Preparando…" : "Notebook GPU"}</span>
              </button>

              <button
                type="button"
                disabled={notebookBusy}
                onClick={() => void handleCopyNotebook()}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#2A303E] hover:border-[#5B7CFA] text-neutral-800 dark:text-[#E8EBEF] whitespace-nowrap cursor-pointer disabled:opacity-50"
              >
                {notebookCopied ? (
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{notebookCopied ? "JSON copiado" : "Copiar JSON"}</span>
              </button>
              <button type="button" disabled={notebookBusy} onClick={() => void handleProjectDownload(downloadProjectZip)}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-[#5B7CFA] hover:bg-[#4A6BE8] text-white cursor-pointer disabled:opacity-50">
                <Download className="w-3.5 h-3.5" /> Baixar projeto ZIP
              </button>
              <button type="button" disabled={notebookBusy} onClick={() => void handleProjectDownload(downloadPublishNotebook)}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#2A303E] hover:border-[#5B7CFA] cursor-pointer disabled:opacity-50">
                <Download className="w-3.5 h-3.5" /> Notebook para publicar no GitHub
              </button>
            </div>
          </section>

        <section className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl p-6 flex items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-sm font-semibold text-neutral-900 dark:text-[#F1F3F6]">
              Aparência da interface
            </h2>
            <p className="text-xs text-neutral-500 dark:text-[#8E96A4] mt-0.5">
              Alterne entre estúdio escuro de baixo brilho e tema claro.
            </p>
          </div>
          <button
            type="button"
            onClick={onToggleTheme}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#2A303E] bg-neutral-50 dark:bg-[#101218] text-neutral-800 dark:text-[#E8EBEF] hover:border-[#5B7CFA] cursor-pointer whitespace-nowrap shrink-0"
          >
            {theme === "dark" ? (
              <>
                <Sun className="w-3.5 h-3.5" />
                <span>Tema claro</span>
              </>
            ) : (
              <>
                <Moon className="w-3.5 h-3.5" />
                <span>Tema escuro</span>
              </>
            )}
          </button>
        </section>
      </div>

      {/* Right: Standalone Python Kit Viewer & Downloader */}
      <section className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl p-6 flex flex-col gap-5 min-w-0">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-neutral-900 dark:text-[#F1F3F6]">
              Kit Python Independente (MiniMax-H3)
            </h2>
            <p className="text-xs text-neutral-500 dark:text-[#8E96A4] mt-0.5">
              Arquivos incluídos em <code className="font-mono">python/</code> no repositório para rodar localmente ou no Kaggle/Colab.
            </p>
          </div>

          {currentKitFile && (
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => void handleCopyCode()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#2A303E] hover:border-[#5B7CFA] text-neutral-800 dark:text-[#E8EBEF] cursor-pointer whitespace-nowrap"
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
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-[#5B7CFA] hover:bg-[#4A6BE8] text-white cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Baixar {currentKitFile.filename}</span>
              </button>
            </div>
          )}
        </div>

        {kitFiles.length > 0 && currentKitFile ? (
          <>
            <div className="flex items-center gap-1 p-1 bg-neutral-100 dark:bg-[#101218] border border-neutral-200 dark:border-[#232732] rounded-lg overflow-x-auto">
              {kitFiles.map((file) => {
                const active = file.filename === currentKitFile.filename;
                return (
                  <button
                    key={file.filename}
                    type="button"
                    onClick={() => setActiveFile(file.filename)}
                    className={`px-3 py-1.5 text-xs font-mono rounded-md whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      active
                        ? "bg-white dark:bg-[#1E222C] text-neutral-950 dark:text-white shadow-xs"
                        : "text-neutral-600 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-white"
                    }`}
                  >
                    {file.filename}
                  </button>
                );
              })}
            </div>

            <p className="text-xs text-neutral-600 dark:text-[#949BA8]">
              <strong className="text-neutral-900 dark:text-[#E8EBEF] font-medium">
                {currentKitFile.title}:
              </strong>{" "}
              {currentKitFile.summary}
            </p>

            <pre className="rounded-lg bg-neutral-950 text-[#D7DCE5] p-4 text-xs font-mono leading-relaxed overflow-auto max-h-[540px] border border-neutral-800">
              <code>{currentKitFile.content}</code>
            </pre>
          </>
        ) : (
          <p className="text-xs text-neutral-500 dark:text-[#8E96A4] py-8">
            {kitError ? "Não foi possível carregar o kit. Recarregue a página." : "Carregando arquivos do repositório…"}
          </p>
        )}
      </section>
    </div>
  );
}
