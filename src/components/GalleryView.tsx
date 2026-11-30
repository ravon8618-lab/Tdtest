import { useMemo, useState } from "react";
import { Download, FileDown, RotateCcw, Search, Trash2 } from "lucide-react";
import type { GenerationMode, HistoryEntry, JobParams } from "../types";
import { engineFetch, outputUrl } from "../utils/engineClient";
import { formatTimestamp, MODE_LABELS } from "../utils/h3Math";
import { downloadPresetTxt, presetFromJobParams } from "../utils/presetTxt";

interface GalleryViewProps {
  history: HistoryEntry[];
  onOpenInStudio: (entry: HistoryEntry) => void;
  onReuseParams: (params: JobParams) => void;
  onHistoryChanged: () => Promise<void>;
  onGoToStudio: () => void;
}

type FilterOption = "all" | GenerationMode;

export function GalleryView({
  history,
  onOpenInStudio,
  onReuseParams,
  onHistoryChanged,
  onGoToStudio,
}: GalleryViewProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<FilterOption>("all");
  const [confirmId, setConfirmId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return history.filter((entry) => {
      if (filter !== "all" && entry.params.mode !== filter) return false;
      if (q && !entry.params.prompt.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [history, query, filter]);

  const handleDelete = async (id: string) => {
    await engineFetch(`/api/history/${id}`, { method: "DELETE" });
    setConfirmId(null);
    await onHistoryChanged();
  };

  const filterButtons: Array<{ id: FilterOption; label: string }> = [
    { id: "all", label: "Todos" },
    { id: "t2va", label: MODE_LABELS.t2va },
    { id: "fl2va", label: MODE_LABELS.fl2va },
    { id: "ref2va", label: MODE_LABELS.ref2va },
    { id: "image", label: MODE_LABELS.image },
  ];

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 flex flex-col gap-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1
            className="font-display text-xl font-semibold text-balance"
            style={{ color: "var(--h3-text)" }}
          >
            Galeria de criações
          </h1>
          <p
            className="text-sm mt-0.5 tabular-nums"
            style={{ color: "var(--h3-text-muted)" }}
          >
            {history.length} {history.length === 1 ? "arquivo salvo" : "arquivos salvos"}
          </p>
        </div>

        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
          <div className="relative">
            <Search
              className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              style={{ color: "var(--h3-text-muted)" }}
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Buscar no prompt…"
              className="pl-9 pr-3 py-2 text-sm rounded-lg border w-full sm:w-64 h3-input"
            />
          </div>

          <div className="flex items-center gap-1 p-1 border rounded-lg overflow-x-auto h3-card">
            {filterButtons.map((btn) => {
              const active = filter === btn.id;
              return (
                <button
                  key={btn.id}
                  type="button"
                  onClick={() => setFilter(btn.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                    active ? "h3-accent-btn" : ""
                  }`}
                  style={!active ? { color: "var(--h3-text-muted)" } : undefined}
                >
                  {btn.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="border rounded-xl p-12 text-center flex flex-col items-center gap-3 h3-card">
          <p className="text-sm font-medium" style={{ color: "var(--h3-text)" }}>
            {history.length === 0
              ? "Sua galeria ainda está vazia"
              : "Nenhum item corresponde ao filtro atual"}
          </p>
          <p className="text-xs max-w-md" style={{ color: "var(--h3-text-muted)" }}>
            {history.length === 0
              ? "Gere seu primeiro vídeo ou imagem no Estúdio para começar a montar seu histórico."
              : "Limpe a busca ou troque o modo selecionado para ver outros arquivos."}
          </p>
          {history.length === 0 ? (
            <button
              type="button"
              onClick={onGoToStudio}
              className="mt-2 px-4 py-2 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer"
            >
              Ir para o Estúdio
            </button>
          ) : (
            <button
              type="button"
              onClick={() => {
                setQuery("");
                setFilter("all");
              }}
              className="mt-2 px-4 py-2 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer"
              style={{ color: "var(--h3-text)" }}
            >
              Limpar filtros
            </button>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {filtered.map((entry) => (
            <article
              key={entry.id}
              className="border rounded-xl overflow-hidden flex flex-col h3-card"
            >
              <button
                type="button"
                onClick={() => onOpenInStudio(entry)}
                className="aspect-video bg-neutral-950 overflow-hidden cursor-pointer block w-full text-left"
              >
                {entry.kind === "video" ? (
                  <video
                    src={`${outputUrl(entry)}#t=0.1`}
                    muted
                    preload="metadata"
                    className="w-full h-full object-cover hover:scale-[1.02] transition-transform duration-200"
                  />
                ) : (
                  <img
                    src={outputUrl(entry)}
                    alt={entry.params.prompt}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover hover:scale-[1.02] transition-transform duration-200"
                  />
                )}
              </button>

              <div className="p-4 flex flex-col gap-3 flex-1 justify-between">
                <div>
                  <p
                    className="text-xs font-mono tabular-nums mb-1.5 truncate"
                    style={{ color: "var(--h3-text-muted)" }}
                  >
                    {MODE_LABELS[entry.params.mode]} · {formatTimestamp(entry.created)}
                    {entry.params.width && entry.params.height
                      ? ` · ${entry.params.width}×${entry.params.height}`
                      : ""}
                  </p>
                  <p
                    className="text-sm line-clamp-2 leading-snug"
                    style={{ color: "var(--h3-text)" }}
                  >
                    {entry.params.prompt}
                  </p>
                  {entry.params.model && (
                    <p
                      className="text-[11px] font-mono truncate mt-1.5"
                      style={{ color: "var(--h3-text-muted)" }}
                    >
                      {entry.params.model}
                    </p>
                  )}
                </div>

                <div
                  className="flex flex-col gap-2.5 pt-2.5 border-t"
                  style={{ borderColor: "var(--h3-border)" }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onReuseParams(entry.params)}
                      className="inline-flex items-center gap-1 text-xs font-semibold hover:underline underline-offset-4 cursor-pointer"
                      style={{ color: "var(--h3-accent)" }}
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Reusar config</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => onOpenInStudio(entry)}
                      className="text-xs font-medium hover:underline underline-offset-4 cursor-pointer"
                      style={{ color: "var(--h3-text)" }}
                    >
                      Abrir no palco
                    </button>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => downloadPresetTxt(presetFromJobParams(entry.params), entry.id)}
                      className="inline-flex items-center gap-1 text-[11px] hover:underline cursor-pointer"
                      style={{ color: "var(--h3-text-muted)" }}
                    >
                      <FileDown className="w-3.5 h-3.5" />
                      <span>Exportar .txt</span>
                    </button>

                    <div className="flex items-center gap-1.5">
                      <a
                        href={outputUrl(entry, true)}
                        download={entry.file}
                        aria-label="Baixar arquivo"
                        className="p-1.5 rounded-md hover:opacity-80"
                        style={{ color: "var(--h3-text-muted)" }}
                      >
                        <Download className="w-4 h-4" />
                      </a>

                      {confirmId === entry.id ? (
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void handleDelete(entry.id)}
                            className="px-2 py-1 text-[11px] font-medium rounded bg-red-600 text-white cursor-pointer"
                          >
                            Confirmar
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmId(null)}
                            className="px-1.5 py-1 text-[11px] cursor-pointer"
                            style={{ color: "var(--h3-text-muted)" }}
                          >
                            Não
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          aria-label="Apagar arquivo"
                          onClick={() => setConfirmId(entry.id)}
                          className="p-1.5 hover:text-red-500 rounded-md cursor-pointer"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
