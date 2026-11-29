import { useMemo, useState } from "react";
import { Download, Search, Trash2 } from "lucide-react";
import type { GenerationMode, HistoryEntry } from "../types";
import { engineFetch, outputUrl } from "../utils/engineClient";
import { formatTimestamp, MODE_LABELS } from "../utils/h3Math";

interface GalleryViewProps {
  history: HistoryEntry[];
  onOpenInStudio: (entry: HistoryEntry) => void;
  onHistoryChanged: () => Promise<void>;
  onGoToStudio: () => void;
}

type FilterOption = "all" | GenerationMode;

export function GalleryView({
  history,
  onOpenInStudio,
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
          <h1 className="font-display text-xl font-semibold text-neutral-900 dark:text-[#F1F3F6] text-balance">
            Galeria de criações
          </h1>
          <p className="text-sm text-neutral-500 dark:text-[#8E96A4] mt-0.5 tabular-nums">
            {history.length} {history.length === 1 ? "arquivo salvo" : "arquivos salvos"}
          </p>
        </div>

        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-neutral-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Buscar no prompt…"
              className="pl-9 pr-3 py-2 text-sm rounded-lg bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] text-neutral-900 dark:text-[#E8EBEF] w-full sm:w-64 focus:outline-2 focus:outline-[#5B7CFA]"
            />
          </div>

          <div className="flex items-center gap-1 p-1 bg-neutral-100 dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-lg overflow-x-auto">
            {filterButtons.map((btn) => {
              const active = filter === btn.id;
              return (
                <button
                  key={btn.id}
                  type="button"
                  onClick={() => setFilter(btn.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                    active
                      ? "bg-[#5B7CFA] text-white"
                      : "text-neutral-600 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-white"
                  }`}
                >
                  {btn.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl p-12 text-center flex flex-col items-center gap-3">
          <p className="text-sm font-medium text-neutral-800 dark:text-[#E8EBEF]">
            {history.length === 0
              ? "Sua galeria ainda está vazia"
              : "Nenhum item corresponde ao filtro atual"}
          </p>
          <p className="text-xs text-neutral-500 dark:text-[#8E96A4] max-w-md">
            {history.length === 0
              ? "Gere seu primeiro vídeo ou imagem no Estúdio para começar a montar seu histórico."
              : "Limpe a busca ou troque o modo selecionado para ver outros arquivos."}
          </p>
          {history.length === 0 ? (
            <button
              type="button"
              onClick={onGoToStudio}
              className="mt-2 px-4 py-2 rounded-lg text-xs font-semibold bg-[#5B7CFA] text-white hover:bg-[#4A6BE8] cursor-pointer"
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
              className="mt-2 px-4 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-[#262B37] text-neutral-700 dark:text-[#DDE1E8] cursor-pointer"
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
              className="bg-white dark:bg-[#161920] border border-neutral-200 dark:border-[#232732] rounded-xl overflow-hidden flex flex-col"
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
                  <p className="text-xs text-neutral-500 dark:text-[#8E96A4] font-mono tabular-nums mb-1.5">
                    {MODE_LABELS[entry.params.mode]} · {formatTimestamp(entry.created)}
                    {entry.params.width && entry.params.height
                      ? ` · ${entry.params.width}×${entry.params.height}`
                      : ""}
                  </p>
                  <p className="text-sm text-neutral-800 dark:text-[#E8EBEF] line-clamp-2 leading-snug">
                    {entry.params.prompt}
                  </p>
                </div>

                <div className="flex items-center justify-between gap-2 pt-2 border-t border-neutral-100 dark:border-[#20242E]">
                  <button
                    type="button"
                    onClick={() => onOpenInStudio(entry)}
                    className="text-xs font-medium text-[#5B7CFA] hover:underline underline-offset-4 cursor-pointer"
                  >
                    Abrir no palco
                  </button>

                  <div className="flex items-center gap-2">
                    <a
                      href={outputUrl(entry, true)}
                      download={entry.file}
                      aria-label="Baixar arquivo"
                      className="p-1.5 text-neutral-500 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-white rounded-md"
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
                          className="px-1.5 py-1 text-[11px] text-neutral-500 cursor-pointer"
                        >
                          Não
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        aria-label="Apagar arquivo"
                        onClick={() => setConfirmId(entry.id)}
                        className="p-1.5 text-neutral-500 hover:text-red-500 dark:text-[#949BA8] dark:hover:text-red-400 rounded-md cursor-pointer"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    )}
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
