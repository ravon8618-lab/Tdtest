import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  FileDown,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import type { HistoryEntry, JobParams, JobStatus } from "../types";
import { formatDuration, formatTimestamp, MODE_LABELS } from "../utils/h3Math";
import { downloadPresetTxt, presetFromJobParams } from "../utils/presetTxt";

interface QueueViewProps {
  jobs: JobStatus[];
  history: HistoryEntry[];
  onRefresh: () => Promise<void>;
  onCancelOrDismissJob: (jobId: string) => Promise<void>;
  onReuseParams: (params: JobParams) => void;
  onOpenInStudio: (entry: HistoryEntry) => void;
  onGoToStudio: () => void;
}

function summarizeLoras(params: JobParams): string {
  const list = params.loras?.length
    ? params.loras
    : params.lora
      ? [{ source: params.lora, scale: params.lora_scale ?? 1 }]
      : [];
  if (!list.length) return "Sem LoRA";
  return list
    .map((l) => `${l.source.split("/").pop()?.replace(/\.safetensors$/i, "") || l.source} (${l.scale})`)
    .join(", ");
}

export function QueueView({
  jobs,
  history,
  onRefresh,
  onCancelOrDismissJob,
  onReuseParams,
  onOpenInStudio,
  onGoToStudio,
}: QueueViewProps) {
  const [nowSeconds, setNowSeconds] = useState(() => Date.now() / 1000);
  const [busyJobId, setBusyJobId] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const runningJobs = jobs.filter((j) => j.status === "running");
  const queuedJobs = jobs.filter((j) => j.status === "queued");
  const finishedJobs = jobs.filter(
    (j) => j.status === "done" || j.status === "error" || j.status === "cancelled"
  );

  useEffect(() => {
    if (runningJobs.length === 0) return;
    setNowSeconds(Date.now() / 1000);
    const id = window.setInterval(() => setNowSeconds(Date.now() / 1000), 500);
    return () => window.clearInterval(id);
  }, [runningJobs.length]);

  const handleAction = async (jobId: string) => {
    setBusyJobId(jobId);
    try {
      await onCancelOrDismissJob(jobId);
    } finally {
      setBusyJobId(null);
    }
  };

  const handleManualRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  const resolveHistoryEntry = (job: JobStatus): HistoryEntry | null => {
    const found = history.find((item) => item.id === job.id);
    if (found) return found;
    if (job.status === "done" && job.result) {
      return {
        id: job.id,
        created: job.created,
        took: job.started && job.finished ? Number((job.finished - job.started).toFixed(1)) : undefined,
        file: job.result.file,
        kind: job.result.kind,
        params: job.params,
      };
    }
    return null;
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1
            className="font-display text-xl font-semibold text-balance"
            style={{ color: "var(--h3-text)" }}
          >
            Fila de gerações em tempo real
          </h1>
          <p
            className="text-sm mt-0.5 font-mono tabular-nums"
            style={{ color: "var(--h3-text-muted)" }}
          >
            {runningJobs.length} em execução · {queuedJobs.length} aguardando · {finishedJobs.length} recentes
          </p>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            disabled={refreshing}
            onClick={() => void handleManualRefresh()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium border h3-card hover:opacity-90 cursor-pointer whitespace-nowrap disabled:opacity-60"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`} />
            <span>Atualizar fila</span>
          </button>

          <button
            type="button"
            onClick={onGoToStudio}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5" />
            <span>Nova geração</span>
          </button>
        </div>
      </div>

      {jobs.length === 0 ? (
        <div className="border rounded-xl p-12 text-center flex flex-col items-center gap-3 h3-card">
          <Layers className="w-6 h-6" style={{ color: "var(--h3-text-muted)" }} />
          <p className="text-sm font-medium" style={{ color: "var(--h3-text)" }}>
            Nenhuma geração na fila no momento
          </p>
          <p className="text-xs max-w-md leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
            Você pode enfileirar vários vídeos em sequência no Estúdio. Mesmo se sair e voltar depois, o progresso passo a passo será retomado aqui automaticamente.
          </p>
          <button
            type="button"
            onClick={onGoToStudio}
            className="mt-2 px-4 py-2 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer"
          >
            Ir para o Estúdio
          </button>
        </div>
      ) : (
        <div className="flex flex-col gap-6">
          {/* Running Jobs */}
          {runningJobs.length > 0 && (
            <section className="flex flex-col gap-3">
              <h2
                className="text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--h3-text-muted)" }}
              >
                Em processamento agora
              </h2>
              <div className="flex flex-col gap-3">
                {runningJobs.map((job) => {
                  const pct = Math.max(0, Math.min(100, Math.round((job.progress || 0) * 100)));
                  const elapsed = job.started ? Math.max(0, nowSeconds - job.started) : 0;
                  return (
                    <article
                      key={job.id}
                      className="rounded-xl border p-5 flex flex-col gap-4 h3-card"
                      style={{ borderColor: "var(--h3-accent)" }}
                    >
                      <div className="flex flex-col md:flex-row md:items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div
                            className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums mb-1.5"
                            style={{ color: "var(--h3-text-muted)" }}
                          >
                            <span className="font-semibold" style={{ color: "var(--h3-accent)" }}>
                              Executando
                            </span>
                            <span aria-hidden="true">·</span>
                            <span>{MODE_LABELS[job.params.mode] || job.params.mode}</span>
                            {job.params.model && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span className="truncate max-w-[260px]">{job.params.model}</span>
                              </>
                            )}
                            {job.params.width && job.params.height && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span>{job.params.width}×{job.params.height}</span>
                              </>
                            )}
                            {job.params.steps && (
                              <>
                                <span aria-hidden="true">·</span>
                                <span>{job.params.steps} steps</span>
                              </>
                            )}
                          </div>
                          <p className="text-sm leading-snug line-clamp-2" style={{ color: "var(--h3-text)" }}>
                            {job.params.prompt}
                          </p>
                          <p className="text-xs mt-1.5 truncate" style={{ color: "var(--h3-text-muted)" }}>
                            LoRAs: {summarizeLoras(job.params)}
                          </p>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            type="button"
                            onClick={() => onReuseParams(job.params)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                            style={{ color: "var(--h3-text)" }}
                          >
                            <RotateCcw className="w-3.5 h-3.5" />
                            <span>Reusar config</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => downloadPresetTxt(presetFromJobParams(job.params), job.id)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                            style={{ color: "var(--h3-text)" }}
                          >
                            <FileDown className="w-3.5 h-3.5" />
                            <span>.txt</span>
                          </button>
                        </div>
                      </div>

                      <div className="flex flex-col gap-2">
                        <div className="flex items-center justify-between gap-3 text-xs">
                          <span className="font-medium truncate" style={{ color: "var(--h3-text)" }}>
                            {job.message || "Processando etapas…"}
                          </span>
                          <span
                            className="font-mono tabular-nums shrink-0"
                            style={{ color: "var(--h3-text-muted)" }}
                          >
                            {pct}% · decorrido {formatDuration(elapsed)}
                          </span>
                        </div>
                        <div className="w-full h-2.5 rounded-full overflow-hidden h3-progress-track">
                          {job.progress < 0.05 ? (
                            <div className="h-full w-1/3 rounded-full h3-progress-fill animate-h3-indeterminate" />
                          ) : (
                            <div
                              className="h-full rounded-full h3-progress-fill transition-all duration-300"
                              style={{ width: `${pct}%` }}
                            />
                          )}
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            </section>
          )}

          {/* Queued Jobs */}
          {queuedJobs.length > 0 && (
            <section className="flex flex-col gap-3">
              <h2
                className="text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--h3-text-muted)" }}
              >
                Aguardando na fila ({queuedJobs.length})
              </h2>
              <div className="flex flex-col gap-2.5">
                {queuedJobs.map((job, idx) => (
                  <article
                    key={job.id}
                    className="rounded-xl border p-4 flex flex-col md:flex-row md:items-center justify-between gap-4 h3-card"
                  >
                    <div className="min-w-0 flex-1">
                      <div
                        className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums mb-1"
                        style={{ color: "var(--h3-text-muted)" }}
                      >
                        <span className="inline-flex items-center gap-1 font-semibold" style={{ color: "var(--h3-text)" }}>
                          <Clock className="w-3.5 h-3.5" />
                          Posição #{job.queue_position ?? idx + 1}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>{MODE_LABELS[job.params.mode] || job.params.mode}</span>
                        {job.params.model && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="truncate max-w-[240px]">{job.params.model}</span>
                          </>
                        )}
                        {job.params.width && job.params.height && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{job.params.width}×{job.params.height}</span>
                          </>
                        )}
                        {job.params.seconds && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{job.params.seconds}s</span>
                          </>
                        )}
                      </div>
                      <p className="text-sm line-clamp-1" style={{ color: "var(--h3-text)" }}>
                        {job.params.prompt}
                      </p>
                      <p className="text-xs mt-1 truncate" style={{ color: "var(--h3-text-muted)" }}>
                        LoRAs: {summarizeLoras(job.params)}
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => onReuseParams(job.params)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                        style={{ color: "var(--h3-text)" }}
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>Reusar config</span>
                      </button>
                      <button
                        type="button"
                        disabled={busyJobId === job.id}
                        onClick={() => void handleAction(job.id)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-red-500/40 text-red-500 hover:bg-red-500/10 cursor-pointer whitespace-nowrap disabled:opacity-50"
                      >
                        <X className="w-3.5 h-3.5" />
                        <span>Cancelar</span>
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* Finished / Error / Cancelled */}
          {finishedJobs.length > 0 && (
            <section className="flex flex-col gap-3">
              <h2
                className="text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--h3-text-muted)" }}
              >
                Histórico desta sessão ({finishedJobs.length})
              </h2>
              <div className="flex flex-col gap-2.5">
                {finishedJobs.map((job) => {
                  const entry = resolveHistoryEntry(job);
                  const isDone = job.status === "done";
                  const isError = job.status === "error";
                  return (
                    <article
                      key={job.id}
                      className="rounded-xl border p-4 flex flex-col md:flex-row md:items-center justify-between gap-4 h3-card"
                    >
                      <div className="min-w-0 flex-1">
                        <div
                          className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums mb-1"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          {isDone ? (
                            <span className="inline-flex items-center gap-1 font-semibold text-emerald-500">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              Concluído
                            </span>
                          ) : isError ? (
                            <span className="inline-flex items-center gap-1 font-semibold text-red-500">
                              <AlertCircle className="w-3.5 h-3.5" />
                              Falhou
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 font-semibold">
                              <X className="w-3.5 h-3.5" />
                              Cancelado
                            </span>
                          )}
                          <span aria-hidden="true">·</span>
                          <span>{MODE_LABELS[job.params.mode] || job.params.mode}</span>
                          <span aria-hidden="true">·</span>
                          <span>{formatTimestamp(job.finished ?? job.created)}</span>
                          {job.started && job.finished && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span>{formatDuration(job.finished - job.started)}</span>
                            </>
                          )}
                        </div>
                        <p className="text-sm line-clamp-1" style={{ color: "var(--h3-text)" }}>
                          {job.params.prompt}
                        </p>
                        {isError && job.error && (
                          <p className="text-xs text-red-400 mt-1 line-clamp-2">{job.error}</p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2 shrink-0">
                        {entry && (
                          <button
                            type="button"
                            onClick={() => onOpenInStudio(entry)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold h3-accent-btn cursor-pointer whitespace-nowrap"
                          >
                            <span>Abrir no palco</span>
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => onReuseParams(job.params)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                          style={{ color: "var(--h3-text)" }}
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                          <span>Reusar config</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => downloadPresetTxt(presetFromJobParams(job.params), job.id)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border h3-surface-alt cursor-pointer whitespace-nowrap"
                          style={{ color: "var(--h3-text)" }}
                        >
                          <FileDown className="w-3.5 h-3.5" />
                          <span>.txt</span>
                        </button>
                        <button
                          type="button"
                          aria-label="Remover item da fila"
                          disabled={busyJobId === job.id}
                          onClick={() => void handleAction(job.id)}
                          className="p-1.5 rounded-lg hover:text-red-500 cursor-pointer disabled:opacity-40"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
