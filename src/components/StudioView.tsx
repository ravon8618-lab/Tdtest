import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  Copy,
  Dices,
  Download,
  FileDown,
  FileUp,
  Film,
  Image as ImageIcon,
  Layers,
  Moon,
  Music,
  Palette,
  RotateCcw,
  Sun,
  Trash2,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import type {
  EngineStatus,
  GenerationMode,
  HistoryEntry,
  JobParams,
  JobStatus,
  LoraOption,
  PresetConfig,
  ResolutionPresetKey,
  UploadedFile,
} from "../types";
import { engineFetch, outputUrl } from "../utils/engineClient";
import {
  buildOfficialH3Prompt,
  formatDuration,
  formatTimestamp,
  H3_CAMERA_MOVEMENTS,
  H3_SPEECH_LANGUAGES,
  inspectH3Prompt,
  MODE_LABELS,
  PROMPT_STARTERS,
  RESOLUTION_PRESETS,
  snap32,
  snapFrames,
} from "../utils/h3Math";
import { downloadPresetTxt, parsePresetTxt, presetFromJobParams } from "../utils/presetTxt";

interface StudioViewProps {
  status: EngineStatus;
  history: HistoryEntry[];
  jobs: JobStatus[];
  selectedEntry: HistoryEntry | null;
  onSelectEntry: (entry: HistoryEntry | null) => void;
  onHistoryChanged: () => Promise<void>;
  onJobsSubmitted: () => Promise<void>;
  onOpenQueue: () => void;
  onOpenGallery: () => void;
  onOpenAppearance: () => void;
  onOpenMotor: () => void;
  onRefreshCatalog: () => Promise<void>;
  pendingPreset: { config: Partial<PresetConfig>; nonce: number } | null;
  serverDraft: PresetConfig | null;
  onDraftChange: (draft: PresetConfig) => void;
  isDark: boolean;
  onQuickToggleDark: () => void;
}

const DRAFT_STORAGE_KEY = "h3_studio_draft_v2";
const LEGACY_DRAFT_KEY = "h3_studio_draft_v1";
const advancedInput = "w-full min-w-0 rounded-lg border px-2.5 py-2 text-sm disabled:opacity-65 h3-input";
const fieldLabel = "block text-xs mb-1.5";

function readInitialDraft(): Partial<PresetConfig> {
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY) || localStorage.getItem(LEGACY_DRAFT_KEY);
    const parsed = JSON.parse(raw || "null") as Partial<PresetConfig> | null;
    if (parsed && typeof parsed === "object") return parsed;
  } catch {
    // Ignore storage failures
  }
  return {};
}

function readFileAsDataUrl(file: File): Promise<UploadedFile> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      resolve({
        name: file.name,
        type: file.type || "",
        data: String(reader.result || ""),
        url: URL.createObjectURL(file),
      });
    };
    reader.onerror = () => reject(new Error("Não foi possível ler o arquivo."));
    reader.readAsDataURL(file);
  });
}

export function StudioView({
  status,
  history,
  jobs,
  selectedEntry,
  onSelectEntry,
  onHistoryChanged,
  onJobsSubmitted,
  onOpenQueue,
  onOpenGallery,
  onOpenAppearance,
  onOpenMotor,
  onRefreshCatalog,
  pendingPreset,
  serverDraft,
  onDraftChange,
  isDark,
  onQuickToggleDark,
}: StudioViewProps) {
  const initialDraftRef = useRef<Partial<PresetConfig> | null>(null);
  if (initialDraftRef.current === null) {
    initialDraftRef.current = readInitialDraft();
  }
  const initDraft = initialDraftRef.current;

  const [mode, setMode] = useState<GenerationMode>(initDraft.mode ?? "t2va");
  const [prompt, setPrompt] = useState(typeof initDraft.prompt === "string" ? initDraft.prompt : "");
  const [seconds, setSeconds] = useState(typeof initDraft.seconds === "number" ? initDraft.seconds : 5);
  const [resPreset, setResPreset] = useState<ResolutionPresetKey>(initDraft.resPreset ?? "draft");
  const [customWidth, setCustomWidth] = useState(typeof initDraft.customWidth === "string" ? initDraft.customWidth : "768");
  const [customHeight, setCustomHeight] = useState(typeof initDraft.customHeight === "string" ? initDraft.customHeight : "512");
  const [seed, setSeed] = useState(typeof initDraft.seed === "string" ? initDraft.seed : "-1");
  const [steps, setSteps] = useState(typeof initDraft.steps === "string" ? initDraft.steps : "");
  const [guidance, setGuidance] = useState(typeof initDraft.guidance === "string" ? initDraft.guidance : "");
  const [loras, setLoras] = useState<LoraOption[]>(Array.isArray(initDraft.loras) ? initDraft.loras : []);
  const [model, setModel] = useState(typeof initDraft.model === "string" ? initDraft.model : "");
  const [sampler, setSampler] = useState(typeof initDraft.sampler === "string" ? initDraft.sampler : "");
  const [samples, setSamples] = useState(typeof initDraft.samples === "number" ? initDraft.samples : 1);
  const [videoShift, setVideoShift] = useState(typeof initDraft.videoShift === "string" ? initDraft.videoShift : "");
  const [audioShift, setAudioShift] = useState(typeof initDraft.audioShift === "string" ? initDraft.audioShift : "");
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [firstFrame, setFirstFrame] = useState<UploadedFile | null>(null);
  const [lastFrame, setLastFrame] = useState<UploadedFile | null>(null);
  const [useEndFrame, setUseEndFrame] = useState(Boolean(initDraft.useEndFrame));
  const [refs, setRefs] = useState<UploadedFile[]>([]);

  const [submitting, setSubmitting] = useState(false);
  const [stageError, setStageError] = useState<string | null>(null);
  const [presetNotice, setPresetNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const [showH3Builder, setShowH3Builder] = useState(false);
  const [h3Style, setH3Style] = useState("Realistic live-action shot");
  const [h3Camera, setH3Camera] = useState<string>(H3_CAMERA_MOVEMENTS[0]);
  const [h3Action, setH3Action] = useState("");
  const [h3SpeechLang, setH3SpeechLang] = useState("Portuguese");
  const [h3VoiceDesc, setH3VoiceDesc] = useState("A young Brazilian woman with a warm, clear, expressive voice");
  const [h3SpeechLines, setH3SpeechLines] = useState("");
  const [h3Soundscape, setH3Soundscape] = useState("");
  const [h3Music, setH3Music] = useState("N/A");

  const [dragTarget, setDragTarget] = useState<string | null>(null);
  const firstInputRef = useRef<HTMLInputElement>(null);
  const lastInputRef = useRef<HTMLInputElement>(null);
  const refsInputRef = useRef<HTMLInputElement>(null);
  const txtImportRef = useRef<HTMLInputElement>(null);
  const lastAppliedNonceRef = useRef<number>(0);

  const catalog = status.catalog;
  const h3Video = status.engine === "h3" && mode !== "image";
  const compatibleModels = catalog?.models.filter((item) => item.modes.includes(mode)) ?? [];
  const selectedModel = compatibleModels.find((item) => item.id === model)
    ?? compatibleModels.find((item) => item.id === catalog?.defaultModel) ?? compatibleModels[0];
  const isStartFrameOnlyModel = Boolean(
    selectedModel?.id &&
    /(?:^|[_-])i2va?(?:[_-]|$)|start.?frame/i.test(selectedModel.id) &&
    !/fl2v/i.test(selectedModel.id)
  );
  const effectiveLastFrame = !isStartFrameOnlyModel && useEndFrame ? lastFrame : null;
  const promptIssues = inspectH3Prompt(prompt, mode, seconds, Boolean(firstFrame), Boolean(effectiveLastFrame));
  const modelIsTurbo = Boolean(selectedModel?.id && /(?:turbo|fused|dmad|pdmd)/i.test(selectedModel.id));
  const conflictingTurboLoras = h3Video
    ? loras.filter((item) => item.scale !== 0 && /(?:turbo|lightx2v|dmad|pdmd)/i.test(item.source))
    : [];
  const hasTurboConflict = modelIsTurbo && conflictingTurboLoras.length > 0;

  const runningJob = jobs.find((j) => j.status === "running") ?? null;
  const queuedJobs = jobs.filter((j) => j.status === "queued");
  const activeStageJob = runningJob ?? queuedJobs[0] ?? null;
  const activeCount = (runningJob ? 1 : 0) + queuedJobs.length;

  const currentPresetConfig = (): PresetConfig => ({
    mode,
    prompt,
    seconds,
    resPreset,
    customWidth,
    customHeight,
    seed,
    steps,
    guidance,
    model: model || selectedModel?.id || "",
    sampler: sampler || catalog?.samplers[0] || "",
    samples,
    videoShift,
    audioShift,
    useEndFrame,
    loras,
  });

  const applyPresetConfig = (cfg: Partial<PresetConfig>, noticeText?: string) => {
    const nextMode = cfg.mode ?? mode;
    if (cfg.mode) setMode(cfg.mode);
    if (typeof cfg.prompt === "string") setPrompt(cfg.prompt);
    if (typeof cfg.seconds === "number") setSeconds(cfg.seconds);
    if (typeof cfg.customWidth === "string") setCustomWidth(cfg.customWidth);
    if (typeof cfg.customHeight === "string") setCustomHeight(cfg.customHeight);
    if (cfg.resPreset) {
      setResPreset(cfg.resPreset);
    } else if (cfg.mode === "image" && (resPreset === "draft" || resPreset === "auto")) {
      setResPreset("sq");
    } else if ((nextMode === "t2va" || nextMode === "image") && resPreset === "auto") {
      setResPreset("draft");
    }
    if (typeof cfg.seed === "string") setSeed(cfg.seed);
    if (typeof cfg.steps === "string") setSteps(cfg.steps);
    if (typeof cfg.guidance === "string") setGuidance(cfg.guidance);
    if (typeof cfg.model === "string") setModel(cfg.model);
    if (typeof cfg.sampler === "string") setSampler(cfg.sampler);
    if (typeof cfg.samples === "number") setSamples(cfg.samples);
    if (typeof cfg.videoShift === "string") setVideoShift(cfg.videoShift);
    if (typeof cfg.audioShift === "string") setAudioShift(cfg.audioShift);
    if (typeof cfg.useEndFrame === "boolean") setUseEndFrame(cfg.useEndFrame);
    if (Array.isArray(cfg.loras)) setLoras(cfg.loras);

    if (
      cfg.model ||
      (cfg.loras && cfg.loras.length > 0) ||
      cfg.sampler ||
      cfg.steps ||
      cfg.videoShift ||
      cfg.audioShift
    ) {
      setShowAdvanced(true);
    }
    if (noticeText) {
      setPresetNotice({ kind: "ok", text: noticeText });
    }
  };

  const didMountPersistRef = useRef(false);
  const lastHydratedSigRef = useRef<string | null>(null);

  const draftSignature = (d: Partial<PresetConfig>) =>
    JSON.stringify({
      mode: d.mode ?? "t2va",
      prompt: d.prompt ?? "",
      seconds: d.seconds ?? 5,
      resPreset: d.resPreset ?? "draft",
      customWidth: d.customWidth ?? "768",
      customHeight: d.customHeight ?? "512",
      seed: d.seed ?? "-1",
      steps: d.steps ?? "",
      guidance: d.guidance ?? "",
      model: d.model ?? "",
      sampler: d.sampler ?? "",
      samples: d.samples ?? 1,
      videoShift: d.videoShift ?? "",
      audioShift: d.audioShift ?? "",
      useEndFrame: Boolean(d.useEndFrame),
      loras: d.loras ?? [],
    });

  // Hydrate Studio settings from server preferences (used on incognito / fresh origins)
  useEffect(() => {
    if (!serverDraft) return;
    lastHydratedSigRef.current = draftSignature(serverDraft);
    applyPresetConfig(serverDraft);
    try {
      localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(serverDraft));
    } catch {
      // Ignore storage failures
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [serverDraft]);

  // Persist full draft settings whenever the user changes something
  useEffect(() => {
    if (!didMountPersistRef.current) {
      didMountPersistRef.current = true;
      return;
    }
    const toStore: PresetConfig = {
      mode,
      prompt,
      seconds,
      resPreset,
      customWidth,
      customHeight,
      seed,
      steps,
      guidance,
      model,
      sampler,
      samples,
      videoShift,
      audioShift,
      useEndFrame,
      loras,
      updatedAt: Date.now(),
    };
    const sig = draftSignature(toStore);
    if (lastHydratedSigRef.current === sig) {
      lastHydratedSigRef.current = null;
      return;
    }
    lastHydratedSigRef.current = null;
    try {
      localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(toStore));
    } catch {
      // Ignore storage failures
    }
    onDraftChange(toStore);
  }, [
    mode,
    prompt,
    seconds,
    resPreset,
    customWidth,
    customHeight,
    seed,
    steps,
    guidance,
    model,
    sampler,
    samples,
    videoShift,
    audioShift,
    useEndFrame,
    loras,
    onDraftChange,
  ]);

  // Receive reuse requests from GalleryView or QueueView
  useEffect(() => {
    if (!pendingPreset || pendingPreset.nonce === lastAppliedNonceRef.current) return;
    lastAppliedNonceRef.current = pendingPreset.nonce;
    applyPresetConfig(
      pendingPreset.config,
      "Configurações aplicadas. Basta trocar as imagens ou o prompt e enviar."
    );
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingPreset]);

  // Auto-dismiss preset notice after a few seconds
  useEffect(() => {
    if (!presetNotice) return;
    const id = window.setTimeout(() => setPresetNotice(null), 4500);
    return () => window.clearTimeout(id);
  }, [presetNotice]);

  // Elapsed timer during running job
  useEffect(() => {
    if (!runningJob || !runningJob.started) {
      setElapsedSeconds(0);
      return;
    }
    const update = () => {
      const now = Date.now() / 1000;
      setElapsedSeconds(Math.max(0, now - (runningJob.started || now)));
    };
    update();
    const id = window.setInterval(update, 500);
    return () => window.clearInterval(id);
  }, [runningJob]);

  const handleModeChange = (nextMode: GenerationMode) => {
    setMode(nextMode);
    if (nextMode === "image" && (resPreset === "draft" || resPreset === "auto")) {
      setResPreset("sq");
    }
    if ((nextMode === "t2va" || nextMode === "image") && resPreset === "auto") {
      setResPreset("draft");
    }
  };

  const handleFrameDrop = async (slot: "first" | "last", fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    try {
      const uploaded = await readFileAsDataUrl(fileList[0]);
      if (slot === "first") setFirstFrame(uploaded);
      else setLastFrame(uploaded);
    } catch (err) {
      setStageError(err instanceof Error ? err.message : "Erro ao ler imagem.");
    }
  };

  const handleRefsDrop = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    try {
      const list: UploadedFile[] = [];
      for (const file of Array.from(fileList)) {
        list.push(await readFileAsDataUrl(file));
      }
      setRefs((prev) => [...prev, ...list]);
    } catch (err) {
      setStageError(err instanceof Error ? err.message : "Erro ao ler referências.");
    }
  };

  const moveRef = (index: number, direction: -1 | 1) => {
    setRefs((prev) => {
      const target = index + direction;
      if (target < 0 || target >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(index, 1);
      copy.splice(target, 0, item);
      return copy;
    });
  };

  const removeRef = (index: number) => {
    setRefs((prev) => prev.filter((_, idx) => idx !== index));
  };

  const handleImportTxt = async (file: File | undefined) => {
    if (!file) return;
    const fileName = file.name || "config.txt";
    try {
      const text = await file.text();
      const parsed = parsePresetTxt(text);
      applyPresetConfig(
        parsed,
        `Configuração "${fileName}" importada com sucesso.`
      );
    } catch (err) {
      setPresetNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Não foi possível importar o arquivo .txt.",
      });
    }
  };

  const handleExportTxt = () => {
    downloadPresetTxt(currentPresetConfig(), selectedModel?.id || mode);
    setPresetNotice({ kind: "ok", text: "Arquivo .txt exportado com todas as configurações." });
  };

  const handleReuseJobParams = (params: JobParams) => {
    applyPresetConfig(
      presetFromJobParams(params),
      "Configurações deste vídeo aplicadas ao Estúdio."
    );
  };

  const handleGenerate = async () => {
    if (h3Video && catalog?.models.length && !selectedModel) {
      setStageError("Nenhum checkpoint local é compatível com este modo. Adicione o arquivo no notebook e atualize o catálogo.");
      return;
    }
    if (status.engine === "h3" && mode === "image" && catalog && !catalog.imageEnabled) {
      setStageError("Este notebook não tem um pipeline de imagem configurado. Escolha um modo de vídeo ou configure IMAGE_REPO.");
      return;
    }
    const trimmedPrompt = prompt.trim();
    if (!trimmedPrompt) {
      setStageError("Escreva uma descrição no campo de prompt antes de gerar.");
      return;
    }
    if (mode === "fl2va" && !firstFrame && !effectiveLastFrame) {
      setStageError(useEndFrame && !isStartFrameOnlyModel
        ? "Envie o primeiro quadro, o último quadro ou ambos para animar."
        : "Envie a imagem inicial (Start Frame) para animar.");
      return;
    }
    if (mode === "ref2va" && refs.length === 0) {
      setStageError("Adicione ao menos uma referência de imagem, vídeo ou áudio.");
      return;
    }

    const preset = RESOLUTION_PRESETS.find((r) => r.key === resPreset);
    let width = preset?.width ?? null;
    let height = preset?.height ?? null;
    if (resPreset === "custom") {
      const parsedW = Number(customWidth);
      const parsedH = Number(customHeight);
      width = Number.isFinite(parsedW) && parsedW >= 64 ? snap32(parsedW) : null;
      height = Number.isFinite(parsedH) && parsedH >= 64 ? snap32(parsedH) : null;
    }

    const body: Record<string, unknown> = {
      mode,
      prompt: trimmedPrompt,
      seconds: mode === "image" ? null : seconds,
      width,
      height,
      seed: seed.trim() === "" ? -1 : Number(seed),
      steps: steps.trim() === "" ? null : Number(steps),
      guidance: h3Video ? 1 : guidance.trim() === "" ? null : Number(guidance),
      ...(catalog ? { samples } : {}),
      ...(h3Video ? {
        model: selectedModel?.id ?? null,
        sampler: sampler || catalog?.samplers[0] || "euler",
        video_shift: videoShift.trim() ? Number(videoShift) : null,
        audio_shift: audioShift.trim() ? Number(audioShift) : null,
        loras: loras.filter((item) => item.source.trim()).map((item) => ({ ...item, source: item.source.trim() })),
      } : {}),
    };

    if (mode === "fl2va") {
      if (firstFrame) body.image = { name: firstFrame.name, data: firstFrame.data };
      if (effectiveLastFrame) body.last_image = { name: effectiveLastFrame.name, data: effectiveLastFrame.data };
    }
    if (mode === "ref2va") {
      body.refs = refs.map((r) => ({ name: r.name, type: r.type, data: r.data }));
    }

    setStageError(null);
    setConfirmDeleteId(null);
    setSubmitting(true);

    try {
      const res = await engineFetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = (await res.json()) as { id?: string; ids?: string[]; error?: string };
      if (!res.ok || !data.id) {
        throw new Error(data.error || `Erro HTTP ${res.status}`);
      }
      // Show live progress on stage if nothing is selected yet, and keep form unlocked for more queued jobs
      if (!selectedEntry) {
        onSelectEntry(null);
      }
      await onJobsSubmitted();
      setPresetNotice({
        kind: "ok",
        text: "Adicionado à fila! Você pode enviar outro vídeo ou acompanhar na aba Filas.",
      });
    } catch (err) {
      setStageError(err instanceof Error ? err.message : "Não foi possível iniciar a geração.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCopyPrompt = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedPrompt(true);
      window.setTimeout(() => setCopiedPrompt(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  const handleDeleteEntry = async (entryId: string) => {
    try {
      const res = await engineFetch(`/api/history/${entryId}`, { method: "DELETE" });
      if (!res.ok) throw new Error();
      setConfirmDeleteId(null);
      if (selectedEntry?.id === entryId) {
        onSelectEntry(null);
      }
      await onHistoryChanged();
    } catch {
      setStageError("Não foi possível remover o arquivo.");
    }
  };

  const snappedFrameCount = snapFrames(seconds);
  const availablePresets = RESOLUTION_PRESETS.filter((preset) => {
    if (preset.key === "auto") {
      return mode === "fl2va" || mode === "ref2va";
    }
    return true;
  });

  const resolvedPreviewDimensions = (() => {
    if (resPreset === "custom") {
      const w = Number(customWidth);
      const h = Number(customHeight);
      if (w >= 64 && h >= 64) {
        return `${snap32(w)}×${snap32(h)}`;
      }
      return "múltiplo de 32";
    }
    const found = RESOLUTION_PRESETS.find((p) => p.key === resPreset);
    if (found?.width && found?.height) {
      return `${found.width}×${found.height}`;
    }
    return "automática";
  })();

  const recentItems = history.slice(0, 8);

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-[410px_1fr] gap-6 items-start">
      {/* Left column: Calm, node-free generation controls */}
      <aside className="border rounded-xl p-5 flex flex-col gap-5 h3-card">
        <div
          className="flex items-center justify-between gap-2 pb-3 border-b"
          style={{ borderColor: "var(--h3-border)" }}
        >
          <div className="text-xs flex items-center gap-2 min-w-0" style={{ color: "var(--h3-text-muted)" }}>
            <span className="truncate">
              {status.bridgeMode === "direct"
                ? `Servidor Python: ${status.engine === "h3" ? "MiniMax-H3" : "Demo"}`
                : status.bridgeMode === "remote"
                  ? `Motor remoto: ${status.engine === "h3" ? "MiniMax-H3" : status.engine}`
                  : status.engine === "offline" ? "Motor desconectado" : "Motor local integrado (Demo)"}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={onOpenAppearance}
              aria-label="Personalizar cores e zoom"
              title="Personalizar cores e zoom"
              className="p-2 rounded-lg transition-colors cursor-pointer hover:opacity-80"
              style={{ color: "var(--h3-text-muted)" }}
            >
              <Palette className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={onQuickToggleDark}
              aria-label={isDark ? "Ativar tema claro" : "Ativar tema escuro"}
              title={isDark ? "Ativar tema claro" : "Ativar tema escuro"}
              className="p-2 rounded-lg transition-colors cursor-pointer hover:opacity-80"
              style={{ color: "var(--h3-text-muted)" }}
            >
              {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Preset Export / Import (.txt) */}
        <div className="flex flex-col gap-2">
          <input
            ref={txtImportRef}
            type="file"
            accept=".txt,text/plain"
            className="hidden"
            onChange={(e) => {
              const selectedFile = e.target.files?.[0];
              e.target.value = "";
              void handleImportTxt(selectedFile);
            }}
          />
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={handleExportTxt}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium h3-surface-alt cursor-pointer hover:opacity-90"
              style={{ color: "var(--h3-text)" }}
            >
              <FileDown className="w-3.5 h-3.5" />
              <span>Exportar .txt</span>
            </button>
            <button
              type="button"
              onClick={() => txtImportRef.current?.click()}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium h3-surface-alt cursor-pointer hover:opacity-90"
              style={{ color: "var(--h3-text)" }}
            >
              <FileUp className="w-3.5 h-3.5" />
              <span>Importar .txt</span>
            </button>
          </div>

          {presetNotice && (
            <p
              className={`text-xs rounded-lg border px-3 py-2 leading-snug ${
                presetNotice.kind === "ok"
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                  : "border-red-500/40 bg-red-500/10 text-red-400"
              }`}
            >
              {presetNotice.text}
            </p>
          )}
        </div>

        {/* Mode segmented control */}
        <div>
          <span className="block text-xs font-medium mb-2" style={{ color: "var(--h3-text-muted)" }}>
            Modo de criação
          </span>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-2 gap-1.5 p-1 border rounded-lg h3-surface-alt">
            {(Object.keys(MODE_LABELS) as GenerationMode[]).map((key) => {
              const active = mode === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => handleModeChange(key)}
                  className={`px-3 py-2 text-xs font-medium rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                    active ? "h3-accent-btn" : ""
                  }`}
                  style={!active ? { color: "var(--h3-text-muted)" } : undefined}
                >
                  {MODE_LABELS[key]}
                </button>
              );
            })}
          </div>
        </div>

        {/* Prompt */}
        <div>
          <div className="flex items-center justify-between gap-2 mb-2">
            <label
              htmlFor="h3-prompt"
              className="text-xs font-medium"
              style={{ color: "var(--h3-text-muted)" }}
            >
              Descrição da cena
            </label>
            <div className="flex items-center gap-3">
              {mode !== "image" && (
                <button
                  type="button"
                  onClick={() => setShowH3Builder((v) => !v)}
                  className="inline-flex items-center gap-1 text-xs font-medium hover:underline cursor-pointer"
                  style={{ color: "var(--h3-accent)" }}
                >
                  <Wand2 className="w-3 h-3" />
                  <span>{showH3Builder ? "Ocultar assistente H3" : "Assistente H3"}</span>
                </button>
              )}
              <span className="text-xs font-mono tabular-nums" style={{ color: "var(--h3-text-muted)" }}>
                {prompt.length} caracteres
              </span>
            </div>
          </div>

          {showH3Builder && mode !== "image" && (
            <div className="mb-3 rounded-lg border p-3 flex flex-col gap-2.5 h3-surface-alt">
              <p className="text-[11px] leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
                O MiniMax-H3 foi treinado com estrutura em inglês (<code className="text-[11px]">integrated_multimodal_description</code>) e falas dentro de <code className="text-[11px]">&lt;d&gt;[Portuguese] ...&lt;/d&gt;</code>.
              </p>
              <div className="grid grid-cols-2 gap-2">
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Estilo (em inglês)
                  <input
                    type="text"
                    value={h3Style}
                    onChange={(e) => setH3Style(e.target.value)}
                    placeholder="Realistic live-action shot"
                    className={`${advancedInput} mt-1 text-xs py-1.5`}
                  />
                </label>
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Câmera
                  <select
                    value={h3Camera}
                    onChange={(e) => setH3Camera(e.target.value)}
                    className={`${advancedInput} mt-1 text-xs py-1.5`}
                  >
                    {H3_CAMERA_MOVEMENTS.map((cam) => (
                      <option key={cam} value={cam}>{cam}</option>
                    ))}
                  </select>
                </label>
              </div>
              <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                Ação e ambiente da cena (descreva em inglês para máxima fidelidade)
                <textarea
                  value={h3Action}
                  onChange={(e) => setH3Action(e.target.value)}
                  rows={2}
                  placeholder={mode === "fl2va"
                    ? "Maintaining the exact lighting and faces from <Picture 1>, the woman smiles warmly and turns slightly toward the camera..."
                    : "A woman sits by a sunlit window holding a ceramic mug..."}
                  className={`${advancedInput} mt-1 text-xs py-1.5 resize-y`}
                />
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Idioma da fala
                  <select
                    value={h3SpeechLang}
                    onChange={(e) => setH3SpeechLang(e.target.value)}
                    className={`${advancedInput} mt-1 text-xs py-1.5`}
                  >
                    {H3_SPEECH_LANGUAGES.map((lang) => (
                      <option key={lang.value || "none"} value={lang.value}>{lang.label}</option>
                    ))}
                  </select>
                </label>
                {h3SpeechLang && (
                  <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                    Descrição da voz (em inglês)
                    <input
                      type="text"
                      value={h3VoiceDesc}
                      onChange={(e) => setH3VoiceDesc(e.target.value)}
                      placeholder="A young Brazilian woman with a warm voice"
                      className={`${advancedInput} mt-1 text-xs py-1.5`}
                    />
                  </label>
                )}
              </div>
              {h3SpeechLang && (
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Fala exata (~10 palavras por linha no idioma selecionado)
                  <textarea
                    value={h3SpeechLines}
                    onChange={(e) => setH3SpeechLines(e.target.value)}
                    rows={2}
                    placeholder="Eu te amo muito, meu amor, que dia lindo com você."
                    className={`${advancedInput} mt-1 text-xs py-1.5 resize-y`}
                  />
                </label>
              )}
              <div className="grid grid-cols-2 gap-2">
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Som ambiente (em inglês)
                  <input
                    type="text"
                    value={h3Soundscape}
                    onChange={(e) => setH3Soundscape(e.target.value)}
                    placeholder="Soft room tone, faint breeze"
                    className={`${advancedInput} mt-1 text-xs py-1.5`}
                  />
                </label>
                <label className="block text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                  Música de fundo (ou N/A)
                  <input
                    type="text"
                    value={h3Music}
                    onChange={(e) => setH3Music(e.target.value)}
                    placeholder="N/A"
                    className={`${advancedInput} mt-1 text-xs py-1.5`}
                  />
                </label>
              </div>
              <button
                type="button"
                onClick={() => {
                  const built = buildOfficialH3Prompt({
                    mode,
                    seconds,
                    hasFirstFrame: Boolean(firstFrame),
                    hasLastFrame: Boolean(effectiveLastFrame),
                    visualStyle: h3Style,
                    cameraMovement: h3Camera,
                    sceneAction: h3Action,
                    speechLanguage: h3SpeechLang,
                    voiceDescription: h3VoiceDesc,
                    speechLines: h3SpeechLines,
                    soundscape: h3Soundscape,
                    music: h3Music,
                  });
                  setPrompt(built);
                }}
                className="self-start px-3 py-1.5 rounded-md h3-accent-btn text-xs font-medium transition-colors cursor-pointer"
              >
                Aplicar formato H3 no prompt
              </button>
            </div>
          )}

          <textarea
            id="h3-prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={mode === "image"
              ? "Descreva a imagem, enquadramento, iluminação e lente…"
              : "Use o Assistente H3 acima ou escreva no schema oficial (integrated_multimodal_description / overall_soundscape / non_diegetic_music)…"}
            className="w-full min-h-[144px] resize-y rounded-lg border px-3.5 py-2.5 text-sm h3-input"
          />

          {promptIssues.length > 0 && (
            <div className="mt-2 flex flex-col gap-1.5">
              {promptIssues.map((issue) => (
                <div
                  key={issue.id}
                  className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-300 flex items-start justify-between gap-2"
                >
                  <div className="flex items-start gap-2 min-w-0">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
                    <span className="leading-relaxed">{issue.message}</span>
                  </div>
                  {issue.applyFix && issue.fixLabel && (
                    <button
                      type="button"
                      onClick={() => setPrompt((curr) => issue.applyFix!(curr))}
                      className="shrink-0 font-semibold text-amber-200 hover:underline cursor-pointer"
                    >
                      {issue.fixLabel}
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
            {PROMPT_STARTERS.map((starter) => (
              <button
                key={starter.label}
                type="button"
                onClick={() => {
                  handleModeChange(starter.mode);
                  setPrompt(starter.prompt);
                }}
                className="text-xs underline underline-offset-4 transition-colors cursor-pointer hover:opacity-80"
                style={{ color: "var(--h3-text-muted)", textDecorationColor: "var(--h3-border)" }}
              >
                {starter.label}
              </button>
            ))}
          </div>
        </div>

        {/* First / optional Last frame inputs for fl2va */}
        {mode === "fl2va" && (
          <div className="flex flex-col gap-2.5 pt-1">
            <div className={!isStartFrameOnlyModel && useEndFrame ? "grid grid-cols-2 gap-3" : ""}>
              <div>
                <span className="block text-xs font-medium mb-1.5" style={{ color: "var(--h3-text-muted)" }}>
                  Quadro inicial (Start Frame)
                </span>
                <input
                  ref={firstInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    void handleFrameDrop("first", e.target.files);
                    e.target.value = "";
                  }}
                />
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => firstInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") firstInputRef.current?.click();
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragTarget("first");
                  }}
                  onDragLeave={() => setDragTarget(null)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragTarget(null);
                    void handleFrameDrop("first", e.dataTransfer.files);
                  }}
                  className="relative h-28 rounded-lg border border-dashed flex flex-col items-center justify-center p-2 text-center cursor-pointer transition-colors h3-surface-alt"
                  style={dragTarget === "first" ? { borderColor: "var(--h3-accent)" } : undefined}
                >
                  {firstFrame ? (
                    <>
                      <img
                        src={firstFrame.url}
                        alt={firstFrame.name}
                        referrerPolicy="no-referrer"
                        className="max-h-full max-w-full rounded object-contain"
                      />
                      <button
                        type="button"
                        aria-label="Remover quadro inicial"
                        onClick={(e) => {
                          e.stopPropagation();
                          setFirstFrame(null);
                        }}
                        className="absolute top-1.5 right-1.5 w-6 h-6 rounded-full bg-neutral-900/80 text-white flex items-center justify-center hover:bg-neutral-900 cursor-pointer"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </>
                  ) : (
                    <div className="flex flex-col items-center gap-1.5 text-xs" style={{ color: "var(--h3-text-muted)" }}>
                      <Upload className="w-4 h-4" />
                      <span>Enviar imagem inicial</span>
                    </div>
                  )}
                </div>
              </div>

              {!isStartFrameOnlyModel && useEndFrame && (
                <div>
                  <span className="block text-xs font-medium mb-1.5" style={{ color: "var(--h3-text-muted)" }}>
                    Quadro final (End Frame)
                  </span>
                  <input
                    ref={lastInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      void handleFrameDrop("last", e.target.files);
                      e.target.value = "";
                    }}
                  />
                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => lastInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") lastInputRef.current?.click();
                    }}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragTarget("last");
                    }}
                    onDragLeave={() => setDragTarget(null)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragTarget(null);
                      void handleFrameDrop("last", e.dataTransfer.files);
                    }}
                    className="relative h-28 rounded-lg border border-dashed flex flex-col items-center justify-center p-2 text-center cursor-pointer transition-colors h3-surface-alt"
                    style={dragTarget === "last" ? { borderColor: "var(--h3-accent)" } : undefined}
                  >
                    {lastFrame ? (
                      <>
                        <img
                          src={lastFrame.url}
                          alt={lastFrame.name}
                          referrerPolicy="no-referrer"
                          className="max-h-full max-w-full rounded object-contain"
                        />
                        <button
                          type="button"
                          aria-label="Remover quadro final"
                          onClick={(e) => {
                            e.stopPropagation();
                            setLastFrame(null);
                          }}
                          className="absolute top-1.5 right-1.5 w-6 h-6 rounded-full bg-neutral-900/80 text-white flex items-center justify-center hover:bg-neutral-900 cursor-pointer"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </>
                    ) : (
                      <div className="flex flex-col items-center gap-1.5 text-xs" style={{ color: "var(--h3-text-muted)" }}>
                        <Upload className="w-4 h-4" />
                        <span>Enviar imagem final</span>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            {isStartFrameOnlyModel ? (
              <p className="text-[11px]" style={{ color: "var(--h3-text-muted)" }}>
                Modo apenas Start Frame ativo para este checkpoint (sem quadro final).
              </p>
            ) : (
              <label className="inline-flex items-center gap-2 text-xs cursor-pointer self-start" style={{ color: "var(--h3-text-muted)" }}>
                <input
                  type="checkbox"
                  checked={useEndFrame}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setUseEndFrame(checked);
                    if (!checked) setLastFrame(null);
                  }}
                  className="rounded cursor-pointer"
                  style={{ accentColor: "var(--h3-accent)" }}
                />
                <span>Adicionar quadro final (End Frame · opcional)</span>
              </label>
            )}
          </div>
        )}

        {/* Ordered references for ref2va */}
        {mode === "ref2va" && (
          <div className="pt-1">
            <span className="block text-xs font-medium mb-1.5" style={{ color: "var(--h3-text-muted)" }}>
              Referências (a ordem define a prioridade)
            </span>
            <input
              ref={refsInputRef}
              type="file"
              accept="image/*,video/*,audio/*"
              multiple
              className="hidden"
              onChange={(e) => {
                void handleRefsDrop(e.target.files);
                e.target.value = "";
              }}
            />
            <div
              role="button"
              tabIndex={0}
              onClick={() => refsInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") refsInputRef.current?.click();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragTarget("refs");
              }}
              onDragLeave={() => setDragTarget(null)}
              onDrop={(e) => {
                e.preventDefault();
                setDragTarget(null);
                void handleRefsDrop(e.dataTransfer.files);
              }}
              className="rounded-lg border border-dashed p-4 text-center cursor-pointer transition-colors h3-surface-alt"
              style={dragTarget === "refs" ? { borderColor: "var(--h3-accent)" } : undefined}
            >
              <div className="flex items-center justify-center gap-2 text-xs" style={{ color: "var(--h3-text-muted)" }}>
                <Upload className="w-4 h-4" />
                <span>Arraste ou clique: imagens, vídeo ou áudio</span>
              </div>
            </div>

            {refs.length > 0 && (
              <ul className="mt-2.5 flex flex-col gap-1.5">
                {refs.map((item, idx) => {
                  const isImage = item.type.startsWith("image");
                  const isVideo = item.type.startsWith("video");
                  return (
                    <li
                      key={`${item.name}-${idx}`}
                      className="flex items-center gap-2.5 px-2.5 py-2 rounded-lg border h3-surface-alt"
                    >
                      <span className="text-xs font-mono tabular-nums w-4" style={{ color: "var(--h3-text-muted)" }}>
                        {idx + 1}
                      </span>
                      {isImage ? (
                        <img
                          src={item.url}
                          alt={item.name}
                          referrerPolicy="no-referrer"
                          className="w-7 h-7 rounded object-cover shrink-0"
                        />
                      ) : isVideo ? (
                        <Film className="w-4 h-4 shrink-0" style={{ color: "var(--h3-text-muted)" }} />
                      ) : (
                        <Music className="w-4 h-4 shrink-0" style={{ color: "var(--h3-text-muted)" }} />
                      )}
                      <span className="text-xs truncate flex-1" style={{ color: "var(--h3-text)" }}>
                        {item.name}
                      </span>
                      <div className="flex items-center gap-0.5 shrink-0">
                        <button
                          type="button"
                          aria-label="Mover para cima"
                          disabled={idx === 0}
                          onClick={() => moveRef(idx, -1)}
                          className="p-1 disabled:opacity-30 cursor-pointer"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          <ArrowUp className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label="Mover para baixo"
                          disabled={idx === refs.length - 1}
                          onClick={() => moveRef(idx, 1)}
                          className="p-1 disabled:opacity-30 cursor-pointer"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          <ArrowDown className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label="Remover referência"
                          onClick={() => removeRef(idx)}
                          className="p-1 hover:text-red-500 cursor-pointer"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}

        {/* Video Duration (hidden for static image mode) */}
        {mode !== "image" && (
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <label
                htmlFor="h3-duration"
                className="font-medium"
                style={{ color: "var(--h3-text-muted)" }}
              >
                Duração do vídeo
              </label>
              <span className="font-mono tabular-nums" style={{ color: "var(--h3-text)" }}>
                {seconds}s · {snappedFrameCount} frames
              </span>
            </div>
            <input
              id="h3-duration"
              type="range"
              min={3}
              max={15}
              step={1}
              value={seconds}
              onChange={(e) => setSeconds(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: "var(--h3-accent)" }}
            />
          </div>
        )}

        {/* Resolution */}
        <div>
          <div className="flex items-center justify-between text-xs mb-2">
            <label
              htmlFor="h3-res"
              className="font-medium"
              style={{ color: "var(--h3-text-muted)" }}
            >
              Resolução
            </label>
            <span className="font-mono tabular-nums" style={{ color: "var(--h3-text-muted)" }}>
              {resolvedPreviewDimensions}
            </span>
          </div>
          <select
            id="h3-res"
            value={resPreset}
            onChange={(e) => setResPreset(e.target.value as ResolutionPresetKey)}
            className="w-full rounded-lg border px-3 py-2 text-sm h3-input"
          >
            {availablePresets.map((preset) => (
              <option key={preset.key} value={preset.key}>
                {preset.label}
              </option>
            ))}
          </select>

          {resPreset === "draft" && mode !== "image" && (
            <p className="mt-1.5 text-[11px] leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
              Rascunho 480×288 é mais rápido na T4, mas reduz detalhes e clareza da fala; para melhor fidelidade, use 640×352 (360p) ou 832×480 (480p).
            </p>
          )}

          {resPreset === "custom" && (
            <div className="grid grid-cols-2 gap-2.5 mt-2.5">
              <input
                type="number"
                min={64}
                step={32}
                value={customWidth}
                onChange={(e) => setCustomWidth(e.target.value)}
                placeholder="Largura"
                className="rounded-lg border px-3 py-2 text-sm font-mono tabular-nums h3-input"
              />
              <input
                type="number"
                min={64}
                step={32}
                value={customHeight}
                onChange={(e) => setCustomHeight(e.target.value)}
                placeholder="Altura"
                className="rounded-lg border px-3 py-2 text-sm font-mono tabular-nums h3-input"
              />
            </div>
          )}
        </div>

        {/* Collapsible Advanced Settings */}
        <div className="border-t pt-3" style={{ borderColor: "var(--h3-border)" }}>
          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="w-full flex items-center justify-between text-xs font-medium cursor-pointer py-1 hover:opacity-80"
            style={{ color: "var(--h3-text-muted)" }}
          >
            <span>Ajustes avançados</span>
            <ChevronDown
              className={`w-4 h-4 transition-transform duration-150 ${
                showAdvanced ? "rotate-180" : ""
              }`}
            />
          </button>

          {showAdvanced && (
            <div className="flex flex-col gap-3 mt-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="h3-seed"
                    className="block text-xs mb-1.5"
                    style={{ color: "var(--h3-text-muted)" }}
                  >
                    Seed (-1 = aleatória)
                  </label>
                  <div className="flex gap-1.5">
                    <input
                      id="h3-seed"
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(e.target.value)}
                      className="w-full rounded-lg border px-2.5 py-2 text-sm font-mono tabular-nums h3-input"
                    />
                    <button
                      type="button"
                      aria-label="Sortear seed"
                      onClick={() =>
                        setSeed(String(Math.floor(Math.random() * 2147483647)))
                      }
                      className="px-2.5 rounded-lg border h3-surface-alt cursor-pointer shrink-0 hover:opacity-80"
                      style={{ color: "var(--h3-text-muted)" }}
                    >
                      <Dices className="w-4 h-4" />
                    </button>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="h3-steps"
                    className="block text-xs mb-1.5"
                    style={{ color: "var(--h3-text-muted)" }}
                  >
                    Passos (vazio = padrão)
                  </label>
                  <input
                    id="h3-steps"
                    type="number"
                    min={1}
                    max={150}
                    placeholder={
                      selectedModel?.steps ? String(selectedModel.steps) : "Padrão"
                    }
                    value={steps}
                    onChange={(e) => setSteps(e.target.value)}
                    className="w-full rounded-lg border px-2.5 py-2 text-sm font-mono tabular-nums h3-input"
                  />
                </div>
              </div>

              {status.engine === "h3" && (
                <div className="grid grid-cols-2 gap-2.5">
                  <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                    CFG {h3Video && "· fixo no H3"}
                    <input
                      className={`${advancedInput} mt-1.5`}
                      type="number"
                      min={0}
                      max={30}
                      step="0.1"
                      value={h3Video ? "1" : guidance}
                      onChange={(event) => setGuidance(event.target.value)}
                      disabled={h3Video}
                      placeholder="Padrão"
                    />
                  </label>
                  {catalog && (
                    <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                      Amostras por envio
                      <select
                        className={`${advancedInput} mt-1.5`}
                        value={samples}
                        onChange={(event) => setSamples(Number(event.target.value))}
                      >
                        {[1, 2, 3, 4].map((amount) => <option key={amount}>{amount}</option>)}
                      </select>
                    </label>
                  )}
                </div>
              )}

              {h3Video && catalog && (
                <section className="min-w-0 rounded-lg border p-3 flex flex-col gap-3 h3-surface-alt">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--h3-text)" }}>
                      Modelos e LoRAs
                    </h3>
                    <button
                      type="button"
                      onClick={() => void onRefreshCatalog()}
                      className="inline-flex items-center gap-1 text-xs hover:underline cursor-pointer"
                      style={{ color: "var(--h3-accent)" }}
                    >
                      <RotateCcw className="w-3 h-3" /> Atualizar catálogo
                    </button>
                  </div>
                  <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                    Checkpoint
                    <select
                      className={`${advancedInput} mt-1.5`}
                      value={selectedModel?.id ?? ""}
                      disabled={!compatibleModels.length}
                      onChange={(event) => setModel(event.target.value)}
                    >
                      {!compatibleModels.length && (
                        <option value="">{catalog.models.length ? "Nenhum compatível" : "MiniMax-H3 padrão"}</option>
                      )}
                      {compatibleModels.map((item) => <option key={item.id} value={item.id}>{item.id}</option>)}
                    </select>
                  </label>
                  <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                    Sampler
                    <select
                      className={`${advancedInput} mt-1.5`}
                      value={sampler || catalog.samplers[0] || "euler"}
                      onChange={(event) => setSampler(event.target.value)}
                    >
                      {(catalog.samplers.length ? catalog.samplers : ["euler", "res_multistep"]).map((s) => (
                        <option key={s} value={s}>
                          {s === "euler"
                            ? "euler (padrão FL2V / PDMD / DMAD)"
                            : s === "res_multistep"
                              ? "res_multistep (áudio mais nítido / Ref2VA)"
                              : s}
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                      Shift de vídeo
                      <input
                        className={`${advancedInput} mt-1.5`}
                        type="number"
                        min="0.1"
                        max="100"
                        step="0.1"
                        placeholder="12.0"
                        value={videoShift}
                        onChange={(event) => setVideoShift(event.target.value)}
                      />
                    </label>
                    <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                      Shift de áudio
                      <input
                        className={`${advancedInput} mt-1.5`}
                        type="number"
                        min="0.1"
                        max="100"
                        step="0.1"
                        placeholder="Padrão do modelo"
                        value={audioShift}
                        onChange={(event) => setAudioShift(event.target.value)}
                      />
                    </label>
                  </div>
                  <datalist id="h3-lora-catalog">
                    {catalog.loras.map((filename) => <option key={filename} value={filename} />)}
                  </datalist>
                  {loras.map((item, index) => (
                    <div key={index} className="grid grid-cols-[minmax(0,1fr)_66px_auto] gap-1.5 items-end">
                      <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                        LoRA {index + 1}
                        <input
                          className={`${advancedInput} mt-1.5`}
                          list="h3-lora-catalog"
                          placeholder="Escolha ou informe um LoRA"
                          value={item.source}
                          onChange={(event) =>
                            setLoras((items) =>
                              items.map((option, position) =>
                                position === index ? { ...option, source: event.target.value } : option
                              )
                            )
                          }
                        />
                      </label>
                      <label className={fieldLabel} style={{ color: "var(--h3-text-muted)" }}>
                        Força
                        <input
                          className={`${advancedInput} mt-1.5`}
                          type="number"
                          min="0"
                          max="2"
                          step="0.05"
                          value={item.scale}
                          onChange={(event) =>
                            setLoras((items) =>
                              items.map((option, position) =>
                                position === index ? { ...option, scale: Number(event.target.value) } : option
                              )
                            )
                          }
                        />
                      </label>
                      <button
                        type="button"
                        aria-label={`Remover LoRA ${index + 1}`}
                        onClick={() => setLoras((items) => items.filter((_, position) => position !== index))}
                        className="mb-1.5 h-9 px-2 hover:text-red-500 cursor-pointer"
                        style={{ color: "var(--h3-text-muted)" }}
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                  ))}
                  <button
                    type="button"
                    disabled={loras.length >= 4}
                    onClick={() => setLoras((items) => [...items, { source: "", scale: 1 }])}
                    className="self-start text-xs font-semibold hover:underline disabled:opacity-50 cursor-pointer"
                    style={{ color: "var(--h3-accent)" }}
                  >
                    + Adicionar LoRA
                  </button>
                  <p className="break-words text-xs" style={{ color: "var(--h3-text-muted)" }}>
                    Use um LoRA do catálogo, informe <code>autor/repo::arquivo.safetensors</code> ou cole uma URL .safetensors do Hugging Face.
                  </p>
                </section>
              )}
            </div>
          )}
        </div>

        {hasTurboConflict && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-300 flex flex-col gap-2">
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
              <p className="leading-relaxed">
                <strong>Conflito Turbo detectado:</strong> o checkpoint <code>{selectedModel?.id}</code> já possui destilação Turbo embutida. Empilhar LoRA Turbo/LightX2V junto distorce o vídeo e deixa a fala incompreensível.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setLoras((items) => items.filter((item) => !/(?:turbo|lightx2v|dmad|pdmd)/i.test(item.source)))}
              className="self-start px-2.5 py-1 rounded-md bg-amber-600 hover:bg-amber-700 text-white font-medium cursor-pointer"
            >
              Remover LoRA Turbo conflitante
            </button>
          </div>
        )}

        <button
          type="button"
          disabled={submitting}
          onClick={status.engine === "offline" ? onOpenMotor : () => void handleGenerate()}
          className="w-full py-3 px-4 rounded-xl h3-accent-btn disabled:opacity-60 disabled:cursor-wait text-sm font-semibold transition-all duration-150 cursor-pointer"
        >
          {status.engine === "offline"
            ? "Conectar motor GPU"
            : submitting
              ? "Enviando para fila…"
              : activeCount > 0
                ? mode === "image"
                  ? "Adicionar imagem à fila"
                  : "Adicionar vídeo à fila"
                : mode === "image"
                  ? "Gerar imagem"
                  : "Gerar vídeo"}
        </button>
      </aside>

      {/* Right column: Stage + recent history strip */}
      <section className="flex flex-col gap-6 min-w-0">
        {/* Stage */}
        <div className="border rounded-xl p-6 min-h-[440px] flex flex-col justify-center gap-4 h3-card">
          {/* Compact live queue strip when user is viewing a video while another job is running */}
          {activeStageJob && selectedEntry && (
            <div className="rounded-lg border px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 h3-surface-alt">
              <div className="flex items-center gap-3 min-w-0 flex-1">
                <span className="text-xs font-medium truncate" style={{ color: "var(--h3-text)" }}>
                  {activeStageJob.status === "running"
                    ? `${activeStageJob.message || "Gerando…"} (${Math.round(activeStageJob.progress * 100)}%)`
                    : `Na fila · ${queuedJobs.length} aguardando`}
                </span>
                <div className="w-28 h-1.5 rounded-full overflow-hidden h3-progress-track shrink-0 hidden sm:block">
                  <div
                    className="h-full rounded-full h3-progress-fill transition-all duration-300"
                    style={{ width: `${Math.max(8, Math.round(activeStageJob.progress * 100))}%` }}
                  />
                </div>
              </div>
              <button
                type="button"
                onClick={onOpenQueue}
                className="inline-flex items-center gap-1.5 text-xs font-semibold hover:underline cursor-pointer shrink-0"
                style={{ color: "var(--h3-accent)" }}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Ver fila ({activeCount})</span>
              </button>
            </div>
          )}

          {stageError ? (
            <div className="max-w-lg mx-auto w-full rounded-lg border border-red-500/40 bg-red-500/10 p-5 text-sm text-red-400">
              <p className="font-semibold mb-1">Não foi possível concluir a geração</p>
              <p className="text-xs leading-relaxed whitespace-pre-wrap opacity-90">
                {stageError}
              </p>
              <button
                type="button"
                onClick={() => setStageError(null)}
                className="mt-3 px-3 py-1.5 text-xs font-medium rounded-md border border-red-500/40 hover:bg-red-500/15 cursor-pointer"
              >
                Dispensar aviso
              </button>
            </div>
          ) : activeStageJob && !selectedEntry ? (
            <div className="max-w-md mx-auto w-full flex flex-col items-center text-center gap-4">
              <p className="text-sm font-medium" style={{ color: "var(--h3-text)" }}>
                {activeStageJob.status === "queued"
                  ? activeStageJob.queue_position
                    ? `Na fila · posição ${activeStageJob.queue_position}`
                    : "Preparando geração…"
                  : activeStageJob.message || "Gerando…"}
              </p>
              <div className="w-full h-2.5 rounded-full overflow-hidden h3-progress-track">
                {activeStageJob.progress < 0.06 ? (
                  <div className="h-full w-1/3 rounded-full h3-progress-fill animate-h3-indeterminate" />
                ) : (
                  <div
                    className="h-full rounded-full h3-progress-fill transition-all duration-300"
                    style={{ width: `${Math.round(activeStageJob.progress * 100)}%` }}
                  />
                )}
              </div>
              <div
                className="flex items-center gap-3 text-xs font-mono tabular-nums"
                style={{ color: "var(--h3-text-muted)" }}
              >
                <span>{Math.round(activeStageJob.progress * 100)}%</span>
                {activeStageJob.status === "running" && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>decorrido {formatDuration(elapsedSeconds)}</span>
                  </>
                )}
              </div>
              <button
                type="button"
                onClick={onOpenQueue}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border text-xs font-medium h3-surface-alt cursor-pointer"
                style={{ color: "var(--h3-text)" }}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Acompanhar na aba Filas ({activeCount})</span>
              </button>
            </div>
          ) : selectedEntry ? (
            <div className="flex flex-col gap-5">
              <div className="w-full rounded-lg overflow-hidden bg-neutral-950 flex items-center justify-center max-h-[60vh]">
                {selectedEntry.kind === "video" ? (
                  <video
                    key={selectedEntry.file}
                    src={outputUrl(selectedEntry)}
                    controls
                    loop
                    autoPlay
                    playsInline
                    className="max-w-full max-h-[60vh] w-auto h-auto"
                  />
                ) : (
                  <img
                    src={outputUrl(selectedEntry)}
                    alt={selectedEntry.params.prompt}
                    referrerPolicy="no-referrer"
                    className="max-w-full max-h-[60vh] w-auto h-auto object-contain"
                  />
                )}
              </div>

              <div className="flex flex-col gap-3">
                <p className="text-sm leading-relaxed whitespace-pre-wrap" style={{ color: "var(--h3-text)" }}>
                  {selectedEntry.params.prompt}
                </p>

                <div
                  className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t"
                  style={{ borderColor: "var(--h3-border)" }}
                >
                  <div
                    className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums"
                    style={{ color: "var(--h3-text-muted)" }}
                  >
                    <span>{MODE_LABELS[selectedEntry.params.mode] || selectedEntry.params.mode}</span>
                    {selectedEntry.params.width && selectedEntry.params.height && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          {selectedEntry.params.width}×{selectedEntry.params.height}
                        </span>
                      </>
                    )}
                    {selectedEntry.params.frames && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{selectedEntry.params.frames} frames</span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span>seed {selectedEntry.params.seed_used ?? selectedEntry.params.seed ?? "auto"}</span>
                    {typeof selectedEntry.took === "number" && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{selectedEntry.took}s</span>
                      </>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <a
                      href={outputUrl(selectedEntry, true)}
                      download={selectedEntry.file}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium h3-surface-alt transition-colors whitespace-nowrap shrink-0"
                      style={{ color: "var(--h3-text)" }}
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>Baixar</span>
                    </a>

                    <button
                      type="button"
                      onClick={() => handleReuseJobParams(selectedEntry.params)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium h3-surface-alt transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      style={{ color: "var(--h3-text)" }}
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Reusar config</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => downloadPresetTxt(presetFromJobParams(selectedEntry.params), selectedEntry.id)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium h3-surface-alt transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      style={{ color: "var(--h3-text)" }}
                    >
                      <FileDown className="w-3.5 h-3.5" />
                      <span>.txt</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleCopyPrompt(selectedEntry.params.prompt)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium h3-surface-alt transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      style={{ color: "var(--h3-text)" }}
                    >
                      {copiedPrompt ? (
                        <Check className="w-3.5 h-3.5 text-emerald-500" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
                      <span>{copiedPrompt ? "Copiado" : "Copiar prompt"}</span>
                    </button>

                    {confirmDeleteId === selectedEntry.id ? (
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => void handleDeleteEntry(selectedEntry.id)}
                          className="px-3 py-1.5 rounded-lg text-xs font-medium bg-red-600 text-white hover:bg-red-700 cursor-pointer whitespace-nowrap"
                        >
                          Confirmar
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="px-2.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                          style={{ color: "var(--h3-text-muted)" }}
                        >
                          Cancelar
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(selectedEntry.id)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium hover:text-red-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                        style={{ color: "var(--h3-text-muted)" }}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>Apagar</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="max-w-md mx-auto text-center flex flex-col items-center gap-3 py-10">
              <div
                className="w-12 h-12 rounded-xl border flex items-center justify-center h3-surface-alt"
                style={{ color: "var(--h3-text-muted)" }}
              >
                {mode === "image" ? (
                  <ImageIcon className="w-5 h-5" />
                ) : (
                  <Film className="w-5 h-5" />
                )}
              </div>
              <h2 className="font-display text-lg font-semibold text-balance" style={{ color: "var(--h3-text)" }}>
                Espaço limpo para criar sem nós
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
                Escolha um modo ao lado, escreva sua cena em linguagem natural e acompanhe a geração aqui no palco ou na aba Filas.
              </p>
              <button
                type="button"
                onClick={() => {
                  const first = PROMPT_STARTERS[0];
                  handleModeChange(first.mode);
                  setPrompt(first.prompt);
                }}
                className="mt-2 px-4 py-2 rounded-lg text-xs font-medium border h3-surface-alt transition-colors cursor-pointer"
                style={{ color: "var(--h3-text)" }}
              >
                Carregar exemplo no prompt
              </button>
            </div>
          )}
        </div>

        {/* Recent history strip */}
        <div className="border rounded-xl p-5 h3-card">
          <div className="flex items-center justify-between gap-4 mb-4">
            <h3 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Criações recentes
            </h3>
            {history.length > 0 && (
              <button
                type="button"
                onClick={onOpenGallery}
                className="text-xs font-medium hover:underline underline-offset-4 cursor-pointer"
                style={{ color: "var(--h3-accent)" }}
              >
                Ver galeria completa ({history.length})
              </button>
            )}
          </div>

          {recentItems.length === 0 ? (
            <p className="text-xs py-4" style={{ color: "var(--h3-text-muted)" }}>
              Nenhuma geração salva ainda. Seus vídeos e imagens aparecerão aqui automaticamente.
            </p>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {recentItems.map((item) => {
                const isSelected = selectedEntry?.id === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setStageError(null);
                      onSelectEntry(item);
                    }}
                    className="group text-left rounded-lg overflow-hidden border transition-colors cursor-pointer h3-surface-alt"
                    style={{
                      borderColor: isSelected ? "var(--h3-accent)" : "var(--h3-border)",
                    }}
                  >
                    <div className="aspect-video bg-neutral-950 overflow-hidden">
                      {item.kind === "video" ? (
                        <video
                          src={`${outputUrl(item)}#t=0.1`}
                          muted
                          preload="metadata"
                          className="w-full h-full object-cover"
                        />
                      ) : (
                        <img
                          src={outputUrl(item)}
                          alt={item.params.prompt}
                          referrerPolicy="no-referrer"
                          className="w-full h-full object-cover"
                        />
                      )}
                    </div>
                    <div className="p-2.5">
                      <p className="text-xs truncate" style={{ color: "var(--h3-text)" }}>
                        {item.params.prompt}
                      </p>
                      <p
                        className="text-[11px] font-mono tabular-nums mt-0.5 truncate"
                        style={{ color: "var(--h3-text-muted)" }}
                      >
                        {MODE_LABELS[item.params.mode]} · {formatTimestamp(item.created)}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
