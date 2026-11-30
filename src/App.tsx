import { useCallback, useEffect, useRef, useState } from "react";
import { AppearanceView } from "./components/AppearanceView";
import { GalleryView } from "./components/GalleryView";
import { PythonMotorView } from "./components/PythonMotorView";
import { QueueView } from "./components/QueueView";
import { StudioView } from "./components/StudioView";
import { TopBar, type AppTab } from "./components/TopBar";
import type {
  AppearanceSettings,
  EngineStatus,
  HistoryEntry,
  JobParams,
  JobStatus,
  PresetConfig,
} from "./types";
import { currentEngineUrl, engineFetch } from "./utils/engineClient";
import { presetFromJobParams } from "./utils/presetTxt";
import {
  applyAppearanceSettings,
  hasSavedLocalAppearance,
  loadAppearanceSettings,
  sanitizeAppearanceSettings,
  THEME_PRESETS,
} from "./utils/themeSystem";

const disconnected: EngineStatus = {
  engine: "offline",
  description: "Conecte o notebook na aba Motor Python para começar.",
  busy: false,
  bridgeMode: "local",
};

const DRAFT_STORAGE_KEY = "h3_studio_draft_v2";

function readLocalDraftUpdatedAt(): number {
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return 0;
    const parsed = JSON.parse(raw) as { updatedAt?: number };
    return typeof parsed?.updatedAt === "number" ? parsed.updatedAt : 1;
  } catch {
    return 0;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("studio");
  const [appearance, setAppearance] = useState<AppearanceSettings>(loadAppearanceSettings);
  const [serverDraft, setServerDraft] = useState<PresetConfig | null>(null);

  const [status, setStatus] = useState<EngineStatus>(disconnected);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [selectedEntry, setSelectedEntry] = useState<HistoryEntry | null>(null);
  const [pendingPreset, setPendingPreset] = useState<{
    config: Partial<PresetConfig>;
    nonce: number;
  } | null>(null);

  const prevActiveIdsRef = useRef<Set<string>>(new Set());
  const appearanceDirtyRef = useRef(false);
  const draftDirtyRef = useRef(false);
  const appearanceRef = useRef(appearance);
  appearanceRef.current = appearance;
  const prefSaveTimerRef = useRef<number | null>(null);
  const pendingPrefPatchRef = useRef<{ appearance?: AppearanceSettings; draft?: PresetConfig }>({});

  useEffect(() => {
    applyAppearanceSettings(appearance);
  }, [appearance]);

  const flushServerPreferences = useCallback(async () => {
    const payload = pendingPrefPatchRef.current;
    if (!payload.appearance && !payload.draft) return;
    pendingPrefPatchRef.current = {};
    try {
      await engineFetch("/api/preferences", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      // LocalStorage already holds the latest copy when backend is offline
    }
  }, []);

  const queueServerPreferenceSave = useCallback(
    (patch: { appearance?: AppearanceSettings; draft?: PresetConfig }) => {
      pendingPrefPatchRef.current = { ...pendingPrefPatchRef.current, ...patch };
      if (prefSaveTimerRef.current) {
        window.clearTimeout(prefSaveTimerRef.current);
      }
      prefSaveTimerRef.current = window.setTimeout(() => {
        prefSaveTimerRef.current = null;
        void flushServerPreferences();
      }, 300);
    },
    [flushServerPreferences]
  );

  const loadPreferences = useCallback(async () => {
    try {
      const res = await engineFetch("/api/preferences", { signal: AbortSignal.timeout(8000) });
      if (!res.ok || !res.headers.get("content-type")?.includes("application/json")) return;
      const data = (await res.json()) as { appearance?: unknown; draft?: unknown };
      if (!data || typeof data !== "object") return;

      const remoteAppearance = sanitizeAppearanceSettings(data.appearance);
      const localHasAppearance = hasSavedLocalAppearance();
      const localAppearanceTs = appearanceRef.current.updatedAt ?? (localHasAppearance ? 1 : 0);
      const remoteAppearanceTs = remoteAppearance?.updatedAt ?? (remoteAppearance ? 1 : 0);

      if (
        remoteAppearance &&
        !appearanceDirtyRef.current &&
        (!localHasAppearance || remoteAppearanceTs >= localAppearanceTs)
      ) {
        applyAppearanceSettings(remoteAppearance);
        setAppearance(remoteAppearance);
      } else if (localHasAppearance && localAppearanceTs > remoteAppearanceTs) {
        queueServerPreferenceSave({ appearance: appearanceRef.current });
      }

      if (data.draft && typeof data.draft === "object" && !draftDirtyRef.current) {
        const remoteDraft = data.draft as PresetConfig;
        const localDraftTs = readLocalDraftUpdatedAt();
        const remoteDraftTs = typeof remoteDraft.updatedAt === "number" ? remoteDraft.updatedAt : 1;
        if (localDraftTs === 0 || remoteDraftTs >= localDraftTs) {
          setServerDraft(remoteDraft);
        }
      }
    } catch {
      // Ignore transient preference fetch failures
    }
  }, [queueServerPreferenceSave]);

  const loadStatus = useCallback(async () => {
    try {
      const res = await engineFetch("/api/status", { signal: AbortSignal.timeout(10000) });
      if (!res.ok || !res.headers.get("content-type")?.includes("application/json")) {
        setStatus(disconnected);
        return;
      }
      const data = (await res.json()) as EngineStatus;
      const remoteUrl = currentEngineUrl();
      setStatus(remoteUrl ? { ...data, bridgeMode: "remote", remoteUrl } : data);
    } catch {
      setStatus(disconnected);
    }
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      const res = await engineFetch("/api/history", { signal: AbortSignal.timeout(10000) });
      if (!res.ok) return [] as HistoryEntry[];
      const data = (await res.json()) as HistoryEntry[];
      const list = Array.isArray(data) ? data : [];
      setHistory(list);
      return list;
    } catch {
      return [] as HistoryEntry[];
    }
  }, []);

  const loadJobs = useCallback(async () => {
    try {
      const res = await engineFetch("/api/jobs", { signal: AbortSignal.timeout(10000) });
      if (!res.ok || !res.headers.get("content-type")?.includes("application/json")) return;
      const list = (await res.json()) as JobStatus[];
      if (!Array.isArray(list)) return;

      const prevActive = prevActiveIdsRef.current;
      const nextActive = new Set(
        list
          .filter((j) => j.status === "queued" || j.status === "running")
          .map((j) => j.id)
      );
      const newlyFinishedDone = list.filter(
        (j) => prevActive.has(j.id) && j.status === "done"
      );
      prevActiveIdsRef.current = nextActive;
      setJobs(list);

      if (newlyFinishedDone.length > 0) {
        const latestHistory = await loadHistory();
        const latestDoneId = newlyFinishedDone[0].id;
        const createdEntry = latestHistory.find((entry) => entry.id === latestDoneId);
        if (createdEntry) {
          setSelectedEntry((current) => current ?? createdEntry);
        }
      }
    } catch {
      // Ignore transient polling failures
    }
  }, [loadHistory]);

  useEffect(() => {
    void loadStatus();
    void loadPreferences();
    void loadHistory();
    void loadJobs();
  }, [loadStatus, loadPreferences, loadHistory, loadJobs]);

  const activeQueueCount = jobs.filter(
    (j) => j.status === "queued" || j.status === "running"
  ).length;

  // Keep polling whenever any job is active, regardless of active tab
  useEffect(() => {
    if (activeQueueCount === 0) return;
    const id = window.setInterval(() => {
      void loadJobs();
    }, 1200);
    return () => window.clearInterval(id);
  }, [activeQueueCount, loadJobs]);

  const handleAppearanceChange = (next: AppearanceSettings) => {
    const stamped: AppearanceSettings = { ...next, updatedAt: Date.now() };
    appearanceDirtyRef.current = true;
    applyAppearanceSettings(stamped);
    setAppearance(stamped);
    queueServerPreferenceSave({ appearance: stamped });
  };

  const handleQuickToggleDark = () => {
    const targetPreset = appearance.isDark
      ? THEME_PRESETS.find((p) => p.id === "white")!
      : THEME_PRESETS.find((p) => p.id === "default-dark")!;
    handleAppearanceChange({
      ...appearance,
      presetId: targetPreset.id,
      isDark: targetPreset.isDark,
      surfaceStyle: targetPreset.surfaceStyle,
      palette: { ...targetPreset.palette },
    });
  };

  const handleDraftChange = useCallback(
    (nextDraft: PresetConfig) => {
      draftDirtyRef.current = true;
      queueServerPreferenceSave({ draft: nextDraft });
    },
    [queueServerPreferenceSave]
  );

  const handleReuseParams = (params: JobParams) => {
    setPendingPreset({
      config: presetFromJobParams(params),
      nonce: Date.now(),
    });
    setActiveTab("studio");
  };

  const handleCancelOrDismissJob = async (jobId: string) => {
    try {
      await engineFetch(`/api/jobs/${jobId}`, { method: "DELETE" });
      await loadJobs();
    } catch {
      // Ignore transient delete errors
    }
  };

  return (
    <div
      className="h3-page flex flex-col"
      style={{ zoom: appearance.screenZoom / 100 }}
    >
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        bridgeMode={status.bridgeMode}
        engineName={status.engine}
        activeQueueCount={activeQueueCount}
      />

      <main className="flex-1">
        {/* Keep StudioView mounted so uploaded images, prompt, and builder state stay intact across tab switches */}
        <div className={activeTab === "studio" ? "" : "hidden"}>
          <StudioView
            status={status}
            history={history}
            jobs={jobs}
            selectedEntry={selectedEntry}
            onSelectEntry={setSelectedEntry}
            onHistoryChanged={async () => {
              await loadHistory();
            }}
            onJobsSubmitted={loadJobs}
            onOpenQueue={() => setActiveTab("queue")}
            onOpenGallery={() => setActiveTab("gallery")}
            onOpenAppearance={() => setActiveTab("appearance")}
            onOpenMotor={() => setActiveTab("motor")}
            onRefreshCatalog={loadStatus}
            pendingPreset={pendingPreset}
            serverDraft={serverDraft}
            onDraftChange={handleDraftChange}
            isDark={appearance.isDark}
            onQuickToggleDark={handleQuickToggleDark}
          />
        </div>

        {activeTab === "queue" && (
          <QueueView
            jobs={jobs}
            history={history}
            onRefresh={loadJobs}
            onCancelOrDismissJob={handleCancelOrDismissJob}
            onReuseParams={handleReuseParams}
            onOpenInStudio={(entry) => {
              setSelectedEntry(entry);
              setActiveTab("studio");
            }}
            onGoToStudio={() => setActiveTab("studio")}
          />
        )}

        {activeTab === "gallery" && (
          <GalleryView
            history={history}
            onOpenInStudio={(entry) => {
              setSelectedEntry(entry);
              setActiveTab("studio");
            }}
            onReuseParams={handleReuseParams}
            onHistoryChanged={async () => {
              await loadHistory();
            }}
            onGoToStudio={() => setActiveTab("studio")}
          />
        )}

        {activeTab === "appearance" && (
          <AppearanceView settings={appearance} onChange={handleAppearanceChange} />
        )}

        {activeTab === "motor" && (
          <PythonMotorView
            status={status}
            onConfigSaved={async () => {
              setSelectedEntry(null);
              setHistory([]);
              setJobs([]);
              await loadStatus();
              await loadPreferences();
              await loadHistory();
              await loadJobs();
            }}
            onOpenAppearance={() => setActiveTab("appearance")}
          />
        )}
      </main>
    </div>
  );
}
