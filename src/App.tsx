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
  loadAppearanceSettings,
  THEME_PRESETS,
} from "./utils/themeSystem";

const disconnected: EngineStatus = {
  engine: "offline",
  description: "Conecte o notebook na aba Motor Python para começar.",
  busy: false,
  bridgeMode: "local",
};

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("studio");
  const [appearance, setAppearance] = useState<AppearanceSettings>(loadAppearanceSettings);

  const [status, setStatus] = useState<EngineStatus>(disconnected);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [selectedEntry, setSelectedEntry] = useState<HistoryEntry | null>(null);
  const [pendingPreset, setPendingPreset] = useState<{
    config: Partial<PresetConfig>;
    nonce: number;
  } | null>(null);

  const prevActiveIdsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    applyAppearanceSettings(appearance);
  }, [appearance]);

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
    void loadHistory();
    void loadJobs();
  }, [loadStatus, loadHistory, loadJobs]);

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

  const handleQuickToggleDark = () => {
    const targetPreset = appearance.isDark
      ? THEME_PRESETS.find((p) => p.id === "white")!
      : THEME_PRESETS.find((p) => p.id === "default-dark")!;
    setAppearance((prev) => ({
      ...prev,
      presetId: targetPreset.id,
      isDark: targetPreset.isDark,
      surfaceStyle: targetPreset.surfaceStyle,
      palette: { ...targetPreset.palette },
    }));
  };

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
          <AppearanceView settings={appearance} onChange={setAppearance} />
        )}

        {activeTab === "motor" && (
          <PythonMotorView
            status={status}
            onConfigSaved={async () => {
              setSelectedEntry(null);
              setHistory([]);
              setJobs([]);
              await loadStatus();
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
