import { useCallback, useEffect, useState } from "react";
import { GalleryView } from "./components/GalleryView";
import { PythonMotorView } from "./components/PythonMotorView";
import { StudioView } from "./components/StudioView";
import { TopBar, type AppTab } from "./components/TopBar";
import type { EngineStatus, HistoryEntry } from "./types";
import { currentEngineUrl, engineFetch } from "./utils/engineClient";

const THEME_STORAGE_KEY = "h3_studio_theme";
const disconnected: EngineStatus = {
  engine: "offline",
  description: "Conecte o notebook na aba Motor Python para começar.",
  busy: false,
  bridgeMode: "local",
};

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("studio");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch {
      // Ignore storage errors
    }
    return "dark";
  });

  const [status, setStatus] = useState<EngineStatus>(disconnected);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [selectedEntry, setSelectedEntry] = useState<HistoryEntry | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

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
      const res = await engineFetch("/api/history");
      if (!res.ok) return;
      const data = (await res.json()) as HistoryEntry[];
      setHistory(Array.isArray(data) ? data : []);
    } catch {
      // Ignore transient history fetch failure
    }
  }, []);

  useEffect(() => {
    void loadStatus();
    void loadHistory();
  }, [loadStatus, loadHistory]);

  const handleToggleTheme = () => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F7F9] text-[#17191E] dark:bg-[#0E1014] dark:text-[#E8EBEF]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        bridgeMode={status.bridgeMode}
        engineName={status.engine}
      />

      <main className="flex-1">
        {activeTab === "studio" && (
          <StudioView
            status={status}
            history={history}
            selectedEntry={selectedEntry}
            onSelectEntry={setSelectedEntry}
            onHistoryChanged={loadHistory}
            onOpenGallery={() => setActiveTab("gallery")}
            onOpenMotor={() => setActiveTab("motor")}
            onRefreshCatalog={loadStatus}
            theme={theme}
            onToggleTheme={handleToggleTheme}
          />
        )}

        {activeTab === "gallery" && (
          <GalleryView
            history={history}
            onOpenInStudio={(entry) => {
              setSelectedEntry(entry);
              setActiveTab("studio");
            }}
            onHistoryChanged={loadHistory}
            onGoToStudio={() => setActiveTab("studio")}
          />
        )}

        {activeTab === "motor" && (
          <PythonMotorView
            status={status}
            onConfigSaved={async () => {
              setSelectedEntry(null);
              setHistory([]);
              await loadStatus();
              await loadHistory();
            }}
            theme={theme}
            onToggleTheme={handleToggleTheme}
          />
        )}
      </main>
    </div>
  );
}
