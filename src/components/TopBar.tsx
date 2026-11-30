export type AppTab = "studio" | "queue" | "gallery" | "appearance" | "motor";

interface TopBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  bridgeMode: "local" | "remote" | "direct";
  engineName: string;
  activeQueueCount: number;
}

export function TopBar({
  activeTab,
  onSelectTab,
  bridgeMode,
  engineName,
  activeQueueCount,
}: TopBarProps) {
  const navItems: Array<{ id: AppTab; label: string }> = [
    { id: "studio", label: "Estúdio" },
    { id: "queue", label: activeQueueCount > 0 ? `Filas (${activeQueueCount})` : "Filas" },
    { id: "gallery", label: "Galeria" },
    { id: "appearance", label: "Aparência" },
    { id: "motor", label: "Motor Python" },
  ];

  const actionLabel =
    (bridgeMode === "remote" || bridgeMode === "direct") && engineName === "h3"
      ? "MiniMax-H3 ativo"
      : bridgeMode === "direct"
        ? "Modo Demo (Notebook)"
        : bridgeMode === "remote"
          ? "Configurar GPU"
          : "Conectar GPU";

  return (
    <header className="border-b h3-header sticky top-0 z-30">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 min-h-16 flex flex-wrap sm:flex-nowrap items-center justify-between gap-x-4 gap-y-1 py-2">
        <button
          type="button"
          onClick={() => onSelectTab("studio")}
          className="font-display text-lg font-semibold tracking-tight whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-4 rounded-sm"
          style={{ color: "var(--h3-text)" }}
        >
          H3 Studio
        </button>

        <nav
          aria-label="Navegação principal"
          className="order-last sm:order-none w-full sm:w-auto flex items-center gap-4 sm:gap-6 md:gap-7 overflow-x-auto"
        >
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className="relative py-2 text-[13px] sm:text-sm font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-4 rounded-sm tabular-nums"
                style={{
                  color: isActive ? "var(--h3-text)" : "var(--h3-text-muted)",
                }}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-0.5 rounded-full"
                    style={{ backgroundColor: "var(--h3-accent)" }}
                  />
                )}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            onClick={() => onSelectTab("motor")}
            className="px-4 py-2 text-xs font-semibold rounded-lg h3-accent-btn transition-all duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2"
          >
            {actionLabel}
          </button>
        </div>
      </div>
    </header>
  );
}
