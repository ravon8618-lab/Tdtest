export type AppTab = "studio" | "gallery" | "motor";

interface TopBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  bridgeMode: "local" | "remote" | "direct";
  engineName: string;
}

export function TopBar({
  activeTab,
  onSelectTab,
  bridgeMode,
  engineName,
}: TopBarProps) {
  const navItems: Array<{ id: AppTab; label: string }> = [
    { id: "studio", label: "Estúdio" },
    { id: "gallery", label: "Galeria" },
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
    <header className="border-b border-neutral-200 dark:border-[#232732] bg-white dark:bg-[#12141A]">
      <div className="max-w-[1440px] mx-auto px-6 min-h-16 flex flex-wrap sm:flex-nowrap items-center justify-between gap-x-4 gap-y-1 py-2">
        <button
          type="button"
          onClick={() => onSelectTab("studio")}
          className="font-display text-lg font-semibold tracking-tight text-neutral-900 dark:text-[#F1F3F6] whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#5B7CFA] rounded-sm"
        >
          H3 Studio
        </button>

        <nav
          aria-label="Navegação principal"
          className="order-last sm:order-none w-full sm:w-auto flex items-center gap-6 md:gap-8 overflow-x-auto"
        >
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`relative py-2 text-sm font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#5B7CFA] rounded-sm ${
                  isActive
                    ? "text-neutral-950 dark:text-white"
                    : "text-neutral-500 hover:text-neutral-900 dark:text-[#949BA8] dark:hover:text-[#E8EBEF]"
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-0.5 bg-[#5B7CFA] rounded-full"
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
            className="px-4 py-2 text-xs font-semibold rounded-lg bg-[#5B7CFA] text-white hover:bg-[#4A6BE8] transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#5B7CFA]"
          >
            {actionLabel}
          </button>
        </div>
      </div>
    </header>
  );
}
