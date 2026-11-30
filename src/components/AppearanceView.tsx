import { useEffect, useState } from "react";
import { Check, Minus, Plus, RotateCcw } from "lucide-react";
import type { AppearanceSettings, SurfaceStyle, ThemePalette, ThemePreset } from "../types";
import {
  DEFAULT_APPEARANCE,
  isHexLight,
  normalizeHex,
  THEME_PRESETS,
} from "../utils/themeSystem";

interface AppearanceViewProps {
  settings: AppearanceSettings;
  onChange: (next: AppearanceSettings) => void;
}

const COLOR_FIELDS: Array<{
  key: keyof ThemePalette;
  label: string;
  hint: string;
}> = [
  { key: "bg", label: "Fundo da tela", hint: "Área geral da interface" },
  { key: "surface", label: "Cartões e painéis", hint: "Blocos principais e palco" },
  { key: "surfaceAlt", label: "Campos e caixas internas", hint: "Inputs, selects e listas" },
  { key: "headerBg", label: "Barra superior", hint: "Cabeçalho de navegação" },
  { key: "border", label: "Bordas e divisórias", hint: "Contornos de 1px" },
  { key: "text", label: "Texto principal", hint: "Títulos e conteúdo" },
  { key: "textMuted", label: "Texto secundário", hint: "Rótulos e metadados" },
  { key: "accent", label: "Botões e destaque", hint: "Ações principais e abas ativas" },
  { key: "accentText", label: "Texto sobre destaque", hint: "Texto dentro dos botões principais" },
  { key: "progressTrack", label: "Trilho da barra de progresso", hint: "Fundo da barra de steps" },
  { key: "progressFill", label: "Preenchimento da barra", hint: "Avanço em tempo real dos steps" },
];

const SURFACE_OPTIONS: Array<{ id: SurfaceStyle; label: string }> = [
  { id: "solid", label: "Sólido" },
  { id: "glass", label: "Vidro (Blur)" },
  { id: "glossy", label: "Glossy" },
];

function HexColorControl({
  label,
  hint,
  value,
  onCommit,
}: {
  label: string;
  hint: string;
  value: string;
  onCommit: (hex: string) => void;
}) {
  const [draft, setDraft] = useState(value);

  useEffect(() => {
    setDraft(value);
  }, [value]);

  const handleTextChange = (raw: string) => {
    const clean = raw.toUpperCase();
    setDraft(clean);
    if (/^#?[0-9A-F]{6}$/.test(clean.trim())) {
      onCommit(normalizeHex(clean, value));
    }
  };

  const handleBlur = () => {
    const normalized = normalizeHex(draft, value);
    setDraft(normalized);
    onCommit(normalized);
  };

  return (
    <div className="rounded-lg border p-3 flex items-center justify-between gap-3 h3-surface-alt">
      <div className="min-w-0">
        <p className="text-xs font-medium truncate" style={{ color: "var(--h3-text)" }}>
          {label}
        </p>
        <p className="text-[11px] truncate" style={{ color: "var(--h3-text-muted)" }}>
          {hint}
        </p>
      </div>
      <div className="flex items-center gap-2 shrink-0">
        <input
          type="color"
          aria-label={`Selecionar cor de ${label}`}
          value={normalizeHex(value, "#000000")}
          onChange={(e) => onCommit(e.target.value.toUpperCase())}
          className="w-8 h-8 rounded-md border cursor-pointer bg-transparent p-0.5"
          style={{ borderColor: "var(--h3-border)" }}
        />
        <input
          type="text"
          aria-label={`Código HEX de ${label}`}
          value={draft}
          onChange={(e) => handleTextChange(e.target.value)}
          onBlur={handleBlur}
          placeholder="#000000"
          maxLength={7}
          className="w-24 rounded-md border px-2 py-1.5 text-xs font-mono uppercase h3-input"
        />
      </div>
    </div>
  );
}

export function AppearanceView({ settings, onChange }: AppearanceViewProps) {
  const [previewProgress, setPreviewProgress] = useState(64);

  const selectPreset = (preset: ThemePreset) => {
    onChange({
      ...settings,
      presetId: preset.id,
      isDark: preset.isDark,
      surfaceStyle: preset.surfaceStyle,
      palette: { ...preset.palette },
    });
  };

  const updatePaletteKey = (key: keyof ThemePalette, hex: string) => {
    const nextPalette = { ...settings.palette, [key]: hex };
    const nextIsDark = key === "bg" ? !isHexLight(hex) : settings.isDark;
    onChange({
      ...settings,
      presetId: "custom",
      isDark: nextIsDark,
      palette: nextPalette,
    });
  };

  const setScreenZoom = (next: number) => {
    const clamped = Math.max(70, Math.min(130, Math.round(next)));
    onChange({ ...settings, screenZoom: clamped });
  };

  const setFontZoom = (next: number) => {
    const clamped = Math.max(75, Math.min(140, Math.round(next)));
    onChange({ ...settings, fontZoom: clamped });
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 flex flex-col gap-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1
            className="font-display text-xl font-semibold text-balance"
            style={{ color: "var(--h3-text)" }}
          >
            Aparência, Temas e Zoom
          </h1>
          <p className="text-sm mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
            Escolha um tema pronto, personalize cada cor em #HEX e ajuste a escala da tela e das fontes.
          </p>
        </div>

        <button
          type="button"
          onClick={() =>
            onChange({
              ...DEFAULT_APPEARANCE,
              palette: { ...DEFAULT_APPEARANCE.palette },
            })
          }
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium border h3-card hover:opacity-90 cursor-pointer whitespace-nowrap self-start sm:self-auto"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Restaurar padrão</span>
        </button>
      </div>

      {/* Presets */}
      <section className="border rounded-xl p-5 flex flex-col gap-4 h3-card">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Temas predefinidos
            </h2>
            <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
              Toque para aplicar a paleta completa e depois refine qualquer cor abaixo se quiser.
            </p>
          </div>

          <div className="flex items-center gap-1 p-1 rounded-lg border h3-surface-alt self-start">
            {SURFACE_OPTIONS.map((opt) => {
              const active = settings.surfaceStyle === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onChange({ ...settings, surfaceStyle: opt.id })}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    active ? "h3-accent-btn" : ""
                  }`}
                  style={!active ? { color: "var(--h3-text-muted)" } : undefined}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {THEME_PRESETS.map((preset) => {
            const active = settings.presetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => selectPreset(preset)}
                className="text-left rounded-xl border p-4 flex flex-col gap-3 transition-all cursor-pointer h3-surface-alt"
                style={{
                  borderColor: active ? "var(--h3-accent)" : "var(--h3-border)",
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
                    {preset.name}
                  </span>
                  {active && (
                    <Check className="w-4 h-4 shrink-0" style={{ color: "var(--h3-accent)" }} />
                  )}
                </div>

                <div className="flex items-center gap-1.5">
                  {[
                    preset.palette.bg,
                    preset.palette.surface,
                    preset.palette.accent,
                    preset.palette.progressFill,
                    preset.palette.text,
                  ].map((swatch, idx) => (
                    <span
                      key={idx}
                      className="w-5 h-5 rounded-md border"
                      style={{
                        backgroundColor: swatch,
                        borderColor: "rgba(128, 128, 128, 0.35)",
                      }}
                    />
                  ))}
                </div>

                <p className="text-xs leading-relaxed" style={{ color: "var(--h3-text-muted)" }}>
                  {preset.description}
                </p>
              </button>
            );
          })}
        </div>
      </section>

      {/* Screen & Font Zoom + Live Preview */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="border rounded-xl p-5 flex flex-col gap-5 h3-card">
          <div>
            <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Zoom de tela e tamanho do texto
            </h2>
            <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
              Ajuste o zoom geral da interface (bom para celulares ou monitores grandes) e o tamanho das fontes separadamente.
            </p>
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <label htmlFor="h3-screen-zoom" className="font-medium" style={{ color: "var(--h3-text)" }}>
                Zoom da tela
              </label>
              <div className="flex items-center gap-1.5 font-mono tabular-nums">
                <button
                  type="button"
                  aria-label="Diminuir zoom da tela"
                  onClick={() => setScreenZoom(settings.screenZoom - 5)}
                  className="p-1 rounded border h3-surface-alt cursor-pointer"
                >
                  <Minus className="w-3 h-3" />
                </button>
                <span className="w-12 text-center" style={{ color: "var(--h3-text)" }}>
                  {settings.screenZoom}%
                </span>
                <button
                  type="button"
                  aria-label="Aumentar zoom da tela"
                  onClick={() => setScreenZoom(settings.screenZoom + 5)}
                  className="p-1 rounded border h3-surface-alt cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                </button>
                {settings.screenZoom !== 100 && (
                  <button
                    type="button"
                    onClick={() => setScreenZoom(100)}
                    className="ml-1 text-[11px] hover:underline cursor-pointer"
                    style={{ color: "var(--h3-accent)" }}
                  >
                    100%
                  </button>
                )}
              </div>
            </div>
            <input
              id="h3-screen-zoom"
              type="range"
              min={70}
              max={130}
              step={5}
              value={settings.screenZoom}
              onChange={(e) => setScreenZoom(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: "var(--h3-accent)" }}
            />
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <label htmlFor="h3-font-zoom" className="font-medium" style={{ color: "var(--h3-text)" }}>
                Zoom das fontes
              </label>
              <div className="flex items-center gap-1.5 font-mono tabular-nums">
                <button
                  type="button"
                  aria-label="Diminuir zoom da fonte"
                  onClick={() => setFontZoom(settings.fontZoom - 5)}
                  className="p-1 rounded border h3-surface-alt cursor-pointer"
                >
                  <Minus className="w-3 h-3" />
                </button>
                <span className="w-12 text-center" style={{ color: "var(--h3-text)" }}>
                  {settings.fontZoom}%
                </span>
                <button
                  type="button"
                  aria-label="Aumentar zoom da fonte"
                  onClick={() => setFontZoom(settings.fontZoom + 5)}
                  className="p-1 rounded border h3-surface-alt cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                </button>
                {settings.fontZoom !== 100 && (
                  <button
                    type="button"
                    onClick={() => setFontZoom(100)}
                    className="ml-1 text-[11px] hover:underline cursor-pointer"
                    style={{ color: "var(--h3-accent)" }}
                  >
                    100%
                  </button>
                )}
              </div>
            </div>
            <input
              id="h3-font-zoom"
              type="range"
              min={75}
              max={140}
              step={5}
              value={settings.fontZoom}
              onChange={(e) => setFontZoom(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: "var(--h3-accent)" }}
            />
          </div>

          <label className="inline-flex items-center gap-2 text-xs cursor-pointer self-start pt-1" style={{ color: "var(--h3-text-muted)" }}>
            <input
              type="checkbox"
              checked={settings.isDark}
              onChange={(e) => onChange({ ...settings, isDark: e.target.checked })}
              className="rounded cursor-pointer"
              style={{ accentColor: "var(--h3-accent)" }}
            />
            <span>Usar esquema escuro para controles nativos e menus suspensos</span>
          </label>
        </section>

        {/* Live Progress & UI Preview */}
        <section className="border rounded-xl p-5 flex flex-col justify-between gap-4 h3-card">
          <div>
            <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
              Prévia ao vivo
            </h2>
            <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
              Veja como botões, campos e a barra de progresso ficam com as cores escolhidas.
            </p>
          </div>

          <div className="rounded-xl border p-4 flex flex-col gap-3 h3-surface-alt">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium" style={{ color: "var(--h3-text)" }}>
                Gerando vídeo · Passo 8/12
              </span>
              <span className="font-mono tabular-nums" style={{ color: "var(--h3-text-muted)" }}>
                {previewProgress}%
              </span>
            </div>
            <div className="w-full h-3 rounded-full overflow-hidden h3-progress-track">
              <div
                className="h-full rounded-full h3-progress-fill transition-all duration-150"
                style={{ width: `${previewProgress}%` }}
              />
            </div>
            <input
              type="range"
              aria-label="Testar barra de progresso"
              min={5}
              max={100}
              value={previewProgress}
              onChange={(e) => setPreviewProgress(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: "var(--h3-progress-fill)" }}
            />
            <div className="flex items-center justify-between gap-3 pt-1">
              <span className="text-xs font-mono" style={{ color: "var(--h3-text-muted)" }}>
                1280×704 · res_multistep
              </span>
              <span className="px-3 py-1.5 rounded-lg text-xs font-semibold h3-accent-btn">
                Botão principal
              </span>
            </div>
          </div>
        </section>
      </div>

      {/* Custom #HEX Colors */}
      <section className="border rounded-xl p-5 flex flex-col gap-4 h3-card">
        <div>
          <h2 className="font-display text-sm font-semibold" style={{ color: "var(--h3-text)" }}>
            Cores personalizadas (#HEX)
          </h2>
          <p className="text-xs mt-0.5" style={{ color: "var(--h3-text-muted)" }}>
            Digite códigos como <code className="font-mono">#000000</code> ou <code className="font-mono">#FFFFFF</code> ou use o seletor ao lado de cada item, incluindo a barra de progresso.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {COLOR_FIELDS.map((field) => (
            <HexColorControl
              key={field.key}
              label={field.label}
              hint={field.hint}
              value={settings.palette[field.key]}
              onCommit={(hex) => updatePaletteKey(field.key, hex)}
            />
          ))}
        </div>
      </section>
    </div>
  );
}
