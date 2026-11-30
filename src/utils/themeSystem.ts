import type { AppearanceSettings, SurfaceStyle, ThemePalette, ThemePreset } from "../types";

export const APPEARANCE_STORAGE_KEY = "h3_studio_appearance_v1";

export const THEME_PRESETS: ThemePreset[] = [
  {
    id: "default-dark",
    name: "Escuro Padrão",
    description: "Grafite fosco de baixo cansaço visual para sessões longas.",
    isDark: true,
    surfaceStyle: "solid",
    palette: {
      bg: "#0E1014",
      surface: "#161920",
      surfaceAlt: "#101218",
      headerBg: "#12141A",
      border: "#232732",
      text: "#E8EBEF",
      textMuted: "#949BA8",
      accent: "#5B7CFA",
      accentText: "#FFFFFF",
      progressTrack: "#232732",
      progressFill: "#5B7CFA",
    },
  },
  {
    id: "amoled",
    name: "Dark AMOLED",
    description: "Preto absoluto #000000 com contraste máximo para telas OLED.",
    isDark: true,
    surfaceStyle: "solid",
    palette: {
      bg: "#000000",
      surface: "#07080C",
      surfaceAlt: "#0D0F16",
      headerBg: "#000000",
      border: "#1C1F2B",
      text: "#F5F7FA",
      textMuted: "#9199AA",
      accent: "#3B82F6",
      accentText: "#FFFFFF",
      progressTrack: "#181C26",
      progressFill: "#3B82F6",
    },
  },
  {
    id: "white",
    name: "Branco",
    description: "Estúdio claro com superfícies brancas e leitura nítida sob luz forte.",
    isDark: false,
    surfaceStyle: "solid",
    palette: {
      bg: "#F6F7F9",
      surface: "#FFFFFF",
      surfaceAlt: "#F1F3F6",
      headerBg: "#FFFFFF",
      border: "#E2E5EC",
      text: "#17191E",
      textMuted: "#646C7A",
      accent: "#3B5BDB",
      accentText: "#FFFFFF",
      progressTrack: "#E2E5EC",
      progressFill: "#3B5BDB",
    },
  },
  {
    id: "glass",
    name: "Vidro",
    description: "Painéis translúcidos com desfoque suave e profundidade atmosférica.",
    isDark: true,
    surfaceStyle: "glass",
    palette: {
      bg: "#080E1B",
      surface: "#111B30",
      surfaceAlt: "#0C1425",
      headerBg: "#0B1324",
      border: "#293B5E",
      text: "#EEF4FF",
      textMuted: "#9CB1D4",
      accent: "#38BDF8",
      accentText: "#041624",
      progressTrack: "#1D2C48",
      progressFill: "#38BDF8",
    },
  },
  {
    id: "glossy",
    name: "Glossy",
    description: "Acabamento acetinado escuro com brilho especular sutil nos painéis.",
    isDark: true,
    surfaceStyle: "glossy",
    palette: {
      bg: "#0A0C12",
      surface: "#151926",
      surfaceAlt: "#0E111B",
      headerBg: "#101420",
      border: "#2D354C",
      text: "#F3F6FB",
      textMuted: "#9CA7BC",
      accent: "#818CF8",
      accentText: "#FFFFFF",
      progressTrack: "#232A3D",
      progressFill: "#818CF8",
    },
  },
  {
    id: "crimson",
    name: "Crimson",
    description: "Rubro profundo com acento carmesim de alto impacto.",
    isDark: true,
    surfaceStyle: "solid",
    palette: {
      bg: "#0D0508",
      surface: "#180B10",
      surfaceAlt: "#11070B",
      headerBg: "#12080C",
      border: "#3B1823",
      text: "#FDF2F5",
      textMuted: "#C79AA5",
      accent: "#E11D48",
      accentText: "#FFFFFF",
      progressTrack: "#31141E",
      progressFill: "#FB7185",
    },
  },
  {
    id: "emerald",
    name: "Esmeralda",
    description: "Verde noturno sóbrio com barras e botões em esmeralda.",
    isDark: true,
    surfaceStyle: "solid",
    palette: {
      bg: "#050D0A",
      surface: "#0B1914",
      surfaceAlt: "#07120E",
      headerBg: "#08140F",
      border: "#1A382B",
      text: "#ECFDF5",
      textMuted: "#8BB9A6",
      accent: "#10B981",
      accentText: "#031A11",
      progressTrack: "#163024",
      progressFill: "#34D399",
    },
  },
  {
    id: "ocean",
    name: "Oceano",
    description: "Azul marinho profundo com destaques em ciano elétrico.",
    isDark: true,
    surfaceStyle: "solid",
    palette: {
      bg: "#050C14",
      surface: "#0B1726",
      surfaceAlt: "#07111D",
      headerBg: "#081320",
      border: "#1B334F",
      text: "#EFF6FF",
      textMuted: "#90AFD0",
      accent: "#0EA5E9",
      accentText: "#031522",
      progressTrack: "#172B42",
      progressFill: "#38BDF8",
    },
  },
];

export const DEFAULT_APPEARANCE: AppearanceSettings = {
  presetId: "default-dark",
  isDark: true,
  surfaceStyle: "solid",
  palette: { ...THEME_PRESETS[0].palette },
  screenZoom: 100,
  fontZoom: 100,
};

export function normalizeHex(input: string, fallback: string): string {
  const cleaned = input.trim().replace(/^#/, "");
  if (/^[0-9a-fA-F]{6}$/.test(cleaned)) {
    return `#${cleaned.toUpperCase()}`;
  }
  if (/^[0-9a-fA-F]{3}$/.test(cleaned)) {
    const [r, g, b] = cleaned.split("");
    return `#${r}${r}${g}${g}${b}${b}`.toUpperCase();
  }
  return fallback;
}

export function isHexLight(hex: string): boolean {
  const norm = normalizeHex(hex, "#000000").slice(1);
  const r = parseInt(norm.slice(0, 2), 16);
  const g = parseInt(norm.slice(2, 4), 16);
  const b = parseInt(norm.slice(4, 6), 16);
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return luminance > 0.56;
}

export function hasSavedLocalAppearance(): boolean {
  try {
    return Boolean(localStorage.getItem(APPEARANCE_STORAGE_KEY));
  } catch {
    return false;
  }
}

export function sanitizeAppearanceSettings(raw: unknown): AppearanceSettings | null {
  if (!raw || typeof raw !== "object") return null;
  const parsed = raw as Partial<AppearanceSettings>;
  const basePreset = THEME_PRESETS.find((p) => p.id === parsed.presetId) ?? THEME_PRESETS[0];
  const palette: ThemePalette = {
    bg: normalizeHex(parsed.palette?.bg ?? "", basePreset.palette.bg),
    surface: normalizeHex(parsed.palette?.surface ?? "", basePreset.palette.surface),
    surfaceAlt: normalizeHex(parsed.palette?.surfaceAlt ?? "", basePreset.palette.surfaceAlt),
    headerBg: normalizeHex(parsed.palette?.headerBg ?? "", basePreset.palette.headerBg),
    border: normalizeHex(parsed.palette?.border ?? "", basePreset.palette.border),
    text: normalizeHex(parsed.palette?.text ?? "", basePreset.palette.text),
    textMuted: normalizeHex(parsed.palette?.textMuted ?? "", basePreset.palette.textMuted),
    accent: normalizeHex(parsed.palette?.accent ?? "", basePreset.palette.accent),
    accentText: normalizeHex(parsed.palette?.accentText ?? "", basePreset.palette.accentText),
    progressTrack: normalizeHex(parsed.palette?.progressTrack ?? "", basePreset.palette.progressTrack),
    progressFill: normalizeHex(parsed.palette?.progressFill ?? "", basePreset.palette.progressFill),
  };
  const surfaceStyle: SurfaceStyle =
    parsed.surfaceStyle === "glass" || parsed.surfaceStyle === "glossy" || parsed.surfaceStyle === "solid"
      ? parsed.surfaceStyle
      : basePreset.surfaceStyle;
  const screenZoom =
    typeof parsed.screenZoom === "number" && Number.isFinite(parsed.screenZoom)
      ? Math.max(70, Math.min(130, Math.round(parsed.screenZoom)))
      : 100;
  const fontZoom =
    typeof parsed.fontZoom === "number" && Number.isFinite(parsed.fontZoom)
      ? Math.max(75, Math.min(140, Math.round(parsed.fontZoom)))
      : 100;
  const isDark = typeof parsed.isDark === "boolean" ? parsed.isDark : !isHexLight(palette.bg);
  return {
    presetId: typeof parsed.presetId === "string" ? parsed.presetId : basePreset.id,
    isDark,
    surfaceStyle,
    palette,
    screenZoom,
    fontZoom,
    ...(typeof parsed.updatedAt === "number" && Number.isFinite(parsed.updatedAt)
      ? { updatedAt: parsed.updatedAt }
      : {}),
  };
}

export function loadAppearanceSettings(): AppearanceSettings {
  try {
    const raw = localStorage.getItem(APPEARANCE_STORAGE_KEY);
    if (raw) {
      const sanitized = sanitizeAppearanceSettings(JSON.parse(raw));
      if (sanitized) return sanitized;
    }

    const legacy = localStorage.getItem("h3_studio_theme");
    if (legacy === "light") {
      const white = THEME_PRESETS.find((p) => p.id === "white")!;
      return {
        presetId: white.id,
        isDark: white.isDark,
        surfaceStyle: white.surfaceStyle,
        palette: { ...white.palette },
        screenZoom: 100,
        fontZoom: 100,
      };
    }
  } catch {
    // Ignore storage read errors
  }
  return { ...DEFAULT_APPEARANCE, palette: { ...DEFAULT_APPEARANCE.palette } };
}

export function applyAppearanceSettings(settings: AppearanceSettings): void {
  const root = document.documentElement;
  const p = settings.palette;

  root.style.setProperty("--h3-bg", p.bg);
  root.style.setProperty("--h3-surface", p.surface);
  root.style.setProperty("--h3-surface-alt", p.surfaceAlt);
  root.style.setProperty("--h3-header-bg", p.headerBg);
  root.style.setProperty("--h3-border", p.border);
  root.style.setProperty("--h3-text", p.text);
  root.style.setProperty("--h3-text-muted", p.textMuted);
  root.style.setProperty("--h3-accent", p.accent);
  root.style.setProperty("--h3-accent-text", p.accentText);
  root.style.setProperty("--h3-progress-track", p.progressTrack);
  root.style.setProperty("--h3-progress-fill", p.progressFill);
  root.style.setProperty("--h3-screen-zoom", String(settings.screenZoom / 100));

  root.dataset.h3Surface = settings.surfaceStyle;
  root.classList.toggle("dark", settings.isDark);
  root.style.fontSize = `${(settings.fontZoom / 100) * 16}px`;
  document.body.style.backgroundColor = p.bg;
  document.body.style.color = p.text;

  try {
    localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify(settings));
    localStorage.setItem("h3_studio_theme", settings.isDark ? "dark" : "light");
  } catch {
    // Ignore storage write errors
  }
}
