import type { GenerationMode, ResolutionPresetKey } from "../types";

export const H3_FPS = 24;

export function snapFrames(seconds: number): number {
  const target = Math.max(5 * H3_FPS, Math.min(15 * H3_FPS, Math.round(seconds * H3_FPS)));
  const n = Math.min(Math.floor((15 * H3_FPS - 5) / 17), Math.ceil((target - 5) / 17));
  return 17 * n + 5;
}

export function snap32(value: number): number {
  return Math.max(32, Math.round(value / 32) * 32);
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0s";
  if (seconds >= 60) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `${mins}m ${secs}s`;
  }
  return `${Math.round(seconds)}s`;
}

export function formatTimestamp(epochSeconds: number): string {
  const date = new Date(epochSeconds * 1000);
  return date.toLocaleString("pt-BR", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export interface ResolutionPreset {
  key: ResolutionPresetKey;
  label: string;
  width: number | null;
  height: number | null;
  ratioLabel: string;
}

export const RESOLUTION_PRESETS: ResolutionPreset[] = [
  { key: "draft", label: "Rascunho 16:9 · 480×288", width: 480, height: 288, ratioLabel: "16:9" },
  { key: "hd", label: "Cinema 16:9 · 1280×704", width: 1280, height: 704, ratioLabel: "16:9" },
  { key: "vert", label: "Vertical 9:16 · 704×1280", width: 704, height: 1280, ratioLabel: "9:16" },
  { key: "sq", label: "Quadrado 1:1 · 768×768", width: 768, height: 768, ratioLabel: "1:1" },
  { key: "auto", label: "Automática (do quadro inicial)", width: null, height: null, ratioLabel: "Auto" },
  { key: "custom", label: "Personalizada…", width: null, height: null, ratioLabel: "Livre" },
];

export const MODE_LABELS: Record<GenerationMode, string> = {
  t2va: "Texto → Vídeo",
  fl2va: "Imagem → Vídeo",
  ref2va: "Referências",
  image: "Imagem",
};

export interface PromptStarter {
  label: string;
  mode: GenerationMode;
  prompt: string;
}

export const PROMPT_STARTERS: PromptStarter[] = [
  {
    label: "Chuva na janela",
    mode: "t2va",
    prompt:
      "Plano médio calmo dentro de uma cafeteria silenciosa ao entardecer, gotas de chuva deslizando lentamente pelo vidro, luz âmbar suave de luminária, vapor subindo de uma xícara de cerâmica, som ambiente de chuva fina e passos distantes.",
  },
  {
    label: "Costa ao amanhecer",
    mode: "t2va",
    prompt:
      "Movimento aéreo lento acompanhando ondas calmas batendo em falésias escuras sob neblina da manhã, luz dourada baixa no horizonte, textura nítida de água e vento suave no microfone.",
  },
  {
    label: "Animação de quadro",
    mode: "fl2va",
    prompt:
      "Câmera avança devagar preservando fielmente a iluminação e os traços da cena inicial, tecido e cabelos respondendo a uma brisa leve, transição natural e estável.",
  },
  {
    label: "Retrato editorial",
    mode: "image",
    prompt:
      "Fotografia documental com lente 35mm, retrato natural próximo a uma janela com cortina translúcida, sombras suaves no rosto, grão orgânico sutil e paleta neutra quente.",
  },
];
