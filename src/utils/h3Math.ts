import type { GenerationMode, ResolutionPresetKey } from "../types";

export const H3_FPS = 24;

export function snapFrames(seconds: number): number {
  const target = Math.max(3 * H3_FPS, Math.min(15 * H3_FPS, Math.round(seconds * H3_FPS)));
  const n = Math.min(Math.floor((15 * H3_FPS - 5) / 17), Math.ceil((target - 5) / 17));
  return Math.max(73, 17 * n + 5);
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
  { key: "p360", label: "Rápida 360p · 640×352", width: 640, height: 352, ratioLabel: "16:9" },
  { key: "balanced", label: "Equilibrada 480p · 832×480", width: 832, height: 480, ratioLabel: "16:9" },
  { key: "hd", label: "Cinema 720p · 1280×704", width: 1280, height: 704, ratioLabel: "16:9" },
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
    label: "I2VA com fala (PT-BR)",
    mode: "fl2va",
    prompt: `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Realistic live-action shot, medium close-up, static camera with gentle natural handheld breathing. Maintaining the exact lighting, faces, clothing, and setting from <Picture 1>, the woman smiles warmly while looking toward the camera. A young Brazilian woman with a warm, clear, expressive voice (S1) speaks naturally with synchronized lip movements, <d>[Portuguese] Eu te amo muito, meu amor, que dia lindo com você.</d> After finishing the line, her lips gently relax into a soft smile while she maintains eye contact.

overall_soundscape: Soft, natural outdoor room tone with faint breeze rustling leaves in the background, clear close-mic vocal acoustics, no harsh echo.

non_diegetic_music: N/A`,
  },
  {
    label: "I2VA sem fala",
    mode: "fl2va",
    prompt: `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action cinematic shot, pushing in slowly with shallow depth of field. Preserving the exact composition, lighting, and textures of <Picture 1>, subtle natural motion brings the frame to life as hair and fabric sway gently in a soft breeze and warm light flickers lightly across the scene.

overall_soundscape: Quiet ambient room tone with a gentle, continuous outdoor breeze and subtle fabric rustling.

non_diegetic_music: Soft, warm acoustic ambient underscore at a slow tempo, low in the mix.`,
  },
  {
    label: "T2VA cinematográfico",
    mode: "t2va",
    prompt: `integrated_multimodal_description: [Shot 1] Cinematic medium shot inside a quiet, dimly lit cafe at dusk, static camera holding steady. Warm amber pendant lights glow softly as rain slides down the glass window in the background. Steam rises steadily in curling wisps from a ceramic coffee cup on a dark wooden table.

overall_soundscape: Steady, gentle patter of rain against the windowpane, quiet interior room tone, and faint distant footsteps.

non_diegetic_music: Warm solo acoustic guitar melody at a slow, calm tempo, playing softly in the background.`,
  },
  {
    label: "Retrato editorial (Imagem)",
    mode: "image",
    prompt:
      "Fotografia documental com lente 35mm, retrato natural próximo a uma janela com cortina translúcida, sombras suaves no rosto, grão orgânico sutil e paleta neutra quente.",
  },
];

export const H3_SPEECH_LANGUAGES = [
  { value: "", label: "Sem fala (apenas cena/ambiente)" },
  { value: "Portuguese", label: "Português ([Portuguese])" },
  { value: "English", label: "Inglês ([English])" },
  { value: "Spanish", label: "Espanhol ([Spanish])" },
  { value: "French", label: "Francês ([French])" },
  { value: "Italian", label: "Italiano ([Italian])" },
  { value: "German", label: "Alemão ([German])" },
  { value: "Japanese", label: "Japonês ([Japanese])" },
  { value: "Korean", label: "Coreano ([Korean])" },
  { value: "Chinese", label: "Chinês ([Chinese])" },
  { value: "Arabic", label: "Árabe ([Arabic])" },
  { value: "Russian", label: "Russo ([Russian])" },
] as const;

export const H3_CAMERA_MOVEMENTS = [
  "Static Shot",
  "Push In slowly",
  "Pull Out slowly",
  "Pan Left slowly",
  "Pan Right slowly",
  "Tilt Up slowly",
  "Dolly In smoothly",
  "Handheld gentle natural motion",
] as const;

export interface H3PromptBuilderInput {
  mode: GenerationMode;
  seconds: number;
  hasFirstFrame: boolean;
  hasLastFrame: boolean;
  visualStyle: string;
  cameraMovement: string;
  sceneAction: string;
  speechLanguage: string;
  voiceDescription: string;
  speechLines: string;
  soundscape: string;
  music: string;
}

export function buildI2vaHeader(seconds: number, hasFirstFrame: boolean, hasLastFrame: boolean): string {
  const dur = Math.max(4, Math.round(seconds || 5));
  if (hasFirstFrame && hasLastFrame) {
    return `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the ${dur}.00-second mark of the target video.`;
  }
  if (!hasFirstFrame && hasLastFrame) {
    return `For the target video, at ${dur}.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`;
  }
  return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.";
}

export function buildOfficialH3Prompt(input: H3PromptBuilderInput): string {
  const style = input.visualStyle.trim() || "Realistic live-action cinematic shot";
  const camera = input.cameraMovement.trim() || "Static Shot";
  const action =
    input.sceneAction.trim() ||
    (input.mode === "fl2va"
      ? "Maintaining the exact composition, characters, lighting, and setting from <Picture 1>, the scene comes alive naturally with smooth, coherent motion."
      : "A clear, richly detailed live-action scene unfolds smoothly with natural lighting and realistic motion.");

  const parts: string[] = [`[Shot 1] ${style}, ${camera}. ${action}`];

  const lang = input.speechLanguage.trim();
  const rawLines = input.speechLines
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (lang && rawLines.length > 0) {
    const voiceDesc =
      input.voiceDescription.trim() ||
      (lang === "Portuguese"
        ? "A Brazilian speaker with a warm, natural, clear voice"
        : "A speaker with a warm, natural, clear voice");

    const dialogueSegments = rawLines.map((line, index) => {
      const cleaned = line
        .replace(/^<\/?d>/gi, "")
        .replace(/<\/d>$/gi, "")
        .replace(/^\[[^\]]+\]\s*/, "")
        .trim();
      const speakerTag = index === 0 ? `${voiceDesc} (S1) speaks naturally` : "The speaker (S1) continues";
      return `${speakerTag}, <d>[${lang}] ${cleaned}</d>`;
    });
    parts.push(`${dialogueSegments.join(" ")} As the speech ends, the speaker relaxes their lips naturally.`);
  }

  const soundscape =
    input.soundscape.trim() ||
    (lang && rawLines.length > 0
      ? "Natural room tone matching the environment, with clear close-mic vocal acoustics and subtle ambient details."
      : "Natural ambient room tone and realistic environmental foley matching the visual action.");
  const music = input.music.trim() || "N/A";

  const body = `integrated_multimodal_description: ${parts.join(" ")}\n\noverall_soundscape: ${soundscape}\n\nnon_diegetic_music: ${music}`;

  if (input.mode === "fl2va") {
    return `${buildI2vaHeader(input.seconds, input.hasFirstFrame, input.hasLastFrame)}\n\n${body}`;
  }
  return body;
}

const LANGUAGE_TAG_TYPOS: Record<string, string> = {
  "português": "Portuguese",
  "portugues": "Portuguese",
  "pt": "Portuguese",
  "pt-br": "Portuguese",
  "inglês": "English",
  "ingles": "English",
  "en": "English",
  "espanhol": "Spanish",
  "español": "Spanish",
  "es": "Spanish",
  "francês": "French",
  "frances": "French",
  "fr": "French",
  "alemão": "German",
  "alemao": "German",
  "de": "German",
  "italiano": "Italian",
  "it": "Italian",
  "japonês": "Japanese",
  "japones": "Japanese",
  "ja": "Japanese",
  "coreano": "Korean",
  "ko": "Korean",
  "chinês": "Chinese",
  "chines": "Chinese",
  "zh": "Chinese",
  "árabe": "Arabic",
  "arabe": "Arabic",
  "russo": "Russian",
};

export interface H3PromptIssue {
  id: string;
  message: string;
  fixLabel?: string;
  applyFix?: (currentPrompt: string) => string;
}

export function inspectH3Prompt(
  prompt: string,
  mode: GenerationMode,
  seconds: number,
  hasFirstFrame: boolean,
  hasLastFrame: boolean
): H3PromptIssue[] {
  const trimmed = prompt.trim();
  if (!trimmed || mode === "image") return [];

  const issues: H3PromptIssue[] = [];

  if (mode === "fl2va") {
    const hasAlignment =
      /<Picture\s*1>/i.test(trimmed) ||
      /How the reference pictures align with the target video/i.test(trimmed);
    if (!hasAlignment) {
      issues.push({
        id: "missing-fl2va-header",
        message: "No modo Imagem → Vídeo, o MiniMax-H3 espera a linha inicial oficial referenciando <Picture 1>.",
        fixLabel: "Inserir cabeçalho <Picture 1>",
        applyFix: (curr) => `${buildI2vaHeader(seconds, hasFirstFrame, hasLastFrame)}\n\n${curr.trim()}`,
      });
    }
  }

  if (
    mode !== "ref2va" &&
    !/integrated_multimodal_description:/i.test(trimmed)
  ) {
    issues.push({
      id: "missing-h3-fields",
      message:
        "Este prompt não segue o esquema oficial (integrated_multimodal_description / overall_soundscape / non_diegetic_music). Sem ele, o modelo costuma ignorar ações e gerar fala sem sentido.",
    });
  }

  const badLangTags = Array.from(trimmed.matchAll(/<d>\s*\[([^\]]+)\]/gi)).filter((m) => {
    const key = m[1].trim().toLowerCase();
    return Boolean(LANGUAGE_TAG_TYPOS[key]);
  });
  if (badLangTags.length > 0) {
    issues.push({
      id: "bad-language-tag",
      message: `Tag de idioma dentro de <d> deve ficar em inglês (ex.: [Portuguese] em vez de [${badLangTags[0][1]}]).`,
      fixLabel: "Corrigir tag de idioma",
      applyFix: (curr) =>
        curr.replace(/<d>\s*\[([^\]]+)\]/gi, (full, langName: string) => {
          const fixed = LANGUAGE_TAG_TYPOS[langName.trim().toLowerCase()];
          return fixed ? `<d>[${fixed}]` : full;
        }),
    });
  }

  const openCount = (trimmed.match(/<d>/g) || []).length;
  const closeCount = (trimmed.match(/<\/d>/g) || []).length;
  if (openCount !== closeCount) {
    issues.push({
      id: "unclosed-d-tag",
      message: "Há uma tag de fala <d>...</d> aberta sem fechamento correspondente.",
    });
  }

  return issues;
}
