export type GenerationMode = "t2va" | "fl2va" | "ref2va" | "image";

export type ResolutionPresetKey =
  | "draft"
  | "p360"
  | "balanced"
  | "hd"
  | "vert"
  | "sq"
  | "auto"
  | "custom";

export interface UploadedFile {
  name: string;
  type: string;
  data: string;
  url: string;
}

export interface JobParams {
  mode: GenerationMode;
  prompt: string;
  seconds?: number | null;
  width?: number | null;
  height?: number | null;
  frames?: number | null;
  seed?: number | null;
  seed_used?: number | null;
  steps?: number | null;
  guidance?: number | null;
  lora?: string | null;
  lora_scale?: number | null;
  loras?: LoraOption[];
  model?: string | null;
  sampler?: string | null;
  samples?: number;
  sample_index?: number;
  video_shift?: number | null;
  audio_shift?: number | null;
  uploads?: string[];
}

export interface JobStatus {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  error?: string;
  result?: {
    file: string;
    kind: "video" | "image";
  };
  created: number;
  started?: number;
  finished?: number;
  params: JobParams;
  queue_position: number | null;
}

export interface HistoryEntry {
  id: string;
  created: number;
  took?: number;
  file: string;
  mediaPath?: string;
  kind: "video" | "image";
  params: JobParams;
}

export interface EngineStatus {
  engine: "demo" | "h3" | string;
  description: string;
  repo?: string | null;
  offload?: string | null;
  busy: boolean;
  bridgeMode: "local" | "remote" | "direct";
  remoteUrl?: string;
  catalog?: {
    models: { id: string; modes: GenerationMode[]; steps: number | null }[];
    loras: string[];
    defaultModel: string | null;
    imageEnabled: boolean;
    samplers: string[];
  } | null;
}

export interface LoraOption {
  source: string;
  scale: number;
}

export interface BridgeConfig {
  mode: "local" | "remote";
  remoteUrl: string;
  hasToken: boolean;
}

export interface PythonKitFile {
  filename: string;
  title: string;
  summary: string;
  content: string;
}

export interface PresetConfig {
  mode: GenerationMode;
  prompt: string;
  seconds: number;
  resPreset: ResolutionPresetKey;
  customWidth: string;
  customHeight: string;
  seed: string;
  steps: string;
  guidance: string;
  model: string;
  sampler: string;
  samples: number;
  videoShift: string;
  audioShift: string;
  useEndFrame: boolean;
  loras: LoraOption[];
  updatedAt?: number;
}

export type SurfaceStyle = "solid" | "glass" | "glossy";

export interface ThemePalette {
  bg: string;
  surface: string;
  surfaceAlt: string;
  headerBg: string;
  border: string;
  text: string;
  textMuted: string;
  accent: string;
  accentText: string;
  progressTrack: string;
  progressFill: string;
}

export interface ThemePreset {
  id: string;
  name: string;
  description: string;
  isDark: boolean;
  surfaceStyle: SurfaceStyle;
  palette: ThemePalette;
}

export interface AppearanceSettings {
  presetId: string;
  isDark: boolean;
  surfaceStyle: SurfaceStyle;
  palette: ThemePalette;
  screenZoom: number;
  fontZoom: number;
  updatedAt?: number;
}
