import { CATALOG_TYPES, normalizeCatalog } from "./catalog";
import type { QwenVisionConfig } from "./qwen-vision";
import { normalizeConfig, type ModelConfig, type RawConfig, type Scenario } from "./model";

export type InputModality = "image" | "video" | "audio";
export type OutputModality = "text" | "audio" | "image";
export interface MediaProfile {
  inputs: InputModality[];
  outputs: OutputModality[];
  jointAV: boolean;
  category: "omni" | "av" | "audio" | "vl" | "unified";
  layout: Partial<
    Record<
      | "visionLayers"
      | "visionWidth"
      | "patch"
      | "merge"
      | "temporal"
      | "queries"
      | "audioLayers"
      | "audioWidth"
      | "mel",
      number
    >
  >;
  family: string;
  summary: string;
  // Only set for families with a verified THW spatial merger.
  gridMerger?: boolean;
  visionEncoder?: QwenVisionConfig;
  crossAttention?: boolean;
  deepstack?: number[];
  generation?: Partial<Record<"audio" | "image", string>>;
}
export interface MediaScenario {
  input: "text" | InputModality;
  soundtrack: boolean;
  gridH: number;
  gridW: number;
  frames: number;
  melFrames: number;
  visualPositions: number;
  audioPositions: number;
  boundaryPositions: number;
  outputAudioFrames?: number;
  promptTextTokens?: number;
}
export const defaultMediaScenario: MediaScenario = {
  input: "text",
  soundtrack: true,
  gridH: 8,
  gridW: 8,
  frames: 4,
  melFrames: 200,
  visualPositions: 32,
  audioPositions: 16,
  boundaryPositions: 2,
  outputAudioFrames: 5,
};
export const modalityNames = { image: "图像", video: "视频", audio: "音频", text: "文本" } as const;
export const categoryNames = {
  omni: "Omni",
  av: "音视频理解",
  audio: "音频语言",
  vl: "视觉语言 VL",
  unified: "理解与生成",
} as const;

function record(v: unknown): v is RawConfig {
  return !!v && typeof v === "object" && !Array.isArray(v);
}
export function referenceModel(
  raw: RawConfig,
  profile: MediaProfile,
  defaults?: RawConfig,
): ModelConfig {
  if (raw.model_type === "qwen3_omni_moe") {
    const model = normalizeConfig(raw);
    model.mediaProfile = profile;
    if (profile.family === "q3caption") {
      model.omni!.inputModes = ["audio"];
      model.warnings.unshift(
        "Captioner 接收单段音频并生成描述；语言序列中的其余位置用于提示模板。",
      );
    }
    return model;
  }
  const thinker = record(raw.thinker_config) ? raw.thinker_config : raw;
  const nested = [
    thinker.text_config,
    raw.language_config,
    raw.llm_config,
    raw.llm_cfg,
    raw.lfm,
  ].find(record);
  const t: RawConfig = { ...defaults, ...(nested ?? raw) };
  // These checkpoints publish their base LM as a separate, linked artifact.
  if (raw.text_model_id && defaults) Object.assign(t, defaults);
  const type = String(t.model_type ?? "");
  const take = (...keys: string[]) =>
    keys.map((k) => t[k]).find((v) => v !== null && v !== undefined);
  const text: RawConfig = {
    ...t,
    hidden_size: take("hidden_size", "n_embd", "d_model", "dim"),
    num_hidden_layers: take("num_hidden_layers", "num_layers", "n_layers", "n_layer"),
    num_attention_heads: take("num_attention_heads", "n_heads", "n_head"),
    num_key_value_heads: take(
      "num_key_value_heads",
      "n_kv_heads",
      "n_query_groups",
      "multi_query_group_num",
    ),
    vocab_size: take("vocab_size", "padded_vocab_size", "embedding_size") ?? raw.vocab_size,
    intermediate_size: take(
      "intermediate_size",
      "ffn_hidden_size",
      "hidden_dim",
      "block_ff_dim",
      "mlp_hidden_size",
    ),
    head_dim: take("head_dim", "head_size", "kv_channels"),
    max_position_embeddings: take(
      "max_position_embeddings",
      "max_sequence_length",
      "max_seq_len",
      "block_size",
      "seq_length",
      "n_positions",
    ),
    architectures: ["MultimodalBackboneForCausalLM"],
    dtype: t.dtype ?? raw.dtype ?? raw.torch_dtype,
  };
  if (Array.isArray(t.moe_num_experts)) {
    text.moe_num_experts = t.moe_num_experts[0];
    text.moe_intermediate_size = Array.isArray(t.moe_intermediate_size)
      ? t.moe_intermediate_size[0]
      : t.moe_intermediate_size;
    text.num_experts_per_tok = t.moe_k;
    text.n_shared_experts = t.moe_num_shared_experts;
  }
  if (type === "qwen") {
    text.intermediate_size = Number(t.intermediate_size) / 2;
    text.attention_bias = true;
  }
  if (type === "deepseek_v2" && !t.kv_lora_rank && t.v_head_dim === 0) delete text.v_head_dim;
  if (type === "gemma3n_text" && Array.isArray(t.intermediate_size))
    text.intermediate_size = t.intermediate_size[0];
  if (type.startsWith("qwen3_vl")) text.use_qk_norm = true;
  // Reuse verified mixer schedules (e.g. LFM, Nemotron, Qwen3.5) whenever present.
  // Other released decoder layouts use configuration-level projection estimates.
  text.model_type = CATALOG_TYPES.has(type)
    ? type
    : type === "deepseek_v2" || t.kv_lora_rank
      ? "deepseek_v3"
      : t.num_experts || t.n_routed_experts || text.moe_num_experts || t.num_local_experts
        ? "qwen3_moe"
        : "llama";
  if (profile.family === "longcat") text.model_type = "longcat_flash";
  if (type === "qwen3" || type === "qwen3_vl_moe_text") text.use_qk_norm = true;
  const m = normalizeCatalog(text);
  if (type === "mllama_text_model" && Array.isArray(t.cross_attention_layers)) {
    for (const index of t.cross_attention_layers) {
      const layer = m.catalog!.profiles[Number(index)];
      if (!layer) throw new Error("无效的视觉交叉注意力层索引。");
      layer.kind = "cross";
      layer.label = "Visual Cross-Attention";
    }
  }
  if (type === "gemma3n_text" && Array.isArray(t.intermediate_size)) {
    const widths = t.intermediate_size;
    const shared = Number(t.num_kv_shared_layers ?? 0),
      stop = m.layers - shared;
    for (const layer of m.catalog!.profiles) {
      layer.intermediate = widths[layer.index] as number;
      if (layer.index >= stop) {
        const donor = m
          .catalog!.profiles.slice(0, stop)
          .reverse()
          .find((q) => q.window === layer.window);
        if (donor) layer.source = donor.index;
      }
    }
  }
  m.raw = raw;
  m.architecture = String(
    (raw.architectures as string[] | undefined)?.[0] ?? raw.model_type ?? "MultimodalModel",
  );
  m.catalog!.partialParams = true;
  m.catalog!.partialCache = true;
  m.mediaProfile = profile;
  m.warnings = [
    "配置级多模态接口图。参数与 KV 为语言主干结构估算；媒体编码、跨模态连接、专用路由和生成器开销未计入。",
    ...m.catalog!.extras,
  ];
  return m;
}

export function referencePositions(p: MediaProfile, scene: MediaScenario) {
  if (scene.input !== "text" && !p.inputs.includes(scene.input))
    throw new Error("该模型不支持所选输入。");
  for (const key of [
    "gridH",
    "gridW",
    "frames",
    "melFrames",
    "visualPositions",
    "audioPositions",
    "boundaryPositions",
  ] as const) {
    const n = scene[key];
    if (!Number.isSafeInteger(n) || n < (key === "boundaryPositions" ? 0 : 1) || n > 65536)
      throw new Error("无效的媒体场景维度。");
  }
  const visual = scene.input === "image" || scene.input === "video";
  const audio =
    scene.input === "audio" || (scene.input === "video" && p.jointAV && scene.soundtrack);
  const merge = p.layout.merge ?? 1,
    temporal = p.layout.temporal ?? 1;
  if (visual && p.gridMerger && (scene.gridH % merge || scene.gridW % merge))
    throw new Error(`Patch 网格需要被 ${merge} 整除。`);
  const visualPositions = !visual
    ? 0
    : p.gridMerger
      ? ((scene.input === "image" ? 1 : Math.ceil(scene.frames / temporal)) *
          scene.gridH *
          scene.gridW) /
        (merge * merge)
      : scene.visualPositions;
  const qwen25 = p.family === "q25omni";
  const audioPositions = audio
    ? qwen25
      ? Math.floor(Math.ceil(scene.melFrames / 2) / 2)
      : scene.audioPositions
    : 0;
  const boundaries =
    scene.input === "text"
      ? 0
      : p.family === "minimaxM4" ? 2 * (scene.input === "video" ? Math.ceil(scene.frames / temporal) : 1) : qwen25
        ? Number(visual) * 2 + Number(audio) * 2
        : scene.boundaryPositions;
  return {
    visual: visualPositions,
    audio: audioPositions,
    boundaries,
    total: (p.crossAttention ? 0 : visualPositions) + audioPositions + boundaries,
  };
}

export function updateMediaScenario(
  model: ModelConfig,
  current: Scenario,
  update: Partial<Scenario>,
): Scenario {
  const profile = model.mediaProfile!;
  const before = current.media ?? defaultMediaScenario,
    media = update.media ?? before;
  const previous = referencePositions(profile, before),
    nextPositions = referencePositions(profile, media);
  const next = { ...current, ...update };
  if (media.outputAudioFrames !== undefined &&
      (!Number.isSafeInteger(media.outputAudioFrames) || media.outputAudioFrames < 1 || media.outputAudioFrames > 4096))
    throw new Error("示例输出编码帧数须为 1–4096。");
  const text =
    current.past === 0 ? current.sequence - previous.total : (before.promptTextTokens ?? 128);
  if (next.past === 0 && update.sequence === undefined && (update.media || current.past > 0))
    next.sequence = Math.max(1, text + nextPositions.total);
  if (next.past === 0 && next.sequence < nextPositions.total)
    throw new Error(`当前媒体需要至少 ${nextPositions.total} 个接口位置。`);
  next.media = {
    ...media,
    promptTextTokens: next.past === 0 ? next.sequence - nextPositions.total : text,
  };
  return next;
}
