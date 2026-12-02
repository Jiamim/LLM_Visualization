import { normalizeCatalog } from "./catalog";
import { encoderBlockWeights, qwenVisionWeights, type QwenVisionConfig } from "./qwen-vision";
import type { ModelConfig, RawConfig, Scenario } from "./model";

export interface OmniConfig {
  inputModes?: OmniMedia["input"][];
  vision: QwenVisionConfig;
  audio: { mel: number; width: number; layers: number; intermediate: number; convChannels: number };
  ticksPerSecond: number;
  speech: null | {
    width: number;
    layers: number;
    experts: number;
    topK: number;
    tap: number;
    groups: number;
    predictorLayers: number;
    predictorWidth: number;
    decoderLayers: number;
    decoderWidth: number;
    samplesPerFrame: number;
    weights?: {condition:number; talker:number; predictor:number; codec:number; waveform:number};
  };
}

export interface OmniMedia {
  input: "text" | "image" | "audio" | "video";
  gridH: number;
  gridW: number;
  videoFrames: number;
  fps: number;
  audioFrames: number;
  soundtrack: boolean;
  // A user-specified output length, independent of Thinker sequence length.
  speechFrames: number;
  promptTextTokens?: number;
}

export const defaultOmniMedia: OmniMedia = {
  input: "text",
  gridH: 8,
  gridW: 8,
  videoFrames: 4,
  fps: 2,
  audioFrames: 200,
  soundtrack: true,
  speechFrames: 0,
};

function object(value: unknown, field: string): RawConfig {
  if (!value || typeof value !== "object" || Array.isArray(value))
    throw new Error(`Omni 缺少有效的 ${field}。`);
  return value as RawConfig;
}

function integer(value: unknown, field: string, min = 1, max = 1_000_000): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < min || value > max)
    throw new Error(`${field} 必须是 ${min}–${max} 的整数。`);
  return value;
}

function rates(value: unknown, field: string): number[] {
  if (!Array.isArray(value) || !value.length) throw new Error(`无效的 ${field}。`);
  return value.map((v) => integer(v, field, 1, 64));
}

/** Count the five disjoint speech modules in the reference implementation. A
 * custom config with missing weight dimensions keeps its interface-only status. */
function speechWeights(t:RawConfig, predictor:RawConfig, wav:RawConfig, thinkerWidth:number, groups:number) {
  const weightsOfAttention = (c:RawConfig, qkNorm:boolean) => {
    const h=Number(c.hidden_size), heads=Number(c.num_attention_heads), kv=Number(c.num_key_value_heads);
    const d=Number(c.head_dim ?? h/heads);
    return 2*h*(heads+kv)*d + (c.attention_bias ? (heads+2*kv)*d+h : 0) + (qkNorm ? 2*d : 0);
  };
  const h=Number(t.hidden_size), ff=Number(t.intermediate_size), experts=Number(t.num_experts);
  const condition=2*((thinkerWidth+1)*ff+(ff+1)*h);
  const moe=h*(experts+1)+3*h*(experts*Number(t.moe_intermediate_size)+Number(t.shared_expert_intermediate_size));
  const talker=h+2*h*Number(t.vocab_size)+Number(t.num_hidden_layers)*(weightsOfAttention(t,true)+2*h+moe);
  const p=Number(predictor.hidden_size);
  const codes=p+2*(groups-1)*Number(predictor.vocab_size)*p+Number(predictor.num_hidden_layers)*
    (weightsOfAttention(predictor,true)+2*p+3*p*Number(predictor.intermediate_size));
  const w=Number(wav.hidden_size);
  const codec=w+groups*Number(wav.codebook_size)*w+Number(wav.num_hidden_layers)*
    (weightsOfAttention(wav,false)+4*w+3*w*Number(wav.intermediate_size));
  // Upsample with transposed convolutions + ConvNeXt, then halve channels
  // in each waveform block (SnakeBeta, transposed conv, three residual units).
  let channels=Number(wav.decoder_dim), waveform=(7*w+1)*channels;
  for (const ratio of rates(wav.upsampling_ratios,"upsampling_ratios"))
    waveform += (ratio*w+1)*w + 8*w*w + 16*w;
  for (const rate of rates(wav.upsample_rates,"upsample_rates")) {
    const out=Math.floor(channels/2);
    waveform += 2*channels + (2*rate*channels+1)*out + 3*(8*out*out+6*out);
    channels=out;
  }
  waveform+=2*channels+7*channels+1;
  const weights={condition,talker,predictor:codes,codec,waveform};
  return Object.values(weights).every(n=>Number.isSafeInteger(n)&&n>0) ? weights : undefined;
}

function speechConfig(raw: RawConfig, hidden: number, layers: number): OmniConfig["speech"] {
  if (raw.enable_audio_output === false) return null;
  if (raw.enable_audio_output !== true) throw new Error("Omni 配置必须声明 enable_audio_output。");
  const talk = object(raw.talker_config, "talker_config");
  const t = object(talk.text_config, "Talker text_config");
  const predict = object(talk.code_predictor_config, "code_predictor_config");
  const wav = object(raw.code2wav_config, "code2wav_config");
  if (
    talk.model_type !== "qwen3_omni_moe_talker" ||
    predict.model_type !== "qwen3_omni_moe_talker_code_predictor"
  )
    throw new Error("不支持的 Omni 语音解码器类型。");
  const groups = integer(talk.num_code_groups, "num_code_groups", 2, 128);
  if (
    predict.num_code_groups !== groups ||
    wav.num_quantizers !== groups ||
    talk.thinker_hidden_size !== hidden
  )
    throw new Error("Thinker、Talker 或 Code2Wav 的接口配置不一致。");
  const factors = [
    ...rates(wav.upsample_rates, "upsample_rates"),
    ...rates(wav.upsampling_ratios, "upsampling_ratios"),
  ];
  const experts = integer(t.num_experts, "Talker 专家数");
  return {
    weights:speechWeights(t,predict,wav,hidden,groups),
    width: integer(t.hidden_size, "Talker hidden_size"),
    layers: integer(t.num_hidden_layers, "Talker 层数"),
    experts,
    topK: integer(t.num_experts_per_tok, "Talker Top-K", 1, experts),
    tap: integer(talk.accept_hidden_layer, "accept_hidden_layer", 0, layers),
    groups,
    predictorLayers: integer(predict.num_hidden_layers, "码本预测器层数"),
    predictorWidth: integer(predict.hidden_size, "码本预测器宽度"),
    decoderLayers: integer(wav.num_hidden_layers, "Code2Wav 层数"),
    decoderWidth: integer(wav.hidden_size, "Code2Wav 宽度"),
    samplesPerFrame: integer(
      factors.reduce((n, r) => n * r, 1),
      "每编码帧采样数",
    ),
  };
}

export function normalizeOmni(raw: RawConfig): ModelConfig {
  if (
    raw.architectures !== undefined &&
    (!Array.isArray(raw.architectures) ||
      raw.architectures.length !== 1 ||
      raw.architectures[0] !== "Qwen3OmniMoeForConditionalGeneration")
  )
    throw new Error("不支持的 Qwen3-Omni 任务头。");
  const thinker = object(raw.thinker_config, "thinker_config");
  const text = object(thinker.text_config, "Thinker text_config");
  const vision = object(thinker.vision_config, "vision_config");
  const audio = object(thinker.audio_config, "audio_config");
  if (
    thinker.model_type !== "qwen3_omni_moe_thinker" ||
    text.model_type !== "qwen3_omni_moe_text" ||
    vision.model_type !== "qwen3_omni_moe_vision_encoder" ||
    audio.model_type !== "qwen3_omni_moe_audio_encoder"
  )
    throw new Error("不支持的 Qwen3-Omni 子模型类型。");
  // The Thinker uses Qwen3's GQA and routed expert geometry. Keep the original
  // outer config for export; only this internal backbone enters its estimator.
  const m = normalizeCatalog({
    ...text,
    model_type: "qwen3_moe",
    architectures: ["Qwen3MoeForCausalLM"],
    dtype: raw.dtype ?? thinker.dtype,
  });
  const depth = integer(vision.depth, "ViT 层数");
  if (vision.out_hidden_size !== m.hidden || audio.output_dim !== m.hidden || audio.n_window !== 50)
    throw new Error("不支持的 Omni 投影宽度或音频分块参数。");
  if (!Array.isArray(vision.deepstack_visual_indexes)) throw new Error("缺少 DeepStack 层索引。");
  const deepstack = vision.deepstack_visual_indexes.map((x) =>
    integer(x, "DeepStack 层索引", 0, depth - 1),
  );
  if (new Set(deepstack).size !== deepstack.length || deepstack.length > m.layers)
    throw new Error("无效的 DeepStack 层索引。");
  m.omni = {
    vision: {
      patch: integer(vision.patch_size, "patch_size"),
      temporal: integer(vision.temporal_patch_size, "temporal_patch_size"),
      merge: integer(vision.spatial_merge_size, "spatial_merge_size"),
      channels: integer(vision.in_channels, "in_channels"),
      intermediate: integer(vision.intermediate_size ?? 4304, "视觉 intermediate_size"),
      positionEmbeddings: integer(vision.num_position_embeddings ?? 2304, "num_position_embeddings"),
      hidden: integer(vision.hidden_size, "视觉宽度"),
      layers: depth,
      deepstack,
    },
    audio: {
      mel: integer(audio.num_mel_bins, "Mel bins"),
      width: integer(audio.d_model, "音频宽度"),
      layers: integer(audio.encoder_layers, "音频层数"),
      intermediate: integer(audio.encoder_ffn_dim ?? 5120, "encoder_ffn_dim"),
      convChannels: integer(audio.downsample_hidden_size ?? 480, "downsample_hidden_size"),
    },
    ticksPerSecond: integer(thinker.position_id_per_seconds, "position_id_per_seconds"),
    speech: speechConfig(raw, m.hidden, m.layers),
  };
  m.raw = raw;
  m.architecture = "Qwen3OmniMoeForConditionalGeneration";
  m.catalog!.partialParams = true;
  m.warnings = [
    "Qwen3-Omni：参数、浮点权重与 KV 统计仅覆盖 Thinker 的语言主干。视觉、音频和语音输出图展示逻辑张量形状。",
  ];
  return m;
}

/** Partition the two input towers according to their pinned Transformers modules. */
export function omniEncoderWeights(config: OmniConfig, languageWidth: number) {
  const {vision:v, audio:a}=config;
  const c = a.convChannels;
  const conv = 9*c + 18*c*c + 3*c + c*Math.ceil(a.mel/8)*a.width;
  const aut = a.layers*encoderBlockWeights(a.width,a.intermediate);
  const audioProjection = 2*a.width + a.width*(a.width+1) + languageWidth*(a.width+1);
  return {...qwenVisionWeights(v,languageWidth),conv,aut,audioProjection,audio:conv+aut+audioProjection};
}

export function omniMediaLayout(config: OmniConfig, media: OmniMedia) {
  if (!["text", "image", "audio", "video"].includes(media.input))
    throw new Error("未知的 Omni 输入模式。");
  const v = config.vision;
  const h = integer(media.gridH, "Patch grid H", 1, 1024),
    w = integer(media.gridW, "Patch grid W", 1, 1024);
  if (h % v.merge || w % v.merge) throw new Error(`Patch 网格的高和宽均须被 ${v.merge} 整除。`);
  const frames = integer(media.videoFrames, "采样视频帧", 1, 4096);
  const fps = media.fps;
  if (!Number.isFinite(fps) || fps <= 0 || fps > 1000)
    throw new Error("视频采样 FPS 须大于 0 且至多为 1000。");
  const mel = integer(media.audioFrames, "有效 Mel 帧", 1, 30000);
  if (typeof media.soundtrack !== "boolean") throw new Error("视频音轨开关必须为布尔值。");
  integer(media.speechFrames, "输出编码帧", 0, 4096);
  if (media.speechFrames && !config.speech) throw new Error("Thinking 仅生成文本。");
  const video = media.input === "video";
  const audio = media.input === "audio" || (video && media.soundtrack);
  const t = video ? Math.ceil(frames / v.temporal) : media.input === "image" ? 1 : 0;
  const perGrid = (h * w) / v.merge ** 2;
  const visualTokens = t * perGrid;
  const audioTokens = audio ? 13 * Math.floor(mel / 100) + Math.ceil((mel % 100) / 8) : 0;
  const markers = (t ? 2 : 0) + (audio ? 2 : 0);
  const tokens = visualTokens + audioTokens + markers;
  // A bounded preview of the processor's stable merge. On a tie a video
  // placeholder precedes the audio placeholder with the same temporal index.
  const preview: string[] = [];
  let vi = 0,
    ai = 0;
  while (video && audio && preview.length < 20 && (vi < visualTokens || ai < audioTokens)) {
    const videoTick = ((Math.floor(vi / perGrid) * v.temporal) / fps) * config.ticksPerSecond;
    if (vi < visualTokens && (ai === audioTokens || videoTick <= ai)) preview.push(`V${vi++}`);
    else preview.push(`A${ai++}`);
  }
  return { t, h, w, perGrid, patches: t * h * w, visualTokens, audioTokens, markers, tokens, preview };
}

// S always counts Thinker positions including media markers. Preserve text
// length while editing the media example; Decode consumes only fresh text.
export function updateOmniScenario(
  model: ModelConfig,
  current: Scenario,
  update: Partial<Scenario>,
): Scenario {
  const config = model.omni!;
  const before = current.omniMedia ?? defaultOmniMedia;
  const media = update.omniMedia ?? before;
  const previous = omniMediaLayout(config, before);
  const layout = omniMediaLayout(config, media);
  const next = { ...current, ...update };
  const promptText =
    current.past === 0 ? current.sequence - previous.tokens : (before.promptTextTokens ?? 128);
  if (next.past === 0 && current.past > 0 && update.sequence === undefined)
    next.sequence = Math.max(1, promptText + layout.tokens);
  if (next.past === 0 && current.past === 0 && update.omniMedia && update.sequence === undefined)
    next.sequence += layout.tokens - previous.tokens;
  if (next.past === 0 && next.sequence < layout.tokens)
    throw new Error(`S 至少需要 ${layout.tokens} 个位置容纳当前媒体与边界标记。`);
  if (next.sequence + next.past > (model.maxPosition ?? Infinity))
    throw new Error("输入超过 Thinker 的上下文上限。");
  next.omniMedia = {
    ...media,
    promptTextTokens: next.past === 0 ? next.sequence - layout.tokens : promptText,
  };
  return next;
}
