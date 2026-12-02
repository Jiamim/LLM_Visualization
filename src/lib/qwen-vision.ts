import type { RawConfig } from "./model";
import type { MediaProfile } from "./reference-multimodal";

export interface QwenVisionConfig {
  patch: number;
  temporal: number;
  merge: number;
  hidden: number;
  layers: number;
  channels: number;
  intermediate: number;
  positionEmbeddings: number;
  deepstack: number[];
}

export function encoderBlockWeights(hidden: number, intermediate: number) {
  // Four biased attention projections, two affine layer norms, two biased FFN matrices.
  return (
    4 * hidden ** 2 + 2 * hidden * intermediate + 9 * hidden + intermediate
  );
}
export function qwenVisionWeights(v: QwenVisionConfig, languageWidth: number) {
  const patch = v.hidden * (v.channels * v.temporal * v.patch ** 2 + 1);
  const position = v.positionEmbeddings * v.hidden;
  const vit = v.layers * encoderBlockWeights(v.hidden, v.intermediate);
  const merged = v.hidden * v.merge ** 2;
  const mergerMLP = (merged + 1) * (merged + languageWidth);
  const mainMerger = 2 * v.hidden + mergerMLP;
  const taps = v.deepstack.length * (2 * merged + mergerMLP);
  return {
    patch,
    position,
    vit,
    mainMerger,
    taps,
    vision: patch + position + vit + mainMerger + taps,
  };
}

export function qwen35MediaProfile(
  cfg: RawConfig,
  languageWidth: number,
): MediaProfile | undefined {
  if (
    cfg.model_type !== "qwen3_5_vision" ||
    cfg.out_hidden_size !== languageWidth
  )
    return;
  const v: QwenVisionConfig = {
    patch: Number(cfg.patch_size),
    temporal: Number(cfg.temporal_patch_size),
    merge: Number(cfg.spatial_merge_size),
    hidden: Number(cfg.hidden_size),
    layers: Number(cfg.depth),
    channels: Number(cfg.in_channels),
    intermediate: Number(cfg.intermediate_size),
    positionEmbeddings: Number(cfg.num_position_embeddings),
    deepstack: [],
  };
  if (
    (Array.isArray(cfg.deepstack_visual_indexes) &&
      cfg.deepstack_visual_indexes.length) ||
    Object.values(v).some(
      (n) => typeof n === "number" && (!Number.isSafeInteger(n) || n <= 0),
    )
  )
    return;
  return {
    family: "qwen35VL",
    category: "vl",
    inputs: ["image", "video"],
    outputs: ["text"],
    jointAV: false,
    gridMerger: true,
    visionEncoder: v,
    layout: {
      patch: v.patch,
      temporal: v.temporal,
      merge: v.merge,
      visionWidth: v.hidden,
      visionLayers: v.layers,
    },
    summary:
      "图像与采样视频帧经时空 patch 投影和视觉 Transformer 编码，相邻空间特征合并后写入语言序列的视觉占位符。",
  };
}
