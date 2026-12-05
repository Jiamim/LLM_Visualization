import type { MediaProfile } from "./reference-multimodal";
import type { ModelConfig, Scenario, Tensor } from "./model";

// MiniMax M4 report §§2.1–2.2 and 4.2, equations 1–8. This adapter
// describes the published architecture before a checkpoint config is available.
export const m4Report =
  "https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf";
export const msa2 = {
  indexHeads: 16,
  indexDim: 128,
  rotaryDim: 64,
  pool: 4,
  block: 16,
  topK: 128,
  lookahead: 2,
} as const;
export const m4Media: MediaProfile = {
  family: "minimaxM4",
  category: "vl",
  inputs: ["image", "video"],
  outputs: ["text"],
  jointAV: false,
  gridMerger: true,
  layout: {
    visionLayers: 32,
    visionWidth: 1280,
    patch: 14,
    temporal: 2,
    merge: 2,
  },
  summary:
    "32 层 MiniMax ViT 使用分段双向注意力和三轴 RoPE。视频两帧一组，视觉特征经过两级 GELU MLP 合并后填入语言主干的视觉位置。",
};
export function msa2Weights(m: ModelConfig) {
  const q = m.hidden * m.heads * m.headDim;
  const sharedKV = m.hidden * m.headDim;
  const index =
    m.hidden * (msa2.indexHeads + 1) * msa2.indexDim + msa2.indexDim;
  const out = m.heads * (m.headDim - msa2.rotaryDim) * m.hidden;
  return { q, sharedKV, index, out, total: q + sharedKV + index + out };
}
export function msa2Cache(m: ModelConfig, s: Scenario): Tensor[] {
  const length = s.past + s.sequence;
  return [
    {
      name: "shared_KV",
      shape: [s.batch, length, m.headDim],
      symbols: ["B", "Tcache", "D"],
      dtype: s.dtype,
      note: "主分支每个位置保存一份共享向量，值直接读取其中未旋转的 192 维。",
    },
    {
      name: "pooled_index_keys",
      shape: [s.batch, Math.floor(length / msa2.pool), msa2.indexDim],
      symbols: ["B", "Npool", "Di"],
      dtype: s.dtype,
      note: "只计当前连续文档内已完成的四位置池化组；不足一组的临时缓冲不在小计内。",
    },
  ];
}
