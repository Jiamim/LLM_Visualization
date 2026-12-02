import type { LibraryEntry } from "./model-library";
import type { RawConfig } from "../lib/model";

const snapshots = import.meta.glob<RawConfig>("./official/*.json", { import: "default" });
const releases = [
  ["Thinking", "2f443cfc4c54b14a815c0e2bb9a9d6cbcd9a748b"],
  ["Instruct", "26291f793822fb6be9555850f06dfe95f2d7e695"],
] as const;

export const omniModels: LibraryEntry[] = releases.map(([variant, revision]) => {
  const name = `Qwen3-Omni-30B-A3B-${variant}`;
  const repo = `Qwen/${name}`;
  const factSheetUrl = `https://huggingface.co/${repo}/blob/${revision}/README.md`;
  const speech = variant === "Instruct";
  return {
    id: name.toLowerCase(),
    name,
    company: "Alibaba Cloud",
    releaseDate: "2025-09-22",
    factSheetUrl,
    sourceKind: "official",
    media: {inputs:["image","video","audio"],outputs:speech?["text","audio"]:["text"],jointAV:true,category:"omni"},
    technicalSummary: speech
      ? "Thinker 理解文本、图像、音频和视频。可选 Talker 逐帧生成 16 组语音编码，由 Code2Wav 转为波形。"
      : "视觉与音频特征按时间位置合并，48 层 Thinker 使用稀疏专家生成文本。",
    techniques: ["MoE", "DeepStack", "多模态 RoPE", ...(speech ? ["多码本语音生成"] : [])].map(
      (name) => ({ name, url: "https://arxiv.org/abs/2509.17765" }),
    ),
    attention: "GQA · interleaved MRoPE",
    decoder: "Sparse MoE",
    layerMix: "48 Thinker 层 · 每 token 选择 8 / 128 个专家",
    context: "65,536",
    modelType: "qwen3_omni_moe",
    aliases: ["Qwen Omni", "Qwen Omini", "Qwen3Omni", "通义千问", "多模态", "视频音轨"],
    variants: [
      {
        id: "official",
        label: "官方配置",
        repo,
        context: "65,536",
        configUrl: `https://huggingface.co/${repo}/blob/${revision}/config.json`,
        revision,
        loadConfig: snapshots[`./official/qwen3-omni-${variant.toLowerCase()}.json`],
      },
    ],
  };
});
