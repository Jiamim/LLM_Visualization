import galleryModalities from "./gallery-modalities.json";
import manifest from "./multimodal-manifest.json";
import type { LibraryEntry, ModelVariant } from "./model-library";
import type { RawConfig } from "../lib/model";
import { categoryNames, type MediaProfile } from "../lib/reference-multimodal";

const snapshots = import.meta.glob<RawConfig>("./multimodal/*.json", { import: "default" });
interface PublishedModel extends MediaProfile {
  fingerprint: string;
  id: string;
  name: string;
  repo: string;
  company: string;
  date: string;
  dateKind: string;
  revision: string;
  modelCard: string;
  configUrl: string;
  configPath: string;
  license: string | string[] | null;
  backbone: string;
  layers: number | null;
  hidden: number | null;
  heads: number | null;
  context: number | null;
  experts: number | null;
  sourceNote?: string;
  backboneFields?: RawConfig;
  auxiliarySources?: string[];
  techniques: string[];
  dateSource?: string;
}

export const multimodalModels: LibraryEntry[] = (manifest as PublishedModel[]).map((row) => {
  const { inputs, outputs, jointAV, category, family, summary, layout } = row;
  const media: MediaProfile = {
    inputs,
    outputs,
    jointAV,
    category,
    family,
    summary,
    layout,
    crossAttention: row.backbone === "mllama_text_model" || row.backbone === "idefics",
    deepstack: row.deepstack,
    generation: row.generation,
    gridMerger:
      ["qwen2VL", "qwen25VL", "qwen3VL", "q25omni"].includes(family) &&
      Boolean(layout.merge && layout.temporal),
  };
  const techniques: LibraryEntry["techniques"] = (
    row.techniques.length ? row.techniques : [categoryNames[category]]
  ).map((name) => ({ name, url: row.modelCard }));
  if (row.experts) techniques.push({ name: "MoE", url: row.configUrl });
  if (row.auxiliarySources?.length)
    techniques.push(...row.auxiliarySources.map((url, i) => ({ name: `参考配置 ${i + 1}`, url })));
  const context = row.context ? row.context.toLocaleString("en-US") : "未单独声明";
  const variant: ModelVariant = {
    id: "official",
    label: "公开配置",
    repo: row.repo,
    revision: row.revision,
    context,
    configUrl: row.configUrl,
    sourceNote: row.sourceNote,
    backboneFields: row.backboneFields,
    auxiliarySources: row.auxiliarySources,
    loadConfig: snapshots[`./multimodal/${row.configPath}`],
  };
  return {
    id: row.id,
    name: row.name,
    company: row.company,
    releaseDate: row.date,
    dateKind: row.dateKind,
    dateSource: row.dateSource,
    sourceKind: "official",
    factSheetUrl: row.modelCard,
    technicalSummary: row.summary,
    techniques,
    media,
    mediaProfile: media,
    license: Array.isArray(row.license) ? row.license.join(", ") : (row.license ?? undefined),
    attention: row.backbone,
    decoder: row.experts ? "Sparse MoE" : row.layers ? "Dense" : "未披露",
    layerMix: [
      row.layers && `${row.layers} 层`,
      row.hidden && `隐藏维度 ${row.hidden.toLocaleString("en-US")}`,
      row.heads && `${row.heads} 个查询头`,
      row.experts && `${row.experts} 个路由专家`,
    ]
      .filter(Boolean)
      .join(" · "),
    context,
    modelType: row.backbone,
    aliases: [row.repo],
    variants: [variant],
  };
});

// Capabilities conservatively recorded against the existing pinned gallery snapshots.
export const galleryMedia = galleryModalities as Record<string, NonNullable<LibraryEntry["media"]>>;

function canonical(value: unknown): string {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value && typeof value === "object") {
    const obj = value as RawConfig;
    return (
      "{" +
      Object.keys(obj)
        .sort()
        .map((k) => JSON.stringify(k) + ":" + canonical(obj[k]))
        .join(",") +
      "}"
    );
  }
  return JSON.stringify(value);
}

// The short hash only selects candidates. Require exact config equality before
// attaching checkpoint-specific media capabilities or inferring a base config.
export async function matchMultimodalSnapshot(
  raw: RawConfig,
  repo?: string,
): Promise<LibraryEntry | undefined> {
  const key = canonical(raw);
  let hash = 2166136261;
  for (let i = 0; i < key.length; i++) hash = Math.imul(hash ^ key.charCodeAt(i), 16777619);
  const fingerprint = (hash >>> 0).toString(16);
  const candidates = manifest.filter(
    (r) => r.fingerprint === fingerprint && (!repo || r.repo.toLowerCase() === repo.toLowerCase()),
  );
  for (const row of candidates) {
    // Captioner and Thinking share a config. A repo-less import cannot identify
    // an audio-captioning checkpoint from the geometry alone.
    if (!repo && row.family === "q3caption") continue;
    const entry = multimodalModels.find((m) => m.id === row.id)!;
    const snapshot = await entry.variants[0].loadConfig!();
    if (canonical(snapshot) === key) return entry;
  }
  return undefined;
}
