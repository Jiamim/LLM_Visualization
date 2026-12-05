import {
  galleryModels,
  galleryTechniqueUrls,
  loadGalleryModel,
  type GalleryEntry,
} from "./gallery";
import { presets } from "./presets";
import { normalizeConfig, type ModelConfig, type RawConfig } from "../lib/model";
import { omniModels } from "./omni-models";
import { galleryMedia, multimodalModels } from "./multimodal-models";
import { referenceModel, categoryNames, modalityNames, type MediaProfile } from "../lib/reference-multimodal";

import type { ModelSelection } from "./model-library-info";
export {
  modelLibraryCount,
  galleryModelCount,
  initialSelection,
  type ModelSelection,
} from "./model-library-info";
export interface ModelVariant {
  id: string;
  label: string;
  repo: string;
  configUrl: string;
  sourceNote?: string;
  presetId?: string;
  galleryEntry?: GalleryEntry;
  loadConfig?: () => Promise<RawConfig>;
  revision?: string;
  backboneFields?: RawConfig;
  auxiliarySources?: string[];
  context: string;
}
export interface LibraryEntry {
  id: string;
  name: string;
  company: string;
  releaseDate: string;
  factSheetUrl: string;
  sourceKind: "gallery" | "official";
  dateKind?: string;
  dateSource?: string;
  license?: string;
  media?: Pick<MediaProfile,"inputs"|"outputs"|"jointAV"|"category">;
  mediaProfile?: MediaProfile;
  technicalSummary: string;
  techniques: { name: string; url: string }[];
  attention: string;
  decoder: string;
  layerMix: string;
  context: string;
  modelType: string;
  aliases: string[];
  variants: ModelVariant[];
}

/** Canonical cards are gallery identities, never guessed from model family/size. */
function createLibrary(): LibraryEntry[] {
  const entries: LibraryEntry[] = galleryModels.map((entry) => ({
    id: entry.id,
    name: entry.name,
    company: entry.company,
    releaseDate: entry.releaseDate,
    factSheetUrl: entry.factSheetUrl,
    sourceKind: "gallery",
    media: galleryMedia[entry.id],
    technicalSummary: entry.technicalSummary,
    techniques: entry.techniques.map((name) => ({
      name,
      url: galleryTechniqueUrls[name],
    })),
    attention: entry.attention,
    decoder: entry.decoder,
    layerMix: entry.layerMix,
    context: entry.context,
    modelType: entry.modelType ?? "",
    aliases: [entry.id, entry.repo ?? ""],
    variants: [
      {
        id: "gallery",
        label: entry.id === "qwen3-0-6b" ? "Base" : "公开配置",
        repo: entry.repo ?? entry.name,
        configUrl: entry.configUrl ?? entry.gallery,
        sourceNote: entry.sourceNote,
        galleryEntry: entry,
        context: entry.context,
      },
    ],
  }));
  for (const preset of presets) {
    // Repository identity also catches future duplicates without adding mappings.
    const existing = entries.find(
      (entry) =>
        entry.id === preset.galleryId ||
        entry.variants.some(
          (v) => v.repo.toLowerCase() === preset.repo.toLowerCase(),
        ),
    );
    if (existing) {
      existing.aliases.push(preset.id, preset.name, preset.repo);
      const sameRepo = existing.variants.find(
        (v) => v.repo.toLowerCase() === preset.repo.toLowerCase(),
      );
      if (!sameRepo)
        existing.variants.push({
          id: preset.id,
          label: preset.variantLabel ?? preset.repo.split("/")[1],
          repo: preset.repo,
          configUrl: `https://huggingface.co/${preset.repo}/blob/main/config.json`,
          presetId: preset.id,
          context: Number(preset.raw.max_position_embeddings).toLocaleString(
            "en-US",
          ),
        });
      continue;
    }
    throw new Error(`Missing gallery identity for ${preset.id}`);
  }
  return [...entries, ...omniModels, ...multimodalModels];
}

export const modelLibrary = createLibrary();

export function selectionForPreset(presetId: string): ModelSelection {
  const preset = presets.find((p) => p.id === presetId);
  if (!preset) throw new Error("未知模型配置。");
  const entry = modelLibrary.find(
    (e) =>
      e.id === preset.galleryId ||
      e.variants.some(
        (v) => v.repo.toLowerCase() === preset.repo.toLowerCase(),
      ),
  );
  const variant = entry?.variants.find(
    (v) =>
      v.presetId === presetId ||
      v.repo.toLowerCase() === preset.repo.toLowerCase(),
  );
  if (!entry || !variant) throw new Error("此模型配置未登记。");
  return { entryId: entry.id, variantId: variant.id };
}

const loadedModels = new Map<
  string,
  Promise<{ model: ModelConfig; name: string; source: string }>
>();

export function loadLibraryModel(
  selection: ModelSelection,
): Promise<{ model: ModelConfig; name: string; source: string }> {
  const cacheKey = `${selection.entryId}/${selection.variantId}`;
  const cached = loadedModels.get(cacheKey);
  if (cached) return cached;
  const pending = (async () => {
    const entry = modelLibrary.find((e) => e.id === selection.entryId),
      variant = entry?.variants.find((v) => v.id === selection.variantId);
    if (!entry || !variant) throw new Error("此模型或配置版本不存在。");
    if (variant.loadConfig) {
      const raw = await variant.loadConfig();
      const model = entry.mediaProfile
        ? referenceModel(raw, entry.mediaProfile, variant.backboneFields)
        : normalizeConfig(raw);
      model.officialSource = {
        url: entry.factSheetUrl,
        configUrl: variant.configUrl,
        revision: variant.revision!,
        ...(variant.sourceNote ? { note: variant.sourceNote } : {}),
        ...(variant.auxiliarySources?.length
          ? { references: variant.auxiliarySources }
          : {}),
      };
      if (variant.sourceNote) model.warnings.unshift(variant.sourceNote);
      return { model, name: entry.name, source: variant.repo };
    }
    if (variant.galleryEntry)
      return {
        model: await loadGalleryModel(variant.galleryEntry),
        name: entry.name,
        source: variant.repo,
      };
    const preset = presets.find((p) => p.id === variant.presetId);
    if (!preset) throw new Error("模型配置快照缺失。");
    return {
      model: normalizeConfig(preset.raw),
      name: `${entry.name} · ${variant.label}`,
      source: variant.repo,
    };
  })();
  pending.catch(() => loadedModels.delete(cacheKey));
  loadedModels.set(cacheKey, pending);
  return pending;
}

// Ignore separators and letter case, but keep decimals and complete numbers:
// 20B must not match 120B, and Qwen3 must not become Qwen3.8.
const searchTokens = (value: string) =>
  value
    .normalize("NFKC")
    .toLowerCase()
    .match(/\p{L}+|\d+(?:\.\d+)*/gu) ?? [];

const indexedFieldsCache = new WeakMap<LibraryEntry, string[]>();
function entrySearchFields(entry: LibraryEntry): string[] {
  let fields = indexedFieldsCache.get(entry);
  if (!fields) {
    fields = [
      entry.name,
      entry.company,
      entry.attention,
      entry.layerMix,
      entry.technicalSummary,
      ...entry.techniques.map((technique) => technique.name),
      entry.decoder,
      entry.modelType,
      ...(entry.media
        ? [
            categoryNames[entry.media.category],
            ...entry.media.inputs.map((i) => modalityNames[i]),
            ...(entry.media.jointAV ? ["原生音视频", "音视频联合"] : []),
          ]
        : []),
      ...entry.aliases.filter((alias) => alias !== entry.id),
      ...entry.variants.flatMap((v) => [v.repo, v.label]),
    ].map((value) => searchTokens(value).join(" "));
    indexedFieldsCache.set(entry, fields);
  }
  return fields;
}

let cachedQueryRaw = "";
let cachedQuerySlug = "";
let cachedQueryPatterns: RegExp[] = [];
function compiledQuery(query: string) {
  if (query === cachedQueryRaw) {
    return { slug: cachedQuerySlug, patterns: cachedQueryPatterns };
  }
  cachedQueryRaw = query;
  cachedQuerySlug = query.normalize("NFKC").trim().toLowerCase();
  cachedQueryPatterns = !cachedQuerySlug
    ? []
    : query
        .trim()
        .split(/\s+/)
        .map(searchTokens)
        .filter((tokens) => tokens.length > 0)
        .map(
          (tokens) =>
            new RegExp(
              tokens
                .map((token) =>
                  /^\d/.test(token)
                    ? `(?<![\\d.])${token.replace(/\./g, "\\.")}(?![\\d.])`
                    : token,
                )
                .join("\\s*"),
              "u",
            ),
        );
  return { slug: cachedQuerySlug, patterns: cachedQueryPatterns };
}

export function matchesLibraryQuery(
  entry: LibraryEntry,
  query: string,
): boolean {
  const { slug, patterns } = compiledQuery(query);
  if (!slug) return true;
  if (slug === entry.id) return true;
  if (!patterns.length) return true;
  // Slugs flatten decimal versions (3.8 -> 3-8), so only match a slug exactly.
  const fields = entrySearchFields(entry);
  return patterns.every((pattern) =>
    fields.some((field) => pattern.test(field)),
  );
}
