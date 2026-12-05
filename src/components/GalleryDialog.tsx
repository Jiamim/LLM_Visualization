import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  Boxes,
  Check,
  LoaderCircle,
  Search,
  Upload,
  X,
} from "lucide-react";
import {
  modelLibrary,
  modelLibraryCount,
  galleryModelCount,
  loadLibraryModel,
  matchesLibraryQuery,
  type ModelSelection,
  type ModelVariant,
  type LibraryEntry,
} from "../data/model-library";
import { gallerySnapshot } from "../data/gallery";
import { categoryNames, modalityNames } from "../lib/reference-multimodal";
import type { ModelConfig, Scenario } from "../lib/model";
import LibraryCachePreview from "./LibraryCachePreview";

function sourceLabel(entry: ModelVariant) {
  const note = entry.sourceNote ?? "";
  if (note.startsWith("技术报告派生")) return "技术报告派生";
  return /派生|基座|转换|derivative|base architecture|reference configuration|Architecture-derived|GGUF metadata|compatible variant/.test(
    note,
  )
    ? "基座 / 转换配置"
    : /mirror/.test(note)
      ? "公开镜像"
      : "公开配置";
}
export default function GalleryDialog({
  open,
  onClose,
  onLoad,
  onImport,
  selection,
  scenario,
}: {
  open: boolean;
  onClose: () => void;
  onLoad: (model: ModelConfig, name: string, source: string, selection: ModelSelection) => void;
  onImport: () => void;
  selection: ModelSelection | null;
  scenario: Scenario;
}) {
  const [variantIds, setVariantIds] = useState<Record<string, string>>(() =>
    selection ? { [selection.entryId]: selection.variantId } : {},
  );
  const dialog = useRef<HTMLDialogElement>(null),
    results = useRef<HTMLDivElement>(null),
    searchInput = useRef<HTMLInputElement>(null),
    generation = useRef(0);
  const [query, setQuery] = useState(""),
    [company, setCompany] = useState("all"),
    [kind, setKind] = useState("all"),
    [modality, setModality] = useState("all"),
    [releaseOrder, setReleaseOrder] = useState("newest"),
    [loading, setLoading] = useState<string | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    const element = dialog.current;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (open) {
      element?.showModal();
      searchInput.current?.focus({ preventScroll: true });
    } else {
      element?.close();
      generation.current++;
      setLoading(null);
    }
    return () => {
      generation.current++;
      element?.close();
      if (opener?.isConnected && !document.querySelector("dialog[open]"))
        opener.focus({ preventScroll: true });
    };
  }, [open]);
  const companies = useMemo(() => [...new Set(modelLibrary.map((m) => m.company))].sort(), []);
  const filtered = useMemo(
    () =>
      modelLibrary
        .filter(
          (m) =>
            matchesLibraryQuery(m, query) &&
            (modality === "all" ||
              (m.media &&
                (modality === "multimodal" ||
                  modality === m.media.category ||
                  (modality === "joint" && m.media.jointAV) ||
                  (modality === "speech" && m.media.outputs.includes("audio")) ||
                  (modality === "image-out" && m.media.outputs.includes("image")) ||
                  (modality === "video" && m.media.inputs.includes("video")) ||
                  (modality === "audio-in" && m.media.inputs.includes("audio"))))) &&
            (company === "all" || m.company === company) &&
            (kind === "all" ||
              (kind === "moe"
                ? /MoE|Sparse/.test(m.decoder)
                : kind === "hybrid"
                  ? /hybrid|Recurrent/.test(m.decoder) ||
                    /Mamba|Delta|KDA|Lightning|LIV|mLSTM|CCA/.test(m.layerMix)
                  : m.sourceKind === "gallery"
                    ? !/MoE|Sparse/.test(m.decoder)
                    : /Dense/.test(m.decoder))),
        )
        .sort((a, b) => {
          const dates = a.releaseDate.localeCompare(b.releaseDate);
          if (dates) return releaseOrder === "newest" ? -dates : dates;
          return a.name.localeCompare(b.name, "en", { numeric: true });
        }),
    [query, company, kind, modality, releaseOrder],
  );
  useEffect(() => {
    if (results.current) results.current.scrollTop = 0;
  }, [query, company, kind, modality, releaseOrder]);
  const select = async (entry: LibraryEntry, variant: ModelVariant) => {
    const id = ++generation.current;
    setLoading(entry.id);
    setError("");
    try {
      const chosen = { entryId: entry.id, variantId: variant.id };
      const { model, name, source } = await loadLibraryModel(chosen);
      if (id !== generation.current) return;
      onLoad(model, name, source, chosen);
      onClose();
    } catch (e) {
      if (id === generation.current) setError(e instanceof Error ? e.message : "加载失败");
    } finally {
      if (id === generation.current) setLoading(null);
    }
  };
  const hasFilters = !!query || company !== "all" || kind !== "all" || modality !== "all";
  const resetFilters = () => {
    setQuery("");
    setCompany("all");
    setKind("all");
    setModality("all");
    searchInput.current?.focus();
  };
  return (
    <dialog
      ref={dialog}
      className="gallery-dialog"
      aria-labelledby="gallery-title"
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
    >
      <div className="gallery-header">
        <span className="dialog-icon">
          <BookOpen size={24} />
        </span>
        <div>
          <span className="section-eyebrow">MODEL LIBRARY</span>
          <h2 id="gallery-title">
            全部模型 <span>{modelLibraryCount}</span>
          </h2>
        </div>
        <button className="icon-button" aria-label="关闭模型库" onClick={onClose}>
          <X size={20} />
        </button>
      </div>
      <p className="gallery-intro">
        {galleryModelCount} 个画廊模型，{modelLibraryCount - galleryModelCount} 个官方多模态模型。
        <a
          href="https://sebastianraschka.com/llm-architecture-gallery/"
          target="_blank"
          rel="noreferrer"
        >
          原始画廊
          <ArrowUpRight size={12} />
        </a>
      </p>
      <div className="gallery-filters">
        <label className="gallery-search">
          <Search size={17} />
          <input
            ref={searchInput}
            aria-label="搜索模型库"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                query.trim() &&
                filtered.length > 0 &&
                loading === null
              ) {
                e.preventDefault();
                const first = filtered[0];
                const chosenVariant =
                  first.variants.find((v) => v.id === variantIds[first.id]) ??
                  first.variants[0];
                void select(first, chosenVariant);
              }
            }}
            placeholder="搜索模型、机构或技术（回车直接加载首项）…"
          />
          {query && (
            <button
              className="search-clear"
              aria-label="清空搜索"
              onClick={() => {
                setQuery("");
                searchInput.current?.focus();
              }}
            >
              <X size={15} />
            </button>
          )}
        </label>
        <select aria-label="筛选机构" value={company} onChange={(e) => setCompany(e.target.value)}>
          <option value="all">全部机构</option>
          {companies.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select aria-label="筛选结构" value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="all">全部结构</option>
          <option value="moe">MoE</option>
          <option value="dense">Dense</option>
          <option value="hybrid">混合 / 递归</option>
        </select>
        <select
          aria-label="按发布日期排序"
          value={releaseOrder}
          onChange={(e) => setReleaseOrder(e.target.value)}
        >
          <option value="newest">最新发布优先</option>
          <option value="oldest">最早发布优先</option>
        </select>
        <select
          aria-label="筛选模态能力"
          value={modality}
          onChange={(e) => setModality(e.target.value)}
        >
          <option value="all">全部模态</option>
          <option value="multimodal">全部多模态</option>
          <option value="joint">音视频联合输入</option>
          <option value="omni">Omni 多模态</option>
          <option value="vl">视觉语言 VL</option>
          <option value="video">视频输入</option>
          <option value="audio-in">音频输入</option>
          <option value="speech">音频输出</option>
          <option value="image-out">图像输出</option>
        </select>
      </div>
      <div className="gallery-result-count">
        <span role="status" aria-live="polite">
          <strong>{filtered.length}</strong> / {modelLibraryCount} 个模型
        </span>
        {hasFilters && (
          <button className="filter-reset" onClick={resetFilters}>
            重置筛选
            <X size={12} />
          </button>
        )}
        {selection && filtered.some((m) => m.id === selection.entryId) && (
          <button
            className="filter-reset"
            onClick={() => {
              results.current
                ?.querySelector<HTMLElement>("[data-current]")
                ?.scrollIntoView({ block: "center", behavior: "smooth" });
            }}
          >
            定位当前模型
          </button>
        )}
        <span>画廊快照 {gallerySnapshot} · 按需载入配置</span>
      </div>
      {error && (
        <p role="alert" className="error-message">
          {error}
        </p>
      )}
      <div className="gallery-results" ref={results}>
        {filtered.length ? (
          filtered.map((entry) => {
            const variant =
              entry.variants.find((v) => v.id === variantIds[entry.id]) ?? entry.variants[0];
            const current = selection?.entryId === entry.id;
            const sameSelection = current && selection?.variantId === variant.id;
            const actionLabel = sameSelection ? "重新加载" : current ? "切换版本" : "加载模型";
            return (
              <article
                key={entry.id}
                className="gallery-card"
                data-gallery-id={entry.id}
                data-current={current || undefined}
              >
                <div className="gallery-card-top">
                  <span>{entry.company}</span>
                  {current && (
                    <span className="current-model-badge">
                      <Check size={11} />
                      当前模型
                    </span>
                  )}
                  <time
                    dateTime={entry.releaseDate}
                    title={
                      entry.dateKind === "hub-upload"
                        ? "可核对的 Hub 上传记录日期"
                        : entry.dateKind === "hub-created"
                          ? "Hugging Face 仓库创建日期"
                          : "发布日期"
                    }
                  >
                    {entry.releaseDate}{" "}
                    {entry.dateKind === "hub-upload"
                      ? "Hub 归档"
                      : entry.dateKind === "hub-created"
                        ? "建库"
                        : "发布"}
                  </time>
                </div>
                <h3>{entry.name}</h3>
                <p className="gallery-tech-summary">{entry.technicalSummary}</p>
                <ul className="gallery-techniques" aria-label="相关技术">
                  {entry.techniques.map((technique) => (
                    <li key={technique.name}>
                      <a href={technique.url} target="_blank" rel="noreferrer">
                        {technique.name}
                      </a>
                    </li>
                  ))}
                </ul>
                <p className="gallery-mix">{entry.layerMix}</p>
                <div className="gallery-tags">
                  <span>{entry.decoder}</span>
                  <span>
                    {variant.context === "未单独声明"
                      ? "上下文未单独声明"
                      : `${variant.context} context`}
                  </span>
                  {entry.media && (
                    <>
                      <span>{categoryNames[entry.media.category]}</span>
                      <span>
                        输入 · {entry.media.inputs.map((i) => modalityNames[i]).join(" / ")}
                      </span>
                      <span>
                        输出 · {entry.media.outputs.map((i) => modalityNames[i]).join(" / ")}
                      </span>
                      {entry.media.jointAV && <span>音视频联合</span>}
                    </>
                  )}
                  {entry.license && <span>许可 · {entry.license}</span>}
                </div>
                <p className="gallery-repo" title={variant.repo}>
                  <span className="gallery-source-kind">{sourceLabel(variant)}</span> {variant.repo}
                </p>
                <LibraryCachePreview
                  selection={{ entryId: entry.id, variantId: variant.id }}
                  scenario={scenario}
                />
                {entry.variants.length > 1 && (
                  <label className="model-variant-picker">
                    配置版本
                    <select
                      aria-label={`${entry.name} 配置版本`}
                      value={variant.id}
                      disabled={loading !== null}
                      onChange={(e) =>
                        setVariantIds((previous) => ({
                          ...previous,
                          [entry.id]: e.target.value,
                        }))
                      }
                    >
                      {entry.variants.map((v) => (
                        <option value={v.id} key={v.id}>
                          {v.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {variant.sourceNote && (
                  <p className="gallery-source-note" title={variant.sourceNote}>
                    {variant.sourceNote}
                  </p>
                )}
                <div className="gallery-card-actions">
                  <div className="gallery-source-links">
                    <a href={entry.factSheetUrl} target="_blank" rel="noreferrer">
                      {entry.sourceKind === "official" ? "官方模型卡" : "图鉴详情"}{" "}
                      <ArrowUpRight size={12} />
                    </a>
                    {entry.dateSource && (
                      <a href={entry.dateSource} target="_blank" rel="noreferrer">
                        发布记录
                      </a>
                    )}
                    <a href={variant.configUrl} target="_blank" rel="noreferrer">
                      配置来源 <ArrowUpRight size={12} />
                    </a>
                  </div>
                  <button
                    className="secondary-button"
                    disabled={loading !== null}
                    onClick={() => void select(entry, variant)}
                    aria-label={`${actionLabel}：${entry.name}${entry.variants.length > 1 ? ` · ${variant.label}` : ""}`}
                  >
                    {loading === entry.id ? (
                      <LoaderCircle className="spin" size={14} />
                    ) : (
                      <Boxes size={14} />
                    )}
                    {actionLabel}
                  </button>
                </div>
              </article>
            );
          })
        ) : (
          <div className="gallery-empty">
            <Search size={28} />
            <p>没有匹配的模型，请尝试其他名称或取消筛选。</p>
            <button className="secondary-button" onClick={resetFilters}>
              清除条件，查看全部
            </button>
          </div>
        )}
      </div>
      <div className="gallery-footer">
        <span>
          <Check size={13} />
          按需读取配置，无需下载权重
        </span>
        <button className="secondary-button" onClick={onImport}>
          <Upload size={14} />
          导入自定义配置
        </button>
      </div>
    </dialog>
  );
}
