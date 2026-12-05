import type { ModuleData, ModuleNode, View } from "./graph";
import type { ModelConfig, Tensor } from "./model";
import { formatNumber } from "./model";

const pureOps = new Set([
  "q-reshape",
  "k-reshape",
  "v-reshape",
  "k-repeat",
  "v-repeat",
  "merge-heads",
  "k-rope",
  "q-rope",
  "merge",
  "media-fusion",
  "pixel-unshuffle",
  "vision-pool",
  "vision-valid",
  "vision-merge",
  "image-merge",
  "activation",
  "multiply",
  "softmax",
  "softmax-values",
  "weighted-values",
  "ple-slice",
  "ple-combine",
  "ple-multiply",
  "no-ffn",
  "deepstack-add",
  "cache-summary",
  "k-cache",
  "v-cache",
  "kv-cache",
]);

function tensorContract(tensors: Tensor[]) {
  return tensors
    .map((t) => `${t.name} [${t.shape.join(", ")}] · ${t.dtype}`)
    .join(" / ");
}

/** Finalise only missing information; adapter-supplied formulas, counts and dimensions take precedence. */
export function completeModuleDetails(
  node: ModuleNode,
  m: ModelConfig,
  view: View,
) {
  const d = node.data;
  if (d.frame) return;
  const boundary =
    d.category === "input" &&
    d.inputs.length === 0 &&
    d.outputs.length > 0 &&
    !d.drill;
  const inactiveScope =
    node.id === "scope" ||
    node.id === "external-audio" ||
    node.id === "external-vision";
  if (
    !d.params &&
    (boundary ||
      pureOps.has(node.id) ||
      (d.residual &&
        d.title.includes("Residual") &&
        !/mHC|Special/.test(d.title)))
  )
    d.parameterStatus = "known";

  if (!d.formula) {
    if (node.id === "embedding")
      d.formula = m.deepseek?.vision
        ? "hidden = replace_image_slots(W_embed[input_ids], image_features, if enabled)"
        : m.catalog && m.catalog.embeddingScale !== 1
          ? `embedding = ${m.catalog.embeddingScale} × W_embed[input_ids]`
          : "embedding = W_embed[input_ids]";
    else if (
      node.id === "lm-head" &&
      d.outputs[0]?.name === "logits" &&
      !m.gemma
    ) {
      const outScale =
        typeof m.catalog?.text.output_multiplier_scale === "number" &&
        m.catalog.text.output_multiplier_scale !== 1
          ? `${m.catalog.text.output_multiplier_scale} × `
          : "";
      d.formula = m.catalog?.softcap
        ? `logits = cap × tanh(${outScale}Linear(hidden) / cap)`
        : `logits = ${outScale}Linear(hidden)`;
    }
    else if (boundary)
      d.formula = `输入边界 → ${d.outputs.map((t) => t.name).join(", ")}`;
    else if (
      d.title === "RMSNorm" &&
      d.parameterStatus !== "unknown" &&
      d.params > 0
    )
      d.formula = "y = RMSNorm(x; weight, ε)";
    else if (node.id === "down-proj")
      d.formula = "y = Linear_down(intermediate)";
    else if (node.id === "router") d.formula = "scores = router(hidden)";
    else if (node.id === "dispatch")
      d.formula = "slots = dispatch(hidden, selected_experts)";
  }
  // Preserve the operation description for equations with no documented scalar formula.
  // Explicit interfaces also remain visible on nodes without an internal implementation.
  if (!d.description) {
    if (d.formula) d.description = `${d.title} 按下列计算表达式处理当前输入。`;
    else if (d.linear)
      d.description = `将特征从 ${d.linear.input} 维映射到 ${d.linear.output} 维。`;
    else if (d.outputs.length)
      d.description = `该模块提供 ${d.outputs.map((t) => t.name).join("、")}，供下游使用。`;
    else d.description = `${d.title} 的公开配置与作用见下方模块配置。`;
  }

  const extra: [string, string][] = [];
  if (d.inactiveReason) extra.push(["当前场景", d.inactiveReason]);
  if (inactiveScope)
    extra.push(["统计范围", "主干之外的可选组件，参数未纳入语言主干小计。"]);
  if (d.linear)
    extra.push([
      "投影输入 / 输出宽度",
      `${formatNumber(d.linear.input)} → ${formatNumber(d.linear.output)}`,
    ]);
  if (
    d.attention &&
    ![
      "delta",
      "kda",
      "lightning",
      "mamba",
      "mamba3",
      "mlstm",
      "conv",
      "ffn",
    ].includes(m.catalog?.profiles[d.layerIndex ?? 0]?.kind ?? "")
  ) {
    extra.push(
      [
        "查询 / 可见键长度",
        `${d.attention.queryLength} / ${d.attention.keyLength}`,
      ],
      ["查询 / KV 头", `${d.attention.heads} / ${d.attention.kvHeads}`],
    );
  }
  if (node.id === "embedding" && m.vocab > 0 && d.params === m.vocab * m.hidden)
    extra.push([
      "嵌入表权重",
      `${formatNumber(m.vocab)} × ${formatNumber(m.hidden)}`,
    ]);
  if (node.id === "lm-head" && d.params > 0 && m.tiedEmbeddings)
    extra.push(["权重共享", "与词嵌入共用权重，模型合计只计一次。"]);
  if (
    view === "mlp" &&
    m.catalog &&
    ["router", "experts", "dispatch", "combine", "shared-expert"].includes(
      node.id,
    )
  ) {
    const p = m.catalog.profiles[d.layerIndex ?? 0];
    if (p?.moe)
      extra.push(["专家总数 / 每 token 选用", `${p.experts} / ${p.topK}`]);
  }
  if (d.inputs.length) extra.push(["输入接口", tensorContract(d.inputs)]);
  if (d.outputs.length) extra.push(["输出接口", tensorContract(d.outputs)]);
  const keys = new Set(d.details.map(([key]) => key));
  d.details.push(...extra.filter(([key]) => !keys.has(key)));
}

export function parameterSummary(d: ModuleData): {
  label: string;
  value: string;
  note: string;
} {
  if (d.parameterStatus === "unknown")
    return {
      label: "模块参数量",
      value: "未单独核算",
      note: "当前适配器没有此节点的独立权重计数；若有上级小计，请按上级统计范围读取。",
    };
  if (d.params === 0)
    return {
      label: "独立参数量",
      value: "0",
      note: "本步没有单独计入的可训练权重。",
    };
  return {
    label:
      d.parameterStatus === "estimated"
        ? "模块参数量 · 结构估算"
        : "模块参数量",
    value: formatNumber(d.params),
    note: d.drill
      ? "该数值是模块小计；展开后的子节点属于同一统计范围。"
      : "按逻辑权重元素数计。",
  };
}
