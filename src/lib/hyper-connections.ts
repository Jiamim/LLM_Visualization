import type { ModelConfig } from "./model";
import type { ModuleData } from "./graph";

export type Calculation = NonNullable<ModuleData["calculation"]>;
type Kind =
  | "ihc"
  | "deepseek"
  | "single-pass"
  | "motif"
  | "mhc"
  | "gated"
  | "hc";

export function hyperKind(m: ModelConfig): Kind | undefined {
  if (m.deepseek) return "single-pass";
  const a = m.catalog;
  if (!a || a.hc <= 1) return;
  if (a.text.enable_ihc === true) return "ihc";
  if (a.type === "deepseek_v4") return "deepseek";
  if (a.type === "Motif" && a.text.mhc_enabled === true) return "motif";
  if (a.type === "qwen4_exp_text" && Number(a.text.hc_lowrank) > 0)
    return "gated";
  if (
    a.text.mhc === true ||
    a.text.mhc_enabled === true ||
    (a.type === "ernie5_5_moe" && a.text.enable_hyper_connections === true)
  )
    return "mhc";
  return "hc";
}
export function hyperName(kind: Kind) {
  return kind === "ihc"
    ? "iHC"
    : kind === "gated"
      ? "Gated Residual"
      : kind === "hc"
        ? "Hyper-Connections"
        : "mHC";
}

const dsSource =
  "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py";
function reference(m: ModelConfig, kind: Kind): Calculation["reference"] {
  if (kind === "single-pass")
    return { label: "DeepSeek V4.1 · Block.forward / hc_mixes", url: dsSource };
  if (kind === "ihc") {
    const name = m.catalog?.type === "hy_v4_flash" ? "hy_v4_flash" : "hy_v4";
    return {
      label: "Hy4 · HyperConnection.forward",
      url: `https://github.com/huggingface/transformers/blob/0522432a32b2e89b0020fe28e8ffed350992b561/src/transformers/models/${name}/modeling_${name}.py`,
    };
  }
  if (kind === "motif")
    return {
      label: "Motif · MHCLayer",
      url: "https://huggingface.co/Motif-Technologies/Motif-3-Beta/blob/ad36ceadd3cadb3629e5d91da4ee85c1650f37ac/modeling_motif.py",
    };
  if (kind === "deepseek")
    return {
      label: "DeepSeek V4 · hc_pre / hc_post",
      url:
        m.gallery?.id === "deepseek-v4-flash"
          ? "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py"
          : "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py",
    };
  if (kind === "gated")
    return {
      label: "Qwen3.8 技术报告 §2.2，式 30–34",
      url: "https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf",
    };
  if (kind === "mhc")
    return { label: "mHC 方法论文", url: "https://arxiv.org/abs/2512.24880" };
}

type Role = "read" | "write" | "expand" | "collapse" | "collapseNorm";
export function hyperCalculation(
  m: ModelConfig,
  kind: Kind,
  role: Role,
  ffn = false,
): Calculation {
  const c = m.deepseek?.hc ?? m.catalog!.hc,
    h = m.hidden,
    flat = c * h;
  const cfg = m.deepseek?.text ?? m.catalog!.text;
  const meta = { reference: reference(m, kind) };
  const steps: Calculation["steps"] = [];
  const sub = ffn ? "前馈" : "注意力";
  if (role === "expand") {
    steps.push([
      "建立并行残差流",
      `对每个 token，把一个 ${h} 维表示拓展为 ${c} 条残差流，后续各路可以有不同的更新。`,
      "Xᵢ = embedding，i = 1…C",
    ]);
    if (kind === "single-pass")
      steps.push([
        "初始化第一组读取门",
        "从第 1 路读入第一个注意力子层。其余入口门值为 0。",
        "p₀ = [1, 0, …, 0]",
      ]);
    if (kind !== "hc") {
      const identity = kind === "ihc" || kind === "gated";
      steps.push([
        "两路标量示例",
        identity
          ? "每路只看一个通道，旧值为 [2, 6]，子层输出为 4，写入门为 [0.5, 1]。逐路保留旧值后写入。"
          : "取两路旧值 [2, 6]。每个目标流保留自身的 75%，从另一路读 25%，再用门 [0.5, 1] 写入子层输出 4。",
        identity
          ? "[2 + 0.5 × 4, 6 + 1 × 4] = [4, 10]"
          : "混合旁路 = [3, 5]\n[3 + 0.5 × 4, 5 + 1 × 4] = [5, 9]",
      ]);
    }
    return { ...meta, steps };
  }
  if (role === "collapse" || role === "collapseNorm") {
    if (kind === "single-pass")
      steps.push([
        "取最后一组门",
        "最后一个前馈子层传出 p，用它沿流轴加权求和。",
        "u = Σᵢ pᵢ Xᵢ",
      ]);
    else if (kind === "motif")
      steps.push([
        "对残差流取平均",
        `对 ${c} 条流沿流轴求算术平均，再送入最终归一化。`,
        "u = meanᵢ(Xᵢ)",
      ]);
    else if (kind === "ihc" || kind === "deepseek")
      steps.push(
        [
          "生成输出端读取门",
          "展平各路，按整条向量的 RMS 缩放投影。输出端有独立的投影、比例和偏置。",
          "p = sigmoid(s · Whead · vec(X) / RMS(vec(X)) + b) + εhc",
        ],
        ["合为一个隐藏向量", "在每个位置用 p 对各路求和。", "u = Σᵢ pᵢ Xᵢ"],
      );
    else
      steps.push([
        "汇合输出接口",
        `从每个 token 的 ${c} 路残差状态得到一个 ${h} 维语言表示。当前资料只确定该接口的形状。`,
      ]);
    if (role === "collapseNorm")
      steps.push([
        "归一化并缩放",
        "沿隐藏轴计算均方根，再用最终归一化的增益逐通道缩放。",
        "y = γ ⊙ u / √(mean(u²) + ε)",
      ]);
    return { ...meta, steps };
  }
  if (role === "write") {
    steps.push([
      "保留子层输入",
      `Xᵢ 表示进入本次${sub}前的第 i 条残差流，y 是该子层对一个 token 的输出，宽度为 ${h}。`,
    ]);
    if (kind === "ihc" || kind === "gated") {
      steps.push([
        "逐路写回",
        "每路保留自己的旧值。将同一个 y 乘以该路写入门，再逐元素相加。",
        "X′ⱼ = Xⱼ + postⱼ · y",
      ]);
    } else if (kind === "hc") {
      steps.push([
        "更新残差状态",
        "将子层输出与原有的多路状态合并，保留流轴。该配置未给出混合函数。",
      ]);
    } else {
      const term =
        kind === "deepseek" || kind === "single-pass" ? "Cᵢⱼ" : "Mⱼᵢ";
      steps.push(
        [
          "混合旁路",
          `对每个隐藏通道，把所有来源流的值按发往目标流 j 的系数相加。`,
          `rⱼ = Σᵢ ${term} · Xᵢ`,
        ],
        [
          "注入子层输出",
          "用写入门缩放 y，再与该路的混合旁路相加。",
          "X′ⱼ = rⱼ + postⱼ · y",
        ],
      );
    }
    if (kind === "single-pass")
      steps.push([
        "传给下一个子层",
        ffn
          ? "本次 FFN 生成的 pre 供下一层读取。"
          : "本次注意力生成的 pre 供本层 FFN 读取。",
      ]);
    return { ...meta, steps };
  }
  if (kind === "gated") {
    steps.push(
      [
        "逐路归一化",
        `每路有自己的 ${h} 个增益 γᵢ。C = ${c}。`,
        "Uᵢ = RMSNorm(Xᵢ, γᵢ)",
      ],
      [
        "低秩预测逐通道读取门",
        `将各路展平，用秩 ${cfg.hc_lowrank} 的瓶颈计算每路每个通道的门值。`,
        "G = reshape(sigmoid(Wup · SiLU(Wdown · vec(U) / C)))",
      ],
      [
        "读取与写入门",
        "门控后的各路取平均送入子层，写入门由另一投影生成，每路是一个标量。",
        "u = Σᵢ(Gᵢ ⊙ Uᵢ) / C\npost = 2 sigmoid(Wwrite · vec(U) / C)",
      ],
    );
  } else if (
    kind === "ihc" ||
    kind === "deepseek" ||
    kind === "single-pass" ||
    kind === "motif"
  ) {
    const motif = kind === "motif",
      identity = kind === "ihc",
      n = identity ? 2 * c : 2 * c + c * c;
    const eps = cfg.hc_eps ?? 1e-6;
    steps.push([
      "为每个 token 生成门控分数",
      `把 ${c} × ${h} 的状态展平。归一化覆盖全部 ${flat} 个元素。${motif ? "三组独立投影生成读门、写门和混合矩阵。" : `一次 FP32 线性投影产生 ${n} 个数。`}`,
      motif
        ? "u = RMSNorm(vec(X), γ)\nzp = Wp u, zw = Ww u, Zr = Wr u"
        : `z = W · vec(X) / √(mean(vec(X)²) + ${m.normEps})`,
    ]);
    steps.push([
      "划分读取门和写入门",
      `前后两组各有 ${c} 个门值。σ 是逐元素 sigmoid；s 是每组的可学习比例，b 是各分量的偏置。`,
      motif
        ? `pre = σ(clamp(s₁ zp + b₁, −10, 10))\npost = ${1 + Number(cfg.mhc_h_post_alpha_end ?? 0)} · σ(clamp(s₂ zw + b₂, −10, 10))`
        : `pre = σ(s₁ zp + b₁) + ${eps}\npost = ${identity ? (cfg.hc_magnitude ?? 2) : 2} · σ(s₂ zw + b₂)${identity ? " + " + eps : ""}`,
    ]);
    if (!identity) {
      steps.push([
        "Sinkhorn 行列归一化",
        `把余下 ${c * c} 个数还原为 ${c} × ${c}。使用配置的 ${m.deepseek?.hcIterations ?? cfg.hc_sinkhorn_iters ?? cfg.mhc_sinkhorn_iters ?? 20} 次迭代，使行和与列和趋近 1。`,
        motif
          ? "A = exp(clamp(s₃ Zr + b₃, −20, 20))\n反复按行、按列除以各自的和（下限 1e−8）"
          : "A = softmax_rows(s₃ Zr + b₃) + εhc\n先除以各列和 + εhc，后续每轮依次按行和列归一化",
      ]);
    }
    steps.push([
      "读取子层输入",
      kind === "single-pass"
        ? ffn
          ? "使用本层注意力传来的读取门。当前算出的 pre 留给下一层。"
          : "使用上一个子层传来的读取门。当前算出的 pre 留给本层前馈。"
        : `将本次读取门乘到各路隐藏向量，并沿 ${c} 路求和，送入${sub}。`,
      kind === "single-pass" ? "u = Σᵢ previous_preᵢ · Xᵢ" : "u = Σᵢ preᵢ · Xᵢ",
    ]);
    if (kind === "ihc")
      steps.push([
        "两路标量示例",
        "每路只看一个通道。取读门 [0.25, 0.75] 和两路输入 [2, 6]，读出的结果再交给子层。",
        "u = 0.25 × 2 + 0.75 × 6 = 5",
      ]);
  } else if (kind === "mhc") {
    steps.push(
      [
        "控制三组系数",
        `每个位置从 ${c} 路输入取得读取门、写入门和一个 ${c} × ${c} 的残差混合矩阵。`,
      ],
      [
        "约束残差混合",
        "对非负矩阵交替做行归一化和列归一化，使两个方向的权重和都趋近 1。",
        typeof (cfg.hc_sinkhorn_iters ?? cfg.mhc_sinkhorn_iters) === "number"
          ? `M = Sinkhorn(logits)，迭代 ${cfg.hc_sinkhorn_iters ?? cfg.mhc_sinkhorn_iters} 次`
          : "M = Sinkhorn(logits)",
      ],
      ["送入子层", "沿流轴作加权求和，得到单个隐藏向量。", "u = Σᵢ preᵢ · Xᵢ"],
    );
    return {
      ...meta,
      steps,
      scope:
        "展示 mHC 方法与本配置的流数和迭代数。逐项门偏置与专用内核细节未单列。",
    };
  } else
    steps.push([
      "读取多路表示",
      `每个位置输入 ${c} 条宽度为 ${h} 的流，合为一个子层输入。配置未提供门控函数。`,
    ]);
  return { ...meta, steps };
}

export function hyperGateParams(m: ModelConfig, kind: Kind) {
  const c = m.deepseek?.hc ?? m.catalog!.hc,
    flat = c * m.hidden;
  if (kind === "ihc") return (flat + 1) * 2 * c + 2;
  if (kind === "single-pass" || kind === "deepseek" || kind === "motif")
    return (flat + 1) * (2 * c + c * c) + 3 + (kind === "motif" ? flat : 0);
  if (kind === "gated")
    return 2 * flat * Number(m.catalog!.text.hc_lowrank) + c * flat + flat;
}
