import type { ModuleData, ModuleNode, View } from "./graph";
import type { ModelConfig } from "./model";
import type { Calculation } from "./hyper-connections";
import { catalogLayerSink } from "./catalog";
import { mediaCalculation } from "./media-calculations";
import { m4Report } from "./minimax-m4";

type Step = Calculation["steps"][number];
const calc = (...steps: Step[]): Calculation => ({ steps });
const softmax: Step = [
  "沿键轴归一化",
  "对每个查询的可见分数减去行最大值，取指数，再除以本行指数总和。被屏蔽的位置权重为 0。",
  "pⱼ = exp(sⱼ − max(s)) / Σₖ exp(sₖ − max(s))",
];
const values: Step = [
  "汇聚值向量",
  "每个查询头沿键位置加权求和，得到一个上下文向量。",
  "contextᵢ = Σⱼ pᵢⱼ Vⱼ",
];
function activation(name: string) {
  switch (name.toLowerCase()) {
    case "swish":
    case "silu":
      return "f(x) = x · sigmoid(x)";
    case "gelu":
      return "f(x) = ½x · (1 + erf(x / √2))";
    case "gelu_pytorch_tanh":
    case "gelu_new":
    case "gelu_fast":
      return "f(x) ≈ ½x · (1 + tanh(√(2/π) · (x + 0.044715x³)))";
    case "relu":
      return "f(x) = max(0, x)";
    case "relu2":
    case "squared_relu":
      return "f(x) = max(0, x)²";
    default:
      return `f(x) = ${name}(x)`;
  }
}

function attentionCore(
  d: ModuleData,
  m: ModelConfig,
  index: number,
): Calculation {
  const p = m.catalog?.profiles[index];
  if (p?.kind === "gdla")
    return calc(
      ["分别算两组注意力", "信号头与噪声头分别对可见键值做注意力。"],
      [
        "按组扣除噪声",
        "把噪声头结果广播给对应信号组，用差分系数扣除，然后应用输出门。",
        "y = gate ⊙ (signal − sigmoid(λ) · noise)",
      ],
    );
  if (p?.kind === "cca")
    return calc(
      [
        "构造查询和键",
        "将因果卷积后的 Q/K 做专用 L2 归一化与缩放，再按配置旋转位置维度。",
      ],
      [
        "按组计算注意力",
        "每组查询头共享 KV，分数归一化后汇聚当前与延迟值组成的 V。",
      ],
      values,
    );
  if (m.deepseek || p?.kind === "csa")
    return calc(
      [
        "确定候选位置",
        "保留本地窗口，将本层策略允许的全局或压缩条目加入候选集合。",
      ],
      [
        "只对候选打分",
        m.deepseek
          ? "每个查询头与选出的共享 KV latent 点积并按单头宽度缩放。Softmax 分母还包含该头的 attention sink。"
          : "对候选键计算缩放点积，用因果约束屏蔽未来位置，沿候选位置归一化。",
      ],
      [
        "加权读出",
        m.deepseek
          ? "用得到的权重汇聚共享 latent；输出端对旋转部分执行逆 RoPE。"
          : "按归一化权重汇聚候选位置的值向量。",
      ],
    );
  const scale =
    d.details.find(([k]) => k === "scale" || k === "scaling")?.[1] ??
    (m.gemma ? "1" : `1/√${p?.headDim ?? m.headDim}`);
  const attnCap = d.details.find(([k]) => k === "attention softcap")?.[1];
  const hasSink = m.catalog && p ? catalogLayerSink(m.catalog, p) : false;
  return calc(
    [
      "查询匹配键",
      p?.kind === "dsa"
        ? "先使用索引器给出的候选位置，再在各头内对查询与候选键做点积。"
        : "每个查询只与所属键值头的键匹配。分数缩放取自当前层。",
      `sᵢⱼ = (Qᵢ · Kⱼ) × ${scale}`,
    ],
    ...(attnCap
      ? [
          [
            "注意力分数软上限",
            `在遮挡与归一化前，将点积分数平滑限制在 ±${attnCap} 内。`,
            `sᵢⱼ ← ${attnCap} · tanh(sᵢⱼ / ${attnCap})`,
          ] as Step,
        ]
      : []),
    [
      "限制可见位置",
      p?.window || d.attention?.window
        ? `只保留允许的因果位置和当前层窗口（${p?.window ?? d.attention?.window}）。`
        : "应用当前层的因果或稀疏可见位置规则。",
    ],
    hasSink
      ? [
          "归一化并保留 sink 质量",
          "归一化分母还包含本头的 sink 分数，其概率质量没有对应的值向量。",
          "pⱼ = exp(sⱼ) / (exp(sink) + Σₖ exp(sₖ))",
        ]
      : softmax,
    values,
  );
}
function recurrence(kind: string): Calculation | undefined {
  switch (kind) {
    case "delta":
    case "kda":
      return calc(
        [
          "衰减历史记忆",
          kind === "kda"
            ? "KDA 按键特征设置遗忘门，缩放记忆矩阵的对应行。"
            : "按当前头的衰减门缩放上一时刻的记忆矩阵。",
          "A = decay ⊙ Sₜ₋₁",
        ],
        [
          "写入预测误差",
          "用当前键读取已有值，取目标值与读出值之差，再按更新门写回。这里采用键为行、值为列的记号。",
          "e = vₜ − kₜᵀ A\nSₜ = A + βₜ · kₜ eᵀ",
        ],
        [
          "用查询读出",
          "查询读取更新后的记忆，结果进入后续归一化、门控或输出投影。",
          "oₜ = qₜᵀ Sₜ",
        ],
      );
    case "mamba":
      return calc(
        [
          "生成离散状态系数",
          "从当前输入得到步长和输入相关参数。步长与连续状态参数决定每头的历史衰减。",
          "Āₜ = exp(Δₜ A)",
        ],
        [
          "扫描并读出",
          "先保留衰减后的旧状态，再加入当前输入项。C 读取更新后的状态，D 提供直连项。",
          "sₜ = Āₜ ⊙ sₜ₋₁ + input_termₜ\nyₜ = Cₜ sₜ + D ⊙ xₜ",
        ],
      );
    case "mamba3":
      return calc(
        [
          "梯形离散化",
          "以相邻时间步的输入项更新状态，同时按步长对历史状态做衰减。",
        ],
        [
          "多输入、多输出读出",
          "对更新后的状态按配置的 MIMO 秩投影并合并，交给本层输出投影。",
        ],
      );
    case "difftpa":
      return calc(
        [
          "展开历史键值",
          "由头因子和特征因子形成低秩 K/V，在可见位置内计算各头注意力。",
        ],
        ["差分读出", "按组用噪声头调整信号头输出，经过门控后拼接信号头。"],
      );
    case "lightning":
      return calc(
        [
          "累积键值外积",
          "每个头衰减已有记忆，加入当前键和值的外积。",
          "Sₜ = decay ⊙ Sₜ₋₁ + kₜ vₜᵀ",
        ],
        ["查询记忆", "用当前位置的查询读取累积状态。", "oₜ = qₜᵀ Sₜ"],
      );
    case "mlstm":
      return calc(
        ["更新矩阵记忆", "遗忘门保留旧记忆，输入门控制当前值与键的外积写入。"],
        [
          "归一化读出",
          "查询读取矩阵记忆，并结合归一化状态、输出门得到当前隐藏表示。",
        ],
      );
    case "conv":
      return calc(
        [
          "更新因果窗口",
          "把当前输入并入短卷积历史，只保留卷积核所需的最近位置。",
        ],
        [
          "对局部读出施加门控",
          "用输入投影生成的另一分支对卷积读出逐元素加权，再送输出投影。",
          "uₜ = Cₜ ⊙ causal_conv(B ⊙ x)ₜ",
        ],
      );
  }
}

/** Dispatch by adapter node ID and layer profile. Composite nodes additionally
 * expose their actual child graph in the inspector. */
export function operatorCalculation(
  node: ModuleNode,
  m: ModelConfig,
  view: View,
): Calculation | undefined {
  const { id, data: d } = node,
    index = d.layerIndex ?? 0,
    a = m.catalog,
    p = a?.profiles[index];
  const media = mediaCalculation(node, m, view);
  if (media) return media;
  if (p?.kind === "msa2") {
    if (id === "lm-head" && !m.vocab)
      return calc(["输出词表分数","将最终归一化的隐藏向量线性映射到词表。报告未披露词表行数，以 V 表示。","logits = Wout · h，Wout ∈ ℝ^(V × H)"]);
    if (id === "q-proj" || id === "kv-proj" || id === "attention-core" || id === "sparse-indexer")
      return {steps:[[d.title,d.description,d.formula]],reference:{label:"MiniMax M4 技术报告 §2.1，式 1–6",url:m4Report}};
    if (id === "router") return calc(["文本 token 路由","为每个文本位置选择 384 个路由专家中的 4 个。共享专家在路由集合之外执行。"],["视觉 token 路由","报告描述按块的 expert-choice 路由。图中的 Top-4 槽位与活跃数描述文本路径。"]);
    if (id === "dense-ffn") return calc(["稠密前馈","来自该层归一化的单个隐藏向量经过前馈变换后写回残差，输入与输出均为 7,168 维。","h′ = h + FFN(RMSNorm(h))"]);
  }
  if (a?.type === "ergo") {
    if (id === "attn-add" || id === "output" && view === "layer")
      return calc(["取得分支门值","注意力与前馈各有一组可学习的逐通道参数。sigmoid 决定对应子层输出的权重。","g = sigmoid(w)"],
        ["合入旁路","对已经过 post-norm 的分支和原残差分别缩放，再逐通道相加。","y = g ⊙ branch + √(1 − g²) ⊙ residual"]);
    if (id === "router" && p)
      return calc(["筛选专家",`在 ${m.hidden} 维输入上计算 sigmoid 分数，加入校正偏置后选取 ${p.topK} 个专家。`,"s = sigmoid(x Wrouter)\nids = TopK(s + bias)"],
        ["取回原始分数","只用选中的原始分数确定组合权重。校正偏置是缓冲区，不计为可训练权重。",
          `w = ${a.text.moe_routed_scaling_factor} · s[ids] / (sum(s[ids]) + 1e−20)`]);
    if (id === "experts" || id === "shared-expert")
      return calc(["平方 ReLU 前馈","先升维，再将正分量平方并映射回隐藏宽度。","u = Wdown · max(Wup x, 0)²"],
        ["归一化专家输出",id === "shared-expert" ? "共享专家处理每个 token，归一化后与路由分支相加。" :
          "每个路由专家都有自己的 RMSNorm 增益，先归一化各路输出，再按路由权重合并。","y = γ ⊙ u / √(mean(u²) + ε)"]);
  }
  if (id === "kv-project" && m.gemma)
    return calc(
      [
        "分别投影 K 和 V",
        "从同一隐藏向量分别产生键和值，拆成 KV 头。区分键的可学习增益与值的无增益归一化。",
      ],
      [
        "准备注意力输入",
        "只对归一化后的键做位置旋转，然后将 K/V 提供给缓存更新。",
        "K = RoPE(RMSNorm(Wₖ x, γₖ))\nV = RMSNorm(Wᵥ x, gain=1)",
      ],
    );
  if (id === "scope" && a?.mtp)
    return {
      steps: [
        ["取主干条件", "读取当前隐藏状态，为后续位置建立预测条件。"],
        [
          "生成额外位置的预测",
          `该配置声明 ${a.mtp} 个多 token 预测层。训练或解码调度决定何时使用这些预测。`,
        ],
      ],
      scope: "当前图只登记 MTP 接口，专用子层与输出头的权重布局未独立验证。",
    };
  if (id === "candidate-pool")
    return calc(
      ["缩小候选集合", d.description],
      [
        "进行精细检索",
        "将候选位置传给后续索引选择，注意力核心只读取最终选定的位置。",
      ],
    );
  if (id === "short-conv" && p?.kind === "mlstm")
    return calc(
      [
        "产生输入门与遗忘门",
        "分别控制当前键值外积的写入量与历史记忆的保留量。",
      ],
      [
        "交给递归更新",
        "将门控值和当前键值送入矩阵记忆，状态更新在下一步完成。",
      ],
    );
  if (id === "short-conv" && p?.kind === "lightning")
    return calc(
      [
        "直通投影特征",
        "Lightning Attention 在此步不设置独立可训练短卷积核，直接将投影后的 Q/K/V 送入线性状态递推。",
      ],
      [
        "准备块内与块间衰减",
        "按头组织线性注意力的位置衰减系数，供下一步记忆累积与查询读出。",
      ],
    );
  if (id === "short-conv" && (p?.kind === "kda" || p?.kind === "delta"))
    return calc(
      [
        "在时间轴卷积",
        "分别从当前及历史特征中取局部窗口，用各通道卷积核处理 Q/K/V 分支。",
        "uₜ,𝚌 = Σⱼ kernel𝚌,ⱼ · xₜ₋ⱼ,𝚌",
      ],
      [
        "提供递归特征",
        "卷积后的当前特征用于生成或更新本次记忆，保留窗口尾部供下一步使用。",
      ],
    );
  if (
    id === "input-proj" &&
    (p?.kind === "delta" ||
      p?.kind === "kda" ||
      p?.kind === "lightning" ||
      p?.kind === "mlstm")
  )
    return calc(
      [
        "为记忆读写分路",
        "从当前 token 产生键、值和查询特征。键和值决定被写入的内容，查询决定怎样读回。",
      ],
      [
        "拆出本层控制量",
        "衰减、更新或输出门按该层配置投影并送入对应路径。",
        "q = Wq x, k = Wk x, v = Wv x",
      ],
    );
  if (id === "input-proj" && p?.kind === "conv")
    return calc([
      "投影为三组通道",
      "对相同的输入做通道投影，按该模型的短卷积路径分为 B、C 与内容分支。",
      "[B, C, u] = split(Linear(x))",
    ]);
  if (id === "input-proj" && p?.kind === "mamba3")
    return calc(
      ["生成选择性状态参数", "从输入投影出状态驱动、衰减与读出所需的分量。"],
      [
        "整理多路读写",
        "将多输入、多输出分量按本层状态头和 MIMO 秩排列后送入扫描。",
      ],
    );
  if (id === "draft-blocks" && m.deepseek)
    return calc(
      [
        "接收草稿块和主干条件",
        "草稿位置读入自身状态，以及目标层汇集并投影得到的主干条件。",
      ],
      [
        "按阶段执行",
        d.details.find(([key]) => key === "active stage")?.[1] ===
        "cache seeding only"
          ? "Prefill 在各草稿层只初始化窗口 KV 缓存。"
          : "Decode 顺序执行各个草稿块，使用窗口注意力、并行残差流和草稿专家更新状态。",
      ],
    );
  if (
    view === "auxiliary" ||
    ((view === "vision" || view === "audio") && !!a?.mediaKeys.includes(id)) ||
    id === "external-condition" ||
    id.startsWith("external-") ||
    d.subtitle === "公开结构字段"
  )
    return {
      steps: [["接口依据", d.description]],
      scope:
        "此处展示已公开的结构字段与模块接口。当前适配器没有可逐项核对的内部运算。",
    };
  if (id === "embedding")
    return calc(
      [
        "按 token ID 查表",
        m.vocab ? `每个位置从词表矩阵取一行，保留 batch 与序列轴。表有 ${m.vocab} 行，每行 ${m.hidden} 个通道。` : `每个 token ID 查得 ${m.hidden} 维嵌入。报告未公开词表行数。`,
        "e[b,s,:] = Wembed[ids[b,s],:]",
      ],
      ...(m.gemma || (a && a.embeddingScale !== 1)
        ? [
            [
              "缩放嵌入",
              "对查得的每个向量应用模型的嵌入缩放。",
              d.formula,
            ] as Step,
          ]
        : []),
      ...(m.deepseek?.vision
        ? [
            [
              "替换图像位置",
              "启用图像时把视觉编码器的输出写入图像占位区。",
            ] as Step,
          ]
        : []),
    );
  if (id === "positions" && a?.type === "gpt2")
    return calc(
      ["读取位置向量", "按当前 token 的绝对位置查询独立的可训练位置表。"],
      [
        "逐通道相加",
        "把位置向量加到相同位置的词嵌入。",
        "xₜ = Wtoken[idₜ] + Wpos[positionₜ]",
      ],
    );
  if (id === "lm-head" && d.params > 0) {
    const outScale =
      typeof a?.text.output_multiplier_scale === "number" &&
      a.text.output_multiplier_scale !== 1
        ? a.text.output_multiplier_scale
        : null;
    return calc(
      [
        "选择输出位置",
        m.deepseek
          ? "参考生成路径截取最后一个位置的隐藏向量。"
          : "从最终隐藏表示读取图中输出所覆盖的位置。",
      ],
      [
        "映射到词表",
        `对每个输出位置沿 ${m.hidden} 个隐藏通道求点积，得到 ${m.vocab} 个词表分数。`,
        outScale !== null
          ? `logitᵥ = ${outScale} · Σⱼ hⱼ Wᵥⱼ`
          : "logitᵥ = Σⱼ hⱼ Wᵥⱼ",
      ],
      ...(a?.softcap || m.gemma?.softcap
        ? [
            [
              "限制分数幅度",
              "对每个词表分数应用配置的软上限。",
              "logit′ = cap · tanh(logit / cap)",
            ] as Step,
          ]
        : []),
    );
  }
  if (id === "output" && view === "overview")
    return calc([
      "交付输出张量",
      "作为模型前向图的输出边界，将词表 logits 或最终隐藏状态交给下游采样器或调用方。",
      d.outputs[0] ? `return ${d.outputs[0].name}` : undefined,
    ]);
  if (id === "q-rope" || id === "k-rope")
    return calc(
      ["确定位置角", "按 token 的绝对位置和本层频率求出各旋转维度对的角度。"],
      [
        "对成对通道做旋转",
        "每对分量共用同一角度，保留向量的长度。",
        "a′ = a cos θ − b sin θ\nb′ = a sin θ + b cos θ",
      ],
    );
  if (["q-reshape", "k-reshape", "v-reshape"].includes(id))
    return calc(
      [
        "拆出各个头",
        "拆分投影的最后一维，再把 head 轴移到序列轴前。",
        "[B,S,N·D] → [B,S,N,D] → [B,N,S,D]",
      ],
      ...(d.params > 0
        ? [
            [
              "头内归一化",
              "沿每头 D 个通道求均方根，应用该投影的可学习增益。",
              "y = γ ⊙ x / √(mean(x²) + ε)",
            ] as Step,
          ]
        : []),
    );
  if (id === "scores")
    return calc(
      [
        "对每一对位置打分",
        "在同一头内，对查询位置 i 与键位置 j 沿单头通道做点积。",
        "dotᵢⱼ = Σₖ Qᵢₖ Kⱼₖ",
      ],
      [
        "应用本层的缩放",
        m.gemma
          ? "Gemma 此处的缩放因子为 1，加入可见位置掩码。"
          : "使用本层给定的缩放因子，保留查询和键两个位置轴。",
        d.formula,
      ],
    );
  if (id === "softmax")
    return calc(
      [
        "应用掩码",
        "将因果或滑动窗口屏蔽的分数设为负无穷。",
        "s = scores + mask",
      ],
      softmax,
    );
  if (id === "weighted-values") return calc(values);
  if (id === "softmax-values")
    return calc(softmax, values, [
      "合并头",
      "把查询头移回 token 轴之后，展平成一个特征轴。",
    ]);
  if (id === "attention-core" || id === "sparse-attn")
    return attentionCore(d, m, index);
  if (id === "cross-core")
    return calc(
      ["构造两组表示", "由当前文本状态产生 Q，由视觉记忆提供 K/V。"],
      [
        "读取视觉条件",
        "沿视觉位置归一化相似度并加权读取值向量。",
        "context = softmax(scale · QKᵀ + visual_mask) V",
      ],
      [
        "写回文本",
        "将视觉更新投影回语言隐藏空间，并按模型的门控系数加入文本残差。",
      ],
    );
  if (id === "state-update" && p) return recurrence(p.kind);
  if (
    id === "kv-proj" &&
    p &&
    ["attention", "mla", "dsa"].includes(p.kind) &&
    !a?.kvRank
  )
    return calc(
      [
        "生成当前键和值",
        a?.text.attention_k_eq_v && !p.window
          ? "该层的值使用与键相同的线性投影结果。"
          : "用两组权重对同一输入分别投影。",
        a?.text.attention_k_eq_v && !p.window
          ? "Kraw = Vraw = Linearₖ(x)"
          : "K = Linearₖ(x), V = Linearᵥ(x)",
      ],
      [
        "拆分键值头",
        `每个 token 生成 ${p.kvHeads} 组键值。每个键有 ${p.headDim} 个分量，每个值有 ${p.valueDim} 个分量。`,
      ],
    );
  if (id === "kv-proj" && p?.kind === "cca")
    return calc(
      [
        "投影两组半宽值",
        "当前输入提供前半部，因果缓冲区提供上一位置的延迟半部。",
      ],
      [
        "沿值通道拼接",
        "拼接后组成该位置的完整 value，并为下一位置更新缓冲。",
        "Vₜ = concat(Vcurrent(xₜ), Vdelayed(xₜ₋₁))",
      ],
    );
  if (id === "q-proj" && p?.kind === "cca")
    return calc(
      ["投影查询与键", "同一输入生成查询与键，并保留两组投影各自的旁路。"],
      [
        "加入因果上下文",
        "按模型的分组方式对通道执行 depthwise 和 grouped 因果卷积，再合入投影旁路。",
      ],
    );
  if (id === "q-proj" && p?.kind === "gdla")
    return calc(
      [
        "把查询压缩到瓶颈",
        `将输入映射到 ${a!.qRank} 维的查询 latent，归一化后投影至查询头。`,
      ],
      [
        "分成信号和噪声",
        "两组查询分别计算注意力，查询 latent 还为差分与输出门提供条件。",
      ],
    );
  if (id === "kv-proj" && p?.kind === "gdla")
    return calc(
      ["压缩内容与位置", "同一输入投影出共享的 KV latent 与独立的位置键分量。"],
      [
        "展开各组",
        "将归一化后的 latent 展开为内容键与值，仅对配置指定的键通道施加 RoPE。",
      ],
    );
  if (id === "kv-proj" && p?.kind === "csa")
    return calc(
      ["构建本地键值", "将当前隐藏状态投影为局部 KV，写入滑动窗口。"],
      ...(p.ratio
        ? [
            [
              "压缩历史",
              `按本层压缩率 ${p.ratio} 累积完成的区段，产生全局条目，与本地窗口分别保存。`,
            ] as Step,
          ]
        : []),
    );
  if (id === "sparse-indexer")
    return calc(
      d.title.startsWith("Reuse")
        ? [
            "读取来源层索引",
            "复用已选候选位置，将索引映射至本层允许的缓存范围。",
          ]
        : ["筛选候选位置", "根据本层索引规则缩小待匹配的 token 或块集合。"],
      [
        "交给稀疏核心",
        "用位置索引访问相应的键和值。各模型的候选预算和粒度见模块配置。",
      ],
    );
  if (id === "short-conv" && p?.kind === "conv")
    return calc(
      ["取局部输入", "将输入投影拆成 B、C、x，逐元素计算 B ⊙ x。"],
      [
        "计算因果短卷积",
        "每个通道沿最近的若干输入位置做带权求和。",
        "uₜ = Σⱼ kernelⱼ ⊙ (B ⊙ x)ₜ₋ⱼ",
      ],
    );
  if (id === "short-conv" && p?.kind === "mamba")
    return calc(
      [
        "提取局部分量",
        "对配置指定的 SSM 输入通道应用逐通道因果卷积，使用缓存中的前缀。",
      ],
      [
        "送入状态更新",
        "将当前卷积结果交给选择性状态更新，窗口内的缓存随位置前移。",
      ],
    );
  if (id === "input-proj" && p?.kind === "mamba")
    return calc(
      [
        "一次投影产生驱动量",
        "从当前 token 得到状态更新需要的驱动、B/C 参数、步长和输出门。",
      ],
      [
        "按用途拆分通道",
        "分别将局部特征、步长和门控分量送入卷积、扫描和读出路径。",
      ],
    );
  if (id === "input-proj" && p?.kind === "difftpa")
    return calc(
      ["生成低秩因子", "分别投影出键和值的头因子与特征因子。"],
      ["重建当前键值", "对各秩分量做外积并沿秩轴合并，形成每个头的 K/V。"],
    );
  if (
    (id === "q-proj" &&
      a?.kvRank &&
      a.qRank &&
      p &&
      ["dsa", "mla", "attention"].includes(p.kind)) ||
    (id === "q-lora" && m.deepseek) ||
    (id === "q-proj" && p?.kind === "csa")
  ) {
    const rank = m.deepseek?.qRank ?? a!.qRank;
    return calc(
      [
        "降维并归一化",
        `先把每个 token 压缩到查询秩 ${rank}，再在低秩空间做 RMSNorm。`,
        "u = RMSNorm(Wa x)",
      ],
      [
        "展开多头查询",
        "用第二个矩阵把瓶颈展开为各头的查询通道。",
        "Q = reshape(Wb u)",
      ],
    );
  }
  if (
    id === "kv-proj" &&
    a?.kvRank &&
    p &&
    ["mla", "dsa", "attention"].includes(p.kind)
  )
    return calc(
      [
        "压缩键值",
        "投影后分出共享的低秩键值向量和位置编码所需的键通道。",
        `[c, kʳ] = split(Wkv x, [${a.kvRank}, ${a.ropeDim}])`,
      ],
      [
        "整理缓存表示",
        "对潜在向量做归一化，对位置键应用该模型的位置变换，供注意力读取。",
      ],
    );
  if (id === "kv-expand" && a?.kvRank)
    return calc(
      [
        "展开内容键与值",
        "从压缩 latent 投影出每个头的内容键和值向量。",
        "[Kcontent, V] = split(reshape(Wexpand c))",
      ],
      ["拼接位置键", "将独立的位置键与内容键配对，形成图中等价的查询/键接口。"],
    );
  if (id === "k-repeat" || id === "v-repeat")
    return calc([
      "定位共享的 KV 头",
      "每个查询头映射到所属组的 KV 头，组内看到相同的数据。",
      `kv_head = floor(query_head / ${m.heads / m.kvHeads})`,
    ]);
  if (id === "merge-heads")
    return calc([
      "重新排列并拼接",
      "把同一 token 的各头结果拼到同一行。",
      "[B,N,S,D] → [B,S,N,D] → [B,S,N·D]",
    ]);
  if (id === "k-cache" || id === "v-cache" || id === "kv-cache")
    return calc(
      [
        "拼接历史与本次状态",
        "沿 token 轴接上这一步生成的键或值（或低秩 KV latent）。",
        "visible = concat(past, current, token_axis)",
      ],
      ["保留有效范围", d.description],
    );
  if (id === "local-kv" && m.deepseek)
    return calc(
      [
        "投影单一共享 KV latent",
        `每个 token 由 wkv 投影为 ${m.headDim} 维 K/V 共用表示，并执行 RMSNorm。`,
        "c = RMSNorm(Wkv x)",
      ],
      [
        "尾部旋转并写入窗口",
        `仅对末尾 ${m.deepseek.ropeDim} 个通道应用 RoPE，写入容量为 ${m.slidingWindow} 的本地滑动窗口。`,
        "c_rot = concat(c[:-Dr], RoPE(c[-Dr:]))",
      ],
    );
  if (id === "global-kv" && m.deepseek)
    return d.params > 0
      ? calc(
          [
            "生成压缩全局 latent 与索引键",
            "Compressor 生成全局共享 latent 并做 RMSNorm；旋转前的表示单独线性投影出共享索引 K。",
            "c = RMSNorm(Compressor(x))\nKi = Widx_k c + b",
          ],
          [
            "施加尾部 RoPE 并缓存",
            "对 main KV 的旋转子空间施加 RoPE（紧凑部署下按块量化为 FP4 + scales），供后续消费层共享读取。",
          ],
        )
      : calc(
          ["读取来源层全局缓存", d.description],
          ["零拷贝复用", "直接使用所有者层已生成的 main KV 与共享索引 K，本层不重复分配全局缓存。"],
        );
  if (id === "indexer" && m.deepseek)
    return d.params > 0
      ? calc(
          [
            "构造多头索引查询与头权重",
            `从查询低秩表示投影出 ${m.deepseek.indexHeads} 个索引头（每头 ${m.deepseek.indexDim} 维），并由隐藏状态生成各头打分权重。`,
            "Qi = reshape(Widx_q q_rank), w = Wh x",
          ],
          [
            "ReLU 相似度汇聚与 Top-K 选择",
            "索引查询与共享索引键点积，经 ReLU 激活和头权重加权求和，在可见或候选块范围内选出 Top-K 全局条目。",
            "score = Σₕ wₕ · ReLU(Qi,ₕ Kiᵀ)\nindices = TopK(score)",
          ],
        )
      : calc(
          ["复用上游 Top-K 索引", d.description],
          ["重算当前层注意力权重", "候选位置保持不变，稀疏注意力核心仍使用本层自己的 Query 重新计算分数。"],
        );
  if (id === "o-group" && m.deepseek)
    return calc(
      [
        "按头分组切分上下文",
        `将 ${m.heads} 个查询头均分为 ${m.deepseek.oGroups} 组，每组仅组合组内的头通道。`,
      ],
      [
        "组内低秩压缩",
        `每组通过独立的低秩矩阵压缩到秩 ${m.deepseek.oRank}，显著减少全连接输出投影参数。`,
        "u₉ = Wₒ,ₐ[g] · context₉",
      ],
    );
  if (id === "draft-project" && m.deepseek)
    return calc(
      [
        "拼接多层主干抽头",
        `从主干目标层（Layers ${m.deepseek.draftTargets.join(", ")}）读取注意力入口的并行残差流均值并沿特征轴拼接。`,
        "u = concat(mean_hc(stream_l))",
      ],
      [
        "线性融合与归一化",
        `将 ${m.deepseek.draftTargets.length * m.hidden} 维拼接特征线性投影回 ${m.hidden} 维并做 RMSNorm。`,
        "main_x = RMSNorm(Wproj u + b)",
      ],
    );
  if (id === "expert-up" && m.deepseek)
    return calc(
      [
        "按槽位执行专家 Gate 与 Up 投影",
        `每个 token 选中的 ${m.deepseek.topExperts} 个专家各自将 ${m.hidden} 维输入投影至 ${m.intermediate} 维。`,
        "g = Wgate,ₑ x, u = Wup,ₑ x",
      ],
      [
        "限幅 SwiGLU 门控",
        "按配置对分支限幅后执行 SiLU 激活并逐元素相乘。",
        "h = SiLU(clamp(g)) ⊙ clamp(u)",
      ],
    );
  if (id === "expert-down" && m.deepseek)
    return calc(
      [
        "融合路由权重与降维投影",
        `将门控后的 ${m.intermediate} 维中间表示乘上归一化路由权重，并通过专家专属矩阵投影回 ${m.hidden} 维。`,
        "yₑ = Wdown,ₑ (wₑ · h)",
      ],
    );
  if (view === "mlp" && id === "shared-expert" && m.deepseek)
    return calc(
      [
        "全 token 共享前馈",
        `不经路由筛选，对每个 token 执行中间宽度为 ${m.intermediate} 的 SwiGLU 前馈分支。`,
        "shared = Wdown (SiLU(Wgate x) ⊙ Wup x)",
      ],
    );
  if (
    id === "shared-kv" ||
    id === "kv-source" ||
    id === "kv-origin" ||
    id === "first-pass-kv"
  )
    return calc(
      ["找到缓存所有者", d.description],
      ["向当前层提供视图", "沿用来源层的键值表示，当前查询读取这些缓存位置。"],
    );
  if (id === "router" && m.deepseek) {
    const scoring = String(
      m.deepseek.text.scoring_func ??
        m.deepseek.text.score_func ??
        "sqrtsoftplus",
    );
    return calc(
      [
        "为各专家打分",
        "每个 token 与路由器矩阵的每个专家行做点积，按路由温度缩放。",
        "z = x Wrouteᵀ / temperature",
      ],
      [
        "变换为原始路由分数",
        "保留未加选择偏置的分数，供选中后计算权重。",
        scoring === "sqrtsoftplus" ? "s = √softplus(z)" : `s = ${scoring}(z)`,
      ],
      [
        "生成选择分数",
        "按 token 模态选择修正偏置，只用于决定专家索引。",
        "selection = s + bias",
      ],
    );
  }
  if (id === "route" && m.deepseek) {
    const ds = m.deepseek;
    return calc(
      [
        "选择专家索引",
        `每个 token 按选择分数取最高的 ${ds.topExperts} 个专家，再按这些索引取回原始分数。`,
        "ids = TopK(selection)\nw = gather(s, ids)",
      ],
      ...(ds.topExperts > 1 && ds.text.norm_topk_prob !== false
        ? [
            [
              "归一化选中分数",
              "沿选中的专家轴，除以其权重和。",
              "w ← w / (Σ w + 1e−20)",
            ] as Step,
          ]
        : []),
      [
        "缩放组合权重",
        "按配置的路由系数缩放，交给专家合并步骤。",
        `w ← w × ${ds.text.routed_scaling_factor ?? 1}`,
      ],
    );
  }
  if (id === "router" && p?.moe)
    return calc(
      [
        "映射到专家轴",
        `每个位置对 ${p.experts} 个路由专家打分。`,
        "z = x Wrouteᵀ",
      ],
      [
        "选择专家",
        `依该模型的路由规则筛选候选专家，为每个 token 选 ${p.topK} 个索引并保留组合权重。`,
      ],
    );
  if (id === "dispatch")
    return calc(
      [
        "按索引收集 token",
        "一个 token 可出现在多个专家的工作队列中，每条分派记录原 token 位置和专家 ID。",
      ],
      ...(p && p.expertHidden !== m.hidden
        ? [
            [
              "降低专家输入宽度",
              `路由专家使用 ${p.expertHidden} 维表示，共享分支保留原始隐藏宽度。`,
            ] as Step,
          ]
        : []),
    );
  if (id === "experts" && p)
    return calc(
      [
        "按所选专家取权重",
        `每个槽位只使用该专家自己的投影矩阵。中间宽度为 ${p.expertWidth}。`,
      ],
      [
        "执行专家前馈",
        "分别计算输入投影和激活，再投影至专家输出宽度。",
        a?.gatedMlp
          ? "yₑ = Wdown,ₑ (f(Wgate,ₑ x) ⊙ Wup,ₑ x)"
          : "yₑ = Wdown,ₑ f(Wup,ₑ x)",
      ],
    );
  if (id === "combine" && m.deepseek)
    return calc(
      [
        "按 token 聚集结果",
        "将上一节点已经乘过路由权重的专家输出，按原 token 索引加回。",
        "routedₜ = Σₑ weighted_outputₜₑ",
      ],
      [
        "加入共享专家",
        "共享专家处理每个 token，逐通道加入同位置的路由结果。",
        "yₜ = routedₜ + sharedₜ",
      ],
    );
  if (id === "combine" && p?.moe)
    return calc(
      ["还原 token 位置", "按分派时保留的索引把各专家输出放回对应 token。"],
      [
        "按路由权重合并",
        "沿当前 token 的选中专家轴求和，并合入此层实际启用的共享或稠密分支。",
        "routedₜ = Σₑ weightₜₑ · yₜₑ",
      ],
    );
  if (
    view === "mlp" &&
    (id === "shared-expert" || id === "parallel-dense") &&
    p
  )
    return calc(
      [
        "计算并行分支",
        `每个 token 都执行这条前馈路径。中间宽度为 ${id === "shared-expert" ? p.sharedWidth : p.intermediate}。`,
      ],
      [
        "还原隐藏通道",
        "激活后降维，再按本层的门控或合并规则与路由分支汇合。",
        a?.gatedMlp ? "y = Wdown (f(Wgate x) ⊙ Wup x)" : "y = Wdown f(Wup x)",
      ],
    );
  if (id === "no-ffn")
    return calc([
      "沿用当前状态",
      "本条目仅执行序列混合；独立前馈条目在该模型的层序列中另有位置。",
    ]);
  if (id === "ple-gate" && m.gemma)
    return calc(
      [
        "投影本层隐藏表示",
        `把当前 token 的语言表示投影至 ${m.gemma.pleDim} 维，作为逐层输入的门。`,
      ],
      [
        "应用门激活",
        "GELU 处理投影结果，产生与当前层 PLE 切片等宽的门控向量。",
        "gate = GELU_tanh(Wgate h)",
      ],
    );
  if (id === "ple-table" && m.gemma)
    return calc(
      [
        "按 Token ID 查询打包嵌入表",
        `从 ${m.gemma.pleVocab.toLocaleString("en-US")} 行词表中取出该 token 对应全部 ${m.layers} 层的专属分量（媒体软 token 位置使用 PAD）。`,
      ],
      [
        "缩放并重排为逐层轴",
        `乘以 √${m.gemma.pleDim} 后重排为 [B, S, ${m.layers}, ${m.gemma.pleDim}]。`,
        "token_ple = reshape(Wple[ids] · √Dple)",
      ],
    );
  if (id === "ple-project" && m.gemma)
    return calc(
      [
        "上下文线性展开",
        `将合并多模态特征后的输入嵌入除以 √${m.hidden}，一次性线性映射出全部层的上下文条件。`,
      ],
      [
        "重排与逐层归一化",
        `重排为 [B, S, ${m.layers}, ${m.gemma.pleDim}] 后沿最后一维执行 RMSNorm。`,
        "context_ple = RMSNorm(reshape(Wctx(inputs_embeds / √H)))",
      ],
    );
  if (id === "ple-combine" && m.gemma)
    return calc([
      "等权方差保持合并",
      "将词表身份 PLE 与上下文投影 PLE 逐元素相加，并乘以 1/√2 保持数值尺度稳定。",
      "ple = (token_ple + context_ple) / √2",
    ]);
  if (id === "ple-slice" && m.gemma)
    return calc([
      "提取当前层专属切片",
      `沿层维度索引第 ${index} 层，得到形状为 [B, S, ${m.gemma.pleDim}] 的条件信号。`,
      `ple_l = ple[:, :, ${index}, :]`,
    ]);
  if (id === "ple-output" && m.gemma)
    return calc(
      [
        "投影回隐藏空间并归一化",
        `将门控调制后的 ${m.gemma.pleDim} 维信号线性投影回 ${m.hidden} 维，再经本层 RMSNorm。`,
        "u = RMSNorm(Wproj gated_ple)",
      ],
      [
        "合入第三条残差",
        "将归一化后的逐层信号加回本层 MLP 残差后的主干状态。",
        "y = x + u",
      ],
    );
  if (id === "layer-scale" && m.gemma)
    return calc([
      "乘以层固定标量",
      "按预训练 buffer 中的 layer_scalar 缩放整层输出，不引入额外可训练参数。",
      "output = x · layer_scalar",
    ]);
  if (id === "cache-summary")
    return calc(
      [
        "确定缓存所有者",
        "按层和状态类型枚举实际保存的数据，共享的同一缓存只计一次。",
      ],
      [
        "按精度求和",
        "把轴长之积乘上该张量每元素字节数，再累加。",
        "bytes = Σᵢ (∏ shapeᵢ) · bytes_per_elementᵢ",
      ],
    );
  if (id === "activation" && view === "mlp") {
    const name = m.gemma ? "gelu_pytorch_tanh" : m.activation;
    if (a?.type === "gpt_oss")
      return calc(
        ["分别限幅", "先对 gate 施加上限，再对 up 按配置界限进行双侧截断。"],
        [
          "计算门并相乘",
          "使用 GPT-OSS 的缩放 sigmoid 与偏移后的 up。",
          "y = gate · sigmoid(1.702 gate) · (up + 1)",
        ],
      );
    return calc(
      [
        "逐分量应用激活",
        `对中间张量的每个元素应用 ${name}。`,
        activation(name),
      ],
      ...(a?.gatedMlp
        ? [
            [
              "门控上投影",
              "按相同的 token 和通道逐元素相乘。",
              "y = f(gate) ⊙ up",
            ] as Step,
          ]
        : []),
    );
  }
  if (id === "multiply" || id === "ple-multiply")
    return calc([
      "逐通道门控",
      "同一个 token、同一个通道的两个输入相乘，各位置独立处理。",
      d.formula,
    ]);
  if (
    d.category === "norm" &&
    /^RMSNorm$|^RMS Normalization$|^Embedding RMSNorm$|^Final Vision Norm$|^Thinker RMSNorm$/.test(
      d.title,
    )
  )
    return calc(
      [
        "计算均方根",
        "在归一化轴上求平方均值，再加该层的稳定项 ε 并开平方。",
        "r = √(Σⱼ xⱼ² / D + ε)",
      ],
      [
        "缩放各通道",
        "将每个分量除以 r，按本模块的增益规则缩放。",
        d.formula || "y = γ ⊙ x / r",
      ],
    );
  if (d.title === "LayerNorm")
    return calc(
      [
        "计算均值与方差",
        "对每个位置独立地沿隐藏轴统计。",
        "μ = mean(x), v = mean((x − μ)²)",
      ],
      ["归一化", "应用该层配置的仿射权重。", "u = (x − μ) / √(v + ε)"],
    );
  if (id === "engram-gate" && m.deepseek)
    return calc(
      [
        "匹配每一路的记忆键",
        "在各流内部沿 H 归一化查询和键，加入各自可学习增益，再计算缩放点积。",
        "zᵢ = ⟨RMSNorm(Xᵢ), RMSNorm(Kᵢ)⟩ / √H",
      ],
      [
        "门控共享值",
        "取带符号的平方根后做 sigmoid。图像位置将门设为 0。",
        "gᵢ = sigmoid(sign(zᵢ) √max(|zᵢ|, floor))\nX′ᵢ = Xᵢ + gᵢ V",
      ],
    );
  if (id === "ngram-hash" && m.deepseek)
    return calc(
      [
        "取连续 token 后缀",
        `在当前位置构造从二元到 ${m.deepseek.ngram} 元的 token 组合。`,
      ],
      [
        "寻址记忆表",
        "用已发布的词表映射与各哈希头规则生成行号，供记忆嵌入查表。",
      ],
    );
  if (id === "engram-table")
    return calc(
      ["按各列哈希行号查表", "每个 token 的每个哈希列读取命中的记忆行。"],
      [
        "拼接记忆特征",
        "按哈希列顺序拼到同一特征轴，再生成记忆键和值。",
        "e = concat(E[id₁], …, E[idₙ])",
      ],
    );
  if (id === "engram-project" && m.deepseek)
    return calc(
      [
        "投影拼接后的记忆嵌入",
        "一组线性权重同时产生各流的键与共享值。",
        "kv = Wkv e",
      ],
      [
        "沿通道拆分",
        `前 ${m.deepseek.hc * m.hidden} 个通道还原为各路记忆键，其余 ${m.hidden} 个通道供所有流共享。`,
      ],
    );
  if (id === "draft-confidence" && m.deepseek)
    return calc(
      ["拼接两种特征", "保留草稿隐藏向量并拼上该位置的 Markov 嵌入。"],
      [
        "预测置信分数",
        "在 FP32 中投影为一个标量。",
        "confidence = Wconf · concat(hidden, markov_embed)",
      ],
    );
  if (id === "draft-embed" && m.deepseek)
    return calc(
      [
        "构造噪声块",
        "在首个位置放入当前 token，其他位置填入配置的噪声 token。",
      ],
      [
        "复制嵌入至各流",
        "查主干共享嵌入表，再沿 HC 轴复制。",
        "Xᵢ = Wembed[draft_ids]",
      ],
    );
  if (id === "draft-head" && m.deepseek)
    return calc(
      ["计算基础 logits", "对草稿流做读取、归一化，再通过共享词表头。"],
      [
        "按块内前一 token 加上偏置",
        "Markov 嵌入通过低秩输出矩阵得到词表偏置，叠加到当前草稿位置的分数。",
        "logitsᵢ = base_logitsᵢ + Wmarkov E[previous_id]",
      ],
    );
  if (id === "pixel-unshuffle")
    return calc(
      ["按空间邻域分组", "将相邻 patch 放到同一组，边界按规则补齐。"],
      [
        "空间换通道",
        "拼接组内特征，每边缩小 r 倍，通道数扩大 r² 倍。",
        "[Hgrid,Wgrid,C] → [⌈Hgrid/r⌉,⌈Wgrid/r⌉,r²C]",
      ],
    );
  if (id === "deepstack-add")
    return calc(
      [
        "找到视觉位置",
        "按视觉占位掩码取出当前语言层的视觉位置，与该层对应的视觉特征一一对齐。",
      ],
      [
        "按通道相加",
        "只更新被选中的序列位置。",
        "hidden[visual_mask] += features",
      ],
    );
  const qwenVision = m.omni?.vision ?? m.mediaProfile?.visionEncoder;
  if (view === "vision" && qwenVision && id === "vision-merge")
    return calc(
      [
        "组合空间邻域",
        `每个时间组内将 ${qwenVision.merge} × ${qwenVision.merge} 个 patch 的通道拼到一起。最终合并器先归一化再拼接。${qwenVision.deepstack.length ? "中间层合并器先拼接再归一化。" : ""}`,
      ],
      [
        "对齐语言宽度",
        "用两层 MLP 将每个邻域变为一个语言宽度的视觉向量。",
        "v = W₂ GELU(W₁ u + b₁) + b₂",
      ],
    );
  if (view === "audio" && id === "conv" && m.omni)
    return calc(
      [
        "分块与二维卷积",
        "按有效 Mel 帧分块。三次 3 × 3、步长 2 的卷积逐级降低频率与时间分辨率，每层使用 GELU。",
      ],
      [
        "投影至编码器宽度",
        "将卷积通道与频率轴合并，再对每个输出时间步做线性投影。尾块单独计算剩余位置数。",
        d.formula,
      ],
    );
  if (view === "speech" && id === "dit")
    return calc(
      [
        "初始化声学状态",
        "以语音单元及说话人等条件初始化生成过程中的噪声状态。",
      ],
      [
        "迭代去噪",
        "在给定时间步运行条件 DiT，用预测的速度更新状态，得到 Mel 特征交给声码器。",
        "x(t+Δt) ≈ x(t) + Δt · vθ(x(t), t, condition)",
      ],
    );
  if (view === "speech" && id === "vocoder")
    return calc(
      ["提高时间分辨率", "按所列倍率逐级上采样 Mel 特征。"],
      ["合成时域采样", "各级残差卷积整合不同感受野的特征，最后输出一维波形。"],
    );
  if (id === "lc-dense0" || id === "lc-dense1")
    return calc(
      [
        "门控与上投影",
        `将 ${m.hidden} 维状态分别投影到宽度为 ${p?.intermediate ?? m.intermediate} 的门控与上投影分支。`,
        "gate = Wgate x, up = Wup x",
      ],
      [
        "激活并投回残差宽度",
        "门控分支经激活函数后与上投影逐元素相乘，再线性映射回隐藏维度。",
        `y = Wdown (${m.activation}(gate) ⊙ up)`,
      ],
    );
  if (
    (id === "attn-add" || id === "output") &&
    view === "layer" &&
    a?.norm === "special" &&
    a.type !== "ergo"
  )
    return calc(
      [
        "读取子层输出与残差状态",
        "同时接收当前子层（注意力或前馈）的变换结果与进入子层前的残差表示。",
      ],
      [
        "按架构专用规则合并",
        a.type === "olala"
          ? "按 GeoNorm 测地线归一化规则更新残差方向与尺度。"
          : a.type === "dory"
            ? "按 nGPT 超球面归一化插值更新残差向量。"
            : "按该检查点声明的残差混合或门控规则合并两路表示，不套用朴素逐元素加法。",
      ],
    );
  if (id === "up-proj" && a?.gatedMlp && d.linear && d.params > 0) {
    const { input, output } = d.linear;
    return calc(
      [
        "并行生成门控与上投影",
        `同一 ${input} 维输入分别通过两组投影矩阵映射到 ${output} 维，供下一步激活门控使用。`,
        `gate = Wgate x${a.mlpBias ? " + bgate" : ""}, up = Wup x${a.mlpBias ? " + bup" : ""}`,
      ],
      [
        "参数分解",
        a.mlpBias
          ? "包含门控与上投影两张矩阵及各自输出偏置。"
          : "包含门控与上投影两张无偏置矩阵。",
        `N = 2 × ${input} × ${output}${a.mlpBias ? ` + 2 × ${output}` : ""}`,
      ],
    );
  }
  if (id === "q-proj" && m.gemma && d.linear)
    return calc(
      [
        "线性投影并拆分查询头",
        `将 ${d.linear.input} 维输入线性映射到 ${d.linear.output} 维，重排为 ${m.heads} 个查询头。`,
        "Qraw = reshape(Wq x)",
      ],
      [
        "头内 RMSNorm 与位置旋转",
        "沿每头最后一维做带可学习增益的 RMSNorm；局部层全维旋转，全局层按配置比例做部分 RoPE。",
        "Q = RoPE(RMSNorm(Qraw, γq))",
      ],
    );
  if (
    id === "q-proj" &&
    a &&
    p &&
    !a.kvRank &&
    ["attention", "dsa"].includes(p.kind) &&
    d.linear &&
    a.qkNorm !== "none"
  ) {
    const { input, output } = d.linear;
    const normParams = a.type.startsWith("muse_")
      ? 0
      : a.qkNorm === "head"
        ? p.headDim
        : output;
    return calc(
      [
        "线性投影查询向量",
        `每个 token 从 ${input} 维投影到 ${output} 维，并拆分为 ${p.heads} 个查询头（每头 ${p.headDim} 维）。`,
        `Qraw = Linear_q(x)${a.attentionBias ? " (with bias)" : ""}`,
      ],
      [
        "查询归一化与位置编码",
        `${a.qkNorm === "head" ? `在每头 ${p.headDim} 维上共享一组 Q-Norm 增益` : `在完整 ${output} 维查询投影上应用归一化`}${normParams ? `（+${normParams} 参数）` : ""}，${p.nope ? "该层为 NoPE 不施加旋转。" : "随后施加 RoPE 相位旋转。"}`,
        p.nope ? "Q = QNorm(Qraw)" : "Q = RoPE(QNorm(Qraw))",
      ],
    );
  }
  if (id === "out-proj" && p?.kind === "csa" && a) {
    const groups = Number(a.text.o_groups) || 1,
      outRank = Number(a.text.o_lora_rank) || 0;
    return calc(
      [
        "分组低秩压缩",
        `将 ${p.heads} 个查询头的上下文均分为 ${groups} 组，每组独立投影到秩 ${outRank}。`,
        "u_g = Wo_a[g] · context_g",
      ],
      [
        "拼接并投回主干",
        `拼接全部组的 ${groups * outRank} 维瓶颈向量，再线性映射回 ${m.hidden} 维。`,
        `output = Wo_b · concat(u₁, …, u_${groups})`,
      ],
    );
  }
  if (
    id === "out-proj" &&
    a &&
    p &&
    d.linear &&
    (p.gated ||
      catalogLayerSink(a, p) ||
      (a.type === "glm4_moe" && a.attentionBias))
  ) {
    const { input, output } = d.linear;
    return calc(
      ...(p.gated
        ? [
            [
              "计算注意力输出门",
              "从层输入投影门控系数，在投回残差流前对注意力上下文做逐头或逐通道调制。",
              "gated_context = gate(x) ⊙ context",
            ] as Step,
          ]
        : []),
      [
        "线性映射回隐藏空间",
        `将 ${input} 维上下文向量乘以输出矩阵得到 ${output} 维残差更新${catalogLayerSink(a, p) ? `（节点参数同时计入 ${p.heads} 个 attention sink 参数）` : ""}。`,
        p.gated
          ? "output = Wout · gated_context"
          : "output = Wout · context",
      ],
    );
  }
  if (d.residual && !d.residualMix && !/mHC|Special/.test(d.title))
    return calc(
      ["保留旁路", "把进入子层的原始表示传到合并处。"],
      [
        "与分支输出逐元素相加",
        "对应 token、对应隐藏通道分别求和，输出仍在同一个残差空间。",
        d.formula,
      ],
    );
  if (
    d.linear &&
    d.inputs.length === 1 &&
    d.outputs.length === 1 &&
    !d.drill &&
    d.params > 0
  ) {
    const { input, output } = d.linear,
      matrix = input * output;
    if (d.params === matrix || d.params === matrix + output)
      return calc(
        [
          "沿输入通道求点积",
          `每个输出通道 j 读取一行长度为 ${input} 的权重。所有 token 复用同一张 ${output} × ${input} 矩阵。`,
          `yⱼ = Σₖ Wⱼₖ xₖ${d.params === matrix ? "" : " + bⱼ"}`,
        ],
        [
          "参数分解",
          d.params === matrix
            ? "本模块仅计投影矩阵。"
            : "每个输出通道另有一个偏置。",
          `N = ${input} × ${output}${d.params === matrix ? "" : " + " + output}`,
        ],
      );
  }
  return undefined;
}
