import { MarkerType, type Edge } from "@xyflow/react";
import type { ModelConfig, Scenario, Tensor } from "./model";
import { formatBytes, shapeText, validateScenario } from "./model";
import type { ModelGraph, ModuleData, ModuleNode, View } from "./graph";
import {
  catalogParameters,
  catalogLayerParams,
  catalogLayerSink,
  catalogState,
  catalogAttentionParts,
  catalogMixerParts,
  catalogMlpParts,
  externalMediaKeys,
} from "./catalog";
import { NODE_WIDTH, NODE_HEIGHT } from "./presentation";
import { defaultOmniMedia, omniMediaLayout } from "./omni";
import { qwenVisionWeights } from "./qwen-vision";
import { msa2, msa2Weights } from "./minimax-m4";
import { optionalEdge } from "./optional-edges";
import { hyperKind, hyperName, hyperCalculation, hyperGateParams } from "./hyper-connections";
import { defaultMediaScenario, modalityNames, referencePositions } from "./reference-multimodal";

function configRows(value: unknown): [string,string][] {
  if (Array.isArray(value)) return value.map((note,i) => [`说明 ${i+1}`,String(note)]);
  if (!value || typeof value !== "object") return [["取值",String(value)]];
  return Object.entries(value).filter(([,field]) => field !== undefined).map(([key,field]) => {
    const display = typeof field === "string" ? field : JSON.stringify(field, (_,item) => {
      if (item === "Infinity" || item?.__float__ === "Infinity") return "∞";
      if (item && typeof item === "object" && !Array.isArray(item)) {
        const size=Object.keys(item).length;
        if (size>256) return `映射表共 ${size} 项，完整内容见原始配置。`;
      }
      return item;
    });
    return [key,display];
  });
}

export function buildCatalogGraph(
  m: ModelConfig,
  s: Scenario,
  view: View,
  index: number,
  symbolic: boolean,
): ModelGraph {
  validateScenario(s);
  const a = m.catalog!,
    p = a.profiles[index];
  if (!p) throw new Error("层编号越界。");
  const cp = catalogParameters(m),
    ap = catalogAttentionParts(m, p),
    mxp = catalogMixerParts(m, p),
    mp = catalogMlpParts(m, p),
    b = s.batch,
    q = s.sequence,
    total = s.past + q;
  const tensor = (
    name: string,
    shape: number[],
    symbols: string[],
    note?: string,
    dtype: Tensor["dtype"] = s.dtype,
  ): Tensor => ({ name, shape, symbols, note, dtype });
  const hidden = tensor("hidden_states", [b, q, m.hidden], ["B", "S", "H"]),
    stream =
      a.hc > 1
        ? tensor(
            "residual_stream",
            [b, q, a.hc, m.hidden],
            ["B", "S", "HC", "H"],
          )
        : hidden,
    ids = tensor("input_ids", [b, q], ["B", "S"], undefined, "int64");
  const nodes: ModuleNode[] = [],
    edges: Edge[] = [];
  const add = (
    id: string,
    x: number,
    y: number,
    data: Partial<ModuleData> & Pick<ModuleData, "title" | "category">,
  ) =>
    nodes.push({
      id,
      type: "module",
      width: NODE_WIDTH,
      height: NODE_HEIGHT,
      position: { x, y },
      ariaLabel: data.title,
      data: {
        subtitle: "",
        path: id,
        inputs: [hidden],
        outputs: [hidden],
        params: 0,
        description: "",
        formula: "",
        details: [],
        symbolic,
        parameterStatus: data.params === undefined ? "unknown" : "estimated",
        ...data,
      },
    });
  const edge = (
    source: string,
    target: string,
    t = hidden,
    kind: "flow" | "shared" | "residual" = "flow",
    label?: string,
  ) =>
    edges.push({
      id: `${source}-${target}-${edges.length}`,
      source,
      target,
      type: "smoothstep",
      sourceHandle: kind === "flow" ? "out" : "right-out",
      targetHandle: kind === "flow" ? "in" : "right-in",
      label:
        label ??
        (symbolic ? `[${t.symbols.join(", ")}]` : shapeText(t.shape)),
      data: {
        tensor: t,
        shared: kind === "shared",
        residual: kind === "residual",
      },
      style: {
        stroke: kind === "shared" ? "#398b85" : "#9cabc0",
        strokeWidth: 1.6,
        strokeDasharray: kind === "flow" ? undefined : "6 4",
      },
      markerEnd: { type: MarkerType.ArrowClosed, color: "#9cabc0" },
      labelStyle: {
        fill: "#485e79",
        fontSize: 12,
        fontFamily: "ui-monospace,monospace",
      },
      labelBgStyle: { fill: "#fff" },
      labelBgPadding: [7, 5],
      labelBgBorderRadius: 5,
    } as Edge);
  const boundary = (
    id: string,
    x: number,
    y: number,
    title: string,
    t = hidden,
  ) =>
    add(id, x, y, {
      title,
      category: "input",
      subtitle: "Logical boundary",
      description: id === "input" ? "接收每个样本的 token ID，供词嵌入表查找对应向量。"
        : id === "visual-memory" ? "从视觉编码器读取条件序列，供本层交叉注意力生成键和值。"
        : `从上游接收 ${t.name}，作为本视图后续计算的输入。`,
      parameterStatus: "known",
      inputs: [],
      outputs: [t],
    });
  const media = m.mediaProfile;
  const isM4 = a.type === "minimax_m4_report";
  const hc = hyperKind(m);
  const hcLabel = hc && hyperName(hc);
  const hcScope: [string,string] = ["参数范围","超连接专用权重按此模块单列。画廊的语言主干估算未包含这部分权重。"];
  const example = s.media ?? defaultMediaScenario;
  const positions = media && referencePositions(media,example);
  const deltaHeads = p.kind === "delta" ? a.recurrent : null;
  const details: [string, string][] = [
    ["mixer", p.label],
    [deltaHeads ? "递归状态头" : "Q heads", String(deltaHeads?.heads ?? p.heads)],
    [deltaHeads ? "Key 组数" : "KV heads", String(deltaHeads?.groups ?? p.kvHeads)],
    ["QK head dim", String(deltaHeads?.keyDim ?? p.headDim)],
    ["V head dim", String(deltaHeads?.valueDim ?? p.valueDim)],
    [
      "position",
      isM4 ? "语言序列一维 RoPE（含视觉占位），每头旋转 64 维" : a.type === "qwen3_5_text" && p.kind === "delta" ? "无 RoPE（递归状态）" :
      m.omni || media?.family==="qwen3VL" ? "Interleaved multimodal RoPE (T, H, W)" : media?.gridMerger ? "Multimodal RoPE (T, H, W)" : a.type.startsWith("inkling2")
        ? "learned relative bias"
        : a.type === "gpt2"
          ? "learned absolute"
          : p.nope
            ? "NoPE"
            : "RoPE",
    ],
    ["window", String(p.window ?? "full")],
    ["output gate", String(p.gated)],
  ];
  const rotaryFactor = Array.isArray(a.text.partial_rotary_factors)
    ? a.text.partial_rotary_factors[p.weightLayer ?? index]
    : a.text.partial_rotary_factor;
  if (
    ["attention", "dsa", "cca", "gdla"].includes(p.kind) &&
    !p.nope &&
    typeof rotaryFactor === "number"
  )
    details.push([
      "每头旋转通道 / 全部通道",
      `${Math.round(p.headDim * rotaryFactor)} / ${p.headDim}`,
    ]);
  const ergo = a.type === "ergo";
  const residualGate: Partial<ModuleData> = ergo ? {
    title:"逐通道残差门", residualMix:true, params:m.hidden, parameterStatus:"estimated",
    description:"每个隐藏通道使用一个可学习的参数，分别缩放归一化后的子层输出与原残差。",
    formula:"g = sigmoid(w)\ny = g ⊙ branch + √(1 − g²) ⊙ residual",
    details:[["门参数",`[${m.hidden}]，注意力与前馈各有一组`]],
  } : {};
  const norm = (id: string, x: number, y: number, t = hidden) =>
    add(id, x, y, {
      title: a.normName,
      subtitle: `${a.norm}-norm placement`,
      category: "norm",
      inputs: [t],
      outputs: [t],
      description: a.normName === "RMSNorm" ? "对每个 token 沿隐藏轴计算均方根，再逐维缩放。"
        : "对每个 token 沿隐藏轴减去均值、按方差归一化，再应用该模型的仿射参数。",
      details: [["隐藏维度",String(m.hidden)],["ε",isM4 ? "报告未披露" : String(m.normEps)],["归一化位置",a.norm]],
      formula: isM4 ? "y = (1 + weight) ⊙ x / sqrt(mean(x²) + ε)" : a.normName === "RMSNorm" ? "y = weight ⊙ x / sqrt(mean(x²) + ε)" : "y = affine((x − mean(x)) / sqrt(var(x) + ε))",
      params:
        m.hidden * (a.normName === "LayerNorm" && a.type === "gpt2" ? 2 : 1),
    });
  const mixer = (id: string, x: number, y: number, prof = p) =>
    add(id, x, y, {
      title:
        prof.kind === "ffn"
          ? "Feed-forward-only Entry"
          : `${prof.label} Mixer`,
      subtitle: prof.window
        ? `Local window ${prof.window}`
        : `Layer ${prof.index}`,
      category: "attention",
      params: catalogLayerParams(m, prof).attention,
      drill: "attention",
      layerIndex: prof.index,
      badge: prof.nope ? "NoPE" : prof.gated ? "gated" : undefined,
      details,
      description: `第 ${prof.index} 层使用 ${prof.label} 处理序列，输出供残差路径合并。展开可查看该层的投影、混合算子和状态。`,
      parameterStatus: prof.kind === "cross" || prof.kind === "custom" ? "unknown" : "estimated",
    });
  const ff = (id: string, x: number, y: number, prof = p) =>
    add(id, x, y, {
      title: prof.moe ? "Mixture of Experts" : "Feed Forward",
      subtitle: prof.moe
        ? `${prof.experts} experts · Top-${prof.topK}`
        : a.activation,
      category: "mlp",
      params: catalogLayerParams(m, prof).mlp,
      drill: "mlp",
      layerIndex: prof.index,
      badge: prof.moe
        ? `shared width ${prof.sharedWidth}`
        : prof.intermediate ? `I=${prof.intermediate}` : "中间宽度未披露",
      description: prof.moe ? isM4 ? "文本位置每次选择 4 个路由专家，并叠加共享专家。视觉位置使用分块 expert-choice 路由。" : `按路由分数为每个 token 选取 ${prof.topK} 个专家，分别计算前馈并加权合并。`
        : prof.intermediate ? `逐 token 通过宽度 ${prof.intermediate} 的前馈网络，将激活后的表示投影回 ${m.hidden} 维。` : "前四层使用稠密前馈网络，报告未披露其中间宽度。",
      formula: prof.moe ? "y = weighted_sum(selected_experts(x)) + shared_branch(x, if enabled)"
        : a.gatedMlp ? "y = down(activation(gate(x)) ⊙ up(x))" : "y = down(activation(up(x)))",
      details: [
        ["activation", a.activation],
        ["expert width", String(prof.expertWidth)],
        ["expert input width", String(prof.expertHidden)],
        ["shared FFN width", String(prof.sharedWidth)],
      ],
      ...(!prof.intermediate && !prof.moe ? {parameterStatus:"unknown" as const,subtitle:"Dense FFN",formula:"y = FFN(x)",details:[["层范围","L0–L3：报告仅披露稠密 FFN 的输入输出宽度。"] as [string,string]]}:{}),
    });
  if (view === "overview") {
    boundary("input", 0, 0, "Input Tokens", ids);
    add("embedding", 0, 220, {
      title: "Token Embedding",
      subtitle: a.tied ? "Tied with LM head" : "Vocabulary lookup",
      category: "embedding",
      inputs: [ids],
      params: cp.embedding, parameterStatus:m.vocab ? "estimated" : "unknown",
      description: "按词表 ID 读取一行隐藏向量，并应用配置中的嵌入缩放系数。",
      details: [["嵌入缩放", String(a.embeddingScale)]],
    });
    edge("input", "embedding", ids);
    let prev = "embedding";
    if (a.type === "olmicro") {
      add("embed-norm",0,440,{title:"Embedding RMSNorm",category:"norm",params:cp.embeddingNorm,
        description:"词嵌入先按 embed_scale 缩放，再沿隐藏通道用独立的可学习增益做 RMSNorm。",
        formula:"h = γ ⊙ e / √(mean(e²) + εembed)",
        details:[["εembed",String(a.text.embedding_norm_eps ?? 1e-6)]]});
      edge(prev,"embed-norm"); prev="embed-norm";
    }
    if(media && positions){
      const incoming: [string, Tensor][]=[];
      for(const [id,count,label] of [["vision",positions.visual,"视觉"],["audio",positions.audio,"音频"]] as const){
        if(id==="vision" ? !media.inputs.some(i=>i==="image"||i==="video") : !media.inputs.includes("audio"))continue;
        const active=count>0 && !s.past;
        const output=tensor(`${id}_interface`,[b,count,m.hidden],["B",id==="audio"?"Naudio":"Nvisual","H"],"模型条件接口的逻辑形状。");
        const stacked=active && id==="vision" && media.deepstack?.length ? tensor("deepstack_features",[media.deepstack.length,b,count,m.hidden],["Ltap","B","Nvisual","H"]) : undefined;
        add(id,id==="vision"?450:840,0,{title:`${label}输入接口`,category:"input",inputs:[],outputs:stacked?[output,stacked]:[output],
          ...(id==="vision" && media.visionEncoder ? {params:qwenVisionWeights(media.visionEncoder,m.hidden).vision,details:[["统计范围","视觉编码器和合并器单列于语言主干之外。"] as [string,string]]} : {}),
          subtitle:label+" → 语言条件",description:media.summary,drill:id,inactive:!active,inactiveReason:active?undefined:s.past?"Decode 复用前缀":"当前无"+label+"输入"});
        if(active)incoming.push([id,output]);
        if(id==="vision" && media.deepstack?.length) edges.push(optionalEdge("vision","decoder","DeepStack",active,stacked));
        // Cross-attention reads encoder memory separately from the text stream.
        const target = media.crossAttention && id === "vision" ? "decoder" : "media-fusion";
        edges.push(optionalEdge(id,target,id==="vision"?(media.crossAttention?"视觉交叉注意力":"视觉特征"):"音频特征",active,output));
      }
      if(!media.crossAttention || media.inputs.includes("audio")){
        add("media-fusion",0,440,{title:media.crossAttention?"视觉交叉注意力条件":"多模态条件输入",category:"operation",
          inputs:[hidden,...incoming.filter(([id])=>!media.crossAttention || id!=="vision").map(([,t])=>t)],outputs:[hidden],
          description:media.crossAttention?"视觉表示供交叉注意力读取，语言序列仅计文本与提示模板位置。":"展示预处理后条件进入语言主干的逻辑接口。媒体映射与边界布局依该模型处理器。"});
        edge("embedding","media-fusion");
        prev="media-fusion";
      }
    }
    if (a.type === "gpt2") {
      add("positions", 0, 440, {
        title: "Learned Position Embedding",
        subtitle: `${m.maxPosition} positions`,
        category: "embedding",
        params: cp.position,
        description:
          "GPT-2 使用可训练绝对位置 embedding 与 token embedding 相加，不使用 RoPE。",
      });
      edge(prev, "positions");
      prev = "positions";
    }
    if (a.hc > 1 || a.extras.length) {
      add("auxiliary", 440, 220, {
        title: hc ? hcLabel+" · 并行残差流" : "Architecture-specific Paths",
        subtitle:
          a.hc > 1
            ? `Hyper-connections · HC=${a.hc}`
            : "Auxiliary memory / residuals",
        category: "operation",
        drill: "auxiliary",
        parameterStatus: "unknown",
        description: a.extras.join(" ") || `维护 ${a.hc} 路并行残差流，各层按专用混合规则读取并写回状态。`,
        outputs: [stream],
        ...(hc ? {params:0,parameterStatus:"known" as const,drill: "layer" as const, calculation:hyperCalculation(m,hc,"expand"),
            description:`为每个 token 建立 ${a.hc} 条并行残差流。各层的${hcLabel}读取门与写回路径处理这些流。`} : {}),
        details: [["scope", "专用混合/记忆参数未纳入主干小计"]],
      });
      edge(prev, "auxiliary");
    }
    add("decoder", 0, 660, {
      title: "Language Backbone",
      subtitle:
        a.distinctLayers !== m.layers
          ? `${a.distinctLayers} 组层权重 · ${m.layers} 次调用`
          : `${m.layers} ${a.type === "nemotron_h" ? "hybrid entries" : "blocks"}${a.loops > 1 ? ` × ${a.loops} passes` : ""}`,
      category: "block",
      inputs: [stream,...(media?.deepstack?.length && positions?.visual && !s.past ? [tensor("deepstack_features",[media.deepstack.length,b,positions.visual,m.hidden],["Ltap","B","Nvisual","H"])] : []),
        ...(media?.crossAttention && positions?.visual && !s.past ? [tensor("vision_interface",[b,positions.visual,m.hidden],["B","Nvisual","H"])] : [])],
      outputs: [stream],
      params: cp.backbone,
      drill: "decoder",
      badge:
        a.loops > 1 || a.distinctLayers !== m.layers
          ? "跨轮共享权重"
          : undefined,
      description: `按配置顺序执行 ${m.layers} 个块，跨块传递隐藏状态；参数小计按 ${a.distinctLayers} 组独立层权重累计。`,
      formula: "h[i+1] = block[i](h[i], state[i])",
      details: [
        [
          "block mix",
          Object.entries(
            a.profiles.reduce<Record<string, number>>(
              (sum, p) => ({ ...sum, [p.kind]: (sum[p.kind] ?? 0) + 1 }),
              {},
            ),
          )
            .map(([k, v]) => `${v} ${k}`)
            .join(" / "),
        ],
        ["repeat passes", String(a.loops)],
        ...(isM4 ? [["统计范围","已知语言主干小计，未含稠密 FFN 等未披露项、词表和视觉分支。"] as [string,string]] : []),
      ],
    });
    if (!hc) edge(prev, "decoder", stream);
    if (a.hc > 1 || a.extras.length)
      edge("auxiliary", "decoder", stream, "shared");
    if(hc){
      const learned = hc==="ihc" || hc==="deepseek";
      add("hc-collapse",0,880,{title:hcLabel+" · 输出汇合",category:"operation",inputs:[stream],outputs:[hidden],
        description:"沿并行残差流轴汇合各路表示，恢复词表输出头所需的隐藏宽度。",
        calculation:hyperCalculation(m,hc,"collapse"),details:[hcScope],
        ...(learned ? {params:a.hc*(a.hc*m.hidden+1)+1} : hc==="motif" ? {params:0,parameterStatus:"known" as const}:{}),
      });
      edge("decoder","hc-collapse",stream);
    }
    const beforeHead = hc ? "hc-collapse" : "decoder";
    if (a.finalNorm) {
      norm("final-norm", 0, hc ? 1100 : 880);
      edge(beforeHead, "final-norm", hidden);
    }
    const outScale =
      typeof a.text.output_multiplier_scale === "number"
        ? a.text.output_multiplier_scale
        : null;
    add("lm-head", 0, (hc ? 1100 : 880) + (a.finalNorm ? 220 : 0), {
      title: a.head ? "Language Model Head" : "Hidden States",
      subtitle: a.softcap
        ? `Logit softcap ${a.softcap}`
        : "Output projection",
      category: "output",
      outputs: a.head && !m.vocab ? [] : [a.head ? tensor("logits", [b, q, m.vocab], ["B", "S", "V"]) : hidden],
      params: cp.lmHead,
      parameterStatus: !m.vocab ? "unknown" : "estimated",
      details:
        outScale !== null && outScale !== 1
          ? [["输出缩放", String(outScale)]]
          : [],
      description: !m.vocab ? "将隐藏状态投影到词表，逻辑输出为 [B,S,V]。报告未公开 V，参数量和字节数未核算。" : `展示完整 S 位置的逻辑 logits，不采用生成器 last-token 优化。${a.tied ? "权重与 Embedding 共享，总量只计一次。" : ""}`,
    });
    edge(a.finalNorm ? "final-norm" : beforeHead, "lm-head");
    if(media) for(const [i,modality] of media.outputs.filter(x=>x!=="text").entries()){
      add("generate-"+modality,420+i*360,1100,{title:modalityNames[modality]+"生成接口",category:"output",inputs:[hidden],outputs:[],
        subtitle:media.family==="q25omni"?"Talker → Token2Wav":"生成路径",drill:modality==="audio"?"speech":"image-generation",description:"展开查看此检查点的生成步骤、数据流与输出表示。"});
      edges.push(optionalEdge("decoder","generate-"+modality,"生成条件"));
    }
    if (!media && a.mediaKeys.length) {
      for (const [id,title,keys,x] of [["external-vision","外挂视觉模块",externalMediaKeys(a,"vision"),440],["external-audio","外挂音频模块",externalMediaKeys(a,"audio"),860]] as const) {
        if(!keys.length)continue;
        add(id,x,0,{title,category:"input",subtitle:keys.join(", "),inputs:[],outputs:[],drill:id==="external-vision"?"vision":"audio",
          inactive:true,inactiveReason:"配置级接口",description:"公开配置声明的媒体分支，为语言主干提供可选条件。细化的特征布局与运行时激活状态需要相应处理器及实现。",
          details:[["配置节",keys.join("、")]]});
        edges.push(optionalEdge(id,"decoder",id==="external-vision"?"视觉条件":"音频条件"));
      }
    }
    if (a.mtp) {
      add("scope", 440, 880, {
        title: "多 token 预测分支 (MTP)",
        subtitle: `${a.mtp} MTP`,
        category: "block",
        inputs: [],
        outputs: [],
        inactive: true,
        description: "多 token 预测器读取主干条件并预测后续位置。该接口在图中单列，专用投影和权重不在主干小计内。",
        details: m.gallery?.sourceNote ? [["检查点说明",m.gallery.sourceNote]] : [],
      });
      edges.push(optionalEdge("decoder","scope","MTP 条件"));
    }
  } else if(media?.family==="q25omni" && view==="speech"){
    const talk=m.raw.talker_config as Record<string,unknown>;
    const wav=m.raw.token2wav_config as Record<string,unknown>;
    const dit=wav.dit_config as Record<string,unknown>;
    const vocoder=wav.bigvgan_config as Record<string,unknown>;
    add("condition",0,0,{title:"Thinker 条件表示",category:"input",inputs:[],outputs:[hidden],description:"语音生成受文本和多模态理解状态共同调节。"});
    add("talker",0,220,{title:"Talker · 语音编码",category:"block",inputs:[hidden],outputs:[],subtitle:`${talk.num_hidden_layers} 层 · H=${talk.hidden_size}`,description:"自回归预测语音单元；语音长度由实际生成决定。"});
    add("dit",0,440,{title:"Token2Wav · DiT",category:"operation",inputs:[],outputs:[],subtitle:`${dit.depth} 层`,
      description:"以语音单元为条件，DiT 预测声学流的更新方向，从噪声逐步恢复 Mel 特征。",
      details:[["DiT 层数 / 宽度",`${dit.depth} / ${dit.dim}`],["头数 / 单头宽度",`${dit.heads} / ${dit.head_dim}`],["输出 Mel 维度",String(dit.mel_dim)]]});
    add("vocoder",0,660,{title:"BigVGAN 声码器",category:"output",inputs:[],outputs:[],
      description:"将 Mel 特征送入多级上采样和残差卷积，逐级提高时间分辨率，输出时域波形。",
      details:[["输入 Mel 维度",String(vocoder.mel_dim)],["初始通道",String(vocoder.upsample_initial_channel)],["逐级上采样倍率",String(vocoder.upsample_rates)]]});
    edge("condition","talker",hidden);
    for(const [source,target,label] of [["talker","dit","语音单元"],["dit","vocoder","声学特征"]])
      edges.push({id:source+"-"+target,source,target,type:"smoothstep",sourceHandle:"out",targetHandle:"in",label});
  } else if (view === "vision" && positions && isM4) {
    const count = positions.visual,
      patches = count * 4;
    const pixels = tensor(
      "rgb_patch_pairs",
      [b, patches, 1176],
      ["B", "Npatch", "Dpatch"],
    );
    const visual = tensor(
      "visual_hidden",
      [b, patches, 1280],
      ["B", "Npatch", "Hv"],
    );
    const projected = tensor(
      "projected_patches",
      [b, patches, m.hidden],
      ["B", "Npatch", "H"],
    );
    const output = tensor(
      "vision_interface",
      [b, count, m.hidden],
      ["B", "Nvisual", "H"],
    );
    boundary("visual-input", 0, 0, "双帧 RGB Patch", pixels);
    add("temporal-patch", 0, 220, {
      title: "2 × 14 × 14 时空投影",
      category: "embedding",
      inputs: [pixels],
      outputs: [visual],
      params: 1176 * 1280,
      description:
        "静态图像复制成两帧；视频按相邻两帧分组，末尾缺帧时复制末帧。用无偏置线性投影嵌入 RGB patch。",
      formula: "v = W · vec(RGB[2,14,14])",
    });
    add("segment-vit", 0, 440, {
      title: "MiniMax ViT · 分段双向注意力",
      category: "block",
      inputs: [visual],
      outputs: [visual],
      description:
        "32 层 ViT-H 在段内进行跨帧注意力。每段最多含 4 个压缩帧，每个 80 维头沿时间、高度和宽度各旋转 26 维，另 2 维保持原值。",
      details: [
        ["视觉主干", "约 631M 参数（报告）"],
        ["位置表示", "三轴 RoPE，无 CLS 与绝对位置表"],
      ],
    });
    add("patch-project", 0, 660, {
      title: "逐 Patch 语言投影",
      category: "embedding",
      inputs: [visual],
      outputs: [projected],
      description: "先将每个视觉 patch 独立映射到语言宽度。",
      formula: "zᵢ = MLPproj(hᵢ)，激活函数为 GELU",
    });
    add("spatial-merge", 0, 880, {
      title: "2 × 2 空间合并",
      category: "embedding",
      inputs: [projected],
      outputs: [output],
      description:
        "每四个相邻 patch 投影向量按空间顺序拼接，以第二个 GELU MLP 生成一个语言侧视觉 token。",
      formula: "e = MLPmerge(concat(z₁,z₂,z₃,z₄))",
    });
    edge("visual-input", "temporal-patch", pixels);
    edge("temporal-patch", "segment-vit", visual);
    edge("segment-vit", "patch-project", visual);
    edge("patch-project", "spatial-merge", projected);
    if (!count || s.past)
      for (const { data } of nodes) {
        data.inactive = true;
        data.inactiveReason = s.past ? "Decode 复用前缀" : "当前无视觉输入";
      }
  } else if (view === "vision" && positions && media?.visionEncoder) {
    const v = media.visionEncoder, w = qwenVisionWeights(v,m.hidden);
    const patches = positions.visual * v.merge ** 2;
    const input = tensor("pixel_patches",[b,patches,v.channels*v.temporal*v.patch**2],["B","Npatch","Dpatch"]);
    const visual = tensor("vision_hidden",[b,patches,v.hidden],["B","Npatch","Hv"]);
    const output = tensor("vision_interface",[b,positions.visual,m.hidden],["B","Nvisual","H"]);
    boundary("patches",0,0,"时空 Patch 输入",input);
    add("patch-embed",0,220,{title:"时空 Patch 与位置嵌入",category:"embedding",inputs:[input],outputs:[visual],params:w.patch+w.position,
      description:"把每个时空 patch 投影到视觉宽度，加上按当前网格插值的可学习位置嵌入。",
      formula:"v = Conv3D(patch) + interpolate(Epos)",details:[["时间 × 高 × 宽",`${v.temporal} × ${v.patch} × ${v.patch}`],["位置表",`${v.positionEmbeddings} × ${v.hidden}`]]});
    add("vit",0,440,{title:"Vision Transformer",category:"block",inputs:[visual],outputs:[visual],params:w.vit,
      description:`${v.layers} 个视觉块对有效 patch 做视觉自注意力与逐位置 MLP。`,
      formula:"u = x + Attention(LN(x))\ny = u + MLP(LN(u))",details:[["视觉宽度",String(v.hidden)],["MLP 中间宽度",String(v.intermediate)]]});
    add("vision-merge",0,660,{title:"空间合并与语言投影",category:"embedding",inputs:[visual],outputs:[output],params:w.mainMerger,
      description:`对视觉特征归一化，每 ${v.merge} × ${v.merge} 个相邻 patch 拼接一次，再用两层 MLP 映射到语言宽度。`,
      formula:"u = concat_neighbors(LN(v))\ny = W₂ GELU(W₁u + b₁) + b₂", details:[["合并前后的位置数",`${patches} → ${positions.visual}`]]});
    edge("patches","patch-embed",input); edge("patch-embed","vit",visual); edge("vit","vision-merge",visual);
    if (!positions.visual || s.past) for (const {data} of nodes) {
      data.inactive=true; data.inactiveReason=s.past?"Decode 复用前缀":"当前无视觉输入";
    }
  } else if(media && positions && (view==="vision" || view==="audio")){
    const visual=view==="vision",n=visual?positions.visual:positions.audio,l=media.layout;
    const label=visual?"视觉":"音频";
    const output=tensor(label+"条件",[b,n,m.hidden],["B",visual?"Nvisual":"Naudio","H"]);
    const fields=visual?[["视觉编码层数",l.visionLayers],["视觉宽度",l.visionWidth],["Patch",l.patch],["空间合并",l.merge],["时间分组",l.temporal],["重采样 query 数",l.queries]]:[["音频编码层数",l.audioLayers],["音频宽度",l.audioWidth],["Mel bins",l.mel]];
    const inputFormat = visual ? (media.gridMerger ? "按时间组排列的空间 patch 网格" : "处理器接收图像或采样画面")
      : (l.mel ? `${l.mel} 个 Mel 频带` : "处理器接收音频并提取声学特征");
    add("media-source",0,0,{title:label+"输入",category:"input",inputs:[],outputs:[],subtitle:visual?"图像 / 采样画面":"有效声学特征",
      params:0,parameterStatus:"known",description:"从外部处理器接收当前样本的媒体输入，作为编码器的输入边界。",
      details:[["输入形式",inputFormat]]});
    add("media-encoder",0,220,{title:label+"编码 / 分词",category:"block",inputs:[],outputs:[],subtitle:"公开结构字段",
      description:visual ? "把图像或视频帧编码成视觉序列，供下游读取条件特征。" : "将声学输入编码为时间序列，供下游读取音频条件。",
      details:[["输入形式",inputFormat],...fields.filter(([,v])=>typeof v==="number").map(([k,v]):[string,string]=>[String(k),String(v)])]});
    add("media-interface",0,440,{title:label+"到语言条件",category:"operation",inputs:[],outputs:[output],subtitle:media.crossAttention?"交叉注意力接口":"语言条件接口",
      description:media.gridMerger && visual?"每个时间组保留 Hgrid × Wgrid / merge² 个视觉位置。":media.family==="q25omni"?"音频位置数为 floor(ceil(Mel 帧数 / 2) / 2)，来自该代处理器的卷积与池化规则。":"N 取输入场景的有效接口位置数，宽度展示语言侧的逻辑表示。"});
    // The encoder's internal activation shape is not known for every release.
    for(const [source,target] of [["media-source","media-encoder"],["media-encoder","media-interface"]])
      edges.push({id:source+"-"+target,source,target,type:"smoothstep",sourceHandle:"out",targetHandle:"in",label:"条件流"});
    if(!n||s.past)for(const node of nodes){node.data.inactive=true;node.data.inactiveReason=s.past?"Decode 复用前缀":"当前无"+label+"输入";}
  } else if(!media && (view==="vision" || view==="audio") && externalMediaKeys(a,view).length){
    const keys = externalMediaKeys(a,view);
    const label = view==="vision"?"视觉":"音频";
    for(const [i,key] of keys.entries()){
      const cfg=m.raw[key] as Record<string,unknown>;
      add(key,i*440,0,{title:`${label}配置 · ${key}`,path:key,subtitle:String(cfg.model_type??key),
        category:"block",inputs:[],outputs:[],
        description:`读取此检查点的 ${key} 配置。下游为语言主干的可选${label}条件接口；具体投影与特征排列以该模型实现为准。`,
        details:[["配置节",key],...configRows(cfg)]});
    }
    add("external-condition",0,240,{title:`${label}条件接口`,category:"operation",inputs:[],outputs:[],
      description:`将${label}分支的表示传给语言主干。本适配器记录配置级依赖，实际张量布局与组件权重尚未独立核算。`,
      details:[["配置来源",keys.join("、")]]});
    for(const key of keys)edges.push(optionalEdge(key,"external-condition",label+"条件"));
  } else if (view === "decoder") {
    a.profiles.forEach((prof, i) => {
      const weights = catalogLayerParams(m, prof);
      add(`block-${i}`, (i % 4) * 390, Math.floor(i / 4) * 220, {
        title: `${a.type === "nemotron_h" ? "Entry" : "Layer"} ${i}`,
        subtitle:
          prof.weightLayer === undefined
            ? prof.label
            : `${prof.label} · 权重 L${prof.weightLayer}${prof.pass === undefined ? "" : ` · 第 ${prof.pass + 1} 轮`}`,
        category:
          prof.kind === "ffn"
            ? "mlp"
            : [
                  "mamba",
                  "delta",
                  "kda",
                  "conv",
                  "mlstm",
                  "lightning",
                ].includes(prof.kind)
              ? "operation"
              : "attention",
        params: weights.total,
        drill: "layer",
        layerIndex: i,
        badge: prof.moe
          ? `${prof.experts}E · K${prof.topK}`
          : prof.nope
            ? "NoPE"
            : undefined,
        inputs: [stream],
        outputs: [stream],
        description: `第 ${i} 个块执行 ${prof.label}，其层内权重由混合算子、前馈及归一化组成。展开查看各分支的输入和输出。`,
        details: [
          ["混合算子（每次）", String(weights.attention)],
          ["前馈 / 专家", !prof.moe && !prof.intermediate ? "未纳入小计（宽度未披露）" : String(weights.mlp)],
          ["归一化", String(weights.norm)],
          ...(weights.residualGates ? [["逐通道残差门",String(weights.residualGates)] as [string,string]] : []),
          ["块内混合次数", String(prof.repeats)],
          ...(prof.repeats === 2 ? [["两次额外稠密前馈及归一化",String(6*m.hidden*prof.intermediate+2*m.hidden)] as [string,string]] : []),
        ],
      });
      if (i) edge(`block-${i - 1}`, `block-${i}`, stream);
    });
  } else if (view === "layer" && hc) {
    boundary("block-input", 0, 0, `Layer ${index} Input`, stream);
    const post = tensor(
      "post_gate",
      [b, q, a.hc],
      ["B", "S", "HC"],
      undefined,
      "float32",
    );
    const matrix = ["motif", "deepseek", "mhc"].includes(hc)
      ? tensor(
          "residual_mix",
          [b, q, a.hc, a.hc],
          ["B", "S", "HC", "HC"],
          undefined,
          "float32",
        )
      : undefined;
    const gates = matrix ? [post, matrix] : [post];
    const params = hyperGateParams(m, hc);
    for (const ffn of [false, true]) {
      const x = ffn ? 430 : 0,
        source = ffn ? "attn-add" : "block-input",
        read = ffn ? "ffn-pre" : "special-pre",
        normId = ffn ? "ffn-norm" : "input-norm",
        op = ffn ? "ffn" : "mixer",
        write = ffn ? "output" : "attn-add",
        branch = ffn ? "前馈" : "注意力";
      add(read, x, 220, {
        title: `${hcLabel} · ${branch}读取门`,
        category: "operation",
        inputs: [stream],
        outputs: [hidden, ...gates],
        description: `为本次${branch}读取并行残差流，同时生成写回所需的系数。`,
        calculation: hyperCalculation(m, hc, "read", ffn),
        params: params ?? 0,
        parameterStatus: params === undefined ? "unknown" : "estimated",
        details: [
          hcScope,
          ["流数 × 每路宽度", `${a.hc} × ${m.hidden}`],
          ...(hc === "ihc"
            ? [
                [
                  "门控参数分解",
                  `W[${2 * a.hc}, ${a.hc * m.hidden}] + ${2 * a.hc} 个偏置 + 2 个比例`,
                ] as [string, string],
              ]
            : []),
        ],
      });
      edge(source, read, stream);
      if (hc !== "gated") {
        norm(normId, x, 440);
        edge(read, normId);
      }
      if (ffn) ff(op, x, 660);
      else mixer(op, x, 660);
      edge(hc === "gated" ? read : normId, op);
      let out = op;
      if (a.type === "hy_v4_flash" && (!ffn || !p.moe)) {
        out = ffn ? "post-ffn" : "post-attn";
        norm(out, x, 880);
        edge(op, out);
      }
      const calculation = hyperCalculation(m, hc, "write", ffn);
      add(write, x, 1100, {
        title: `${hcLabel} · ${branch}写回`,
        category: "operation",
        inputs: [hidden, stream, ...gates],
        outputs: [stream],
        description: `将${branch}结果写回并行残差流，作为下一子层的状态。`,
        residualMix: true,
        calculation,
        params: 0,
        parameterStatus: "known",
      });
      edge(out, write);
      edge(source, write, stream, "residual");
      for (const gate of gates) edge(read, write, gate, "shared", gate.name);
    }
  } else if (view === "layer") {
    boundary("block-input", 0, 0, `Layer ${index} Input`, stream);
    if (a.norm === "special") {
      add("special-pre", 0, 220, {
        title: "Special Residual Transform",
        subtitle: a.type,
        category: "operation",
        inputs: [stream],
        outputs: [hidden],
        description:
          a.extras.join(" ") ||
          "此架构的残差门控/混合需参考具体模型代码，不按普通 pre-norm 精确展开。",
        drill: "auxiliary",
      });
      edge("block-input", "special-pre", stream);
    }
    const start = a.norm === "special" ? "special-pre" : "block-input";
    if (p.repeats === 2) {
      norm("lc-norm0", 0, 220);
      edge("block-input", "lc-norm0");
      mixer("mixer", 0, 440);
      edge("lc-norm0", "mixer");
      add("lc-add0", 0, 660, {
        title: "First Attention Residual",
        category: "operation",
      });
      edge("mixer", "lc-add0");
      edge("block-input", "lc-add0", hidden, "residual");
      norm("lc-ffnorm0", 0, 880);
      edge("lc-add0", "lc-ffnorm0");
      ff("ffn", 440, 880);
      edge("lc-ffnorm0", "ffn");
      add("lc-dense0", 0, 1100, {
        title: "First Dense MLP",
        params: 3 * m.hidden * p.intermediate,
        formula: "y = down(activation(gate(x)) ⊙ up(x))",
        details: [["权重分解", `3 × ${m.hidden} × ${p.intermediate}`]],
        subtitle: `I=${p.intermediate}`,
        category: "mlp",
        description: "该 dense 分支与快捷 MoE 并行。",
      });
      edge("lc-ffnorm0", "lc-dense0");
      add("lc-add1", 0, 1320, {
        title: "First Dense Residual",
        category: "operation",
      });
      edge("lc-dense0", "lc-add1");
      edge("lc-add0", "lc-add1", hidden, "residual");
      norm("lc-norm1", 0, 1540);
      edge("lc-add1", "lc-norm1");
      mixer("lc-attn1", 0, 1760);
      edge("lc-norm1", "lc-attn1");
      add("lc-add2", 0, 1980, {
        title: "Second Attention Residual",
        category: "operation",
      });
      edge("lc-attn1", "lc-add2");
      edge("lc-add1", "lc-add2", hidden, "residual");
      norm("lc-ffnorm1", 0, 2200);
      edge("lc-add2", "lc-ffnorm1");
      add("lc-dense1", 0, 2420, {
        title: "Second Dense MLP",
        params: 3 * m.hidden * p.intermediate,
        description: "第二个稠密前馈分支将注意力输出升维、门控并降回隐藏宽度，随后与快捷专家分支汇合。",
        formula: "y = down(activation(gate(x)) ⊙ up(x))",
        details: [["权重分解", `3 × ${m.hidden} × ${p.intermediate}`]],
        subtitle: `I=${p.intermediate}`,
        category: "mlp",
      });
      edge("lc-ffnorm1", "lc-dense1");
      add("output", 0, 2640, {
        title: "Add Dense + Shortcut MoE",
        category: "operation",
        inputs: [
          hidden,
          { ...hidden, name: "shortcut_moe" },
          { ...hidden, name: "residual" },
        ],
      });
      edge("lc-dense1", "output");
      edge("ffn", "output", hidden, "shared");
      edge("lc-add2", "output", hidden, "residual");
    } else if (a.norm === "post") {
      mixer("mixer", 0, 220);
      norm("mixer-norm", 0, 440);
      add("attn-add", 0, 660, {
        title: "Residual Add",
        category: "operation",
      });
      edge(start, "mixer");
      edge("mixer", "mixer-norm");
      edge("mixer-norm", "attn-add");
      edge(start, "attn-add", hidden, "residual");
      ff("ffn", 440, 220);
      norm("ffn-norm", 440, 440);
      add("output", 440, 660, {
        title: "Residual Add",
        category: "operation",
      });
      edge("attn-add", "ffn");
      edge("ffn", "ffn-norm");
      edge("ffn-norm", "output");
      edge("attn-add", "output", hidden, "residual");
    } else if (a.norm === "parallel") {
      norm("input-norm", 0, 220);
      mixer("mixer", 0, 440);
      ff("ffn", 440, 440);
      add("output", 220, 660, {
        title: "Parallel Residual Add",
        category: "operation",
        inputs: [
          hidden,
          { ...hidden, name: "attention" },
          { ...hidden, name: "ffn" },
        ],
        formula: "residual + attention(norm(x)) + mlp(norm(x))",
      });
      edge(start, "input-norm");
      edge("input-norm", "mixer");
      edge("input-norm", "ffn");
      edge("mixer", "output");
      edge("ffn", "output");
      edge(start, "output", hidden, "residual");
    } else if (a.text.hybrid_override_pattern) {
      norm("input-norm", 0, 220);
      edge(start, "input-norm");
      if (p.kind === "ffn") ff("ffn", 0, 440);
      else mixer("mixer", 0, 440);
      add("output", 0, 660, { title: "Residual Add", category: "operation" });
      edge("input-norm", p.kind === "ffn" ? "ffn" : "mixer");
      edge(p.kind === "ffn" ? "ffn" : "mixer", "output");
      edge(start, "output", hidden, "residual");
    } else {
      norm("input-norm", 0, 440);
      mixer("mixer", 0, 660);
      add("attn-add", 0, 1100, {
        title:
          a.norm === "special"
            ? "Special Residual Merge"
            : "Attention Residual",
        ...residualGate,
        category: "operation",
        inputs: [hidden, stream],
        outputs: [stream],
      });
      edge(start, "input-norm");
      edge("input-norm", "mixer");
      if (a.norm === "sandwich") {
        norm("post-attn", 0, 880);
        edge("mixer", "post-attn");
        edge("post-attn", "attn-add");
      } else edge("mixer", "attn-add");
      edge(start, "attn-add", stream, "residual");
      norm("ffn-norm", 440, 440);
      ff("ffn", 440, 660);
      add("output", 440, 1100, {
        title:
          a.norm === "special" ? "Special Residual Merge" : "FFN Residual",
        ...residualGate,
        category: "operation",
        inputs: [hidden, stream],
        outputs: [stream],
      });
      edge("attn-add", "ffn-norm", stream);
      edge("ffn-norm", "ffn");
      if (a.norm === "sandwich") {
        norm("post-ffn", 440, 880);
        edge("ffn", "post-ffn");
        edge("post-ffn", "output");
      } else edge("ffn", "output");
      edge("attn-add", "output", stream, "residual");
      const visualTap = (m.omni?.vision.deepstack ?? media?.deepstack)?.[index];
      if (visualTap !== undefined && s.past === 0) {
        const count = m.omni ? omniMediaLayout(m.omni, s.omniMedia ?? defaultOmniMedia).visualTokens : positions?.visual ?? 0;
        if (count) {
          const features = tensor("deepstack_visual_features", [b,count,m.hidden], ["B","Nvisual","H"]);
          boundary("deepstack-source", 880, 1100, `Vision L${visualTap} · merged features`, features);
          add("deepstack-add",440,1320,{
            title:"DeepStack Visual Injection", category:"operation", inputs:[stream,features],outputs:[stream],
            description:`完成语言主干 L${index} 后，将视觉层 ${visualTap} 的合并特征逐位置加到图像 / 视频 token。`,
            formula:"hidden[visual_mask] += deepstack_features",
          });
          edge("output","deepstack-add",stream);
          edge("deepstack-source","deepstack-add",features,"shared");
        }
      }
      if (p.repeats > 1)
        add("repeat-note", 880, 660, {
          title: "Repeated Attention Sublayers",
          subtitle: `${p.repeats} MLA per declared block`,
          category: "operation",
          inputs: [hidden],
          outputs: [hidden],
          description:
            "LongCat 每个声明块含两次 MLA/两次 dense FFN 与快捷 MoE。当前块视图为接口级摘要，不能作为逐算子执行顺序。",
          drill: "auxiliary",
        });
    }
  } else if (view === "attention") {
    boundary("mixer-input", 0, 0, `${p.label} Input`);
    if (p.kind === "msa2") {
      const w = msa2Weights(m),
        [cache, pooled] = catalogState(m, s, p);
      const query = tensor(
        "query",
        [b, q, p.heads, p.headDim],
        ["B", "S", "Nq", "D"],
      );
      const idxQ = tensor(
        "index_queries",
        [b, q, msa2.indexHeads, msa2.indexDim],
        ["B", "S", "Ni", "Di"],
      );
      const blocks = tensor(
        "selected_blocks",
        [b, q, Math.min(msa2.topK, Math.ceil(total / msa2.block))],
        ["B", "S", "K"],
        "每个查询可见块数的上界，含必保留的首块与局部块。",
        "int32",
      );
      const ctx = tensor(
        "context",
        [b, q, p.heads * p.valueDim],
        ["B", "S", "Nq×Dv"],
      );
      add("q-proj", 0, 220, {
        title: "MSA2 主查询",
        category: "attention",
        outputs: [query],
        params: w.q,
        description:
          "投影出 128 个查询头，做头内归一化并在每头的 64 个通道上施加 RoPE。",
        formula: "Q = partial_RoPE(QK_norm(reshape(Wq x)))",
        details: [["计数范围", "仅投影矩阵"]],
      });
      add("kv-proj", 430, 220, {
        title: "共享 KV · 单头 MQA",
        category: "attention",
        outputs: [cache],
        params: w.sharedKV,
        description:
          "当前 token 投影为一个 256 维向量并写入历史缓存。K 使用旋转后的 64 维和 192 个非旋转通道；V 只读取后 192 维。",
        formula: "Kⱼ = [RoPE(cᴿⱼ), cᴺⱼ], Vⱼ = cᴺⱼ",
        details: [["计数范围", "仅共享投影矩阵"]],
      });
      const tapped = index >= msa2.lookahead;
      if (tapped)
        boundary("lookahead-source", 860, 0, "前两层的注意力后残差", {
          ...hidden,
          name: "lookahead_residual",
        });
      add("sparse-indexer", 860, 220, {
        title: "MSA2 · 四键池化与选块",
        category: "attention",
        inputs: [tapped ? { ...hidden, name: "lookahead_residual" } : hidden],
        outputs: [pooled, idxQ, blocks],
        params: w.index,
        description:
          "本层的 16 个索引查询头与一个键头均为 128 维，归一化后对其中 64 维施加 RoPE。每 4 个连续键用学习查询加权池化。对每块的全部索引头和池化键取最大分数，选择至多 128 块。",
        formula:
          "k̄ = Σ softmax(qpool · k / √128) k\nscore(block) = max(head, pool, qᴵ · k̄ / √128)",
        details: [
          [
            "索引输入",
            tapped
              ? `L${index - 2} 残差，经 L${index} 自己的归一化`
              : "前两层使用本层注意力输入",
          ],
          ["计数范围", "索引 Q/K 投影和学习池化查询，归一化权重未细分"],
        ],
      });
      edge("mixer-input", "q-proj");
      edge("mixer-input", "kv-proj");
      edge(
        tapped ? "lookahead-source" : "mixer-input",
        "sparse-indexer",
        tapped ? { ...hidden, name: "lookahead_residual" } : hidden,
      );
      add("attention-core", 220, 480, {
        title: "MSA2 · 块稀疏注意力",
        category: "attention",
        inputs: [query, cache, blocks],
        outputs: [ctx],
        params: 0,
        parameterStatus: "known",
        description:
          "128 个主查询头共享同一选块集合。首块与查询所在的局部块总会保留。在选中块内对未压缩键执行因果 softmax，读取非旋转值并拼接各头。每个查询的预算为 2,048 个位置。",
        formula: "oₕ = Σⱼ softmax(Qₕ Kⱼᵀ / √256) · Vⱼ，j ∈ selected 且 j ≤ i",
      });
      edge("q-proj", "attention-core", query);
      edge("kv-proj", "attention-core", cache);
      edge("sparse-indexer", "attention-core", blocks, "shared");
      add("out-proj", 220, 700, {
        title: "MSA2 输出投影",
        category: "attention",
        inputs: [ctx],
        params: w.out,
        description: "拼接每个头的 192 维值读出，再投影回 7,168 维残差流。",
        formula: "y = Wo · concat(o₁,…,o₁₂₈)",
      });
      edge("attention-core", "out-proj", ctx);
    } else if (p.kind === "ffn") {
      ff("ffn", 0, 220);
      edge("mixer-input", "ffn");
    } else if (p.kind==="cross" && positions) {
      const features=tensor("visual_condition",[b,positions.visual,m.hidden],["B","Nvisual","H"]);
      boundary("visual-memory",440,0,"视觉条件 / 外部 KV",features);
      add("cross-core",0,220,{title:"Gated Visual Cross-Attention",category:"attention",inputs:[hidden,features],outputs:[hidden],
        description:"用当前文本作为查询读取视觉条件，再将门控更新加入残差。此层的媒体 KV 单独存储，尚未计入缓存汇总。"});
      edge("mixer-input","cross-core");edge("visual-memory","cross-core",features,"shared");
    } else if (["attention", "mla", "dsa"].includes(p.kind)) {
      const isMLA = a.kvRank > 0,
        keys = p.window
          ? Math.min(s.past, Math.max(0, p.window - 1)) + q
          : total;
      const query = tensor(
          "query",
          [b, p.heads, q, p.headDim],
          ["B", "Nq", "S", "Dq"],
        ),
        key = tensor(
          "key",
          [b, isMLA ? p.heads : p.kvHeads, keys, p.headDim],
          ["B", "Nkv", "Klen", "Dq"],
        ),
        value = tensor(
          "value",
          [b, isMLA ? p.heads : p.kvHeads, keys, p.valueDim],
          ["B", "Nkv", "Klen", "Dv"],
        );
      add("q-proj", 0, 220, {
        title: isMLA ? "Query Low-rank / Projection" : "Query Projection",
        subtitle:
          isMLA && a.qRank
            ? `H → ${a.qRank} → Nq×Dq`
            : `${p.heads} heads × ${p.headDim}`,
        category: "attention",
        outputs: [query],
        params: ap?.query ?? 0,
        formula: isMLA && a.qRank ? "Q = Wq_b · RMSNorm(Wq_a · x)" : "Q = reshape(Linear_q(x))",
        linear: { input: m.hidden, output: p.heads * p.headDim },
        description: `${a.qkNorm === "none" ? "" : `QK norm: ${a.qkNorm}. `}${a.type.startsWith("inkling2") ? "使用可学习的相对位置偏置。" : p.nope ? "NoPE：该层不添加旋转位置编码。" : "RoPE 仅改变位置相位，不改变张量形状。"} QK/V 通道允许不同。`,
        details,
      });
      edge("mixer-input", "q-proj");
      if (isMLA && p.source !== p.index) {
        add("kv-cache", 440, 440, {
          title: `Shared KV from Layer ${p.source}`,
          subtitle: "Read existing latent cache",
          category: "input",
          inputs: [],
          outputs: catalogState(m, s, p),
          params: 0,
          parameterStatus: "known",
          description: "当前层直接读取来源层的潜在 KV；缓存容量归入来源层。",
        });
      } else {
        add("kv-proj", 440, 220, {
          title: isMLA ? "Latent KV Projection" : "Key / Value Projections",
          subtitle: isMLA
            ? `Rkv=${a.kvRank}, Dr=${a.ropeDim}`
            : `${p.kvHeads} KV heads`,
          category: "attention",
          outputs: isMLA
            ? catalogState(m, { ...s, past: 0 }, p)
            : [key, value].map((t) => ({
                ...t,
                shape: [b, p.kvHeads, q, t.shape[3]],
                symbols: ["B", "Nkv", "S", t.symbols[3]],
              })),
          params: ap?.kv ?? 0,
          linear: {
            input: m.hidden,
            output: isMLA ? a.kvRank + a.ropeDim : p.kvHeads * p.headDim,
          },
          description: isMLA
            ? "MLA 将隐藏状态压缩为 KV latent 与独立 RoPE key；吸收投影可在低秩空间 attention。图中另列等价展开 K/V 形状。"
            : "GQA/MHA 的 K、V 投影。可见长度由窗口和当前 chunk 决定；持久缓存另见缓存页。",
          details: [
            ["expanded K", shapeText(key.shape)],
            ["expanded V", shapeText(value.shape)],
            [
              "K=V projection",
              String(a.text.attention_k_eq_v === true && !p.window),
            ],
          ],
        });
        edge("mixer-input", "kv-proj");
        const fresh = nodes.find((n) => n.id === "kv-proj")!.data.outputs;
        const previous = isMLA
          ? catalogState(m, { ...s, sequence: 0 }, p)
          : [key, value].map((t) => ({
              ...t,
              name: `past_${t.name}`,
              shape: [b, p.kvHeads, Math.max(0, keys - q), t.shape[3]],
              symbols: ["B", "Nkv", "Pcache", t.symbols[3]],
            }));
        add("past-kv", 880, 0, {
          title: "Previous KV State",
          category: "input",
          inputs: [],
          outputs: previous,
          description: "前一轮保留的状态；不由本次 token 投影生成。",
        });
        add("kv-cache", 440, 440, {
          title: "KV Cache Update",
          category: "operation",
          inputs: [...fresh, ...previous],
          outputs: isMLA ? catalogState(m, s, p) : [key, value],
          params: 0,
          parameterStatus: "known",
          description:
            "合并历史状态与当前投影；本次可见键长度与持久保留长度分别展示。",
          formula: "visible_KV = cache_update(previous_KV, current_KV)",
          details: [
            ["visible keys", String(keys)],
            [
              "retained state",
              catalogState(m, s, p)
                .map((t) => shapeText(t.shape))
                .join(" / "),
            ],
          ],
        });
        edge("kv-proj", "kv-cache", fresh[0]);
        edge("past-kv", "kv-cache", previous[0], "shared");
      }
      if (isMLA) {
        add("kv-expand", 440, 600, {
          title: "Equivalent KV Expansion",
          category: "attention",
          params: ap?.expansion ?? 0,
          inputs: catalogState(m, s, p),
          outputs: [key, value],
          description:
            "逻辑展开 latent 为各 head 的 K/V；吸收投影后端可保持低秩计算。",
        });
        edge("kv-cache", "kv-expand", catalogState(m, s, p)[0]);
      }
      if (p.kind === "dsa") {
        const sc = recLocal(a.text.sparse_attention_config)
          ? a.text.sparse_attention_config
          : recLocal(a.text.sparse_config)
            ? a.text.sparse_config
            : recLocal(a.text.dsa_config)
              ? a.text.dsa_config
              : a.text;
        const reuseSelection =
          (Array.isArray(a.text.indexer_types) &&
            a.text.indexer_types[p.weightLayer ?? index] === "shared") ||
          (a.type === "glm_moe_dsa" && !!p.pass);
        const budget =
          Number(
            sc.index_topk ??
              sc.index_top_k ??
              sc.indexer_budget ??
              sc.sparse_topk_blocks ??
              sc.sparse_topk ??
              (sc !== a.text ? sc.topk : undefined),
          ) || null;
        add("sparse-indexer", 880, 440, {
          title: reuseSelection
            ? "Reuse Sparse Indices"
            : "Sparse Index Selection",
          subtitle: budget
            ? `Configured budget ${budget}`
            : "Model-specific indexer",
          category: "operation",
          inputs: [hidden],
          outputs: budget
            ? [
                tensor(
                  "selected_indices",
                  [
                    b,
                    q,
                    Math.min(
                      budget,
                      sc.sparse_topk_blocks
                        ? Math.ceil(
                            total / Number(sc.sparse_block_size ?? 128),
                          )
                        : total,
                    ),
                  ],
                  ["B", "S", "K"],
                  "逻辑候选上限；块粒度/额外窗口依具体模型，最终索引由运行时数据决定。",
                  "int32",
                ),
              ]
            : [],
          description:
            "DSA / QSA / MiniMax sparse attention 的索引维度见配置。不同索引器不假定同一个打分公式或缓存布局。",
          details: Object.entries(sc)
            .filter(
              ([, v]) => typeof v === "number" || typeof v === "boolean",
            )
            .slice(0, 15)
            .map(([k, v]) => [k, String(v)]),
        });
        edge("mixer-input", "sparse-indexer");
      }
      const firstPassKV =
        a.type === "glm_moe_dsa" && p.pass
          ? catalogState(m, s, a.profiles[p.weightLayer!])
          : [];
      if (firstPassKV.length)
        add("first-pass-kv", 880, 600, {
          title: `First-pass KV · Layer ${p.weightLayer}`,
          category: "input",
          inputs: [],
          outputs: firstPassKV,
          description: "第二轮同时读取首轮选中的稀疏位置及本轮局部窗口。",
        });
      const selectedIdx =
        p.kind === "dsa"
          ? nodes.find((n) => n.id === "sparse-indexer")?.data.outputs[0]
          : undefined;
      const attnCap =
        typeof a.text.attn_logit_softcapping === "number"
          ? a.text.attn_logit_softcapping
          : typeof a.text.softcap_attn === "number"
            ? a.text.softcap_attn
            : null;
      add("attention-core", 220, 840, {
        title: p.kind === "dsa" ? "Sparse Attention Core" : "Attention Core",
        subtitle: `${p.window ? "Local" : "Causal"} · ${p.gated ? "output gate" : "standard output"}`,
        category: "attention",
        inputs: [
          query,
          key,
          value,
          ...firstPassKV,
          ...(selectedIdx ? [selectedIdx] : []),
        ],
        params: 0,
        parameterStatus: "known",
        outputs: [
          tensor(
            "context",
            [b, q, p.heads * p.valueDim],
            ["B", "S", "Nq×Dv"],
          ),
        ],
        description:
          p.kind === "dsa"
            ? "只聚合运行时选中的位置；不伪造完整稠密 score 作为实际分配。"
            : "矩阵乘、mask 与 softmax 的逻辑路径；融合内核可能不分配完整分数。",
        formula:
          p.kind === "dsa"
            ? "attend(Q, selected_K, selected_V)"
            : "softmax(QKᵀ × scale + mask) V",
        details: [
          ["dense-equivalent scores", `[${b}, ${p.heads}, ${q}, ${keys}]`],
          [
            "scale",
            String(
              a.type.startsWith("gemma4")
                ? 1
                : a.text.query_pre_attn_scalar
                  ? Number(a.text.query_pre_attn_scalar) ** -0.5
                  : p.headDim ** -0.5,
            ),
          ],
          ["sink", String(catalogLayerSink(a, p))],
          ["activation gate", String(p.gated)],
          ...(attnCap !== null
            ? [["attention softcap", String(attnCap)] as [string, string]]
            : []),
        ],
      });
      edge("q-proj", "attention-core", query);
      edge(isMLA ? "kv-expand" : "kv-cache", "attention-core", key);
      edge(isMLA ? "kv-expand" : "kv-cache", "attention-core", value);
      if (firstPassKV.length)
        edge("first-pass-kv", "attention-core", firstPassKV[0], "shared");
      if (p.kind === "dsa")
        edge(
          "sparse-indexer",
          "attention-core",
          selectedIdx ?? hidden,
          "shared",
          "selected positions",
        );
      add("out-proj", 220, 1060, {
        params: ap?.output ?? 0,
        linear: { input: p.heads * p.valueDim, output: m.hidden },
        title: p.gated ? "Output Gate + Projection" : "Output Projection",
        formula: p.gated ? "output = Linear_out(gated_context)" : "output = Linear_out(context)",
        subtitle: `${p.heads * p.valueDim} → ${m.hidden}`,
        category: "attention",
        inputs: [
          tensor(
            "context",
            [b, q, p.heads * p.valueDim],
            ["B", "S", "Nq×Dv"],
          ),
        ],
        description:
          "门控 granularity / activation 和温度由架构定义；配置保留原始字段。",
      });
      edge(
        "attention-core",
        "out-proj",
        tensor("context", [b, q, p.heads * p.valueDim], ["B", "S", "Nq×Dv"]),
      );
    } else if (p.kind === "mamba3" || p.kind === "difftpa") {
      const state = catalogState(m, s, p);
      const recurrent = p.kind === "mamba3";
      const signal = Number(a.text.num_signal_heads_diff);
      const rank = Number(a.text.tpa_rank);
      const readoutWidth = recurrent ? 2*m.hidden : signal*p.valueDim;
      const readout = tensor("mixer_readout",[b,q,readoutWidth],["B","S","Cmixer"]);
      add("input-proj", 0, 220, {
        title: recurrent
          ? "Mamba-3 MIMO Projection"
          : "Factorized K/V Projections",
        category: "operation",
        ...(mxp && "inputProj" in mxp ? { params: mxp.inputProj } : {}),
        subtitle: recurrent
          ? `MIMO rank ${a.text.mamba_mimo_dim}`
          : `TPA rank ${rank}`,
        description: recurrent
          ? "从输入产生选择性状态更新与读出参数。"
          : "每个 token 的 K 和 V 分别由头因子与特征因子相乘得到。",
      });
      edge("mixer-input", "input-proj");
      const pastState = catalogState(m, { ...s, sequence: 0 }, p);
      add("state-in", 440, 220, {
        title: recurrent ? "Previous SSM State" : "Previous Expanded K/V",
        description: recurrent ? "读取上一时间步的状态矩阵，供选择性扫描更新。" : "读取历史 token 的键和值，供本次差分注意力使用。",
        parameterStatus: "known",
        category: "input",
        inputs: [],
        outputs: pastState,
      });
      add("state-update", 0, 440, {
        title: recurrent
          ? "Mamba-3 Trapezoidal State Update"
          : "Differential Tensor-product Attention",
        subtitle: recurrent
          ? "Selective SSM"
          : `${signal} signal + ${p.kvHeads} noise heads`,
        category: "attention",
        ...(mxp && "stateUpdate" in mxp ? { params: mxp.stateUpdate } : {}),
        inputs: [hidden, ...pastState],
        outputs: [readout, ...state],
        description: recurrent
          ? "更新 FP32 主状态并执行多输入、多输出读出。"
          : "用噪声头对信号头的注意力结果做差分，再门控输出。发布实现存储展开的 K/V。",
        details:
          !recurrent && typeof a.text.softcap_attn === "number"
            ? [["attention softcap", String(a.text.softcap_attn)]]
            : [],
      });
      edge("input-proj", "state-update");
      edge("state-in", "state-update", pastState[0], "shared");
      add("out-proj", 0, 660, {
        title: "Output Projection",
        category: "operation",
        description: "把本层混合器的读出结果线性投影回主干隐藏维度。",
        formula: "output = readout @ W_outᵀ",
        inputs:[readout],linear:{input:readoutWidth,output:m.hidden},params:readoutWidth*m.hidden,
      });
      edge("state-update", "out-proj", readout);
    } else if (
      ["delta", "kda", "lightning", "mamba", "conv", "mlstm"].includes(p.kind)
    ) {
      const states = catalogState(m, s, p),
        r = a.recurrent;
      const delta = p.kind === "delta" && r && ["olmicro","qwen3_5_text"].includes(a.type) ? r : null;
      add("state-in", 440, 0, {
        title: "Previous Recurrent State",
        subtitle: "Fixed-size state, not token KV",
        category: "input",
        inputs: [],
        outputs: states,
        description:
          "这些状态随 token 更新，主体容量不随历史长度线性增加。不是普通 Attention 的 KV cache。",
      });
      add("input-proj", 0, 220, {
        title:
          p.kind === "mamba"
            ? "Input-dependent SSM Parameters"
            : "Input Projections & Gates",
        subtitle: p.label,
        category: "operation",
        outputs: [hidden],
        ...(mxp && "inputProj" in mxp ? { params: mxp.inputProj } : {}),
        description:
          "生成 Q/K/V 或 SSM 的 x/B/C/dt 与门控。具体打包布局因模型而异。",
        details: r
          ? [
              ["state heads", String(r.heads)],
              ["key dim", String(r.keyDim)],
              ["value dim", String(r.valueDim)],
              ["conv kernel", String(r.kernel)],
            ]
          : [],
      });
      if (r) {
        const channels =
          p.kind === "mamba"
            ? 2 * r.heads * r.valueDim + 2 * r.groups * r.stateSize + r.heads
            : 2 * r.groups * r.keyDim +
              2 * r.heads * r.valueDim +
              2 * r.heads;
        const projected = tensor(
          "packed_mixer_projection",
          [b, q, channels],
          ["B", "S", "Cmixer"],
          "逻辑拼接接口；不同实现可拆分多个 Linear。",
        );
        nodes.find((n) => n.id === "input-proj")!.data.outputs = [projected];
      }
      edge("mixer-input", "input-proj");
      add("short-conv", 0, 440, {
        title:
          p.kind === "mlstm"
            ? "Input/Forget Gates"
            : "Short Convolution / Gate",
        subtitle: p.kind === "conv" ? "LIV: C × Conv(B × x)" : p.label,
        category: "operation",
        ...(mxp && "shortConv" in mxp
          ? {
              params: mxp.shortConv,
              ...(mxp.shortConv === 0
                ? { parameterStatus: "known" as const }
                : {}),
            }
          : {}),
        ...(delta ? {
          formula:"q, k, v ← SiLU(causal_depthwise_conv(q, k, v))",
          details:[["卷积形式",a.type==="olmicro"?"Q、K、V 各自使用独立的因果卷积。":"拼接 Q、K、V 并执行逐通道因果卷积。"] as [string,string]]} : {}),
        description:
          p.kind === "conv"
            ? "输入分为 B、C、x，先对 B×x 作短卷积，再乘 C 和输出投影。"
            : "局部卷积补充近期信息；衰减/更新门由输入决定。",
      });
      const projected = nodes.find((n) => n.id === "input-proj")!.data
        .outputs[0];
      nodes.find((n) => n.id === "short-conv")!.data.inputs = [projected];
      nodes.find((n) => n.id === "short-conv")!.data.outputs = [projected];
      edge("input-proj", "short-conv", projected);
      const readoutWidth = p.kind === "conv" ? m.hidden : r ? r.heads * r.valueDim : undefined;
      const readout = readoutWidth ? tensor("mixer_readout",[b,q,readoutWidth],["B","S","Cmixer"]) : hidden;
      add("state-update", 0, 660, {
        title: `${p.label} State Update`,
        subtitle: "Recurrent / chunkwise equivalent",
        category: "attention",
        ...(mxp && "stateUpdate" in mxp
          ? {
              params: mxp.stateUpdate,
              ...(mxp.stateUpdate === 0
                ? { parameterStatus: "known" as const }
                : {}),
            }
          : {}),
        ...(delta ? {
          formula: `β = ${a.text.linear_allow_neg_eigval === true ? "2 · " : ""}sigmoid(b)\ndecay = exp(−exp(A_log) · softplus(a + dt_bias))\nA = decay ⊙ Sprev\nS = A + β k (v − kᵀA)ᵀ\no = RMSNorm(qᵀS) ⊙ SiLU(z)`,
        } : {}),
        inputs: [projected, ...states],
        outputs: [
          readout,
          ...states.map((t) => ({ ...t, name: `next_${t.name}` })),
        ],
        description:
          p.kind === "mamba"
            ? "选择性 SSM 更新状态，再通过 C 读出；Mamba-2 的 state 维度由 heads/head_dim/state_size 确定。"
            : p.kind === "kda" || p.kind === "delta"
              ? "按 Delta rule 更新记忆矩阵；KDA 使用细粒度遗忘门。块扫描与递归解码是同一逻辑序列的不同执行方式。"
              : "门控递归更新；保留模型专用归一化、稳定化状态的说明。",
        details: [
          ["history length", String(total)],
          ["cache growth", "主体状态固定；卷积缓冲固定"],
          ["scope", "标出的状态为可推导部分，不包含全部内核工作区"],
        ],
      });
      edge("short-conv", "state-update", projected);
      edge("state-in", "state-update", states[0] ?? hidden, "shared");
      add("out-proj", 0, 880, {
        title: "Readout / Output Projection",
        description: "对序列混合器的读出结果作线性投影，使其宽度与残差流一致。",
        formula: "output = readout @ W_outᵀ",
        inputs:[readout],
        ...(readoutWidth ? {params:readoutWidth*m.hidden,linear:{input:readoutWidth,output:m.hidden},
          details:[["投影权重", `[${m.hidden}, ${readoutWidth}]`] as [string,string]]} : {}),
        subtitle: "Return to hidden stream",
        category: "operation",
      });
      edge("state-update", "out-proj",readout);
    } else if (p.kind === "csa") {
      const csaQuery = tensor(
        "query",
        [b, q, p.heads, m.headDim],
        ["B", "S", "Nq", "D"],
      );
      const local = tensor(
        "window_kv",
        [b, Math.min(total, m.slidingWindow ?? 128), m.headDim],
        ["B", "W", "D"],
      );
      const comp = tensor(
        "compressed_kv",
        [b, p.ratio ? Math.floor(total / p.ratio) : 0, m.headDim],
        ["B", "C", "D"],
        "当前层按压缩率分组，保留已完成的压缩条目。",
      );
      add("q-proj", 0, 220, {
        title: "Query Low-rank Projection",
        description: "先将隐藏向量压缩到查询秩 Rq，对瓶颈做归一化，再展开为各头的查询向量。",
        formula: "Q = Wq_b · RMSNorm(Wq_a · x)",
        params: m.hidden*a.qRank + a.qRank + a.qRank*p.heads*p.headDim,
        details: [["参数分解", `${m.hidden} × ${a.qRank} + ${a.qRank} + ${a.qRank} × ${p.heads * p.headDim}`]],
        subtitle: `Rq=${String(a.text.q_lora_rank)}`,
        category: "attention",
        outputs: [csaQuery],
      });
      edge("mixer-input", "q-proj");
      add("kv-proj", 440, 220, {
        title: p.ratio ? "SWA + Compressed KV" : "SWA KV",
        subtitle: p.ratio
          ? `r=${p.ratio} · ${p.ratio >= 128 ? "HCA" : "CSA"}`
          : "No global compression",
        category: "attention",
        ...(mxp && "kvProj" in mxp ? { params: mxp.kvProj } : {}),
        outputs: [local, ...(p.ratio ? [comp] : [])],
        description:
          "CSA 与 HCA 具有不同压缩窗口、索引与缓冲状态。这里给出已完成压缩条目的逻辑宽度；重叠窗口/临时缓存未纳入。",
      });
      edge("mixer-input", "kv-proj");
      const context = tensor("context",[b,q,p.heads*p.headDim],["B","S","Nq×D"]);
      add("attention-core", 220, 440, {
        title:
          p.ratio >= 128
            ? "HCA Compressed Attention"
            : "CSA Sparse Attention",
        subtitle: "Local + compressed positions",
        category: "attention",
        ...(mxp && "core" in mxp ? { params: mxp.core } : {}),
        inputs: [csaQuery, local, ...(p.ratio ? [comp] : [])],
        outputs: [context],
        description:
          "HCA 对高压缩条目计算注意力，CSA 使用索引选择；均结合局部窗口。",
      });
      edge("q-proj", "attention-core", csaQuery);
      edge("kv-proj", "attention-core", local);
      add("out-proj", 220, 660, {
        title: "Grouped Output Projection",
        description: "分组投影先压缩每组头的输出，再将组内的低秩结果合并回主干宽度。",
        formula: "concat(grouped_linear(context)) → output_linear",
        inputs:[context],
        details:[["拼接各组的低秩宽度",String(Number(a.text.o_groups)*Number(a.text.o_lora_rank))]],
        params: (p.heads * p.headDim + Number(a.text.o_groups) * m.hidden) * Number(a.text.o_lora_rank),
        subtitle: `groups=${a.text.o_groups}, rank=${a.text.o_lora_rank}`,
        category: "attention",
      });
      edge("attention-core", "out-proj", context);
    } else if (p.kind === "cca") {
      const query = tensor(
          "q",
          [b, p.heads, q, p.headDim],
          ["B", "Nq", "S", "D"],
        ),
        key = tensor(
          "k",
          [b, p.kvHeads, q, p.headDim],
          ["B", "Nkv", "S", "D"],
        ),
        value = tensor(
          "v",
          [b, p.kvHeads, q, p.valueDim],
          ["B", "Nkv", "S", "Dv"],
        ),
        ccaContext = tensor(
          "context",
          [b, q, p.heads * p.valueDim],
          ["B", "S", "Nq×Dv"],
        );
      add("q-proj", 0, 220, {
        title: "CCA Q/K Projection",
        subtitle: "Residual Q/K + causal conv",
        category: "attention",
        ...(mxp && "qProj" in mxp ? { params: mxp.qProj } : {}),
        outputs: [query, key],
        description:
          "Q 与重复后的 K 构造残差，再经过 depthwise 与 grouped causal conv；两者保留各自的投影残差。",
        details: [
          ["depthwise kernel", String(a.text.cca_time0)],
          ["grouped kernel", String(a.text.cca_time1)],
        ],
      });
      edge("mixer-input", "q-proj");
      add("kv-proj", 440, 220, {
        title: "Current + Delayed Value",
        subtitle: "Half current token, half previous token",
        category: "attention",
        ...(mxp && "kvProj" in mxp ? { params: mxp.kvProj } : {}),
        outputs: [value],
        description:
          "当前 value 投影与上一 token 的 delayed value 各占一半；Decode 从固定递归缓冲读取上一 token。",
      });
      edge("mixer-input", "kv-proj");
      add("attention-core", 220, 440, {
        title: "QK Normalize + GQA",
        subtitle: "CCA projection → partial RoPE → attention",
        category: "attention",
        ...(mxp && "core" in mxp ? { params: mxp.core } : {}),
        inputs: [query, key, value],
        outputs: [ccaContext],
        description:
          "特殊 Q/K L2 归一化与每 KV head 的可学习 scale，再应用部分 RoPE 与 GQA。",
      });
      edge("q-proj", "attention-core", query);
      edge("kv-proj", "attention-core", value);
      add("out-proj", 220, 660, {
        title: "CCA Output Projection",
        description: "拼接各查询头的值向量，再投影回主干宽度。",
        formula: "output = concat(context_heads) @ W_outᵀ",
        params: p.heads * p.valueDim * m.hidden,
        category: "attention",
        inputs: [ccaContext],
      });
      edge("attention-core", "out-proj", ccaContext);
    } else if (p.kind === "gdla") {
      const noise = Number(a.text.num_noise_heads),
        signal = p.heads - noise,
        gdlaKeys = p.window
          ? Math.min(s.past, Math.max(0, p.window - 1)) + q
          : total,
        gdlaQuery = tensor(
          "query",
          [b, q, p.heads, p.headDim],
          ["B", "S", "Nq", "D"],
        ),
        gdlaKey = tensor(
          "key",
          [b, p.kvHeads, gdlaKeys, p.headDim],
          ["B", "Nkv", "Klen", "D"],
        ),
        gdlaValue = tensor(
          "value",
          [b, p.kvHeads, gdlaKeys, p.valueDim],
          ["B", "Nkv", "Klen", "Dv"],
        ),
        signalContext = tensor(
          "signal_context",
          [b, q, signal, p.valueDim],
          ["B", "S", "Nsignal", "Dv"],
        );
      add("q-proj", 0, 220, {
        title: "Low-rank Signal / Noise Queries",
        subtitle: `${signal} signal + ${noise} noise heads`,
        category: "attention",
        ...(mxp && "qProj" in mxp ? { params: mxp.qProj } : {}),
        outputs: [gdlaQuery],
        description:
          "GDLA V2 将 query heads 分成信号组与噪声组；query latent 同时产生输出 gate 与差分权重。",
      });
      edge("mixer-input", "q-proj");
      add("kv-proj", 440, 220, {
        title: "Grouped Latent KV",
        subtitle: `Rkv=${a.kvRank} · ${p.kvHeads} KV heads`,
        category: "attention",
        ...(mxp && "kvProj" in mxp ? { params: mxp.kvProj } : {}),
        outputs: [gdlaKey, gdlaValue],
        description:
          "压缩 KV 再展开为 grouped key/value，RoPE 只应用于配置的旋转维度。",
      });
      edge("mixer-input", "kv-proj");
      add("attention-core", 220, 440, {
        title: "Signal − Gated Noise Attention",
        subtitle: "GDLA V2 grouped differential attention",
        category: "attention",
        params: 0,
        parameterStatus: "known",
        inputs: [gdlaQuery, gdlaKey, gdlaValue],
        outputs: [signalContext],
        formula:
          "signal_attention − sigmoid(lambda) × repeated_noise_attention",
        description:
          "每个噪声 head 广播到其信号组，差分结果再乘输出 gate；不是将所有 heads 直接拼接。",
      });
      edge("q-proj", "attention-core", gdlaQuery);
      edge("kv-proj", "attention-core", gdlaKey);
      add("out-proj", 220, 660, {
        title: "Signal Head Output Projection",
        description: "聚合信号头的上下文表示并投影到残差流；噪声头不增加输出宽度。",
        formula: "output = signal_context @ W_outᵀ",
        params: signal * p.valueDim * m.hidden,
        subtitle: `${signal} × ${p.valueDim} → ${m.hidden}`,
        category: "attention",
        inputs: [signalContext],
      });
      edge("attention-core", "out-proj", signalContext);
    } else {
      add("special-mixer", 0, 220, {
        title: `${a.type} Custom Mixer`,
        subtitle: p.label,
        category: "attention",
        description:
          "该模型包含 CCA/GDLA 等专用混合运算。支持其层级、已知输入输出接口与原始配置检查；内部动态路由/噪声头/差分打分未伪装成普通 MHA。",
        details: Object.entries(a.text)
          .filter(
            ([k, v]) =>
              /cca|diff|noise|ratio|head|attn/.test(k) &&
              (typeof v === "number" ||
                typeof v === "boolean" ||
                typeof v === "string"),
          )
          .map(([k, v]) => [k, String(v)]),
      });
      edge("mixer-input", "special-mixer");
    }
  } else if (view === "mlp") {
    boundary("ffn-input", 220, 0, "FFN Input");
    if (a.text.hybrid_override_pattern && p.kind !== "ffn") {
      add("no-ffn", 0, 220, {
        title: "No FFN in This Entry",
        subtitle: p.label,
        category: "operation",
        description:
          "此混合模型将 Mamba/Attention 和 FFN 分成独立 entries；选择相邻的 MoE/FFN entry 查看专家网络。",
      });
      edge("ffn-input", "no-ffn");
    } else if (isM4 && !p.moe && !p.intermediate) {
      add("dense-ffn",0,220,{title:"Dense FFN · 报告接口",category:"mlp",description:"前四个块采用稠密 FFN。输入与输出均为 7,168 维，中间投影宽度未披露。",formula:"y = FFN(x)"});
      edge("ffn-input","dense-ffn");
    } else if (!p.moe) {
      const inner = tensor(
        "intermediate",
        [b, q, p.intermediate],
        ["B", "S", "I"],
      );
      add("up-proj", 0, 220, {
        title: a.gatedMlp ? "Gate & Up Projections" : "Up Projection",
        subtitle: `${m.hidden} → ${p.intermediate}`,
        category: "mlp",
        outputs: [inner],
        params: mp.up,
        linear: { input: m.hidden, output: p.intermediate },
        description: a.gatedMlp ? "将隐藏状态分别投影到门控分支与上投影分支，供激活后逐元素相乘。" : "将隐藏状态投影至前馈中间宽度，供非线性激活处理。",
        formula: a.gatedMlp ? "gate = Linear_gate(x), up = Linear_up(x)" : "up = Linear_up(x)",
      });
      edge("ffn-input", "up-proj");
      add("activation", 0, 440, {
        title: a.gatedMlp ? "Activation × Up" : "Activation",
        subtitle: a.activation,
        category: "operation",
        inputs: [inner],
        outputs: [inner],
        description:
          a.type === "gpt_oss"
            ? "GPT-OSS uses clamped gate×sigmoid(1.702 gate)×(up+1)."
            : a.activation === "relu2"
              ? "Squared ReLU"
              : `逐元素应用 ${a.activation} 激活${a.gatedMlp ? "，再乘以上投影分支" : ""}。`,
        formula: a.type === "gpt_oss" ? "clamped_gate × sigmoid(1.702 × clamped_gate) × (clamped_up + 1)" :
          a.gatedMlp ? `y = ${a.activation}(gate) ⊙ up` : `y = ${a.activation}(up)`,
      });
      edge("up-proj", "activation", inner);
      add("down-proj", 0, 660, {
        title: "Down Projection",
        category: "mlp",
        params: mp.down,
        inputs: [inner],
      });
      edge("activation", "down-proj", inner);
    } else {
      const slots = tensor(
          "expert_slots",
          [b, q, p.topK, p.expertHidden],
          ["B", "S", "Kmoe", "He"],
          "逻辑选中槽位，真实每专家 token 分布取决于输入与权重。",
        ),
        inner = tensor(
          "expert_intermediate",
          [b, q, p.topK, p.expertWidth],
          ["B", "S", "Kmoe", "Ie"],
        ),
        routerScores = tensor(
          "router_scores",
          [b, q, p.experts],
          ["B", "S", "E"],
          undefined,
          "float32",
        );
      add("router", 0, 220, {
        title: "Router / Group Top-K",
        params: mp.router,
        formula: ergo ? `s = sigmoid(x Wrouter)\nids = TopK(s + correction_bias)\nweights = ${a.text.moe_routed_scaling_factor} × normalize_sum(s[ids])` : "scores = router(hidden); selected = TopK(scores)",
        subtitle: `${p.experts} experts · Top-${p.topK}`,
        category: "mlp",
        outputs: [routerScores],
        description: ergo ? "用完整隐藏向量生成各专家的 sigmoid 分数。校正偏置只参与选择，最终权重用原分数在所选专家内归一化并缩放。"
          : "sigmoid/softmax/修正 bias、分组路由按原始配置列出；不生成假专家 ID。",
        details: [
          [
            "scoring",
            String(
              a.text.scoring_func ??
                a.text.score_func ??
                a.text.moe_router_activation_func ??
                a.text.moe_router_activation ??
                "see config",
            ),
          ],
          [
            "group count",
            String(a.text.n_group ?? a.text.num_expert_group ?? 1),
          ],
          ["group top-k", String(a.text.topk_group ?? "—")],
        ],
      });
      edge("ffn-input", "router");
      add("dispatch", 0, 440, {
        params: mp.latent / 2,
        title:
          p.expertHidden !== m.hidden
            ? "Latent Projection + Dispatch"
            : "Dispatch Selected Tokens",
        subtitle:
          p.expertHidden !== m.hidden
            ? `H → He=${p.expertHidden}`
            : "Dynamic token packing",
        category: "operation",
        inputs: [hidden, routerScores],
        outputs: [slots],
        description:
          "LatentMoE 在专家计算前降维，完成后再投影回 H；shared expert 通常直接读取原始隐藏状态。",
      });
      edge("router", "dispatch", routerScores);
      edge("ffn-input", "dispatch", hidden, "shared");
      add("experts", 0, 660, {
        title: "Routed Expert Networks",
        subtitle: `${p.experts} × ${a.activation}`,
        category: "mlp",
        inputs: [slots],
        outputs: [slots],
        params: mp.experts,
        ...(ergo ? {formula:"yₑ = RMSNormₑ(Wdown,ₑ · ReLU(Wup,ₑ x)²)"} : {}),
        description: `每个专家的中间张量 ${shapeText(inner.shape)}。所示参数仅计 routed experts，不能把 top-K 激活规模当作总参数。`,
        details: [
          ["expert input", String(p.expertHidden)],
          ["expert intermediate", String(p.expertWidth)],
          ["zero / identity experts", String(a.text.zero_expert_num ?? 0)],
          ["clamp", String(a.text.swiglu_limit ?? "see config")],
        ],
      });
      edge("dispatch", "experts", slots);
      if (mp.dense) {
        add("parallel-dense", 440, 220, {
          title: "Parallel Dense MLP",
          params: mp.dense,
          subtitle: `Dense I=${p.intermediate} + routed MoE`,
          category: "mlp",
          description:
            "Gemma4 MoE 同时保留 dense MLP 分支。专家分支与 dense 分支分别归一化后相加；不是仅有 routed experts。",
        });
        edge("ffn-input", "parallel-dense");
      }
      if (p.sharedWidth) {
        add("shared-expert", 440, 440, {
          title: "Shared Expert Branch",
          params: mp.shared,
          ...(ergo ? {formula:"shared = RMSNormshared(Wdown · ReLU(Wup x)²)"} : {}),
          subtitle: `I_shared=${p.sharedWidth}`,
          category: "mlp",
          description:
            "共享专家独立于路由选择。不同架构的加权、平均或门控组合在配置中保留。",
        });
        edge("ffn-input", "shared-expert");
      }
      add("combine", 220, 880, {
        title: "Weighted Combine",
        description: "按路由权重合并所选专家的输出，并与本层启用的共享或稠密分支汇合。",
        params: mp.combine + mp.latent / 2,
        subtitle:
          p.expertHidden !== m.hidden
            ? "Latent output → H"
            : "Sum selected expert outputs",
        category: "operation",
        inputs: [
          slots,
          ...(p.sharedWidth ? [{ ...hidden, name: "shared_expert" }] : []),
          ...(mp.dense ? [{ ...hidden, name: "parallel_dense" }] : []),
        ],
        formula: a.type.startsWith("gemma4")
          ? "norm(dense_output) + norm(routed_output)"
          : "weighted_sum(expert_outputs) + shared_output",
      });
      edge("experts", "combine", slots);
      if (p.sharedWidth) edge("shared-expert", "combine");
      if (mp.dense) edge("parallel-dense", "combine");
    }
  } else if (view === "cache") {
    const owner = Array.from(
      new Set(
        a.profiles.map(
          (p) => `${p.kind}-${p.window}-${p.heads}-${p.headDim}`,
        ),
      ),
    ).map(
      (key) =>
        a.profiles.find(
          (p) => `${p.kind}-${p.window}-${p.heads}-${p.headDim}` === key,
        )!,
    );
    owner.forEach((prof, i) => {
      const states = catalogState(m, s, prof),
        same = a.profiles.filter(
          (p) =>
            p.kind === prof.kind &&
            p.window === prof.window &&
            p.heads === prof.heads &&
            p.headDim === prof.headDim,
        );
      add(`cache-${i}`, (i % 3) * 410, Math.floor(i / 3) * 250, {
        title: `${prof.label} State`,
        subtitle: `${same.length} entries · ${a.loops} passes`,
        category: "attention",
        inputs: [],
        outputs: states,
        drill: "attention",
        layerIndex: prof.index,
        description: states.length
          ? "每张卡片给出一个该类层的状态形状；累计时乘实际层数，循环模型还需按轮区分运行时状态。"
          : "该专用算子的缓存尚无足够规则计算；未知不等于零。",
        details: [
          [
            "examples",
            same
              .slice(0, 12)
              .map((p) => p.index)
              .join(", "),
          ],
          [
            "one layer bytes",
            states.length
              ? formatBytes(
                  states.reduce(
                    (sum, t) =>
                      sum +
                      t.shape.reduce((a, b) => a * b, 1) *
                        (t.dtype === "float32"
                          ? 4
                          : s.dtype === "float32"
                            ? 4
                            : 2),
                    0,
                  ),
                )
              : "未推导",
          ],
        ],
      });
    });
  } else {
    const groups: [string, unknown][] = [
      ["text config", a.text],
      ...a.mediaKeys.map((k) => [k, m.raw[k]] as [string, unknown]),
      ...(a.extras.length ? [["source notes", a.extras] as [string,unknown]] : []),
    ];
    groups.forEach(([name, value], i) =>
      add(`aux-${i}`, 0, i * 240, {
        title: name,
        subtitle: "Architecture metadata",
        category: "operation",
        inputs: [],
        outputs: [],
        description: name === "text config" ? "语言主干的原始配置字段决定词表、层数、注意力、前馈和缓存布局。各计算模块引用相应字段推导张量与参数。"
          : name === "source notes" ? "配置来源记录的模型特例与参数统计范围。" : `${name} 提供该组件的结构配置，供对应模块和接口使用。`,
        details: [
          ["配置来源", name],
          ...configRows(value),
        ],
      }),
    );
  }
  for (const e of edges) {
    if (e.data?.shared) {
      const f = nodes.find((n) => n.id === e.source)!,
        t = nodes.find((n) => n.id === e.target)!;
      if (t.position.x > f.position.x) {
        e.sourceHandle = "right-out";
        e.targetHandle = "side-in";
      } else if (t.position.x < f.position.x) {
        e.sourceHandle = "side-out";
        e.targetHandle = "right-in";
      }
    }
  }
  const ordered: ModuleNode[] = [],
    pending = new Map(nodes.map((n) => [n.id, n]));
  while (pending.size) {
    const ready = [...pending.values()].filter(
      (n) => !edges.some((e) => e.target === n.id && pending.has(e.source)),
    );
    if (!ready.length) throw new Error("架构图出现循环。");
    for (const n of ready) {
      ordered.push(n);
      pending.delete(n.id);
    }
  }
  ordered.forEach((n, i) => {
    n.data.order = i + 1;
    if (n.data.params > 0)
      n.data.description += " 参数为结构估算；来源/计数范围见配置说明。";
  });
  return { nodes: ordered, edges };
}
function recLocal(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}
