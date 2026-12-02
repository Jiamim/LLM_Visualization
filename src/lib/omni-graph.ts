import { MarkerType } from "@xyflow/react";
import { optionalEdge } from "./optional-edges";
import type { Category, ModelGraph, ModuleData, View } from "./graph";
import type { ModelConfig, Scenario, Tensor } from "./model";
import { validateScenario } from "./model";
import { catalogParameters } from "./catalog";
import { defaultOmniMedia, omniEncoderWeights, omniMediaLayout, updateOmniScenario } from "./omni";
import { NODE_WIDTH, NODE_HEIGHT } from "./presentation";

export function buildOmniGraph(m: ModelConfig, s: Scenario, view: View, symbolic: boolean): ModelGraph {
  validateScenario(s);
  updateOmniScenario(m, s, {});
  const config = m.omni!,
    media = s.omniMedia ?? defaultOmniMedia;
  const input = omniMediaLayout(config, media);
  const weights = omniEncoderWeights(config, m.hidden);
  const supportsVision = !config.inputModes || config.inputModes.some(mode => mode === "image" || mode === "video");
  if (view === "vision" && !supportsVision) throw new Error("此检查点仅提供音频理解。");
  const prefill = s.past === 0;
  const b = s.batch,
    v = config.vision,
    a = config.audio,
    speech = config.speech;
  const graph: ModelGraph = { nodes: [], edges: [], sections: [] };
  const tensor = (
    name: string,
    shape: number[],
    symbols: string[],
    dtype: Tensor["dtype"] = s.dtype,
  ): Tensor => ({ name, shape, symbols, dtype });
  const node = (
    id: string,
    title: string,
    category: Category,
    col: number,
    row: number,
    inputs: Tensor[],
    outputs: Tensor[],
    description: string,
    extra: Partial<ModuleData> = {},
  ) => {
    graph.nodes.push({
      id,
      type: "module",
      width: NODE_WIDTH,
      height: NODE_HEIGHT,
      position: { x: col * 400, y: row * 215 },
      ariaLabel: title,
      data: {
        title,
        order: graph.nodes.length + 1,
        category,
        subtitle: outputs[0]?.name ?? "",
        path: `omni.${id}`,
        inputs,
        outputs,
        params: 0,
        parameterStatus: "unknown",
        description,
        formula: "",
        details: [],
        symbolic,
        ...extra,
      },
    });
  };
  const edge = (source: string, target: string, t: Tensor) => {
    graph.edges.push({
      id: `${source}-${target}-${t.name}`,
      source,
      target,
      sourceHandle: "out",
      targetHandle: "in",
      type: "smoothstep",
      label: `[${(symbolic ? t.symbols : t.shape).join(", ")}]`,
      markerEnd: { type: MarkerType.ArrowClosed },
      data: { tensor: t },
    });
  };
  const section = (title: string, ids: string[]) => {
    graph.sections!.push({
      title,
      description: title,
      nodes: ids,
      anchor: ids[0],
      start: 0,
      length: 0,
      repeat: 1,
      period: 1,
    });
  };
  const hidden = tensor("hidden_states", [b, s.sequence, m.hidden], ["B", "S", "H"]);
  const visual = tensor("visual_features", [b, input.visualTokens, m.hidden], ["B", "Nvisual", "H"]);
  const audio = tensor("audio_features", [b, input.audioTokens, m.hidden], ["B", "Naudio", "H"]);
  const patches = tensor(
    "pixel_values",
    [b * input.patches, v.channels * v.temporal * v.patch ** 2],
    ["B×Npatch", "C×Pt×P²"],
  );
  const mel = tensor(
    "input_features",
    [b, a.mel, input.audioTokens ? media.audioFrames : 0],
    ["B", "Mel", "F"],
  );
  const visualReason = !input.visualTokens ? "未输入图像或视频" : !prefill ? "Decode 复用缓存" : undefined;
  const audioReason = input.audioTokens
    ? prefill ? undefined : "Decode 复用缓存"
    : media.input === "video" ? "视频音轨已关闭" : "未输入音频";
  const visualActive = !visualReason, audioActive = !audioReason;
  const speechActive = !!speech && media.speechFrames > 0;
  const speechReason = speechActive ? undefined : "语音输出未开启";
  const waveform = tensor(
    "waveform",
    [b, 1, media.speechFrames * (speech?.samplesPerFrame ?? 0)],
    ["B", "1", "Nsamples"],
    "float32",
  );
  const positions = tensor("position_ids", [3, b, s.sequence], ["THW", "B", "S"], "int64");
  const embeddings = { ...hidden, name: "token_embeddings" };
  // The tapped tensor is Thinker hidden_states[accept_hidden_layer], before its final norm.
  const tap = { ...hidden, name: "thinker_tapped_states" };
  if (view === "overview") {
    const ids = tensor("input_ids", [b, s.sequence], ["B", "S"], "int64");
    const multi = tensor(
      "deepstack_features",
      [v.deepstack.length, b, input.visualTokens, m.hidden],
      ["Ltap", "B", "Nvisual", "H"],
    );
    const p = catalogParameters(m);
    node("input", "Thinker 输入序列", "input", 0, 0, [], [ids], "S 包含文本、媒体占位及各模态边界。");
    node(
      "embedding",
      "Token Embedding",
      "embedding",
      0,
      1,
      [ids],
      [embeddings],
      "文本与边界 token 查表。媒体占位在合并时由特征替换。",
      { params: p.embedding, parameterStatus: "estimated" },
    );
    if (supportsVision) node(
      "vision",
      "视觉编码器 · 图像 / 视频",
      "block",
      1,
      1,
      [patches],
      [visual, multi],
      "共享视觉塔处理时空 patch，输出合并后的视觉 token 和 DeepStack 中间特征。",
      { inactive: !visualActive, inactiveReason: visualReason, drill: "vision", params:weights.vision, parameterStatus:"estimated",
        details:[["统计范围","含 patch 和位置嵌入、ViT 层、最终合并器与 DeepStack 合并器；单列于 Thinker 语言主干之外。"]]},
    );
    node(
      "audio",
      "音频编码器 · AuT",
      "block",
      2,
      1,
      [mel],
      [audio],
      "独立音频或视频音轨经过三次降采样与音频 Transformer。",
      { inactive: !audioActive, inactiveReason: audioReason, drill: "audio",params:weights.audio,parameterStatus:"estimated",
        details:[["统计范围","含声音前端、编码器层与语言投影；单列于 Thinker 语言主干之外。"]]},
    );
    node(
      "merge",
      "多模态序列与时间位置",
      "operation",
      0,
      2,
      [embeddings, ...(visualActive ? [visual] : []), ...(audioActive ? [audio] : [])],
      [hidden, positions],
      prefill
        ? "按处理器的占位顺序填入特征，时间、高、宽三轴用于交错 MRoPE。带音轨的视频按时间索引合并，同刻视觉在前。"
        : "Decode 复用历史 KV，仅为新文本位置生成输入。",
      {
        details: [
          ["当前文本及其他普通位置", String(prefill ? s.sequence - input.tokens : s.sequence)],
          [
            "视觉 / 音频 / 边界",
            prefill ? [input.visualTokens, input.audioTokens, input.markers].join(" / ") : "0 / 0 / 0",
          ],
          ...(input.preview.length && prefill
            ? [["音视频占位顺序（前 20 项）", input.preview.join(" ")] as [string, string]]
            : []),
        ],
      },
    );
    node(
      "decoder",
      "Thinker · MoE 语言主干",
      "block",
      0,
      3,
      [hidden, positions, ...(visualActive ? [multi] : [])],
      [hidden, ...(speechActive ? [tap] : [])],
      `每层进行 GQA 和 Top-${m.catalog!.profiles[0].topK} 路由。DeepStack 特征按顺序注入前 ${v.deepstack.length} 个语言层。`,
      { drill: "decoder", params: p.backbone, parameterStatus: "estimated" },
    );
    node("final-norm", "Thinker RMSNorm", "norm", 0, 4, [hidden], [hidden], "最终隐藏状态归一化。", {
      params: m.hidden,
      parameterStatus: "estimated",
    });
    node(
      "lm-head",
      "Thinker 文本输出",
      "output",
      0,
      5,
      [hidden],
      [tensor("logits", [b, s.sequence, m.vocab], ["B", "S", "V"])],
      "映射至文本词表。",
      { params: p.lmHead, parameterStatus: "estimated" },
    );
    edge("input", "embedding", ids);
    edge("embedding", "merge", embeddings);
    if (supportsVision) {
      graph.edges.push(optionalEdge("vision", "merge", "视觉特征", visualActive, visual));
      if (v.deepstack.length)
        graph.edges.push(optionalEdge("vision", "decoder", "DeepStack", visualActive, multi));
    }
    graph.edges.push(optionalEdge("audio", "merge", "音频特征", audioActive, audio));
    edge("merge", "decoder", hidden);
    edge("merge", "decoder", positions);
    edge("decoder", "final-norm", hidden);
    edge("final-norm", "lm-head", hidden);
    if (speech) {
      node(
        "speech",
        "Talker → Code2Wav",
        "block",
        1,
        5,
        [embeddings, tap],
        [waveform],
        "语音分支使用 Thinker 的文本嵌入和指定层的多模态状态。输出长度由示例编码帧数指定。",
        { drill: "speech", inactive: !speechActive, inactiveReason: speechReason,
          ...(speech.weights ? {params:Object.values(speech.weights).reduce((a,b)=>a+b,0),parameterStatus:"estimated" as const}:{}),
          details:[["统计范围","条件投影、Talker、码本预测器与 Code2Wav；单列于 Thinker 语言主干之外。"]]},
      );
      graph.edges.push(optionalEdge("embedding","speech","文本嵌入",speechActive,embeddings));
      graph.edges.push(optionalEdge("decoder","speech","语音生成条件",speechActive,tap));
    }
    section("多模态输入", ["input", "embedding", ...(supportsVision ? ["vision"] : []), "audio", "merge"]);
    section("理解与输出", ["decoder", "final-norm", "lm-head", ...(speech ? ["speech"] : [])]);
  } else if (view === "vision") {
    const encoded = tensor("visual_hidden", [b, input.patches, v.hidden], ["B", "Npatch", "Hv"]);
    node(
      "patches",
      "时空 Patch 网格",
      "input",
      0,
      0,
      [],
      [patches],
      `每个 patch 含 ${v.temporal} 帧、${v.patch}×${v.patch} 像素。静态图像重复同帧，视频尾部补齐时间组。`,
      { details: [["grid_thw", [input.t, input.h, input.w].join(" × ")]] },
    );
    node(
      "patch-embed",
      "Conv3D Patch Embedding",
      "embedding",
      0,
      1,
      [patches],
      [encoded],
      "Conv3D 将时空 patch 投影到视觉隐藏维度，再加入从学习位置表插值得到的位置嵌入。",
      {params:weights.patch+weights.position,parameterStatus:"estimated",formula:"hidden = Conv3D(patches) + interpolate(position_table)",
        details:[["卷积（含偏置）",String(weights.patch)],["位置嵌入表",`${v.positionEmbeddings} × ${v.hidden}`]]},
    );
    node(
      "vit",
      "Vision Transformer",
      "block",
      0,
      2,
      [encoded],
      [encoded],
      `${v.layers} 个视觉层；从索引 ${v.deepstack.join("、")} 取出 DeepStack 特征。`,
      {params:weights.vit,parameterStatus:"estimated",formula:"x ← x + attention(LN(x)); x ← x + MLP(LN(x))",
        details:[["层数",String(v.layers)],["每层参数",String(weights.vit/v.layers)],["FFN 中间宽度",String(v.intermediate)]]},
    );
    node(
      "vision-merge",
      "Spatial Patch Merger",
      "operation",
      0,
      3,
      [encoded],
      [visual],
      `每 ${v.merge}×${v.merge} 个相邻空间 patch 合并并投影至 Thinker 的 ${m.hidden} 维。`,
      { formula: "Nvisual = Tgrid × Hgrid × Wgrid / merge²", params:weights.mainMerger+weights.taps,parameterStatus:"estimated",
        details:[["最终合并器",String(weights.mainMerger)],[`DeepStack 合并器 × ${v.deepstack.length}`,String(weights.taps)]]},
    );
    edge("patches", "patch-embed", patches);
    edge("patch-embed", "vit", encoded);
    edge("vit", "vision-merge", encoded);
    section("视觉编码与投影", ["patches", "patch-embed", "vit", "vision-merge"]);
  } else if (view === "audio") {
    const encoded = tensor("audio_hidden", [b, input.audioTokens, a.width], ["B", "Naudio", "Ha"]);
    node(
      "mel",
      "有效 Mel 特征帧",
      "input",
      0,
      0,
      [],
      [mel],
      `每帧 ${a.mel} 维。场景输入为预处理后的有效帧数。`,
    );
    node(
      "conv",
      "三层 stride-2 卷积",
      "operation",
      0,
      1,
      [mel],
      [encoded],
      "按 100 帧分块后降采样，尾块独立向上取整，再映射至编码宽度。",
      { formula: "Naudio = 13 × floor(F/100) + ceil((F mod 100)/8)",params:weights.conv,parameterStatus:"estimated",
        details:[["卷积核 / 步长","3 × 3 / 2"],["卷积通道",String(a.convChannels)],["线性输入宽度",String(a.convChannels*Math.ceil(a.mel/8))]]},
    );
    node(
      "aut",
      "AuT 音频编码器",
      "block",
      0,
      2,
      [encoded],
      [encoded],
      `${a.layers} 层按窗口处理有效特征序列。`,
      {params:weights.aut,parameterStatus:"estimated",formula:"x ← x + attention(LN(x)); x ← x + FFN(LN(x))",
        details:[["层数",String(a.layers)],["每层参数",String(weights.aut/a.layers)],["FFN 中间宽度",String(a.intermediate)]]},
    );
    node(
      "audio-project",
      "音频到语言空间",
      "operation",
      0,
      3,
      [encoded],
      [audio],
      `归一化及投影生成每个音频占位对应的 ${m.hidden} 维表示。`,
      {params:weights.audioProjection,parameterStatus:"estimated",formula:"features = proj2(activation(proj1(LN(x))))",
        details:[["两段投影",`${a.width} → ${a.width} → ${m.hidden}`]]},
    );
    edge("mel", "conv", mel);
    edge("conv", "aut", encoded);
    edge("aut", "audio-project", encoded);
    section("音频编码与投影", ["mel", "conv", "aut", "audio-project"]);
  } else if (view === "speech" && speech) {
    const count = (key: keyof NonNullable<typeof speech.weights>):Partial<ModuleData> =>
      speech.weights ? {params:speech.weights[key],parameterStatus:"estimated"} : {};
    const frames = media.speechFrames;
    const first = tensor("first_codebook", [b, frames], ["B", "Fcodec"], "int64");
    const states = tensor("talker_frame_states", [b, frames, speech.width], ["B", "Fcodec", "Ht"]);
    const codes = tensor("audio_codes", [b, speech.groups, frames], ["B", "Ncode", "Fcodec"], "int64");
    const decoded = tensor("codec_hidden", [b, frames, speech.decoderWidth], ["B", "Fcodec", "Hw"]);
    const conditioning = tensor("projected_condition", [b, s.sequence, speech.width], ["B", "S", "Ht"]);
    node(
      "condition",
      "Thinker → Talker 条件投影",
      "operation",
      0,
      0,
      [embeddings, tap],
      [conditioning],
      `文本走 text_projection；多模态位置使用 hidden_states[${speech.tap}] 经 hidden_projection。说话人和控制 token 构成 Talker 前缀。`,
      {...count("condition"), formula:"condition = select_by_modality(text_projection(embedding), hidden_projection(tapped_state))",
        details:[["投影分支","两套独立的双层 MLP，均含偏置"],["Thinker 取样层",String(speech.tap)]]},
    );
    node(
      "talker",
      "Talker · 首码本",
      "block",
      0,
      1,
      [conditioning],
      [states, first],
      `${speech.layers} 层、宽度 ${speech.width}，每 token 从 ${speech.experts} 个路由专家中选 ${speech.topK} 个。每个生成帧先预测第一组编码。`,
      {...count("talker"),formula:"first_code = sample(codec_head(talker(condition, history)))",
        details:[["专家总数 / 每 token 路由",`${speech.experts} / ${speech.topK}`],["统计范围","含首码本嵌入、路由与共享专家、输出头"]]},
    );
    node(
      "code-predictor",
      "Code Predictor · 剩余码本",
      "block",
      0,
      2,
      [states, first],
      [codes],
      `${speech.predictorLayers} 层、宽度 ${speech.predictorWidth}，在每帧内依次预测其余 ${speech.groups - 1} 组，再和首码本拼合。`,
      {...count("predictor"),formula:"code[g] ~ predictor(frame_state, code[:g])",
        details:[["帧内预测次数",String(speech.groups-1)],["统计范围","含各后续码本的嵌入、输出头及共享的帧内 Transformer"]]},
    );
    node(
      "code2wav",
      "Code2Wav · 因果解码",
      "block",
      0,
      3,
      [codes],
      [decoded],
      `按码本查表并取均值，经过 ${speech.decoderLayers} 层因果 Transformer。`,
      {...count("codec"),formula:"decoded = causal_transformer(mean(code_embedding(codes + offsets), axis=codebook))",
        details:[["码本数",String(speech.groups)],["因果 Transformer 层数",String(speech.decoderLayers)]]},
    );
    node(
      "waveform",
      "波形采样",
      "output",
      0,
      4,
      [decoded],
      [waveform],
      `因果上采样网络每帧输出 ${speech.samplesPerFrame} 个采样点。24 kHz，长度来自独立设置的编码帧数。`,
      {...count("waveform"), formula: `Nsamples = Fcodec × ${speech.samplesPerFrame}`,
        details:[["统计范围","转置卷积、ConvNeXt 上采样、残差卷积与最终波形输出头"]]},
    );
    edge("condition", "talker", conditioning);
    edge("talker", "code-predictor", states);
    edge("talker", "code-predictor", first);
    edge("code-predictor", "code2wav", codes);
    edge("code2wav", "waveform", decoded);
    section("语音编码与波形", ["condition", "talker", "code-predictor", "code2wav", "waveform"]);
  } else throw new Error("此配置没有该 Omni 分支。");
  const reason = view === "vision" ? visualReason : view === "audio" ? audioReason : view === "speech" ? speechReason : undefined;
  if (reason) for (const { data } of graph.nodes) {
    data.inactive = true;
    data.inactiveReason = reason;
  }
  return graph;
}
