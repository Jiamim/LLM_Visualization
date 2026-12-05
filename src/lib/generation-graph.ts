import { MarkerType } from "@xyflow/react";
import type { Category, ModelGraph } from "./graph";
import { validateScenario, type ModelConfig, type Scenario, type Tensor } from "./model";
import { NODE_HEIGHT, NODE_WIDTH } from "./presentation";

export type GenerationView = "speech" | "image-generation";
type Stage = {
  title: string;
  description: string;
  result: string;
  tensor?: Tensor;
  params?: number;
  formula?: string;
  details?: [string, string][];
  category?: Category;
};

function stage(title: string, description: string, result: string): Stage {
  return { title, description, result };
}

// LiquidCodec's published decoder config is shared by these two checkpoints:
// audio_tokenizer/config.json (see the pinned links in the library).
const liquidCodec = {
  frameSamples: 1920,
  samplingRate: 24000,
  quantizerWidth: 256,
  spectralFrames: 6,
  hop: 320,
};

function liquidSpeech(m: ModelConfig, s: Scenario): Stage[] {
  const raw = m.raw;
  const depth = (raw.depth_config ?? raw.depthformer) as Record<string, number>;
  const books = Number(raw.num_codebooks ?? raw.codebooks);
  const vocab = Number(raw.codebook_size ?? raw.audio_vocab_size);
  const frames = s.media?.outputAudioFrames ?? 5;
  if (!Number.isSafeInteger(frames) || frames < 1 || frames > 4096)
    throw new Error("示例输出编码帧数须为 1–4096。");
  const b = s.batch,
    width = depth.hidden_size;
  // Each depth pass sees a single output frame per example. F counts the
  // retained non-EOS frames collected by the outer autoregressive loop.
  const t = (
    name: string,
    shape: number[],
    symbols: string[],
    dtype: Tensor["dtype"] = s.dtype,
  ): Tensor => ({ name, shape, symbols, dtype });
  let schedule: number[];
  if (Array.isArray(raw.maskgit_schedule)) schedule = raw.maskgit_schedule.map(Number);
  else {
    const steps = Number(raw.maskgit_steps);
    schedule = Array(steps).fill(Math.floor(books / steps));
    schedule[steps - 1] += books % steps;
  }
  const samples = frames * liquidCodec.frameSamples;
  const slots = books*width;
  const feedbackTable = books*vocab*m.hidden;
  // The frame-local trunk has only full-attention layers in the registered releases.
  const attentionWeights = 2*width*(depth.num_attention_heads+depth.num_key_value_heads)*depth.head_dim
    + width*depth.num_attention_heads + 2*depth.head_dim;
  const depthBlock = attentionWeights + 3*width*depth.intermediate_size + 2*width;
  const codeHeads = books*(vocab*width + width);
  const codecWidth = 512;
  const codecMlpAndNorm = 3*codecWidth*2304 + 4*codecWidth;
  const codecAttn = 2*codecWidth*(8+2)*64 + codecWidth*8 + 2*64;
  const codecConv = 4*codecWidth**2 + 7*codecWidth;
  const codecTrunk = 3*codecAttn + 5*codecConv + 8*codecMlpAndNorm + codecWidth;
  const spectralHead = (codecWidth+1)*2*641;
  return [
    {
      title: "语言主干 · 当前音频帧",
      description:
        "外层自回归循环读取当前生成步的最后一个隐藏状态。在交错模式下，文本段和音频段由生成器调度。",
      result: "帧条件",
      tensor: t("frame_condition", [b, m.hidden], ["B", "H"]),
      category: "input",
      params: 0,
      details: [
        ["交错调度", `${raw.interleaved_n_text} 个文本位置 / ${raw.interleaved_n_audio} 个音频帧`],
      ],
    },
    {
      title: "Depth Linear · 码本槽位",
      description: "将单个时间位置投影为每个码本各自的条件向量，再加入已揭示编码的嵌入或掩码嵌入。",
      result: "帧内槽位",
      tensor: t("depth_input", [b, books, width], ["B", "Ncode", "Hd"]),
      formula: "slots = reshape(Linear(h), B, Ncode, Hd) + where(masked, mask_embedding, code_embedding)",
      params: (m.hidden+1)*slots + width,
      details: [["线性层（含偏置）",`(${m.hidden}+1) × ${slots}`],["掩码嵌入",String(width)],
        ["码本表","与输出头共用，在下一步统计。"]],
    },
    {
      title: "双向深度解码器",
      description: "帧内的所有槽位做双向注意力。每个码本使用自己的嵌入与输出头，计算本轮的候选分数。",
      result: "每码本 logits",
      tensor: t("codebook_logits", [b, books, vocab], ["B", "Ncode", "Vcode"]),
      category: "block",
      params: depth.num_hidden_layers*depthBlock + width + codeHeads,
      formula: "logits[q] = RMSNorm(depth(slots)[q]) @ E[q]ᵀ",
      details: [
        ["深度层数", String(depth.num_hidden_layers)],
        ["注意力头", String(depth.num_attention_heads)],
        ["每层 GQA、门控与 QK 归一化", String(attentionWeights)],
        ["每层 SwiGLU 与两次 RMSNorm", String(3*width*depth.intermediate_size+2*width)],
        ["最终 RMSNorm", String(width)],
        ["码本嵌入与输出头",`${books} × (${vocab} × ${width} + ${width})，共享矩阵只计一次`],
      ],
    },
    {
      title: "MaskGIT · 分轮揭示",
      description:
        "每帧随机排列码本；每轮采样指定数量的隐藏槽位，并带着已揭示的编码再次运行深度解码器。遇到结束码即终止语音段。",
      result: "本帧编码",
      params: 0,
      tensor: t("frame_codes", [b, books], ["B", "Ncode"], "int64"),
      details: [
        ["每轮揭示数", schedule.join(" → ")],
        ["结束码", String(raw.audio_eos_code ?? vocab - 1)],
      ],
    },
    {
      title: "编码反馈与有效帧收集",
      description:
        "把各码本嵌入求和后送回语言主干，生成下一时间步。收集有效帧并按码本轴排列；结束帧不送入声码器。",
      result: "codec 输入",
      params: feedbackTable,
      formula: "next_audio_embedding = sum(E_feedback[q, code[q]], axis=q)",
      tensor: t("audio_codes", [b, books, frames], ["B", "Ncode", "Fcodec"], "int64"),
      details: [["示例有效输出帧", String(frames)],["反馈嵌入表",`(${books} × ${vocab}) × ${m.hidden}`]],
    },
    {
      title: "LiquidCodec · FSQ 反量化",
      description: "用标量量化级别展开各码本的整数索引，将拼接的标量分量投影到声学潜在空间。",
      result: "反量化特征",
      params: (books*4+1)*liquidCodec.quantizerWidth,
      formula: "latent = Linear_out(unpack_fsq(codes))",
      tensor: t("quantized_latents", [b, frames, liquidCodec.quantizerWidth], ["B", "Fcodec", "Dquant"]),
      details: [["FSQ 等级", "8 × 7 × 6 × 6"]],
    },
    {
      title: "解码主干与频谱重建",
      description: "每个编码帧沿时间轴展开为 6 个频谱位置，经解码主干预测对数幅度与相位，再构造复频谱。",
      result: "幅度与相位",
      params: (liquidCodec.quantizerWidth+1)*codecWidth + codecTrunk + spectralHead,
      formula: "spectrum = exp(log_magnitude) × exp(i × phase)",
      tensor: t(
        "log_magnitude",
        [b, 641, frames * liquidCodec.spectralFrames],
        ["B", "Nfreq", "Tspec"],
        "float32",
      ),
      details: [
        ["FFT 与 hop", "1280 / 320"],
        ["形状", "幅度与相位形状相同"],
        ["输入投影",String((liquidCodec.quantizerWidth+1)*codecWidth)],
        ["解码主干",`3 层滑窗 GQA + 5 层短卷积，含前馈与归一化，共 ${codecTrunk} 个参数`],
        ["频谱头（含偏置）",String(spectralHead)],
      ],
    },
    {
      title: "iSTFT · 单声道波形",
      description:
        "逆变换、窗函数重叠相加并归一化，最后处理两端填充。示例长度按完整解码并最终刷新计算。",
      result: "24 kHz 波形",
      tensor: t("audio_values", [b, samples], ["B", "Nsamples"], "float32"),
      category: "output",
      params: 0,
      formula: "Nsamples = Fcodec × 6 × 320 = Fcodec × 1920",
      details: [
        ["采样率", "24,000 Hz"],
        ["示例时长", `${samples / liquidCodec.samplingRate} 秒`],
      ],
    },
  ];
}

// These stages describe published interfaces when an exact intermediate shape
// or an external decoder is not specified by the main checkpoint.
function speechStages(m: ModelConfig, s: Scenario): Stage[] {
  const impl = m.mediaProfile!.generation?.audio;
  switch (impl) {
    case "liquid-codec":
      return liquidSpeech(m, s);
    case "lfm2-rq":
      return [
        stage("LFM2.5 帧条件", "在语音段，从语言主干取当前帧的条件表示。", "语言隐藏状态"),
        stage("RQ-Transformer", "深度解码器在同一时间帧内依次产生 8 个残差码本索引。", "8 路离散编码"),
        stage(
          "声学编码反馈",
          "将有效帧的编码嵌入反馈给主干，继续预测后续帧；结束标记单独处理。",
          "按时间排列的编码",
        ),
        stage(
          "LFM 音频反分词器",
          "使用发布的 Mimi 兼容反分词模块将多码本序列合成为 24 kHz 语音。",
          "语音波形",
        ),
      ];
    case "chattts":
      return [
        stage("文本与说话人条件", "将回复文本及语言模型条件整理为 ChatTTS 的输入。", "TTS 输入序列"),
        stage(
          "Conditional ChatTTS",
          "条件解码器逐步预测语音单元，并保留用于声学解码的隐藏表示。",
          "声学序列",
        ),
        stage("声学解码", "将 TTS 序列解码为声码器使用的 Mel 表示。", "Mel 频谱"),
        stage("Vocos 波形重建", "Vocos 从频谱特征预测合成参数，通过 iSTFT 输出音频。", "语音波形"),
      ];
    case "minicpm-cosy":
      return [
        stage("回复与说话人条件", "整理待朗读的文本和语音提示。", "TTS 条件"),
        stage("MiniCPMTTS", "条件语言模型按时间产生语音单元，支持分段交付。", "语音单元"),
        stage("CosyVoice2 Token2Wav", "在说话人条件下将语音单元转换成声学特征。", "声学特征"),
        stage("流式声码器", "声码器解码并拼接当前块的有效采样点。", "语音波形"),
      ];
    case "baichuan-flow":
      return [
        stage("音频头与残差码本", "在语音生成位置由音频预测头产生多组离散码。", "多码本语音单元"),
        stage("Audio Bridge Decoder", "从编码恢复声学表示，并送入配置的流匹配解码分支。", "声学条件"),
        stage("流匹配 Mel 解码", "在条件表示上迭代估计声学特征，得到待合成的 Mel 频谱。", "Mel 频谱"),
        stage("声码器", "把重建的频谱转换为语音采样。", "语音波形"),
      ];
    case "vita-tts":
      return [
        stage("VITA 对话回复", "取语言主干生成的回复条件送至独立 TTS。", "回复条件"),
        stage(
          "TTS Transformer",
          "根据语言条件预测语音序列，使用发布的 vita_tts_ckpt/decoder。",
          "codec 单元",
        ),
        stage("TTS Codec Decoder", "发布的 codec 模块对语音表示上采样，输出发声片段。", "语音波形"),
      ];
    case "ming-lite":
      return [
        stage("语言回复与 Talker 条件", "解析多模态主干的回复，构造语音分支的生成条件。", "Talker 条件"),
        stage("Bailing Talker", "以回复条件为前缀生成离散声学单元。", "离散语音单元"),
        stage("条件流匹配", "AudioDetokenizer 对齐输入单元并生成连续声学特征。", "声学特征"),
        stage("HiFi-GAN 声码器", "将特征转换成时域波形。", "语音波形"),
      ];
    case "ming-preview":
      return [
        stage("语音条件聚合", "Talker 从回复中构造声学生成条件。", "条件表示"),
        stage("Talker Flow Model", "在条件及已生成声学上下文上逐块求解，产生后续声学表示。", "声学块"),
        stage("XCodec2 解码", "使用该版本随附的 XCodec2 声学解码组件还原音频。", "音频波形"),
      ];
    case "ming-flash2":
      return [
        stage("语音条件聚合", "聚合语言条件和已有声学历史块。", "条件表示"),
        stage(
          "BailingTalker2 · 连续自回归",
          "在块间自回归；每个新块用 DiT 流模型细化连续声学潜变量。",
          "连续声学块",
        ),
        stage("AudioVAE 解码", "将 Talker 产生的潜变量序列解码为语音、音乐或环境声。", "音频波形"),
      ];
    case "longcat-flash":
      return [
        stage("语音生成条件", "主干切换到语音输出，并逐块传递上下文。", "生成条件"),
        stage("声学单元预测", "生成该模型 audio_codec 定义的语义与多码本声学表示。", "codec 序列"),
        stage("流式音频解码", "配套音频 codec 将预测的单元解码为连续语音片段。", "语音波形"),
      ];
    case "longcat-next":
      return [
        stage("音频模态前缀", "音频生成标记在统一自回归序列中开启语音输出。", "音频条件"),
        stage("分层声学预测", "音频预测头逐帧生成多码本单元。", "离散音频序列"),
        stage("音频反分词与声码器", "声学解码器恢复频谱表示，配套 24 kHz 声码器生成波形。", "语音波形"),
      ];
    case "mini-snac":
      return [
        stage("对话隐藏状态", "共享主干同时为文本和声学序列提供条件。", "多路生成分数"),
        stage(
          "延迟多路编码",
          "各音频通道在错开的时间步预测，收集并对齐成分层的音频编码。",
          "SNAC 分层编码",
        ),
        stage("SNAC 解码", "将不同时间分辨率的编码送入 SNAC 解码器合成连续采样。", "语音波形"),
      ];
    case "kimi-audio":
      return [
        stage(
          "文本与音频预测头",
          "共享主干通过独立的文本头和音频头生成回复及离散语音单元。",
          "语义音频 token",
        ),
        stage(
          "分块流匹配解码",
          "反分词器利用前瞻上下文，把离散语义序列转换为连续声学特征。",
          "声学特征",
        ),
        stage("BigVGAN", "神经声码器将各块声学特征还原为波形。", "语音波形"),
      ];
    case "step-audio":
      return [
        stage("Step-1 语音条件", "从对话主干生成语义与声学两类单元。", "交错音频 token"),
        stage(
          "双码本时间对齐",
          "按 2:3 的时间排列对齐约 16.7 Hz 的语义码与 25 Hz 的声学码。",
          "解码器条件",
        ),
        stage("混合语音解码器", "条件流匹配恢复声学特征，神经声码器将其合成为波形。", "语音波形"),
      ];
    case "step-audio2":
      return [
        stage("语言与音频输出头", "在回复序列中采样文本或语音 token。", "交错回复"),
        stage(
          "语音 token 提取",
          "将声学单元按生成顺序从回复中取出并按块送给 Token2Wav。",
          "有效语音 token",
        ),
        stage("Token2Wav", "配套解码器结合音色条件，将语音单元转换为可播放的时域采样。", "语音波形"),
      ];
    case "step-r1":
      return [
        stage("推理条件", "推理分支持续生成语义和回答条件。", "回复条件"),
        stage(
          "Articulation Brain",
          "发音分支与推理分支协作，根据回复条件生成语音表示。",
          "待解码语音单元",
        ),
        stage("流式音频输出", "语音合成后端消费输出单元并分段交付波形。", "语音波形"),
      ];
    case "mimo-patch":
      return [
        stage("全局语音 patch 条件", "主干为下一组连续声学时间步提供 patch 条件。", "6.25 Hz patch"),
        stage(
          "局部 Patch Decoder",
          "在 patch 内使用局部 Transformer，按延迟的通道顺序生成 8 路 RVQ 码。",
          "25 Hz 多码本序列",
        ),
        stage("MiMo Audio Tokenizer 解码", "按通道和时间整理声学码，再交给配套音频解码器。", "语音波形"),
      ];
    case "fun-cosy":
      return [
        stage("并行文本与语音建模", "共享主干形成文本和语音两路的回复条件。", "语音组条件"),
        stage(
          "细粒度语音预测",
          "从分组条件恢复单个时间位置的语音 token，组装为声学单元序列。",
          "语音 token",
        ),
        stage("Fun-CosyVoice3 合成", "配套语音合成模型使用这些单元与音色提示生成音频。", "语音波形"),
      ];
    default:
      throw new Error("此检查点没有登记音频生成路径。");
  }
}

function imageStages(m: ModelConfig, s: Scenario): Stage[] {
  const raw = m.raw;
  const backend = m.mediaProfile?.generation?.image;
  switch (backend) {
    case "janus-vq": {
      const head = raw.gen_head_config as { params: { image_token_size: number } };
      const size = head.params.image_token_size;
      return [
        {
          ...stage(
            "文本条件与图像起始标记",
            "在文本提示之后开启图像序列；条件和无条件分支可共同用于引导采样。",
            "生成位置隐藏状态",
          ),
          tensor: {
            name: "image_condition",
            shape: [s.batch, m.hidden],
            symbols: ["B", "H"],
            dtype: s.dtype,
          },
        },
        {
          ...stage(
            "视觉词表预测头",
            "把当前隐藏状态投影到生成专用的视觉词表，得到下一个图像 token 的 logits。",
            "视觉词表分数",
          ),
          tensor: {
            name: "image_logits",
            shape: [s.batch, size],
            symbols: ["B", "Vimage"],
            dtype: s.dtype,
          },
          details: [["视觉词表", String(size)]],
        },
        {
          ...stage(
            "自回归采样与反馈",
            "采样一个图像码，查表并经过生成侧对齐器映射回语言空间。官方 384 × 384 示例逐步生成 24 × 24 个码。",
            "VQ 码序列",
          ),
          tensor: {
            name: "generated_image_codes",
            shape: [s.batch, 576],
            symbols: ["B", "Nimage"],
            dtype: "int64",
          },
          formula: "Nimage = (384 / 16)² = 576",
        },
        {
          ...stage(
            "VQ-16 图像解码",
            "生成侧视觉分词器按空间次序查码本并上采样，重建 RGB 图像。",
            "RGB 像素",
          ),
          tensor: {
            name: "decoded_image",
            shape: [s.batch, 3, 384, 384],
            symbols: ["B", "C", "Hpx", "Wpx"],
            dtype: s.dtype,
          },
          details: [["示例分辨率", "384 × 384"]],
        },
      ];
    }
    case "janus-flow":
      return [
        stage(
          "文本条件与噪声潜变量",
          "为目标图像初始化噪声潜变量，并嵌入当前流时间步。",
          "条件、时间与带噪潜变量",
        ),
        stage(
          "Shallow U-ViT Encoder → 语言主干",
          "浅层视觉编码器把当前潜变量映射为序列，语言主干结合提示与时间步更新表示。",
          "条件化视觉隐藏状态",
        ),
        stage(
          "U-ViT Decoder · 速度场",
          "将视觉状态映射为空间速度场，通过 rectified flow 积分迭代更新潜变量。",
          "去噪图像潜变量",
        ),
        stage("SDXL VAE 解码", "按 VAE 的缩放系数处理最终潜变量，再解码为图像。", "RGB 像素"),
      ];
    case "bagel":
      return [
        stage(
          "提示与生成位置",
          "保留提示的上下文，在目标图像网格上初始化噪声潜变量。",
          "条件上下文与带噪潜变量",
        ),
        stage(
          "MoT 生成专家",
          "将潜变量切为 patch 并加入时间嵌入，生成侧专家以提示为条件预测流速度。",
          "潜变量更新方向",
        ),
        stage("流匹配采样", "沿采样时间表多次更新同一网格，得到清晰的 VAE 潜变量。", "图像潜变量"),
        stage("VAE Decoder", "将潜变量还原成空间布局，再解码到像素域。", "RGB 像素"),
      ];
    case "ming-sana":
    case "ming-sd3":
    case "ming-zimage": {
      const [denoiser, scheduler, decoder] =
        backend === "ming-sana"
          ? ["SanaTransformer2D", "DPM-Solver", "DC-AE"]
          : backend === "ming-sd3"
            ? ["SD3Transformer2D", "FlowMatch Euler", "KL-VAE"]
            : ["Z-Image Transformer", "FlowMatch Euler", "KL-VAE"];
      return [
        stage(
          "多模态条件连接器",
          "把主干的生成条件通过连接器映射到图像生成模块使用的表示。",
          "图像生成条件",
        ),
        stage(
          denoiser + " 条件去噪",
          "根据条件、当前潜变量和时间步，预测每次潜变量更新所需的输出。",
          "去噪预测",
        ),
        stage(scheduler + " 采样", "调度器用每一步预测更新潜变量，迭代至生成结束。", "去噪潜变量网格"),
        stage(decoder + " 图像解码", "将最后的压缩表示反投影并上采样到图像空间。", "RGB 像素"),
      ];
    }
    case "dnavit":
      return [
        stage("视觉生成标记", "文本指令和图像起始标记共同限定生成模态。", "视觉词条件"),
        stage(
          "原生离散视觉词预测",
          "在共享自回归主干中预测视觉词，逐步构建目标分辨率的离散视觉网格。",
          "离散视觉词网格",
        ),
        stage("dNaViT 反分词", "将离散词还原为分层视觉表征，通过配套图像解码器合成图像。", "RGB 像素"),
      ];
    case "emu":
      return [
        stage("画布与图像前缀", "在条件序列中写入目标图像布局并开启图像 token 区段。", "视觉序列前缀"),
        stage(
          "视觉 token 自回归生成",
          "语言主干在视觉词表范围内预测图像码，以生成结果作为后续位置的上下文。",
          "有序图像 token",
        ),
        stage(
          "视觉分词器解码",
          "把生成的视觉码还原为空间网格，再通过配套视觉解码器生成像素。",
          "RGB 像素",
        ),
      ];
    case "neo-pixel":
      return [
        stage(
          "像素 patch 与时间条件",
          "从带噪图像 patch 开始，用文本上下文与时间步为生成分支提供条件。",
          "带噪像素 patch",
        ),
        stage(
          "NEO-unify · MoT",
          "生成路径在统一 Transformer 中更新视觉位置，结合条件上下文估计图像更新。",
          "条件化 patch 表示",
        ),
        stage(
          raw.use_pixel_head ? "Pixel Head · 流匹配更新" : "流匹配预测头",
          "在像素空间沿时间步迭代，使用发布配置的生成头还原目标 patch。",
          "重建像素 patch",
        ),
        stage(
          "拼回图像",
          "将各位置的像素块恢复为空间布局，得到最终图像；该模型使用 VAE-free 视觉路径。",
          "RGB 像素",
        ),
      ];
    default:
      throw new Error("此检查点没有登记图像生成路径。");
  }
}

export function buildGenerationGraph(
  m: ModelConfig,
  s: Scenario,
  view: GenerationView,
  symbolic: boolean,
): ModelGraph {
  validateScenario(s);
  const steps = view === "speech" ? speechStages(m, s) : imageStages(m, s);
  const graph: ModelGraph = { nodes: [], edges: [], sections: [] };
  for (const [index, step] of steps.entries()) {
    const id = "generation-" + (index + 1);
    const previous = steps[index - 1];
    const inputLabel = previous?.result ?? "主干生成条件";
    graph.nodes.push({
      id,
      type: "module",
      ariaLabel: step.title,
      width: NODE_WIDTH,
      height: NODE_HEIGHT,
      position: { x: 0, y: index * 215 },
      data: {
        title: step.title,
        category:
          step.category ?? (index === 0 ? "input" : index === steps.length - 1 ? "output" : "operation"),
        subtitle: step.result,
        path: `generation.${view}.${index + 1}`,
        inputs: previous?.tensor ? [previous.tensor] : [],
        outputs: step.tensor ? [step.tensor] : [],
        params: step.params ?? 0,
        parameterStatus: step.params === undefined ? "unknown" : step.params === 0 ? "known" : "estimated",
        description: step.description,
        formula: step.formula ?? "",
        details: [["输入", inputLabel], ["输出", step.result], ...(step.details ?? [])],
        symbolic,
        order: index + 1,
      },
    });
    if (index > 0)
      graph.edges.push({
        id: "generation-edge-" + index,
        source: "generation-" + index,
        target: id,
        sourceHandle: "out",
        targetHandle: "in",
        type: "smoothstep",
        label: previous.result,
        markerEnd: { type: MarkerType.ArrowClosed },
        data: previous.tensor ? { tensor: previous.tensor } : undefined,
      });
    graph.sections!.push({
      title: step.title,
      description: step.description,
      nodes: [id],
      anchor: id,
      start: 0,
      length: 0,
      repeat: 1,
      period: 1,
    });
  }
  return graph;
}
