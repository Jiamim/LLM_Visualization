import type { ModuleNode, View } from "./graph";
import type { ModelConfig } from "./model";
import type { Calculation } from "./hyper-connections";

export function mediaCalculation(
  { id, data: d }: ModuleNode,
  m: ModelConfig,
  view: View,
): Calculation | undefined {
  const steps: Calculation["steps"] = [];
  const profile = m.mediaProfile;
  if (view === "vision" && profile?.family === "minimaxM4") {
    switch (id) {
      case "temporal-patch":
        return {steps:[["组帧","图像重复为两帧，视频每两帧成组，奇数帧复制最后一帧。"],["投影每个 patch","同一空间位置取两帧 RGB 的 14 × 14 区域，展平后乘以共享的无偏置矩阵。","v = W · vec(patch)，W ∈ ℝ^(1280 × 1176)"]]};
      case "segment-vit":
        return {steps:[["对 Q/K 加三轴位置","每头的 80 个通道分为时间 26、高度 26、宽度 26 和 2 个保留通道。"],["段内双向计算","32 层在每个图像或视频段内执行预归一化、自注意力、GELU 前馈与残差。视频段最多含 4 个压缩帧。"]]};
      case "patch-project":
        return {steps:[["单个 patch 对齐语言宽度","每个编码器输出分别经第一组 GELU MLP 映射到 7,168 维，保留所有空间位置。","zᵢ = MLPproj(hᵢ)"]]};
      case "spatial-merge":
        return {steps:[["组内拼接","按 2 × 2 的空间顺序拼接四个已经投影的 7,168 维向量。"],["生成视觉 token","对拼接结果执行第二组 GELU MLP，每个邻域输出一个语言宽度的向量。","e = MLPmerge([z₁; z₂; z₃; z₄])"]]};
    }
  }
  if (id === "media-source")
    steps.push(
      [
        "接收处理器输出",
        d.details.find(([k]) => k === "输入形式")?.[1] ?? d.subtitle,
      ],
      ["交给编码器", "压缩、采样或补齐后的有效输入由本模型的处理器提供。"],
    );
  else if (id === "media-interface" && profile) {
    if (view === "vision" && profile.gridMerger)
      steps.push([
        "合并空间位置",
        "每个时间组各自合并相邻 patch，保留时间顺序。",
        `N = Tgrid × Hgrid × Wgrid / ${(profile.layout.merge ?? 1) ** 2}`,
      ]);
    else if (view === "audio" && profile.family === "q25omni")
      steps.push([
        "降采样音频帧",
        "先经过步长 2 的卷积，再经步长 2 的池化。",
        "N = floor(ceil(F / 2) / 2)",
      ]);
    steps.push([
      "交给语言侧",
      profile.crossAttention && view === "vision"
        ? "保留独立的视觉位置轴，作为文本查询的外部条件。"
        : "把处理器产生的有效条件位置交给语言侧，图中宽度为语言隐藏宽度。",
    ]);
  } else if(id==="media-fusion" && profile?.family==="minimaxM4") {
    steps.push(["写入视觉占位","把两级 GELU MLP 输出的视觉 token 按空间与帧顺序写入预留位置，每张图像或压缩视频帧各有一对边界标记。","h[visual_mask] ← visual_features"],
      ["生成位置","语言主干沿包含视觉段和文本的完整序列使用一维 RoPE。"]);
  } else if (id === "media-fusion" && profile) {
    steps.push(
      [
        "对齐条件位置",
        "处理器确定本次文本、媒体条件及模态边界的布局。",
        "S = Ntext + Ninline_media + Nboundary",
      ],
      [
        "构建主干输入",
        "读取当前激活的媒体接口与文本嵌入，按该模型的融合布局形成语言侧条件。",
      ],
    );
    return {
      steps,
      scope:
        "此卡展示语言侧接口。精确的拼接、替换或重采样操作取决于该模型的处理器。",
    };
  } else if (id === "merge" && (m.gemma || m.omni)) {
    steps.push(
      [
        "准备文本序列",
        "使用已经包含媒体占位符的序列作为目标，先读取 token embedding。",
      ],
      [
        "按掩码替换",
        "将已启用分支的特征写到匹配的占位位置。文本位置沿用原嵌入，序列长度保持 S。",
        "X[media_mask] ← media_features",
      ],
    );
    if (m.omni)
      steps.push([
        "建立三轴位置",
        "为时间、高度和宽度生成位置索引。视频同时带音轨时按处理器的时间索引交错特征。",
      ]);
  } else if (view === "vision" && id === "vision-embed" && m.gemma)
    steps.push(
      [
        "映射 RGB patch",
        "缩放像素后将其展平，每个 patch 与共享投影矩阵相乘。",
        "u = Wpatch · vec(2 · (patch − 0.5))",
      ],
      [
        "加入二维位置",
        "按横纵坐标分别查位置表并相加。",
        "h = u + Ex[col] + Ey[row]",
      ],
    );
  else if (
    view === "vision" &&
    id === "patch-embed" &&
    (m.omni || m.deepseek || profile?.visionEncoder)
  ) {
    steps.push([
      "投影每块像素",
      m.omni || profile?.visionEncoder
        ? "卷积核跨越发布配置中的时间与两个空间维度，每个输出通道在整个时空 patch 上乘加。"
        : "展平每个 RGB patch，用带偏置的线性层变换为视觉宽度。",
      "uⱼ = Σₖ Wⱼₖ patchₖ + bⱼ",
    ]);
    if (m.omni || profile?.visionEncoder)
      steps.push([
        "加入位置",
        "将可学习的二维位置表插值到当前网格，再按处理器排列顺序加到 patch 表示上。",
      ]);
  } else if (
    view === "vision" &&
    ["vision-blocks", "vision-layers", "vit"].includes(id)
  )
    steps.push(
      [
        "在视觉位置间聚合信息",
        "从归一化后的 patch 表示生成 Q、K、V，在视觉层允许的位置范围内用分数加权汇聚 V，回投后进入残差。",
      ],
      [
        "变换每个位置的特征",
        m.gemma
          ? "以 gated GELU 前馈扩展通道，投影回视觉宽度，经过本层归一化与残差合并。"
          : m.deepseek
            ? "对归一化表示应用 SwiGLU 前馈，并将输出加回残差。"
            : "对归一化表示应用两层视觉 MLP，再加回该位置的残差。",
      ],
    );
  else if (view === "vision" && id === "vision-pool" && m.gemma?.vision)
    steps.push(
      [
        "二维邻域分组平均",
        `按 patch 坐标将每 ${m.gemma.vision.pool} × ${m.gemma.vision.pool} 个相邻特征在 FP32 中取算术平均。`,
        `u = mean_${m.gemma.vision.pool}×${m.gemma.vision.pool}(X)`,
      ],
      [
        "恢复尺度",
        `池化结果乘以 √${m.gemma.vision.hidden}，再交给后续有效位置筛选。`,
        "pooled = u · √Hv",
      ],
    );
  else if (view === "vision" && id === "vision-valid")
    steps.push(
      [
        "转换精度并筛选",
        "池化得到的特征按配置进行标准化与类型转换，读取有效位置掩码。",
      ],
      [
        "压平有效位置",
        "将各样本有效位置连续排列，保留视觉特征轴。",
        "Y = X[valid_mask]",
      ],
    );
  else if (view === "vision" && (id === "vision-project" || id === "projector"))
    steps.push(
      [
        "形成投影输入",
        m.gemma
          ? "对有效视觉特征执行无可学习增益的 RMSNorm。"
          : "将降采样后拼接的视觉通道送入第一层全连接。",
      ],
      [
        "映射至语言宽度",
        "每个有效视觉位置得到一个可写入语言序列的向量。",
        m.gemma ? "y = W · RMSNorm(u)" : "y = W₂ GELU(W₁u + b₁) + b₂",
      ],
    );
  else if (
    view === "vision" &&
    ["image-merge", "vision-merge"].includes(id) &&
    !m.omni && !profile?.visionEncoder
  )
    steps.push(
      ["定位图像区段", "在序列中定位预留的视觉位置及边界标记。"],
      [
        "填回有效特征",
        "按该模型的图像位置次序写入投影后的特征。",
        "embeddings[image_positions] ← projected_features",
      ],
    );
  else if (view === "audio" && id === "aut" && m.omni)
    steps.push(
      [
        "窗口内自注意力",
        "各层将归一化的音频特征投影成 Q、K、V，按允许的音频窗口聚合，再加回输入。",
        "u = x + attention(LN(x), window_mask)",
      ],
      [
        "逐帧前馈",
        "对每个有效时间位置做升维、激活与降维，合入第二条残差。",
        "y = u + FFN(LN(u))",
      ],
    );
  else if (view === "audio" && id === "audio-project" && m.omni)
    steps.push(
      [
        "层归一化与中间激活",
        `对 AuT 输出的 ${m.omni.audio.width} 维音频特征做 LayerNorm、首层线性变换与激活函数。`,
        "u = activation(W₁ LN(x) + b₁)",
      ],
      [
        "对齐 Thinker 语言空间",
        `由第二层带偏置线性层映射到 ${m.hidden} 维，填入音频占位位置。`,
        "audio_features = W₂ u + b₂",
      ],
    );
  else if (view === "speech" && m.omni?.speech) {
    const sp = m.omni.speech;
    switch (id) {
      case "condition":
        steps.push(
          [
            "按模态分流双层 MLP",
            `文本位置输入词嵌入走 text_projection，多模态位置读取 Thinker 第 ${sp.tap} 层状态走 hidden_projection。`,
            "c_text = MLP_text(e), c_mm = MLP_hidden(h_tap)",
          ],
          [
            "组装 Talker 条件序列",
            `按位置掩码选择对应分支，生成宽度为 ${sp.width} 的语音解码前缀与步进条件。`,
          ],
        );
        break;
      case "talker":
        steps.push(
          [
            "稀疏 MoE 自回归推进",
            `${sp.layers} 层 Talker 每步从 ${sp.experts} 个专家中路由 Top-${sp.topK} 个并结合共享专家更新帧状态。`,
          ],
          [
            "采样首码本",
            "对当前帧状态通过 codec_head 预测并采样第 1 组声学码本索引，同时把帧状态传给码本预测器。",
            "code₀ ~ sample(codec_head(h_frame))",
          ],
        );
        break;
      case "code-predictor":
        steps.push(
          [
            "帧内串行自回归",
            `以当前帧状态与首码本为起点，${sp.predictorLayers} 层预测器在同一编码帧内依次生成其余 ${sp.groups - 1} 组残差码本。`,
            "code_g ~ Head_g(Predictor(h_frame, code_{0..g-1}))",
          ],
          [
            "拼合完整多码本帧",
            `将首码本与后续 ${sp.groups - 1} 个码本拼为 ${sp.groups} 路离散音频编码。`,
          ],
        );
        break;
      case "code2wav":
        steps.push(
          [
            "多码本查表求均值",
            `对每帧的 ${sp.groups} 个码本分别加上各自码本偏移后查嵌入表，沿码本轴求算术平均。`,
            "z₀ = mean_g(E_codec[code_g + offset_g])",
          ],
          [
            "因果 Transformer 解码",
            `经 ${sp.decoderLayers} 层因果注意力与前馈块还原连续声学隐藏序列。`,
          ],
        );
        break;
      case "waveform":
        steps.push(
          [
            "ConvNeXt 与转置卷积逐级上采样",
            "先以转置卷积和 ConvNeXt 块拉高帧率，再经多级 SnakeBeta 激活、转置卷积与三组膨胀残差单元逐级减半通道。",
          ],
          [
            "输出 24 kHz 单声道波形",
            `末端卷积将通道收敛为 1，每编码帧对应 ${sp.samplesPerFrame} 个时域采样点。`,
            `Nsamples = Fcodec × ${sp.samplesPerFrame}`,
          ],
        );
        break;
    }
  } else if (view === "speech" && profile?.family === "q25omni") {
    if (id === "condition")
      steps.push(
        [
          "汇聚多模态对话上下文",
          "Thinker 将文本回复与音频、视觉理解状态整理为共享隐藏序列。",
        ],
        [
          "提供 Talker 条件",
          "把条件表示传给语音解码分支，同步驱动语音单元预测。",
        ],
      );
    else if (id === "talker")
      steps.push(
        [
          "条件自回归解码",
          "Talker 按时间步结合 Thinker 条件与已生成历史更新语音隐藏状态。",
        ],
        [
          "采样离散语音单元",
          "每步输出离散语音 token 序列，交给下游 Token2Wav · DiT 做流匹配声学合成。",
        ],
      );
  }
  else if (view === "audio" && m.gemma?.audio) {
    const a = m.gemma.audio;
    switch (id) {
      case "audio-subsample":
        steps.push(
          [
            "两次时频降采样",
            "两级 3×3、步长 2、填充 1 的卷积分别处理时间和频率，结合归一化与 ReLU。",
            "T₁ = ceil(F / 2), T₂ = ceil(T₁ / 2)",
          ],
          [
            "合并通道",
            "展平卷积的频率与通道轴，再按时间步投影至音频隐藏宽度。",
          ],
        );
        break;
      case "audio-attention":
        steps.push(
          [
            "划分查询块",
            `每块 ${a.chunk} 个查询位置。键值从本块向左取 ${a.left}、向右取 ${a.right} 个上下文位置。`,
          ],
          [
            "计算相对注意力",
            "将内容匹配与相对位置项合并，按模型规则限制分数，再沿有效键轴做 softmax 并加权读取 V。",
          ],
        );
        break;
      case "audio-ffn1":
      case "audio-ffn2":
        steps.push(
          [
            "逐帧升维再降维",
            "在子层归一化后，将特征扩成四倍宽度，使用 SiLU，再映射回音频宽度。",
            "f = W₂ SiLU(W₁ Norm(x))",
          ],
          [
            "缩放并加入残差",
            `子层输出按 residual_weight = ${a.residualWeight} 缩放后加到输入上。${id === "audio-ffn2" ? "这一子层之后还有块末归一化。" : ""}`,
          ],
        );
        break;
      case "audio-conv":
        steps.push(
          [
            "生成门控特征",
            "投影后分成值和门两部分，使用 GLU 逐通道相乘。",
            "u = value ⊙ sigmoid(gate)",
          ],
          [
            "因果卷积与回投",
            `每通道只在当前及过去位置应用宽度 ${a.kernel} 的卷积，随后归一化、SiLU、回投并加残差。`,
          ],
        );
        break;
      case "audio-project":
        steps.push([
          "逐帧线性投影",
          `对每个有效时间位置，把 ${a.hidden} 维映射到 ${a.output} 维并加偏置。`,
          "y[t] = W x[t] + b",
        ]);
        break;
      case "audio-language":
        steps.push(
          ["归一化音频特征", "沿每帧的输出通道做无增益 RMSNorm。"],
          [
            "生成语言条件",
            `将各帧投影到 ${m.hidden} 维，对应语言序列中的音频软 token。`,
            "v = Wlanguage · RMSNorm(x)",
          ],
        );
        break;
    }
  }
  if (steps.length) return { steps };
  if (
    !(view === "speech" || view === "image-generation") ||
    !id.startsWith("generation-")
  )
    return;
  const backend =
    view === "speech" ? profile?.generation?.audio : profile?.generation?.image;
  const stage = Number(id.slice("generation-".length));
  if (backend === "liquid-codec") {
    if (stage === 2)
      steps.push(
        [
          "展开帧内码本槽位",
          "把主干当前帧隐藏向量线性投影并重排为各码本的独立槽位向量。",
          "u = reshape(Wdepth h + b, [B, Ncode, Hd])",
        ],
        [
          "叠加掩码或已揭示码嵌入",
          "未揭示槽位加上共享可学习掩码向量，已揭示槽位加上对应码本词表的嵌入向量。",
        ],
      );
    else if (stage === 3)
      steps.push(
        [
          "帧内双向交互",
          "各码本槽位在同一时间帧内执行无因果遮挡的双向 GQA 注意力与 SwiGLU 前馈。",
        ],
        [
          "独立码本打分",
          "最终 RMSNorm 后，第 q 个槽位与第 q 张共享码本嵌入表转置相乘得到候选 logits。",
          "logits[q] = RMSNorm(slots[q]) @ E[q]ᵀ",
        ],
      );
    else if (stage === 4)
      steps.push(
        ["初始化待揭示的码本", "从该帧的被遮盖槽位开始，保留已确定的码。"],
        [
          "逐轮采样",
          "用深度解码器为未揭示槽位打分，按当前轮的数量揭示编码；将选中的码作为下一轮的条件。",
          "codes[revealₖ] ← sample(logits[revealₖ])",
        ],
      );
    else if (stage === 5)
      steps.push(
        [
          "求和反馈给语言主干",
          "查询反馈嵌入表中本帧全部码本对应的向量并求和，作为下一音频帧的自回归输入。",
          "e_next = Σ_q E_feedback[q, code_q]",
        ],
        [
          "收集非结束有效帧",
          "过滤语音结束码，将保留的帧整理为 [B, Ncode, Fcodec] 交给声码器。",
        ],
      );
    else if (stage === 6)
      steps.push(
        [
          "展开有限标量量化等级",
          "将每个码本整数索引按 8 × 7 × 6 × 6 的混合基数拆回 4 个标量分量并拼接。",
        ],
        [
          "线性映射到声学潜在空间",
          "带偏置线性层将拼接的量化分量投影为连续声学特征。",
          "latent = Wout · unpack_fsq(codes) + b",
        ],
      );
    else if (stage === 7)
      steps.push(
        [
          "时间上采样与混合主干解码",
          "每个编码帧展开为 6 个频谱步，依次通过滑窗 GQA 层与短卷积层更新。",
        ],
        [
          "预测对数幅度与相位",
          "线性频谱头同时输出每个频点的对数幅度与相位角，组合为复数短时频谱。",
          "S = exp(log_mag) · (cos φ + i sin φ)",
        ],
      );
  }
  if (backend === "janus-vq") {
    if (stage === 2)
      steps.push(
        [
          "生成侧词表线性映射",
          "通过生成专用的预测头（区别于文本 LM Head）将隐藏状态映射到离散图像词表。",
          "image_logits = Head_gen(h)",
        ],
      );
    else if (stage === 3)
      steps.push(
        [
          "CFG 引导采样与对齐反馈",
          "结合条件与无条件分数采样下一个视觉码，经生成嵌入表与 MLP 对齐器送回主干继续自回归。",
        ],
      );
    else if (stage === 4)
      steps.push(
        [
          "二维重排与码本反量化",
          "将一维视觉码序列重排为 24 × 24 空间网格并查 VQ 码本。",
        ],
        [
          "卷积上采样重建像素",
          "解码器将每个 16 × 16 邻域还原为 RGB 像素张量。",
        ],
      );
  }
  if (
    (backend === "liquid-codec" && stage === 8) ||
    (backend === "chattts" && stage === 4)
  )
    steps.push(
      [
        "还原每个短时帧",
        "从声学频谱的幅度和相位构造复频谱，沿频率轴做逆傅里叶变换。",
        "frame = irfft(magnitude · exp(i · phase))",
      ],
      ["重叠相加", "按 hop 把窗函数加权的帧放回时间轴，按合成窗口包络归一化。"],
    );
  if (
    ["ming-sana", "ming-sd3", "ming-zimage"].includes(backend ?? "") &&
    stage === 2
  )
    steps.push(
      [
        "构造去噪输入",
        "将当前带噪潜变量、时间步与模型的条件表示输入去噪 Transformer。",
      ],
      [
        "产生本步预测",
        "输出与潜变量网格对齐，交给配套的调度器执行下一步。",
        "prediction = denoiser(zₜ, t, condition)",
      ],
    );
  if (
    (["ming-sd3", "ming-zimage"].includes(backend ?? "") && stage === 3) ||
    ((backend === "janus-flow" || backend === "bagel") && stage === 3)
  )
    steps.push(
      ["预测速度场", "条件生成网络在当前时间和潜变量位置处预测更新方向。"],
      [
        "沿时间表更新",
        "迭代求解速度场至输出端；一阶 Euler 步如下。",
        "z_next = z + (t_next − t) · vθ(z,t,condition)",
      ],
    );
  if (backend === "ming-sana" && stage === 3)
    steps.push(
      ["读取本步模型预测", "将当前潜变量、时间步及去噪器预测送入 DPM-Solver。"],
      [
        "求解到下一时间步",
        "按调度器的噪声参数和所选阶数更新潜变量，重复至最终去噪网格。",
      ],
    );
  if (backend === "ming-flash2" && stage === 2)
    steps.push(
      ["形成块级条件", "以上文声学块和语言回复作为下一块的条件。"],
      [
        "生成连续块",
        "在本块内用 DiT 估计条件速度场，求解到声学潜变量，将新块加入下一轮上下文。",
      ],
    );
  if (backend === "neo-pixel" && stage === 4)
    steps.push(
      ["还原网格位置", "按照生成位置恢复每个像素 patch 的行、列和通道。"],
      [
        "拼回像素",
        "将相邻 patch 放回彼此相邻的空间区域。",
        "image[r·P+i,c·P+j,:] = patch[r,c,i,j,:]",
      ],
    );
  if ((backend === "emu" || backend === "dnavit") && stage === 2)
    steps.push(
      [
        "预测当前视觉词",
        "读取已有文本和图像前缀，在视觉词表计算下一位置的分布。",
        "p(cₜ) = softmax(head(hₜ))",
      ],
      [
        "追加并继续",
        "将所选图像码送回下一步，直到完成目标网格或触发模型结束条件。",
      ],
    );
  if ((backend === "emu" || backend === "dnavit") && stage === 3)
    steps.push(
      [
        "恢复二维视觉网格",
        "按生成顺序将一维离散视觉词序列重排为目标空间网格并查码本。",
      ],
      [
        "视觉解码重建像素",
        "通过配套反分词解码器逐级上采样，还原连续 RGB 图像张量。",
      ],
    );
  if (
    ["ming-sana", "ming-sd3", "ming-zimage"].includes(backend ?? "") &&
    stage === 4
  )
    steps.push(
      [
        "潜变量尺度还原",
        "对采样结束后的去噪潜变量应用自编码器规定的缩放与偏移系数。",
      ],
      [
        "空间上采样解码",
        "通过配套图像自编码器（DC-AE 或 KL-VAE）解码为 RGB 像素空间。",
        "image = Decoder(z₀ / scale)",
      ],
    );
  if (backend === "janus-flow" && stage === 2)
    steps.push(
      [
        "编码带噪潜变量",
        "浅层 U-ViT 编码器把当前时刻的潜变量网格切块并融合时间步嵌入。",
      ],
      [
        "主干多模态交互",
        "语言主干将文本提示与带噪视觉序列联合注意力更新，输出条件化视觉表示。",
      ],
    );
  if ((backend === "janus-flow" || backend === "bagel") && stage === 4)
    steps.push(
      [
        "恢复空间潜变量网格",
        "按 VAE 缩放因子还原积分终点潜变量的数值尺度与空间排布。",
      ],
      [
        "VAE 像素解码",
        "由 VAE 解码器上采样生成最终 RGB 像素图像。",
        "image = VAE_decode(z_final / scale)",
      ],
    );
  if (backend === "bagel" && stage === 2)
    steps.push(
      [
        "Patch 化与时间注入",
        "将带噪 VAE 潜变量切为视觉 patch 并叠加流匹配时间嵌入。",
      ],
      [
        "MoT 生成专家更新",
        "在共享上下文条件下由生成侧专家分支预测当前潜变量网格的速度场方向。",
      ],
    );
  if (backend === "neo-pixel" && stage === 2)
    steps.push(
      [
        "统一序列跨模态注意力",
        "在统一 Transformer 中让带噪像素 patch 读取文本提示与时间条件。",
      ],
      [
        "MoT 视觉分支变换",
        "通过视觉专属前馈参数更新各空间 patch 的条件隐藏表示。",
      ],
    );
  if (backend === "neo-pixel" && stage === 3)
    steps.push(
      [
        "像素域速度场预测",
        "无需 VAE 潜空间，直接由生成预测头估计像素 patch 的流匹配更新量。",
      ],
      [
        "时间步迭代推进",
        "沿采样时间表逐步去噪更新，收敛为目标像素块表示。",
        "patch_next = patch + Δt · vθ(patch, t, cond)",
      ],
    );
  if (backend === "lfm2-rq") {
    if (stage === 2)
      steps.push(
        [
          "读取当前音频帧条件",
          "以语言主干输出的当前帧隐藏状态作为帧内深度自回归的初始条件。",
        ],
        [
          "串行预测残差码本",
          "RQ-Transformer 在同一帧内依次预测 8 个残差量化码本索引。",
          "c_q ~ Head_q(RQ(h_t, c_{<q}))",
        ],
      );
    else if (stage === 3)
      steps.push(
        [
          "多码本嵌入求和反馈",
          "将该帧各路残差码本嵌入聚合后送回语言主干，驱动下一音频帧预测。",
        ],
        ["整理有效声学帧", "过滤结束标记并按时间顺序排列离散多码本序列。"],
      );
    else if (stage === 4)
      steps.push(
        ["残差反量化", "在配套 Mimi 兼容解码器中查表累加 8 路残差码本特征。"],
        ["上采样合成波形", "经因果卷积与转置卷积上采样输出 24 kHz 连续语音波形。"],
      );
  }
  if (!steps.length && stage >= 2) {
    const inLabel = d.details.find(([k]) => k === "输入")?.[1] ?? "上游条件";
    const outLabel = d.details.find(([k]) => k === "输出")?.[1] ?? d.subtitle;
    steps.push(
      ["接收阶段输入", `从上游读取「${inLabel}」，${d.description}`],
      [
        "产出阶段结果",
        `完成本阶段变换并输出「${outLabel}」，供后续解码或终端交付使用。`,
      ],
    );
  }
  return steps.length ? { steps } : undefined;
}
