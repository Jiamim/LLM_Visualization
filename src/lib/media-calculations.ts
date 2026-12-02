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
  if (backend === "liquid-codec" && stage === 4)
    steps.push(
      ["初始化待揭示的码本", "从该帧的被遮盖槽位开始，保留已确定的码。"],
      [
        "逐轮采样",
        "用深度解码器为未揭示槽位打分，按当前轮的数量揭示编码；将选中的码作为下一轮的条件。",
        "codes[revealₖ] ← sample(logits[revealₖ])",
      ],
    );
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
  return steps.length ? { steps } : undefined;
}
