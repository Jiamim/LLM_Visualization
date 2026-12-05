# Raschka Architecture Gallery 模型库

截至 **2026-12-04**，模型库已收录画廊完整索引中的 **140 个模型**。本轮新增 MiniMax M4 和 OpenEuroLLM Prelude 9B。可从左侧「模型配置」或顶栏「模型库」进入。默认按图鉴标注的发布日期从新到旧排列，可切换为最早优先，同日模型按名称排列。

每张卡片包含中文架构摘要和原图鉴的相关技术。可搜索模型、机构、仓库或技术关键词，如 `IndexShare`、`FarSkip` 或「短卷积」。点击技术名称可阅读对应概念的原文，「图鉴详情」可查看该型号的完整资料。

统一模型库包含 140 个画廊条目、两个 Qwen3-Omni 专用条目和 224 个新增多模态检查点，共 366 项。可从模态筛选中查找音视频联合输入、视觉语言或语音生成模型。[多模态清单与适配范围](MULTIMODAL.md)。画廊清单与哈希校验仍对应图鉴中的 140 个条目。[Qwen3-Omni 工作台](../../README.md#qwen3-omni-多模态工作台)

上一轮新增的 24 个条目中，22 个使用固定到提交版本的公开配置。GLM-5.4 和 Datology XL 使用技术报告派生配置，模型卡和导出的来源信息均有标注。已有条目的注意力机制、层组合和上下文标签随图鉴更新，原有配置继续引用其固定版本。完整名单见[逐模型清单](COVERAGE.md)。

原快捷配置中的 Llama 3.2 1B、DeepSeek V4.1 Flash、Gemma 4 E2B / E4B 已合并到对应画廊卡片。Qwen3 0.6B 也只显示一个条目，卡片内可选择 Base（32,768 上下文）或对话版（40,960 上下文），来源随版本更新。画廊之外的 Qwen2.5 7B Instruct、Mistral 7B v0.1 已移出模型库，仍可通过自定义导入使用。

模型库标记当前模型，加载后同步更新左侧名称、来源和可视化。搜索兼容大小写、全角字符和常见分隔符，并区分完整数字，如 20B 与 120B。窗口底部可导入自定义配置；自定义导入在侧栏单独标注，不误标为内置条目。

这次收录的范围与原画廊一致：**语言模型或多模态模型的语言主干**。它不是对所有媒体编码器、训练算法或推理后端的统一仿真。每个条目均可加载；已实现的专用适配继续保留，其他条目使用结构规则生成层图与逻辑接口。完整名单及来源见 [COVERAGE.md](COVERAGE.md)。

## 12 月 4 日新增模型

| 模型 | 发布日期 | 工作台中的结构与核对范围 |
| --- | --- | --- |
| MiniMax M4 (2.74T-A66B) | 2026-12-03 | 根据技术报告构建 68 层 MSA2、4 层稠密前馈与 64 层 MoE，另可查看图像和视频路径。每层每位置保存一个 256 维共享 KV，每 4 个位置保存一条 128 维索引键。连续文档的长度为 4 的倍数时，两者合计的 BF16 缓存平均为 38.25 KiB/token，未计临时缓冲。 |
| OpenEuroLLM Prelude (9B) | 2026-12-02 | 36 层 Qwen3 稠密解码器，32 个查询头与 8 个 KV 头。发布的 BF16 权重文件头合计 9,093,567,488 个参数，每个 token 的 BF16 KV 为 144 KiB。 |

M4 的 2.74T 总参数和每 token 约 66B 激活参数采用官方报告值。词表大小与前四层稠密 FFN 的中间宽度未公开，相关模块展示符号接口，已知主干权重单列小计。[MiniMax M4 技术报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf) · [Prelude 固定版本配置](https://huggingface.co/openeurollm/prelude-base/blob/e0166e2f7bfdf83eec5c46f8004dd65c30003bb8/config.json)

## 12 月 2 日新增模型

| 模型 | 发布日期 | 工作台中的结构与核对范围 |
| --- | --- | --- |
| Amazon Ergo (1.1T-A55B) | 2026-12-01 | 48 层局部 RoPE、16 层全局 NoPE。单列逐通道残差门、路由与共享专家的输出 RMSNorm。BF16 KV 每 token 初始为 256 KiB，512-token 窗口饱和后增量为 64 KiB。 |
| DR-Tulu2 4B | 2026-12-01 | 24 层 Gated DeltaNet、8 层 GQA，文本主干 4,205,751,296 个参数。视觉分支另计 333,514,240 个参数，可切换图像或视频查看。搜索工具是外部环境。 |
| Olmicro 2.7B | 2026-11-30 | 24 层 Gated DeltaNet、6 层全局门控 GQA。无位置编码，包含独立嵌入归一化与每个子层前后的 RMSNorm。 |

三份配置均固定到公开发布的提交。参数测试比对了 Olmicro、DR-Tulu2 的权重文件头，以及 Ergo 的嵌入、稠密层和代表专家层的权重形状。Ergo 按每个 MXFP4 字节打包两个逻辑权重计数，量化尺度与路由校正缓冲另行处理。[逐模型清单与配置链接](COVERAGE.md)

## 可视化范围

- 原有 Llama、Qwen dense、Gemma E2B/E4B、DeepSeek V4.1 使用原专用适配器；参数与形状仍由对应测试覆盖。
- 新增主干家族包括 GPT-2、OLMo、Gemma 3/4 大模型、Qwen MoE/Next/3.5+、GLM、Kimi、MiniMax、Mistral MLA、Llama 4、Nemotron、MiMo、Ling、LFM、xLSTM、Grok、Cohere、Granite、Step、Laguna、Sarvam 等。
- 展示 MHA/GQA、局部与全局混合注意力、MLA 潜在缓存、稀疏选择、DeltaNet/KDA、Mamba-2、短卷积、mLSTM 状态、MoE 与 LatentMoE、循环共享权重、CCA/GDLA 及 DeepSeek V4 CSA/HCA 的逻辑结构。
- Dory、Inkling 2 Mini、GLM-5.4 分别以 36、24、78 组独立层权重执行 56、48、106 次块调用。选层器按执行顺序排列，参数汇总只计一次共享权重。GLM-5.4 中间层第二轮复用首轮稀疏选择，并有自己的 128-token 窗口。
- Olala 区分 Mamba-3 的固定主状态和 DiffTPA 的历史 K/V。缓存视图按发布实现计入展开的 K/V，画廊给出的 15.3125 KiB/token 对应因子化存储。Mistral Large 4 的 72 层按配置引用 63 份独立 KV 缓存。
- 每个新主干有总览、逐层列表、混合算子、前馈/专家、状态/缓存和架构补充入口。选层后使用该层的 heads、K/V 宽度、混合类型、专家配置与窗口参数。
- **通用主干的参数栏明确显示结构估算。** 不是每个模型都经过逐权重验证；媒体编码器、MTP、ngram 表、专用 residual/indexer 参数等可能只列出配置与接口，不能把小计当成全模型精确参数。
- **状态估算不是峰值显存。** MLA 展示潜在缓存，朴素实现可能保留展开 K/V；稀疏索引器、重叠压缩组、内核临时空间和特殊算子辅助状态可能未计入，界面以「部分状态估算」标明。
- 对通用专用算子，内部动态路由/分块规则只展示公开配置与实现能确定的形状，不推断真实索引值、激活数值、性能或路由分布。不同模型的 gate/normalization/clipping 元数据保留在配置说明中。

## 已核对的代表主干

以下 14 个公开配置用 Transformers 5.12.1 在 PyTorch **meta device** 上实例化，并与本项目结构计数逐项比较：GPT-2 XL、OLMo 2 7B、OLMo 3 7B、Phi-4、SmolLM3、Qwen3 30B-A3B、GLM-4.5-Air、GPT-OSS 20B、DeepSeek V3、MiniMax M2、LFM2.5 350M、LFM2.5 8B-A1B、Qwen3-Next 80B-A3B、Nemotron 3 Nano 30B-A3B。

结果在 [reference-counts.json](reference-counts.json)。这证明指定参考主干的权重计数一致，不代表所有系列变体、辅助预测头或媒体分支均已核对。复核不下载真实权重：

```bash
python scripts/verify-gallery-reference.py
```

模型可能把部分声明层用于辅助预测、循环共享或多次 attention 子层。例如 LongCat 的 `num_layers` 是包含两次 MLA 的复合块，Step 配置可能包含主干之外的额外 `layer_types`。主图优先遵从已读取配置与实现语义；画廊的 layer mix 文本作为来源对照保留，不强行改写配置以匹配网页描述。

## 来源与例外

所有条目都有画廊链接和配置来源链接。`src/data/gallery-manifest.json` 保存原始卡片 ID、来源、配置提交 revision 和快照日期。这里不复制画廊图片、长段说明或付费图集，只使用模型名称、结构事实及来源链接，自行生成交互图。

- 多数配置直接来自官方公开仓库，固定到读取时的 commit SHA。
- Llama、部分 Gemma、Antares、Muse Spark 等受限配置使用公开镜像，在模型库标注。镜像不表示读取了官方受限内容。
- **Tiny Aya**：公开 GGUF 的结构元数据转换成可视化配置，局部/全局周期参考官方模型卡。不是原始 HF `config.json`。
- **Soofi S**：其官方模型卡明确声明采用 Nemotron 3 Nano 参考设计；使用 NVIDIA 参考结构，并按 Soofi 卡片修正共享专家信息。不是独立发布的 Soofi 配置，不承诺与未公开 checkpoint 全部字段一致。
- **BTL-3**：读取官方 `adapter_config.json`，解析其中的 `base_model_name_or_path`，使用 Qwen3.6-27B 基座结构；LoRA 权重及目标参数额外计数未纳入。
- **Ember-1**：按官方基座关系使用 Kimi K3 结构；未公开的派生差异不推测。
- **GLM-5.4** 的重复层范围与第二轮窗口来自发布说明，投影、专家及词表的参考宽度来自固定版本的 GLM-5 配置。画廊报告 1M 上下文，派生配置保留精确长度未披露的状态。[发布说明](https://z.ai/blog/glm-5.4) · [画廊条目](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/)
- **Datology XL** 的报告给出 Qwen3-30B-A3B 主干、129,280 词表及通过 YaRN 扩展的 65,536 上下文。快照记录报告和参考主干的固定版本。[技术报告](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf)
- Marin Mochi 的图鉴上下文为 262,144，此次收录的 checkpoint 配置为 65,536。模型库展示图鉴值，场景校验和工作台采用配置值。[配置](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/f683d02a689b6545a093442667f13020000dc030/config.json)
- **Mistral Large 3**：使用官方 `params.json` 映射其原生字段，原始文件保留。
- 大型 Nemotron 量化配置含数万条逐权重映射。可视化快照保留所有架构字段，并移除冗长的逐权重量化映射；原文件的固定版本链接和省略说明一起保存。这里不按省略后的配置加载权重。

## 性能与更新

模型库和配置按需动态导入，打开主页面不会一次解析全部模型。没有后台下载模型权重或执行 `trust_remote_code`，也不发送配置到推理服务。

本次页面清单是固定快照，不宣称自动包含网站未来新增条目。维护脚本默认仅检查本地清单与 SHA-256，不联网改动配置：

```bash
python scripts/refresh-gallery.py
# 可选：重新读取清单中固定版本的原始配置；派生和压缩快照保持不变
python scripts/refresh-gallery.py --fetch
```

快照校验结果：[snapshot-hashes.json](snapshot-hashes.json)。增添未来条目时应更新清单、配置与家族规则，再运行整库测试。未经支持的任意 `model_type` 仍会被拒绝，不能把所有 JSON 自动视作已验证架构。

## 验证

整库测试覆盖 140 个画廊条目的配置加载、全部语言主干视图、各类混合层、Decode 状态、图的无环依赖、有限整数维度与来源身份。统一目录另覆盖全部 366 个条目的去重、5 个快捷配置的合并、Qwen3 配置版本与精确型号检索。浏览器测试覆盖两个入口、当前模型标记、版本切换、自定义导入、搜索/筛选、加载、导出 provenance、派生来源提示、手机布局及原有适配器回归。

![模型库](library.png)

![同一模型的配置版本](library-variants.png)

![混合状态视图](deltanet.png)
