# Part B 实验报告：详细提示词到 SVG 徽标的 LoRA 微调

## 目标

本项目的目标不是让 Gemma 3 270M 达到 Sonnet 级别的 SVG 徽标生成质量，而是观察一个很小的基座模型在 LoRA 微调后，是否能比它自己的基座版本更稳定地产生有效 SVG，并用一个透明、可解释的程序化 reward 进行度量。

作业真正的评分指标由老师保留；本项目中的 `reward.py` 是训练和分析用的代理指标。因此，报告重点放在 reward 设计、相对基座模型的变化、以及代理指标是否被模型“钻空子”。

## Reward 设计

`reward.py` 返回 `[0, 1]` 区间内的总分，并输出分项诊断。reward 分为六个部分：

| 分项 | 权重 | 检查内容 | 设计理由 |
|---|---:|---|---|
| `structure` | 0.22 | 是否只有一个可解析的 `<svg>`，是否有 `xmlns`，是否使用 `viewBox="0 0 256 256"`，是否没有额外说明文字 | 模型首先必须遵守 SVG 输出协议。 |
| `safety` | 0.12 | 是否没有脚本、外部 URL、图片引用或不安全标签 | 生成的 SVG 应该是自包含且安全可渲染的。 |
| `geometry` | 0.17 | 图形元素数量是否合理，坐标是否大体在画布范围内，是否没有坍缩成一个点，填充 path 是否闭合 | XML 合法不等于图像有效，仍需避免空图、越界和退化几何。 |
| `palette` | 0.16 | 是否有显式颜色，配色数量是否适中，是否同时使用 fill/stroke，是否不是单一灰阶 | 徽标通常需要一个小而清晰的配色系统。 |
| `prompt_alignment` | 0.23 | 是否覆盖提示词中的颜色类别、明确 hex 颜色、以及圆形、边框、点、渐变、path 等形状线索 | 这是提示词保真度的代理指标。考虑到 270M 模型很小，该项设计得比较宽松。 |
| `anti_degenerate` | 0.10 | 是否没有 markdown/prose，SVG 是否过短或过长，是否存在重复元素刷分 | 避免模型只满足某个简单规则而产生退化输出。 |

我先用验证集的金标准 SVG 对 reward 进行校准。`results.dry_run.json` 显示，验证集目标 SVG 的平均分为 `0.959498`，分项均值如下：

| 分项 | 金标准均值 |
|---|---:|
| `structure` | 1.000000 |
| `safety` | 1.000000 |
| `geometry` | 0.993760 |
| `palette` | 0.968382 |
| `prompt_alignment` | 0.854349 |
| `anti_degenerate` | 0.991176 |

这个校准结果说明 reward 没有过度苛刻：Sonnet 生成的目标 SVG 即使用了渐变、clip path、filter 或较丰富的颜色，也不会被误判为低质量。同时，平均分没有直接到 1.0，说明 reward 仍保留了一定区分度。

## 训练设置

基座模型：`google/gemma-3-270m-it`，通过 ModelScope 下载到 `./gemma3-270m`。

训练脚本：`train_peft.py`。

核心超参数来自 `train_config.yaml`：

| 设置 | 数值 |
|---|---:|
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| 目标模块 | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| 最大序列长度 | 1536 |
| 单卡 batch size | 1 |
| 梯度累积步数 | 8 |
| 训练轮数 | 3 |
| 学习率 | 0.0002 |
| 学习率调度 | cosine |
| 训练中验证 | 关闭 |
| 自评解码 | greedy，生成到 `</svg>` 或 `max_new_tokens=768`，`repetition_penalty=1.05` |

训练集只有 219 条样本，过拟合和格式退化都是主要风险。本地机器是 RTX 4060 Laptop GPU，显存 8GB。由于 Gemma 词表较大，长 SVG 序列在训练中计算验证 loss 时会产生很大的 logits 张量，导致 OOM。因此本次实验关闭了训练过程中的 eval loss，训练结束后再用生成式自评脚本评估。

训练 loss 只作用在 assistant 的 SVG token 上：system/user token 的 label 被设为 `-100`，不会参与 causal LM loss。

## 自评结果

自评命令：

```bash
python student_kit/eval_self.py --base-model ./gemma3-270m --adapter ./adapter --valid valid.jsonl --output results.json
```

完整训练已在本地完成。3 个 epoch 训练约 6 分钟，最终训练 loss 为 `0.8391`。生成式自评较慢，基座模型和 LoRA adapter 合计约 31 分钟。

本次结果是负结果：LoRA adapter 没有超过基座模型。

| 模型 | 平均 reward | Structure | Safety | Geometry | Palette | Prompt alignment | Anti-degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基座 Gemma 3 270M | 0.157955 | 0.103529 | 0.117647 | 0.113208 | 0.095794 | 0.035882 | 0.782353 |
| LoRA 微调模型 | 0.100000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| Delta | -0.057955 | -0.103529 | -0.117647 | -0.113208 | -0.095794 | -0.035882 | +0.217647 |

从 `results.json` 统计得到：

- 基座模型：17/17 个输出包含 `<svg`，17/17 个输出使用 markdown 代码围栏，4/17 个输出包含 `</svg>`，2/17 个输出能得到非零结构分。
- LoRA adapter：17/17 个输出包含 `<svg`，0/17 个输出使用 markdown 代码围栏，0/17 个输出包含 `</svg>`，0/17 个输出可解析。

## 失败模式分析

LoRA adapter 确实学到了一些表面格式：它会直接以 `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">` 开始，而不再像基座模型那样套上 markdown 代码块。它也在若干样本中复制了提示词里的颜色，例如 `#E8ECEF` 和 `#F2994A`。

但是，LoRA 输出经常陷入重复片段，例如 `C128 128 128 128...`，并且在生成长度限制前没有输出闭合的 `</svg>`。由于 reward 要求输出是一个完整、可解析的 SVG，这导致 adapter 的所有验证样本都被结构项拦截，最终总分只有 `0.1` 左右。

这也是一个比较典型的 Goodhart 现象：模型学到了“看起来像 SVG 的前缀”和一些颜色模式，但没有真正学会完整 SVG 的结构规划。主观上看，LoRA 输出的开头比基座更像数据集目标；但代理 reward 正确地惩罚了缺失闭合标签和重复几何片段。基座模型虽然更杂乱，并且总是带 markdown 围栏，但它偶尔能闭合一个较小 SVG，所以平均分反而更高。

最可能的原因是本地显存限制与长 SVG 目标发生冲突。样本完整 token 长度中位数约为 1223，90 分位约为 1893，最大约为 3534；而本次训练的 `max_seq_length` 为 1536。这意味着一部分长样本在训练时会被截断，模型看不到完整的 `</svg>` 后缀，从而削弱了它学习闭合 SVG 的信号。

## 样例分析

| 样例 | 基座模型行为 | LoRA 微调模型行为 | Reward 解释 |
|---|---|---|---|
| 0 | 输出以 fenced ` ```xml ` 开始，namespace 错误，并重复零坐标。 | 输出有正确 SVG 前缀和较合理的配色，但重复 `C128 128...`，没有闭合。 | 微调改善了开头格式，但没有通过可解析性要求。 |
| 1 | 同样带 markdown 围栏，SVG 片段格式不完整。 | 使用了提示词颜色如 `#E8ECEF` 和 `#F2994A`，但 path 重复且未闭合。 | 颜色复制有进步，但 structure 分仍为 0。 |
| 2 | 生成了类似 SVG 的代码块，但 polygon 语法错误。 | 生成了更长的瓶子/渐变风格前缀，但元素重复且没有 `</svg>`。 | adapter 学到了一些数据集风格，但没有学会完整 SVG 规划。 |

## 后续改进方向

下一轮实验应优先处理“闭合 SVG”问题，而不是继续扩大 LoRA。可尝试：

- 只使用完整 token 长度小于 1536 的样本训练，避免截断掉 `</svg>`。
- 对长 SVG 做压缩或简化预处理，让所有训练目标都能完整放入上下文。
- 修改数据集构造逻辑：即使发生截断，也强制保留合法的 `</svg>` 结尾。
- 降低学习率到 `5e-5` 到 `1e-4`，减少重复片段和模板坍缩。
- 减少 LoRA target modules，只训练 attention 投影层，降低过拟合风险。

本次实验不能算作模型质量提升，但它是可复现的，并且失败模式比较清楚：模型从“混乱的 fenced SVG”移动到了“格式正确开头但未闭合的 SVG 模板”。这说明 reward 的结构项是必要的，也说明仅优化 token-level SFT loss 不一定能带来程序化 reward 的提升。

## 可复现命令
```bash
pip install -r requirements.txt
pip install modelscope
modelscope download --model google/gemma-3-270m-it --local_dir ./gemma3-270m
python train_peft.py --config train_config.yaml
python student_kit/eval_self.py --base-model ./gemma3-270m --adapter ./adapter --valid valid.jsonl --output results.json
``
## 提交文件

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`
- `reward.py`
- `train_config.yaml`
- `results.json`
- `report.md`
