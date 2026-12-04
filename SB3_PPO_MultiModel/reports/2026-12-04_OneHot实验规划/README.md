# One-hot 多模型实验方案（讨论稿）

日期：2026-12-04。状态：核心训练合同已确定，正在确认结果选用与服务指标口径；尚未修改训练代码或提交作业。

## 已确定的实验合同

| 项目 | 设置 |
| --- | --- |
| 目标 | 固定 Qwen 1.8B、7B、14B；后续与专属输出头方案比较 |
| 版本 | A/B/C/D，各自比较同版本的两种模型条件化方式 |
| 输入缩放 | A/C 的设备时间线除以当前模型、当前工况的 PD 耗时；B/D 不新增时间线 |
| 奖励 | 四组均为 −Δtime/T_PD，完整 episode 为 −T/T_PD |
| 训练工况 | 保留原 432 项，每模型 144；均参与训练，heldout 为空 |
| 预算 | 每份 1,002,240 环境步，seed 0/1/2，从头训练 |
| 数量 | one-hot 共 12 份，总计 12,026,880 环境步 |
| 停止与加训 | 先完成原预算，查看性能和 loss 收敛后再决定是否加训，不自动追加 |
| 本轮边界 | 只训练与训练内评估；不启动到达场景评估、泛化或正式 Bifocal 搜索 |

## 分支与基线

- 分支：`codex/onehot`，从远端 `main` 的 2026-12-03 “Sync current single-model and multimodel PPO training code” 建立。
- 本轮通过 GitHub 连接记录方案，原本地未提交工作保持原状；实现时使用该分支的独立工作区。
- 两条实验应采用同一基线、PD 时间尺度、工况、预算和评估协议。
- 后端为解析模拟。旧 log1p 结果作为历史参考；本轮还调整 A/C 输入尺度及 C/D 奖励，不能把相对旧结果的变化全部归因于编码。

## One-hot 最小改动建议

- 固定顺序：1.8b=[1,0,0]，7b=[0,1,0]，14b=[0,0,1]。用三维 ID 替换五维结构 log1p，A/B/C/D 总输入变为 21/29/12/21。
- 保留负载、KV 及其原有 log1p，actor/critic 各两层 64 单元，动作和其他 PPO 设置沿用基线。
- 模型子集和输入顺序变化时，编码仍保持固定三维；model_shapes.json 继续供模拟器和工况校验使用。
- 编码和 PD 输入尺度在现有配置/元数据中明确记录；保留全 NPU 基线及 speedup=T_allNPU/T 的既有口径。
- 保留旧 checkpoint、训练结果和全部中文注释。

## 代码与执行入口

- [env.py](../../dops_sb3/env.py)、[train.py](../../dops_sb3/train.py)：one-hot、A/C 输入 PD、四组奖励 PD及对应元数据。不能将所有 normalization_s 直接替换，否则会误改全 NPU speedup。
- [multimodel_report.py](../../dops_sb3/multimodel_report.py)：修正硬编码的模型编码元数据；本轮不用其依赖 Bifocal 的全套报告流程。
- [mixed_results.py](../../dops_sb3/mixed_results.py)、[plot.py](../../dops_sb3/plot.py)：复用训练内汇总，修正“全 NPU”文字口径，补逐 LLM 及收敛诊断。
- [submit_multimodel_boya.sh](../../slurm/submit_multimodel_boya.sh)：当前只提交数组 0–5 且未传 pd，需覆盖 0–11 并显式传 pd。底层 [multimodel_boya.sh](../../slurm/multimodel_boya.sh) 的 train 已能处理 12 份，完成后不会自动启动 arrival。
- 最小验收覆盖三模型固定编码、四组观测维度、PD 时间线/奖励、全 NPU speedup 口径、保存重载和短训练；沿用现有测试入口。

执行顺序：本地修改 → 上传博雅独立源码目录并逐文件核对 → 计算节点 PPO 预检 → 432 工况固定基线 → 数组 0–11 训练 → 训练内报告。

本轮不调用 `post_training_generalization.py --launch`、arrival 提交入口或依赖 Bifocal 的 report 阶段。现有 preflight 含 Bifocal 短回放，实现时采用仅覆盖本次 PPO 改动的预检。训练内报告复用 `python -m dops_sb3.plot <实验根目录> --compare`。

## 收敛与性能报告

- 各工况 T/T_PD，三模型等权均值、逐模型结果，以及训练 reward / 固定评估曲线。
- value_loss、explained_variance；policy_gradient_loss、entropy_loss、approx_kl、clip_fraction；总 loss、学习率和更新次数作为辅助。
- 保留原始曲线，以环境步数和优化进度标注。总 train/loss 是最后一个 minibatch 的组合值，不能单独判断收敛；结合性能平台、价值估计与策略更新稳定性分析。
- 同样环境步数下 C/D 完成的推理批次约为 A/B 的九倍；记录实际批次和请求数。A/B 与 C/D 的原始 loss 不直接排名。
- 到达与排队相关的 TTFT/TPOT 本轮不报告；432 工况的服务侧指标见下方待确认项。

指标口径参考：[SB3 logger](https://stable-baselines3.readthedocs.io/en/v2.9.2/common/logger.html)、[PPO 源码](https://stable-baselines3.readthedocs.io/en/v2.9.2/_modules/stable_baselines3/ppo/ppo.html)。

## 第三轮待确认

1. **checkpoint / seed 选用**：建议以固定预算的 Final 为主，报告每个 seed 及三 seed 均值、标准差；Initial 和 Best 用于解释学习过程，不只挑最好 seed 作为主结论。
2. **TTFT/TPOT 的本轮口径**：建议在已有 Final 的 432 工况评估中记录 token 时间，报告服务侧 TTFT/TPOT；其 P95 是工况分布分位数，不含请求到达或排队。此项复用现有 record_token_times，不增加模拟推进次数；不启动 arrival 作业。也可按用户选择暂缓此项。

确认上述两项后汇总最终方案，达成共识后再实施。后续训练默认博雅一号，遵守项目 AGENTS 的上传、逐文件内容核对和计算节点执行边界。
