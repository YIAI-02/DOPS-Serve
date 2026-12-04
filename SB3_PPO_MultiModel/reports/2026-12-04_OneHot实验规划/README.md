# One-hot 多模型实验方案（已确认）

日期：2026-12-04。状态：用户已确认方案并授权实现和提交 12 份训练；代码已实现。提交目标按用户最新指示改为北大 wm2 HPC，验收及实际作业状态见 [本轮记录](../2026-12-04_OneHot训练结果/README.md)。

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
| 主结果 | 固定预算的 Final；报告 seed 0/1/2 各自结果、均值和标准差；Best 作为辅助 |
| 本轮边界 | 只训练与训练内评估；不启动到达场景评估、泛化或正式 Bifocal 搜索 |

## 分支与基线

- 分支：`codex/onehot`，从远端 `main` 的 2026-12-03 “Sync current single-model and multimodel PPO training code” 建立。
- 本轮在该分支的独立工作区实现，原本地未提交工作保持原状。
- 两条实验应采用同一基线、PD 时间尺度、工况、预算和评估协议。
- 后端为解析模拟。旧 log1p 结果作为历史参考；本轮还调整 A/C 输入尺度及 C/D 奖励，不能把相对旧结果的变化全部归因于编码。

## 最小修改范围

- 固定顺序：1.8b=[1,0,0]，7b=[0,1,0]，14b=[0,0,1]。用三维 ID 替换五维结构 log1p，A/B/C/D 总输入变为 21/29/12/21。
- 保留负载、KV 及其原有 log1p，actor/critic 各两层 64 单元，动作和其他 PPO 设置沿用基线。
- 模型子集和输入顺序变化时，编码仍保持固定三维；model_shapes.json 继续供模拟器和工况校验使用。
- 编码和 PD 输入尺度在现有配置/元数据中明确记录；保留全 NPU 基线及 speedup=T_allNPU/T 的既有口径。
- 保留旧 checkpoint、训练结果和全部中文注释。

## 代码与执行入口

- [env.py](../../dops_sb3/env.py)、[train.py](../../dops_sb3/train.py)：one-hot、A/C 输入 PD、四组奖励 PD及对应元数据。不能将所有 normalization_s 直接替换，否则会误改全 NPU speedup。
- [multimodel_report.py](../../dops_sb3/multimodel_report.py)：修正硬编码的模型编码元数据；本轮不用其依赖 Bifocal 的全套报告流程。
- [mixed_results.py](../../dops_sb3/mixed_results.py)、[plot.py](../../dops_sb3/plot.py)：复用训练内汇总，修正“全 NPU”文字口径，补逐 LLM 及收敛诊断。
- [submit_multimodel_hpc.sh](../../slurm/submit_multimodel_hpc.sh)：验收成功后提交固定基线、12 个独立训练作业和训练内报告；底层 [multimodel_hpc.sh](../../slurm/multimodel_hpc.sh) 对四组显式传 pd，不提交 Bifocal 或 arrival。2026-12-05 按用户要求改为每份独立 `sbatch`，不设置数组并发上限；每项 64 CPU、时限 5 天，训练步数保持原预算。
- 最小验收覆盖三模型固定编码、四组观测维度、PD 时间线/奖励、全 NPU speedup 口径、保存重载和短训练；沿用现有测试入口。

执行顺序：本地修改 → 建立 wm2 login/data 持久 SSH 连接 → 经 data 上传独立源码目录并逐文件核对 → login 提交计算节点 PPO 预检 → 432 工况固定基线 → 12 份独立训练 → 训练内报告。

本轮不调用 `post_training_generalization.py --launch`、arrival 提交入口或依赖 Bifocal 的 report 阶段。现有 preflight 含 Bifocal 短回放，实现时采用仅覆盖本次 PPO 改动的预检。训练内报告复用 `python -m dops_sb3.plot <实验根目录> --compare`。

## 收敛与性能报告

- 各工况 T/T_PD，三模型等权均值、逐模型结果，以及训练 reward / 固定评估曲线。
- value_loss、explained_variance；policy_gradient_loss、entropy_loss、approx_kl、clip_fraction；总 loss、学习率和更新次数作为辅助。
- 保留原始曲线，以环境步数和优化进度标注。总 train/loss 是最后一个 minibatch 的组合值，不能单独判断收敛；结合性能平台、价值估计与策略更新稳定性分析。
- 同样环境步数下 C/D 完成的推理批次约为 A/B 的九倍；记录实际批次和请求数。A/B 与 C/D 的原始 loss 不直接排名。
- 主表按 A/B/C/D 分别展示三个 seed 的 Final，各 seed 先计算训练工况指标，再汇总均值和标准差；同时列出逐 LLM 结果。Best 作为辅助，不以最优 seed 替代主结果。
- 用户再次明确本轮不需要泛化实验。本轮范围收敛为 432 训练工况的性能与收敛报告，暂不新增 TTFT/TPOT 采集；到达场景与相关指标留待后续单独安排。

指标口径参考：[SB3 logger](https://stable-baselines3.readthedocs.io/en/v2.9.2/common/logger.html)、[PPO 源码](https://stable-baselines3.readthedocs.io/en/v2.9.2/_modules/stable_baselines3/ppo/ppo.html)。

## 工件与交付路径

本轮使用以下独立路径：

- 本地独立工作区：`/Users/jiaqiyang/Desktop/Daily_2026/02_Projects/DOPSRT/DOPS-Serve-onehot`，检出 `codex/onehot`。
- 源码范围：工作区内 `SB3_PPO_MultiModel/`；只改上述环境、训练、元数据、报告、测试和必要 Slurm 入口。
- wm2 独立源码目录：`/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_OneHot`。
- 训练工件：独立源码目录内 `runs/qwen_three_models_onehot_pd_20261204_64cpu/`，包含 `A/seed0` 至 `D/seed2` 的配置、Initial/Best/Final、checkpoint 和原生日志。
- 本地结果报告：工作区内 `SB3_PPO_MultiModel/reports/2026-12-04_OneHot训练结果/`，保留逐 seed、逐模型、逐工况表格及收敛曲线。

本轮执行本地实现、必要验收、wm2 同步与逐文件内容核对，再提交 12 份训练。仅完成当前预算，依据收敛报告另行决定加训；不串联到达场景或泛化任务。
