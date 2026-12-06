## 2026-12-06：恢复备份原版 Bifocal

正式 `run_trial` 与参考入口已恢复 `backup/bifocal-far-focus-2026-12-03` 验证过的原版评分和调度器。默认参数为 h=2、gamma=0.5、lambda=0.25、eta=0.1、amort_alpha=1、plan_hint_max=3。网格按声明 decode 长度评分；arrival 评分预算为 4096，KV 按实际批次长度预留，刷新间隔沿用实际 decode 长度。保留旧评估的已知长度假设。

本次不修改 RL 观测、网络、奖励或训练工件。被替换的源码、配置、测试和中文注释完整保存在 `preserved/bifocal_before_original_restore_20261206/`。以下带日期的新版 far 说明为历史记录；当前正式算法以本节为准。

# SB3 PPO：固定与混合工况实验

只训练算子放置策略，使用原生 `stable_baselines3.PPO`。从头训练不加载其他实验的策略或 Critic；本轮追加训练保留自身 Final 权重和优化器状态。
这是 DOPS fast/fast 解析模拟环境，不是 NPU/PIM 真机测量，也不执行真实模型生成。

当前支持下述 A/B/C/D 观测与决策粒度对照。原始实验合同描述 A 组；历史 `runs/ppo_seed0` 保留不覆盖。

四组训练方案、实际预算、结果与曲线见[仓库首页](../README.md)。

## 196 工况训练与逐算子奖励（2026-11-16）

### 每个 seed 至少 100 万步续训（2026-11-19）

seed 0、1、2 是分别训练、分别保存的三个模型。用户要求每个模型累计至少 1,000,000 环境步；64 路环境的样本已计入该累计数。A/B 各 seed 已完成 1,244,160 步。C/D 各 seed 从自身 414,720 步 Final 与 Adam 状态续训到 1,002,240 步，即完整 435 个 rollout，每模型新增 587,520 步、255 轮。PPO 参数、工况和每 82,944 步评估的频率均不变，累计 12 次周期评估，Final 单独评估和重载。

入口：`bash slurm/submit_grid196_hpc.sh runs/grid196_burstgpt_20261116 extend100w`。六个 C/D 任务各占一个 64 CPU 节点；旧 C/D 完整工件保存在 `retired/cd_414720/{C,D}/seed{0,1,2}`，原日志、Initial、Best 和历史评估继承到当前目录。未完成批次重启，阶段采样种子为 `414720 + seed`，动作随机数按原生 `PPO.load` 初始化。本次目标由 `--total-timesteps 1002240` 覆盖原始工况配置中的首轮预算。

新增六模型预算 3,525,120 步，当前 12 个有效模型的实际合计为 13,478,400 步；含退役旧博雅 A 的历史正式计划为 14,722,560 步。采用本次用户明确的单模型预算，取代此前整轮总上限。C/D 已全部完成续训和原生重载验收；180 轮历史结果继续保留。旧 BurstGPT 实验的代码、样本、结果与结论已撤下。

C 数组 `17406115`、D 数组 `17406116` 的六个 seed 已于 2026-11-23 10:04:45（北京时间）全部完成。C/D 的 Final 三 seed 均值 ± 样本标准差分别为 0.2481 ± 0.0006、0.2672 ± 0.0040；[最新四组结果与曲线](reports/2026-11-23_四组PPO训练结果/README.md)。

### 上一阶段 A/B 540 轮、C/D 180 轮结果

用户确认继续给 A/B 每模型追加 180 轮，目标累计 540 轮、1,244,160 步；C/D 仍为 180 轮、414,720 步。使用 `configs/grid196_ab_540.json`，采样与优化参数不变，每 82,944 步评估一次，共 15 次。HPC 入口为 `bash slurm/submit_grid196_hpc.sh runs/grid196_burstgpt_20261116 extend540`。

本次从累计 360 轮的 Final 及 Adam 状态继续，原工件归档至 `retired/ab_829440/`。当前 12 个有效模型计划累计 9,953,280 步，含旧博雅 A 的历史正式计划累计 11,197,440 步；用户已明确确认提高此前的 1,000 万步预算，早先中止部分和短测仍单列。上一阶段 12 个 Final 均已验收。

A/B/C/D 共 12 个模型已于 2026-11-19 12:04:57 全部完成训练及重载验收。

| 方案 | 实际 rollouts / 每 seed 环境步 | Final 等权归一化耗时，三 seed 均值 ± 样本标准差 |
| --- | ---: | ---: |
| A | 540 / 1,244,160 | 0.2539 ± 0.0041 |
| B | 540 / 1,244,160 | 0.2846 ± 0.0120 |
| C | 180 / 414,720 | 0.2583 ± 0.0055 |
| D | 180 / 414,720 | 0.2657 ± 0.0014 |

该训练阶段按 196 合成工况的 Final 指标选出的候选为 A / seed 1（0.250921）。[完整四组结果与曲线](reports/2026-11-19_四组PPO训练结果/README.md)；[A/B 540 轮与历史轮次比较](reports/2026-11-19_AB540轮模型结果/README.md)。

Bifocal 的 16 组候选已完成 196 工况搜索及独立回放：最好共用参数归一化耗时 0.270870，逐工况候选最低值 0.239084。[结果、参数与完整计划](runs/bifocal_grid196_20261119/README.md)。

本轮使用 `configs/grid196.json`。每个新批次等概率抽取一项工况，prefill 和 decode 各取 64、256、512、1024、2048、4096、8192，推理 batch 取 1、4、8、16。每段最多执行 `min(256, ceil(decode_len/16))` 个 decode token，按实际余数结束末段。

A/B 的九个算子获得各自跨 28 层、两个分片和同段所有 token 的奖励。模拟器在真实节点提交后记录全局完成时间上界的增量，按主算子归类，以同工况冷缓存全 NPU 耗时归一化。每段最后一步的 `info["operator_rewards"]` 给出按 `OPERATORS` 排列的九项结果。PPO 把这些值填入同环境的九条 transition 后计算 GAE。Gym 返回的在线标量供 Monitor 累计整批耗时。C/D 每步采用整段实际耗时。

本轮采样为 64 环境 × 36 步，每轮 2,304 个样本。A/B/C/D 各取 seed 0、1、2，首轮每模型 414,720 步，12 个模型预算合计 4,976,640 步。全部模型和后续评估均在北大 HPC。博雅入口故障后，按用户授权将 A 的三个 seed 在 HPC 从头重训，额外 1,244,160 步，首轮累计计划 6,220,800 步。B/seed0 从原生 331,776 步检查点保存的权重和优化器续训，该存档位于第 144 轮更新前，对应已完成更新的 329,472 步；未完批次重新采样。

2026-11-18，A/B 各追加 180 个 rollout，累计 360 轮、829,440 步；C/D 保持 180 轮、414,720 步。当前有效模型总预算为 7,464,960 步，计入博雅旧 A 的重训后，正式累计计划为 8,709,120 步。A/B 使用 `configs/grid196_ab_extended.json`，仍每 82,944 步评估一次，累计 10 次。六个模型均从首轮 Final 保留权重和 Adam 状态续训；首轮完整工件保存在 `retired/ab_414720/`，继续沿用原始 Initial、历史日志、周期评估和 Best。上一轮未保存结束时的采样器/RNG 末态，未完成批次重启，阶段采样种子为原 seed 加 414,720，动作随机数按原生 `PPO.load` 初始化。

累计 360 轮的 A/B 续训已经完成。原启动入口为 HPC 工作目录中的 `bash slurm/submit_grid196_hpc.sh runs/grid196_burstgpt_20261116 extend`。`train.py --continue-from` 在新输出目录继承首轮历史，只增加累计训练预算；验收前不把旧 summary 当作新结果。HPC 入口为 `slurm/grid196_hpc.sh`；接近作业时限时仍在完整 PPO 更新后保存模型、优化器、随机状态、各环境未完成批次和监控计数，并重新排队续训。

在 HPC 工作目录内，`bash slurm/submit_grid196_hpc.sh runs/grid196_burstgpt_20261116` 仅提交四组训练及重载验收，不自动提交泛化。`submission.csv` 保存当前作业号。博雅原工件和作业记录用于追溯。

用户告知博雅于 2026-11-18 09:00 至 11-20 09:00 停电调整。11 月 17 日博雅 SSH 入口持续重置或超时，本机和 HPC data 两条路径均未能取得 A 工件。按用户授权在 HPC 重训 A；旧泛化的自动提交与 final 入口已删除。每 3 小时巡检复用 HPC 的已认证连接。


### 新 BurstGPT 固定时间窗评估（2026-11-23 已完成）

旧 `burstgpt_eval.py`、满批回放测试、旧 `final` 自动入口及 2,048 条样本的结果已经删除。原始完整 CSV、训练模型、196 工况结果与 Bifocal 搜索结果保留。

新入口为 `dops_sb3.burstgpt_generalization`。正式抽取 16×512 条新请求，排除输入超过 8192 的记录和已用行号；按固定 1 秒窗、1×/10×/20×/50× 到达率形成 batch 1–16，超出 16 按到达顺序拆分。A/B/C/D 各按 196 工况 Final 成绩选择一个 seed；比较 PD、全 NPU、全 PIM 和固定参数 Bifocal。主指标为 `1 − 总服务耗时 / PD 总服务耗时`，组批、排队与响应指标另表报告，均不计算法 CPU 开销。

C/D 六个 seed 均已完成 1,002,240 步及原生 Final/Best 重载验收，24 项真实模型边界验收通过后开始正式泛化。A1/B1/C0/D0 与固定 Bifocal 参数已在测试前冻结；八种方法的 4,641 个形状均完成，报告作业于 2026-11-23 12:16:05 正常退出。

| 阶段 | 作用 | 前提 |
| --- | --- | --- |
| `prepare` | 检查全部十二个 Final 预算，冻结四个代表模型和 Bifocal 参数，固定请求及四档批次清单 | C/D 六个训练作业含重载验收均为 `COMPLETED` |
| `profile all_npu` | 计算同形状全 NPU 服务曲线，用于 PPO 时间观测归一化 | `prepare` 成功 |
| `profile <方法>` | 分别计算 `all_pim`、`pd`、`bifocal`、`A`、`B`、`C`、`D`，每个方法 64 CPU，可并行 | 全 NPU 曲线齐全 |
| `report` | 从共享批次清单、服务曲线重算配对指标与在线回放，生成报告 | 八种方法全部完成 |

HPC 提交格式：`sbatch slurm/burstgpt_generalization_hpc.sh <阶段> <训练目录> <新泛化目录> [方法或报告目录]`。只在前一阶段成功后提交下一阶段；脚本读取 `submission.csv` 中的 C/D 百万步作业并检查六个 seed 的状态，不会自动串接到训练提交入口。`prepare` 必须使用新目录；`profile` 可复用该目录中已完成的形状曲线，不重抽样或重选 seed。

本轮训练目录为 `runs/grid196_burstgpt_20261116`；新泛化目录为 `runs/burstgpt_window1s_20261120`，报告目录为 `reports/2026-11-20_BurstGPT固定时间窗泛化`。主指标最优为原速 C0（相对 PD 降低 12.95%），10×/20×/50× 为 A1（降低 13.06%/16.40%/17.21%）；B1 原速慢 5.41%。[完整泛化结果与验证](reports/2026-11-20_BurstGPT固定时间窗泛化/README.md)。

## 已知 decode 长度的混合工况训练（2026-11-15）

每个模型在同一批请求的 prefill 开始前获得目标 decode 长度。以原 9 种输入长度和推理 batch 组合为基础，训练长度为 64、128、512、1024，每批从 36 个三元组中等概率抽取一个。最终泛化评估使用同一组输入和 batch，decode 长度为 256、796，共 18 种工况。

- 观测在原混合工况输入后追加 `log1p(decode_len)`，A/B/C/D 分别为 18/26/9/18 维。每 4 个 decode token 刷新放置，尾段按实际 token 数执行。各请求独立预留并更新 KV。
- 每批奖励按该三元组的冷启动全 NPU 批次耗时归一化。A/B 每个 seed 的目标为 1,530,000 个环境步，C/D 为 170,000 步。SB3 完成最后一个 2,048 步 rollout，按 Monitor 实际记录统计完整批次、请求数和尾部步数。
- 各方案从头训练 seed 0、1、2。每消耗 20% 目标步数评估全部训练工况并保存检查点。交付模型按最终模型在 36 种训练工况上的等权归一化耗时选取，18 种泛化结果单列。

在博雅 headnode01 的 SB3_PPO 工作目录提交到计算节点，使用新的输出目录。

```bash
module load slurm
bash slurm/submit_mixed_boya.sh runs/mixed_decode_20261115 configs/mixed_decode_workloads.json
```

## 混合工况训练（2026-11-13）

使用 `--workloads configs/mixed_workloads.json` 开启本轮实验；省略该参数仍运行下文的原固定 64+64 实验。每组、每个 seed 训练一套覆盖全部工况的策略，不为每种工况单独训练模型。

- 训练集合：输入长度 `{64,256,1024}` × 推理 batch `{1,4,16}`，共 9 种。每次 reset 等概率采样一种，batch 内请求同步、同长，共享算子放置，实际执行 64 次 decode；每个 episode 从冷缓存开始。
- 泛化集合：输入长度 `{128,512}` × batch `{2,8}`，共 4 种，仅评估最终模型，不参与训练、best checkpoint 或交付模型选择。
- ABCD 共同追加 `log1p(输入长度)`、`log1p(推理 batch)`，维度为 17/25/8/17；原有观测和动作差异保留。PPO 参数仍由 `configs/ppo.json` 给出。
- 奖励仍为负时间增量除以全 NPU 基线，分母使用当前工况的完整批次耗时。综合指标为 9 种工况的 `T / T_all_npu` 等权均值，越低越好；逐工况实际耗时另外保存。
- ABCD × seed 0/1/2，各 10,000 个批次 episode，每 500 个 episode 明确遍历全部 9 种工况。A/B 每批 153 steps，C/D 每批 17 steps；同 seed 的工况采样序列前缀一致，评估不消耗训练采样随机数。原生 PPO 完成尾部 rollout 后结束，实际步数及优化次数另行记录。
- 一个 episode 是一个 batch；`complete_episodes` 为完整批次数，`complete_requests` 为这些批次包含的实际请求数，`workload_counts` 保存逐工况抽样次数。
- 本轮不设性能通过阈值，不据中途性能早停。完整保存 Initial/Best/Budget/Final、逐工况曲线、三 seed 均值与样本标准差及未见工况结果；loss 作为诊断，不等于调度效果。
- `slurm/submit_mixed_boya.sh` 将本轮作业固定到已验收的 node001，每次 2 CPU、2 GB、0 GPU，训练时限 48 小时。2 GB 内存申请依据综合验收作业约 333 MiB 的实测峰值，原通用提交入口的默认资源保留。

```bash
.venv/bin/python -m dops_sb3.train --workloads configs/mixed_workloads.json --variant D --seed 0 --out runs/new_mixed_d0
# 在博雅 headnode01 加载 Slurm 后提交；所有测试和训练在计算节点执行。
sbatch slurm/run_boya.sh train runs/new_mixed_d0 --workloads configs/mixed_workloads.json --variant D --seed 0
.venv/bin/python -m dops_sb3.plot --compare runs/new_mixed
```

运行目录新增 `workloads.json`、逐工况 `normalization.json`、`eval/workloads.json` 与 `figures/workload_latency.png`。`verify_run` 逐工况重载检查；汇总同时输出 `aggregate.csv`、逐工况结果、曲线和 `report.md`。12 次正式训练全部完成后，汇总按 9 种已见工况的 Final 综合指标选择一个候选，复制至 `selected_model/model.zip` 并附配置和选择依据；泛化结果不参与选择。历史 `runs/` 保留，不覆盖。

以下章节记录原固定工况实验及其历史结果；其中原观测维度和单请求预算不代表混合模式。

## 四组观测与决策粒度实验

| 组别 | 观测 | 动作 | 每请求步数 |
| --- | --- | --- | ---: |
| A | 原始 15 维 | Discrete(2)，逐算子选择 | 153 |
| B | 增强 23 维 | Discrete(2)，逐算子选择 | 153 |
| C | 原始信息范围 6 维：设备时间、阶段、decode 进度 | MultiBinary(9)，整段放置 | 17 |
| D | 增强 15 维 | MultiBinary(9)，整段放置 | 17 |

B/D 的共同输入依次为：`log1p(当前已写 KV token 数)`（1）、段开始 NPU 权重驻留（7）、段开始 PIM 权重驻留（7）。权重类别顺序为 Q、K、V、O、FFN_W1、FFN_W3、FFN_W2；驻留标记取 0/1，允许两边同时驻留。增强观测不使用最终生成长度、完成百分比或绝对设备时钟。

B 再附加 Q、K、V、QK、SV、O、FFN_W1、FFN_W3 的三值前缀（8）：−1 未选、0 NPU、1 PIM。首个未选位置确定当前算子；八项全选时当前为 FFN_W2，因此无需算子 one-hot 或额外 mask。

驻留标记描述整类权重在段开始时是否全有/全无，并在段内冻结。两个 PIM 各保存自己的 shard；仅在完整段边界合并标记。当前固定大容量配置下使用这一压缩；若出现部分层驻留或 PIM 分片不对称，环境明确报错，不能将其当作未驻留继续训练。后端身份、格式、容量与执行算法均沿用原实现。

四组共同使用原生 PPO：n_steps=2048、batch_size=64、n_epochs=10、learning_rate=3e-4、gamma=1、gae_lambda=0.95，其他参数沿用 `configs/ppo.json`。Actor/Critic 保持各两层 64 单元，CPU 单环境。C/D 为原生条件独立 Bernoulli 输出，不使用 512 类输出头或自回归策略。

四组共 12 次正式训练已完成。Budget 的三 seed 耗时分别为 A 84.709±20.021、B 64.836±0.747、C 63.523±0.000、D 63.484±0.059 ms；完整结果和训练稳定性分析见 [实验报告](reports/2026-11-12_四组PPO实验结果分析.md)。

每组 seed 0、1、2，目标各 10,000 个请求。原生 PPO 完成整个 rollout 后退出，因此 A/B 实际为 1,531,904 步（10,012 完整请求＋68 步），C/D 为 172,032 步（10,119 完整请求＋9 步）。

每 100 个请求评估并存档：A/B 间隔 15,300 步，C/D 间隔 1,700 步。第 10,000 请求处的 `budget` 检查点独立回放；`final` 是最后一次完整 rollout 更新后的策略，二者不混用。

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m dops_sb3.train --smoke --variant D --seed 0 --out runs/new_d_smoke
.venv/bin/python -m dops_sb3.verify_run runs/new_d_smoke
.venv/bin/python -m dops_sb3.train --variant B --seed 1 --out runs/obs_action_ablation/B/seed1
.venv/bin/python -m dops_sb3.plot --compare runs/obs_action_ablation
```

博雅一号的提交入口为 `slurm/run_boya.sh`，例如 `sbatch slurm/run_boya.sh train runs/new_d_seed2 --variant D --seed 2`，训练后自动执行结果核对。

12 次训练全部成功后，可通过依赖它们的 Slurm 汇总作业执行 `slurm/run_boya.sh compare runs/new_ablation`，自动生成四组 CSV 和图表。

每次运行新增 `experiment.json` 记录组别、seed、episode 长度及请求预算；其余沿用现有配置、Monitor/progress、TensorBoard、模型和图表工件。`summary.json` 记录实际完整请求/尾部、rollout、训练 epoch、优化次数、参数量及 initial/budget/best/final。四种策略结果的 actions 均为按段展开的153位，重排为17×9即可比较。

对照入口汇总已完成目录：`comparison.csv`（每个 seed 的策略结果）、`summary_statistics.csv`（组内均值与样本标准差）、`evaluation_statistics.csv`（共同评估点统计）、`loss_statistics.csv`（共同训练 epoch 的原生 loss 统计）、`placements.csv`（完整放置）和 `comparison.json`（覆盖数量/口径）。不足三个 seed 时明确 n，单个 seed 的标准差留空。图表输出到根目录 `figures/`，保留各 seed 曲线及组内均值±标准差。Loss 图展示原始日志。短测图明确标为 SMOKE。

## 实验合同

- 单请求、batch=1、FP16；沿用本地 `qwen_1.8b_shape.json`：28 层、hidden=1536、FFN=8960、12 个 Q heads、2 个 KV heads；TP_QKV=TP_FFN=2。
- 设备为 1 NPU + PIM0/PIM1，CPU0 为 host。只改变放置，拓扑顺序不变。
- prompt=64；prefill 后实际执行 64 次单 token decode。对应 65 次 Transformer 层 DAG 执行；KV 写入共 128 tokens。若把 prefill 产生的首 token 也算作输出，则总输出为 65 tokens。
- 1 个 prefill 决策段 + 16 个 decode 决策段；每段 9 步，episode 共 **153 步**。同类主算子跨 28 层共享选择，decode 每 4 tokens 更新一次。

| 动作位置 | 独立主算子 | 跟随关系 |
| --- | --- | --- |
| 1–3 | Q、K、V 分开 | KV 写入始终位于对应 shard 的 PIM |
| 4 | QK | 同 shard Softmax 跟随 QK |
| 5 | SV | 独立放置 |
| 6 | O | Add1 跟随 O collective 代表设备；LN2 跟随 Add1 |
| 7 | FFN_W1 / gate | 同 shard SwiGLU 跟随 W1 |
| 8 | FFN_W3 / up | 独立放置；必要时向 SwiGLU 所在设备传输 |
| 9 | FFN_W2 / down | Add2 跟随 W2 collective 代表设备；下一层 LN 跟随 Add2 |

每步动作 `Discrete(2)`：0=两个 TP shards 都在 NPU；1=shard0 在 PIM0、shard1 在 PIM1。
PIM collective 的代表设备取 PIM0，但输出在全部参与设备可用。第一层 LN 固定在输入所在 NPU。

每选一次动作，执行已确定的拓扑前缀，并停在下一个未决定的算子；不会提前执行后续层。
第九次选择完成当前 forward 的剩余层；decode 段还完整执行另外 3 个 tokens。
动作之间不添加全局 barrier。段内/段间保留权重缓存、KV、设备与链路时钟；episode reset 克隆真正未执行过的初始状态。

观测共 15 维：NPU/PIM0/PIM1 的累计 available timeline / C（3），prefill/decode one-hot（2），已完成 decode 数 /64（1），当前算子 one-hot（9）。不含 153 个历史动作；隐藏缓存/链路等状态仍保留在模拟器，因此这是压缩观测，不宣称完整 Markov 性。

奖励为 `r_t = -(M_{t+1} - M_t) / C`。M 包括所有已提交任务、设备和链路预留的最大结束时间；初始自动执行部分也计入第一步。
C 固定为冷启动全主算子 NPU 基线的完整请求耗时。`gamma=1`，所以总 reward 精确对应 `-总耗时/C`，全 NPU 基线为 -1。
并行工作未延长 M 时，该步 reward 为 0。第九步的 reward 包含剩余层和 token 的耗时增量。

## 代码来源与入口

- `backend/`：复制自原 `artifacts/burstgpt_critic_20260915/backend/DOPS` 的环境 Python 依赖和两个 JSON，保留中文注释；不携带旧数据、外部模拟器二进制或训练产物。
- `dops_sb3/timing/`：来自原 `artifacts/burstgpt_ppo_20260917/code/src/dops_serve/placement_{compiler,cost,evaluator}.py`。只保留环境计算与完整执行参照，去掉旧 PD 入口并更名。
- `dops_sb3/execution.py`：九类决策的层间展开、跟随规则、原后端内核的可暂停执行。
- `dops_sb3/env.py`：Gymnasium reset/step、状态、增量 reward。
- `dops_sb3/train.py`：原生 SB3 PPO、Monitor、EvalCallback、CheckpointCallback。
- `dops_sb3/bifocal_search.py`：原 Bifocal / 新 far focus 评分、参数搜索和独立计划回放。
- `configs/environment.json`、`configs/ppo.json`：固定工作负载与训练参数。
- `tests/test_environment.py`：完整/增量执行的时间、通信、缓存等价性与 Gymnasium/SB3 接口。

## 本地运行

在本目录中执行，Python 3.12：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python -m dops_sb3.train --smoke --out runs/new_smoke
.venv/bin/python -m dops_sb3.verify_run runs/new_smoke
.venv/bin/python -m dops_sb3.train --out runs/new_training
```

输出目录必须是新目录。`--smoke` 使用 512 steps / n_steps=256，仅验证训练链路；正式参数保持在 JSON 中。
正式预算 1,530,000 env steps；SB3 按完整 2048-step rollout 采样，实际约 1,531,904 steps，约 10,000 episodes。
Actor/Critic 各 2×64，CPU 单环境、seed=0；lr=3e-4、gamma=1、GAE λ=0.95、batch=64、epochs=10、clip=0.2、entropy coef=0、value coef=0.5、grad norm=0.5、advantage normalization 开启。
历史 seed0 运行每 20,480 steps 原生确定性评估一次；当前入口按每 100 个请求评估并保存 checkpoint。固定初始条件下每次评估 1 episode。
历史运行覆盖 seed0；当前四组实验各运行 seed 0、1、2，工作负载仍固定。

## HPC：博雅一号

```bash
ssh -p 19922 -i ~/.ssh/id_ed25519_boya -o IdentitiesOnly=yes bonan01@117.139.124.77
cd /ceph/home/bonan01/workspace/DOPSRT_SB3_PPO
```

独立环境为 `.boya-venv`，Python 3.12、CPU PyTorch，其余依赖沿用 `requirements.txt`。首次配置在头节点执行：

```bash
~/software/miniconda3/bin/python -m venv .boya-venv
env PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL= .boya-venv/bin/python -m pip install \
  --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
env PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL= .boya-venv/bin/python -m pip install \
  --only-binary=:all: --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

```bash
module load slurm
mkdir -p runs
sbatch --qos=debug --time=00:30:00 --job-name=sb3-boya-check \
  slurm/run_boya.sh check runs/new_boya_smoke --variant D --seed 0
# 验收完成后，使用新的输出目录提交后续训练。
sbatch --job-name=sb3-D-s0 slurm/run_boya.sh train runs/new_d_seed0 --variant D --seed 0
```

2026-11-13，验收作业 `177217` 已在 `node001` 通过 26 项测试、512-step 短训练、模型重载和工件核对，状态为 `COMPLETED / 0:0`。短测不代表正式训练收敛。[验收工件](runs/boya_migration_20261113_retry1)与[博雅迁移记录](reports/2026-11-13_博雅一号迁移状态.json)已保留。

### 原 wm2 集群（历史配置）

独立目录：`/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO`。
本地先完成修改；经 data 节点上传并逐文件回读比较内容后，才提交作业。
不上传 `.venv`、本地 `runs` 和缓存。HPC 使用现有 PyTorch 容器的 Python 3.12，在本目录 `.hpc-venv` 安装独立 CPU 版依赖，不依赖容器自带旧 PyTorch。
`slurm/run.sh` 同时将动态库路径指向新环境的 `torch/lib`，并移除外部 PYTHONPATH/LD_PRELOAD，避免容器旧 Torch 动态库混入。

data 节点（只下载）：

```bash
cd /lustre/home/2501111916/workspace/DOPSRT_SB3_PPO
bash slurm/download.sh
```

login 节点（只提交；实际安装与运行在 Slurm 计算节点）：

```bash
cd /lustre/home/2501111916/workspace/DOPSRT_SB3_PPO
mkdir -p runs
sbatch -A hpc2006191081 -q high -p C064M0256G -N 1 -n 1 -c 2 -t 00:30:00 \
  -J sb3-check -o runs/check_%j.out slurm/run.sh setup-check runs/new_hpc_smoke
# 验收通过后，按实测吞吐选定 walltime；这里预留 4 天运行上限。
sbatch -A hpc2006191081 -q high -p C064M0256G -N 1 -n 1 -c 2 -t 4-00:00:00 \
  -J sb3-ppo-s0 -o runs/train_%j.out slurm/run.sh train runs/new_training
```

## 观测与工件

- `train.monitor.csv`：每个 episode 的 reward、长度、真实模拟 latency/speedup；`eval.monitor.csv` 同样记录确定性评估。
- `progress.csv` 和 `events.out.tfevents.*`：SB3 原生 `train/loss`、`policy_gradient_loss`、`value_loss`、entropy、KL、clip fraction、explained variance，以及训练/评估 reward。
- `eval/evaluations.npz`、`best/best_model.zip`、`last_model.zip`、`checkpoints/`。
- `baselines.json`：全 NPU、全 PIM、prefill NPU/decode PIM、20 次随机策略（smoke 为 2 次）。
- `initial_policy.json`、`summary.json`：初始、最终、周期评估最佳策略及动作；包含实测吞吐和实际采样量。
- `figures/reward_latency.png`、`figures/loss.png`：从原生日志生成，不自行计算 loss。
- `versions.json`、`ppo_config.json`、`environment_config.json`、`normalization.json`：复现所需运行参数。

```bash
.venv/bin/tensorboard --logdir runs
.venv/bin/python -m dops_sb3.plot runs/ppo_seed0
```

训练过程中 TensorBoard 可实时查看；PNG 在完成训练后生成，也可用上面的 plot 命令从已有日志生成。
Reward/latency 横轴用训练请求数；Loss 横轴用原生 `train/n_updates`（训练 epoch 计数），避免 SB3 延迟 dump 导致两个 loss 点落在相同 env step 上。
PPO total loss 是原生最后 minibatch 的值，不是整轮平均值；value/policy loss 的口径沿用 SB3。
周期评估在采样期间触发，因此最后一次梯度更新后的 final 策略另行保存、评估和标注；best 指周期评估最优。

## 已归档的运行结果

当前仓库已包含下列结果；重新运行须使用新的输出目录，不能覆盖归档目录。

| 目录 | 用途与状态 |
| --- | --- |
| [runs/ppo_seed0](runs/ppo_seed0) | 正式 CPU 训练，1,531,904 steps，已完成；含 74 个周期 checkpoint、初始/最佳/最终模型、配置、全部指标和曲线 |
| [runs/obs_action_ablation](runs/obs_action_ablation) | A/B/C/D 各三个 seed 的完整训练输出、模型、检查点和汇总分析 |
| [runs/bifocal_far_20261112](runs/bifocal_far_20261112) | 新 far 评分的候选、生成计划、成本表、参数搜索及验证记录 |
| [runs/hpc_smoke](runs/hpc_smoke)、[runs/local_smoke](runs/local_smoke) | HPC / 本地 512-step 训练和模型重载记录 |
| [runs/gpu_benchmark](runs/gpu_benchmark) | 同一 A800 节点各训练 4,096 步，CPU 为 19.794 steps/s，CUDA 为 19.475 steps/s |
| [runs/gpu_benchmark_repeat](runs/gpu_benchmark_repeat) | A100 复测中断前的输出 |
| [reports](reports) | 首次验收、正式提交、GPU 测速、最终结果报告 |

单工况 seed 0 的模拟请求耗时分别为 Best 63.416 ms、Final 103.798 ms、全 PIM 基线 63.518 ms。详见 [正式训练结果](reports/2026-10-28_SB3_PPO_正式训练结果.md)。

```bash
.venv/bin/python -m dops_sb3.verify_run runs/ppo_seed0
.venv/bin/tensorboard --logdir runs/ppo_seed0
```

历史 BC / Critic / 自写 PPO 的源码与工件位于 [archive/bc-ppo](https://github.com/YIAI-02/DOPS-Serve/tree/archive/bc-ppo)。

## Bifocal 评分参数搜索

`dops_sb3.bifocal_search` 使用与 PPO 相同的硬件、fast 成本、KV ledger 和连续计时；Bifocal 保留逐节点放置及自由拓扑序。原评分配置为 `configs/bifocal.json`，修改后的 far focus 配置为 `configs/bifocal_far.json`。两者均使用固定复用窗口，不读取真实剩余输出长度。

| 配置 | 三 seed 完整请求耗时 / ms |
| --- | ---: |
| 原 Bifocal 调参最优 | 64.615654 |
| 新 far focus | 63.517612 |
| 全 PIM 固定基线 | 63.517819 |

新 far focus 直接继承原 EFT、短链前瞻、ready 选择和一致性机制，以未来 decode 的设备成本差替换旧权重复用收益与摊销，自行生成全 PIM 主算子放置。同一工况的 PPO Best 为 63.415978 ms。实现与完整结果见 [Bifocal 报告](reports/2026-11-12_DOPS_list_scheduler/Bifocal_far修改与Qwen1.8B结果.md)；原评分的 211 组参数搜索见 [搜索记录](reports/2026-11-12_DOPS_list_scheduler/Bifocal评分开启与参数搜索结果.md)。

```bash
PYTHONHASHSEED=0 .venv/bin/python -m dops_sb3.bifocal_search --check --out runs/new_bifocal_check
PYTHONHASHSEED=0 .venv/bin/python -m dops_sb3.bifocal_search --out runs/new_bifocal_search --workers 4 --coarse 96 --refine 48 --top 5
PYTHONHASHSEED=0 .venv/bin/python -m dops_sb3.bifocal_search --params configs/bifocal.json --seed 0 --out runs/new_bifocal_legacy
PYTHONHASHSEED=0 .venv/bin/python -m dops_sb3.bifocal_search --params configs/bifocal_far.json --seed 0 --out runs/new_bifocal_far
```

输出包含候选、逐次结果、多 seed 汇总和节点计划；单次复现与最佳计划都会独立回放核对。`far_mode` 支持 `legacy`、`prefill`、`both`。指定候选集可使用 `--candidates path/to/candidates.json --refine 0`。输出目录必须不存在；原生 DOPS CLI 不会自动加载本入口的配置。结果仅代表当前 workload 下已搜索集合中的最优值。
