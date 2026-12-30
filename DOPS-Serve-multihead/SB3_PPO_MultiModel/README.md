## 2026-12-06：恢复备份原版 Bifocal

正式 `run_trial` 与参考入口已恢复 `backup/bifocal-far-focus-2026-12-03` 验证过的原版评分和调度器。默认参数为 h=2、gamma=0.5、lambda=0.25、eta=0.1、amort_alpha=1、plan_hint_max=3。网格按声明 decode 长度评分；arrival 评分预算为 4096，KV 按实际批次长度预留，刷新间隔沿用实际 decode 长度。保留旧评估的已知长度假设。

本次不修改 RL 观测、网络、奖励或训练工件。被替换的源码、配置、测试和中文注释完整保存在 `preserved/bifocal_before_original_restore_20261206/`。以下带日期的新版 far 说明为历史记录；当前正式算法以本节为准。

# 三模型共享 PPO：Qwen 1.8B / 7B / 14B

## 2026-12-04：Qwen 1.8B 参数与回填消融

本轮按用户确认在 wm2 执行：144 个单模型工况，PD 归一化，entropy 0/0.2 × 环境数 1/64，
A/B 各比较 online/历史回填与 operator/逐算子回填，加 C/D，共 24 配置 × 3 seed = 72 份。
每份从头训练 1,002,240 步（435 次更新），总 rollout 固定 2304；原有训练目录保留。

`configs/qwen18b144_factorial.json` 固定工况与预算；`dops_sb3.qwen18b_factorial prepare <新结果目录>`
生成 `matrix.csv`。索引 0–35 为单环境，36–71 为 64 环境；每个索引对应唯一参数、策略和 seed。
`slurm/qwen18b_factorial_hpc.sh` 提供 baselines、preflight、resume-check、benchmark、train、report 六个阶段；
data 节点同步、login 节点提交，Python 与测试只在计算节点运行。train/benchmark 支持退出 75 自动续排，
单环境也走一个 worker 的向量监控路径以保存未完成 episode。短测和两个单环境 C/D 耗时 benchmark
均通过后，提交 72 个独立作业，不使用任务数组或额外并发上限；实际并发由集群资源与配额决定。
训练入口为 `slurm/qwen18b_factorial_hpc.sh train <结果目录> <matrix索引>`；单环境申请 1 CPU，64 环境申请 64 CPU。

回填通过 `--reward-assignment online|operator` 切换，恢复时禁止改模式或奖励分母。
原始 `train/loss` 保留最后 minibatch 口径；汇总按更新编号计算分项加权平均 loss，并保留全部 seed。
性能沿用固定 batch 的 decode 计时：TTFT 为第一轮 decode 完成，TPOT 为剩余 decode 的平均间隔，
同时导出 prefill 完成、E2E 与输出吞吐。两种回填不改变同轨迹总奖励，历史中文注释保留。
本轮 `--final-only` 保留周期 checkpoint，只在训练结束后回放 Final 并原生重载验证。
测速单独使用 128 步和六种输出长度的评估样本，报告实测时间与正式预算的外推值，不计入正式结果。

方案见 [精简实验方案](reports/2026-12-04_Qwen1.8B参数与回填消融方案.md)。

本目录独立于现有 `../SB3_PPO/`。旧目录中的代码、checkpoint、训练日志和报告原地保留；新代码和新结果全部写在 `SB3_PPO_MultiModel/`，不能把本目录同步到旧 HPC 工作目录。

本轮只使用 DOPS fast/fast 解析模拟，不运行真实 LLM 生成，不代表 NPU/PIM 真机性能。模型名称沿用项目 shape 文件。

## 2026-12-05：模型专属输出头实验

本分支的新增入口为 `--model-heads --reward-baseline pd`。仅训练多输出头方法，不安排 one-hot 共享头对照、不做到达负载泛化、不设置性能通过门槛。原有默认策略入口保留，以便已有工件和回归测试继续读取。

- Actor、Critic 各自两层 64 单元、Tanh，彼此不共享参数；各主体跨三个 LLM 共享。
- 仅末端 Linear 分为三套，顺序固定为 `1.8b / 7b / 14b`。A/B 每个动作头输出2个 categorical logits，C/D 输出9个 Bernoulli logits；每个价值头输出1个标量。
- 删除策略输入中的五个模型结构特征；不加入模型 one-hot。完整 observation 末尾保留模型 ID `0/1/2` 随 rollout 保存，但在进入 MLP 前剥离。A/B/C/D 的主体输入为18/26/9/18维，完整 observation 为19/27/10/19维。
- A/C 三个设备时间线和全部奖励都除以当前模型、当前工况的 PD 总耗时。阶段与算子标志、KV、驻留比例、动作前缀和工况编码保持原定义。`speedup` 仍是全 NPU 耗时除以策略耗时。
- `normalization.json` 明确记录 `timeline_baseline=pd` 与 `timeline_C_by_workload_s`；旧 `C_by_workload_s` 保留全 NPU 参考，`reward_C_by_workload_s` 保存 PD 参考。
- 训练、动作评估、价值 bootstrap、并行评估、原生重载都逐样本选头。各头独立随机初始化，按原 PPO minibatch 平均损失更新，不另做每头等权损失。
- A/B/C/D 各 seed 0、1、2，64个环境、每环境36步，每份1,002,240环境步；合计12,026,880步。学习率3e-4、entropy=.2、γ=1、GAE λ=.95、batch64、10 epochs；A/B按算子分配奖励，C/D按段。
- 432个训练工况全部评估，保存 Initial、15次周期记录和 Final；最终不筛 seed。每份保留动作、原生日志、checkpoint、训练曲线，汇总由 `dops_sb3.model_head_report` 输出。

wm2 工作目录为 `$HOME/workspace/DOPSRT_SB3_PPO_MultiHead`。依赖复用 `.hpc-venv`，实验输出为 `runs/qwen_three_models_multihead_pd_20261205_64cpu`。代码经 data 节点同步并逐文件比较后，在 login 提交计算节点预检：

```bash
sbatch -A YOUR_SLURM_ACCOUNT -q high -p C064M0256G -N1 -n1 -c16 --mem=64G -t00:30:00 \
  -J modelhead-check -o runs/qwen_three_models_multihead_pd_20261205_64cpu/logs/preflight_%j.out \
  slurm/multihead_hpc.sh preflight runs/qwen_three_models_multihead_pd_20261205_64cpu
# 同口径432项基线已就位后提交；训练通过 afterok 等待计算节点预检成功：
bash slurm/submit_multihead_hpc.sh runs/qwen_three_models_multihead_pd_20261205_64cpu <预检作业号>
```

预检在较小CPU资源块上完成2/64环境的正确性与恢复测试；正式训练每项64 CPU。提交脚本创建0–11数组，索引按 `A0,A1,A2,B0,…,D2` 排列，依赖预检成功后才启动。单次时限5天，提前6小时在完整 PPO 更新边界保存状态并自动重排；汇总作业等待全部12项成功结束。SSH断开不影响 Slurm 作业。

当前执行与验收记录见 `reports/2026-12-05_多输出头wm2训练/README.md`。以下历史章节保留各自当时的输入、奖励与实验范围。

## 2026-12-02：Bifocal 公开预算 far 修正

decode 的未来访问次数改为 `max(0, reserved_decode_tokens - t - 1)`，`t` 从 0 开始。刷新 stride 只决定何时重新搜索，不再截断迁移收益。当前 token 已由 EFT 计费；预算末尾不添加 stride 下限。

默认 A+B 路径只建一张下一 token 成本表，以访问次数相乘；命中仍按每个候选计划的权重工作集与当前容量判断。decode far 减去同一节点可行设备中的最小值，κ 保持 1。prefill 的次数 1、预测落点 k*、near 和一致性惩罚保持原逻辑。`shadow_replay=false`，迁移限额未启用；显式打开 shadow 时仍会逐次模拟访问。

固定网格的 decode 长度是事先声明的定长预算。`run_trial(..., reserved_decode_tokens=B)` / `--reserved-decode-tokens B` 支持预算内提前停止；调度评分不读取实际 EOS。到达场景经用户确认统一声明 B=4096，Bifocal 的刷新间隔也按 B 计算。PD 与 Bifocal 使用相同的 KV 预留；旧 PD 曲线的预算不同，不能直接复用。新到达输出在 `selection.json` 记录预算，禁止直接续写缺少该字段的历史目录。

先验收 9 个单点与 3 个到达场景，通过后再考虑全量 432+174。代码、回归测试、隔离的 HPC 同步和小规模验收记录见[本次修复记录](reports/2026-12-02_Bifocal_public_budget/README.md)。下方 11 月 30 日记录保留当时的 stride 版本语义。

## 2026-11-30：Bifocal 刷新节拍修复与参考回放

多模型、arrival、BurstGPT 和 preflight 调用侧显式传入 `refresh_interval=refresh_stride(decode_length, cap)`。`run_trial` 与 `prepare_far_focus` 只接收外生 stride；cap 仅校验上限，超限报错，不裁剪或派生 stride。训练网格保持 `min(256, ceil(decode_len/16))`，每工况共 17 次刷新，A/B/C 的评分语义不变。

`configs/bifocal_reference.json` 固定 `h=2, gamma=0.5, lambda=0.25, plan_hint_max=3, eta=0, far_mode=both, kappa=1, shadow_replay=false`。新参考回放不搜索参数，不训练或选择 PPO，每个结果均独立逐 token 验证。`legacy` 映射为 `decode-only`、`prefill` 映射为 `both`；旧 `eta/amort_alpha` 已停用，旧窗口不再决定评分次数。因此新 `both` 与历史 frozen 算法不同，不能覆盖旧结果。

博雅先在新实验目录写入 `bifocal_params.json` 和实验说明，完成源码逐文件内容核对后提交：

```bash
bash slurm/submit_multimodel_boya.sh <实验目录> reference-smoke
# smoke COMPLETED/0:0 且日志、独立回放正常后：
bash slurm/submit_multimodel_boya.sh <实验目录> reference
bash slurm/submit_arrival_generalization_boya.sh <实验目录> <新泛化目录> reference <冻结泛化目录>
```

正式网格为三模型合计 432 工况（每模型 144），4 个分片。泛化复用 `configs/arrival_generalization.json` 对应的冻结请求、校准、PD 曲线和每模型 58 场景，只重算 Bifocal；准备与汇总都在计算节点执行。上述新分支保留 `node003` 排除，泛化还保留 `hgx002` 排除。修复、验证、同步和提交证据见[第二阶段报告](reports/2026-11-30_Bifocal_stride_boya/README.md)。

## 保留的单模型版本

- 当前完整单模型工作目录：`../SB3_PPO/`，包括已有 `runs/` 和 `reports/`。
- 修改前源码快照：`preserved/SB3_PPO_single_model_source_20261123.tar.gz`，涵盖 dops_sb3、backend、configs、tests、slurm、requirements 和 README。
- 旧训练结果清单：`preserved/single_model_results_inventory.json`，记录 48,828 个文件的路径、大小和修改时间。源码按实际文件内容保存，包含尚未提交的改动。
- 原 README 另存为 `README.single_model_20261123.md`，只用于历史查阅。
- 新训练、基线、Bifocal 和绘图入口拒绝把输出写进旧单模型目录；新训练输出目录必须不存在，只有本轮自身的断点恢复可复用目录。

## Bifocal 与 PD

`configs/bifocal_multimodel64.json` 固定64候选，原16组完整保留，新增48组。新增组使用 `both` 模式，扩展 h、gamma、lambda 和 prefill/decode 远期评分窗口。固定 eta=amort_alpha=0、plan_hint_max=3；gamma=0时不重复搜索不同h。扩展范围和生成种子20261123记录在 `configs/bifocal_search_space.json`。

每个候选评估全部432项，共27,648项；逐工况除以对应全NPU耗时后等权平均，选出一套跨模型共用参数。远期评分窗口不改变执行刷新间隔，也不读取真实剩余输出长度。候选结果逐项原子落盘，重跑相同搜索时跳过已经完成的项目；参数、模型、基线、工况或分片数改变时禁止复用旧搜索目录。

选中参数在432项上重新生成计划，并独立逐token回放。比较共用参数 Bifocal 和 PD 的耗时。主指标不包含策略或调度器的CPU决策开销。Bifocal实际搜索墙钟另存。
