## 2026-12-23 · Qwen3-4B 在 310P3 和四颗 ATLAS 上的 Bifocal 分配

在 `SB3_PPO_MultiModel/` 里执行以下命令。输出目录须为新目录，原来的 `configs/environment.json` 和 PPO 入口保持不变。

```bash
PYTHONHASHSEED=0 python -m dops_sb3.bifocal_search \
  --params configs/bifocal_reference.json --environment configs/atlas16_tp4.json \
  --project-shared --out artifacts/qwen3_4b_bs4_p128_d16
```

[独立环境](configs/atlas16_tp4.json) 默认 BS4，每请求 128 个输入 token，随后 16 次单 token Decode。可用 `--batch`、`--prompt-length`、`--decode-length`、`--refresh-interval` 覆盖。原版评分使用声明的 Decode 长度，默认每 4 步重排。权重从 Host 按需加载，同批各步保留缓存。

| 设备 | FP16 峰值 | 本地带宽 | 单设备容量 |
|---|---:|---:|---:|
| Ascend 310P3 × 1 | 70 TFLOP/s | 204 GB/s | 44,278 MiB |
| ATLAS 16ch × 4 | 15.36 TFLOP/s | 1,024 GB/s | 8 GiB |

- 新硬件配置显式指定十进制 GB/s 和物理容量全额可用。Switch 按源 TX 和目标 RX 计争用，全双工，每次传输用时为 2 μs 加字节数除以 64,000 的微秒数。每颗 PIM 有独立时钟、缓存和端口。
- [Qwen3-4B](backend/configs/qwen_4b_shape.json) 的头维为 128。每层四分片，各有 8 个 Q 头、2 个 KV 头和 2,432 个 FFN 中间通道。Bifocal 可逐层逐分片选择 NPU 或对应 PIM，同一分片的 QK、Softmax 和 SV 同设备。O、W2 由实际参与设备做 Ring AllReduce。共享输入可在同一目标复用。
- 使用 DOPS fast/fast 峰值解析计时，不套用 910B 和 AIM 利用率曲线，不计额外内核启动开销。保留 DOPS 的权重加载重叠设置以及按头固定在 PIM 的 KV 策略，每请求按 16 token 向上取整预留，按有效长度读取。此处未实现混批、双端 KV 增量同步或 ATLAS 周期仿真。
- 计算图覆盖 36 层、每次前向 2,088 个节点、7,266,631,680 字节矩阵权重，不含词嵌入、LM Head、采样或搜索墙钟。所有结果仅为这一固定批次的模拟值。

### 原生分片结果

`result.json` 保存完整调度顺序、设备、逐步时延、分类通信字节和峰值内存。独立回放逐步核对时延。`placement.csv` 每行是一组层号与分片号，均从 0 开始。下表为每类主算子放到 PIM 的分片数，每列分母为 36 × 4 = 144，其余分片在 NPU。

| step | Q | K | V | QK | SV | O | W1 | W3 | W2 | 整段 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 · Prefill | 0 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 130.497 |
| 1–4 | 71 | 36 | 71 | 144 | 144 | 36 | 72 | 36 | 36 | 111.882 |
| 5–8 | 71 | 71 | 73 | 144 | 144 | 108 | 108 | 72 | 72 | 76.695 |
| 9–12 | 106 | 106 | 108 | 144 | 144 | 109 | 144 | 72 | 108 | 54.535 |
| 13–16 | 108 | 107 | 142 | 144 | 144 | 143 | 144 | 108 | 108 | 36.439 |

seed 0 下，Prefill 为 130.497 ms，16 次 Decode 共 279.551 ms，合计 410.048 ms。

可选的 `--project-shared` 另存 `shared.json`。按上表列顺序，每类算子多数表决，平票延续上一段，初值为 NPU。0 表示 NPU，1 表示四颗 PIM 共同执行。五段依次为 `000000000`、`000110000`、`001111100`、`111111101`、`111111111`。这组派生动作按 DOPS SharedPlacement 的固定拓扑序及辅助算子规则重新冷启动回放，合计 510.318 ms。它会改变分片归属和执行顺序，差值不能单独归因于共享动作约束。

```bash
PYTHONHASHSEED=0 python -m pytest -q tests/test_atlas16.py tests/test_bifocal_far.py
```

## 2026-12-06：恢复备份原版 Bifocal

正式 `run_trial` 与参考入口已恢复 `backup/bifocal-far-focus-2026-12-03` 验证过的原版评分和调度器。默认参数为 h=2、gamma=0.5、lambda=0.25、eta=0.1、amort_alpha=1、plan_hint_max=3。网格按声明 decode 长度评分；arrival 评分预算为 4096，KV 按实际批次长度预留，刷新间隔沿用实际 decode 长度。保留旧评估的已知长度假设。

本次不修改 RL 观测、网络、奖励或训练工件。被替换的源码、配置、测试和中文注释完整保存在 `preserved/bifocal_before_original_restore_20261206/`。以下带日期的新版 far 说明为历史记录；当前正式算法以本节为准。

# 三模型 PPO（Qwen 1.8B、7B、14B）

联合训练使用分模型独立头。先在 `SB3_PPO_MultiModel/` 下运行一次 CPU 短测，检查三个模型的输出头和模型重载。

```bash
out="runs/smoke_heads_$(date +%Y%m%d_%H%M%S)"
python -m dops_sb3.train --smoke --variant A --seed 0 --n-envs 1 \
  --workloads configs/multimodel_smoke.json --model-heads --reward-baseline pd --out "$out" &&
  python -m dops_sb3.verify_run "$out"
```

正式联合训练使用 `configs/multimodel432.json`，保留 `--model-heads --reward-baseline pd` 并移除 `--smoke`。下方按实验日期保留原始参数和提交记录。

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

wm2 工作目录为 `/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_MultiHead`。依赖复用 `.hpc-venv`，实验输出为 `runs/qwen_three_models_multihead_pd_20261205_64cpu`。代码经 data 节点同步并逐文件比较后，在 login 提交计算节点预检：

```bash
sbatch -A hpc2006191081 -q high -p C064M0256G -N1 -n1 -c16 --mem=64G -t00:30:00 \
  -J modelhead-check -o runs/qwen_three_models_multihead_pd_20261205_64cpu/logs/preflight_%j.out \
  slurm/multihead_hpc.sh preflight runs/qwen_three_models_multihead_pd_20261205_64cpu
# 同口径432项基线已就位后提交；训练通过 afterok 等待计算节点预检成功：
bash slurm/submit_multihead_hpc.sh runs/qwen_three_models_multihead_pd_20261205_64cpu <预检作业号>
```

预检在较小CPU资源块上完成2/64环境的正确性与恢复测试；正式训练每项64 CPU。提交脚本创建0–11数组，索引按 `A0,A1,A2,B0,…,D2` 排列，依赖预检成功后才启动。单次时限5天，提前6小时在完整 PPO 更新边界保存状态并自动重排；汇总作业等待全部12项成功结束。SSH断开不影响 Slurm 作业。

当前执行与验收记录见 `reports/2026-12-05_多输出头wm2训练/README.md`。以下历史章节保留各自当时的输入、奖励与实验范围。

本次修改、旧版保留和验证记录见[实现与验收](reports/2026-11-23_三模型实现与验收/README.md)。

正式训练已按博雅A/B、wm2 C/D分工提交；作业号和启动状态见[双集群训练记录](reports/2026-11-23_三模型双集群训练/README.md)。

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

## 2026-11-29：PD 奖励归一化对照

新训练使用 `--reward-baseline pd`，逐步奖励为 `−Δtime/T_PD`，A/B 的算子奖励也用相同 PD 分母，完整 episode 奖励为 `−T/T_PD`。PD 是当前模型、当前工况、相同硬件下的冷启动 Prefill-NPU / Decode-PIM 完整耗时，复用已验收的432项固定基线。

本轮只从头重训 A/B，各 seed 0、1、2，每份仍为1,002,240环境步。网络、输入、动作、采样、学习率、entropy=.2 和评估频率保持原设置。A/C 的时间线输入仍除以全NPU耗时；奖励缩放独立保存。`normalization.json` 的 `C_by_workload_s` 是输入尺度，`reward_C_by_workload_s` 是奖励尺度；`speedup` 继续表示全NPU相对加速比。周期 Best 和 Final 的选 seed 指标随 reward 改为逐工况 `T/T_PD` 等权均值，报告同时保留三个模型各自的结果。

默认 `--reward-baseline all_npu` 保持旧行为。旧 A/B 工件和仍在训练的 C/D 不变；续训、checkpoint恢复和时限重排禁止切换奖励目标。新旧奖励不能混在同一次 A–D 选模中。若最终采用PD目标进行四组消融，C/D也需另行从头重训。

新实验使用独立博雅源码目录 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_PD_MultiModel` 和 `runs/qwen_three_models_pd_20261129_64cpu/`，原目录不覆盖。Slurm入口第三个参数为奖励分母，例如 `bash slurm/multimodel_boya.sh train <新实验目录> pd`；不传时仍为all-NPU。验证和提交记录见[PD重训记录](reports/2026-11-29_PD归一化重训/README.md)。

## 保留的单模型版本

- 当前完整单模型工作目录：`../SB3_PPO/`，包括已有 `runs/` 和 `reports/`。
- 修改前源码快照：`preserved/SB3_PPO_single_model_source_20261123.tar.gz`，涵盖 dops_sb3、backend、configs、tests、slurm、requirements 和 README。
- 旧训练结果清单：`preserved/single_model_results_inventory.json`，记录 48,828 个文件的路径、大小和修改时间。源码按实际文件内容保存，包含尚未提交的改动。
- 原 README 另存为 `README.single_model_20261123.md`，只用于历史查阅。
- 新训练、基线、Bifocal 和绘图入口拒绝把输出写进旧单模型目录；新训练输出目录必须不存在，只有本轮自身的断点恢复可复用目录。

## 实验设置

| 项目 | 设置 |
| --- | --- |
| LLM | 本地 Qwen 1.8B、7B、14B shape；每个 episode 只处理一种模型 |
| 硬件 | 固定 1 NPU + 2 PIM、FP16、TP_QKV=TP_FFN=2 |
| 负载 | 输入和输出长度各取 64、256、512、1024、2048、4096；batch 取 1、4、8、16 |
| 数量 | 每模型 144 个，共 432 个；共同满足输入长度＋输出长度≤8192 |
| 采样 | 每次 reset 在 432 项中均匀抽取；每模型 144 项，因此模型等权 |
| 冷启动 | 每个批次重新建立对应模型的 KV、权重缓存与设备/链路时钟 |
| 奖励 | `−Δtime / 当前模型当前工况的冷启动全 NPU 耗时` |
| 决策 | 九类主算子跨全部层共享；段内复用放置，逐真实 token 推进模拟器 |
| 刷新 | `min(256, ceil(decode_len/16))`；共同网格每批共17段 |
| 训练 | A/B/C/D 各 seed 0、1、2，从头初始化，共12份共享策略 |
| 每份预算 | 1,002,240 环境步＝435 rollouts；三个 LLM 共同使用 |
| 总预算 | 12,026,880 环境步，不包含 Bifocal 和基线评估 |
| PPO | 64环境×36步；mini-batch64、10 epochs、lr=3e−4、γ=1、GAE λ=.95、entropy=.2；Actor/Critic 各64×64 |
| 周期评估 | 每66,816环境步一次，共15次；Final在最后一次更新后另外评估 |

四组都追加五维模型输入，顺序为层数、hidden、FFN、Q heads、KV heads，统一取 `log1p`。模型配置随训练工件保存为 `model_shapes.json`。

| 组别 | 新输入维度 | 动作 | 每批环境步 |
| --- | ---: | --- | ---: |
| A | 23 | Discrete(2)，逐类算子 | 153 |
| B | 31 | Discrete(2)，逐类算子 | 153 |
| C | 14 | MultiBinary(9)，整段放置 | 17 |
| D | 23 | MultiBinary(9)，整段放置 | 17 |

B/D 保留各类权重在 NPU/PIM 的驻留比例。相同环境步数下 C/D 经历的完整推理批次数约为 A/B 的九倍；报告同时列出实际批次数和请求数。保留这一预算差异，不将其表述为等请求量对照。

配置入口为 `configs/multimodel432.json`，小预算集成测试使用 `configs/multimodel_smoke.json`。主实验不要求单模型专用 RL，不设性能通过阈值。三个 LLM 均参与训练，本轮不据此声称未见模型泛化。

## Bifocal 与 PD

`configs/bifocal_multimodel64.json` 固定64候选，原16组完整保留，新增48组。新增组使用 `both` 模式，扩展 h、gamma、lambda 和 prefill/decode 远期评分窗口。固定 eta=amort_alpha=0、plan_hint_max=3；gamma=0时不重复搜索不同h。扩展范围和生成种子20261123记录在 `configs/bifocal_search_space.json`。

每个候选评估全部432项，共27,648项；逐工况除以对应全NPU耗时后等权平均，选出一套跨模型共用参数。远期评分窗口不改变执行刷新间隔，也不读取真实剩余输出长度。候选结果逐项原子落盘，重跑相同搜索时跳过已经完成的项目；参数、模型、基线、工况或分片数改变时禁止复用旧搜索目录。

选中参数在432项上重新生成计划，并独立逐token回放。最终比较A/B/C/D各seed、共用参数Bifocal和PD的耗时；主指标不包含策略或调度器的CPU决策开销。Bifocal实际搜索墙钟另存。

## 本地验证

可以使用原目录已有依赖环境，但从本目录启动，Python 导入本目录的 `dops_sb3`：

```bash
../SB3_PPO/.venv/bin/python -m pytest tests/test_multimodel.py tests/test_multimodel_report.py tests/test_multimodel_training.py -q
PYTHONHASHSEED=0 ../SB3_PPO/.venv/bin/python -m dops_sb3.preflight_multimodel runs/new_preflight
PYTHONHASHSEED=0 ../SB3_PPO/.venv/bin/python -m dops_sb3.train --smoke --variant C --workloads configs/multimodel_smoke.json --out runs/new_smoke_C
../SB3_PPO/.venv/bin/python -m dops_sb3.verify_run runs/new_smoke_C
```

容量短测预留最大工况的完整KV，并执行prefill与首个decode token；它不代表完整4096-token回放或正式训练已经完成。所有短测结果单独存放，不能混入正式比较。

## 双集群独立目录

新代码只同步到 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_MultiModel`。保留旧 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO`；可以复用旧 `.boya-venv` 依赖环境，不修改该环境。

博雅在 headnode01 完成传输、逐文件内容核对和 Slurm 提交；继续排除 node003。北大 wm2 的新目录为 `/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_MultiModel`，经 data 节点上传与核对、login 节点提交，复用旧目录的 `.hpc-venv`。所有测试与计算都在 Slurm 计算节点运行。

每份作业申请64 CPU；训练仍为64环境×36步，每份策略的预算不变。当前分工如下：

| 集群 | 工作 | 并发上限 |
| --- | --- | ---: |
| 博雅 | A/B，各三个 seed，数组索引0–5 | 2份训练 |
| wm2 | C/D，各三个 seed，数组索引6–11 | 6份训练 |
| wm2 | Bifocal四个分片，与训练并行 | 4个分片 |

实际并发由排队和配额决定。博雅固定基线完成后，将同一个 `baselines.json` 经 wm2 data 节点复制并逐字节核对；两个集群不分别生成不同归一化基线。

博雅已通过预检后，提交A/B时给出正在运行的基线作业号：

```bash
module load slurm
cd /ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_MultiModel
bash slurm/submit_multimodel_boya.sh runs/qwen_three_models_20261123_64cpu 184563
```

wm2 先提交 `slurm/multimodel_hpc.sh preflight <实验目录>`。预检完成且共同基线复制完成后，在 login 节点运行 `bash slurm/submit_multimodel_hpc.sh <实验目录> <wm2预检作业号>`。入口从sacct确认预检成功，再启动C/D及Bifocal；选参回放依赖Bifocal完成。已完成预检无需仍保留在Slurm控制器的实时作业表中。

PPO临近时限时保留优化器、随机状态和未完成批次后重排。Bifocal若因时限退出，可用相同参数重跑对应分片，复用已完成项目。最终报告需待博雅A/B与wm2的C/D及Bifocal工件汇合后单独提交，不设置跨集群Slurm依赖。

可以只提交 `slurm/multimodel_boya.sh preflight <新目录>` 做计算节点验收。写代码和短测不等于已提交正式十二份策略训练。

## 工件

每个实验根目录包含：

- `A/seed0` 等十二个目录：Initial/Best/Final、checkpoint、原生日志、逐模型和逐工况评估、完整配置。
- `baselines.json`：各模型各工况的全NPU、全PIM、PD基线。
- `bifocal/`：搜索结果、完整候选排名、共用参数、选中计划和回放结果。
- `comparison/per_workload.csv`：每模型、工况、方法及seed的毫秒耗时、全NPU归一化值、相对PD/Bifocal比值。
- `comparison/by_model.csv`：逐模型及总体均值、seed标准差；`training_budget.csv`：实际训练量。
- `comparison/selected_model/`：按共同训练工况Final均值选出的共享策略、模型结构与归一化配置。

最终汇总入口：`python -m dops_sb3.multimodel_report <实验根目录>`。必须等十二份正式模型和Bifocal选参回放都完成后运行。

## 训练结束后的到达负载泛化

最终测试同时保留一组**训练范围内对照**：原432个训练工况全部纳入，每个LLM 144项，
与下面174个新到达场景分开统计。对照沿用已经冻结的各策略seed，复用同一seed训练前Initial和
训练后Final的确定性评估与实际分配动作；比较Initial、PD、Bifocal、全NPU、全PIM，
并保留其他seed的逐工况结果、算子PIM比例及动作变化，帮助区分训练内改善与新负载泛化。
这些工况也用于选模，不能算独立留出测试；动作变化本身也不证明分配最优。

`prepare`在冻结后自动生成`training_control/README.md`、`per_workload.csv`、`by_model.csv`、
`operator_placement.csv`、`placements.json`和`summary.json`，最终报告链接到这组对照。
它复用已有评估记录，不重新回放或训练；不与到达排队、TTFT、TPOT指标混为一项总分。
已完成的A/B到达实验可在计算节点单独补充，原指标、曲线、模型及请求保持不变：

```bash
python -m dops_sb3.training_control runs/qwen_three_models_20261123_64cpu_arrival_generalization_AB
```

对照目录已存在时拒绝覆盖。新提交的到达测试继续排除`node003`和目录读取异常的`hgx002`。

按照研究目录调研 PDF 第15页的前三项，新增 **Azure 真实轨迹、Poisson 到达、Gamma 突发到达**，同时保留 BurstGPT。第三项先实现 Gamma；本次不加入 MMPP。入口为 `dops_sb3/arrival_generalization.py`，参数固定在 `configs/arrival_generalization.json`。

| 负载 | 长度与到达时间 | 每个 LLM 的场景数 |
| --- | --- | ---: |
| Azure 2024 Code | 原始长度配对；原速一次，按参考负载缩放七次 | 8 |
| Poisson | Azure 同一组长度配对；指数到达间隔，七个 λ | 7 |
| Gamma | Azure 同一组长度配对；七个 λ × 五个 CV | 35 |
| BurstGPT | 独立新片段；原速一次，按参考负载缩放七次 | 8 |

三种 LLM 合计 **174 场景**，每场景比较 A/B/C/D、Bifocal、PD、全 NPU、全 PIM，共 **1,392 行方法结果**。同一方法的策略权重跨三个 LLM 共用；每次只回放一个 LLM。

- 每个真实源按时间顺序分9层，第一层抽128条独立校准请求，另8层各抽128条测试请求；固定随机种子20261124。每源1,024条测试请求，没有把缩放后的重复回放计作新请求。BurstGPT 排除旧测试用过的行。
- 保留输入/输出长度配对和原时间差；剔除非正长度、任一长度超过4096或总上下文超过8192的记录，不截断长度。保存原行号、时间戳、筛选计数。Azure 保留微秒；BurstGPT 的整数秒精度不能通过缩放恢复。
- 每个源、每个 LLM 独立计算 `C_ref = 1 / 校准请求的平均冷启动 PD(batch=1)服务时间`。它是负载归一化参考，不是测得的最大可持续 QPS。λ 取 `[0.25,0.5,0.7,0.8,0.9,1,1.1] × C_ref`，所有方法使用同一 λ。
- Gamma 的 CV 为 `[0.5,1,2,4,8]`，`shape=1/CV²`、`scale=CV²/λ`；CV=1 与 Poisson 使用同一序列。实际样本均值和 CV 一并报告，不把目标参数当成实测值。
- 真实轨迹按 `t'=(t−t0)/s` 缩放，各片段使用同一倍率；报告原速/新速的平均与峰值 RPS、到达间隔和长度 P50/P95/P99。每段从空队列开始，片段之间不连续。

采用开环到达：预先生成全部请求，服务拥塞不会推迟后续到达。固定1秒半开时间窗、窗末就绪、batch≤16、FIFO串行服务；同一场景的所有方法共享请求与批次。每批冷启动、按最大输入和输出长度补齐，短请求按 token 前缀曲线完成。策略只做算子放置，不感知队列；结果属于模拟服务，不能表述成真机连续组批系统的验证。

输出 TTFT、E2E、TPOT、组批等待、设备排队及其分位数、含空闲和排空时间的吞吐、相对 PD 的总服务耗时降幅。单 token 请求不计入 TPOT 分位数。默认 `slo=null`，不另设性能通过阈值；需要 SLO goodput 时在冻结前填 `{"ttft_s": ..., "tpot_s": ...}`。1,024条请求中的 P99 尾部样本有限，应结合8个片段结果解读。

### 节点故障后的 checkpoint 恢复

正常时限续训仍使用 `resume_next` 中的完整模型、采样器及 RNG 状态。若节点故障前没有完整快照，
可用 `dops_sb3.train --recover-checkpoint <旧目录/checkpoints/ppo_N_steps.zip> --out <新目录>`
恢复权重和优化器；原目录保留，采样器重新初始化，不能表述为逐步一致的恢复。
当前恢复入口适用于各环境 episode 等长的同步工况，本轮 C/D 均为17步。
周期 checkpoint 在 PPO 更新前保存，因此按已完成的 `n_updates / n_epochs` 回退累计步数，
丢弃尚未更新的 rollout，裁齐新目录中的日志及评估历史，再训练到原定累计预算。
`recovery.json` 与 `continuation.json` 记录恢复来源、实际起点及采样重置。

wm2 使用 `slurm/multimodel_hpc.sh recover <实验根目录> <新输出目录> <旧checkpoint>`；
先在同一计算作业内运行恢复回归，再训练及原生重载验收。单份恢复仍使用相应数组索引和64 CPU。
提交后在 `submission_hpc.csv` 追加 `train_C_seed0,<新数组号_6>`、`path_C_seed0,<相对新目录>`，
并在本地 `launch.json` 的 `wm2.training_replacements["C/seed0"]` 写相同 `job_id`、`path`。
完成检查核对两份记录并等待替代作业验收；传输时将新目录映射到博雅的标准 `C/seed0`，
连同恢复说明一起收集，不改写 wm2 原失败目录，也不跳过该 seed。

### 完成检查与集群流程

1. 本地协调器读取两边实际提交记录和 Slurm accounting。只有 A/B/C/D 全部12份训练（含脚本末尾的原生重载验证）与 Bifocal 选参回放均为 `COMPLETED/0:0`，才允许继续。
2. 经 wm2 **data** 读取 C/D 和 Bifocal 工件，在博雅新目录安装并逐文件读回比较；不覆盖内容不同的既有工件。保留首次 `training_completion.json`。
3. 博雅计算节点再次核对12份训练预算、模型结构、硬件、432工况与回放标记。按训练网格 Final 均值为 A/B/C/D 各选一个 seed，固定 Bifocal 已选参数；冻结完成后才读取测试样本，测试结果不参与选模或调参。
4. Slurm 顺序执行 `prepare → calibrate → build → all_npu → profile数组 → report`。每个重型任务64 CPU，profile最多两份并行；继续排除node003。全NPU先生成每个新形状的精确归一化耗时，随后加载冻结策略。Bifocal 对新形状生成计划并独立逐token回放。

本地只读检查：

```bash
../SB3_PPO/.venv/bin/python slurm/post_training_generalization.py qwen_three_models_20261123_64cpu \
  --login-socket /private/tmp/dopsrt-wm2-login-20261124-1405.sock
```

完成后，在同一命令添加 `--launch --data-socket <本次已认证的wm2-data控制socket>`。未完成时仍只检查；需要验证码时先请用户完成新认证，不能复用旧验证码。既有3小时巡检在完成检查通过后执行此入口。六个提交阶段记录在 `arrival_generalization_jobs.csv`，重复调用不会重复提交；全部阶段已提交后只查询博雅新作业，无需继续连接wm2。

新输出固定为博雅 `runs/qwen_three_models_20261123_64cpu_arrival_generalization/`，与训练、旧单模型和旧 BurstGPT 结果隔离。`profiles/<method>/` 逐形状原子保存曲线，明确失败后可针对失败阶段复用已完成曲线；不会自动重新训练。测试结果在 `report/metrics.csv`、`report/window_metrics.csv` 和 `results/<case>/<method>/`；请求清单、冻结模型、校准参考和Bifocal计划都保留。

用户已于2026-11-27授权先测试完成的A/B。协调器增加 `--variants AB`，只要求A/B六份训练及Bifocal选参回放完成；选seed规则、三个LLM、到达分布和基线均沿用上述合同。此模式不收集C/D模型，不生成需要全部策略的训练汇总。

```bash
../SB3_PPO/.venv/bin/python slurm/post_training_generalization.py qwen_three_models_20261123_64cpu \
  --variants AB --launch \
  --login-socket /private/tmp/dopsrt-wm2-login-20261125-resume.sock \
  --data-socket /private/tmp/dopsrt-wm2-data-20261127-recovery.sock
```

A/B完成证据和作业记录分别为训练目录中的 `training_completion_AB.json`、`arrival_generalization_AB_jobs.csv`，输出为 `runs/qwen_three_models_20261123_64cpu_arrival_generalization_AB/`。本轮比较all-NPU、all-PIM、PD、Bifocal、A、B六种方法；profile数组为0–4、最多两份并行。默认不带 `--variants AB` 的全量流程仍等待12份训练，使用原独立路径；以后沿用相同种子和配置生成的请求可配对比较，不按A/B测试结果重新选模或改参。

数据由 `slurm/download_arrival_data.sh` 在 headnode01 下载官方 [Azure 2024 Code 发布文件](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024)，大小691,989,454字节；[字段与许可证说明](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)。CC-BY，引用 Stojkovic et al., *DynamoLLM*, HPCA 2025。BurstGPT 复制原始 CSV 到新的 `data/`，不修改原数据。代码和结果不写入旧 `SB3_PPO`。
