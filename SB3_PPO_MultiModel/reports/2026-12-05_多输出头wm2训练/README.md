# 三模型专属输出头：实现与 wm2 启动记录

## 分支与实验合同

- 分支：`codex/multihead-pd`；独立工作树：`DOPS-Serve-multihead`。源码基线提交 `95f0f09`，多头实现提交 `39f053e`。原工作树的未提交修改和已有训练目录保留。
- 源码：`SB3_PPO_MultiModel/`；固定模型顺序 `1.8b / 7b / 14b`。
- Actor、Critic 各自共享两层64单元 Tanh 主体，仅末端 Linear 按模型分为3套；没有模型结构 log1p 输入或模型 one-hot。末尾模型ID只用于选头，不进入主体。
- A/B/C/D 主体输入18/26/9/18维，含路由ID的 observation 为19/27/10/19维；参数量11,337/12,361/11,550/12,702。
- A/C 时间线与全部奖励使用当前工况的 PD 总耗时归一化；all-NPU speedup 保留原口径。
- A/B/C/D × seed 0/1/2，共12份，每份1,002,240环境步；64环境×36步、435次PPO更新、每次10 epochs。lr=3e-4、entropy=.2、batch64、gamma=1、GAE=.95。
- A/B算子奖励、C/D段奖励；432个训练工况，Initial、15次周期评估和Final。保存所有seed、动作、checkpoint及曲线；不筛seed、不设性能门槛、不做到达负载泛化。
- 结果来自 CPU 解析模拟，不是真实 LLM 生成或硬件测量。

## 本地验证

- `tests/test_model_heads.py`：10 passed，覆盖路由、维度、梯度归属、PD时间线、speedup口径、独立策略重载。
- `tests/test_multimodel_training.py tests/test_model_head_resume.py`：14 passed、4 skipped；skip项是本实验不支持的多头+all-NPU组合。
- 2环境的B/C恢复测试中，恢复后所有策略参数与不中断训练逐元素完全相同，Final回放相同；A/B/C/D并行评估和原生重载通过。
- 训练和提交脚本通过 `bash -n`；代码通过 `git diff --check`。

## 计算节点验证

- 预检17768036在 `l11c60n2` 完成，状态 `COMPLETED / 0:0`，总用时10分30秒。
- 策略和并行训练：22 passed、4 skipped，299.58秒；见 `hpc_preflight/policy_training.xml`。
- B/C × 2/64环境恢复：4 passed，323.70秒；见 `hpc_preflight/resume_2_64.xml`。恢复后的全部策略参数逐元素一致，Final回放一致。
- 总计26 passed、4 skipped。测试确认实现、重载和恢复正确，不据此判断训练效果。

## 固定基线与同步

复用 `/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_OneHot/runs/qwen_three_models_onehot_pd_20261204_64cpu/baselines.json` 的432项固定策略回放值。它们独立于学习策略的输入或输出头。

源基线与本轮的 workload、environment、refresh上限、三模型shape完全一致；40个backend文件、4个timing文件已逐字节比较一致，execution.py差别仅为独立输出目录保护后缀。证据见 `baseline_reuse.json`。

新远端目录：`/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_MultiHead`。
新结果目录：`runs/qwen_three_models_multihead_pd_20261205_64cpu`。
源码只经wm2-data上传，并在提交前下载回本地逐文件比较内容。北京时间2026-12-05 07:11核对120个源码文件和固定基线，内容全部相同，无多余源码文件，见 `sync_verification.json`。虚拟环境复用已有 `.hpc-venv`。

## wm2 作业与连接

计算节点预检作业：`17768036`。前一轮三模型预检17763739在4 CPU上用时10分01秒；本次预检由2小时时限缩短为30分钟，并申请16 CPU/64 GiB，以争取短作业回填（集群资源调整后显示17 CPU）。预检仍测试2/64环境，与正式训练64 CPU的设置分开。

正式训练数组：`17768038_[0-11%12]`，每份64 CPU、5天时限；索引依次为A0/A1/A2/B0/B1/B2/C0/C1/C2/D0/D1/D2。依赖 `afterok:17768036`，预检失败不会启动训练。

汇总作业：`17768039`，1 CPU，依赖 `afterok:17768038_*`。2026-12-05 07:15提交成功。预检成功后，12份训练已解除依赖、进入Priority排队；记录时尚未开始正式采样。实际启动状态见 `scheduler_status.txt`，提交记录见 `submission_hpc.csv`。

现有login/data的SSH ControlMaster已验证有效：`ControlPersist=yes`、`ServerAliveInterval=30`、`ServerAliveCountMax=3`。按用户要求保持连接；Slurm训练不依赖SSH会话存续。

复用的控制socket为 `/private/tmp/dopsrt-onehot-wm2-login.sock` 和 `/private/tmp/dopsrt-onehot-wm2-data.sock`；本轮结束时保留。登录后可用 `squeue -j 17768038,17768039` 查看训练和汇总，用 `sacct -X -j 17768036,17768038,17768039 --format=JobID,State,ExitCode,Elapsed` 查看完成状态。训练日志在新结果目录的 `logs/train_17768038_<0-11>.out`。

训练作业时限5天，提前6小时在完整PPO更新边界保存并自动重排。保存模型、优化器、随机数、采样器和未完成episode；HPC预检额外验证64环境B/C恢复。汇总作业依赖全部12份训练成功后执行。

## 结果路径

每份：`A|B|C|D/seed0|seed1|seed2/`，包含 `experiment.json`、`ppo_config.json`、`normalization.json`、`model_shapes.json`、`summary.json`、`verification.json`、`eval/workloads.json`、`checkpoints/`、`figures/`、`progress.csv`、`train.monitor.csv`。

全部完成后：`comparison/README.md`、`by_model.csv`、`per_workload.csv`、`operator_pim_fraction.csv`、`training_budget.csv`、`summary.json`。逐模型和逐工况均保留每个seed，不进行跨seed胜者选择。
