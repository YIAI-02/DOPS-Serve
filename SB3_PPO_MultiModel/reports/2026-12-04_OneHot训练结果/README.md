# One-hot / PD：wm2 HPC 训练记录

日期：2026-12-04。分支：`codex/onehot`。用户已确认 ABCD × seed 0/1/2，共 12 份；最终提交目标为北大 wm2 HPC。

## 实验设置

- 固定三维模型 ID：1.8b、7b、14b；四组观测维度为 21/29/12/21，actor/critic 保持各两层 64 单元。
- A/C 时间线与四组奖励统一按当前模型、当前工况冷启动 PD 时间归一化；全 NPU speedup 口径保持不变。
- 432 个训练工况，每模型 144 项；每份 1,002,240 环境步，总计 12,026,880。heldout 为空，不提交泛化、到达场景或 Bifocal 任务。
- Final 为主，报告三个 seed、均值及样本标准差；Best 辅助。保留 policy/value/total loss、explained variance、entropy、KL、clip fraction 和学习率。

## 源码与连接

- 本地：`DOPS-Serve-onehot/SB3_PPO_MultiModel/`，原工作区及既有实验不覆盖。
- wm2：`/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_OneHot`。
- 运行目录：`runs/qwen_three_models_onehot_pd_20261204_64cpu/`。
- 复用既有 `DOPSRT_SB3_PPO/.hpc-venv`；不安装或升级原环境。
- login/data 已分别建立 SSH ControlMaster，`ControlPersist=yes`、保活间隔 30 秒；控制 socket 位于 `/private/tmp/dopsrt-onehot-wm2-login.sock` 与 `/private/tmp/dopsrt-onehot-wm2-data.sock`。不在记录中保存认证验证码。
- 通过 data 上传 110 个源码文件并读回，逐文件字节比较全部一致，见 [同步记录](source_sync.json)。login 只执行检查与 Slurm 提交，测试和训练均在计算节点。

## 验收与提交

- 本地 36 项原验收测试通过（其中 8 项多进程短训练需解除本地 Unix socket 沙箱限制后运行）；新增 OneHot 输出目录回归测试通过。wm2 脚本通过 `bash -n` 和 `git diff --check`。
- wm2 首轮预检 `17763725`：36 项通过、1 项失败。唯一失败来自旧测试根据实际源码目录名构造“旧输出目录”，在 `_OneHot` 部署目录下误判；已改为独立临时目录夹具，生产训练逻辑未改动。[完整测试记录](preflight_17763725_tests.xml)。
- 修正本地输出隔离测试通过，经 data 同步并再次核对全部 110 文件后，预检 `17763739` 在计算节点 `l01c01n2` 成功完成，Slurm 为 `COMPLETED / 0:0`，耗时 10 分 1 秒。
- 37 项测试全部通过（270.20 秒），最大工况容量检查通过；A/B 各 504 步、C/D 各 512 步的真实 PPO 短训练及模型重载通过，四组训练内报告生成成功。短测只验证流程，不判断收敛或比较性能。
- 验收证据见 [测试记录](preflight/tests.xml)、[短训练汇总](preflight/report.md)、[Final 逐 seed 表](preflight/final_by_seed.csv) 及 [八项诊断图示例](preflight_A_loss.png)。
- 正式阶段已由 `slurm/submit_multimodel_hpc.sh` 提交。原始回执见 [submission_hpc.csv](submission_hpc.csv)，逐项数组、资源和依赖见 [Slurm 快照](queue_at_submission.txt)。
- 资源：账户 `hpc2006191081`，分区 `C064M0256G`，QoS `high`；每份训练 64 CPU、5 天时限，数组 `0–11%6`。训练步数沿用原预算，不自动加训。

| 阶段 | 作业编号 | 提交时状态与依赖 |
| --- | --- | --- |
| 固定基线 | `17763771` | RUNNING，节点 `l05c36n3`，64 CPU |
| 12 份正式训练 | `17763772_[0-11]` | 全部 PENDING，等待 `afterok:17763771`；最多并发 6 份 |
| 训练内汇总 | `17763773` | PENDING，等待整个 `17763772` 数组成功 |

数组索引 0/1/2 对应 A 的 seed 0/1/2，3/4/5 对应 B，6/7/8 对应 C，9/10/11 对应 D。每份均为三模型联合训练。提交时间为 2026-12-04 23:02:57（Asia/Shanghai），动态状态以 Slurm 为准。

用户将目标明确为 wm2 前，博雅仅提交过预检：首次因 OneHot 输出路径保护检查失败，已本地修复并添加回归测试；重试预检 `194906` 已取消，博雅控制连接已关闭，未提交正式训练。此前的同步证据保留在 [博雅迁移前记录](boya_source_sync_before_target_correction.json)。

## 完成后工件

运行目录下 `A/seed0` 至 `D/seed2` 保存配置、Initial/Best/Final、checkpoint、原始 CSV/TensorBoard 与曲线。全部训练验收成功后，依赖作业运行 `python -m dops_sb3.plot <运行目录> --compare`，生成 `report.md`、`comparison.csv`、`final_by_seed.csv`、`final_by_model.csv`、收敛诊断和图表。

当前仅部署解析模拟实验，不表示训练已经收敛或完成，也不代表真实 NPU/PIM 设备性能。
