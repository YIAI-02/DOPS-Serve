# One-hot 多模型实验方案（讨论稿）

日期：2026-12-04。状态：正在讨论；尚未修改训练代码或提交作业。

## 已确定

- 目标是训练好固定的 Qwen 1.8B、7B、14B，比较 one-hot 与模型专属输出头两条实验；当前先讨论 one-hot。
- **实验覆盖 A/B/C/D，四组奖励统一按 PD 耗时归一化**：逐步 −Δtime/T_PD，完整 episode −T/T_PD。
- 用户特别要求：“CD normalize 的时间要改成 PD 的时间而不是全 NPU 的。”奖励分母已明确；是否还包含 C 的时间线输入，见下方待确认项。
- 报告各工况 T/T_PD、三模型等权均值及逐模型表现、TTFT/TPOT 尾延迟；同时分析 loss 与训练收敛。暂不设置新的硬性胜负阈值。
- 本分支 `codex/onehot` 从远端 `main` 建立。基线是 2026-12-03 的 “Sync current single-model and multimodel PPO training code”，已包含 `SB3_PPO_MultiModel/`。
- 本轮通过 GitHub 连接记录方案；原本地 main 引用尚停在 2026-11-19，原本地未提交工作保持原状。

## 当前代码事实

- [环境](../../dops_sb3/env.py) 追加层数、hidden、FFN、Q heads、KV heads 的五维 log1p；A/B/C/D 当前总输入维度为 23/31/14/23。
- **输入与奖励使用两个独立分母**：A/C 的设备时间线输入除以全 NPU 耗时；B/D 没有设备时间线输入。四组奖励都可通过 `--reward-baseline pd` 使用 PD 分母。
- [训练入口](../../dops_sb3/train.py) 中，`normalization_s` 是时间线输入尺度，`reward_normalization_s` 是奖励尺度；不能将两者混为一项修改。
- [正式配置](../../configs/multimodel432.json) 为三模型共 432 工况，每模型 144；heldout 为空。Initial、周期评估、Best、Final 都基于训练工况。
- 当前代码没有独立 validation 集；heldout 仅在结束后评估，汇总及 arrival 选模还限制现有固定训练集合。增加验证/测试划分需要同步改这些入口。
- 后端为解析模拟，结果属于模拟环境中的算子放置效果。

## One-hot 输入建议（待定稿）

- 用固定三维模型 ID 替换五维结构输入：1.8b=[1,0,0]，7b=[0,1,0]，14b=[0,0,1]。
- 负载、KV 及其现有 log1p 编码保留；actor/critic 维持现有各两层 64 单元。
- A/B/C/D 输入维度相应成为 21/29/12/21。
- 编码顺序固定；评估仅传入一个模型或调整模型顺序时，三维编码仍保持一致。
- model_shapes.json 继续用于模拟和工况校验；编码类型及类别顺序沿用现有元数据记录。
- 从头训练，保留旧 checkpoint 和结果。

## 收敛报告建议

沿用已有 CSV 日志和 TensorBoard 输出设置：

- 性能：训练 reward、固定评估工况的 T/T_PD 曲线及逐模型结果。
- Critic：value_loss、explained_variance。
- 策略更新：policy_gradient_loss、entropy_loss、approx_kl、clip_fraction。
- 总 loss、学习率和更新次数保留为辅助诊断。

说明：SB3 的总 train/loss 是最后一个 minibatch 的组合 loss，其他几项 loss 按一次 PPO 更新内的样本批次汇总。绘图以优化进度和环境步数标注，不能把 CSV 行号当更新次数。收敛结合性能是否进入平台、价值估计和策略更新的稳定性判断，不能只看总 loss 是否下降；A/B 与 C/D 的动作和回报粒度不同，也不直接按原始 loss 大小排名。指标定义参见 [SB3 logger](https://stable-baselines3.readthedocs.io/en/v2.9.2/common/logger.html) 与 [PPO 源码](https://stable-baselines3.readthedocs.io/en/v2.9.2/_modules/stable_baselines3/ppo/ppo.html)。

## 第二轮待确认

1. **PD 时间尺度的范围**：仅把四组奖励分母统一 PD，还是也改时间线输入？建议若统一输入尺度，则 A/C 一起用 PD；B/D 不新增时间线观测。也需区分“仅 C 输入改 PD”的选项。
2. **训练预算与 seeds**：是否沿用每份 1,002,240 环境步、seed 0/1/2，并按固定预算结束后评价收敛？建议沿用，便于两种模型条件化方案等预算比较。
3. **评估工况划分**：沿用 432 训练工况和既有 174 到达场景的冻结评估，还是本轮新增独立验证/测试划分？建议先沿用已有工况并明确证据边界；checkpoint/seed 的选用规则随后固定。

预算事实：若沿用上述设置，one-hot 为 ABCD × 3 seed，共 12 份、12,026,880 环境步；两条实验共 24 份、24,053,760 环境步。64 环境下，每 seed 的 A/B 各完成 6,528 批，C/D 各完成 58,944 批，因此环境步数相同不等于完整推理批次数相同。两种条件化方案首先在同一变体内比较。

## 后续执行边界

- 两条实验采用同一基线、奖励、输入缩放约定、工况和评估协议。
- 旧 log1p 结果作为历史参考；本轮同时调整 C/D 的奖励目标，不能将相对旧 C/D 的差异全部归因于模型编码。
- 方案达成共识后再实现和训练；博雅为默认集群，遵守本地修改、上传、逐文件内容核对、计算节点验收的顺序。
