# 多工况 ABCD PPO 结果

已完成 4/12 次。SMOKE: integration only. 
本轮不设置数值通过门槛。所有耗时均来自解析模拟器；未见工况不参与模型选择。

| 组别 | seed | Initial | Best | Budget | Final | 未见工况 Final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0.530305 | 0.346507 | 0.346507 | 0.346507 | — |
| B | 0 | 1.599515 | 1.000000 | 1.000000 | 0.347024 | — |
| C | 0 | 0.403161 | 0.342386 | 0.342386 | 0.391494 | — |
| D | 0 | 0.502049 | 0.438120 | 0.438120 | 0.421164 | — |

表中指标为各工况 T / PD T 的等权均值，越低越好。
逐工况耗时、三 seed 均值与样本标准差、完整评估曲线及放置分别见 comparison.csv、summary_statistics.csv、evaluation_statistics.csv 和 placements.csv。
预算检查点位于指定步数；Final 为完成尾部 rollout 更新后的模型。各组实际优化次数保留在 aggregate.csv。

![学习曲线](figures/comparison_reward_latency.png)
![逐工况曲线](figures/comparison_workloads.png)
![Loss](figures/comparison_loss.png)
![训练诊断](figures/comparison_diagnostics.png)

## Final 主结果

逐 seed 见 final_by_seed.csv；逐模型和总体均值、样本标准差见 final_by_model.csv。Best 仅作辅助，不挑最好 seed 替代主结果。

| 组别 | 模型 | seeds | Final T/T_PD 均值 | seed 标准差 |
| --- | --- | ---: | ---: | ---: |
| A | 1.8b | 1 | 0.348771 | — |
| A | 7b | 1 | 0.345021 | — |
| A | 14b | 1 | 0.345730 | — |
| A | all | 1 | 0.346507 | — |
| B | 1.8b | 1 | 0.349528 | — |
| B | 7b | 1 | 0.345376 | — |
| B | 14b | 1 | 0.346167 | — |
| B | all | 1 | 0.347024 | — |
| C | 1.8b | 1 | 0.381953 | — |
| C | 7b | 1 | 0.381253 | — |
| C | 14b | 1 | 0.411276 | — |
| C | all | 1 | 0.391494 | — |
| D | 1.8b | 1 | 0.405173 | — |
| D | 7b | 1 | 0.406275 | — |
| D | 14b | 1 | 0.452043 | — |
| D | all | 1 | 0.421164 | — |
