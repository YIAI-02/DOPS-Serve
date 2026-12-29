# DOPS-Serve Fast

用 Fast 模型模拟 System 1 和 System 2 的异构推理。支持 对齐版 Qwen3-4B、14B 和扩展版 Mistral Large 2 123B、Llama 3.1 405B 的分模型双头 PPO 训练、PD 基线、逐节点 Bifocal 回放和 Het-Infer 策略导出。

**[运行指南](SB3_PPO_MultiModel/README.md)** 包含环境准备、短测、正式训练、验收和回放命令。所有命令都在 `SB3_PPO_MultiModel/` 下执行。

| 任务 | 入口 |
| --- | --- |
| 选择系统和训练工况 | [configs](SB3_PPO_MultiModel/configs/) |
| 生成基线、训练与验收 | [fixed_baselines.py](SB3_PPO_MultiModel/dops_sb3/fixed_baselines.py) · [train.py](SB3_PPO_MultiModel/dops_sb3/train.py) · [verify_run.py](SB3_PPO_MultiModel/dops_sb3/verify_run.py) |
| 请求调度、内存管理与推理 | [serving](SB3_PPO_MultiModel/dops_sb3/serving/) |
| 算子计时与原版调度 | [timing](SB3_PPO_MultiModel/dops_sb3/timing/) · [costmodel_impl](SB3_PPO_MultiModel/backend/src/costmodel_impl/) · [scheduler](SB3_PPO_MultiModel/backend/src/scheduler/) |

训练产物和回放表存放在本地 `runs/`，不随源码提交。
