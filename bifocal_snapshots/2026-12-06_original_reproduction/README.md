# 原版 Bifocal：2026-12-06 完整复现

432 固定工况与 174 个泛化场景已完成，10,605 个泛化形状全部重新计算；共 11,037 份计划通过独立逐 token 回放，432 工况与历史备份的最大耗时误差为 0。完整原始归档包含 44,289 个文件，全部在计算节点读回逐字节核对通过；两卷合计 84,192,796 字节。暂不比较 PPO，不重新搜索参数。

[432 工况](grid_metrics.csv) · [174 场景](arrival_metrics.csv) · [1,392 个窗口](arrival_window_metrics.csv) · [10,605 个形状](arrival_shape_metrics.csv) · [整体验收](validation.json)

上述可读场景表仅列 Bifocal 绝对指标，不含方法间比较列。原始归档完整保留冻结 PD 曲线和既有汇总器输出；没有加载或评估 PPO。

## 冻结的实现

真正执行的调度器为 [native_bifocal.py](runtime/native_bifocal.py)，与 2026-12-03 备份逐字节一致；连续计时适配沿用 [reference.run_native](runtime/reference.py)。本次 [experiment.py](runtime/experiment.py) 只负责 smoke、完整 profile 和无 PPO 的汇总。runtime/source 中保留的是启动实验时冻结的执行环境；其中其他 Bifocal 类没有参与本轮调度。各活动分支的正式入口另外恢复并通过 82 项测试。

[固定参数](params_by_model.json)：三个模型都使用 h=2、gamma=0.5、lambda=0.25、eta=0.1、amort_alpha=1、plan_hint_max=3。

## 范围与口径

| 模型 | 固定工况 | 泛化场景 | 唯一泛化形状 |
| --- | ---: | ---: | ---: |
| Qwen 1.8B | 144 | 58 | 4,216 |
| Qwen 7B | 144 | 58 | 3,343 |
| Qwen 14B | 144 | 58 | 3,046 |

[可读结果表验收](tables_validation.json)

- Qwen 1.8B、7B、14B；432 固定工况，每模型 144。
- 输入、输出长度分别为 64/256/512/1024/2048/4096，batch 为 1/4/8/16。
- 174 个冻结的到达场景，每模型 58；共 10,605 个唯一批次形状。Azure 24、Poisson 21、Gamma 105、BurstGPT 24，详见 [场景清单](inputs/cases.json)。
- 每场景 8 个窗口，每窗口 128 条请求；固定 1 秒窗末组批，最大 batch=16。负载系数为 0.25/0.5/0.7/0.8/0.9/1.0/1.1，Gamma CV 为 0.5/1/2/4/8。未配置 SLO，goodput 与 SLO attainment 留空。
- 网格评分预算为声明的 decode 长度；泛化评分预算 4096。KV 预留沿用实际批次最大输出长度，刷新间隔 min(256,ceil(actual_decode_length/16))。
- Bifocal 调度 seed=0，PYTHONHASHSEED=0；冻结泛化输入的生成 seed=20261124，见 [输入配置](inputs/config.json)。完整参数与输入来源见 [合同](contract.json)。保留旧评估的已知长度假设，不宣称整个环境不知道实际输出长度。
- 解析模拟的执行耗时，不含 CPU 规划开销，不是物理设备测量。无 PPO 评估、选 seed 或比较；PD 仅沿用冻结参考曲线。

## 完整工件

`artifacts/complete.tar.xz.part*` 包含全部源码、依赖版本、输入、432+10,605 份原计划、服务曲线、逐请求/批次结果、场景与窗口指标、日志及验收记录。

[完整文件清单及字节核对](artifacts/manifest.json) · [本地归档验收](local_archive_validation.json) · [实际依赖版本](environment_packages.json) · [作业终态](slurm_jobs.txt) · [完整日志](run_logs/)

计算、汇总与最终打包作业均正常完成。最初的串行打包作业 197055 因共享盘读取缓慢主动取消，改为分批并行读取的 197320；没有重跑或改写已完成的实验结果。两版打包源码均保留在 runtime 中。

每份原计划的 JSON 内容原样保存；为跨计划压缩，分卷内移除了单文件 gzip 层，计划文件以 `.json` 结尾。其余文件内容和路径不变。所有归档文件均在计算节点解压读回、逐字节核对。

解压到一个新目录：

```bash
mkdir reproduction
cat artifacts/complete.tar.xz.part* | tar -xJf - -C reproduction
```

可读的原始源码另见 [runtime](runtime/)。单工况复现可从本目录运行：

```bash
PYTHONHASHSEED=0 PYTHONPATH=runtime/source:runtime python - <<'PYCODE'
import json
from reference import run_native
from dops_sb3.bifocal_search import verify_replay
params = json.load(open('params_by_model.json'))['1.8b']
w = dict(model_variant='1.8b', prefill_len=64, batch=1, decode_len=64)
r = run_native(params, w, score_budget=64)
assert abs(r['total_ms'] - 93.76161243417) <= 1e-9
print(r['total_ms'], verify_replay(r))
PYCODE
```

完整重跑使用新输出目录。既有完成结果会被跳过，不能把读取缓存当作重新计算。解压后，在 `reproduction` 目录执行以下准备步骤：

```bash
mkdir ../rerun
cp -R source ../rerun/source
cp native_bifocal.py reference.py experiment.py contract.json workloads.json params_by_model.json historical_bifocal_ms.json onehot_pd_seconds.json ../rerun/
mkdir -p ../rerun/arrival/profiles
cp arrival/*.json ../rerun/arrival/
cp -R arrival/cases ../rerun/arrival/cases
cp -R arrival/profiles/pd ../rerun/arrival/profiles/pd
```

以下计算命令只在 Slurm 计算节点执行，并使用归档 `environment_packages.json` 记录的 Python 依赖环境。示例按顺序运行四个分片，每片 8 个进程；实际原实验并行使用四个 52 CPU 分片，作业和资源记录见 [job.sh](runtime/job.sh) 与 [jobs.json](jobs.json)。

```bash
cd ../rerun
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/source:$PWD"
python experiment.py smoke "$PWD"
for shard in 0 1 2 3; do
    python experiment.py profile "$PWD" --workers 8 --shard "$shard"
done
python experiment.py aggregate "$PWD"
```

## 活动分支恢复

main、codex/onehot、codex/multihead-pd 的单模型和多模型正式 Bifocal 入口均恢复原版，RL 输入、网络、输出头、奖励和训练工件保持原有内容。旧实现及全部中文注释在各分支 preserved 快照中保留。

[82 项验证](restoration_validation.json) · [HPC 逐文件同步](restoration_hpc_sync.json) · [发布记录](restoration_publication.json) · [本地分支同步](local_branch_update.json)

## 数据来源

冻结数据的来源、采样行号和窗口记录保存在归档的 `arrival/azure_sample.json`、`arrival/burstgpt_sample.json` 和各场景清单。沿用原实验归属说明：Azure 数据遵循 CC-BY，引用 Stojkovic et al., DynamoLLM, HPCA 2025；[BurstGPT 数据来源](https://github.com/HPMLL/BurstGPT)。具体下载入口保留在 `runtime/source/dops_sb3/arrival_generalization.py` 的 AZURE_URL 中。
