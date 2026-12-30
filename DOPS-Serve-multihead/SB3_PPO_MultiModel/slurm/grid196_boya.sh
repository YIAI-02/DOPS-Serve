#!/usr/bin/env bash
# 两档数组作业分别运行 A/B/C/D × 三个 seed；泛化作业依赖全部模型成功并通过重载。
# 本轮改为单档 64 路，四组各用一个数组并行，组内按 seed 顺序执行。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache"
stage=${1:?train}
root=${2:?experiment directory}
n=${SLURM_CPUS_PER_TASK:?}
python_cmd=.boya-venv/bin/python
if [[ "$stage" == train ]]; then
    index=${SLURM_ARRAY_TASK_ID:?}
    if [[ -n "${3:-}" ]]; then
        variant=$3
        seed=$index
    else
        # 已经启动的 A/seed0 保留原数组映射。
        group=(A B C D)
        variant=${group[index / 3]}
        seed=$((index % 3))
    fi
    out="$root/env$n/$variant/seed$seed"
    if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
        end=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_$index" -o '%e')
        SLURM_JOB_END_TIME=$(date -d "$end" +%s)
        export SLURM_JOB_END_TIME
    fi
    rc=0
    "$python_cmd" -u -m dops_sb3.train --variant "$variant" --seed "$seed" --n-envs "$n" \
        --workloads configs/grid196.json --fixed-baselines "$root/baselines.json" --slurm-resume --out "$out" || rc=$?
    if [[ $rc == 75 ]]; then
        bash slurm/boya_scontrol.sh requeue "${SLURM_ARRAY_JOB_ID}_$index"
        exit 0
    fi
    if [[ $rc != 0 ]]; then exit "$rc"; fi
    "$python_cmd" -u -m dops_sb3.verify_run "$out" --workers "$n"

else
    printf 'Unknown stage %s\n' "$stage" >&2
    exit 2
fi
