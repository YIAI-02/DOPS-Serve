#!/usr/bin/env bash
# 北大 HPC 的正式训练和最终泛化均在 Slurm 计算节点运行。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load pytorch/24.12-py3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache"
stage=${1:?train, extend, extend540, or extend100w}
root=${2:?experiment directory}
python_cmd=(singularity exec "$PYTORCH_SIF" env -u PYTHONPATH -u LD_PRELOAD
    LD_LIBRARY_PATH="$PWD/.hpc-venv/lib/python3.12/site-packages/torch/lib" .hpc-venv/bin/python)
if [[ "$stage" == train || "$stage" == extend || "$stage" == extend540 || "$stage" == extend100w ]]; then
    variant=${3:?A, B, C, or D}
    index=${SLURM_ARRAY_TASK_ID:?}
    out="$root/env64/$variant/seed$index"
    workloads=configs/grid196.json
    continuation=()
    if [[ "$stage" == extend100w ]]; then
        # C/D 各自保留 180 轮 Final，再按完整 rollout 续训到至少 100 万步。
        source="$root/retired/cd_414720/$variant/seed$index"
        if [[ ! -d "$source" ]]; then
            mkdir -p "$root/retired/cd_414720/$variant"
            mv "$out" "$source"
        fi
        continuation=(--continue-from "$source" --total-timesteps 1002240)
    elif [[ "$stage" == extend || "$stage" == extend540 ]]; then
        # 保留首轮完整工件，再从其 Final 和优化器继续到累计预算。
        source_steps=414720
        workloads=configs/grid196_ab_extended.json
        if [[ "$stage" == extend540 ]]; then
            # 累计 540 轮保留已完成的 360 轮工件，并从该 Final 继续。
            source_steps=829440
            workloads=configs/grid196_ab_540.json
        fi
        source="$root/retired/ab_$source_steps/$variant/seed$index"
        if [[ ! -d "$source" ]]; then
            mkdir -p "$root/retired/ab_$source_steps/$variant"
            mv "$out" "$source"
        fi
        continuation=(--continue-from "$source")
    fi
    if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
        end=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_$index" -o '%e')
        SLURM_JOB_END_TIME=$(date -d "$end" +%s)
        export SLURM_JOB_END_TIME
    fi
    rc=0
    "${python_cmd[@]}" -u -m dops_sb3.train --variant "$variant" --seed "$index" --n-envs 64 \
        --workloads "$workloads" --fixed-baselines "$root/baselines.json" --slurm-resume \
        "${continuation[@]}" --out "$out" || rc=$?
    if [[ $rc == 75 ]]; then
        scontrol requeue "${SLURM_ARRAY_JOB_ID}_$index"
        exit 0
    fi
    if [[ $rc != 0 ]]; then exit "$rc"; fi
    "${python_cmd[@]}" -u -m dops_sb3.verify_run "$out" --workers 64

else
    printf 'Unknown stage %s\n' "$stage" >&2
    exit 2
fi
