#!/usr/bin/env bash
# wm2 data 节点只传输，login 节点只提交；本脚本的测试和训练仅在 Slurm 计算节点执行。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load pytorch/24.12-py3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache"
# 复用已验收的 CPU 环境，隔离容器预装 Python 包与旧 Torch 动态库。
python_cmd=(singularity exec "$PYTORCH_SIF" env -u PYTHONPATH -u LD_PRELOAD
    LD_LIBRARY_PATH="$PWD/.hpc-venv/lib/python3.12/site-packages/torch/lib" .hpc-venv/bin/python)
stage=${1:?preflight, baselines, train, or report}
root=${2:?new experiment directory}
workers=${SLURM_CPUS_PER_TASK:-1}
job=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
job=${job:-${SLURM_JOB_ID:?}}
printf 'stage=%s host=%s job=%s cpus=%s\n' "$stage" "$(hostname)" "$job" "$workers"
case "$stage" in
    preflight)
        mkdir -p "$root/preflight"
        "${python_cmd[@]}" -m pytest tests/test_model_heads.py tests/test_multimodel_training.py \
            -q --junitxml="$root/preflight/policy_training.xml"
        export DOPS_HPC_PREFLIGHT=1
        "${python_cmd[@]}" -m pytest tests/test_model_head_resume.py \
            -q --junitxml="$root/preflight/resume_2_64.xml"
        ;;
    baselines)
        "${python_cmd[@]}" -u -m dops_sb3.fixed_baselines configs/multimodel432.json "$root/baselines.json" \
            --workers "$workers"
        ;;
    train)
        index=${SLURM_ARRAY_TASK_ID:?}
        groups=(A B C D)
        variant=${groups[index / 3]}
        seed=$((index % 3))
        out="$root/$variant/seed$seed"
        if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
            end=$(squeue -h -j "$job" -o '%e')
            SLURM_JOB_END_TIME=$(date -d "$end" +%s)
            export SLURM_JOB_END_TIME
        fi
        rc=0
        "${python_cmd[@]}" -u -m dops_sb3.train --variant "$variant" --seed "$seed" --n-envs "$workers" \
            --model-heads --reward-baseline pd --reward-assignment operator \
            --workloads configs/multimodel432.json --fixed-baselines "$root/baselines.json" \
            --slurm-resume --final-only --out "$out" || rc=$?
        if [[ $rc == 75 ]]; then
            scontrol requeue "$job"
            exit 0
        fi
        if [[ $rc != 0 ]]; then exit "$rc"; fi
        "${python_cmd[@]}" -m dops_sb3.verify_run "$out" --workers "$workers"
        ;;
    report)
        "${python_cmd[@]}" -m dops_sb3.model_head_report "$root"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
