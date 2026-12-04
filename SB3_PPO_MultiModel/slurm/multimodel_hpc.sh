#!/usr/bin/env bash
# 北大 wm2：data 节点传输，login 节点提交，所有验证与计算均在 Slurm 节点执行。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load pytorch/24.12-py3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
# 沿用已验收的 CPU 依赖环境，同时隔离容器自带的旧 Torch 动态库。
python_cmd=(singularity exec "$PYTORCH_SIF" env -u PYTHONPATH -u LD_PRELOAD
    LD_LIBRARY_PATH="$PWD/.hpc-venv/lib/python3.12/site-packages/torch/lib" .hpc-venv/bin/python)
stage=${1:?preflight, baselines, train, recover, bifocal, select, report}
root=${2:?new experiment directory}
workers=${SLURM_CPUS_PER_TASK:-1}
"${python_cmd[@]}" -c 'import sys; from dops_sb3.execution import ensure_new_output; ensure_new_output(sys.argv[1])' "$root"

case "$stage" in
    preflight)
        mkdir -p "$root/preflight"
        "${python_cmd[@]}" -m pytest tests/test_multimodel.py tests/test_multimodel_report.py tests/test_multimodel_training.py tests/test_onehot_report.py \
            -q --junitxml="$root/preflight/tests.xml"
        "${python_cmd[@]}" -m dops_sb3.preflight_multimodel "$root/preflight" --skip-bifocal
        for variant in A B C D; do
            "${python_cmd[@]}" -u -m dops_sb3.train --smoke --variant "$variant" --seed 0 --n-envs 1 \
                --workloads configs/multimodel_smoke.json --reward-baseline pd --out "$root/preflight/$variant/seed0"
            "${python_cmd[@]}" -m dops_sb3.verify_run "$root/preflight/$variant/seed0"
        done
        "${python_cmd[@]}" -m dops_sb3.plot "$root/preflight" --compare
        ;;
    baselines)
        "${python_cmd[@]}" -u -m dops_sb3.fixed_baselines configs/multimodel432.json "$root/baselines.json" --workers "$workers"
        ;;
    train|recover)
        # 已启动的旧数组仍可继续；新提交使用显式模型组和 seed 的独立作业。
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            index=$SLURM_ARRAY_TASK_ID
            groups=(A B C D)
            variant=${groups[index / 3]}
            seed=$((index % 3))
        else
            variant=${PPO_VARIANT:?}
            seed=${PPO_SEED:?}
        fi
        out=${3:-$root/$variant/seed$seed}
        recovery_args=()
        if [[ "$stage" == recover ]]; then
            recovery_args=(--recover-checkpoint "${4:?source checkpoint}")
            "${python_cmd[@]}" -m pytest tests/test_checkpoint_recovery.py tests/test_post_training_generalization.py \
                -q --junitxml="$root/recovery_tests_${SLURM_JOB_ID}.xml"
        fi
        if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
            end=$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')
            SLURM_JOB_END_TIME=$(date -d "$end" +%s)
            export SLURM_JOB_END_TIME
        fi
        rc=0
        "${python_cmd[@]}" -u -m dops_sb3.train --variant "$variant" --seed "$seed" --n-envs "$workers" \
            --workloads configs/multimodel432.json --fixed-baselines "$root/baselines.json" \
            --reward-baseline pd --slurm-resume --out "$out" ${recovery_args[@]+"${recovery_args[@]}"} || rc=$?
        if [[ $rc == 75 ]]; then
            scontrol requeue "${SLURM_JOB_ID:?}"
            exit 0
        fi
        if [[ $rc != 0 ]]; then exit "$rc"; fi
        "${python_cmd[@]}" -m dops_sb3.verify_run "$out" --workers "$workers"
        ;;
    bifocal)
        "${python_cmd[@]}" -u -m dops_sb3.bifocal_multimodel search "$root/bifocal" \
            --baselines "$root/baselines.json" --workers "$workers" --shards 4 --shard "${SLURM_ARRAY_TASK_ID:?}"
        ;;
    select)
        "${python_cmd[@]}" -u -m dops_sb3.bifocal_multimodel select "$root/bifocal" --workers "$workers"
        ;;
    report)
        "${python_cmd[@]}" -m dops_sb3.plot "$root" --compare
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
