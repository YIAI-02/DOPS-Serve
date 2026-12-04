#!/usr/bin/env bash
# 三模型实验只在独立目录运行；博雅 headnode01 只负责传输与提交。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
python_cmd=${PYTHON_BIN:-.boya-venv/bin/python}
stage=${1:?preflight, baselines, train, bifocal, select, report, reference-smoke, reference}
root=${2:?new experiment directory}
workers=${SLURM_CPUS_PER_TASK:-1}
reward_baseline=${3:-pd}
"$python_cmd" -c 'import sys; from dops_sb3.execution import ensure_new_output; ensure_new_output(sys.argv[1])' "$root"

case "$stage" in
    reference-smoke)
        printf 'Bifocal-only smoke host=%s job=%s\n' "$(hostname)" "${SLURM_JOB_ID:?}"
        "$python_cmd" -m pytest tests/test_bifocal_far.py tests/test_multimodel.py -q
        "$python_cmd" -u -m dops_sb3.bifocal_multimodel reference "$root/smoke" \
            --params "$root/bifocal_params.json" --workloads configs/multimodel_smoke.json --limit 1 --workers 1
        ;;
    reference)
        printf 'Bifocal-only reference host=%s job=%s task=%s\n' "$(hostname)" "${SLURM_JOB_ID:?}" "${SLURM_ARRAY_TASK_ID:?}"
        "$python_cmd" -u -m dops_sb3.bifocal_multimodel reference "$root/grid" \
            --params "$root/bifocal_params.json" --workloads configs/multimodel432.json \
            --workers "$workers" --shards 4 --shard "$SLURM_ARRAY_TASK_ID"
        ;;
    preflight)
        mkdir -p "$root/preflight"
        "$python_cmd" -m pytest tests/test_multimodel.py tests/test_multimodel_report.py tests/test_multimodel_training.py tests/test_onehot_report.py \
            -q --junitxml="$root/preflight/tests.xml"
        "$python_cmd" -m dops_sb3.preflight_multimodel "$root/preflight" --skip-bifocal
        for variant in A B C D; do
            "$python_cmd" -u -m dops_sb3.train --smoke --variant "$variant" --seed 0 --n-envs 1 \
                --workloads configs/multimodel_smoke.json --reward-baseline "$reward_baseline" --out "$root/preflight/$variant/seed0"
            "$python_cmd" -m dops_sb3.verify_run "$root/preflight/$variant/seed0"
        done
        "$python_cmd" -m dops_sb3.plot "$root/preflight" --compare
        ;;
    baselines)
        "$python_cmd" -u -m dops_sb3.fixed_baselines configs/multimodel432.json "$root/baselines.json" --workers "$workers"
        ;;
    train)
        index=${SLURM_ARRAY_TASK_ID:?}
        groups=(A B C D)
        variant=${groups[index / 3]}
        seed=$((index % 3))
        if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
            end=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_$index" -o '%e')
            SLURM_JOB_END_TIME=$(date -d "$end" +%s)
            export SLURM_JOB_END_TIME
        fi
        rc=0
        "$python_cmd" -u -m dops_sb3.train --variant "$variant" --seed "$seed" --n-envs "$workers" \
            --workloads configs/multimodel432.json --fixed-baselines "$root/baselines.json" \
            --reward-baseline "$reward_baseline" --slurm-resume --out "$root/$variant/seed$seed" || rc=$?
        if [[ $rc == 75 ]]; then
            scontrol requeue "${SLURM_ARRAY_JOB_ID}_$index"
            exit 0
        fi
        if [[ $rc != 0 ]]; then exit "$rc"; fi
        "$python_cmd" -m dops_sb3.verify_run "$root/$variant/seed$seed" --workers "$workers"
        ;;
    bifocal)
        "$python_cmd" -u -m dops_sb3.bifocal_multimodel search "$root/bifocal" \
            --baselines "$root/baselines.json" --workers "$workers" --shards 4 --shard "${SLURM_ARRAY_TASK_ID:?}"
        ;;
    select)
        "$python_cmd" -u -m dops_sb3.bifocal_multimodel select "$root/bifocal" --workers "$workers"
        ;;
    report)
        "$python_cmd" -m dops_sb3.plot "$root" --compare
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
