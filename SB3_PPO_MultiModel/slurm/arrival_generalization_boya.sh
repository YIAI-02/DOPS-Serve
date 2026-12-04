#!/usr/bin/env bash
# 只在计算节点做校准、模拟和汇总；不修改任何正在训练的策略。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Run through Slurm}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 MPLCONFIGDIR="$PWD/.mpl-cache"
python_cmd=${PYTHON_BIN:-.boya-venv/bin/python}
stage=${1:?prepare, calibrate, build, all_npu, profile, report, or preflight}
root=${2:?training root}
out=${3:?new generalization output}
variants=${4:-ABCD}
suffix=
if [[ "$variants" == AB ]]; then suffix=_AB; fi
workers=${SLURM_CPUS_PER_TASK:-1}
case "$stage" in
    prepare-reference)
        printf 'Bifocal-only arrival prepare host=%s job=%s\n' "$(hostname)" "${SLURM_JOB_ID:?}"
        "$python_cmd" -u -m dops_sb3.arrival_generalization prepare-reference "$variants" "$out" \
            "$root/bifocal_params.json" --config configs/arrival_generalization.json
        ;;
    reference)
        printf 'Bifocal-only arrival reference host=%s job=%s\n' "$(hostname)" "${SLURM_JOB_ID:?}"
        "$python_cmd" -u -m dops_sb3.arrival_generalization profile "$out" pd --workers "$workers"
        "$python_cmd" -u -m dops_sb3.arrival_generalization profile "$out" bifocal --workers "$workers"
        ;;
    preflight)
        "$python_cmd" -m pytest tests/test_arrival_generalization.py tests/test_post_training_generalization.py tests/test_training_control.py \
            -q --junitxml="$out"
        ;;
    prepare)
        "$python_cmd" -u -m dops_sb3.arrival_generalization prepare "$root" \
            data/AzureLLMInferenceTrace_code_1week.csv data/BurstGPT_without_fails_1.csv \
            "$out" "$root/training_completion${suffix}.json"
        "$python_cmd" -m dops_sb3.training_control "$out"
        if [[ "$variants" == ABCD ]]; then
            "$python_cmd" -m dops_sb3.multimodel_report "$root"
        fi
        ;;
    calibrate|build|report)
        args=()
        if [[ "$stage" == calibrate ]]; then args=(--workers "$workers"); fi
        "$python_cmd" -u -m dops_sb3.arrival_generalization "$stage" "$out" "${args[@]}"
        ;;
    all_npu|profile)
        method=all_npu
        if [[ "$stage" == profile ]]; then
            methods=(all_pim pd bifocal A B)
            if [[ "$variants" == ABCD ]]; then methods+=(C D); fi
            method=${methods[${SLURM_ARRAY_TASK_ID:?}]}
        fi
        "$python_cmd" -u -m dops_sb3.arrival_generalization profile "$out" "$method" --workers "$workers"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
