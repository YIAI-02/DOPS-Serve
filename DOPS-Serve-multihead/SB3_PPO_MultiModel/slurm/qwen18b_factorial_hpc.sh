#!/usr/bin/env bash
# wm2 data 节点只同步，login 节点只提交；本入口在 Slurm 计算节点运行。
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load pytorch/24.12-py3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache"
# 复用已有 CPU 环境，并隔离容器中的 Python 包与旧 Torch 动态库。
python_cmd=(singularity exec "$PYTORCH_SIF" env -u PYTHONPATH -u LD_PRELOAD
    LD_LIBRARY_PATH="$PWD/.hpc-venv/lib/python3.12/site-packages/torch/lib" .hpc-venv/bin/python)
stage=${1:?baselines, preflight, resume-check, benchmark, train, or report}
root=${2:?experiment directory}
job=${SLURM_JOB_ID:?}
if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
    end=$(squeue -h -j "$job" -o '%e')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
    export SLURM_JOB_END_TIME
fi
printf 'stage=%s host=%s job=%s cpus=%s\n' "$stage" "$(hostname)" "$job" "${SLURM_CPUS_PER_TASK}"
rc=0
case "$stage" in
    baselines)
        "${python_cmd[@]}" -u -m dops_sb3.fixed_baselines "$root/workloads.json" "$root/baselines.json" \
            --workers "${SLURM_CPUS_PER_TASK}"
        ;;
    preflight)
        mkdir -p "$root/preflight"
        "${python_cmd[@]}" -m pytest tests/test_qwen18b_factorial.py tests/test_environment.py \
            tests/test_multimodel_training.py tests/test_continue_training.py tests/test_checkpoint_recovery.py \
            -q --junitxml="$root/preflight/tests.xml"
        "${python_cmd[@]}" -u -m dops_sb3.qwen18b_factorial preflight "$root"
        ;;
    resume-check)
        export DOPS_HPC_PREFLIGHT=1
        "${python_cmd[@]}" -m pytest tests/test_qwen18b_factorial.py -k native_resume \
            -q --junitxml="$root/preflight/resume_1_64.xml"
        ;;
    benchmark)
        "${python_cmd[@]}" -u -m dops_sb3.qwen18b_factorial benchmark "$root" \
            --index "${3:?benchmark index}" || rc=$?
        ;;
    train)
        "${python_cmd[@]}" -u -m dops_sb3.qwen18b_factorial run "$root" \
            --index "${3:?matrix index}" --requeue-margin-seconds "${REQUEUE_MARGIN_SECONDS:-21600}" || rc=$?
        ;;
    report)
        "${python_cmd[@]}" -u -m dops_sb3.qwen18b_factorial report "$root"
        sacct -X -nP -j "${3:?comma-separated training job IDs}" \
            --format=JobID,State,ExitCode,ElapsedRaw,AllocCPUS,CPUTimeRAW,NodeList > "$root/comparison/slurm_usage.csv"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
if [[ $rc == 75 ]]; then
    scontrol requeue "$job"
    exit 0
fi
exit "$rc"
