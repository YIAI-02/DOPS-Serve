#!/usr/bin/env bash
# 手动提交的新泛化入口；C/D 六个训练及重载验收作业全部成功后才允许执行。
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=high
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=5-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Run this entry point through Slurm}"
stage=${1:?prepare, profile, or report}
root=${2:?training root}
out=${3:?new generalization directory}

# 训练脚本在原生 verify_run 成功后才正常退出；只看 summary 存在不足以证明重载已结束。
for variant in C D; do
    job=$(awk -F, -v key="extend100w_$variant" '$1 == key {print $2}' "$root/submission.csv")
    [[ -n "$job" ]] || { printf 'Missing training job for %s\n' "$variant" >&2; exit 1; }
    records=$(sacct -X -n -P -j "$job" --format=JobID%32,State)
    for seed in 0 1 2; do
        state=$(awk -F'|' -v id="${job}_$seed" '$1 == id {print $2}' <<< "$records")
        if [[ "$state" != COMPLETED ]]; then
            printf 'Wait for %s/seed%s training and reload verification: %s\n' "$variant" "$seed" "$state" >&2
            exit 1
        fi
    done
done

module load pytorch/24.12-py3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache"
python_cmd=(singularity exec "$PYTORCH_SIF" env -u PYTHONPATH -u LD_PRELOAD
    LD_LIBRARY_PATH="$PWD/.hpc-venv/lib/python3.12/site-packages/torch/lib" .hpc-venv/bin/python)
case "$stage" in
    prepare)
        params=${4:-runs/bifocal_grid196_20261119/best_shared_params.json}
        "${python_cmd[@]}" -u -m dops_sb3.burstgpt_generalization prepare \
            "$root" "$root/BurstGPT_without_fails_1.csv" "$params" "$out"
        ;;
    profile)
        "${python_cmd[@]}" -u -m dops_sb3.burstgpt_generalization profile \
            "$out" "${4:?method}" --workers "${SLURM_CPUS_PER_TASK:?}"
        ;;
    report)
        "${python_cmd[@]}" -u -m dops_sb3.burstgpt_generalization report \
            "$out" "${4:?report directory}"
        ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac
