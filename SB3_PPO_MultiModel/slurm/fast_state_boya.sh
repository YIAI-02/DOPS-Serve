#!/usr/bin/env bash
#SBATCH --job-name=s2-c10
#SBATCH --account=lab-8-3090
#SBATCH --partition=IAI_SLURM_5090
#SBATCH --qos=8gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=80G
#SBATCH --time=3-00:00:00
#SBATCH --exclude=node003
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

# 从实验根目录提交，源码位于 source/，固定基线单独保存。
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
cd "$root/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$root/logs/mpl_$job"
mkdir -p "$MPLCONFIGDIR"
py="$HOME/workspace/DOPSRT_SB3_PPO/.boya-venv/bin/python"
variant=${1:?C8 or C10}
args=(--variant "$variant" --hardware system2_lut32 --seed 0 --n-envs 64 --hidden-size 64
      --ent-coef 0 --reward-baseline pd --model-heads --final-only)
echo "$(date -Is) host=$(hostname) job=$job variant=$variant restart=${SLURM_RESTART_COUNT:-0}"
bash slurm/boya_scontrol.sh --version
if [[ ${2:-} == --smoke ]]; then
    out="$root/runs/smoke_${variant}_$job"
    "$py" -m pytest tests/test_serving.py tests/test_model_heads.py -q --tb=short
    "$py" -u -m dops_sb3.train "${args[@]}" --smoke --out "$out"
    "$py" -m dops_sb3.verify_run "$out" --workers 3
    "$py" -m dops_sb3.serving.export_hetinfer "$out"
    exit 0
fi

out="$root/runs/$variant"
if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
    end=$(squeue -h -j "$job" -o '%e')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
    export SLURM_JOB_END_TIME
fi
rc=0
"$py" -u -m dops_sb3.train "${args[@]}" --workloads configs/fast_qwen3_432.json \
    --fixed-baselines "$root/fixed.json" --total-timesteps 1002240 \
    --slurm-resume --out "$out" || rc=$?
if [[ $rc == 75 ]]; then
    # 只在训练端已保存优化器、采样动作和随机数状态后重排。
    echo "$(date -Is) resume=$(cat "$out/resume_next")"
    bash slurm/boya_scontrol.sh requeue "$job"
    exit 0
fi
if [[ $rc != 0 ]]; then exit "$rc"; fi
"$py" -u -m dops_sb3.verify_run "$out" --workers 64
"$py" -u -m dops_sb3.serving.export_hetinfer "$out"
echo "$(date -Is) completed $variant"
