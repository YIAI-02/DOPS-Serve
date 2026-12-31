#!/usr/bin/env bash
#SBATCH --job-name=s2-c9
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
variant=${1:?serving state required}
seed=${SEED:-0}
sampling=${SAMPLING:-cost}
hardware=${HARDWARE:-system2_lut32}
case "$hardware" in
    system2_lut32) grid=fast_qwen3_288 ;;
    system2_scale)
        grid=fast_scale_288
        export DOPS_PP4_LIB="$root/logs/pp4_${job}.so"
        gcc -std=c11 -O3 -ffp-contract=off -fPIC -shared dops_sb3/serving/pp4_kernel.c -o "$DOPS_PP4_LIB"
        echo "$(date -Is) native PP4 library=$DOPS_PP4_LIB"
        ;;
    *) echo "Unknown System 2 profile $hardware" >&2; exit 2 ;;
esac
n_envs=${N_ENVS:-128}
args=(--variant "$variant" --hardware "$hardware" --seed "$seed" --sampling "$sampling" --n-envs "$n_envs" --hidden-size 64
      --ent-coef 0 --reward-baseline pd --model-heads --final-only)
smoke_args=()
if [[ $variant == C7_plus2 || $variant == C9_plus2 ]]; then
    grid=${grid%_288}_mixed
    args+=(--mixed-refresh)
    if [[ ${2:-} == --smoke ]]; then
        smoke_args+=(--workloads "${3:?pass the dynamic smoke workload path}")
    fi
fi
echo "$(date -Is) host=$(hostname) job=$job variant=$variant seed=$seed grid=$grid sampling=$sampling n_envs=$n_envs restart=${SLURM_RESTART_COUNT:-0}"
bash slurm/boya_scontrol.sh --version
if [[ ${2:-} == --smoke ]]; then
    out="$root/runs/smoke_${variant}_$job"
    "$py" -m pytest tests/test_serving.py tests/test_model_heads.py -q --tb=short
    "$py" -u -m dops_sb3.train "${args[@]}" --smoke "${smoke_args[@]}" --out "$out"
    "$py" -m dops_sb3.verify_run "$out" --workers 3
    "$py" -m dops_sb3.serving.export_hetinfer "$out"
    exit 0
fi

out="$root/runs/${hardware}_${variant}_${sampling}_seed${seed}"
if [[ $n_envs != 64 ]]; then out="${out}_n${n_envs}"; fi
if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
    end=$(squeue -h -j "$job" -o '%e')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
    export SLURM_JOB_END_TIME
fi
rc=0
# 初评期间节点故障还没有恢复点，保留不完整的目录再重试。已完成训练则只重做验收和导出。
restart=${SLURM_RESTART_COUNT:-0}
if (( restart > 0 )) && [[ -d $out && ! -e $out/resume_next && ! -s $out/progress.csv && ! -f $out/summary.json ]]; then
    mv -T "$out" "$out.before_initial_$restart"
fi
if (( restart == 0 )) || [[ ! -f $out/summary.json || -e $out/resume_next ]]; then
    "$py" -u -m dops_sb3.train "${args[@]}" --workloads "configs/$grid.json" \
        --fixed-baselines "$root/fixed_${hardware}.json" --total-timesteps 1002240 \
        --slurm-resume --out "$out" || rc=$?
fi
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
