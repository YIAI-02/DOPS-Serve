#!/usr/bin/env bash
# 从本批次根目录提交。仅接续已经写完的分模型独立头断点。
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=80G
#SBATCH --time=3-00:00:00
#SBATCH --exclude=node003,node004,hgx002
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%j.out
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
cd "$root/DOPS-Serve-multihead/SB3_PPO_MultiModel"
job=${SLURM_JOB_ID:?}
variant=${1:?variant}
seed=${2:?seed}
out="runs/ent0_env64/$variant/seed$seed"
checkpoint=$(cat "$out/resume_next")
if [[ -f "$out/summary.json" || ! -s "$out/$checkpoint/model.zip" || ! -s "$out/$checkpoint/sampling.pkl" ]]; then
    echo "无法续训，模型已经完成或断点不完整 $out/$checkpoint" >&2
    exit 1
fi
# 避免旧断点覆盖故障前已经追加的进度。
last=$(awk -F, 'NR==1 {for (i=1; i<=NF; i++) if ($i=="time/total_timesteps") col=i}
                NR>1 && col && $col!="" {step=$col} END {print step}' "$out/progress.csv")
if [[ "$checkpoint" != "resume_$last" ]]; then
    echo "断点和进度不一致 $checkpoint $last" >&2
    exit 1
fi
echo "$(date -Is) job=$job host=$(hostname) run=$variant$seed resume=$checkpoint restart=${SLURM_RESTART_COUNT:-0}"
bash slurm/boya_scontrol.sh --version
# 用空余配额提前续训时，仅占用分配的 CPU，64 个环境与每轮步数不变。
if [[ ${3:-} == --handoff ]]; then
    cpus=$(bash slurm/boya_scontrol.sh show job -dd "$job" | sed -n 's/.* CPU_IDs=\([^ ]*\).*/\1/p')
    taskset -pc "$cpus" "$$"
fi
if [[ -z "${SLURM_JOB_END_TIME:-}" ]]; then
    end=$(squeue -h -j "$job" -o '%e')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
    export SLURM_JOB_END_TIME
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$root/logs/mpl_$job"
mkdir -p "$MPLCONFIGDIR"
rc=0
.boya-venv/bin/python -u -m dops_sb3.train --variant "$variant" --seed "$seed" \
    --n-envs 64 --ent-coef 0 --workloads configs/multimodel432.json \
    --fixed-baselines "$root/baselines.json" --reward-baseline pd --total-timesteps 1002240 \
    --slurm-resume --out "$out" --model-heads --reward-assignment operator --final-only || rc=$?
if [[ $rc == 75 ]]; then
    # 短段完成后由 afterok 依赖的 64 CPU 作业读取新断点。
    if [[ ${3:-} == --handoff ]]; then
        next=$(cat "$out/resume_next")
        [[ "$next" != "$checkpoint" ]]
        echo "$(date -Is) handoff=$next"
        exit 0
    fi
    bash slurm/boya_scontrol.sh requeue "$job"
    exit 0
fi
if [[ $rc != 0 ]]; then exit "$rc"; fi
.boya-venv/bin/python -u -m dops_sb3.verify_run "$out" --workers "$SLURM_CPUS_PER_TASK" | tee "$root/logs/$job.verify.json"
