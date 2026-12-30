#!/usr/bin/env bash
# 在 wm2 login 使用：训练依赖计算节点预检成功，汇总依赖全部训练成功。
# 预检尚在排队或运行时，提前提交 afterok 依赖，只有预检成功才会开始训练。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?new experiment directory with baselines.json}
preflight_job=${2:?preflight job}
test -f "$root/baselines.json"
status=$(sacct -X -nP -j "$preflight_job" --format=State,ExitCode)
case "$status" in
    'COMPLETED|0:0'|'PENDING|0:0'|'RUNNING|0:0') ;;
    *) printf 'Preflight cannot release training: %s\n' "$status" >&2; exit 1 ;;
esac
records="$root/submission_hpc.csv"
if [[ -e "$records" ]]; then
    printf 'Submission record already exists: %s\n' "$records" >&2
    exit 1
fi
mkdir -p "$root/logs"
train_job=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -q high -p C064M0256G -N1 -n1 -c64 \
    -t5-00:00:00 --requeue --open-mode=append --array=0-11%12 --dependency="afterok:$preflight_job" \
    -J modelhead-train -o "$root/logs/train_%A_%a.out" slurm/multihead_hpc.sh train "$root")
printf 'train,%s\n' "$train_job" > "$records"
report_job=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -q high -p C064M0256G -N1 -n1 -c1 \
    -t02:00:00 --dependency="afterok:$train_job" -J modelhead-report \
    -o "$root/logs/report_%j.out" slurm/multihead_hpc.sh report "$root")
printf 'report,%s\n' "$report_job" >> "$records"
cat "$records"
