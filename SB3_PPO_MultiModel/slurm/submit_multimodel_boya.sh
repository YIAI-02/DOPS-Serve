#!/usr/bin/env bash
# 显式提交完整三模型实验；短测失败时，afterok 依赖阻止正式阶段启动。
# 当前分工为博雅 A/B、wm2 C/D；本入口只提交博雅的六份策略。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?existing experiment directory}
baseline=${2:?fixed-baseline job ID}
if [[ "$baseline" == reference-smoke || "$baseline" == reference ]]; then
    test -s "$root/bifocal_params.json"
    mkdir -p "$root/logs"
    resources=(-c1 --mem=8G -t00:30:00)
    if [[ "$baseline" == reference ]]; then
        test -f "$root/smoke/part_000/complete.json"
        resources=(-c16 --mem=80G -t3-00:00:00 --array=0-3%2)
    fi
    job=$(sbatch --parsable -A lab-8-3090 -p IAI_SLURM_HGX --qos=8gpu-hgx \
        --exclude=node003 -N1 -n1 "${resources[@]}" -J "bifocal-$baseline" \
        -o "$root/logs/${baseline}_%A_%a.out" slurm/multimodel_boya.sh "$baseline" "$root")
    printf '%s,%s\n' "$baseline" "$job" >> "$root/reference_jobs.csv"
    printf '%s\n' "$job"
    exit 0
fi
.boya-venv/bin/python -c 'import sys; from dops_sb3.execution import ensure_new_output; ensure_new_output(sys.argv[1])' "$root"
test -d "$root"
mkdir -p "$root/logs"
touch "$root/submission.csv"
common=(--parsable -A lab-8-3090 -p IAI_SLURM_HGX --qos=8gpu-hgx --exclude=node003 -N1 -n1)

submit() {
    local stage=$1 job
    shift
    job=$(awk -F, -v key="$stage" '$1 == key && $2 != "" {print $2}' "$root/submission.csv")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@" -J "qwen3-$stage" -o "$root/logs/${stage}_%A_%a.out" \
            slurm/multimodel_boya.sh "$stage" "$root") || return $?
        printf '%s,%s\n' "$stage" "$job" >> "$root/submission.csv"
    fi
    printf '%s\n' "$job"
}

submit train -c64 --mem=80G -t3-00:00:00 --requeue --open-mode=append \
    --array=0-5%2 --dependency="afterok:$baseline" >/dev/null
cat "$root/submission.csv"
