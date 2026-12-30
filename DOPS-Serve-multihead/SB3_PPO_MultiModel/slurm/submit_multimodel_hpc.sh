#!/usr/bin/env bash
# 共用基线从博雅经 data 节点同步并核对后，在 wm2 login 提交 C/D 和 Bifocal。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?existing experiment directory with baselines.json}
preflight_job=${2:?completed wm2 preflight job}
test -f "$root/baselines.json"
preflight_status=$(sacct -X -nP -j "$preflight_job" --format=State,ExitCode)
if [[ "$preflight_status" != 'COMPLETED|0:0' ]]; then
    printf 'wm2 preflight is not successful: %s\n' "$preflight_status" >&2
    exit 1
fi
mkdir -p "$root/logs"
records="$root/submission_hpc.csv"
touch "$records"
common=(--parsable -A YOUR_SLURM_ACCOUNT -q high -p C064M0256G -N1 -n1 -c64
    -t5-00:00:00 --requeue --open-mode=append)

submit() {
    local stage=$1 job
    shift
    job=$(awk -F, -v key="$stage" '$1 == key {print $2}' "$records")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@" -J "qwen3-$stage" \
            -o "$root/logs/${stage}_%A_%a.out" slurm/multimodel_hpc.sh "$stage" "$root") || return $?
        printf '%s,%s\n' "$stage" "$job" >> "$records"
    fi
    printf '%s\n' "$job"
}

# 已完成的预检可能已从控制器移除；以 sacct 验证成功后提交，不依赖过期作业号。
submit train --array=6-11%6 >/dev/null
bifocal=$(submit bifocal --array=0-3%4)
submit select --dependency="afterok:$bifocal" >/dev/null
# 最终报告等待博雅 A/B 与 wm2 C/D 汇合后单独提交，不跨集群伪造 Slurm 依赖。
cat "$records"
