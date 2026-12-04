#!/usr/bin/env bash
# 原双集群实验说明，保留历史：
# 共用基线从博雅经 data 节点同步并核对后，在 wm2 login 提交 C/D 和 Bifocal。
# one-hot 在 wm2 独立生成基线，提交 ABCD × 三 seed 和训练内报告。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?new one-hot experiment directory}
preflight_job=${2:?completed wm2 preflight job}
preflight_status=$(sacct -X -nP -j "$preflight_job" --format=State,ExitCode)
if [[ "$preflight_status" != 'COMPLETED|0:0' ]]; then
    printf 'wm2 preflight is not successful: %s\n' "$preflight_status" >&2
    exit 1
fi
mkdir -p "$root/logs"
records="$root/submission_hpc.csv"
touch "$records"
common=(--parsable -A hpc2006191081 -q high -p C064M0256G -N1 -n1 --open-mode=append)

submit() {
    local stage=$1 job
    shift
    job=$(awk -F, -v key="$stage" '$1 == key {print $2}' "$records")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@" -J "onehot-$stage" \
            -o "$root/logs/${stage}_%A_%a.out" slurm/multimodel_hpc.sh "$stage" "$root") || return $?
        printf '%s,%s\n' "$stage" "$job" >> "$records"
    fi
    printf '%s\n' "$job"
}

# 已完成的预检可能已从控制器移除；以 sacct 验证成功后提交，不依赖过期作业号。
baseline=$(submit baselines -c64 -t1-00:00:00)
training=$(submit train -c64 -t5-00:00:00 --requeue --array=0-11%6 --dependency="afterok:$baseline")
submit report -c1 -t02:00:00 --dependency="afterok:$training" >/dev/null
# 以下为原双集群报告说明，保留历史；本轮已改为上述同集群训练内报告。
# 最终报告等待博雅 A/B 与 wm2 C/D 汇合后单独提交，不跨集群伪造 Slurm 依赖。
cat "$records"
