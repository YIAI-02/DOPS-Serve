#!/usr/bin/env bash
# 原双集群实验说明，保留历史：
# 共用基线从博雅经 data 节点同步并核对后，在 wm2 login 提交 C/D 和 Bifocal。
# one-hot 在 wm2 独立生成基线，提交 ABCD × 三 seed 和训练内报告。
# 每份策略独立 sbatch，不设置数组并发上限。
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
    local key=$1 stage=$2 job
    shift 2
    job=$(awk -F, -v key="$key" '$1 == key {print $2}' "$records")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@" -J "onehot-$key" \
            -o "$root/logs/${key}_%j.out" slurm/multimodel_hpc.sh "$stage" "$root") || return $?
        printf '%s,%s\n' "$key" "$job" >> "$records"
    fi
    printf '%s\n' "$job"
}

# 已完成的预检可能已从控制器移除；以 sacct 验证成功后提交，不依赖过期作业号。
baseline=$(submit baselines baselines -c64 -t1-00:00:00)
baseline_dependency="--dependency=afterok:$baseline"
# 已成功生成的共同基线可直接复用，避免依赖已从控制器移除的作业。
if [[ $(sacct -X -nP -j "$baseline" --format=State,ExitCode) == 'COMPLETED|0:0' ]]; then
    test -s "$root/baselines.json"
    baseline_dependency=""
fi
training_jobs=()
for variant in A B C D; do
    for seed in 0 1 2; do
        training_jobs+=("$(submit "train_${variant}_seed$seed" train -c64 -t5-00:00:00 --requeue \
            --export="ALL,PPO_VARIANT=$variant,PPO_SEED=$seed" ${baseline_dependency:+"$baseline_dependency"})")
    done
done
training_dependency=$(IFS=:; printf '%s' "${training_jobs[*]}")
submit report report -c1 -t02:00:00 --dependency="afterok:$training_dependency" >/dev/null
# 以下为原双集群报告说明，保留历史；本轮已改为上述同集群训练内报告。
# 最终报告等待博雅 A/B 与 wm2 C/D 汇合后单独提交，不跨集群伪造 Slurm 依赖。
cat "$records"
