#!/usr/bin/env bash
# 历史调度记录如下；旧泛化及 final 自动提交已撤销，当前入口仅提交训练。
# C/D 六个 seed 分别分配 64 CPU；A/B 结果同步后释放最终泛化作业。
# B 已整体迁移到 HPC，seed0 从原生检查点续训；最终作业仅等待博雅 A 的结果汇合。
# 博雅入口故障后，A 按用户授权在 HPC 重训；全部四组依赖由 HPC 调度。
# A/B 追加到累计 360 轮时使用第二参数 extend；最终依赖采用续训数组。
# 再追加到累计 540 轮使用 extend540；所有入口优先等待最新续训数组。
# C/D 各 seed 续训到至少 100 万步使用 extend100w，保留上一轮已完成的最终泛化。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?experiment directory with baselines.json}
mode=${2:-train}
mkdir -p "$root/logs"
records="$root/submission.csv"
touch "$records"
common=(--parsable -A YOUR_SLURM_ACCOUNT -q high -p C064M0256G -N1 -n1 -c64
    -t 5-00:00:00 --requeue --open-mode=append)

submit() {
    local stage=$1 job
    shift
    job=$(awk -F, -v key="$stage" '$1 == key {print $2}' "$records")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@") || return $?
        printf '%s,%s\n' "$stage" "$job" >> "$records"
    fi
    printf '%s\n' "$job"
}

if [[ "$mode" == extend100w ]]; then
    c=$(submit extend100w_C --array=0-2%3 -J g196-C64-100w -o "$root/logs/extend100wC_%A_%a.out" \
        slurm/grid196_hpc.sh extend100w "$root" C)
    d=$(submit extend100w_D --array=0-2%3 -J g196-D64-100w -o "$root/logs/extend100wD_%A_%a.out" \
        slurm/grid196_hpc.sh extend100w "$root" D)
    cat "$records"
    exit 0
elif [[ "$mode" == extend || "$mode" == extend540 ]]; then
    a=$(submit "${mode}_A" --array=0-2%3 -J "g196-A64-$mode" -o "$root/logs/${mode}A_%A_%a.out" \
        slurm/grid196_hpc.sh "$mode" "$root" A)
    b=$(submit "${mode}_B" --array=0-2%3 -J "g196-B64-$mode" -o "$root/logs/${mode}B_%A_%a.out" \
        slurm/grid196_hpc.sh "$mode" "$root" B)
elif [[ "$mode" == train ]]; then
    a=$(awk -F, '$1 == "extend_A" {print $2}' "$records")
    b=$(awk -F, '$1 == "extend_B" {print $2}' "$records")
    if [[ -z "$a" ]]; then
        a=$(submit train_A --array=0-2%3 -J g196-A64 -o "$root/logs/trainA_%A_%a.out" \
            slurm/grid196_hpc.sh train "$root" A)
    fi
    if [[ -z "$b" ]]; then
        b=$(submit train_B --array=0-2%3 -J g196-B64 -o "$root/logs/trainB_%A_%a.out" \
            slurm/grid196_hpc.sh train "$root" B)
    fi
else
    printf 'Unknown mode %s\n' "$mode" >&2
    exit 2
fi
latest_a=$(awk -F, '$1 == "extend540_A" {print $2}' "$records")
latest_b=$(awk -F, '$1 == "extend540_B" {print $2}' "$records")
if [[ -n "$latest_a" ]]; then a=$latest_a; fi
if [[ -n "$latest_b" ]]; then b=$latest_b; fi
c=$(submit train_C --array=0-2%3 -J g196-C64 -o "$root/logs/trainC_%A_%a.out" \
    slurm/grid196_hpc.sh train "$root" C)
d=$(submit train_D --array=0-2%3 -J g196-D64 -o "$root/logs/trainD_%A_%a.out" \
    slurm/grid196_hpc.sh train "$root" D)
cat "$records"
