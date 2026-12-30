#!/usr/bin/env bash
# 在博雅 headnode01 提交两档采样作业，以及依赖两个完整训练数组的泛化测试。
# 本轮只提交 64 路 A/B/C/D 四个数组。两分区各两组，组内三个 seed 依次运行。
# 平台短测后，博雅只提交 A/B。C/D 和最终泛化由 submit_grid196_hpc.sh 提交。
# 本轮 B/seed1、2 已通过 Slurm 调整到 HGX，接替先完成的 A seed。
# 当前 B 已整体迁到 HPC，博雅只提交 A；HPC 提交入口负责 B/C/D。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?experiment directory with preflight_jobs.csv}
dependencies=$(cut -d, -f2 "$root/preflight_jobs.csv" | paste -sd: -)
test -n "$dependencies"
records="$root/submission.csv"
touch "$records"
common=(--parsable -A lab-8-3090 --exclude=node003 -N1 -n1 -c64 --mem=80G \
    -t 3-00:00:00 --requeue --open-mode=append)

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

retained=$(awk -F, '$1 == "retained_A_seed0" {print $2}' "$records")
a_tasks=(--array=0-2%2 --dependency="afterok:$dependencies")
if [[ -n "$retained" ]]; then
    a_tasks=(--array=1-2%2 --dependency="afterok:$dependencies")
fi
submit train_A -p IAI_SLURM_HGX --qos=8gpu-hgx "${a_tasks[@]}" \
    -J g196-A -o "$root/logs/trainA_%A_%a.out" slurm/grid196_boya.sh train "$root" A >/dev/null
cat "$records"
