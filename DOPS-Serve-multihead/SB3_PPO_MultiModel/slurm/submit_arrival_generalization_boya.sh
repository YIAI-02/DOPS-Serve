#!/usr/bin/env bash
# 跨集群完成记录由本地协调入口写入；Slurm 依赖链只负责博雅上的后续阶段。
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?completed training root}
out=${2:?new generalization output}
variants=${3:-ABCD}
if [[ "$variants" == reference ]]; then
    source=${4:?frozen arrival reference directory}
    test -s "$root/bifocal_params.json"
    test -f "$root/smoke/part_000/complete.json"
    test -s "$source/shapes.json"
    test -s "$source/config.json"
    test ! -e "$out"
    mkdir -p "$root/logs/arrival_reference"
    records="$root/arrival_reference_jobs.csv"
    common=(--parsable -A lab-8-3090 -p IAI_SLURM_HGX --qos=8gpu-hgx --exclude=node003,hgx002 -N1 -n1 -t3-00:00:00)
    submit_reference() {
        local stage=$1 job
        shift
        job=$(sbatch "${common[@]}" "$@" -J "bifocal-arrival-$stage" \
            -o "$root/logs/arrival_reference/${stage}_%A_%a.out" \
            slurm/arrival_generalization_boya.sh "$stage" "$root" "$out" "$source")
        printf '%s,%s\n' "$stage" "$job" >> "$records"
        printf '%s\n' "$job"
    }
    prepare=$(submit_reference prepare-reference -c1 --mem=16G)
    profiles=$(submit_reference reference -c64 --mem=80G --dependency="afterok:$prepare")
    submit_reference report -c1 --mem=8G --dependency="afterok:$profiles" >/dev/null
    cat "$records"
    exit 0
fi
case "$variants" in
    ABCD) suffix=; last_index=6 ;;
    AB) suffix=_AB; last_index=4 ;;
    *) printf 'Unknown variants: %s\n' "$variants" >&2; exit 2 ;;
esac
test -f "$root/training_completion${suffix}.json"
test -s data/AzureLLMInferenceTrace_code_1week.csv
test -s data/BurstGPT_without_fails_1.csv
records="$root/arrival_generalization${suffix}_jobs.csv"
mkdir -p "$root/logs/arrival${suffix}"
touch "$records"
common=(--parsable -A lab-8-3090 -p IAI_SLURM_HGX --qos=8gpu-hgx --exclude=node003,hgx002 -N1 -n1 -t3-00:00:00)
submit() {
    local stage=$1 job
    shift
    job=$(awk -F, -v key="$stage" '$1 == key {print $2}' "$records")
    if [[ -z "$job" ]]; then
        job=$(sbatch "${common[@]}" "$@" -J "qwen3-arrival${suffix}-$stage" \
            -o "$root/logs/arrival${suffix}/${stage}_%A_%a.out" slurm/arrival_generalization_boya.sh "$stage" "$root" "$out" "$variants")
        printf '%s,%s\n' "$stage" "$job" >> "$records"
    fi
    printf '%s\n' "$job"
}
prepare=$(submit prepare -c1 --mem=16G)
calibrate=$(submit calibrate -c64 --mem=80G --dependency="afterok:$prepare")
build=$(submit build -c1 --mem=8G --dependency="afterok:$calibrate")
npu=$(submit all_npu -c64 --mem=80G --dependency="afterok:$build")
profiles=$(submit profile -c64 --mem=80G --array="0-$last_index%2" --dependency="afterok:$npu")
submit report -c1 --mem=8G --dependency="afterok:$profiles" >/dev/null
cat "$records"
