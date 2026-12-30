#!/usr/bin/env bash
# 在博雅 headnode01 下载官方原始数据；计算节点不访问外网。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
path=data/AzureLLMInferenceTrace_code_1week.csv
url=https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv
if [[ ! -f "$path" ]]; then
    curl --fail --location --retry 3 --continue-at - --output "$path.partial" "$url"
    test "$(wc -c < "$path.partial")" -eq 691989454
    mv "$path.partial" "$path"
fi
test "$(wc -c < "$path")" -eq 691989454
printf '%s\n' "$url" 'License: CC-BY; cite Stojkovic et al., DynamoLLM, HPCA 2025.' > data/AzureLLMInferenceTrace_code_1week.source.txt
