#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/source:$PWD"
export MPLCONFIGDIR="$PWD/.mpl-cache"
python_cmd=/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO/.boya-venv/bin/python
"$python_cmd" -u experiment.py "${1:?}" "$PWD" --workers "${SLURM_CPUS_PER_TASK:-1}" --shard "${2:-0}"
