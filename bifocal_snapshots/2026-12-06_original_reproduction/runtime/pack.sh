#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO/.boya-venv/bin/python -u pack_results.py
