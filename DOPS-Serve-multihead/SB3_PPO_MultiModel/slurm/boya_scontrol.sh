#!/usr/bin/env bash
# 部分博雅节点仅有 readline 8。将登录节点 /lib64 下的 libreadline.so.7、
# libhistory.so.7 复制到项目 .boya-slurm-libs/，只为 scontrol 补充库路径。
set -euo pipefail
libdir="$(dirname "$0")/../.boya-slurm-libs"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec scontrol "$@"
