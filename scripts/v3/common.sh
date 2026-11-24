#!/usr/bin/env bash
# Shared setup, sourced by both the submitter and each allocated job.
set -euo pipefail
export ILVR_ROOT="${ILVR_ROOT:-/home/fit/renjujty/jty/ilvr-train/ILVR}"
cd -- "$ILVR_ROOT"
CONDA_SH="${ILVR_CONDA_SH:-/home/fit/renjujty/WORK/anaconda3/etc/profile.d/conda.sh}"
[[ -f "$CONDA_SH" ]] || { echo "Conda activation file missing: $CONDA_SH" >&2; exit 2; }
set +u
source "$CONDA_SH"
conda activate "${ILVR_CONDA_ENV:-ilvr}"
set -u
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ILVR_ROOT/transformers/src:$ILVR_ROOT${PYTHONPATH:+:$PYTHONPATH}"
