#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ILVR_ROOT="${ILVR_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
export ILVR_LOG_DIR="${ILVR_LOG_DIR:-$ILVR_ROOT/logs/v3}"
export SFT1_CONFIG="${SFT1_CONFIG:-$ILVR_ROOT/configs/sft_v3/sft1.json}"
export SFT2_CONFIG="${SFT2_CONFIG:-$ILVR_ROOT/configs/sft_v3/sft2.json}"
export SFT3_CONFIG="${SFT3_CONFIG:-$ILVR_ROOT/configs/sft_v3/sft3.json}"
cd -- "$ILVR_ROOT"

DRY_RUN=0
case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  --help|-h)
    echo 'Usage: bash scripts/v3/launch.sh [--dry-run]'
    echo 'Overrides: ILVR_ROOT, ILVR_LOG_DIR, ILVR_CONDA_SH, ILVR_CONDA_ENV, SFT1_CONFIG, SFT2_CONFIG, SFT3_CONFIG'
    exit 0 ;;
  '') ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Too many arguments' >&2; exit 2; fi
for file in "$SFT1_CONFIG" "$SFT2_CONFIG" "$SFT3_CONFIG" "$SCRIPT_DIR/sft1" "$SCRIPT_DIR/sft2" "$SCRIPT_DIR/sft3"; do
  [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 2; }
done

submit() {
  local stage="$1" dependency="${2:-}" result job
  local -a command=(sbatch --parsable --export=ALL --chdir="$ILVR_ROOT"
    --output="$ILVR_LOG_DIR/stdout.%j.${stage}_v3" --error="$ILVR_LOG_DIR/stderr.%j.${stage}_v3")
  if [[ -n "$dependency" ]]; then
    command+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
  fi
  command+=("$SCRIPT_DIR/$stage")
  if (( DRY_RUN )); then
    printf '%q ' "${command[@]}" >&2
    printf '\n' >&2
    printf 'DRY_%s\n' "$stage"
    return
  fi
  result=$("${command[@]}") || return $?
  job="${result%%;*}"
  [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid sbatch job ID: $result" >&2; return 2; }
  printf '%s\n' "$job"
}

if (( ! DRY_RUN )); then
  command -v sbatch >/dev/null || { echo 'sbatch is unavailable on this host' >&2; exit 2; }
  mkdir -p -- "$ILVR_LOG_DIR"
  source "$SCRIPT_DIR/common.sh"
  python -m sft_v3.pipeline check-chain --configs "$SFT1_CONFIG" "$SFT2_CONFIG" "$SFT3_CONFIG"
fi
JOB1=$(submit sft1)
echo "SFT1 v3: $JOB1"
if ! JOB2=$(submit sft2 "$JOB1"); then
  echo "SFT2 submission failed; SFT1 job $JOB1 is already submitted." >&2; exit 1
fi
echo "SFT2 v3: $JOB2 (afterok:$JOB1)"
if ! JOB3=$(submit sft3 "$JOB2"); then
  echo "SFT3 submission failed; SFT1=$JOB1 and SFT2=$JOB2 are already submitted." >&2; exit 1
fi
echo "SFT3 v3: $JOB3 (afterok:$JOB2)"
echo "Logs: $ILVR_LOG_DIR"
