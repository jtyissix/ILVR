#!/bin/bash
set -e

if [ "$#" -ne 0 ]; then
    echo "Usage: bash scripts/v2/launch_from_sft2_skip_nonfinite.sh (no arguments)" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Reuse the completed original SFT1; submit only SFT2 and SFT3.
JOB2_RESULT=$(sbatch --parsable sft2_skip_nonfinite)
JOB2=${JOB2_RESULT%%;*}
JOB3=$(sbatch --parsable --dependency=afterok:"$JOB2" sft3_skip_nonfinite)

echo "All jobs submitted! (v2 original, skip nonfinite SFT2 windows)"
echo "Train2: $JOB2_RESULT"
echo "Train3: $JOB3 (afterok:$JOB2)"
