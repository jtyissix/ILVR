#!/bin/bash
set -e

if [ "$#" -ne 0 ]; then
    echo "Usage: bash scripts/v3/fix/launch_from_sft2.sh (no arguments)" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

JOB2=$(sbatch --parsable sft2_reuse_sft1)
JOB3=$(sbatch --parsable --dependency=afterok:"$JOB2" sft3_reuse_sft1)

echo "All jobs submitted!"
echo "Train2: $JOB2"
echo "Train3: $JOB3 (afterok:$JOB2)"
