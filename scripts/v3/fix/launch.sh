#!/bin/bash
set -e

if [ "$#" -ne 0 ]; then
    echo "Usage: bash scripts/v3/fix/launch.sh (no arguments)" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

#JOB1=$(sbatch --parsable sft1)
#JOB2=$(sbatch --parsable --dependency=afterok:"$JOB1" sft2)
JOB2=$(sbatch --parsable  sft2)
JOB3=$(sbatch --parsable --dependency=afterok:"$JOB2" sft3)

echo "All jobs submitted!"

echo "Train2: $JOB2 (afterok:$JOB1)"
echo "Train3: $JOB3 (afterok:$JOB2)"
