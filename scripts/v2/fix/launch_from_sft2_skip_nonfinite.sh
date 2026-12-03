#!/bin/bash
set -e

if [ "$#" -ne 1 ]; then
    echo "Usage: bash scripts/v2/fix/launch_from_sft2_skip_nonfinite.sh {retrained-sft1|reuse-sft1}" >&2
    exit 2
fi

case "$1" in
    retrained-sft1)
        SFT2_SCRIPT=sft2_retrained_sft1_skip_nonfinite
        SFT3_SCRIPT=sft3_retrained_sft1_skip_nonfinite
        ;;
    reuse-sft1)
        SFT2_SCRIPT=sft2_reuse_sft1_skip_nonfinite
        SFT3_SCRIPT=sft3_reuse_sft1_skip_nonfinite
        ;;
    *)
        echo "Unknown variant: $1 (expected retrained-sft1 or reuse-sft1)" >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Both variants reuse an existing SFT1 export; neither submits SFT1 again.
JOB2_RESULT=$(sbatch --parsable "$SFT2_SCRIPT")
JOB2=${JOB2_RESULT%%;*}
JOB3=$(sbatch --parsable --dependency=afterok:"$JOB2" "$SFT3_SCRIPT")

echo "All jobs submitted! (v2 fix, $1, skip nonfinite SFT2 windows)"
echo "Train2: $JOB2_RESULT"
echo "Train3: $JOB3 (afterok:$JOB2)"
