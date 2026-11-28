#!/bin/bash
set -e

if [ "$#" -ne 0 ]; then
    echo "Usage: bash scripts/v3/launch.sh (no arguments)" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# 提交第一个训练任务
#JOB1=$(sbatch --parsable sft1)

# 第一个任务成功后，运行第二个
#JOB2=$(sbatch --parsable \
#    --dependency=afterok:$JOB1 \
#    sft2)
JOB2=$(sbatch --parsable sft2)
# 第二个任务成功后，运行第三个
JOB3=$(sbatch --parsable \
    --dependency=afterok:$JOB2 \
    sft3)

echo "All jobs submitted!"
#echo "Train1: $JOB1"
echo "Train2: $JOB2 (afterok:$JOB1)"
echo "Train3: $JOB3 (afterok:$JOB2)"
