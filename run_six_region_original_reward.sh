#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/ADProgModel"

export PYTHON=/homes/wz2923/miniforge3/envs/adprog-legacy/bin/python
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"

for split in 0 1 2 3 4
do
    out="output/six_region_scaled_graph_original_reward_lambda1.0_split${split}_seed1"

    if [ -f "$out/metrics.csv" ]; then
        echo "Already completed: $out — skipping."
        continue
    fi

    if [ -e "$out" ]; then
        echo "ERROR: Incomplete output directory exists: $out"
        exit 1
    fi

    echo
    echo "=============================================="
    echo "SIX-REGION ORIGINAL REWARD | FOLD $split"
    echo "=============================================="

    "$PYTHON" \
        src/trainer/train_six_region_scaled_graph_original_reward.py \
        --split-id "$split" \
        --seed 1 \
        --epochs 1000 \
        --batch-size 1000 \
        --network 32 \
        --horizon 11 \
        --gamma 1 \
        --action-limit 2 \
        --w-lambda 1 \
        --energy-model inverse \
        --output "$out"
done

echo "ALL FIVE ORIGINAL-REWARD FOLDS COMPLETED."
