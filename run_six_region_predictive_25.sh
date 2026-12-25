#!/bin/bash

set -e

PYTHON=/homes/wz2923/miniforge3/envs/adprog-legacy/bin/python
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH"

LOG="logs/six_region_predictive_25.log"

echo "Starting six-region predictive experiment"
echo "Folds: 0 1 2 3 4"
echo "Seeds: 0 1 2 3 4"
echo "Total runs: 25"
echo "Started: $(date)"
echo "----------------------------------------" | tee -a "$LOG"

for SPLIT in 0 1 2 3 4; do
    for SEED in 0 1 2 3 4; do

        OUTPUT="output/six_region_scaled_graph_predictive_1k_split${SPLIT}_seed${SEED}"

        echo "" | tee -a "$LOG"
        echo "========================================" | tee -a "$LOG"
        echo "FOLD ${SPLIT} | SEED ${SEED}" | tee -a "$LOG"
        echo "Output: ${OUTPUT}" | tee -a "$LOG"
        echo "Started: $(date)" | tee -a "$LOG"
        echo "========================================" | tee -a "$LOG"

        "$PYTHON" src/trainer/train_six_region_scaled_graph.py \
            --split-id "$SPLIT" \
            --seed "$SEED" \
            --epochs 1000 \
            --batch-size 1000 \
            --network 32 \
            --horizon 11 \
            --gamma 1 \
            --action-limit 2 \
            --w-lambda 4 \
            --energy-model inverse \
            --output "$OUTPUT" \
            2>&1 | tee -a "$LOG"

        echo "Completed fold ${SPLIT}, seed ${SEED}: $(date)" | tee -a "$LOG"

    done
done

echo "" | tee -a "$LOG"
echo "ALL 25 RUNS COMPLETED: $(date)" | tee -a "$LOG"
