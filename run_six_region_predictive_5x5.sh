#!/bin/bash
set -u

PYTHON="/homes/wz2923/miniforge3/envs/adprog-legacy/bin/python"
TRAINER="src/trainer/train_six_region_scaled_graph.py"
ROOT="output/six_region_predictive_5fold_5seed"

mkdir -p "$ROOT/logs"

FAILED=0
COMPLETED=0

for SEED in 0 1 2 3 4; do
    for FOLD in 0 1 2 3 4; do

        OUT="$ROOT/fold${FOLD}_seed${SEED}"
        LOG="$ROOT/logs/fold${FOLD}_seed${SEED}.log"

        mkdir -p "$OUT"

        if [[ -s "$OUT/metrics.csv" \
          && -s "$OUT/six_region_test_predictions.csv" \
          && -s "$OUT/six_region_train_predictions.csv" \
          && -s "$OUT/six_region_valid_predictions.csv" ]]; then
            echo "SKIPPING completed fold=$FOLD seed=$SEED"
            continue
        fi

        echo "========================================"
        echo "STARTING fold=$FOLD seed=$SEED"
        echo "Output: $OUT"
        echo "========================================"

        if "$PYTHON" -u "$TRAINER" \
            --split-id "$FOLD" \
            --seed "$SEED" \
            --score MMSE \
            --epochs 1000 \
            --batch-size 1000 \
            --network 32 \
            --horizon 11 \
            --gamma 1.0 \
            --action-limit 2.0 \
            --w-lambda 1.0 \
            --energy-model inverse \
            --output "$OUT" \
            > "$LOG" 2>&1; then

            if [[ -s "$OUT/metrics.csv" \
              && -s "$OUT/six_region_test_predictions.csv" \
              && -s "$OUT/six_region_train_predictions.csv" \
              && -s "$OUT/six_region_valid_predictions.csv" ]]; then
                echo "COMPLETED fold=$FOLD seed=$SEED"
                COMPLETED=$((COMPLETED + 1))
            else
                echo "FAILED: expected output files missing for fold=$FOLD seed=$SEED"
                FAILED=$((FAILED + 1))
            fi
        else
            echo "FAILED fold=$FOLD seed=$SEED"
            FAILED=$((FAILED + 1))
        fi
    done
done

echo "========================================"
echo "EXPERIMENT FINISHED"
echo "Newly completed: $COMPLETED"
echo "Failed: $FAILED"
echo "Output: $ROOT"
echo "========================================"
