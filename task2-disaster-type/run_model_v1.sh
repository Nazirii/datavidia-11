#!/bin/bash
# Waits for the feature chain, then builds and validates submission v1 (settings fixed beforehand).
cd "$(dirname "$0")"
until grep -q ALL_DONE logs/chain.log 2>/dev/null; do
  grep -q -E "Traceback" logs/dino_lvd.log logs/dino_sat.log logs/pixel.log logs/features.log 2>/dev/null && { echo CHAIN_FAILED; exit 1; }
  sleep 10
done
.venv/bin/python -I src/run_model.py sub_v1 --clusters 24,32,40,48 > logs/model_v1.log 2>&1 && \
.venv/bin/python -I src/validate_submission.py submissions/sub_v1.csv >> logs/model_v1.log 2>&1
echo "model exit=$?"; grep -v -i warn logs/model_v1.log | tail -25
