#!/bin/bash
# Feature extraction chain (run from project root). Each step logs to logs/<step>.log
set -e
cd "$(dirname "$0")"
PY=".venv/bin/python -I"
step() { echo "$(date +%H:%M:%S) start $1"; shift; "$@"; echo "$(date +%H:%M:%S) done"; }
step retry_reg   $PY src/retry_registration.py full 768 16 clahe > logs/retry_reg.log 2>&1
step landcover   $PY src/extract_landcover.py                  > logs/landcover.log 2>&1
step dino_lvd    $PY src/extract_dino.py lvd                   > logs/dino_lvd.log 2>&1
step dino_sat    $PY src/extract_dino.py sat                   > logs/dino_sat.log 2>&1
step pixel       $PY src/extract_pixel.py                      > logs/pixel.log 2>&1
step features    $PY src/features.py                           > logs/features.log 2>&1
echo ALL_DONE
