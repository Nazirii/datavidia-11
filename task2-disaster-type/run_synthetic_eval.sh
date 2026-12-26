#!/bin/bash
# Run the unchanged pipeline on the labelled synthetic check set.
set -e
cd "$(dirname "$0")"
export ARKAV_DATA="$PWD/data/synthetic" ARKAV_ART="$PWD/artifacts_syn" ARKAV_REF="$PWD/artifacts"
mkdir -p artifacts_syn
PY=".venv/bin/python -I"
$PY src/run_registration.py            > logs/syn_reg.log 2>&1
cp artifacts_syn/registration.npz artifacts_syn/registration_first.npz
$PY src/retry_registration.py full 768 16 clahe >> logs/syn_reg.log 2>&1
$PY src/extract_landcover.py           > logs/syn_landcover.log 2>&1
$PY src/extract_dino.py lvd            > logs/syn_dino.log 2>&1
$PY src/extract_dino.py sat           >> logs/syn_dino.log 2>&1
$PY src/extract_pixel.py               > logs/syn_pixel.log 2>&1
$PY src/features.py                    > logs/syn_features.log 2>&1
echo SYN_DONE
