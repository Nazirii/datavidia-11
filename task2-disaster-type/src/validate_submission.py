"""Check a submission file against the competition format. Usage: validate_submission.py FILE.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import CLASSES, SAMPLE_SUB


def validate(path):
    sub = pd.read_csv(path)
    ref = pd.read_csv(SAMPLE_SUB)
    problems = []
    if list(sub.columns) != ["Id", "Phenomenon"]:
        problems.append(f"columns must be Id,Phenomenon (got {list(sub.columns)})")
    if len(sub) != len(ref):
        problems.append(f"rows {len(sub)} != {len(ref)}")
    if sub["Id"].duplicated().any():
        problems.append("duplicated Id")
    if set(sub["Id"]) != set(ref["Id"]):
        problems.append("Id set differs from sample_submission")
    bad = set(sub["Phenomenon"]) - set(CLASSES)
    if bad:
        problems.append(f"unknown labels {bad}")
    if problems:
        raise SystemExit("INVALID: " + "; ".join(problems))
    print(f"VALID: {len(sub)} rows, class counts {sub['Phenomenon'].value_counts().to_dict()}")


if __name__ == "__main__":
    validate(sys.argv[1])
