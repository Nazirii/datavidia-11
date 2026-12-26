"""Shared paths and helpers for the Datavidia 11.0 Task 2 pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fenomena" / "Task-2"
# ARKAV_DATA / ARKAV_ART redirect the whole pipeline to another dataset (used for the synthetic check set).
IMG_DIR = Path(os.environ["ARKAV_DATA"]) / "Fenomena" if "ARKAV_DATA" in os.environ else DATA / "Fenomena"
SAMPLE_SUB = (Path(os.environ["ARKAV_DATA"]) if "ARKAV_DATA" in os.environ else DATA) / "sample_submission.csv"
ART = Path(os.environ["ARKAV_ART"]) if "ARKAV_ART" in os.environ else ROOT / "artifacts"
SUBS = ROOT / "submissions"
FIG = ROOT / "writeup" / "figures"
LOGS = ROOT / "logs"

CLASSES = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]

SEED = 42


def sample_ids():
    """Ids in the order of sample_submission.csv (the only order we ever use)."""
    import pandas as pd

    return pd.read_csv(SAMPLE_SUB)["Id"].tolist()


def pair_paths(sample_id):
    d = IMG_DIR / sample_id
    return d / "pre.jpg", d / "post.jpg"
