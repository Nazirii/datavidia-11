"""Soft pseudo-labels for self-training: the team's base submission smoothed over location clusters."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import ART, CLASSES, sample_ids
from smooth import location_runs, smooth

ids = sample_ids()
base = pd.read_csv(sys.argv[1]).set_index("Id").loc[ids].Phenomenon.to_numpy()
onehot = np.eye(len(CLASSES))[[CLASSES.index(v) for v in base]]
probs = smooth(onehot, location_runs(), self_weight=0.15, balance=0.25)
np.savez(ART / "beta_soft.npz", ids=np.array(ids), probs=probs.astype(np.float32))
print("saved", pd.Series(np.array(CLASSES)[probs.argmax(1)]).value_counts().to_dict())
