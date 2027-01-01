"""Distance helper from the earlier COACH420 batched detector."""

import numpy as np


def compute_euc_dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
