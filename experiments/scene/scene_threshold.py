"""Optional training-prevalence decision rule for NUS-Scene score matrices."""
import numpy as np


def thresholds(y, strength=.1):
    """Return one cutoff per task. Use only labels used to fit the predictor."""
    y = np.asarray(y)
    if (y.ndim != 2 or not y.size or np.iscomplexobj(y)
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected a nonempty binary training label matrix")
    if (not isinstance(strength, (float, int, np.number)) or np.iscomplexobj(strength)
            or not 0 <= strength <= .5):
        raise ValueError("Expected a real strength in [0, 0.5]")
    mu = y.mean(0, dtype=np.float64)
    skew = 1. - 2.*mu
    cut = .5 - .5*strength*skew**2/(1. + strength*skew)
    # Leave single-class tasks alone.
    return np.where((mu == 0.) | (mu == 1.), .5, cut)
