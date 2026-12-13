"""Small statistical kernels whose exact conventions are part of the method."""

from __future__ import annotations

import numpy as np


def empirical_return_level(
    values: np.ndarray, n_years: int, return_period: int
) -> float:
    """Return the registered discrete-rank empirical return level.

    The method uses rank ``floor(n_years / return_period)`` in descending
    order, with no interpolation or plotting-position adjustment. It returns
    NaN when the catalogue is too short for the requested return period.
    """
    if n_years < 1:
        raise ValueError("n_years must be positive")
    if return_period < 1:
        raise ValueError("return_period must be positive")
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    rank = int(n_years // return_period)
    if rank < 1 or len(data) < rank:
        return np.nan
    kth = len(data) - rank
    return float(np.partition(data, kth)[kth])
