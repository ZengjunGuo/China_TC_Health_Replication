"""Pure wind-exposure kernels shared with lightweight scientific tests."""

from __future__ import annotations

import numpy as np


def annual_max_wind(event_winds: np.ndarray) -> np.ndarray:
    """Return per-cell annual maximum wind from an event-by-cell matrix."""
    winds = np.asarray(event_winds, dtype=float)
    if winds.ndim != 2:
        raise ValueError("event_winds must be a two-dimensional event-by-cell matrix")
    if winds.shape[0] == 0:
        raise ValueError("event_winds must contain at least one event")
    if not np.isfinite(winds).all():
        raise ValueError("event_winds contains non-finite values")
    return winds.max(axis=0)


def threshold_exposure_components(
    population: np.ndarray,
    event_winds: np.ndarray,
    threshold: float,
) -> tuple[float, float, float]:
    """Return event-sum, largest-event and annual-union exposure.

    ``event_sum`` counts exposed population once per event, ``annual_max`` is
    the largest single-event total, and ``any_event`` counts each grid cell at
    most once during the year.
    """
    pop = np.asarray(population, dtype=float)
    winds = np.asarray(event_winds, dtype=float)
    if pop.ndim != 1:
        raise ValueError("population must be one-dimensional")
    if winds.ndim != 2 or winds.shape[1] != len(pop):
        raise ValueError(
            "event_winds must be an event-by-cell matrix aligned to population"
        )
    if (pop < 0).any() or not np.isfinite(pop).all():
        raise ValueError("population must be finite and non-negative")
    maxima = annual_max_wind(winds)
    event_totals = (winds >= threshold).astype(float) @ pop
    event_sum = float(event_totals.sum())
    largest_event = float(event_totals.max())
    any_event = float(pop[maxima >= threshold].sum())
    return event_sum, largest_event, any_event
