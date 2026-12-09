"""Performance models used by make_figures.py: Amdahl's law fit and Karp-Flatt.

    S(p) = 1 / (s + (1 - s) / p)                 Amdahl, s = serial fraction
    e(p) = (1/S(p) - 1/p) / (1 - 1/p)            Karp-Flatt, p > 1

If e(p) stays flat as p grows, the loss of speedup is explained by a fixed
serial part. If e(p) grows with p, something that grows with the number of
workers (start-up, scheduling, gathering results, memory bandwidth, shared
cores) is eating the speedup: overhead, not serial code.
"""
import numpy as np
from scipy.optimize import curve_fit


def amdahl_speedup(p, s):
    p = np.asarray(p, dtype=float)
    return 1.0 / (s + (1.0 - s) / p)


def fit_amdahl(workers, speedup):
    """Least-squares fit of the serial fraction s in [0, 1].

    Returns (s, standard error of s). Points with p = 1 carry no information
    about s (S(1) = 1 for every s), but they do not hurt the fit."""
    workers = np.asarray(workers, dtype=float)
    speedup = np.asarray(speedup, dtype=float)
    (s,), cov = curve_fit(amdahl_speedup, workers, speedup, p0=[0.01],
                          bounds=(0.0, 1.0))
    return float(s), float(np.sqrt(np.diag(cov))[0])


def karp_flatt(p, speedup):
    """Experimentally determined serial fraction e(p); NaN at p = 1."""
    p = np.asarray(p, dtype=float)
    speedup = np.asarray(speedup, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)
    return np.where(p > 1, e, np.nan)


def amdahl_limit(s):
    """Maximum speedup with infinitely many workers."""
    return np.inf if s == 0 else 1.0 / s


if __name__ == "__main__":
    # Self-check: recover a known serial fraction from exact Amdahl data.
    p = np.array([1, 2, 4, 8, 16, 32])
    s_true = 0.034
    s_fit, _ = fit_amdahl(p, amdahl_speedup(p, s_true))
    assert abs(s_fit - s_true) < 1e-6, s_fit
    e = karp_flatt(p, amdahl_speedup(p, s_true))
    assert np.allclose(e[1:], s_true), e
    # The plan's example: 15.7x at 32 workers implies s of about 3.4%.
    print(f"OK amdahl: fit s={s_fit:.4f}; 15.7x at p=32 -> "
          f"Karp-Flatt e={float(karp_flatt(32, 15.7)):.3%}")
