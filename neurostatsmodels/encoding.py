"""Stimulus-encoding models and moment-based estimators (STA, STC).

Used by tutorial S2 (``marimo/s02_sta_stc``); the GLM tutorials (S3, S4) build
on the same stimulus and design-matrix helpers.

Conventions
-----------
- Time is discretized into bins of width ``dt`` (s).
- ``stimulus`` is a 1D array ``s[t]`` (unitless, typically zero mean, unit variance).
- The *design matrix* ``X`` has one row per time bin; row ``t`` holds the ``D``
  most recent stimulus values ``[s[t], s[t-1], ..., s[t-D+1]]``. A temporal filter
  ``k`` (length ``D``) acts as ``X @ k``, so ``k[j]`` weights the stimulus ``j`` bins
  in the past.
- ``counts[t]`` is the number of spikes in bin ``t``.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# ---------------------------------------------------------------------------
# Stimuli and filters
# ---------------------------------------------------------------------------


def make_temporal_filter(n_lags, dt, tau=0.04, period=0.12, phase="sin"):
    """Damped oscillation ``exp(-t/tau) * sin(2 pi t / period)``, unit norm.

    A common shape for temporal receptive fields: positive lobe followed by a
    negative lobe (or vice versa). ``phase="cos"`` gives the quadrature partner.
    ``tau`` and ``period`` are in seconds.
    """
    lags = np.arange(n_lags) * dt
    osc = np.sin if phase == "sin" else np.cos
    k = np.exp(-lags / tau) * osc(2.0 * np.pi * lags / period)
    return k / np.linalg.norm(k)


def make_stimulus(n_bins, rng, kind="gaussian", rho=0.8):
    """Zero-mean, unit-variance stimulus sequences of several kinds.

    - ``"gaussian"``: independent standard normal values (Gaussian white noise).
    - ``"correlated"``: Gaussian AR(1) noise with lag-one correlation ``rho``
      (smooth, like natural signals).
    - ``"skewed"``: independent, centred exponential values (non-Gaussian).
    - ``"binary"``: independent +1/-1 values (common flicker stimulus).
    """
    if kind == "gaussian":
        return rng.standard_normal(n_bins)
    if kind == "correlated":
        e = rng.standard_normal(n_bins)
        s = np.empty(n_bins)
        s[0] = e[0]
        scale = np.sqrt(1.0 - rho**2)
        for t in range(1, n_bins):
            s[t] = rho * s[t - 1] + scale * e[t]
        return s
    if kind == "skewed":
        return rng.exponential(1.0, n_bins) - 1.0
    if kind == "binary":
        return rng.choice([-1.0, 1.0], size=n_bins)
    raise ValueError(f"unknown stimulus kind {kind!r}")


def lagged_design(stimulus, n_lags):
    """Design matrix of the ``n_lags`` most recent stimulus values per bin.

    Returns an array of shape ``(len(stimulus) - n_lags + 1, n_lags)``. Row ``i``
    corresponds to time bin ``t = i + n_lags - 1`` and holds
    ``[s[t], s[t-1], ..., s[t-n_lags+1]]``.
    """
    return sliding_window_view(np.asarray(stimulus, dtype=float), n_lags)[:, ::-1]


# ---------------------------------------------------------------------------
# Linear-nonlinear-Poisson (LNP) model
# ---------------------------------------------------------------------------


def nonlinearity(name, gain=20.0):
    """Named static nonlinearities ``f(u)`` returning rates in Hz.

    - ``"exponential"``: ``gain * exp(u)``.
    - ``"threshold"``: ``3 * gain * max(u - 0.5, 0)^2`` (silent below threshold).
    - ``"energy"``: ``gain * u^2``, symmetric, so positive and negative
      projections drive the neuron equally.
    """
    if name == "exponential":
        return lambda u: gain * np.exp(u)
    if name == "threshold":
        return lambda u: 3.0 * gain * np.clip(u - 0.5, 0.0, None) ** 2
    if name == "energy":
        return lambda u: gain * u**2
    raise ValueError(f"unknown nonlinearity {name!r}")


def simulate_lnp_counts(rate, dt, rng):
    """Poisson spike counts per bin for rate ``rate`` (Hz) and bin width ``dt``."""
    return rng.poisson(np.asarray(rate) * dt)


# ---------------------------------------------------------------------------
# Moment-based estimators
# ---------------------------------------------------------------------------


def spike_triggered_average(X, counts):
    """STA: the mean stimulus history preceding a spike, minus the overall mean.

    ``sum_t counts[t] * X[t] / sum_t counts[t] - mean_t X[t]``. Subtracting the raw
    stimulus mean makes the STA zero for a neuron that ignores the stimulus.
    """
    n = counts.sum()
    if n == 0:
        return np.zeros(X.shape[1])
    return counts @ X / n - X.mean(axis=0)


def whitened_sta(X, counts, ridge=0.0):
    """STA corrected for stimulus correlations: ``(C + ridge I)^{-1} STA``.

    ``C`` is the stimulus covariance. For Gaussian stimuli the plain STA is
    proportional to ``C k``, so multiplying by ``C^{-1}`` undoes the blurring.
    ``ridge`` (>= 0) stabilizes the inverse when ``C`` is poorly conditioned (see
    S4, regularization).
    """
    C = np.cov(X, rowvar=False)
    sta = spike_triggered_average(X, counts)
    return np.linalg.solve(C + ridge * np.eye(C.shape[0]), sta)


def spike_triggered_covariance(X, counts):
    """Eigen-decomposition of ``STC - C``.

    ``STC`` is the covariance of the spike-triggered stimuli (each stimulus
    history weighted by its spike count, centred on the STA). ``C`` is the raw
    stimulus covariance. Directions in which spiking *increases* stimulus
    variance (e.g. a symmetric "energy" neuron) have positive eigenvalues;
    directions that *suppress* variance have negative ones.

    Returns ``(eigenvalues, eigenvectors)`` sorted by decreasing absolute value;
    eigenvectors are columns.
    """
    n = counts.sum()
    mean = X.mean(axis=0)
    Xc = X - mean
    sta = spike_triggered_average(X, counts)
    stc = (Xc.T * counts) @ Xc / max(n, 1) - np.outer(sta, sta)
    C = np.cov(X, rowvar=False)
    w, V = np.linalg.eigh(stc - C)
    order = np.argsort(-np.abs(w))
    return w[order], V[:, order]


def stc_null_eigenvalues(X, counts, rng, n_shuffles=20):
    """Largest absolute ``STC - C`` eigenvalue for time-shifted spike trains.

    Circularly shifting the spike counts relative to the stimulus destroys any
    stimulus dependence but keeps the spike count and its statistics. The spread
    of these values shows how large an eigenvalue must be to count as real.
    Returns an array of length ``n_shuffles``.
    """
    n_bins = counts.size
    out = np.empty(n_shuffles)
    for i in range(n_shuffles):
        shift = rng.integers(n_bins // 10, n_bins - n_bins // 10)
        w, _ = spike_triggered_covariance(X, np.roll(counts, shift))
        out[i] = np.abs(w[0])
    return out


def estimate_nonlinearity(projection, counts, dt, n_bins=25):
    """Histogram-ratio estimate of ``f`` along one filter direction.

    For each bin of the projected stimulus ``u = X @ k``, the estimate is the
    spike count divided by the time spent in that bin (Hz). Returns
    ``(bin_centers, rate, occupancy)``; ``rate`` is NaN for empty bins.
    """
    edges = np.quantile(projection, np.linspace(0.005, 0.995, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, projection, side="right") - 1, 0, n_bins - 1)
    occupancy = np.bincount(idx, minlength=n_bins)
    spikes = np.bincount(idx, weights=counts, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(occupancy > 0, spikes / (occupancy * dt), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), rate, occupancy


# ---------------------------------------------------------------------------
# Comparing estimates with ground truth
# ---------------------------------------------------------------------------


def filter_alignment(estimate, true_filter):
    """Absolute cosine similarity between two filters (1 = same shape)."""
    denom = np.linalg.norm(estimate) * np.linalg.norm(true_filter)
    return float(abs(estimate @ true_filter) / denom) if denom > 0 else 0.0


def subspace_alignment(basis, true_filters):
    """Fraction of each true filter's norm lying in the span of ``basis`` columns.

    1 means the filter lies entirely in the recovered subspace. Use this for STC,
    where only the subspace (not the individual axes) is identifiable.
    """
    Q, _ = np.linalg.qr(basis)
    return [float(np.linalg.norm(Q.T @ k) / np.linalg.norm(k)) for k in true_filters]


def align_to_subspace(basis, true_filter):
    """Best approximation of ``true_filter`` inside the span of ``basis`` (for plotting)."""
    Q, _ = np.linalg.qr(basis)
    return Q @ (Q.T @ true_filter)
