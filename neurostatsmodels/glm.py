"""Poisson generalized linear models (GLMs) for spike trains.

Used by tutorial S3 (``marimo/s03_poisson_glm``) and later by S4 (regularization),
S5 (decoding) and P24 (connectivity inference).

Model (discrete time, bin width ``dt`` seconds)::

    log lambda_i[t] = b_i + (k_i * s)[t] + sum_j (h_ij * n_j)[t - 1]
    n_i[t] ~ Poisson(lambda_i[t] * dt)

- ``s`` is the stimulus, ``k_i`` the stimulus filter of neuron ``i``.
- ``n_j`` are spike counts; ``h_ii`` is neuron ``i``'s spike-history filter and
  ``h_ij`` (``j != i``) are coupling filters. History terms only see bins strictly
  before ``t``.
- Filters are written as combinations of a few smooth *basis functions*
  (raised cosines), so a filter is ``basis @ weights``.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Basis functions and design matrices
# ---------------------------------------------------------------------------


def raised_cosine_basis(n_basis, n_lags, dt, first_peak, last_peak, stretch=0.01):
    """Log-stretched raised-cosine basis (Pillow et al., 2005, 2008).

    Each basis function is a bump ``0.5 * (1 + cos(phi))`` in the warped time
    ``log(t + stretch)``. Peaks are evenly spaced in warped time between
    ``first_peak`` and ``last_peak`` (seconds), so bumps are narrow at short lags
    (fine timing just after a spike) and wide at long lags.

    Returns an array of shape ``(n_lags, n_basis)``; row ``j`` is lag ``j * dt``.
    """
    t = np.arange(n_lags) * dt
    warp = lambda x: np.log(x + stretch)
    centers = np.linspace(warp(first_peak), warp(last_peak), n_basis)
    spacing = (centers[1] - centers[0]) if n_basis > 1 else 1.0
    phi = (warp(t)[:, None] - centers[None, :]) * np.pi / (2.0 * spacing)
    return np.where(np.abs(phi) < np.pi, 0.5 * (1.0 + np.cos(phi)), 0.0)


def convolve_basis(signal, basis, history=False):
    """Causal convolution of ``signal`` with each basis column.

    Column ``b`` of the result at bin ``t`` is ``sum_j basis[j, b] * signal[t - j]``
    (``history=False``, includes the current bin; use for stimuli) or
    ``sum_j basis[j, b] * signal[t - 1 - j]`` (``history=True``, excludes the
    current bin; use for spike counts so a spike cannot predict itself).
    """
    signal = np.asarray(signal, dtype=float)
    n = signal.size
    out = np.empty((n, basis.shape[1]))
    for b in range(basis.shape[1]):
        full = np.convolve(signal, basis[:, b])[:n]
        if history:
            full = np.concatenate([[0.0], full[:-1]])
        out[:, b] = full
    return out


def build_design(stimulus, counts, neuron, stim_basis, hist_basis, coupled=None):
    """Design matrix for one neuron: ``[1, stimulus terms, own history, couplings]``.

    ``counts`` has shape ``(n_neurons, n_bins)``. ``coupled`` lists the other
    neurons whose history enters the model (default: none). Returns ``X`` and a
    dict of column slices naming each block.
    """
    blocks = [np.ones((counts.shape[1], 1))]
    names = {"bias": slice(0, 1)}
    col = 1
    if stimulus is not None and stim_basis is not None:
        blocks.append(convolve_basis(stimulus, stim_basis))
        names["stim"] = slice(col, col + stim_basis.shape[1])
        col += stim_basis.shape[1]
    if hist_basis is not None:
        blocks.append(convolve_basis(counts[neuron], hist_basis, history=True))
        names["hist"] = slice(col, col + hist_basis.shape[1])
        col += hist_basis.shape[1]
    for j in coupled or []:
        blocks.append(convolve_basis(counts[j], hist_basis, history=True))
        names[f"couple_{j}"] = slice(col, col + hist_basis.shape[1])
        col += hist_basis.shape[1]
    return np.hstack(blocks), names


# ---------------------------------------------------------------------------
# Likelihood and fitting
# ---------------------------------------------------------------------------


def poisson_loglik(w, X, y, dt):
    """Poisson GLM log-likelihood (dropping the ``log y!`` constant).

    ``sum_t [ y_t * log(lambda_t dt) - lambda_t dt ]`` with ``lambda = exp(X w)``.
    This is the binned version of S1's point-process likelihood.
    """
    eta = X @ w
    return float(y @ (eta + np.log(dt)) - np.sum(np.exp(eta)) * dt)


def fit_poisson_glm(X, y, dt, l2=0.0, max_iter=50, tol=1e-8):
    """Maximum-likelihood (or ridge-penalized) Poisson GLM by Newton's method.

    The log-likelihood is concave in ``w`` (its Hessian
    ``-X^T diag(lambda dt) X`` is negative semi-definite), so Newton's method
    with a backtracking line search reaches the single global maximum.
    ``l2`` adds ``-0.5 * l2 * ||w[1:]||^2`` (the intercept is not penalized);
    see S4.

    Returns a dict with ``w``, ``cov`` (inverse negative Hessian: the
    approximate covariance of the estimate), ``loglik`` and ``n_iter``.
    """
    n_par = X.shape[1]
    P = l2 * np.eye(n_par)
    P[0, 0] = 0.0
    w = np.zeros(n_par)
    w[0] = np.log(max(y.mean(), 1e-12) / dt)

    def objective(w):
        return poisson_loglik(w, X, y, dt) - 0.5 * w @ P @ w

    f = objective(w)
    for it in range(max_iter):
        lam_dt = np.exp(X @ w) * dt
        grad = X.T @ (y - lam_dt) - P @ w
        H = (X.T * lam_dt) @ X + P
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            w_new = w + t * step
            f_new = objective(w_new)
            if f_new >= f - 1e-12 or t < 1e-6:
                break
            t *= 0.5
        converged = abs(f_new - f) < tol * (1 + abs(f))
        w, f = w_new, f_new
        if converged:
            break
    lam_dt = np.exp(X @ w) * dt
    H = (X.T * lam_dt) @ X + P
    return {"w": w, "cov": np.linalg.inv(H), "loglik": poisson_loglik(w, X, y, dt), "n_iter": it + 1}


def bits_per_spike(loglik_model, loglik_null, n_spikes):
    """Improvement over a constant-rate model, in bits per spike.

    ``(loglik_model - loglik_null) / (n_spikes * log 2)``. Positive means the model
    predicts the spikes better than a constant rate; compute it on held-out data.
    """
    return (loglik_model - loglik_null) / (max(n_spikes, 1) * np.log(2.0))


def null_loglik(y_test, rate_hz, dt):
    """Log-likelihood of a constant-rate Poisson model (rate in Hz)."""
    lam_dt = rate_hz * dt
    return float(y_test.sum() * np.log(lam_dt) - y_test.size * lam_dt)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_glm_network(stim_drive, bias, history_filters, dt, rng, max_rate=1000.0):
    """Simulate a network of coupled Poisson GLM neurons.

    Parameters
    ----------
    stim_drive : ndarray, shape (n_neurons, n_bins)
        Stimulus contribution ``(k_i * s)[t]`` (or any external input) to each
        neuron's log-rate.
    bias : ndarray, shape (n_neurons,)
        Baseline log-rates ``b_i`` (log Hz).
    history_filters : ndarray, shape (n_neurons, n_neurons, n_lags)
        ``history_filters[i, j]`` is the effect of a spike of neuron ``j`` on the
        log-rate of neuron ``i`` at lags ``1 .. n_lags`` bins.
    max_rate : float
        Rates are capped (Hz) so strong positive feedback cannot run away.

    Returns ``(counts, rates)``, both shape ``(n_neurons, n_bins)``.
    """
    import math

    n_neurons, n_bins = stim_drive.shape
    n_lags = history_filters.shape[2]
    hist = np.zeros((n_neurons, n_bins + n_lags + 1))
    counts = np.zeros((n_neurons, n_bins), dtype=int)
    rates = np.zeros((n_neurons, n_bins))
    base = (stim_drive + bias[:, None]).tolist()
    u_all = rng.uniform(size=(n_bins, n_neurons)).tolist()
    log_max = math.log(max_rate)
    for t in range(n_bins):
        u_t = u_all[t]
        fired = []
        for i in range(n_neurons):
            eta = base[i][t] + hist[i, t]
            lam_dt = math.exp(min(eta, log_max)) * dt
            rates[i, t] = lam_dt / dt
            # Poisson draw by inverting the CDF (counts are almost always 0 or 1).
            p = math.exp(-lam_dt)
            cdf, k, u = p, 0, u_t[i]
            while u > cdf and k < 50:
                k += 1
                p *= lam_dt / k
                cdf += p
            if k:
                counts[i, t] = k
                fired.append((i, k))
        for j, k in fired:
            hist[:, t + 1 : t + 1 + n_lags] += k * history_filters[:, j, :]
    return counts, rates


def jittered_spike_times(counts_1d, dt, rng):
    """Spike times (s) from binned counts, placed uniformly within their bin.

    Needed to apply S1's continuous-time time-rescaling test to binned models.
    """
    bins = np.repeat(np.arange(counts_1d.size), counts_1d)
    return np.sort((bins + rng.uniform(size=bins.size)) * dt)
