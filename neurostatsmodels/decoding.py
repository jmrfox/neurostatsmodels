"""Bayesian decoding of stimuli from population spikes, with Laplace error bars.

Used by tutorial S5 (``marimo/s05_laplace_decoding``); P8, S7 and S17 build on it.

Two settings:

1. **Static stimulus.** A scalar ``s`` (e.g. a sound's interaural time
   difference) is held for a counting window of ``T`` seconds. Neuron ``i``
   has a Gaussian tuning curve ``f_i(s)`` (Hz) and emits
   ``n_i ~ Poisson(f_i(s) T)`` spikes, independently across neurons (the
   Project 1 model). A Gaussian prior ``s ~ N(mu, sigma_p^2)`` completes the model.
2. **Time-varying stimulus.** ``s[t]`` follows an AR(1) prior (smooth random
   wandering). Neuron ``i`` follows an exponential-link GLM (S3),
   ``log lambda_i[t] = b_i + g_i * (k * s)[t]``, with a shared temporal filter
   ``k`` and neuron-specific gain ``g_i``. The log posterior over the whole
   stimulus path is concave with a *banded* Hessian, so Newton's method costs
   ``O(T)`` per step.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

# ---------------------------------------------------------------------------
# Static stimulus: tuning curves, exact posterior on a grid, Laplace
# ---------------------------------------------------------------------------


def gaussian_tuning(s, centers, width, r_max, r0):
    """Tuning-curve rates ``r0 + r_max exp(-(s - c_i)^2 / (2 width^2))`` in Hz.

    Returns shape ``(n_neurons,) + np.shape(s)``.
    """
    s = np.asarray(s, dtype=float)
    d = s[None, ...] - np.asarray(centers).reshape((-1,) + (1,) * s.ndim)
    return r0 + r_max * np.exp(-(d**2) / (2 * width**2))


def _tuning_derivs(s, centers, width, r_max):
    """First and second derivatives of each tuning curve at scalar ``s``."""
    d = s - np.asarray(centers)
    g = r_max * np.exp(-(d**2) / (2 * width**2))
    f1 = -g * d / width**2
    f2 = g * (d**2 / width**4 - 1.0 / width**2)
    return f1, f2


def population_fisher_info(s, centers, width, r_max, r0, T):
    """Fisher information ``J(s) = T sum_i f_i'(s)^2 / f_i(s)`` (1 / stimulus units^2).

    By the Cramér–Rao bound, no unbiased decoder can have variance below ``1/J``.
    """
    f = gaussian_tuning(np.asarray([s]), centers, width, r_max, r0)[:, 0]
    f1, _ = _tuning_derivs(s, centers, width, r_max)
    return float(T * np.sum(f1**2 / f))


def log_posterior_grid(counts, s_grid, centers, width, r_max, r0, T, prior_mu, prior_sd):
    """Exact log posterior ``log p(s | n)`` on a grid, normalized to sum to 1 * ds.

    ``counts`` is one population response (shape ``(n_neurons,)``). Returns the
    normalized log density at every grid point.
    """
    f = gaussian_tuning(s_grid, centers, width, r_max, r0)  # (N, G)
    ll = counts @ np.log(f * T) - T * f.sum(axis=0)
    lp = ll - 0.5 * ((s_grid - prior_mu) / prior_sd) ** 2
    lp -= lp.max()
    ds = s_grid[1] - s_grid[0]
    return lp - np.log(np.sum(np.exp(lp)) * ds)


def laplace_static(counts, s_grid, centers, width, r_max, r0, T, prior_mu, prior_sd, n_newton=20):
    """Laplace approximation ``p(s | n) ~ N(s_map, sd^2)``.

    The MAP estimate starts at the grid maximum and is refined by Newton's
    method. ``sd = 1 / sqrt(-d^2/ds^2 log p(s | n))`` at the MAP: the posterior's
    curvature at its peak. Returns ``(s_map, sd)``; ``sd`` is NaN if the
    curvature is not negative (the approximation is undefined there).
    """
    lp = log_posterior_grid(counts, s_grid, centers, width, r_max, r0, T, prior_mu, prior_sd)
    s = float(s_grid[np.argmax(lp)])

    def derivs(s):
        f = gaussian_tuning(np.asarray([s]), centers, width, r_max, r0)[:, 0]
        f1, f2 = _tuning_derivs(s, centers, width, r_max)
        g = np.sum(counts * f1 / f - T * f1) - (s - prior_mu) / prior_sd**2
        h = np.sum(counts * (f2 / f - (f1 / f) ** 2) - T * f2) - 1.0 / prior_sd**2
        return g, h

    for _ in range(n_newton):
        g, h = derivs(s)
        if h >= 0:
            break
        step = g / h
        s -= step
        if abs(step) < 1e-9:
            break
    _, h = derivs(s)
    return s, (1.0 / np.sqrt(-h) if h < 0 else np.nan)


# ---------------------------------------------------------------------------
# Time-varying stimulus: AR(1) prior, GLM population, banded Newton
# ---------------------------------------------------------------------------


def simulate_ar1(n_bins, a, sd, rng):
    """Stationary AR(1) path ``s[t] = a s[t-1] + sqrt(1 - a^2) sd eps[t]``."""
    s = np.empty(n_bins)
    s[0] = sd * rng.standard_normal()
    e = rng.standard_normal(n_bins) * sd * np.sqrt(1 - a**2)
    for t in range(1, n_bins):
        s[t] = a * s[t - 1] + e[t]
    return s


def ar1_precision(n_bins, a, sd):
    """Sparse tridiagonal precision (inverse covariance) of the AR(1) prior."""
    c = 1.0 / (sd**2 * (1 - a**2))
    main = np.full(n_bins, c * (1 + a**2))
    main[0] = main[-1] = c
    off = np.full(n_bins - 1, -c * a)
    return sp.diags([off, main, off], [-1, 0, 1], format="csc")


def convolution_matrix(kernel, n_bins):
    """Sparse lower-banded matrix ``K`` with ``(K s)[t] = sum_j kernel[j] s[t-j]``."""
    return sp.diags([np.full(n_bins - j, kernel[j]) for j in range(len(kernel))],
                    [-j for j in range(len(kernel))], shape=(n_bins, n_bins), format="csc")


def simulate_glm_population(s, bias, gains, kernel, dt, rng):
    """Spike counts ``(n_neurons, n_bins)`` with ``log lambda_i = b_i + g_i (k * s)``."""
    drive = np.convolve(s, kernel)[: s.size]
    rates = np.exp(bias[:, None] + gains[:, None] * drive[None, :])
    return rng.poisson(rates * dt), rates


def decode_map_dynamic(counts, bias, gains, kernel, dt, a, sd, max_iter=50, tol=1e-8):
    """MAP stimulus path and Laplace posterior SD for the time-varying model.

    Maximizes ``sum_i sum_t [n_i log lambda_i - lambda_i dt] + log prior(s)`` by
    Newton's method. The Hessian of the negative log posterior is

        H = sum_i g_i^2 K^T diag(lambda_i dt) K + Q,

    where ``K`` is the convolution matrix and ``Q`` the prior precision; both
    are banded, so each Newton step is a sparse banded solve. The posterior
    SD at each time bin is ``sqrt(diag(H^{-1}))``, computed densely here (fine
    for a few thousand bins).

    Returns a dict with ``s_map``, ``sd``, ``n_iter`` and ``hessian`` (sparse).
    """
    n_bins = counts.shape[1]
    K = convolution_matrix(kernel, n_bins)
    Q = ar1_precision(n_bins, a, sd)
    s = np.zeros(n_bins)

    def neg_log_post(s):
        eta = bias[:, None] + gains[:, None] * (K @ s)[None, :]
        return -float(np.sum(counts * eta) - np.sum(np.exp(eta)) * dt) + 0.5 * s @ (Q @ s)

    f = neg_log_post(s)
    for it in range(max_iter):
        u = K @ s
        lam_dt = np.exp(bias[:, None] + gains[:, None] * u[None, :]) * dt
        grad = -K.T @ (gains @ (counts - lam_dt)) + Q @ s
        w = (gains**2) @ lam_dt
        H = (K.T @ sp.diags(w) @ K + Q).tocsc()
        step = spsolve(H, grad)
        t = 1.0
        while True:
            s_new = s - t * step
            f_new = neg_log_post(s_new)
            if f_new <= f + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        done = abs(f - f_new) < tol * (1 + abs(f))
        s, f = s_new, f_new
        if done:
            break
    u = K @ s
    lam_dt = np.exp(bias[:, None] + gains[:, None] * u[None, :]) * dt
    H = (K.T @ sp.diags((gains**2) @ lam_dt) @ K + Q).tocsc()
    sd_post = np.sqrt(np.diag(np.linalg.inv(H.toarray())))
    return {"s_map": s, "sd": sd_post, "n_iter": it + 1, "hessian": H}
