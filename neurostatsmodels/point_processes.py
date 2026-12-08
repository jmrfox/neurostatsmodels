"""Point-process models of spike trains: simulation, likelihood, and goodness-of-fit.

Used by tutorial S1 (``marimo/s01_point_processes``) and later GLM tutorials.

A spike train on ``[0, T)`` is an increasing array of spike times (seconds).
Its statistics are fully described by the *conditional intensity*
``lambda(t | H_t)``: the instantaneous spike rate (Hz) given the spike history
``H_t`` up to time ``t``. This module covers three models:

- homogeneous Poisson: ``lambda(t | H_t) = rate`` (constant)
- inhomogeneous Poisson: ``lambda(t | H_t) = lambda_0(t)`` (time-varying, no history)
- renewal-type refractory process:
  ``lambda(t | H_t) = lambda_0(t) * g(t - t_last)``, where ``t_last`` is the most
  recent spike and ``g`` is a recovery function that is 0 just after a spike and
  rises to 1.

Time-varying rates are represented on a uniform time grid ``t_grid`` with step
``dt``; ``rate_grid[k]`` is the rate on ``[t_grid[k], t_grid[k] + dt)``.
"""

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Rate profiles and recovery functions
# ---------------------------------------------------------------------------


def make_time_grid(duration, dt):
    """Left edges of bins of width ``dt`` covering ``[0, duration)``."""
    n_bins = int(round(duration / dt))
    return np.arange(n_bins) * dt


def sinusoidal_rate(t, mean_rate, modulation_depth, frequency):
    """Rate ``mean_rate * (1 + depth * sin(2 pi f t))`` in Hz, clipped at 0.

    ``modulation_depth`` is a fraction (0 = constant rate, 1 = rate touches 0).
    ``frequency`` is in Hz.
    """
    rate = mean_rate * (1.0 + modulation_depth * np.sin(2.0 * np.pi * frequency * t))
    return np.clip(rate, 0.0, None)


def refractory_recovery(tau, t_abs, tau_rel):
    """Recovery function ``g(tau)`` for time ``tau`` (s) since the last spike.

    ``g = 0`` during the absolute refractory period ``tau < t_abs``; afterwards it
    recovers exponentially toward 1 with time constant ``tau_rel`` (s):
    ``g = 1 - exp(-(tau - t_abs) / tau_rel)``. Before any spike (``tau = inf``)
    ``g = 1``.
    """
    tau = np.asarray(tau, dtype=float)
    out = np.ones_like(tau)
    finite = np.isfinite(tau)
    after = tau[finite] - t_abs
    vals = np.where(after <= 0, 0.0, 1.0 - np.exp(-np.clip(after, 0, None) / max(tau_rel, 1e-12)))
    out[finite] = vals
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_homogeneous_poisson(rate, duration, rng):
    """Homogeneous Poisson spike times on ``[0, duration)``.

    Draws the count ``N ~ Poisson(rate * duration)`` and places ``N`` uniform
    times, which is exact (no time discretization).
    """
    n = rng.poisson(rate * duration)
    return np.sort(rng.uniform(0.0, duration, size=n))


def simulate_by_thinning(rate_fn, rate_max, duration, rng, return_candidates=False):
    """Inhomogeneous Poisson process by thinning (Lewis and Shedler, 1979).

    1. Draw candidate times from a homogeneous Poisson process with rate
       ``rate_max``, which must satisfy ``rate_fn(t) <= rate_max`` everywhere.
    2. Keep each candidate ``t`` with probability ``rate_fn(t) / rate_max``.

    Parameters
    ----------
    rate_fn : callable
        Vectorized function of time (s) returning the rate (Hz).
    rate_max : float
        Upper bound on ``rate_fn`` over ``[0, duration)``.
    return_candidates : bool
        If True, also return all candidate times and the boolean keep mask
        (useful for illustrating the algorithm).
    """
    candidates = simulate_homogeneous_poisson(rate_max, duration, rng)
    rates = rate_fn(candidates)
    if np.any(rates > rate_max * (1 + 1e-9)):
        raise ValueError("rate_fn exceeds rate_max; thinning would be biased.")
    keep = rng.uniform(size=candidates.size) < rates / rate_max
    spikes = candidates[keep]
    if return_candidates:
        return spikes, candidates, keep
    return spikes


def simulate_refractory_process(rate_grid, dt, t_abs, tau_rel, rng):
    """Simulate ``lambda(t | H_t) = lambda_0(t) * g(t - t_last)`` on a fine grid.

    Each bin of width ``dt`` contains a spike with probability
    ``1 - exp(-lambda dt)``, which is the exact probability of at least one event
    for a constant intensity over the bin. Choose ``dt`` much smaller than
    ``t_abs`` and ``1 / max(rate)`` (e.g. 0.1 ms). Spikes are placed at bin left
    edges.
    """
    import math

    n_bins = rate_grid.size
    u = rng.uniform(size=n_bins).tolist()
    rates = np.asarray(rate_grid, dtype=float).tolist()
    tau_rel = max(tau_rel, 1e-12)
    spikes = []
    k_last = None
    for k in range(n_bins):
        if k_last is None:
            g = 1.0
        else:
            after = (k - k_last) * dt - t_abs
            g = 0.0 if after <= 0 else 1.0 - math.exp(-after / tau_rel)
        lam = rates[k] * g
        if lam > 0 and u[k] < 1.0 - math.exp(-lam * dt):
            spikes.append(k * dt)
            k_last = k
    return np.asarray(spikes)


def _bin_index(spike_times, dt, n_bins):
    """Bin containing each spike, robust to floating-point round-off."""
    k = np.floor(np.asarray(spike_times) / dt + 1e-6).astype(int)
    return np.clip(k, 0, n_bins - 1)


def time_since_last_spike(spike_times, n_bins, dt):
    """For each grid bin, time (s) since the most recent spike strictly before it.

    ``inf`` before the first spike. Independent of model parameters, so it can be
    computed once and reused while fitting.
    """
    t_grid = np.arange(n_bins) * dt
    spike_bins = _bin_index(spike_times, dt, n_bins)
    idx = np.searchsorted(spike_bins, np.arange(n_bins), side="left") - 1
    t_last = np.where(idx >= 0, spike_bins[np.clip(idx, 0, None)] * dt, -np.inf)
    return t_grid - t_last


# ---------------------------------------------------------------------------
# Conditional intensity, likelihood, and time rescaling
# ---------------------------------------------------------------------------


def conditional_intensity(spike_times, rate_grid, dt, t_abs=None, tau_rel=None):
    """Evaluate ``lambda(t | H_t)`` on the grid, given the observed spikes.

    With ``t_abs`` None the model is an (in)homogeneous Poisson process and the
    intensity is just ``rate_grid``. Otherwise each bin's rate is multiplied by
    the refractory recovery ``g`` evaluated at the time since the previous spike
    (strictly before that bin).
    """
    rate_grid = np.asarray(rate_grid, dtype=float)
    if t_abs is None:
        return rate_grid.copy()
    since = time_since_last_spike(spike_times, rate_grid.size, dt)
    return rate_grid * refractory_recovery(since, t_abs, tau_rel)


def point_process_loglik(spike_times, intensity_grid, dt):
    """Point-process log-likelihood ``sum_k log lambda(t_k) - integral lambda dt``.

    ``intensity_grid`` is the conditional intensity evaluated on the grid (from
    :func:`conditional_intensity`). Spike ``t_k`` uses the bin containing it.
    Returns ``-inf`` if a spike falls where the intensity is zero.
    """
    k = _bin_index(spike_times, dt, intensity_grid.size)
    lam_at_spikes = intensity_grid[k]
    if np.any(lam_at_spikes <= 0):
        return -np.inf
    return float(np.sum(np.log(lam_at_spikes)) - np.sum(intensity_grid) * dt)


def time_rescale(spike_times, intensity_grid, dt):
    """Rescaled inter-spike intervals ``z_k = integral_{t_{k-1}}^{t_k} lambda dt``.

    Time-rescaling theorem (Brown et al., 2002): if ``intensity_grid`` is the true
    conditional intensity, the ``z_k`` are i.i.d. Exponential(1). The first
    interval is measured from time 0.
    """
    cum = np.concatenate([[0.0], np.cumsum(intensity_grid) * dt])
    k0 = _bin_index(spike_times, dt, intensity_grid.size)
    frac = np.clip(np.asarray(spike_times) / dt - k0, 0.0, 1.0)
    Lambda = cum[k0] + frac * intensity_grid[k0] * dt
    return np.diff(np.concatenate([[0.0], Lambda]))


def ks_plot_data(z):
    """Quantities for a KS plot of rescaled intervals ``z``.

    Transforms ``u_k = 1 - exp(-z_k)``, which is Uniform(0, 1) under the model.
    Returns ``(model_quantiles, empirical_sorted_u, band)``, where ``band`` is the
    approximate 95% half-width ``1.36 / sqrt(n)``. The model passes when the
    sorted ``u`` stay within ``band`` of the diagonal.
    """
    u = np.sort(1.0 - np.exp(-np.asarray(z)))
    n = u.size
    model = (np.arange(1, n + 1) - 0.5) / max(n, 1)
    band = 1.36 / np.sqrt(max(n, 1))
    return model, u, band


def ks_statistic(z):
    """Maximum distance between the KS curve and the diagonal."""
    model, u, _ = ks_plot_data(z)
    return float(np.max(np.abs(u - model))) if u.size else np.nan


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def fit_homogeneous_poisson(spike_times, duration):
    """Maximum-likelihood rate ``N / T`` (Hz)."""
    return len(spike_times) / duration


def fit_refractory_model(spike_times, rate_shape, dt):
    """Fit ``lambda(t | H_t) = a * rate_shape(t) * g(t - t_last; t_abs, tau_rel)``.

    ``rate_shape`` is a known time profile on the grid (pass ones for a constant
    rate). The scale ``a``, absolute refractory period ``t_abs`` (s) and recovery
    time constant ``tau_rel`` (s) are fit by maximum likelihood.

    - ``a`` has a closed form for fixed ``g``: ``a = N / integral(rate_shape * g)``,
      so it is profiled out.
    - ``t_abs`` must stay below the shortest inter-spike interval (otherwise a
      spike would land where the intensity is zero and the likelihood is
      ``-inf``), so it is bounded there.

    Returns a dict with ``scale``, ``t_abs``, ``tau_rel``, ``loglik``.
    """
    spike_times = np.asarray(spike_times)
    n_bins = rate_shape.size
    n_spikes = spike_times.size
    isis = np.diff(spike_times)
    min_isi = float(isis.min()) if isis.size else 0.01
    since = time_since_last_spike(spike_times, n_bins, dt)
    spike_bins = _bin_index(spike_times, dt, n_bins)
    log_shape_at_spikes = np.log(np.maximum(rate_shape[spike_bins], 1e-300))

    def profile(params):
        t_abs, log_tau = params
        g = refractory_recovery(since, t_abs, np.exp(log_tau))
        integral = np.sum(rate_shape * g) * dt
        a = n_spikes / max(integral, 1e-300)
        g_sp = g[spike_bins]
        if np.any(g_sp <= 0):
            return np.inf, a
        ll = n_spikes * np.log(a) + np.sum(log_shape_at_spikes + np.log(g_sp)) - n_spikes
        return -ll, a

    bounds = [(0.0, 0.98 * min_isi), (np.log(1e-4), np.log(1.0))]
    best = None
    for t0 in (0.2 * min_isi, 0.6 * min_isi, 0.9 * min_isi):
        res = minimize(lambda p: profile(p)[0], x0=[t0, np.log(0.005)], method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    negll, a = profile(best.x)
    return {"scale": float(a), "t_abs": float(best.x[0]), "tau_rel": float(np.exp(best.x[1])), "loglik": float(-negll)}


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------


def isi_cv(spike_times):
    """Coefficient of variation of inter-spike intervals (1 for Poisson)."""
    isis = np.diff(spike_times)
    if isis.size < 2:
        return np.nan
    return float(np.std(isis) / np.mean(isis))


def fano_factor(spike_trains, window, duration):
    """Fano factor ``Var(N) / E[N]`` of counts in non-overlapping windows.

    Counts are pooled across windows and trials (``spike_trains`` is a list of
    arrays). Equals 1 for a homogeneous Poisson process at any window size.
    """
    edges = np.arange(0.0, duration + 1e-12, window)
    counts = np.concatenate([np.histogram(st, bins=edges)[0] for st in spike_trains])
    m = counts.mean()
    return float(counts.var(ddof=1) / m) if m > 0 else np.nan


def autocorrelogram(spike_times, max_lag, bin_width, duration):
    """Spike autocorrelogram as a conditional rate (Hz) at positive lags.

    Returns ``(lag_centers, rate)``: the rate of spikes at lag ``tau`` after a
    spike. For a homogeneous Poisson process this is flat at the mean rate; a
    refractory dip near zero lag shows history dependence.
    """
    spike_times = np.asarray(spike_times)
    edges = np.arange(0.0, max_lag + 1e-12, bin_width)
    counts = np.zeros(edges.size - 1)
    ref = np.flatnonzero(spike_times < duration - max_lag)
    for i in ref:
        t = spike_times[i]
        j = np.searchsorted(spike_times, t + max_lag, side="right")
        lags = spike_times[i + 1 : j] - t
        counts += np.histogram(lags, bins=edges)[0]
    n_ref = ref.size
    rate = counts / max(n_ref, 1) / bin_width
    return 0.5 * (edges[:-1] + edges[1:]), rate
