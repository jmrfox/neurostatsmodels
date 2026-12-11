"""S5: Decoding with the Laplace approximation (MAP decoding, error bars, Fisher information)."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from neurostatsmodels import decoding as dec

    return dec, go, make_subplots, mo, np, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # S5: Decoding with the Laplace approximation

    *Track S, tutorial 5. Builds on S3 (GLMs), S4 (priors and the Laplace
    evidence) and Project 1 (tuning curves and Fisher information). See
    `CURRICULUM.md`.*

    ## 1. Question

    An **encoding model** says how a stimulus produces spikes: $p(\mathbf{n} \mid s)$.
    **Decoding** runs it backwards: given the spikes, what was the stimulus? Bayes'
    rule turns any encoding model into a decoder:

    $$
    p(s \mid \mathbf{n}) \;\propto\; p(\mathbf{n} \mid s)\; p(s).
    $$

    The left side is the **posterior**: everything the spikes and the prior say about
    $s$. Computing it exactly is easy for one number and hard for a whole time
    series. This tutorial asks:

    1. How do we find the most probable stimulus (the **MAP** estimate) and an **error bar** on it?
    2. When is a bell curve centred on the MAP (the **Laplace approximation**) a good description of the posterior, and when does it fail?
    3. How does the error bar relate to **Fisher information** from Project 1?
    4. How do the same ideas scale to decoding a stimulus that changes over time?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Static stimulus: the generative model

    This is Project 1's population code. A scalar stimulus $s$ (unitless here; think
    of a sound's interaural time difference rescaled to roughly $[-1, 1]$) is held for
    a counting window of $T$ seconds. Neuron $i$, for $i = 1, \dots, N$, has a Gaussian
    tuning curve

    $$
    f_i(s) = r_0 + r_{\max}\, \exp\!\Big(-\frac{(s - c_i)^2}{2w^2}\Big),
    \qquad n_i \sim \text{Poisson}\big(f_i(s)\, T\big),
    $$

    independently across neurons given $s$.

    - $f_i(s)$ is neuron $i$'s mean firing rate (Hz) at stimulus $s$.
    - $c_i$ is its preferred stimulus. The $c_i$ are evenly spaced on $[-1, 1]$.
    - $w$ is the tuning width (stimulus units), $r_{\max} = 40$ Hz the peak rate above baseline, and $r_0 = 2$ Hz the baseline rate.
    - $n_i$ is neuron $i$'s spike count in the window.

    The prior is Gaussian, $s \sim \mathcal{N}(0,\, 0.5^2)$: stimuli near the middle are more common.

    **Exact posterior.** With one unknown number we can evaluate $\log p(\mathbf{n} \mid s) + \log p(s)$ on a fine grid of $s$ values and normalize. That is the ground truth for this section.

    **Laplace approximation.** Find the peak $\hat s_{\text{MAP}}$ and measure the
    posterior's curvature there. A bell curve with the same peak and curvature has
    standard deviation

    $$
    \sigma_{\text{Lap}} = \Big(-\tfrac{d^2}{ds^2} \log p(s \mid \mathbf{n})\Big|_{\hat s_{\text{MAP}}}\Big)^{-1/2}.
    $$

    This is the same trick S4 used to compute the evidence. In many dimensions the
    curvature is the Hessian matrix, and the approximation still needs only one
    optimization.
    """)
    return


@app.cell
def _(mo):
    n_neurons = mo.ui.slider(2, 30, value=12, step=1, label=r"number of neurons $N$")
    width = mo.ui.slider(0.05, 0.6, value=0.25, step=0.01, label=r"tuning width $w$")
    window = mo.ui.slider(0.01, 1.0, value=0.05, step=0.01, label=r"counting window $T$ (s)")
    s_true = mo.ui.slider(-1.2, 1.2, value=0.3, step=0.01, label=r"true stimulus $s$")
    seed = mo.ui.number(start=0, stop=10_000, value=0, label="random seed")
    mo.vstack([
        mo.md("**Population and trial**"),
        mo.hstack([n_neurons, width, window], justify="start"),
        mo.hstack([s_true, seed], justify="start"),
    ])
    return n_neurons, s_true, seed, width, window


@app.cell
def _(n_neurons, np, width, window):
    centers = np.linspace(-1, 1, n_neurons.value)
    w_tune = float(width.value)
    T_win = float(window.value)
    r_max, r0 = 40.0, 2.0
    prior_mu, prior_sd = 0.0, 0.5
    s_grid = np.linspace(-3, 3, 1201)
    return T_win, centers, prior_mu, prior_sd, r0, r_max, s_grid, w_tune


@app.cell
def _(T_win, centers, dec, go, make_subplots, mo, np, prior_mu, prior_sd, r0, r_max, s_grid, s_true, seed, w_tune):
    _rng = np.random.default_rng(int(seed.value))
    _s = float(s_true.value)
    _rates = dec.gaussian_tuning(np.array([_s]), centers, w_tune, r_max, r0)[:, 0]
    _n = _rng.poisson(_rates * T_win)
    _lp = dec.log_posterior_grid(_n, s_grid, centers, w_tune, r_max, r0, T_win, prior_mu, prior_sd)
    _m, _sd = dec.laplace_static(_n, s_grid, centers, w_tune, r_max, r0, T_win, prior_mu, prior_sd)
    _J = dec.population_fisher_info(_s, centers, w_tune, r_max, r0, T_win)

    _fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
                         subplot_titles=("tuning curves and this trial's counts", "posterior over the stimulus"))
    _ss = np.linspace(-1.5, 1.5, 300)
    _tc = dec.gaussian_tuning(_ss, centers, w_tune, r_max, r0)
    for _i in range(centers.size):
        _fig.add_trace(go.Scatter(x=_ss, y=_tc[_i], line=dict(color="#9aa69e", width=1), showlegend=False), row=1, col=1)
    _fig.add_trace(go.Scatter(x=centers, y=_n / T_win, mode="markers", name="count / T (Hz)",
                              marker=dict(color="#2f5f8a", size=9)), row=1, col=1)
    _fig.add_vline(x=_s, line_color="#a23a2f", row=1, col=1)
    _p = np.exp(_lp)
    _fig.add_trace(go.Scatter(x=s_grid, y=_p, name="exact posterior", line=dict(color="#1d2420", width=3)), row=1, col=2)
    if np.isfinite(_sd):
        _fig.add_trace(go.Scatter(x=s_grid, y=np.exp(-0.5 * ((s_grid - _m) / _sd) ** 2) / (_sd * np.sqrt(2 * np.pi)),
                                  name="Laplace approximation", line=dict(color="#2f7d4f", dash="dash", width=2.5)), row=1, col=2)
    _fig.add_trace(go.Scatter(x=s_grid, y=np.exp(-0.5 * ((s_grid - prior_mu) / prior_sd) ** 2) / (prior_sd * np.sqrt(2 * np.pi)),
                              name="prior", line=dict(color="#9aa69e", dash="dot")), row=1, col=2)
    _fig.add_vline(x=_s, line_color="#a23a2f", row=1, col=2, annotation_text="true s")
    _fig.update_xaxes(title_text="stimulus s", row=1, col=1)
    _fig.update_xaxes(title_text="stimulus s", range=[-1.8, 1.8], row=1, col=2)
    _fig.update_yaxes(title_text="Hz", row=1, col=1)
    _fig.update_yaxes(title_text="density", row=1, col=2)
    _fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    _cr = 1 / np.sqrt(_J + 1 / prior_sd**2)
    mo.vstack([
        _fig,
        mo.md(
            f"Total spikes: **{int(_n.sum())}**. MAP estimate **{_m:.3f}** (true {_s:.3f}). "
            f"Laplace standard deviation **{_sd:.3f}**. Fisher-information prediction "
            f"$1/\\sqrt{{J(s) + 1/\\sigma_p^2}}$ = **{_cr:.3f}**."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The link to Fisher information.** Project 1 computed the population Fisher
    information $J(s) = T \sum_i f_i'(s)^2 / f_i(s)$, where $f_i'$ is the tuning
    curve's slope. It measures how sharply the expected spike counts change with $s$.
    For a long window, the posterior's curvature at its peak is close to $J(s)$ plus
    the prior's curvature $1/\sigma_p^2$, where $\sigma_p = 0.5$ is the prior's standard
    deviation. So

    $$
    \sigma_{\text{Lap}} \approx \big(J(s) + 1/\sigma_p^2\big)^{-1/2}.
    $$

    The two numbers under the plot usually agree to within a few percent. This is
    where P1's "local" Fisher information becomes a practical error bar.

    ## 3. Ground-truth check: do the error bars mean what they say?

    A 95% credible interval, $\hat s_{\text{MAP}} \pm 1.96\,\sigma_{\text{Lap}}$, should
    contain the true stimulus 95% of the time when stimuli are drawn from the prior.
    That proportion is the **coverage**. Below we draw 400 stimuli from the prior,
    simulate a trial for each, and count how often the Laplace interval contains the
    truth, for several counting windows.

    We also measure how different the Laplace bell curve is from the exact posterior,
    using the **total variation distance**: the fraction of probability that would
    have to move to turn one into the other (0 means identical, 1 means no overlap).
    The table shows its median over trials and its 90th percentile (the worst 10%).
    """)
    return


@app.cell
def _(centers, dec, mo, np, prior_mu, prior_sd, r0, r_max, s_grid, w_tune):
    _rows = []
    for _T in [0.02, 0.05, 0.2, 1.0]:
        _rng = np.random.default_rng(0)
        _hits, _tv = 0, []
        for _k in range(400):
            _s = _rng.normal(prior_mu, prior_sd)
            _n = _rng.poisson(dec.gaussian_tuning(np.array([_s]), centers, w_tune, r_max, r0)[:, 0] * _T)
            _m, _sd = dec.laplace_static(_n, s_grid, centers, w_tune, r_max, r0, _T, prior_mu, prior_sd)
            _p = np.exp(dec.log_posterior_grid(_n, s_grid, centers, w_tune, r_max, r0, _T, prior_mu, prior_sd)) * (s_grid[1] - s_grid[0])
            if np.isfinite(_sd):
                _hits += abs(_s - _m) < 1.96 * _sd
                _q = np.exp(-0.5 * ((s_grid - _m) / _sd) ** 2)
                _tv.append(0.5 * np.abs(_p - _q / _q.sum()).sum())
            else:
                _tv.append(1.0)
        _rows.append({
            "window T (s)": _T,
            "coverage of 95% Laplace interval": round(_hits / 400, 3),
            "median shape mismatch (TV)": round(float(np.median(_tv)), 3),
            "worst-10% shape mismatch (TV)": round(float(np.quantile(_tv, 0.9)), 3),
        })
    mo.ui.table(_rows, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **With the default population** (12 neurons, width 0.25) the intervals cover
    the truth about 92% of the time for the shortest windows and 95% for longer
    ones. The bell curve is nearly indistinguishable from the exact posterior once a
    few dozen spikes arrive. **Laplace works when there are enough spikes and
    the posterior has one peak.**

    **Now break it.** Set $N = 4$ and $w = 0.08$, so the population is sparse with
    narrow tuning and gaps between neurons. Coverage drops to around 50%, and it does
    *not* recover with longer windows. A stimulus that falls between two tuning
    curves makes almost no neuron fire. That silence is equally consistent with
    several distant stimuli, so the posterior has **several peaks**. A single bell
    curve around one peak ignores the others. Look at a single trial above with
    $s$ placed in a gap to see this directly. More time does not help, because
    silence stays ambiguous however long you wait.

    The cure is a better approximation (S7 samples the posterior with MCMC) or a
    better population. The Laplace standard deviation can look confidently small in
    exactly the cases where it is wrong.

    ## 4. A stimulus that changes over time

    Now the stimulus is a whole path $\mathbf{s} = (s_1, \dots, s_{T_b})$ over $T_b = 1000$
    bins of $\Delta = 10$ ms (10 seconds). We can no longer put it on a grid: that would
    need a grid in 1000 dimensions. But the Laplace approach still works.

    **Prior.** The stimulus wanders smoothly, following an AR(1) process,
    $s_t = a\, s_{t-1} + \sqrt{1-a^2}\,\sigma\,\epsilon_t$, with $\epsilon_t$ standard normal noise.
    $a$ sets the smoothness. Its correlation time is $-\Delta / \log a$; for example,
    $a = 0.95$ gives about 200 ms. $\sigma = 1$ is the stimulus's overall standard deviation.

    **Encoding.** $N$ GLM neurons (S3) with
    $\log \lambda_i[t] = b_i + g_i\,(k * s)[t]$. Here $k$ is a short shared temporal
    filter (5 bins), $(k * s)[t] = \sum_j k[j]\, s[t-j]$, $e^{b_i} = 10$ Hz is the baseline
    rate, and $g_i$ is neuron $i$'s **gain**: half the neurons are excited by
    positive $s$ ($g_i > 0$), and half by negative $s$ ($g_i < 0$).

    **MAP decoding.** The log posterior over the whole path,
    $\sum_{i,t}[n_i[t] \log\lambda_i[t] - \lambda_i[t]\Delta] + \log p(\mathbf{s})$,
    is concave in $\mathbf{s}$, for the same reason as in S3. Its Hessian is

    $$
    H = \sum_i g_i^2\, K^\top \operatorname{diag}(\boldsymbol{\lambda}_i \Delta)\, K + Q,
    $$

    where $K$ is the matrix that applies the filter and $Q$ is the prior's precision
    (inverse covariance). Each bin interacts only with bins a few steps away, so $H$
    is **banded**: nonzero only within 5 entries of the diagonal. A banded linear
    system can be solved in time proportional to $T_b$ rather than $T_b^3$, so each
    Newton step is cheap even for very long recordings. The posterior standard
    deviation at each time bin is the square root of the corresponding diagonal entry
    of $H^{-1}$.
    """)
    return


@app.cell
def _(mo):
    dyn_neurons = mo.ui.slider(2, 60, value=20, step=2, label=r"neurons $N$")
    dyn_gain = mo.ui.slider(0.2, 2.0, value=1.0, step=0.1, label=r"typical gain $|g_i|$")
    dyn_a = mo.ui.slider(0.5, 0.99, value=0.95, step=0.01, label=r"prior smoothness $a$")
    dyn_seed = mo.ui.number(start=0, stop=10_000, value=1, label="random seed")
    mo.hstack([dyn_neurons, dyn_gain, dyn_a, dyn_seed], justify="start")
    return dyn_a, dyn_gain, dyn_neurons, dyn_seed


@app.cell
def _(dec, dyn_a, dyn_gain, dyn_neurons, dyn_seed, np, time):
    _rng = np.random.default_rng(int(dyn_seed.value))
    dyn_dt, dyn_bins, dyn_sd = 0.01, 1000, 1.0
    _N = dyn_neurons.value
    _half = _N // 2
    dyn_gains = dyn_gain.value * np.r_[np.linspace(0.5, 1.5, _half), -np.linspace(0.5, 1.5, _N - _half)]
    dyn_bias = np.full(_N, np.log(10.0))
    dyn_kernel = np.exp(-np.arange(5) / 1.5)
    dyn_kernel = dyn_kernel / dyn_kernel.sum()
    dyn_s = dec.simulate_ar1(dyn_bins, dyn_a.value, dyn_sd, _rng)
    dyn_counts, _ = dec.simulate_glm_population(dyn_s, dyn_bias, dyn_gains, dyn_kernel, dyn_dt, _rng)
    _t0 = time.perf_counter()
    dyn_fit = dec.decode_map_dynamic(dyn_counts, dyn_bias, dyn_gains, dyn_kernel, dyn_dt, dyn_a.value, dyn_sd)
    dyn_seconds = time.perf_counter() - _t0
    return dyn_bins, dyn_counts, dyn_dt, dyn_fit, dyn_s, dyn_seconds


@app.cell
def _(dyn_bins, dyn_counts, dyn_dt, dyn_fit, dyn_s, dyn_seconds, go, make_subplots, mo, np):
    _t = np.arange(dyn_bins) * dyn_dt
    _m, _sd = dyn_fit["s_map"], dyn_fit["sd"]
    _fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05,
                         subplot_titles=("true stimulus and decoded MAP path (±2 SD band)", "spike raster"))
    _fig.add_trace(go.Scatter(x=np.r_[_t, _t[::-1]], y=np.r_[_m + 2 * _sd, (_m - 2 * _sd)[::-1]], fill="toself",
                              fillcolor="#2f7d4f", opacity=0.2, line=dict(width=0), name="±2 SD"), row=1, col=1)
    _fig.add_trace(go.Scatter(x=_t, y=dyn_s, name="true s", line=dict(color="#a23a2f", width=2)), row=1, col=1)
    _fig.add_trace(go.Scatter(x=_t, y=_m, name="MAP", line=dict(color="#2f7d4f", width=2)), row=1, col=1)
    _i, _j = np.nonzero(dyn_counts)
    _fig.add_trace(go.Scatter(x=_t[_j], y=_i, mode="markers", marker=dict(symbol="line-ns-open", size=6, color="#1d2420"),
                              showlegend=False), row=2, col=1)
    _fig.update_xaxes(title_text="time (s)", row=2, col=1)
    _fig.update_yaxes(title_text="neuron", row=2, col=1)
    _fig.update_layout(height=460, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.08))
    _cover = float(np.mean(np.abs(dyn_s - _m) < 1.96 * _sd))
    _rmse = float(np.sqrt(np.mean((dyn_s - _m) ** 2)))
    mo.vstack([_fig, mo.md(
        f"Newton steps: **{dyn_fit['n_iter']}**, total time **{dyn_seconds:.2f} s** for {dyn_bins} unknowns. "
        f"Root-mean-square error **{_rmse:.3f}** against an average posterior SD of **{_sd.mean():.3f}** "
        f"(these should be similar if the error bars are honest). "
        f"Fraction of time bins where the truth lies inside the 95% band: **{_cover:.3f}**."
    )])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to notice.**

    - The band is **narrow where many spikes arrive** and **wide during quiet stretches**. The error bar adapts moment by moment to how informative the spikes were.
    - The typical error (root-mean-square) matches the typical band width, and about 95% of time bins fall inside the band. Here the posterior is close to a bell curve, because every bin has many neurons with smooth, monotonic responses.
    - Drop to 2 neurons, or lower the gain. The band widens and the MAP path relaxes toward the prior mean of 0 wherever the spikes say little.
    - Lower the prior smoothness $a$. The prior expects faster changes, so the decoder trusts each bin's spikes more and the MAP path becomes noisier.

    ## 5. Real data

    *Deferred*, as in S1 to S4. A classic target is decoding an animal's position
    from hippocampal place cells, which also connects to S8's Kalman filter.

    ## 6. Interpretation

    - **Every encoding model is a decoder.** Bayes' rule needs only $p(\mathbf{n} \mid s)$ and a prior.
    - **The Laplace approximation is one optimization plus one curvature.** The curvature is the Hessian from S3 and S4, and it gives error bars that, for well-behaved posteriors, match Fisher information.
    - **Structure makes it scale.** A banded Hessian decodes thousands of time bins in a fraction of a second.
    - **It fails when the posterior has several peaks**, and the failure is silent: the error bars look confident. Coverage checks against ground truth are how you find out.
    - **What remains open:** checking Laplace without a ground truth. S7 samples the full posterior with MCMC and compares.

    ## 7. Exercises

    1. **Where does Laplace break?** For the static model, map coverage over a grid of $N$ and $w$ at $T = 0.2$ s. Where is the boundary, and how does it relate to the spacing between preferred stimuli, $2/(N-1)$, compared with $w$?
    2. **Wrong prior.** Decode stimuli drawn from $\mathcal{N}(0.8,\, 0.2^2)$ using the $\mathcal{N}(0,\, 0.5^2)$ prior. What happens to coverage and bias? (Project 8 develops this.)
    3. **Maximum likelihood versus MAP.** Set the prior standard deviation very large. How do the MAP estimate and its error bar change for short windows?
    4. **Scaling.** Time `decode_map_dynamic` for 1,000, 4,000 and 16,000 bins, separating the Newton steps from the final `np.linalg.inv`. Which part grows linearly and which grows cubically? How could the posterior variances be computed without inverting $H$?
    """)
    return


if __name__ == "__main__":
    app.run()
