"""S3: Poisson GLMs (stimulus filter, spike history, coupling; fitting and checking)."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from neurostatsmodels import glm
    from neurostatsmodels import point_processes as pp

    return glm, go, make_subplots, mo, np, pp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # S3: Poisson generalized linear models

    *Track S, tutorial 3. Builds on S1 (point processes) and S2 (spike-triggered
    averages). See `CURRICULUM.md`.*

    ## 1. Question

    S1 showed that a spiking model is a model of the conditional intensity
    $\lambda(t \mid H_t)$, and that spike history matters. S2 showed that simple
    averages recover a neuron's stimulus filter only under strict conditions on
    the stimulus. Here we combine both lessons into the workhorse encoding model of
    systems neuroscience, the **Poisson generalized linear model (GLM)**:

    1. How do we write a model in which the stimulus, the neuron's own past spikes and *other* neurons' past spikes all shape the firing rate?
    2. Why can it be fitted reliably, with a single best answer and error bars?
    3. How do we check that it fits, and what does including spike history buy?
    4. When other neurons' spikes predict a neuron's firing, does that mean they are **connected**?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Generative model

    Time is divided into bins of width $\Delta = 1$ ms, which is fine enough to
    resolve refractoriness. For neuron $i$ in bin $t$:

    $$
    \log \lambda_i[t] \;=\; b_i \;+\; \sum_{j=0}^{D-1} k_i[j]\, s[t-j] \;+\; \sum_{\ell=1}^{L} h_{ii}[\ell]\, n_i[t-\ell] \;+\; \sum_{m \ne i} \sum_{\ell=1}^{L} h_{im}[\ell]\, n_m[t-\ell],
    $$
    $$
    n_i[t] \sim \text{Poisson}(\lambda_i[t]\,\Delta).
    $$

    - $\lambda_i[t]$ is the conditional intensity of neuron $i$ in bin $t$ (Hz), the same quantity as in S1.
    - $b_i$ is a baseline: $e^{b_i}$ is the rate (Hz) when every other term is zero.
    - $s[t]$ is the stimulus (unitless white noise, variance 1). $k_i[j]$ is the **stimulus filter**: the weight on the stimulus $j$ bins ago, for $D = 150$ lags (150 ms). This plays the role of $\mathbf{k}$ in S2.
    - $n_i[t]$ is neuron $i$'s spike count in bin $t$. $h_{ii}[\ell]$ is its **spike-history filter**: the change in log-rate $\ell$ bins after one of its own spikes, for $L = 80$ lags. A large negative value just after a spike is refractoriness. A positive bump later produces rebound or bursting.
    - $h_{im}[\ell]$ is a **coupling filter**: the change in neuron $i$'s log-rate $\ell$ bins after a spike of neuron $m$.

    Every term enters *additively* in the log-rate, which makes the effects
    *multiplicative* on the rate. A spike that adds $-3$ to the log-rate cuts the rate
    by a factor $e^{3} \approx 20$. The exponential is the nonlinearity $f$ from S2,
    so the GLM is an LNP model with history added. History terms only use bins
    strictly before $t$, so a spike cannot predict itself.

    ### Basis functions

    Fitting 150 + 80 free filter weights per neuron invites noise. Instead, each filter
    is written as a weighted sum of a few smooth bumps, called **raised-cosine basis
    functions** (Pillow et al., 2008). Their peaks are spaced on a logarithmic time
    axis: narrow bumps at short lags capture fast refractoriness, and wide bumps at
    long lags capture slow effects. The model then fits one weight per basis
    function: 8 for the stimulus and 10 for each history or coupling filter.
    """)
    return


@app.cell
def _(glm, go, make_subplots, np):
    dt = 1e-3
    n_stim_lags, n_hist_lags = 150, 80
    stim_basis = glm.raised_cosine_basis(8, n_stim_lags, dt, first_peak=0.0, last_peak=0.1, stretch=0.01)
    hist_basis = glm.raised_cosine_basis(10, n_hist_lags, dt, first_peak=0.0, last_peak=0.05, stretch=0.002)
    stim_lag_ms = np.arange(n_stim_lags) * dt * 1000
    hist_lag_ms = np.arange(1, n_hist_lags + 1) * dt * 1000  # history row j is lag j+1 bins

    _fig = make_subplots(rows=1, cols=2, subplot_titles=("stimulus basis (8 functions)", "history basis (10 functions)"))
    for _b in range(stim_basis.shape[1]):
        _fig.add_trace(go.Scatter(x=stim_lag_ms, y=stim_basis[:, _b], line=dict(width=1.5), showlegend=False), row=1, col=1)
    for _b in range(hist_basis.shape[1]):
        _fig.add_trace(go.Scatter(x=hist_lag_ms, y=hist_basis[:, _b], line=dict(width=1.5), showlegend=False), row=1, col=2)
    _fig.update_xaxes(title_text="lag (ms)")
    _fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
    _fig
    return dt, hist_basis, hist_lag_ms, n_hist_lags, n_stim_lags, stim_basis, stim_lag_ms


@app.cell
def _(mo):
    minutes = mo.ui.slider(1, 10, value=5, step=1, label="recording length (minutes)")
    base_rate = mo.ui.slider(5, 50, value=20, step=1, label=r"baseline rate $e^{b}$ (Hz)")
    stim_strength = mo.ui.slider(0.0, 1.2, value=0.6, step=0.1, label="stimulus strength (std of stimulus term)")
    refr = mo.ui.slider(0.0, 12.0, value=8.0, step=0.5, label="refractory depth")
    bump = mo.ui.slider(0.0, 1.5, value=0.8, step=0.1, label="rebound bump at ~15 ms")
    seed = mo.ui.number(start=0, stop=10_000, value=0, label="random seed")
    mo.vstack([
        mo.md("**True single-neuron model**"),
        mo.hstack([minutes, base_rate, stim_strength], justify="start"),
        mo.hstack([refr, bump, seed], justify="start"),
    ])
    return base_rate, bump, minutes, refr, seed, stim_strength


@app.cell
def _(base_rate, bump, dt, glm, minutes, n_hist_lags, n_stim_lags, np, refr, seed, stim_strength):
    def true_stim_filter(strength):
        _t = np.arange(n_stim_lags) * dt
        _k = np.exp(-_t / 0.03) * np.sin(2 * np.pi * _t / 0.09)
        return _k * strength / np.linalg.norm(_k)

    def true_hist_filter(depth, bump_amp):
        _t = np.arange(1, n_hist_lags + 1) * dt
        return -depth * np.exp(-_t / 0.002) + bump_amp * np.exp(-(((_t - 0.015) / 0.006) ** 2))

    k_true = true_stim_filter(stim_strength.value)
    h_true = true_hist_filter(refr.value, bump.value)
    rng = np.random.default_rng(int(seed.value))
    n_bins = int(minutes.value * 60 / dt)
    stimulus = rng.standard_normal(n_bins)
    _drive = np.convolve(stimulus, k_true)[:n_bins]
    counts, rates = glm.simulate_glm_network(
        _drive[None, :], np.array([np.log(base_rate.value)]), h_true[None, None, :], dt, rng
    )
    n_train = int(0.8 * n_bins)
    return counts, h_true, k_true, n_bins, n_train, rates, rng, stimulus, true_hist_filter, true_stim_filter


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Simulate

    Half a second of the simulated neuron. The rate (green) rises and falls with the
    stimulus and collapses after every spike (ticks). The first 80% of the recording
    is used for fitting, and the last 20% is held out for testing.
    """)
    return


@app.cell
def _(counts, dt, go, np, rates):
    _n = 500
    _t = np.arange(_n) * dt
    _sp = _t[counts[0, :_n] > 0]
    _fig = go.Figure()
    _fig.add_trace(go.Scatter(x=_t, y=rates[0, :_n], name="λ[t] (Hz)", line=dict(color="#2f7d4f")))
    _fig.add_trace(go.Scatter(x=_sp, y=np.full(_sp.size, rates[0, :_n].max() * 1.05), mode="markers", name="spikes",
                              marker=dict(symbol="line-ns-open", size=14, color="#1d2420")))
    _fig.update_layout(height=260, xaxis_title="time (s)", yaxis_title="Hz", margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.15))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Fitting by maximum likelihood

    Stack everything the model can see in bin $t$ into one row $\mathbf{x}_t$ of a
    **design matrix** $X$: a constant 1 (for $b$), the stimulus convolved with each
    stimulus basis function, and the past spikes convolved with each history basis
    function. The model is then $\log\lambda_t = \mathbf{x}_t^\top \mathbf{w}$, where $\mathbf{w}$ holds
    all the weights. The log-likelihood is S1's formula in binned form:

    $$
    \ell(\mathbf{w}) = \sum_t \Big[\, n_t\, \mathbf{x}_t^\top\mathbf{w} \;-\; e^{\mathbf{x}_t^\top\mathbf{w}}\,\Delta \,\Big] + \text{const.}
    $$

    Its gradient and Hessian (the matrix of second derivatives) have closed forms:

    $$
    \nabla \ell = X^\top (\mathbf{n} - \boldsymbol{\lambda}\Delta), \qquad
    \nabla^2 \ell = -X^\top \operatorname{diag}(\boldsymbol{\lambda}\Delta)\, X .
    $$

    The Hessian is negative semi-definite for every $\mathbf{w}$, so $\ell$ is
    **concave**. It has no local maxima other than the global one, and Newton's
    method finds it in a handful of steps. That guarantee is the main reason the GLM
    became the standard encoding model. The inverse of $-\nabla^2\ell$ at the maximum
    is the approximate covariance of the estimate, which gives **error bars** at no
    extra cost.

    We fit two models to the same training data:

    - **stimulus only**: bias plus stimulus filter. This is an LNP model, as in S2.
    - **full GLM**: bias, stimulus filter and spike-history filter.

    The shaded bands are ±2 standard errors.
    """)
    return


@app.cell
def _(counts, dt, glm, hist_basis, n_train, stim_basis, stimulus):
    y = counts[0]
    X_full, names_full = glm.build_design(stimulus, counts, 0, stim_basis, hist_basis)
    X_stim, names_stim = glm.build_design(stimulus, counts, 0, stim_basis, None)
    fit_full = glm.fit_poisson_glm(X_full[:n_train], y[:n_train], dt)
    fit_stim = glm.fit_poisson_glm(X_stim[:n_train], y[:n_train], dt)
    return X_full, X_stim, fit_full, fit_stim, names_full, names_stim, y


@app.cell
def _(fit_full, fit_stim, go, h_true, hist_basis, hist_lag_ms, k_true, make_subplots, mo, names_full, names_stim, np, stim_basis, stim_lag_ms):
    def filter_with_band(fit, basis, sl):
        _f = basis @ fit["w"][sl]
        _se = np.sqrt(np.einsum("ij,jk,ik->i", basis, fit["cov"][sl, sl], basis))
        return _f, _se

    def add_band(fig, x, f, se, color, name, col, dash=None):
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[f + 2 * se, (f - 2 * se)[::-1]], fill="toself",
                                 fillcolor=color, opacity=0.2, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=col)
        fig.add_trace(go.Scatter(x=x, y=f, name=name, line=dict(color=color, dash=dash)), row=1, col=col)

    _kf, _kse = filter_with_band(fit_full, stim_basis, names_full["stim"])
    _ks, _ksse = filter_with_band(fit_stim, stim_basis, names_stim["stim"])
    _hf, _hse = filter_with_band(fit_full, hist_basis, names_full["hist"])

    _fig = make_subplots(rows=1, cols=2, subplot_titles=("stimulus filter k", "spike-history filter h"))
    _fig.add_trace(go.Scatter(x=stim_lag_ms, y=k_true, name="true", line=dict(color="#a23a2f", width=4)), row=1, col=1)
    add_band(_fig, stim_lag_ms, _kf, _kse, "#2f7d4f", "full GLM", 1)
    add_band(_fig, stim_lag_ms, _ks, _ksse, "#2f5f8a", "stimulus only", 1, dash="dash")
    _fig.add_trace(go.Scatter(x=hist_lag_ms, y=h_true, name="true h", line=dict(color="#a23a2f", width=4), showlegend=False), row=1, col=2)
    add_band(_fig, hist_lag_ms, _hf, _hse, "#2f7d4f", "full GLM h", 2)
    _fig.update_xaxes(title_text="lag (ms)")
    _fig.update_yaxes(title_text="change in log-rate", row=1, col=1)
    _fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    mo.vstack([
        _fig,
        mo.md(f"Newton steps to converge: full GLM **{fit_full['n_iter']}**, stimulus only **{fit_stim['n_iter']}**."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to notice.**

    - Both models get the stimulus filter's *shape* right, because the stimulus is Gaussian white noise and S2's conditions hold. But the stimulus-only filter comes out about 20% too small. Ignoring refractoriness makes the neuron look less responsive to the stimulus, because some of the stimulus's effect is cancelled by the dead time after each spike, and a model without history cannot tell these apart.
    - The history filter is recovered well from about 2 ms on. Its very first lag is the least certain: right after a spike the neuron almost never fires again, so there is almost no data about *how* negative that lag is. The error band says so honestly. The basis functions also smooth over very sharp features.
    - Set the refractory depth to 0 and the rebound to 0. The fitted history filter should then sit close to zero, mostly inside its error band. The band is drawn point by point, so an occasional lag poking just outside it is expected.

    ## 5. Checking the fit on held-out data

    Two checks, both on the 20% of data the models never saw:

    - **Bits per spike.** The gain in log-likelihood over a constant-rate model, divided by the number of spikes and by $\log 2$. Higher is better. Zero means no better than a constant rate.
    - **Time-rescaling KS test** from S1. Binned spikes are given random times within their 1 ms bin, then rescaled by each model's $\lambda$.
    """)
    return


@app.cell
def _(X_full, X_stim, dt, fit_full, fit_stim, glm, go, make_subplots, mo, n_train, np, pp, rng, y):
    _y_test = y[n_train:]
    _null = glm.null_loglik(_y_test, y[:n_train].sum() / (n_train * dt), dt)
    _spike_times = glm.jittered_spike_times(_y_test, dt, rng)
    _fig = make_subplots(rows=1, cols=2, subplot_titles=("stimulus only", "full GLM"), shared_yaxes=True)
    _rows = []
    for _c, (_name, _fit, _X) in enumerate([("stimulus only", fit_stim, X_stim), ("full GLM", fit_full, X_full)], start=1):
        _ll = glm.poisson_loglik(_fit["w"], _X[n_train:], _y_test, dt)
        _lam = np.exp(_X[n_train:] @ _fit["w"])
        _z = pp.time_rescale(_spike_times, _lam, dt)
        _m, _u, _band = pp.ks_plot_data(_z)
        _ks = pp.ks_statistic(_z)
        for _off in (-_band, _band):
            _fig.add_trace(go.Scatter(x=[0, 1], y=[_off, 1 + _off], line=dict(dash="dot", color="#888"), showlegend=False), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#aaa"), showlegend=False), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=_m, y=_u, line=dict(color="#2f7d4f" if _ks < _band else "#a23a2f", width=2.5), showlegend=False), row=1, col=_c)
        _rows.append({
            "model": _name,
            "held-out bits per spike": round(glm.bits_per_spike(_ll, _null, _y_test.sum()), 3),
            "KS distance": round(_ks, 3),
            "95% band": round(_band, 3),
            "passes?": "yes" if _ks < _band else "no",
        })
    _fig.update_xaxes(title_text="uniform quantile", range=[0, 1])
    _fig.update_yaxes(title_text="sorted u_k", range=[0, 1], row=1, col=1)
    _fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
    mo.vstack([_fig, mo.ui.table(_rows, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The stimulus-only model gets the stimulus filter right, yet it fails the KS
    test, just as the Poisson model failed in S1. It also predicts held-out spikes
    worse. Adding a few history weights fixes both problems. **A good filter estimate
    and a good model of the spike train are different things**, and only the
    likelihood-based checks tell them apart.

    ## 6. Ground-truth check: error versus recording length

    How much data does the GLM need? We refit the full model to recordings from 30
    seconds to 10 minutes long and measure each filter's **relative error**: the
    distance between estimate and truth, divided by the size of the true filter
    (0 is perfect). This uses the true model set above, with a fixed seed. The
    history error is measured from 3 ms on, where the data are informative.
    """)
    return


@app.cell
def _(base_rate, dt, glm, h_true, hist_basis, k_true, np, stim_basis):
    _minutes = [0.5, 1, 2, 5, 10]
    error_vs_length = []
    for _m in _minutes:
        _rng = np.random.default_rng(123)
        _n = int(_m * 60 / dt)
        _s = _rng.standard_normal(_n)
        _c, _ = glm.simulate_glm_network(np.convolve(_s, k_true)[:_n][None, :], np.array([np.log(base_rate.value)]),
                                         h_true[None, None, :], dt, _rng)
        _X, _nm = glm.build_design(_s, _c, 0, stim_basis, hist_basis)
        _f = glm.fit_poisson_glm(_X, _c[0], dt)
        _k = stim_basis @ _f["w"][_nm["stim"]]
        _h = hist_basis @ _f["w"][_nm["hist"]]
        _rel = lambda est, true: float(np.linalg.norm(est - true) / max(np.linalg.norm(true), 1e-12))
        # History error is measured from lag 3 ms on, where the data are informative.
        error_vs_length.append({"minutes": _m, "spikes": int(_c.sum()), "stimulus filter": _rel(_k, k_true), "history filter (lags ≥ 3 ms)": _rel(_h[2:], h_true[2:])})

    # Best possible error with these basis functions: least-squares projection of the true filter.
    _pk = stim_basis @ np.linalg.lstsq(stim_basis, k_true, rcond=None)[0]
    _ph = hist_basis @ np.linalg.lstsq(hist_basis, h_true, rcond=None)[0]
    basis_floor = {
        "stimulus filter": float(np.linalg.norm(_pk - k_true) / max(np.linalg.norm(k_true), 1e-12)),
        "history filter (lags ≥ 3 ms)": float(np.linalg.norm(_ph[2:] - h_true[2:]) / max(np.linalg.norm(h_true[2:]), 1e-12)),
    }
    return basis_floor, error_vs_length


@app.cell
def _(basis_floor, error_vs_length, go, mo):
    _fig = go.Figure()
    for _key, _c in [("stimulus filter", "#2f7d4f"), ("history filter (lags ≥ 3 ms)", "#9a5b00")]:
        _x = [r["minutes"] for r in error_vs_length]
        _fig.add_trace(go.Scatter(x=_x, y=[r[_key] for r in error_vs_length],
                                  mode="lines+markers", name=_key, line=dict(color=_c)))
        _fig.add_trace(go.Scatter(x=[_x[0], _x[-1]], y=[basis_floor[_key]] * 2, mode="lines",
                                  name=_key + ": best possible with this basis", line=dict(color=_c, dash="dash")))
    _fig.update_xaxes(type="log", title_text="recording length (minutes)")
    _fig.update_yaxes(type="log", title_text="relative error")
    _fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12))
    mo.vstack([_fig, mo.md(
        "Both errors fall quickly at first, then level off near the dashed lines. "
        "Each dashed line is the **best error any combination of the basis functions can achieve**: the true filters are not exactly sums of a few smooth bumps "
        "(the history filter's sharp refractory dip especially), so even infinite data cannot remove this part. "
        "It is the same kind of floor as in S2, a bias, but here its cause is the *basis* rather than the estimator. "
        "The remaining small gap above the dashed line arises because maximum likelihood picks the approximation that best predicts spikes, which differs slightly from the closest curve. "
        "A richer basis lowers the floor but raises the noise for short recordings. That trade-off is the subject of S4."
    )])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Coupling filters: connection or common input?

    Now two neurons, A and B, are recorded together. Each has its own stimulus
    filter (B's is the negative of A's) and refractory history. We fit each neuron
    with a **coupled GLM** that adds the other neuron's past spikes as a predictor.
    The fitted coupling filters are the model's estimate of $h_{BA}$ (effect of A's
    spikes on B) and $h_{AB}$ (the reverse).

    Two scenarios:

    - **True connection.** A excites B: after each A spike, B's log-rate rises by a bump peaking at 5 ms. B does not affect A.
    - **Hidden common input.** There is no connection at all. Instead both neurons receive a shared, slowly fluctuating input (an Ornstein–Uhlenbeck process, i.e. random noise smoothed with a 20 ms time constant) that is *not* in the model. A real-world example would be an unrecorded neuron that projects to both.

    The coupling filter is a valid *predictive* relationship in both cases. Only
    in the first is it a *connection*.
    """)
    return


@app.cell
def _(mo):
    scenario = mo.ui.dropdown(["true connection", "hidden common input"], value="true connection", label="scenario")
    coupling_strength = mo.ui.slider(0.0, 3.0, value=1.5, step=0.25, label="connection strength A→B (peak, log-rate)")
    common_strength = mo.ui.slider(0.0, 1.5, value=0.8, step=0.1, label="common input strength (std, log-rate)")
    mo.hstack([scenario, coupling_strength, common_strength], justify="start")
    return common_strength, coupling_strength, scenario


@app.cell
def _(common_strength, coupling_strength, dt, glm, hist_basis, k_true, n_hist_lags, np, scenario, seed, stim_basis, true_hist_filter):
    _rng = np.random.default_rng(int(seed.value) + 7)
    _n = int(5 * 60 / dt)
    _s = _rng.standard_normal(_n)
    _d = np.convolve(_s, k_true)[:_n]
    _lags = np.arange(1, n_hist_lags + 1) * dt
    _H = np.zeros((2, 2, n_hist_lags))
    _H[0, 0] = _H[1, 1] = true_hist_filter(8.0, 0.8)
    _drive = np.vstack([_d, -_d])
    if scenario.value == "true connection":
        _H[1, 0] = coupling_strength.value * np.exp(-(((_lags - 0.005) / 0.003) ** 2))
    else:
        _a = np.exp(-dt / 0.02)
        _e = _rng.standard_normal(_n) * common_strength.value * np.sqrt(1 - _a**2)
        _z = np.zeros(_n)
        for _t in range(1, _n):
            _z[_t] = _a * _z[_t - 1] + _e[_t]
        _drive = _drive + _z[None, :]
    _counts, _ = glm.simulate_glm_network(_drive, np.log([20.0, 20.0]), _H, dt, _rng)

    coupling_results = {}
    for _i, _j, _label in [(1, 0, "A → B"), (0, 1, "B → A")]:
        _X, _nm = glm.build_design(_s, _counts, _i, stim_basis, hist_basis, coupled=[_j])
        _f = glm.fit_poisson_glm(_X, _counts[_i], dt)
        _sl = _nm[f"couple_{_j}"]
        _est = hist_basis @ _f["w"][_sl]
        _se = np.sqrt(np.einsum("ij,jk,ik->i", hist_basis, _f["cov"][_sl, _sl], hist_basis))
        coupling_results[_label] = {"true": _H[_i, _j], "est": _est, "se": _se}
    coupling_spikes = _counts.sum(axis=1)
    return coupling_results, coupling_spikes


@app.cell
def _(coupling_results, coupling_spikes, go, hist_lag_ms, make_subplots, mo, np):
    _fig = make_subplots(rows=1, cols=2, subplot_titles=list(coupling_results.keys()), shared_yaxes=True)
    _summary = []
    for _c, (_label, _r) in enumerate(coupling_results.items(), start=1):
        _fig.add_trace(go.Scatter(x=np.r_[hist_lag_ms, hist_lag_ms[::-1]], y=np.r_[_r["est"] + 2 * _r["se"], (_r["est"] - 2 * _r["se"])[::-1]],
                                  fill="toself", fillcolor="#2f7d4f", opacity=0.2, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=hist_lag_ms, y=_r["true"], name="true connection", line=dict(color="#a23a2f", width=4), showlegend=_c == 1), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=hist_lag_ms, y=_r["est"], name="fitted coupling filter", line=dict(color="#2f7d4f"), showlegend=_c == 1), row=1, col=_c)
        _z = np.max(np.abs(_r["est"]) / _r["se"])
        _summary.append(f"{_label}: largest |estimate| is **{_z:.1f}** standard errors from zero")
    _fig.update_xaxes(title_text="lag after the other neuron's spike (ms)", range=[0, 40])
    _fig.update_yaxes(title_text="change in log-rate", row=1, col=1)
    _fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.3))
    mo.vstack([_fig, mo.md(f"Spikes: A **{coupling_spikes[0]}**, B **{coupling_spikes[1]}**. " + "; ".join(_summary) + ".")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the result.**

    - With a **true connection**, the A → B filter matches the true bump, and B → A sits at zero within its error band. The GLM recovers both the direction and the time course.
    - With **hidden common input**, both coupling filters come out positive, roughly symmetric, and many standard errors from zero, although no connection exists. The model has no term for the shared input. The best it can do is notice that a spike in one neuron signals that the shared input is currently high, which predicts more spikes in the other. The error bars cannot warn you about this, because they only measure noise *within* the model and say nothing about whether the model is right.

    Symmetric, slow coupling in both directions is a warning sign of common input. A
    sharp, one-directional filter at a plausible synaptic delay is more convincing,
    but it is not proof. P24 (Track B) studies this problem in larger networks with
    unobserved neurons.

    ## 8. Real data

    *Deferred, along with S1 and S2.* The forebrain ITD recordings in `data/` hold
    trial-averaged rates, not spike trains, so they cannot be fitted with a GLM
    directly. When real spike data are added, the first target is a population
    recorded under white-noise stimulation.

    ## 9. Interpretation

    - **The GLM is S1's likelihood with the stimulus and spike history inside $\log\lambda$.** That one change yields a concave fitting problem, error bars from the Hessian, and principled model comparison.
    - **Spike history is not optional.** Without it, the model can have the right stimulus filter and still fail as a model of the spike train.
    - **Coupling filters are predictive, not causal.** Unobserved inputs create apparent connections with tight error bars.
    - **What remains open:** with long filters, many neurons or short recordings, maximum likelihood overfits. S4 adds priors (regularization) to control this.

    ## 10. Exercises

    1. **Basis size.** Replace the 10-function history basis with 4 functions, then with 20. How do the held-out bits per spike and the error bands change? Which is closer to the truth at lags 1 to 3 ms?
    2. **Correlated stimulus.** Use S2's `make_stimulus(..., kind="correlated")` here. Does the GLM's stimulus filter stay unbiased where S2's plain STA did not? Why?
    3. **Bursting neuron.** Raise the rebound bump to 1.5 and the baseline rate to 40 Hz. Look at the simulated spike train. What does the model predict, and does the history filter capture it?
    4. **Partial fix for common input.** In the common-input scenario, add the *true* common input $z(t)$ as an extra column of the design matrix. What happens to the coupling filters? What does this suggest about recording more of the network?
    """)
    return


if __name__ == "__main__":
    app.run()
