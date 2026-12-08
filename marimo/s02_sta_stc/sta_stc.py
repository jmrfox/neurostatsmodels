"""S2: Spike-triggered average and covariance (LNP model, consistency, bias)."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from neurostatsmodels import encoding as enc

    return enc, go, make_subplots, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # S2: Spike-triggered average and covariance

    *Track S, tutorial 2. Builds on S1 (point processes). See `CURRICULUM.md`.*

    ## 1. Question

    A neuron in a sensory area responds to some features of its input and ignores
    others. A standard experiment plays a random, rapidly changing stimulus (a
    flickering light, or noisy sound) and records the spikes. Which features was
    the neuron responding to?

    The oldest answers use simple averages: the **spike-triggered average** (STA)
    and the **spike-triggered covariance** (STC). They are fast and need no model
    fitting, but they are only correct under specific conditions on the stimulus.
    This tutorial asks:

    1. When is the STA a **consistent** estimate of the neuron's filter, meaning it converges to the truth as the recording grows?
    2. What does the STC find that the STA misses?
    3. How do correlated or non-Gaussian stimuli **bias** these estimates, so that more data no longer helps?

    The answers explain why S3 moves to likelihood-based models.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Generative model: the linear–nonlinear–Poisson (LNP) neuron

    Time is divided into bins of width $\Delta$ (here 10 ms). In bin $t$:

    $$
    \mathbf{x}_t = \big(s_t,\, s_{t-1},\, \dots,\, s_{t-D+1}\big), \qquad
    \lambda_t = f(\mathbf{k}^\top \mathbf{x}_t), \qquad
    n_t \sim \text{Poisson}(\lambda_t \Delta).
    $$

    - $s_t$ is the stimulus value in bin $t$ (unitless, mean 0, variance 1). Think of it as the brightness of a flickering light.
    - $\mathbf{x}_t$ is the **stimulus history**: the $D$ most recent stimulus values, a vector of length $D$ (here $D = 25$, covering 250 ms).
    - $\mathbf{k}$ is the neuron's **temporal filter** (length $D$, unit norm). Its entry $k_j$ says how strongly the stimulus $j$ bins ago drives the neuron. The product $\mathbf{k}^\top\mathbf{x}_t$ is a single number: how well the recent stimulus matches the filter.
    - $f$ is a fixed **nonlinearity** that turns that match into a firing rate $\lambda_t$ (Hz). It is never negative.
    - $n_t$ is the spike count in bin $t$. Given the rate, the counts are Poisson, exactly as in S1's inhomogeneous Poisson model, with $\lambda_0(t)$ now set by the stimulus.

    The model is "linear" (the filter), "nonlinear" ($f$) and "Poisson" (the spikes),
    hence LNP. Our goal is to recover $\mathbf{k}$ from the stimulus and spikes alone.

    The nonlinearities on offer:

    | name | $f(u)$ | behavior |
    |---|---|---|
    | exponential | $20\,e^{u}$ | fires more as the match increases, never silent |
    | threshold | $60\,\max(u - 0.5,\, 0)^2$ | silent until the match passes a threshold |

    The stimulus kinds:

    | kind | distribution of $s_t$ |
    |---|---|
    | gaussian | independent normal values (Gaussian white noise) |
    | correlated | Gaussian, but each value is correlated with the previous one (correlation 0.8), so the signal is smooth |
    | skewed | independent, but drawn from a lopsided (shifted exponential) distribution |
    | binary | independent values of +1 or −1 |
    """)
    return


@app.cell
def _(mo):
    stim_kind = mo.ui.dropdown(["gaussian", "correlated", "skewed", "binary"], value="gaussian", label="stimulus kind")
    nl_kind = mo.ui.dropdown(["threshold", "exponential"], value="threshold", label=r"nonlinearity $f$")
    minutes_slider = mo.ui.slider(1, 30, value=5, step=1, label="recording length (minutes)")
    tau_slider = mo.ui.slider(20, 80, value=40, step=5, label="filter decay time (ms)")
    seed_box = mo.ui.number(start=0, stop=10_000, value=0, label="random seed")
    mo.vstack([
        mo.md("**Experiment settings**"),
        mo.hstack([stim_kind, nl_kind], justify="start"),
        mo.hstack([minutes_slider, tau_slider, seed_box], justify="start"),
    ])
    return minutes_slider, nl_kind, seed_box, stim_kind, tau_slider


@app.cell
def _(enc, minutes_slider, nl_kind, np, seed_box, stim_kind, tau_slider):
    dt = 0.01
    n_lags = 25
    tau = tau_slider.value / 1000.0
    k_true = enc.make_temporal_filter(n_lags, dt, tau=tau, period=3 * tau)
    f = enc.nonlinearity(nl_kind.value)
    rng = np.random.default_rng(int(seed_box.value))

    n_bins = int(minutes_slider.value * 60 / dt)
    stimulus = enc.make_stimulus(n_bins + n_lags - 1, rng, kind=stim_kind.value)
    X = enc.lagged_design(stimulus, n_lags)
    rate = f(X @ k_true)
    counts = enc.simulate_lnp_counts(rate, dt, rng)
    lag_ms = np.arange(n_lags) * dt * 1000
    return X, counts, dt, f, k_true, lag_ms, n_lags, rate, stimulus, tau


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Simulate

    Two seconds of the experiment. The top panel is the stimulus $s_t$. The middle
    panel is the firing rate $\lambda_t$ that the model computes from it. The bottom
    panel is the spike count $n_t$ in each 10 ms bin. The rate rises whenever the
    recent stimulus resembles the filter (shown on the right). Spikes follow the
    rate, but noisily.
    """)
    return


@app.cell
def _(counts, dt, go, k_true, lag_ms, make_subplots, n_lags, np, rate, stimulus):
    _n = int(2.0 / dt)
    _t = (n_lags - 1 + np.arange(_n)) * dt
    _fig = make_subplots(
        rows=3, cols=2, column_widths=[0.72, 0.28], shared_xaxes="columns",
        specs=[[{}, {"rowspan": 3}], [{}, None], [{}, None]],
        subplot_titles=("stimulus s_t", "true filter k", "rate λ_t (Hz)", "spike count n_t"),
        vertical_spacing=0.08,
    )
    _fig.add_trace(go.Scatter(x=_t, y=stimulus[n_lags - 1 : n_lags - 1 + _n], line=dict(color="#5d6861", width=1)), row=1, col=1)
    _fig.add_trace(go.Scatter(x=_t, y=rate[:_n], line=dict(color="#2f7d4f")), row=2, col=1)
    _fig.add_trace(go.Bar(x=_t, y=counts[:_n], marker_color="#2f5f8a"), row=3, col=1)
    _fig.add_trace(go.Scatter(x=lag_ms, y=k_true, line=dict(color="#a23a2f", width=3)), row=1, col=2)
    _fig.update_xaxes(title_text="time (s)", row=3, col=1)
    _fig.update_xaxes(title_text="time before spike (ms)", row=1, col=2)
    _fig.update_layout(height=480, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The spike-triggered average

    The STA is the average stimulus history just before a spike, with each bin
    weighted by its spike count, minus the overall average stimulus history:

    $$
    \widehat{\mathbf{k}}_{\text{STA}} = \frac{\sum_t n_t\, \mathbf{x}_t}{\sum_t n_t} - \frac{1}{T_{\text{bins}}}\sum_t \mathbf{x}_t .
    $$

    $T_{\text{bins}}$ is the number of time bins. The subtraction makes the STA zero
    for a neuron that ignores the stimulus.

    **Why it can work.** If the stimulus histories $\mathbf{x}_t$ are Gaussian with
    covariance matrix $C$ (a $D \times D$ matrix of how stimulus values at different
    lags co-vary), then for *any* nonlinearity $f$ the expected STA is proportional to
    $C\mathbf{k}$. This result is known as Bussgang's theorem (Bussgang, 1952; applied
    to the STA by Chichilnisky, 2001). Two consequences follow:

    - With **Gaussian white noise**, $C$ is the identity matrix, so the STA points along $\mathbf{k}$ itself.
    - With **correlated** Gaussian noise, the STA points along $C\mathbf{k}$, a blurred version of the filter. Multiplying by $C^{-1}$ undoes the blur. The result is the **whitened STA**, $C^{-1}\widehat{\mathbf{k}}_{\text{STA}}$.

    The theorem needs the stimulus distribution to be Gaussian (more generally,
    elliptically symmetric). Skewed and binary stimuli break that assumption, and
    then nothing guarantees that either estimate points along $\mathbf{k}$.

    Only the *shape* of $\mathbf{k}$ is identifiable, not its scale, because the scale
    can be absorbed into $f$. So we compare shapes using the **alignment**: the
    absolute cosine of the angle between estimate and truth. An alignment of 1 means
    a perfect shape, and 0 means unrelated.

    The right panel estimates the nonlinearity $f$ itself. We project every stimulus
    history onto the estimated filter, group the projections into bins, and divide
    spike count by time spent in each bin. This is the *histogram ratio*.
    """)
    return


@app.cell
def _(X, counts, dt, enc, f, go, k_true, lag_ms, make_subplots, mo, np):
    sta = enc.spike_triggered_average(X, counts)
    wsta = enc.whitened_sta(X, counts)
    _scale = lambda v: v * np.sign(v @ k_true) / np.linalg.norm(v)

    _u = X @ (wsta / np.linalg.norm(wsta)) * np.sign(wsta @ k_true)
    _centers, _rate_hat, _ = enc.estimate_nonlinearity(_u, counts, dt)

    _fig = make_subplots(rows=1, cols=2, subplot_titles=("filter estimates (unit norm)", "estimated nonlinearity"))
    _fig.add_trace(go.Scatter(x=lag_ms, y=k_true, name="true k", line=dict(color="#a23a2f", width=4)), row=1, col=1)
    _fig.add_trace(go.Scatter(x=lag_ms, y=_scale(sta), name="STA", line=dict(color="#2f5f8a", dash="dash")), row=1, col=1)
    _fig.add_trace(go.Scatter(x=lag_ms, y=_scale(wsta), name="whitened STA", line=dict(color="#2f7d4f")), row=1, col=1)
    _uu = np.linspace(_centers.min(), _centers.max(), 200)
    _fig.add_trace(go.Scatter(x=_uu, y=f(_uu), name="true f", line=dict(color="#a23a2f", width=3)), row=1, col=2)
    _fig.add_trace(go.Scatter(x=_centers, y=_rate_hat, name="histogram ratio", mode="markers", marker=dict(color="#2f7d4f", size=7)), row=1, col=2)
    _fig.update_xaxes(title_text="time before spike (ms)", row=1, col=1)
    _fig.update_xaxes(title_text="projection onto estimated filter", row=1, col=2)
    _fig.update_yaxes(title_text="Hz", row=1, col=2)
    _fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    mo.vstack([
        _fig,
        mo.md(
            f"Spikes: **{int(counts.sum())}**. Alignment with the true filter: "
            f"STA **{enc.filter_alignment(sta, k_true):.3f}**, "
            f"whitened STA **{enc.filter_alignment(wsta, k_true):.3f}**."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Ground-truth check: consistency and bias

    An estimator is **consistent** if its error shrinks to zero as the recording
    grows. Below, for every stimulus kind, we simulate recordings from 20 seconds
    to 30 minutes long, three times each. We then plot the *misalignment*
    $1 - \text{alignment}$ (0 is perfect) against recording length on log–log axes.

    - A **consistent** estimator gives a line that keeps falling: its error is only noise, and noise averages away.
    - A **biased** estimator gives a line that flattens: past some point, more data no longer helps, because the estimate converges to the wrong filter.

    This uses the nonlinearity and filter chosen above, but not the stimulus kind
    or recording length.
    """)
    return


@app.cell
def _(enc, f, k_true, n_lags, np):
    _lengths_s = np.array([20, 60, 200, 600, 1800])
    _dt = 0.01
    consistency = []
    for _kind in ["gaussian", "correlated", "skewed", "binary"]:
        for _L in _lengths_s:
            _errs_sta, _errs_w = [], []
            for _rep in range(3):
                _rng = np.random.default_rng(1000 + _rep)
                _s = enc.make_stimulus(int(_L / _dt) + n_lags - 1, _rng, kind=_kind)
                _X = enc.lagged_design(_s, n_lags)
                _n = enc.simulate_lnp_counts(f(_X @ k_true), _dt, _rng)
                _errs_sta.append(1 - enc.filter_alignment(enc.spike_triggered_average(_X, _n), k_true))
                _errs_w.append(1 - enc.filter_alignment(enc.whitened_sta(_X, _n), k_true))
            consistency.append({"kind": _kind, "seconds": int(_L), "sta": float(np.mean(_errs_sta)), "wsta": float(np.mean(_errs_w))})
    return (consistency,)


@app.cell
def _(consistency, go, make_subplots):
    _colors = {"gaussian": "#2f7d4f", "correlated": "#a23a2f", "skewed": "#9a5b00", "binary": "#2f5f8a"}
    _fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("STA", "whitened STA"))
    for _kind, _c in _colors.items():
        _rows = [r for r in consistency if r["kind"] == _kind]
        _x = [r["seconds"] / 60 for r in _rows]
        _fig.add_trace(go.Scatter(x=_x, y=[r["sta"] for r in _rows], name=_kind, line=dict(color=_c), mode="lines+markers"), row=1, col=1)
        _fig.add_trace(go.Scatter(x=_x, y=[r["wsta"] for r in _rows], name=_kind, line=dict(color=_c), mode="lines+markers", showlegend=False), row=1, col=2)
    _fig.update_xaxes(type="log", title_text="recording length (minutes)")
    _fig.update_yaxes(type="log", title_text="misalignment 1 − cos(angle)", row=1, col=1)
    _fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the plot.**

    - **Gaussian white noise** (green) keeps falling in both panels: the STA is consistent, as Bussgang's theorem promises.
    - **Correlated noise** (red) flattens out in the left panel. The plain STA converges to the blurred filter $C\mathbf{k}$, not $\mathbf{k}$. Whitening (right panel) removes the bias, and the line falls again.
    - **Skewed noise** (orange) flattens in *both* panels. Whitening cannot help, because the problem is the shape of the stimulus distribution, not its correlations. The size of this bias depends on the nonlinearity: switch between threshold and exponential and compare.
    - **Binary noise** (blue) is also non-Gaussian, but it is symmetric, and its bias is much smaller here. It is small, but not guaranteed to be zero.

    Remember this pattern of an error that stops shrinking. It is the signature of
    an estimator that answers a slightly different question from the one you asked.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. When the STA sees nothing: spike-triggered covariance

    Some neurons respond to a feature regardless of its sign. A classic example is a
    "complex cell" in visual cortex, which responds to an edge whether it is
    light-to-dark or dark-to-light. Model this with two filters and a squaring
    ("energy") nonlinearity:

    $$
    \lambda_t = r_0 + a\big[(\mathbf{k}_1^\top \mathbf{x}_t)^2 + (\mathbf{k}_2^\top \mathbf{x}_t)^2\big].
    $$

    $r_0$ is a baseline rate (5 Hz), $a$ a gain (15 Hz), and $\mathbf{k}_1, \mathbf{k}_2$ two
    filters at right angles to each other (the sine and cosine versions of the filter above).
    Because positive and negative matches drive the neuron equally, the spike-triggered
    stimuli are symmetric about zero, and **the STA is zero** apart from noise.

    The STC looks at the *spread* of the spike-triggered stimuli instead of their
    mean. It compares their covariance matrix with the covariance $C$ of all stimuli:

    $$
    \Delta C = \text{Cov}_{\text{spike-weighted}}(\mathbf{x}_t) - C.
    $$

    Along a direction the neuron responds to, the stimuli that caused spikes are
    *more spread out* than average, so $\Delta C$ has a large positive eigenvalue there.
    Along directions the neuron ignores, the eigenvalue is near zero. The
    eigenvectors with large eigenvalues span the neuron's **feature subspace**.

    To judge "large", we compare with a **null distribution**. We shift the spike
    train in time relative to the stimulus, which destroys any relation between
    them while keeping the spike count, and recompute the largest eigenvalue 20 times.

    Only the *subspace* is identifiable, not the individual filters. Any rotation of
    $\mathbf{k}_1, \mathbf{k}_2$ within their plane gives the same model. So we measure
    recovery as the fraction of each true filter that lies in the recovered subspace
    (1 means entirely inside).
    """)
    return


@app.cell
def _(dt, enc, minutes_slider, n_lags, np, seed_box, tau):
    _rng = np.random.default_rng(int(seed_box.value) + 1)
    k1 = enc.make_temporal_filter(n_lags, dt, tau=tau, period=3 * tau, phase="sin")
    _k2 = enc.make_temporal_filter(n_lags, dt, tau=tau, period=3 * tau, phase="cos")
    k2 = _k2 - k1 * (k1 @ _k2)
    k2 = k2 / np.linalg.norm(k2)
    _n_bins = int(minutes_slider.value * 60 / dt)
    _s = enc.make_stimulus(_n_bins + n_lags - 1, _rng, kind="gaussian")
    X_e = enc.lagged_design(_s, n_lags)
    counts_e = enc.simulate_lnp_counts(5 + 15 * ((X_e @ k1) ** 2 + (X_e @ k2) ** 2), dt, _rng)
    sta_e = enc.spike_triggered_average(X_e, counts_e)
    eig_e, vec_e = enc.spike_triggered_covariance(X_e, counts_e)
    null_e = enc.stc_null_eigenvalues(X_e, counts_e, _rng, n_shuffles=20)
    return counts_e, eig_e, k1, k2, null_e, sta_e, vec_e


@app.cell
def _(counts_e, eig_e, enc, go, k1, k2, lag_ms, make_subplots, mo, np, null_e, sta_e, vec_e):
    _thr = float(np.max(null_e))
    _sig = np.flatnonzero(np.abs(eig_e) > _thr)
    _basis = vec_e[:, _sig] if _sig.size else vec_e[:, :1]
    _rec = enc.subspace_alignment(_basis, [k1, k2])

    _fig = make_subplots(rows=1, cols=3, subplot_titles=("STC eigenvalues", "true filters", "best match inside recovered subspace"))
    _fig.add_trace(go.Scatter(x=list(range(1, eig_e.size + 1)), y=eig_e, mode="markers", marker=dict(color="#2f5f8a", size=8), name="eigenvalue"), row=1, col=1)
    _fig.add_hrect(y0=-_thr, y1=_thr, fillcolor="#888", opacity=0.15, line_width=0, row=1, col=1)
    for _k, _c, _nm in [(k1, "#a23a2f", "k₁"), (k2, "#9a5b00", "k₂")]:
        _fig.add_trace(go.Scatter(x=lag_ms, y=_k, line=dict(color=_c, width=3), name=_nm), row=1, col=2)
        _fig.add_trace(go.Scatter(x=lag_ms, y=enc.align_to_subspace(_basis, _k), line=dict(color=_c, dash="dash"), name=_nm + " recovered"), row=1, col=3)
    _fig.update_xaxes(title_text="rank (by size)", row=1, col=1)
    _fig.update_xaxes(title_text="time before spike (ms)", row=1, col=2)
    _fig.update_xaxes(title_text="time before spike (ms)", row=1, col=3)
    _fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    mo.vstack([
        _fig,
        mo.md(
            f"Spikes: **{int(counts_e.sum())}**. Size of the STA: **{np.linalg.norm(sta_e):.3f}** "
            f"(a real filter would have size near 1). Largest null eigenvalue (grey band): **{_thr:.3f}**. "
            f"Eigenvalues outside the band: **{_sig.size}**. "
            f"Fraction of k₁ and k₂ inside the recovered subspace: **{_rec[0]:.3f}** and **{_rec[1]:.3f}**."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two eigenvalues stand clear of the grey null band, and the subspace they span
    contains almost all of both true filters. The STA, meanwhile, is about as large
    as noise. Shorten the recording and watch the two eigenvalues sink toward the
    band. STC needs much more data than the STA, because it estimates a $D \times D$
    matrix rather than a length-$D$ vector.

    ## 7. Real data

    *Deferred.* When real recordings are added to the curriculum, this section will
    apply the STA and STC to a public dataset with white-noise stimulation (for
    example, retinal ganglion cells). In the meantime, the simulator in
    `neurostatsmodels/encoding.py` can stand in for one: swap in your own filters,
    nonlinearity and stimulus statistics.

    ## 8. Interpretation

    - **The STA is a moment estimator with a precise validity condition.** It is consistent for Gaussian stimuli (after whitening if they are correlated) and for any nonlinearity. Outside that condition it converges to the wrong answer.
    - **Bias does not shrink with data.** On a log–log plot of error against data, bias shows up as a floor, and noise as a falling line. This diagnostic works for any estimator.
    - **STC recovers feature subspaces the STA cannot see**, at a much higher cost in data. It identifies a subspace, not individual filters.
    - **What remains open:** natural stimuli are neither Gaussian nor white, and real neurons have spike-history effects (S1). Both problems point to a model fitted by likelihood, which is consistent whatever the stimulus distribution, provided the model is correct. That is the Poisson GLM in S3.

    ## 9. Exercises

    1. **Whitening noise.** Generate a correlated stimulus with correlation 0.95 (`make_stimulus(..., kind="correlated", rho=0.95)`). The whitened STA becomes noisy because $C^{-1}$ amplifies noise. Add a small `ridge` to `whitened_sta` and find the value that minimizes the misalignment. This is a preview of S4 (regularization).
    2. **Suppressive directions.** Build a neuron that is *suppressed* by one feature, e.g. $\lambda = 20\,e^{\mathbf{k}_1^\top\mathbf{x}} / (1 + (\mathbf{k}_2^\top\mathbf{x})^2)$. What sign does the second STC eigenvalue take?
    3. **Data needed for STC.** For the energy neuron, find the shortest recording at which both eigenvalues clear the null band in at least 9 of 10 seeds. How does that scale with the filter length $D$?
    4. **History effects.** Make the spikes refractory by passing $\lambda_t$ through S1's `simulate_refractory_process` at a fine time step. Does the STA stay consistent? Why might it?
    """)
    return


if __name__ == "__main__":
    app.run()
