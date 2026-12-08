"""S1: Spike trains as point processes (conditional intensity, likelihood, time rescaling)."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from neurostatsmodels import point_processes as pp

    return go, make_subplots, mo, np, pp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # S1: Spike trains as point processes

    *Track S, tutorial 1. See `CURRICULUM.md` for where this sits in the sequence.*

    ## 1. Question

    A neuron's output is a list of spike times. A raster plot of those times looks
    noisy, and the same stimulus never gives the same spikes twice. Before we can
    ask what a neuron encodes (S3) or decode a stimulus from it (S5), we need a
    probability model for a list of event times, and a way to check whether a
    proposed model actually fits.

    This tutorial answers three questions:

    1. What is the **conditional intensity**, and how does it differ from a firing rate?
    2. How do we **simulate** spike trains from a model whose rate changes over time and depends on the neuron's own past spikes?
    3. How can we tell whether a model **fits** a spike train? The tool is the *time-rescaling theorem*.

    Throughout, we simulate data from a model with known parameters, so every
    method can be checked against the truth.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Generative model

    A **spike train** on an interval $[0, T)$ is a sorted list of spike times
    $0 \le t_1 < t_2 < \dots < t_N < T$, in seconds. $T$ is the recording length (s)
    and $N$ is the number of spikes, which is itself random.

    A **point process** is a probability model for such a list. Every point process
    on a line is described by its **conditional intensity**

    $$
    \lambda(t \mid H_t) = \lim_{\Delta \to 0} \frac{P(\text{spike in } [t, t+\Delta) \mid H_t)}{\Delta}.
    $$

    $\lambda(t \mid H_t)$ is the instantaneous spiking probability per unit time (Hz)
    at time $t$, *given* $H_t$, the history of all spike times before $t$. For a small
    time bin of width $\Delta$ (s), $\lambda\,\Delta$ is approximately the probability of a
    spike in that bin.

    The difference from a plain "firing rate" is the conditioning on $H_t$. A neuron
    that just fired cannot fire again for a millisecond or two, so its conditional
    intensity right after a spike is zero, even when its average rate is high.

    We use three models of increasing richness:

    | Model | Conditional intensity | What it captures |
    |---|---|---|
    | Homogeneous Poisson | $\lambda(t \mid H_t) = \bar\lambda$ | constant rate, no memory |
    | Inhomogeneous Poisson | $\lambda(t \mid H_t) = \lambda_0(t)$ | rate changing with time (e.g. a stimulus), no memory |
    | Refractory | $\lambda(t \mid H_t) = \lambda_0(t)\, g(t - t_{\text{last}})$ | time-varying rate *and* dependence on the last spike |

    The symbols:

    - $\bar\lambda$ is a constant rate (Hz).
    - $\lambda_0(t)$ is the stimulus-driven rate (Hz). Here we use a sinusoid,
      $\lambda_0(t) = \bar\lambda\,[1 + m \sin(2\pi f t)]$, where $m$ is the modulation
      depth (a fraction between 0 and 1) and $f$ is the modulation frequency (Hz). This
      stands in for a neuron following a periodic stimulus.
    - $t_{\text{last}}$ is the time of the most recent spike before $t$ (s).
    - $g(\tau)$ is a **recovery function** of the time since the last spike, $\tau$ (s):

    $$
    g(\tau) = \begin{cases} 0 & \tau < t_{\text{abs}} \\ 1 - e^{-(\tau - t_{\text{abs}})/\tau_{\text{rel}}} & \tau \ge t_{\text{abs}} \end{cases}
    $$

    $t_{\text{abs}}$ is the *absolute refractory period* (s), a dead time when no spike
    can occur. $\tau_{\text{rel}}$ is the *relative refractory* time constant (s): how
    quickly excitability recovers afterward.

    Use the controls below to set the true parameters. Every plot further down
    updates when you change them.
    """)
    return


@app.cell
def _(mo):
    rate_slider = mo.ui.slider(5, 80, value=30, step=1, label=r"mean rate $\bar\lambda$ (Hz)")
    depth_slider = mo.ui.slider(0.0, 1.0, value=0.7, step=0.05, label=r"modulation depth $m$")
    freq_slider = mo.ui.slider(0.5, 10.0, value=2.0, step=0.5, label=r"modulation frequency $f$ (Hz)")
    tabs_slider = mo.ui.slider(0.0, 10.0, value=3.0, step=0.5, label=r"absolute refractory $t_{\text{abs}}$ (ms)")
    trel_slider = mo.ui.slider(0.5, 40.0, value=8.0, step=0.5, label=r"relative refractory $\tau_{\text{rel}}$ (ms)")
    duration_slider = mo.ui.slider(10, 120, value=40, step=10, label=r"recording length $T$ (s)")
    seed_input = mo.ui.number(start=0, stop=10_000, value=1, label="random seed")
    mo.vstack(
        [
            mo.md("**True model parameters**"),
            mo.hstack([rate_slider, depth_slider, freq_slider], justify="start"),
            mo.hstack([tabs_slider, trel_slider], justify="start"),
            mo.hstack([duration_slider, seed_input], justify="start"),
        ]
    )
    return (
        depth_slider,
        duration_slider,
        freq_slider,
        rate_slider,
        seed_input,
        tabs_slider,
        trel_slider,
    )


@app.cell
def _(
    depth_slider,
    duration_slider,
    freq_slider,
    np,
    pp,
    rate_slider,
    seed_input,
    tabs_slider,
    trel_slider,
):
    # Fine grid: dt must be much smaller than t_abs and 1/rate.
    dt = 1e-4
    T = float(duration_slider.value)
    mean_rate = float(rate_slider.value)
    depth = float(depth_slider.value)
    freq = float(freq_slider.value)
    t_abs = tabs_slider.value / 1000.0
    tau_rel = trel_slider.value / 1000.0
    t_grid = pp.make_time_grid(T, dt)

    def rate_fn(t):
        return pp.sinusoidal_rate(t, mean_rate, depth, freq)

    lambda0 = rate_fn(t_grid)
    rng = np.random.default_rng(int(seed_input.value))

    spikes_hom = pp.simulate_homogeneous_poisson(mean_rate, T, rng)
    spikes_inh = pp.simulate_by_thinning(rate_fn, mean_rate * (1 + depth), T, rng)
    spikes_ref = pp.simulate_refractory_process(lambda0, dt, t_abs, tau_rel, rng)
    trains = {
        "Homogeneous Poisson": spikes_hom,
        "Inhomogeneous Poisson": spikes_inh,
        "Refractory": spikes_ref,
    }
    return (
        T,
        depth,
        dt,
        freq,
        lambda0,
        mean_rate,
        rate_fn,
        rng,
        spikes_ref,
        t_abs,
        t_grid,
        tau_rel,
        trains,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Simulate

    ### What the three models look like

    The top panel shows two seconds of each spike train as a raster (one tick per
    spike). The bottom panel shows the conditional intensity of the refractory
    train over the same window. It follows $\lambda_0(t)$ (dashed) but drops to
    zero after every spike and then recovers. That dip is the history dependence
    that a plain firing rate cannot express.
    """)
    return


@app.cell
def _(dt, go, lambda0, make_subplots, pp, spikes_ref, t_abs, t_grid, tau_rel, trains):
    _win = 2.0
    _fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.06,
        subplot_titles=("Spike rasters", "Refractory model: conditional intensity λ(t | H_t)"),
    )
    _colors = ["#2f5f8a", "#9a5b00", "#2f7d4f"]
    for _i, (_name, _st) in enumerate(trains.items()):
        _s = _st[_st < _win]
        _fig.add_trace(
            go.Scatter(
                x=_s, y=[_i] * _s.size, mode="markers", name=_name,
                marker=dict(symbol="line-ns-open", size=14, color=_colors[_i], line=dict(width=1.5)),
            ),
            row=1, col=1,
        )
    _n = int(_win / dt)
    _lam = pp.conditional_intensity(spikes_ref, lambda0, dt, t_abs, tau_rel)
    _fig.add_trace(go.Scatter(x=t_grid[:_n], y=lambda0[:_n], name="λ₀(t)", line=dict(dash="dash", color="#888")), row=2, col=1)
    _fig.add_trace(go.Scatter(x=t_grid[:_n], y=_lam[:_n], name="λ(t | H_t)", line=dict(color="#2f7d4f")), row=2, col=1)
    _fig.update_yaxes(tickvals=[0, 1, 2], ticktext=list(trains.keys()), row=1, col=1)
    _fig.update_yaxes(title_text="Hz", row=2, col=1)
    _fig.update_xaxes(title_text="time (s)", row=2, col=1)
    _fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How the simulations work

    **Homogeneous Poisson.** Draw the count $N \sim \text{Poisson}(\bar\lambda T)$, then
    place $N$ times uniformly on $[0, T)$. This is exact.

    **Inhomogeneous Poisson by thinning** (Lewis and Shedler, 1979). Pick a bound
    $\lambda_{\max} \ge \lambda_0(t)$ for all $t$. Simulate a homogeneous process at rate
    $\lambda_{\max}$ (the *candidates*), then keep each candidate at time $t$ with
    probability $\lambda_0(t)/\lambda_{\max}$. The kept points form exactly an
    inhomogeneous Poisson process with rate $\lambda_0(t)$. The figure below shows one
    second of this: candidates under the curve are kept in proportion to the
    curve's height.

    **Refractory process.** History dependence breaks thinning's simple form, so we
    step through a fine grid of width $\Delta = 0.1$ ms. In each bin we compute
    $\lambda(t \mid H_t)$ from the spikes so far and place a spike with probability
    $1 - e^{-\lambda \Delta}$.
    """)
    return


@app.cell
def _(depth, go, mean_rate, np, pp, rate_fn):
    _rng = np.random.default_rng(7)
    _rmax = mean_rate * (1 + depth)
    _kept, _cand, _keep = pp.simulate_by_thinning(rate_fn, _rmax, 1.0, _rng, return_candidates=True)
    # Display heights only: kept points sit below the curve, rejected points above it.
    _y = np.where(_keep, _rng.uniform(size=_cand.size) * rate_fn(_cand), rate_fn(_cand) + _rng.uniform(size=_cand.size) * (_rmax - rate_fn(_cand)))
    _tt = np.linspace(0, 1, 500)
    _fig = go.Figure()
    _fig.add_trace(go.Scatter(x=_tt, y=rate_fn(_tt), name="λ₀(t)", line=dict(color="#2f7d4f")))
    _fig.add_hline(y=_rmax, line_dash="dash", line_color="#888", annotation_text="λ_max")
    _fig.add_trace(go.Scatter(x=_cand[_keep], y=_y[_keep], mode="markers", name="kept", marker=dict(color="#2f7d4f", size=8)))
    _fig.add_trace(go.Scatter(x=_cand[~_keep], y=_y[~_keep], mode="markers", name="rejected", marker=dict(color="#a23a2f", symbol="x", size=7)))
    _fig.update_layout(
        title="Thinning: candidates at rate λ_max, each kept with probability λ₀(t)/λ_max",
        xaxis_title="time (s)", yaxis_title="Hz", height=360, margin=dict(l=10, r=10, t=50, b=10),
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Descriptive statistics, and why they mislead

    Three classic summaries of a spike train:

    - **ISI distribution.** The histogram of inter-spike intervals $t_{k} - t_{k-1}$ (s).
      For a homogeneous Poisson process it is exponential.
    - **Coefficient of variation (CV).** The standard deviation of the ISIs divided by
      their mean (no units). Poisson gives 1, regular firing gives less than 1, and
      bursty firing gives more than 1.
    - **Fano factor.** The variance divided by the mean of spike counts in windows of
      fixed length (here 0.5 s; no units). Poisson gives 1 at every window length.

    These are often used to decide whether a neuron is "Poisson". Compare the table
    with the true models. The inhomogeneous train *is* Poisson, yet its CV and Fano
    factor are well above 1, because a rate that changes over time spreads out both
    the intervals and the counts. The refractory train has CV and Fano below 1 at
    the same mean rate. Raise the modulation depth $m$ and watch the inhomogeneous
    numbers grow even though the spiking mechanism has not changed.

    **Lesson:** CV and Fano factor mix up two different things, a rate that changes
    over time and dependence on spike history. Separating them needs a model of
    $\lambda(t \mid H_t)$.
    """)
    return


@app.cell
def _(T, go, make_subplots, mo, np, pp, trains):
    _rows = []
    _fig = make_subplots(rows=1, cols=2, subplot_titles=("ISI distributions", "Autocorrelogram (rate of later spikes after a spike)"))
    _colors = ["#2f5f8a", "#9a5b00", "#2f7d4f"]
    for _i, (_name, _st) in enumerate(trains.items()):
        _isi = np.diff(_st)
        _fig.add_trace(go.Histogram(x=_isi * 1000, xbins=dict(start=0, end=200, size=2), histnorm="probability density",
                                    name=_name, marker_color=_colors[_i], opacity=0.55), row=1, col=1)
        _lags, _ac = pp.autocorrelogram(_st, 0.06, 0.001, T)
        _fig.add_trace(go.Scatter(x=_lags * 1000, y=_ac, name=_name, line=dict(color=_colors[_i]), showlegend=False), row=1, col=2)
        _rows.append({
            "model": _name,
            "spikes": int(_st.size),
            "mean rate (Hz)": round(_st.size / T, 1),
            "ISI CV": round(pp.isi_cv(_st), 2),
            "Fano (0.5 s)": round(pp.fano_factor([_st], 0.5, T), 2),
        })
    _fig.update_layout(barmode="overlay", height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    _fig.update_xaxes(title_text="ISI (ms)", row=1, col=1)
    _fig.update_xaxes(title_text="lag (ms)", row=1, col=2)
    _fig.update_yaxes(title_text="Hz", row=1, col=2)
    mo.vstack([mo.ui.table(_rows, selection=None), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The likelihood of a spike train

    For any model of $\lambda(t \mid H_t)$, the log-likelihood of an observed spike train is

    $$
    \log L = \sum_{k=1}^{N} \log \lambda(t_k \mid H_{t_k}) \;-\; \int_0^T \lambda(t \mid H_t)\, dt.
    $$

    The first term rewards models that put high intensity where spikes occurred.
    The second term, the integrated intensity (the expected number of spikes),
    penalizes models that predict spikes where none occurred. This one formula is
    the basis for fitting every encoding model in this track, including the GLMs in
    S3.

    It also explains a practical trap. If a model puts $\lambda = 0$ where a spike
    occurred (for example, a refractory period longer than the shortest observed
    ISI), the log-likelihood is $-\infty$. When we fit $t_{\text{abs}}$ below, we keep it
    under the shortest ISI.

    ## 6. Checking fit: the time-rescaling theorem

    **Theorem** (Brown, Barbieri, Ventura, Kass and Frank, 2002). Define the
    *rescaled intervals*

    $$
    z_k = \int_{t_{k-1}}^{t_k} \lambda(t \mid H_t)\, dt, \qquad k = 1, \dots, N,
    $$

    with $t_0 = 0$. Each $z_k$ is the expected number of spikes between consecutive
    spikes under the model (no units). If $\lambda(t \mid H_t)$ is the *true*
    conditional intensity, the $z_k$ are independent draws from an Exponential(1)
    distribution, *whatever* the original process was.

    The idea is to stretch time wherever the model expects many spikes and squeeze
    it wherever it expects few. In the rescaled time, a correct model turns any
    spike train into a homogeneous Poisson process with rate 1.

    **The test.** Transform $u_k = 1 - e^{-z_k}$, which should be uniform on $[0,1]$.
    Sort the $u_k$ and plot them against the uniform quantiles $(k - \tfrac12)/N$. This
    is a **KS plot** (Kolmogorov–Smirnov). A correct model stays inside the 95% band
    $\pm 1.36/\sqrt{N}$ around the diagonal.

    ### Ground-truth check

    We take the **refractory** spike train simulated above and fit three models to
    it by maximum likelihood:

    1. **Homogeneous Poisson.** One parameter, $\hat\lambda = N/T$.
    2. **Inhomogeneous Poisson.** The rate shape $\lambda_0(t)$ is assumed known; only its scale is fit.
    3. **Refractory.** The rate shape is known; its scale, $t_{\text{abs}}$ and $\tau_{\text{rel}}$ are fit.

    Treating the rate shape as known is a simplification for this tutorial. In S3
    the GLM learns it from the stimulus.
    """)
    return


@app.cell
def _(T, dt, lambda0, np, pp, spikes_ref, t_abs, tau_rel):
    _shape = lambda0 / max(lambda0.mean(), 1e-12)
    _fits = {}

    _r = pp.fit_homogeneous_poisson(spikes_ref, T)
    _lam_hom = np.full(lambda0.size, _r)
    _fits["Homogeneous Poisson"] = (_lam_hom, f"rate = {_r:.1f} Hz")

    _scale = spikes_ref.size / (np.sum(_shape) * dt)
    _lam_inh = _scale * _shape
    _fits["Inhomogeneous Poisson"] = (_lam_inh, f"scale = {_scale:.1f} Hz")

    _ref = pp.fit_refractory_model(spikes_ref, _shape, dt)
    _lam_ref = pp.conditional_intensity(spikes_ref, _ref["scale"] * _shape, dt, _ref["t_abs"], _ref["tau_rel"])
    _fits["Refractory"] = (
        _lam_ref,
        f"t_abs = {1000 * _ref['t_abs']:.2f} ms (true {1000 * t_abs:.2f}), "
        f"τ_rel = {1000 * _ref['tau_rel']:.1f} ms (true {1000 * tau_rel:.1f})",
    )

    fit_results = []
    for _name, (_lam, _params) in _fits.items():
        _z = pp.time_rescale(spikes_ref, _lam, dt)
        fit_results.append({
            "name": _name,
            "z": _z,
            "loglik": pp.point_process_loglik(spikes_ref, _lam, dt),
            "ks": pp.ks_statistic(_z),
            "params": _params,
        })
    return (fit_results,)


@app.cell
def _(fit_results, go, make_subplots, mo, np, pp):
    _fig = make_subplots(rows=1, cols=3, subplot_titles=[r["name"] for r in fit_results], shared_yaxes=True)
    _rows = []
    for _j, _r in enumerate(fit_results):
        _m, _u, _band = pp.ks_plot_data(_r["z"])
        _c = _j + 1
        _fig.add_trace(go.Scatter(x=[0, 1], y=[_band, 1 + _band], line=dict(dash="dot", color="#888"), showlegend=False), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=[0, 1], y=[-_band, 1 - _band], line=dict(dash="dot", color="#888"), showlegend=False), row=1, col=_c)
        _fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#aaa"), showlegend=False), row=1, col=_c)
        _passes = _r["ks"] < _band
        _fig.add_trace(go.Scatter(x=_m, y=_u, mode="lines", line=dict(color="#2f7d4f" if _passes else "#a23a2f", width=2.5), showlegend=False), row=1, col=_c)
        _fig.update_xaxes(title_text="uniform quantile", range=[0, 1], row=1, col=_c)
        _rows.append({
            "model fit to refractory data": _r["name"],
            "fitted parameters": _r["params"],
            "log-likelihood": round(_r["loglik"], 1),
            "KS distance": round(_r["ks"], 3),
            "95% band": round(_band, 3),
            "passes?": "yes" if _passes else "no",
        })
    _fig.update_yaxes(title_text="sorted u_k", range=[0, 1], row=1, col=1)
    _fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
    mo.vstack([_fig, mo.ui.table(_rows, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the KS plots.** A curve inside the dotted band passes (green), and a
    curve outside fails (red). How each wrong model fails tells you what it is
    missing:

    - **Homogeneous Poisson** misses both the rate changes and the refractoriness.
    - **Inhomogeneous Poisson** gets the rate right but still predicts spikes
      immediately after spikes. The rescaled intervals then include too few very
      short values, so the curve bends away from the diagonal at the low end.
    - **Refractory** passes, and its fitted $t_{\text{abs}}$ and $\tau_{\text{rel}}$ land
      near the true values.

    Try these with the controls:

    - Set $t_{\text{abs}} = 0$ and a small $\tau_{\text{rel}}$. The process becomes nearly
      Poisson, and the inhomogeneous model starts to pass too.
    - Set $m = 0$. The homogeneous and inhomogeneous models become the same.
    - Shorten $T$. With fewer spikes the band widens, and wrong models can pass.
      A test with little data has little power to reject a wrong model.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Real data

    *Not yet included.* The next revision will load a few well-isolated units from a
    public Neuropixels recording (International Brain Lab or Allen, via the DANDI
    archive) and repeat Section 6: fit a Poisson model and a refractory model, then
    compare their KS plots. Your forebrain dataset in `data/` holds trial-averaged
    rates rather than spike times, so it cannot be used for this.

    ## 8. Interpretation

    - **A spiking model is a model of $\lambda(t \mid H_t)$.** Rate alone is not enough.
      The dependence on history is what separates a refractory neuron from a
      Poisson one at the same average rate.
    - **The likelihood is the same formula for every model.** It is $\sum \log\lambda$
      at the spikes minus $\int\lambda$. S3 fits GLMs by maximizing it.
    - **Time-rescaling turns any model into a goodness-of-fit test**, and the shape
      of a failure points to what the model is missing.
    - **CV and Fano factor are not tests of "Poisson-ness".** They respond to rate
      changes as well as to history dependence.
    - **What remains open:** we assumed the rate shape $\lambda_0(t)$ was known. In
      practice it must be learned from the stimulus, which is exactly the job of the
      encoding models in S2 and S3.

    ## 9. Exercises

    1. **Bursting.** Change the recovery function so that $g(\tau) > 1$ for a few
       milliseconds after the refractory period, which produces bursts. What
       happens to the CV and to the autocorrelogram? Which fitted model fails, and
       what shape does its KS curve have?
    2. **Bin size.** Refit the models with a coarser grid ($\Delta = 1$ ms, then 5 ms).
       At what bin size does the discrete approximation start to distort the
       likelihood and the fitted $t_{\text{abs}}$?
    3. **Power of the test.** For a fixed wrong model (inhomogeneous Poisson fit to
       refractory data), plot the KS distance against recording length $T$. How
       long a recording do you need to reject it reliably?
    4. **Trial-to-trial gain.** Multiply $\lambda_0(t)$ by a random gain on each of many
       trials, as in Project 3. Is a single pooled time-rescaling test sensitive to
       this? What would a per-trial test show?
    """)
    return


if __name__ == "__main__":
    app.run()
