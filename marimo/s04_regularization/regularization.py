"""S4: Regularization and MAP estimates for high-dimensional encoding models."""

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

    return glm, go, make_subplots, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # S4: Regularization and MAP estimates

    *Track S, tutorial 4. Builds on S3 (Poisson GLMs). See `CURRICULUM.md`.*

    ## 1. Question

    In S3 the stimulus filter had 8 weights, because a few smooth basis functions
    did the heavy lifting, and the price was a floor on accuracy. Real receptive
    fields often span space *and* time, and we may not know their shape well
    enough to pick a basis. Fitting one weight per pixel per time lag means hundreds
    of parameters, often from a few minutes of recording.

    1. Why does maximum likelihood **overfit** when there are many parameters and little data?
    2. How do **priors** (ridge, smoothness, sparsity) fix this, and which suits which receptive field?
    3. How do we choose **how strong** a prior should be, without knowing the truth?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Generative model

    The stimulus is a row of $P = 16$ pixels, each flickering independently
    (Gaussian white noise, variance 1) and updated every $\Delta = 10$ ms. Think of a
    bar of flickering light across a neuron's visual field. The neuron is the S3 GLM
    without spike history:

    $$
    \log \lambda_t = b + \sum_{p=1}^{P} \sum_{j=0}^{D-1} K[p, j]\; s_p[t - j],
    \qquad n_t \sim \text{Poisson}(\lambda_t \Delta).
    $$

    - $s_p[t]$ is the stimulus at pixel $p$ in bin $t$ (unitless).
    - $K[p, j]$ is the **spatiotemporal receptive field**: the weight on pixel $p$, $j$ bins in the past. There are $D = 15$ lags (150 ms), so $K$ has $16 \times 15 = 240$ entries.
    - $b$ is the baseline log-rate. $e^b = 10$ Hz is the rate when the stimulus term is zero.
    - $\lambda_t$ (Hz) and $n_t$ are the rate and spike count, as in S3.

    Two kinds of true receptive field are on offer:

    - **smooth**: a centre–surround profile in space (excited by the middle pixels, weakly suppressed by the flanks) times a biphasic profile in time. Neighbouring weights are similar.
    - **sparse**: only three nonzero weights, at two pixels. Most weights are exactly zero.

    Both are scaled so the stimulus term has the same strength.
    """)
    return


@app.cell
def _(mo):
    rf_kind = mo.ui.dropdown(["smooth", "sparse"], value="smooth", label="true receptive field")
    minutes = mo.ui.slider(0.5, 10.0, value=1.0, step=0.5, label="recording length (minutes)")
    seed = mo.ui.number(start=0, stop=10_000, value=0, label="random seed")
    mo.hstack([rf_kind, minutes, seed], justify="start")
    return minutes, rf_kind, seed


@app.cell
def _(np):
    n_pix, n_lags, dt = 16, 15, 0.01
    lag_ms = np.arange(n_lags) * dt * 1000

    def make_rf(kind):
        if kind == "smooth":
            _x = np.arange(n_pix)
            _t = np.arange(n_lags) * dt
            _space = np.exp(-((_x - 7.5) ** 2) / (2 * 1.8**2)) - 0.4 * np.exp(-((_x - 7.5) ** 2) / (2 * 4.5**2))
            _time = np.exp(-_t / 0.05) * np.sin(2 * np.pi * _t / 0.16)
            _K = np.outer(_space, _time)
        else:
            _K = np.zeros((n_pix, n_lags))
            _K[4, 2], _K[4, 3], _K[11, 5] = 1.0, 0.6, -0.8
        return _K * 0.8 / np.linalg.norm(_K)

    def rel_error(est, true):
        return float(np.linalg.norm(est - true) / np.linalg.norm(true))

    return dt, lag_ms, make_rf, n_lags, n_pix, rel_error


@app.cell
def _(dt, glm, make_rf, minutes, n_lags, n_pix, np, rf_kind, seed):
    K_true = make_rf(rf_kind.value)
    rng = np.random.default_rng(int(seed.value))
    n_bins = int(minutes.value * 60 / dt)
    stim = rng.standard_normal((n_bins, n_pix))
    X = glm.spatiotemporal_design(stim, n_lags)
    y = rng.poisson(np.exp(X @ np.r_[np.log(10.0), K_true.ravel()]) * dt)
    n_train = int(0.8 * n_bins)
    X_tr, y_tr, X_te, y_te = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    return K_true, X, X_te, X_tr, y, y_te, y_tr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Priors as penalties

    Bayes' rule says the posterior over weights is proportional to likelihood times
    prior. Its peak, the **maximum a posteriori (MAP)** estimate, maximizes

    $$
    \ell(\mathbf{w}) + \log p(\mathbf{w}),
    $$

    where $\ell$ is the S3 log-likelihood and $\mathbf{w}$ stacks $b$ and all entries of
    $K$. A prior is therefore a **penalty** added to the likelihood. We compare three,
    each with a strength $\alpha > 0$:

    | prior | penalty $-\log p(\mathbf{w})$ | believes that… |
    |---|---|---|
    | ridge (Gaussian) | $\tfrac{\alpha}{2} \sum_{p,j} K[p,j]^2$ | weights are small |
    | smoothness (Gaussian) | $\tfrac{\alpha}{2} \sum_{\text{neighbours}} (K[a] - K[c])^2$ | neighbouring pixels and lags have similar weights |
    | sparsity (Laplace, "L1") | $\alpha \sum_{p,j} \lvert K[p,j] \rvert$ | most weights are exactly zero |

    In the smoothness row, the sum runs over every pair of entries $a, c$ that are
    adjacent in space or time. The baseline $b$ is never penalized.

    Ridge and smoothness are Gaussian priors, so the objective stays concave and
    smooth and S3's Newton method still works. The L1 penalty has a kink at zero,
    so it is fitted by a *proximal gradient* method (FISTA). It takes gradient steps,
    then shrinks every weight toward zero and sets small ones exactly to zero.

    ## 4. Choosing the strength $\alpha$

    Too weak and the prior does nothing; too strong and it flattens the real
    receptive field. Two ways to choose without seeing the truth:

    - **Held-out likelihood (cross-validation).** Fit on the first 80% of the recording, score the log-likelihood on the last 20%, and pick the $\alpha$ that predicts best.
    - **Evidence (empirical Bayes).** For a Gaussian prior, compute the **marginal likelihood** $p(\mathbf{n} \mid \alpha) = \int p(\mathbf{n} \mid \mathbf{w})\, p(\mathbf{w} \mid \alpha)\, d\mathbf{w}$: how probable the data are under the prior, averaged over all weights it allows. It has no closed form for Poisson data, so we use the **Laplace approximation**, a Gaussian fitted at the MAP estimate. It needs only the training data.

    Below, we sweep $\alpha$ over a grid for both Gaussian priors. The third panel uses
    the true receptive field, which only a simulation allows, to show how good each
    choice really is.
    """)
    return


@app.cell
def _(K_true, X, X_te, X_tr, dt, glm, n_lags, n_pix, np, rel_error, y_te, y_tr):
    alphas = 10.0 ** np.arange(-0.5, 4.01, 0.5)
    sweep = {}
    for _name, _make in [
        ("ridge", lambda a: glm.ridge_penalty(X.shape[1], a)),
        ("smoothness", lambda a: glm.smoothness_penalty((n_pix, n_lags), a)),
    ]:
        _rows, _w0 = [], None
        for _a in alphas:
            _P = _make(_a)
            _f = glm.fit_poisson_glm(X_tr, y_tr, dt, penalty=_P, w0=_w0)
            _w0 = _f["w"]
            _rows.append({
                "alpha": float(_a),
                "evidence": glm.log_evidence_laplace(_f, _P),
                "test": glm.poisson_loglik(_f["w"], X_te, y_te, dt),
                "error": rel_error(_f["w"][1:].reshape(n_pix, n_lags), K_true),
                "w": _f["w"],
            })
        sweep[_name] = _rows

    l1_alphas = [3.0, 10.0, 30.0, 100.0, 300.0]
    l1_rows, _w0 = [], None
    for _a in l1_alphas:
        _f = glm.fit_poisson_glm_l1(X_tr, y_tr, dt, _a, w0=_w0)
        _w0 = _f["w"]
        l1_rows.append({
            "alpha": _a,
            "test": glm.poisson_loglik(_f["w"], X_te, y_te, dt),
            "error": rel_error(_f["w"][1:].reshape(n_pix, n_lags), K_true),
            "w": _f["w"],
        })
    fit_ml = glm.fit_poisson_glm(X_tr, y_tr, dt)
    return alphas, fit_ml, l1_rows, sweep


@app.cell
def _(go, l1_rows, make_subplots, sweep):
    _fig = make_subplots(rows=1, cols=3, subplot_titles=("evidence (training data)", "held-out log-likelihood", "true error (simulation only)"))
    _colors = {"ridge": "#2f5f8a", "smoothness": "#2f7d4f", "L1": "#9a5b00"}
    for _name, _rows in sweep.items():
        _a = [r["alpha"] for r in _rows]
        for _c, _key in enumerate(["evidence", "test", "error"], start=1):
            _fig.add_trace(go.Scatter(x=_a, y=[r[_key] for r in _rows], name=_name, mode="lines+markers",
                                      line=dict(color=_colors[_name]), showlegend=_c == 1), row=1, col=_c)
    _a1 = [r["alpha"] for r in l1_rows]
    _fig.add_trace(go.Scatter(x=_a1, y=[r["test"] for r in l1_rows], name="L1", mode="lines+markers", line=dict(color=_colors["L1"], dash="dash")), row=1, col=2)
    _fig.add_trace(go.Scatter(x=_a1, y=[r["error"] for r in l1_rows], name="L1", mode="lines+markers", line=dict(color=_colors["L1"], dash="dash"), showlegend=False), row=1, col=3)
    _fig.update_xaxes(type="log", title_text="prior strength α")
    _fig.update_yaxes(title_text="higher is better", row=1, col=1)
    _fig.update_yaxes(title_text="higher is better", row=1, col=2)
    _fig.update_yaxes(title_text="relative error (lower is better)", row=1, col=3)
    _fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the sweep.** In each panel, follow one colour from left (weak prior)
    to right (strong prior). The true error is U-shaped. On the left the estimate is
    noisy (**variance**), and on the right the prior flattens the real structure
    (**bias**). The evidence peak usually lands near the bottom of the error curve,
    using training data only. The held-out likelihood is noisier, because only 20% of
    a short recording is held out, but points the same way. Evidence is not available
    for L1 here, so L1 is chosen by held-out likelihood.

    ## 5. Maximum likelihood versus MAP

    Each method below uses its own chosen strength: evidence for ridge and
    smoothness, held-out likelihood for L1. All panels share one colour scale.
    Red is excitatory (the neuron fires more after a bright value at that pixel and
    lag) and blue is suppressive.
    """)
    return


@app.cell
def _(K_true, fit_ml, go, l1_rows, lag_ms, make_subplots, mo, n_lags, n_pix, np, rel_error, sweep):
    _pick_ev = lambda rows: max(rows, key=lambda r: r["evidence"])
    _ridge = _pick_ev(sweep["ridge"])
    _smooth = _pick_ev(sweep["smoothness"])
    _l1 = max(l1_rows, key=lambda r: r["test"])
    _panels = [
        ("true", K_true, None),
        ("maximum likelihood", fit_ml["w"][1:].reshape(n_pix, n_lags), None),
        ("ridge", _ridge["w"][1:].reshape(n_pix, n_lags), _ridge["alpha"]),
        ("smoothness", _smooth["w"][1:].reshape(n_pix, n_lags), _smooth["alpha"]),
        ("L1 (sparsity)", _l1["w"][1:].reshape(n_pix, n_lags), _l1["alpha"]),
    ]
    _vmax = float(np.max(np.abs(K_true))) * 1.2
    _fig = make_subplots(rows=1, cols=5, subplot_titles=[p[0] for p in _panels], shared_yaxes=True, horizontal_spacing=0.02)
    _table = []
    for _c, (_name, _K, _a) in enumerate(_panels, start=1):
        _fig.add_trace(go.Heatmap(z=_K, x=lag_ms, y=list(range(n_pix)), zmin=-_vmax, zmax=_vmax, colorscale="RdBu_r",
                                  showscale=_c == 5), row=1, col=_c)
        _fig.update_xaxes(title_text="lag (ms)", row=1, col=_c)
        if _c > 1:
            _table.append({
                "method": _name,
                "chosen α": "—" if _a is None else f"{_a:g}",
                "relative error vs truth": round(rel_error(_K, K_true), 3),
                "weights exactly zero": int(np.sum(_K == 0)),
            })
    _fig.update_yaxes(title_text="pixel", row=1, col=1)
    _fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
    mo.vstack([_fig, mo.ui.table(_table, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to notice with one minute of data:**

    - **Maximum likelihood** shows the receptive field buried in speckle. With 240 weights and a few hundred spikes, it fits the noise.
    - **Ridge** cuts the speckle by shrinking everything, including the real structure.
    - **Smoothness** gives the cleanest picture of the smooth receptive field, because its belief (neighbours are similar) is true.
    - **L1** wins clearly on the **sparse** receptive field (switch above), recovering the three weights and setting almost everything else to exactly zero. On the smooth receptive field it does worse than smoothness, because a smooth field is not sparse.
    - The smoothness prior on the sparse field is a **mismatched prior**. It smears the isolated weights and does no better than ridge.

    Lengthen the recording to 10 minutes. The gaps between maximum likelihood,
    ridge and smoothness shrink, because with enough data the likelihood
    outweighs a Gaussian prior. **Those priors matter most when data are scarce.**
    L1 on the sparse field stays well ahead even at 10 minutes. Knowing that most
    weights are zero removes most of the parameters, and that advantage does not
    wear off over this range.

    ## 6. Ground-truth check: error versus recording length

    This repeats the comparison at several recording lengths, for the receptive
    field chosen above, choosing each prior's strength as in Section 5. It refits
    about 150 models, so it runs on request.
    """)
    return


@app.cell
def _(mo):
    run_length = mo.ui.run_button(label="Run the recording-length comparison (about 20 s)")
    run_length
    return (run_length,)


@app.cell
def _(alphas, dt, glm, make_rf, mo, n_lags, n_pix, np, rel_error, rf_kind, run_length):
    mo.stop(not run_length.value, mo.md("*Press the button to run.*"))
    _K = make_rf(rf_kind.value)
    _lengths = [0.5, 1, 2, 4, 8]
    length_rows = []
    for _m in _lengths:
        _rng = np.random.default_rng(42)
        _n = int(_m * 60 / dt)
        _X = glm.spatiotemporal_design(_rng.standard_normal((_n, n_pix)), n_lags)
        _y = _rng.poisson(np.exp(_X @ np.r_[np.log(10.0), _K.ravel()]) * dt)
        _ntr = int(0.8 * _n)
        _row = {"minutes": _m, "spikes": int(_y.sum())}
        _row["maximum likelihood"] = rel_error(glm.fit_poisson_glm(_X[:_ntr], _y[:_ntr], dt)["w"][1:].reshape(n_pix, n_lags), _K)
        for _name, _make in [("ridge", lambda a: glm.ridge_penalty(_X.shape[1], a)),
                             ("smoothness", lambda a: glm.smoothness_penalty((n_pix, n_lags), a))]:
            _best, _w0 = None, None
            for _a in alphas:
                _P = _make(_a)
                _f = glm.fit_poisson_glm(_X[:_ntr], _y[:_ntr], dt, penalty=_P, w0=_w0)
                _w0 = _f["w"]
                _ev = glm.log_evidence_laplace(_f, _P)
                if _best is None or _ev > _best[0]:
                    _best = (_ev, _f["w"])
            _row[_name] = rel_error(_best[1][1:].reshape(n_pix, n_lags), _K)
        _best, _w0 = None, None
        for _a in [3.0, 10.0, 30.0, 100.0, 300.0]:
            _f = glm.fit_poisson_glm_l1(_X[:_ntr], _y[:_ntr], dt, _a, w0=_w0)
            _w0 = _f["w"]
            _te = glm.poisson_loglik(_f["w"], _X[_ntr:], _y[_ntr:], dt)
            if _best is None or _te > _best[0]:
                _best = (_te, _f["w"])
        _row["L1 (sparsity)"] = rel_error(_best[1][1:].reshape(n_pix, n_lags), _K)
        length_rows.append(_row)
    return (length_rows,)


@app.cell
def _(go, length_rows, mo, rf_kind):
    _fig = go.Figure()
    for _name, _c in [("maximum likelihood", "#5d6861"), ("ridge", "#2f5f8a"), ("smoothness", "#2f7d4f"), ("L1 (sparsity)", "#9a5b00")]:
        _fig.add_trace(go.Scatter(x=[r["minutes"] for r in length_rows], y=[r[_name] for r in length_rows],
                                  mode="lines+markers", name=_name, line=dict(color=_c)))
    _fig.update_xaxes(type="log", title_text="recording length (minutes)")
    _fig.update_yaxes(type="log", title_text="relative error vs true receptive field")
    _fig.update_layout(height=340, title=f"true receptive field: {rf_kind.value}", margin=dict(l=10, r=10, t=50, b=10),
                       legend=dict(orientation="h", y=-0.25))
    mo.vstack([_fig, mo.md(
        "Read across at a fixed error level: the horizontal distance between two lines is how much *more recording* "
        "the worse method needs to match the better one. On the smooth field, the smoothness prior with 30 seconds of data "
        "is about as accurate as maximum likelihood with 2 minutes: a well-matched prior is worth roughly four times the data, "
        "and the gap narrows as data grow. On the sparse field, L1 stays several times more accurate across the whole range. "
        "A mismatched prior (smoothness on the sparse field) gives almost no gain over ridge."
    )])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Real data

    *Deferred*, as in S1 to S3. A natural first dataset is a visual or auditory
    neuron recorded under white-noise stimulation, where the spatiotemporal receptive
    field is the target. The simulator here can also stand in for one: swap in your
    own receptive field and stimulus statistics in `make_rf`.

    ## 8. Interpretation

    - **A penalty is a prior.** Ridge, smoothness and L1 are three different beliefs about the receptive field, and MAP estimation makes the belief explicit.
    - **The right prior is worth a lot of data, and the wrong one is worth little.** Smoothness helps a smooth field and does nothing for a sparse one; L1 is the reverse.
    - **Prior strength is a model-selection question.** The evidence (from the Laplace approximation) chooses it from training data alone, and held-out likelihood confirms it.
    - **Bias and variance trade off along $\alpha$.** The U-shaped error curve is the bias–variance trade-off made visible.
    - **What remains open:** the MAP estimate is a single best guess. S5 uses the same curvature that powered the evidence to put **error bars on decoded stimuli**, and S13 shares one prior across many neurons (hierarchical models).

    ## 9. Exercises

    1. **Both at once.** Add a ridge penalty to the smoothness prior (`smoothness_penalty(..., ridge=...)`). Does a mixture of beliefs beat each one alone on both receptive-field types?
    2. **Separate space and time.** Give the smoothness prior different strengths along space and time (edit `smoothness_penalty` to take one strength per axis), and choose both by evidence. Which axis wants more smoothing?
    3. **Correlated stimulus.** Use spatially correlated pixels (smooth the white noise across pixels). How does that change maximum likelihood, and which prior helps most? Compare with S2's whitened STA.
    4. **Evidence versus held-out likelihood.** Over 20 seeds at 1 minute, how often do the two choices of $\alpha$ agree, and which one gives lower true error on average?
    """)
    return


if __name__ == "__main__":
    app.run()
