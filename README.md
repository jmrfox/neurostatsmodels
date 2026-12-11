# neurostatsmodels

Tutorials for learning neural data science and modeling. See [`CURRICULUM.md`](CURRICULUM.md) for the three tracks, the learning order, and the status of each tutorial.

## Setup

```bash
uv sync
```

## Notebooks

| Directory | Role |
|-----------|------|
| `marimo/` | Interactive marimo notebooks (preferred for new work) |
| `jupyter/` | Legacy Jupyter + Jupytext pairs |

Interactivity: marimo `mo.ui` widgets, plus [wigglystuff](https://koaning.github.io/wigglystuff/) via `mo.ui.anywidget(...)`.

Edit S1 (point processes, time rescaling):

```bash
uv run marimo edit marimo/s01_point_processes/point_processes.py
```

Edit S2 (spike-triggered average and covariance):

```bash
uv run marimo edit marimo/s02_sta_stc/sta_stc.py
```

Edit S3 (Poisson GLMs, coupling):

```bash
uv run marimo edit marimo/s03_poisson_glm/poisson_glm.py
```

Edit S4 (regularization and MAP estimates):

```bash
uv run marimo edit marimo/s04_regularization/regularization.py
```

Edit S5 (decoding with the Laplace approximation):

```bash
uv run marimo edit marimo/s05_laplace_decoding/laplace_decoding.py
```

Edit Project 1 (ITD / Fisher information):

```bash
uv run marimo edit marimo/p01_tuning_fi_coding/itd_information.py
```

Edit Project 3 (shared variability / latent gain):

```bash
uv run marimo edit marimo/p03_shared_variability/latent_gain.py
```

Edit Project 10 (E/I network regimes):

```bash
uv run marimo edit marimo/p10_ei_regimes/ei_regimes.py
```

Edit Project 11 (persistent activity / bistability):

```bash
uv run marimo edit marimo/p11_persistent_activity/persistent_activity.py
```

Optional intro tutorial:

```bash
uv run marimo tutorial intro
```
