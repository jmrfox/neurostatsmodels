# neurostatsmodels Curriculum

A series of tutorials for learning neural data science and modeling. The
statistics track follows *Statistical analysis of neural data* (Columbia,
Liam Paninski; [course page](https://sites.stat.columbia.edu/liam/teaching/neurostat-fall26/)).

**Reader:** a graduate student who knows statistics (likelihood, Bayes' rule,
regression, PCA) and Python, but is new to neural data.

## Three tracks

| Track | Focus | Detail |
|-------|-------|--------|
| **A: Coding and decoding** | Tuning curves, Fisher information, shared variability, Bayesian decoding | [`curriculum/track_a_coding.md`](curriculum/track_a_coding.md) |
| **S: Statistical methods** | Point processes, GLMs, regularization, EM, MCMC, state-space models, calcium imaging, behavior | [`curriculum/track_s_statistics.md`](curriculum/track_s_statistics.md) |
| **B: Spiking networks** | Recurrent E/I networks, attractors, reservoirs, trained SNNs, inferring network structure | [`curriculum/track_b_networks.md`](curriculum/track_b_networks.md) |

The original plans are kept unchanged in [`curriculum/archive/`](curriculum/archive/).

## The six-step tutorial template

Every tutorial, in every track, follows the same shape:

1. **Question.** What phenomenon, and why it matters (briefly).
2. **Generative model.** The equations and assumptions, stated explicitly.
3. **Simulate and fit.** Generate data with known parameters; apply the method.
4. **Check against ground truth.** Show when the method recovers the truth and when it fails.
5. **Real data** (when useful). Apply the method to a public or lab dataset.
6. **Interpret and exercises.** What happened, why, what remains ambiguous, and suggested modifications that change the science, not the software.

Interactive marimo controls are used for parameters that change the science.

## Code conventions

- Reusable code (simulators, fitting, plotting) goes in the `neurostatsmodels/` package; notebooks stay thin.
- Notebooks are marimo (`marimo/<id>_<topic>/`); Jupyter only where a library doesn't work with marimo.
- New tutorials use folder IDs `s01_`, `s02_`, …; existing `p01_`, `p10_` folders keep their names.

## Learning order

Within a phase, tutorials can be done in any order.

| Phase | Tutorials |
|-------|-----------|
| 1. Spikes as point processes | S1 ✅, P1 ✅, S2 ✅, P2 (port to marimo) |
| 2. Encoding models | S3 ✅, S4 ✅, P1.5 |
| 3. Decoding and uncertainty | S5 ✅, P8, S7, P9 |
| 4. Hidden variables | S6, P3 ✅, S8, S9, S14, P4, S13 |
| 5. From raw signals to spikes | S10, S11, S16, S15 |
| 6. Networks and inference | P10 ✅, P11 ✅, P12–P22, S12, then P23–P34, S17, P5, P6, Capstone |

✅ = built. Per-tutorial status is in each track file.

## Datasets

| Dataset | Used in |
|---------|---------|
| Forebrain ITD recordings (`data/forebrain-data-from-roland/`) | P1, P5, S3 |
| [SpikeForest](https://spikeforest.flatironinstitute.org/) (ground-truth spike sorting) | S6 |
| [Allen Brain Observatory](http://observatory.brain-map.org/visualcoding) (calcium imaging) | S10, S11, S14 |
| [Allen Cell Types](http://celltypes.brain-map.org/) (single-cell electrophysiology) | S12 |
| [International Brain Lab](https://int-brain-lab.github.io/iblenv/public_docs/public_introduction.html) (Neuropixels, decision task) | S1, S3, S17, P33 |
| [DANDI archive](https://dandiarchive.org/) | general source |

Dataset packages are added to `pyproject.toml` only when the first tutorial that needs them is built.
