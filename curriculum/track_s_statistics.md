# Track S: Statistical Methods for Neural Data

> Part of the combined curriculum; see [`../CURRICULUM.md`](../CURRICULUM.md) for the learning
> order and the six-step tutorial template.

This track follows the methods taught in *Statistical analysis of neural data*
(Columbia, GU4293/GR5293/GR8201, Liam Paninski;
[course page](https://sites.stat.columbia.edu/liam/teaching/neurostat-fall26/)).
Each tutorial pairs one statistical method with one neuroscience use.

**Reader:** a graduate student who knows likelihood, Bayes' rule, linear algebra,
regression and PCA, and writes Python, but is new to neural data. Explain the
neuroscience and the method; don't re-teach basic probability or Python.

**Every tutorial:** simulate from a known generative model, fit, and check the
fit against ground truth *before* touching real data.

## Status

| ID | Tutorial | Builds on | Status | Notebook |
|----|----------|-----------|--------|----------|
| S1 | Spike trains as point processes | — | built (synthetic; real-data step pending) | `marimo/s01_point_processes/` |
| S2 | Spike-triggered average and covariance | S1 | built (synthetic; real-data step deferred) | `marimo/s02_sta_stc/` |
| S3 | Poisson GLMs | S1, S2 | built (synthetic; real-data step deferred) | `marimo/s03_poisson_glm/` |
| S4 | Regularization and MAP estimates | S3 | built (synthetic; real-data step deferred) | `marimo/s04_regularization/` |
| S5 | Decoding with the Laplace approximation | S3, P1 | built (synthetic; real-data step deferred) | `marimo/s05_laplace_decoding/` |
| S6 | Mixture models, EM and spike sorting | — | planned | |
| S7 | MCMC for neural data | S5 | planned | |
| S8 | State-space models I: Kalman filtering | S6 | planned | |
| S9 | State-space models II: HMMs and particle filters | S8 | planned | |
| S10 | Calcium imaging I: fluorescence to spikes | S4, S8 | planned | |
| S11 | Calcium imaging II: denoising and demixing | S10 | planned | |
| S12 | Integrate-and-fire as a stochastic process | S1, P10 | planned | |
| S13 | Hierarchical Bayesian models | S4, S7 | planned | |
| S14 | Latent variable models for populations | S8, P3 | planned | |
| S15 | Amortized inference | S10, S13 | planned | |
| S16 | Behavioral video | S8, S9 | planned | |
| S17 | Decoding at scale | S4, S14, P9 | planned | |

---

## S1: Spike Trains as Point Processes

**Course pairing:** point processes and conditional intensities; time-rescaling theorem.

### Generative model
- Homogeneous Poisson process with rate $\lambda$.
- Inhomogeneous Poisson with rate $\lambda(t)$ (e.g. a stimulus-locked rate).
- History-dependent process with conditional intensity
  $\lambda(t \mid H_t) = \lambda_0(t)\, g(t - t_{\text{last}})$ (refractoriness, bursting).

### Questions
- What is a conditional intensity, and how does it differ from a firing rate?
- How do we simulate an inhomogeneous or history-dependent process (thinning, time-rescaling)?
- How can we tell whether a proposed model actually fits a spike train?

### Methods
- Likelihood of a point process: $\log L = \sum_k \log \lambda(t_k) - \int_0^T \lambda(t)\,dt$.
- Discrete-time (binned) approximation and when it breaks down.
- Simulation by thinning (Lewis–Shedler) and by time-rescaling.
- Time-rescaling theorem: $z_k = \int_{t_{k-1}}^{t_k} \lambda(t \mid H_t)\,dt$ are i.i.d. Exp(1) under the true model; KS plot with confidence bands.
- Descriptive statistics: ISI distribution, coefficient of variation, Fano factor, autocorrelogram.

### Ground-truth checks
- Fit a homogeneous Poisson model to data from a refractory process; show the KS plot fails.
- Fit the correct history model; show it passes.
- Show how Fano factor and CV mislead for non-stationary rates.

### Real data
- A few well-isolated units from an IBL or Allen Neuropixels session (via DANDI): ISIs, KS plot of a Poisson model vs a refractory model.

### Key lessons
- A model of spikes is a model of $\lambda(t \mid H_t)$.
- Time-rescaling turns any point-process model into a goodness-of-fit test.
- Poisson is a baseline, not an assumption to take for granted.

---

## S2: Spike-Triggered Average and Covariance

**Course pairing:** bias, consistency, PCA; spike-triggered averaging and covariance.

### Generative model
- Linear–nonlinear–Poisson (LNP) neuron: $\lambda(t) = f(\mathbf{k}^\top \mathbf{x}(t))$ with white-noise or correlated stimuli $\mathbf{x}$.
- Variants with two filters (energy-model / symmetric nonlinearity).

### Questions
- When is the STA a consistent estimate of $\mathbf{k}$?
- What does STC find that the STA misses?
- How do correlated (naturalistic) stimuli bias these estimates?

### Methods
- STA, whitened STA, STC as PCA on spike-triggered stimuli vs the raw ensemble.
- Estimating the nonlinearity $f$ by histogram ratio.
- Significance of STC eigenvalues by shuffling.

### Ground-truth checks
- Recover $\mathbf{k}$ under Gaussian white noise; break it with non-Gaussian or correlated stimuli.
- Recover a two-filter subspace with STC where the STA is zero.

### Key lessons
- STA/STC are moment-based estimators with clear consistency conditions.
- These conditions motivate likelihood-based models (S3).

---

## S3: Poisson GLMs

**Course pairing:** GLMs; encoding models with spike-history effects; network connectivity.

### Generative model
$\lambda_i(t) = \exp\!\big(b_i + \mathbf{k}_i^\top \mathbf{x}(t) + \mathbf{h}_i^\top \mathbf{y}_i^{\text{hist}}(t) + \sum_{j\neq i} \mathbf{c}_{ij}^\top \mathbf{y}_j^{\text{hist}}(t)\big)$

stimulus filter $\mathbf{k}$, self-history filter $\mathbf{h}$, coupling filters $\mathbf{c}_{ij}$.

### Questions
- Why is maximum-likelihood fitting convex for the exponential link?
- How do history filters capture refractoriness, bursting and adaptation?
- When do coupling filters reflect real connections, and when do they reflect common input?

### Methods
- Design matrices with raised-cosine basis functions.
- Newton / L-BFGS on the log-likelihood; gradient and Hessian written out.
- Time-rescaling goodness-of-fit (from S1) and held-out log-likelihood in bits per spike.
- Comparison with the STA from S2.

### Ground-truth checks
- Recover known filters; show how error falls with recording length.
- Simulate from the fitted GLM and compare ISIs and autocorrelation with the data.
- Small coupled network: recover couplings, then add an unobserved common input and watch false couplings appear (sets up P24).

### Real data
- Your forebrain ITD recordings (`data/forebrain-data-from-roland/`) or IBL units.

### Key lessons
- The GLM is the workhorse encoding model because it is flexible *and* convex.
- Goodness-of-fit must be checked, not assumed.

---

## S4: Regularization and MAP Estimates

**Course pairing:** regularization and shrinkage (MAP); high-dimensional encoding models.

### Generative model
- The S3 GLM with long, high-dimensional filters (e.g. spatiotemporal receptive fields) and limited data.

### Questions
- Why does maximum likelihood overfit high-dimensional filters?
- Which priors (ridge, smoothness, sparsity) suit which filter structures?
- How do we choose regularization strength?

### Methods
- Penalized likelihood as MAP estimation; ridge, Laplacian smoothness, L1.
- Cross-validation vs evidence optimization (empirical Bayes).
- Bias–variance trade-off as a function of data length.

### Ground-truth checks
- Filter error vs data length for ML and each prior; mismatched priors.

### Key lessons
- Priors are assumptions about structure; the right one buys a lot of data.
- Regularization strength is a model-selection question.

---

## S5: Decoding with the Laplace Approximation

**Course pairing:** Laplace approximation and Fisher information; model-based decoding; information estimation.

### Generative model
- A population of GLM neurons (S3) or tuned Poisson neurons (P1) responding to a stimulus $s$ (static or time-varying) with prior $p(s)$.

### Questions
- How do we compute $\hat{s}_{\text{MAP}}$ and its uncertainty?
- When is the Gaussian (Laplace) approximation to the posterior accurate?
- How does posterior variance relate to Fisher information?

### Methods
- MAP decoding by convex optimization; posterior covariance from the inverse Hessian.
- For time-varying stimuli: banded Hessians and $O(T)$ solves.
- Comparison of posterior variance with $1/J(s)$ from P1.

### Ground-truth checks
- Coverage of Laplace credible intervals vs true stimulus; failure with few spikes or multimodal posteriors.

### Key lessons
- Encoding models give decoders for free via Bayes' rule.
- Laplace is fast and often good; know when it fails (S7 checks it).

---

## S6: Mixture Models, EM and Spike Sorting

**Course pairing:** mixture models, EM, Dirichlet processes; spike sorting and clustering.

### Generative model
- Extracellular voltage = sum of neuron-specific waveform templates at spike times + correlated noise; features from PCA of detected snippets.

### Questions
- How does EM fit a Gaussian mixture, and why does it work?
- How many neurons are there? (BIC, cross-validated likelihood, Dirichlet-process intuition.)
- What makes sorting hard: overlapping spikes, drift, similar waveforms?

### Methods
- Spike detection by thresholding; snippet extraction; PCA features.
- EM for Gaussian mixtures written out; comparison with k-means.
- Template matching for overlapping spikes (conceptual).

### Ground-truth checks
- Confusion matrices against known spike identities; accuracy vs SNR and firing rate.

### Real data
- A SpikeForest recording with ground-truth units; compare with a modern sorter's output (via SpikeInterface) if it installs cleanly.

### Key lessons
- Spike sorting is a latent-variable inference problem.
- EM is a general tool reused in S8, S9 and S14.

---

## S7: MCMC for Neural Data

**Course pairing:** MCMC (Metropolis–Hastings, hit-and-run); firing-rate estimation; decoding.

### Generative model
- Bayesian firing-rate estimation: smooth rate $\lambda(t)$ with a Gaussian-process-like prior on $\log\lambda$.
- The S5 decoding posterior.

### Questions
- How do samplers explore a posterior, and how do we know they've converged?
- When does MCMC disagree with the Laplace answer from S5?

### Methods
- Random-walk Metropolis–Hastings; Hamiltonian Monte Carlo (via a library) as comparison.
- Hit-and-run for constrained (e.g. nonnegative) posteriors.
- Diagnostics: trace plots, autocorrelation, effective sample size, $\hat R$.

### Ground-truth checks
- Posterior coverage; compare with Laplace in the few-spike regime.

### Key lessons
- MCMC is the reference answer when approximations are in doubt, at a cost.

---

## S8: State-Space Models I: Kalman Filtering

**Course pairing:** state-space models; spike decoding; fast Kalman filtering for smoothing.

### Generative model
- Linear-Gaussian dynamics $\mathbf{z}_t = A\mathbf{z}_{t-1} + \boldsymbol{\epsilon}_t$, observations $\mathbf{y}_t = C\mathbf{z}_t + \boldsymbol{\eta}_t$.
- Poisson observations $y_{it} \sim \text{Poisson}(\exp(\mathbf{c}_i^\top \mathbf{z}_t + d_i))$ (Poisson LDS).

### Questions
- How do filtering and smoothing differ, and when do you need each?
- How do we learn $A$ and $C$ from data (EM)?
- How do we handle Poisson spikes (Laplace / Gaussian approximations)?

### Methods
- Kalman filter and RTS smoother written out; EM for the LDS.
- Laplace-approximate filtering for Poisson observations.
- Decoding a hidden trajectory (e.g. position) from population spikes.

### Ground-truth checks
- Recover latent trajectories and parameters (up to invariances); show the non-identifiability of $C$ and $\mathbf{z}$ up to rotation.

### Key lessons
- State-space models are the time-series version of latent variable models.
- Many smoothing problems (voltage, calcium, keypoints) reduce to Kalman filtering.

---

## S9: State-Space Models II: HMMs and Particle Filters

**Course pairing:** state-space models, SMC / particle filtering; spike decoding; voltage smoothing.

### Generative model
- Hidden Markov model with Poisson emissions (discrete network states).
- Nonlinear state-space model, e.g. a noisy voltage trace with a nonlinear observation.

### Questions
- How do we infer discrete hidden states and their transition structure?
- When do we need sampling-based filtering instead of Kalman?

### Methods
- Forward–backward algorithm, Viterbi, EM (Baum–Welch).
- Bootstrap particle filter; degeneracy and resampling.

### Ground-truth checks
- State-recovery accuracy and dwell-time distributions vs truth; particle filter vs Kalman on a linear case.

### Key lessons
- Discrete and continuous latent dynamics use the same filtering logic.
- Sets up P28 (metastable dynamics) and S16 (behavioral syllables).

---

## S10: Calcium Imaging I: From Fluorescence to Spikes

**Course pairing:** calcium imaging deconvolution.

### Generative model
- Calcium as an AR(1)/AR(2) process driven by spikes: $c_t = \gamma c_{t-1} + s_t$; fluorescence $F_t = \alpha c_t + b + \epsilon_t$.

### Questions
- What spike information survives slow calcium dynamics and noise?
- How do nonnegativity and sparsity help?

### Methods
- Nonnegative deconvolution (OASIS-style) and L1-penalized deconvolution.
- Comparison with the repo's existing `SpikeDeconvolver` (`neurostatsmodels/decomposition.py`).
- Kalman smoothing view of the same model.

### Ground-truth checks
- Spike-detection accuracy vs SNR and frame rate; timing precision.

### Real data
- A public dataset with simultaneous electrophysiology and imaging (ground truth), or Allen Brain Observatory traces.

### Key lessons
- Deconvolution is regularized inversion of a known forward model.

---

## S11: Calcium Imaging II: Denoising and Demixing

**Course pairing:** compression and denoising; demixing (CNMF and related).

### Generative model
- Movie $Y \approx AC + B + E$: spatial footprints $A$, temporal traces $C$, background $B$, noise $E$.

### Questions
- How much of an imaging movie is signal vs noise (low-rank structure)?
- How do we separate overlapping cells?

### Methods
- SVD / low-rank compression and denoising.
- Nonnegative matrix factorization; the idea behind CNMF (adding the S10 temporal model).

### Ground-truth checks
- Synthetic movies with known footprints; recovery vs cell overlap and SNR.

### Real data
- A small crop of Allen Brain Observatory data.

### Key lessons
- Imaging pipelines are matrix factorizations with neuroscience-informed constraints.

---

## S12: Integrate-and-Fire as a Stochastic Process

**Course pairing:** Markov processes, first-passage times, Fokker–Planck; integrate-and-fire models.

### Generative model
- Leaky integrate-and-fire neuron with noisy input (Ornstein–Uhlenbeck membrane potential).

### Questions
- What is the ISI distribution of a noisy LIF neuron?
- How do we compute the likelihood of spike times for an LIF model?

### Methods
- First-passage-time density; Fokker–Planck equation solved numerically.
- Comparison with simulation (reuse `neurostatsmodels/adexlif.py`).
- Relation to the GLM (S3) as an approximation.

### Real data
- Allen Cell Types recordings (current injection responses).

### Key lessons
- Mechanistic models have tractable likelihoods, at a cost.

---

## S13: Hierarchical Bayesian Models

**Course pairing:** hierarchical Bayesian models; multiple encoding models.

### Generative model
- Many neurons (or sessions) whose GLM parameters are drawn from a shared population distribution.

### Questions
- When does sharing information across neurons help?
- How much shrinkage is right, and who decides?

### Methods
- No pooling vs complete pooling vs partial pooling.
- Empirical Bayes; full Bayes by MCMC (from S7).

### Ground-truth checks
- Parameter error per neuron vs data per neuron for each approach.

### Key lessons
- Partial pooling is most valuable for the neurons with the least data.

---

## S14: Latent Variable Models for Populations

**Course pairing:** extends PCA; supports P3, P21 and P25.

### Generative model
- Factor analysis; Gaussian-process factor analysis (smooth latents); Poisson variants.

### Questions
- How many dimensions does population activity have?
- What is the difference between PCA, FA and GPFA, and when does it matter?

### Methods
- FA by EM; GPFA; cross-validated dimensionality; participation ratio.

### Ground-truth checks
- Recover known latent dimensionality across noise levels and neuron counts.

### Key lessons
- "Dimensionality" depends on the model and the noise; estimate it with held-out data.

---

## S15: Amortized Inference

**Course pairing:** amortized inference; spike sorting, stimulus decoding.

### Generative model
- Any simulator from earlier tutorials (S10 calcium model, a P-track network).

### Questions
- Can a neural network learn to invert a simulator?
- How do we check whether its posteriors are calibrated?

### Methods
- Train a network on simulated (data, parameter) pairs; neural posterior estimation.
- Calibration checks (simulation-based calibration).

### Ground-truth checks
- Compare with exact or MCMC posteriors where available.

### Key lessons
- Amortization trades up-front training for fast inference on new data.

---

## S16: Behavioral Video

**Course pairing:** behavioral video analysis (pose estimation, behavior segmentation).

### Generative model
- Keypoint trajectories from a smooth latent pose plus tracking errors (outliers, dropouts).
- Behavior as an autoregressive HMM ("syllables").

### Questions
- How do we clean noisy pose-tracking output?
- How do we split continuous behavior into repeated units?

### Methods
- Kalman smoothing of keypoints (S8) with outlier handling.
- Autoregressive HMM segmentation (S9).

### Real data
- Public pose-tracking outputs (keypoints already extracted; no video model training).

### Key lessons
- Behavior analysis reuses the same state-space tools as neural analysis.

---

## S17: Decoding at Scale

**Course pairing:** decoding methods.

### Setup
- Many neurons across many sessions and animals (IBL Neuropixels data).

### Questions
- How do linear, reduced-rank and neural-network decoders compare as data grow?
- How do we combine data across sessions with different neurons?

### Methods
- Ridge and reduced-rank regression; small neural-network decoders; cross-validation.
- Aligning latent spaces across sessions (CCA-style alignment).

### Key lessons
- At scale, the decoder's inductive biases and the alignment across sessions matter more than raw model size.
