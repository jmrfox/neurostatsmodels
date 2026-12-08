# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # snnTorch: minimal spiking network
#
# PyTorch + snnTorch version of `brian_snn_minimal`: a population of leaky integrate-and-fire (LIF)
# neurons driven by Poisson input spikes through a sparse weight matrix.
#
# **snnTorch basics:** time is discretized into steps (`dt`). Each step you inject input, update
# synaptic currents (here: one `Linear` layer), then call a spiking activation such as `snn.Leaky`.
# Membrane and spikes are plain `torch.Tensor`s — there is no unit system like Brian's `mV` / `ms`
# (threshold is typically 1.0 in normalized units). This notebook is for simulation; training would
# wrap the same loop with `loss.backward()` and surrogate gradients on the spike nonlinearity.
#
# ## How this differs from `brian_snn_minimal` (same story, different machinery)
#
# Both notebooks build a **feedforward** circuit: many Poisson inputs → sparse synapses → a layer of
# LIF neurons. The **topology** is similar; the **dynamics and software model** are not the same.
#
# ### Time
#
# - **Brian** treats the model as **continuous-time** differential equations. You specify `dv/dt` and
#   `dge/dt`; the simulator picks a small internal step (often 0.1 ms) and can deliver input spikes
#   at sub-step resolution via event scheduling.
# - **snnTorch** is **discrete-time by design**: you choose one `dt` (here 1 ms) and update everything
#   once per bin. Poisson input is approximated as **Bernoulli** spikes per step with probability
#   `rate × dt`. Finer `dt` → better Poisson approximation, slower loop.
#
# ### Neuron and synapse physics
#
# - **Brian** uses a **conductance-based** postsynaptic variable `ge` that **decays** (`tau_e = 2 ms`)
#   and **pulls voltage** toward `E_e` via `ge * (E_e - v)`. Each presynaptic spike does `ge += 0.06`
#   (a conductance bump, not a fixed mV jump). Voltage `v` is in **mV**, with threshold, reset, and
#   **5 ms refractory** where `dv/dt` is frozen.
# - **snnTorch** uses a **current-based** discrete LIF: synaptic input is `W @ spikes` added to
#   membrane each step; `snn.Leaky` leaks with `beta = exp(-dt/tau_m)` and fires when `mem` crosses
#   **threshold = 1** (arbitrary units, not mV). There is **no separate synaptic filter state** in
#   this minimal network—each input spike is an instantaneous current pulse. Default `Leaky` reset
#   behavior also **does not replicate** Brian's fixed refractory period unless you add it.
#
# So `syn_weight = 0.06` is only a **loose analogy** to Brian's `ge += 0.06`; it scales current, not
# conductance, and the two models will **not** match spike times or rates one-for-one.
#
# ### Programming model
#
# - **Brian**: declare objects and equations; `run(duration)` integrates the **magic network**.
#   Monitors attach to objects. Units are checked at compile time.
# - **snnTorch**: **PyTorch** tensors + an explicit `for step in range(n_steps)` loop (or an
#   `nn.Module` you call each step). Synapses are a **`nn.Linear`** (here masked to 0.1 connectivity).
#   The same loop supports **GPU batching** and **autograd** for training SNNs with surrogate
#   gradients—Brian is aimed at mechanistic simulation, not backprop through spikes.
#
# ### When to reach for which
#
# - **Brian**: biophysical detail, heterogeneous equations per cell type, STDP, precise event times,
#   publication-style conductance models, coupling to continuous quantities with units.
# - **snnTorch**: prototype SNNs as **trainable networks**, share code with PyTorch, large batches,
#   surrogate-gradient learning; accept normalized abstractions unless you implement extra state
#   (synaptic filters, mV scaling, refractory) yourself.

# %%
import torch
import torch.nn as nn
import snntorch as snn
import snntorch.spikegen as spikegen

# Reproducible Poisson draws and sparse connectivity.
torch.manual_seed(42)

# %% [markdown]
# ## Network and input
#
# | Brian (`brian_snn_minimal`) | This notebook |
# |---|---|
# | `PoissonGroup` | `spikegen.rate` (Bernoulli spikes per step) |
# | `Synapses` + `on_pre` | `nn.Linear` with a fixed sparse mask |
# | conductance `ge` + LIF `v` in mV | current into `snn.Leaky` (normalized membrane) |
#
# We use `dt = 1 ms` and `beta = exp(-dt / tau_m)` so the leak matches a 10 ms membrane time constant.

# %%
n_neurons = 40
n_inputs = 800
rate_hz = 40.0
p_connect = 0.1
syn_weight = 0.06  # analogous scale to Brian's `ge += 0.06` (not a literal conductance here)

dt_ms = 1.0
dt_s = dt_ms / 1000.0
run_time_s = 1.0
n_steps = int(run_time_s / dt_s)
tau_m_s = 0.010

# Per-step spike probability for each input: rate (Hz) × dt (s).
spike_prob = rate_hz * dt_s
rates = torch.full((1, n_inputs), spike_prob)
# Shape: [num_steps, batch, n_inputs]
spk_in = spikegen.rate(rates, num_steps=n_steps)

# Synapses: dense Linear, then multiply by a fixed sparse mask (Bernoulli(p) per pair).
fc = nn.Linear(n_inputs, n_neurons, bias=False)
mask = (torch.rand(n_neurons, n_inputs) < p_connect).float()
fc.weight.data = mask * syn_weight

beta = torch.exp(torch.tensor(-dt_s / tau_m_s))
# `Leaky` is a single-step LIF: integrates input current, emits a spike when mem crosses threshold.
lif = snn.Leaky(beta=beta, threshold=1.0, learn_beta=False)

# %% [markdown]
# ## Simulate
#
# Explicit time loop (common in snnTorch examples). We record spikes and membrane each step, like
# Brian's `SpikeMonitor` / `StateMonitor`. Use `torch.inference_mode()` when you are not training.

# %%
mem = torch.zeros(1, n_neurons)
spk_rec = []
mem_rec = []

with torch.inference_mode():
    for step in range(n_steps):
        # Input at this time step: shape [batch, n_inputs].
        cur = fc(spk_in[step])
        spk, mem = lif(cur, mem)
        spk_rec.append(spk.squeeze(0))
        mem_rec.append(mem.squeeze(0))

spk_rec = torch.stack(spk_rec)  # [time, neurons]
mem_rec = torch.stack(mem_rec)

# Raster coordinates: indices where spk_rec > 0.
spike_t, spike_i = (spk_rec > 0).nonzero(as_tuple=True)
spike_t_ms = spike_t.numpy() * dt_ms
spike_i = spike_i.numpy()
time_ms = torch.arange(n_steps).numpy() * dt_ms

# %% [markdown]
# ## Quick plots
#
# Plotly for interactive pan/zoom. Membrane trace is in snnTorch's normalized units (threshold = 1),
# not millivolts.

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=("Spike raster", "Membrane potential (neuron 0)"),
)

fig.add_trace(
    go.Scattergl(
        x=spike_t_ms,
        y=spike_i,
        mode="markers",
        marker=dict(size=3, color="#222"),
        name="spikes",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=time_ms,
        y=mem_rec[:, 0].numpy(),
        mode="lines",
        line=dict(width=1, color="#4C78A8"),
        name="mem₀",
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="neuron index", row=1, col=1)
fig.update_yaxes(title_text="membrane (a.u.)", row=2, col=1)
fig.update_xaxes(title_text="time (ms)", row=2, col=1)
fig.update_layout(height=520, width=900, showlegend=False, template="plotly_white")
fig.show()
