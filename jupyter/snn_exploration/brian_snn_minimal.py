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
# # Brian2: minimal spiking network
#
# Starting point for exploration: a small population of leaky integrate-and-fire (LIF) neurons
# driven by Poisson spike trains through excitatory synapses.
#
# **Brian basics:** simulations are built from *objects* (`NeuronGroup`, `Synapses`, monitors, …).
# `run(duration)` advances time and wires those objects together automatically (the "magic"
# network). Quantities carry units (`ms`, `mV`, `Hz`); keep units in equations and strip them
# only when plotting or printing.
#
# See `snntorch_snn_minimal` for a PyTorch counterpart and a longer **Brian vs snnTorch** comparison.
# Short version: Brian integrates continuous conductance-based LIF ODEs with physical units and
# event-driven synapses; snnTorch steps a discrete current-based LIF in normalized units for ML-friendly
# simulation and training—the shared Poisson + sparse feedforward *wiring* is similar, the *math* is not.

# %%
from brian2 import (
    BrianLogger,
    Hz,
    NeuronGroup,
    PoissonGroup,
    SpikeMonitor,
    StateMonitor,
    Synapses,
    ms,
    mV,
    run,
    second,
    seed,
    start_scope,
)

# Quieter console during codegen / compilation (first run per equation set can be slow).
BrianLogger.log_level_error()
# Brian's RNG (Poisson spikes, connect(), etc.) — separate from numpy's default_rng.
seed(42)

# %% [markdown]
# ## Neurons and input
#
# Conductance-based LIF with exponential excitatory synapses (`ge`). Synaptic conductance `ge`
# is dimensionless here; membrane voltage `v` is in volts internally (`volt` after the colon in `eqs`).

# %%
# Drop all objects from any earlier `run()` in this notebook session.
start_scope()

n_neurons = 40
n_inputs = 800

# Named constants with units — Brian checks that equations combine units correctly.
tau_m = 10 * ms
tau_e = 2 * ms
E_l = -74 * mV
E_e = 0 * mV
v_reset = -60 * mV
v_thresh = -54 * mV

# Differential equations as a multiline string.
#   - Names on the left (v, ge) are state variables, one value per neuron in the group.
#   - `: volt` / `: 1` declare the physical unit of each variable.
#   - `(unless refractory)` freezes dv/dt while the neuron is in its refractory window.
eqs = """
dv/dt = (ge * (E_e - v) + (E_l - v)) / tau_m : volt (unless refractory)
dge/dt = -ge / tau_e : 1
"""

neurons = NeuronGroup(
    n_neurons,
    eqs,
    # Spike condition and post-spike reset (string expressions, same namespace as eqs).
    threshold="v > v_thresh",
    reset="v = v_reset",
    refractory=5 * ms,
    # Explicit integrator; `exact` works for linear eqs, `euler` is fine for this model.
    method="euler",
)
# Initial condition: scalar broadcasts to every neuron; you can also use array-valued assignments.
neurons.v = E_l

# PoissonGroup emits spikes — each unit fires as an inhomogeneous Poisson process at `rates`.
inputs = PoissonGroup(n_inputs, rates=40 * Hz)

# Synapses(inputs, neurons): edges from presynaptic `inputs` to postsynaptic `neurons`.
# on_pre runs when a presynaptic spike arrives; `ge` refers to the postsynaptic neuron's ge.
synapses = Synapses(inputs, neurons, on_pre="ge += 0.06")
# Bernoulli connection probability per input–output pair (not "10% of inputs total").
synapses.connect(p=0.1)

# %% [markdown]
# ## Run and record
#
# Monitors are passive recorders. Create them *before* `run()` so they see the whole simulation.

# %%
# Records (spike_time, neuron_index) for each spike in `neurons`.
spike_mon = SpikeMonitor(neurons)
# record=True stores v for all neurons; use record=[0, 3] or record=0 for a subset.
v_mon = StateMonitor(neurons, "v", record=True)

run_time = 1 * second
# Advances the clock and integrates all groups/synapses until duration is reached.
run(run_time)

# %% [markdown]
# ## Quick plots
#
# Monitor times and state arrays are Brian quantities; divide by `ms` or `mV` for plain floats.
# Plotly gives interactive pan/zoom in Jupyter (`fig.show()`).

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

# Scattergl handles large spike lists more smoothly than the default Scatter trace.
fig.add_trace(
    go.Scattergl(
        x=spike_mon.t / ms,
        y=spike_mon.i,
        mode="markers",
        marker=dict(size=3, color="#222"),
        name="spikes",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=v_mon.t / ms,
        y=v_mon.v[0] / mV,
        mode="lines",
        line=dict(width=1, color="#4C78A8"),
        name="v₀",
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="neuron index", row=1, col=1)
fig.update_yaxes(title_text="v (mV)", row=2, col=1)
fig.update_xaxes(title_text="time (ms)", row=2, col=1)
fig.update_layout(height=520, width=900, showlegend=False, template="plotly_white")
fig.show()
