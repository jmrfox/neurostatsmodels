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
# # snnTorch: function fitting experiment
#
# **Question:** Given samples $(x, f(x))$ from a vector-valued function
# $f : \mathbb{R}^{d_\text{in}} \to \mathbb{R}^{d_\text{out}}$, can a **spiking** network
# approximate $f$ as well as a conventional **rate** network on the same data?
#
# This notebook is the function-learning counterpart to `snntorch_snn_minimal` (free-running
# Poisson-driven dynamics). Here the network is **trained** with gradient descent; the hard part is
# that spikes are discontinuous, so we use **surrogate gradients** (snnTorch) to backprop anyway.
#
# ### End-to-end pipeline (spiking path)
#
# 1. **Dataset** — random $x$, labels $y = f(x)$; split train / val / test.
# 2. **Input encoding** — map $x$ to a drive over `num_steps` discrete time bins (here: same
#    normalized vector injected every step as *constant current*).
# 3. **Hidden SNN** — `Linear` → `snn.Leaky` (LIF), unrolled in a Python `for` loop.
# 4. **Readout** — average hidden **membrane** over time → `Linear` → $\hat y \in \mathbb{R}^{d_\text{out}}$.
# 5. **Loss** — MSE$(\hat y, y)$; Adam updates all weights (including those feeding spikes).
#
# ### What to vary when exploring
#
# - `target_function`, `input_dim`, `output_dim` — harder or easier $f$.
# - `num_steps`, `hidden_dim`, `beta` — capacity and time window of the SNN.
# - Encoding — constant current (below) vs Poisson **rate encoding** (`spikegen.rate`, stub at end).
# - Architecture — depth, recurrence, spike-count readout vs membrane (see model section).
# - Baseline — `MlpRegressor` should usually fit smoother $f$ more easily; the gap is part of the result.
# - `requested_device` — `"cpu"` or `"cuda"` for training (see first code cell).

# %% [markdown]
# ## How the SNN learns $f$ (structure + training)
#
# We are **not** training the network to reproduce a target spike train. We train a map
# $g_\theta(x) \approx f(x)$ where $x \in \mathbb{R}^{d_\text{in}}$ is the input vector and
# $y = f(x) \in \mathbb{R}^{d_\text{out}}$ is the regression target. All learnable parameters
# $\theta$ live in ordinary `nn.Linear` weights; the LIF nonlinearity is fixed except for `beta`.
#
# ### Network structure (what $g_\theta$ computes)
#
# Fix a batch of inputs $x$ (already z-scored). For each discrete time step $t = 1,\ldots,T$
# (`num_steps`):
#
# 1. **Input current (encoding).** $I_t = W_\text{in} x + b_\text{in}$, with the **same** $x$ every
#    step (constant-current encoding). So $I_t$ is constant in $t$; time enters only through
#    hidden dynamics, not through a time-varying stimulus.
# 2. **Hidden LIF population** (`hidden_dim` units). For each unit, snnTorch maintains membrane
#    $m_{i,t}$ (in normalized units, threshold $\approx 1$). One step of `snn.Leaky` does leak,
#    integrate input, emit a spike if $m_{i,t}$ crosses threshold, then reset. With leak $\beta$,
#    subthreshold dynamics are roughly $m \leftarrow \beta m + I$ (reset modifies this when spiking).
#    Spikes $s_{i,t} \in \{0,1\}$ are **hard** thresholds — the main nonlinearity.
# 3. **Temporal pooling.** $\bar m_i = \frac{1}{T}\sum_{t=1}^T m_{i,t}$. We use **mean membrane**
#    over the window, not spike count, so the readout sees graded state rather than only binary events.
# 4. **Linear readout.** $\hat y = W_\text{out}\,\bar m + b_\text{out}$, with $\hat y \in \mathbb{R}^{d_\text{out}}$.
#
# So the SNN is a **feedforward** circuit in the sense of no recurrence across time in the weights:
# the only "memory" is membrane state carried from step to step inside the LIF. The map $x \mapsto \hat y$
# is nonlinear because integration + threshold–reset is nonlinear, and because $\bar m$ mixes activity
# across time.
#
# **Capacity** is controlled mainly by `hidden_dim` (width of $\bar m$), `num_steps` (how long dynamics
# can integrate and settle), and `beta` (how fast memory fades — closer to 1 means longer memory per step).
#
# ### Training (how $\theta$ is adjusted)
#
# **Loss.** For one mini-batch $\{(x^{(n)}, y^{(n)})\}$,
#
# $$
# \mathcal{L}(\theta) = \frac{1}{N} \sum_n \left\| g_\theta(x^{(n)}) - y^{(n)} \right\|_2^2 .
# $$
#
# This is standard MSE regression; only the *architecture* of $g_\theta$ is spiking.
#
# **Optimizer.** Adam updates $W_\text{in}, W_\text{out}$ (and biases) from $\partial \mathcal{L}/\partial \theta$.
#
# **Backprop through time.** PyTorch unrolls the `for t in range(num_steps)` loop. Gradients flow from
# $\mathcal{L}$ → $\hat y$ → $\bar m$ → $\{m_{i,t}\}$ for all $t$ → $I_t$ → $W_\text{in}$.
# That is **BPTT** over $T$ steps (here only the hidden state recurs, not synaptic weights).
#
# **Surrogate gradients (why training is possible at all).** The spike $s = \mathbb{1}[m > \theta]$ has
# zero derivative w.r.t. $m$ almost everywhere. snnTorch's `spike_grad` (here `surrogate.fast_sigmoid`)
# replaces $\partial s / \partial m$ during `backward()` with a smooth bump near threshold, e.g. a
# sigmoid-shaped pseudo-derivative controlled by `slope`. Forward pass still uses hard spikes; only the
# gradient is softened. That lets $\mathcal{L}$ push $W_\text{in}$ to change currents so membrane
# trajectories (and thus $\bar m$) move in directions that reduce error on $y$.
#
# **What the weights learn (intuition).**
#
# - $W_\text{in}$: directions in input space that drive specific hidden units to integrate up or down;
#   different $x$ produce different $\bar m$ patterns across the hidden population.
# - $W_\text{out}$: how to **linearly decode** each component of $y$ from those hidden patterns
#   (like a readout matrix in population coding).
#
# Spikes during training are a **means** to shape $\bar m$, not the supervised signal themselves.
#
# ### Comparison to the MLP baseline in this notebook
#
# | | **SpikingRegressor** | **MlpRegressor** |
# |---|---|---|
# | Map | $x \to$ dynamics over $T$ steps $\to \bar m \to \hat y$ | $x \to \tanh \to \tanh \to \hat y$ |
# | Nonlinearity | Threshold + reset (surrogate grad) | Smooth `tanh` |
# | Time | Explicit `num_steps` loop | None |
# | Typical fit | Often needs more tuning / capacity for same $f$ | Usually easier on smooth $f$ |
#
# A fair experiment holds the **data and loss** fixed and swaps only $g_\theta$; the gap in val MSE
# tells you how much this spiking + encoding choice costs for your target $f$.

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

import snntorch as snn
import snntorch.spikegen as spikegen
from snntorch import surrogate

# Reproducible data and weight init (Poisson draws in rate-encoding experiments too).
torch.manual_seed(42)

# Training device: "cpu" or "cuda" (needs `torch.cuda.is_available()` and a CUDA wheel of torch).
requested_device = "cpu"


def resolve_device(request: str) -> torch.device:
    if request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "requested_device='cuda' but torch.cuda.is_available() is False. "
                "Use requested_device='cpu' or install a CUDA build of torch."
            )
        return torch.device("cuda")
    if request == "cpu":
        return torch.device("cpu")
    raise ValueError(f"requested_device must be 'cpu' or 'cuda', got {request!r}")


device = resolve_device(requested_device)
print(f"Using device: {device}")

# %% [markdown]
# ## Ground-truth function and data
#
# We **choose** $f$ and sample $x$ uniformly in a box. In a real project, $f$ would be replaced
# by measured data or a simulator; the training code stays the same.
#
# **Splits:** train for optimization, val for monitoring / early stopping, test **once** at the end
# (not used to pick hyperparameters).
#
# **Normalization:** only inputs $x$ are z-scored using **train-set** mean and std. Targets $y$
# stay in physical units so MSE is easy to interpret. Fitting in normalized $y$-space is fine too,
# but then report metrics in the scale you care about.

# %%
input_dim = 1
output_dim = 1
n_samples = 4_000
train_frac, val_frac = 0.7, 0.15  # remainder is test

x_low, x_high = -2.0, 2.0


def target_function(x: torch.Tensor) -> torch.Tensor:
    """Vector-valued f(x); x shape [batch, input_dim]."""
    FXN = "id"
    if FXN=="id":
        return x

    elif FXN=="sin2":
        return torch.stack(
            [
                torch.sin(x[:, 0]) + 0.5 * x[:, 1],
                x[:, 2] ** 2 - 0.3 * x[:, 0],
            ],
            dim=1,
        )


x_all = x_low + (x_high - x_low) * torch.rand(n_samples, input_dim)
y_all = target_function(x_all)

n_train = int(train_frac * n_samples)
n_val = int(val_frac * n_samples)
n_test = n_samples - n_train - n_val
train_set, val_set, test_set = random_split(
    TensorDataset(x_all, y_all),
    [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(42),
)

# Statistics for input normalization — computed on train only to avoid leakage.
x_train = torch.stack([train_set[i][0] for i in range(len(train_set))])
x_mean = x_train.mean(dim=0)
x_std = x_train.std(dim=0).clamp_min(1e-6)


def normalize_x(x: torch.Tensor) -> torch.Tensor:
    return (x - x_mean) / x_std


def make_loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    xs, ys = zip(*[dataset[i] for i in range(len(dataset))])
    return DataLoader(
        TensorDataset(normalize_x(torch.stack(xs)), torch.stack(ys)),
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=device.type == "cuda",
    )

# %% [markdown]
# ## Models (code)
#
# Implementation of $g_\theta$ above. See **How the SNN learns $f$** for the math; this cell is the
# concrete `SpikingRegressor` and `MlpRegressor` classes.

# %%
num_steps = 25
hidden_dim = 64
beta = 0.9
# Steeper surrogate ≈ gradient localized nearer threshold; too steep can destabilize training.
spike_grad = surrogate.fast_sigmoid(slope=25)


class SpikingRegressor(nn.Module):
    """Feedforward SNN: x -> LIF hidden -> linear readout on mean membrane."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_steps: int, beta: float):
        super().__init__()
        self.n_steps = n_steps
        self.fc_in = nn.Linear(in_dim, hidden)
        self.lif = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.readout = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mem = self.lif.init_leaky()
        mem_acc = torch.zeros(x.size(0), self.fc_in.out_features, device=x.device)
        for _ in range(self.n_steps):
            cur = self.fc_in(x)  # I_t in the notes; constant in t for this encoding
            _spk, mem = self.lif(cur, mem)  # hard spikes in forward; surrogate grad in backward
            mem_acc = mem_acc + mem
        return self.readout(mem_acc / self.n_steps)  # y_hat = W_out * mean(m)


class MlpRegressor(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


snn_model = SpikingRegressor(input_dim, hidden_dim, output_dim, num_steps, beta)
mlp_model = MlpRegressor(input_dim, hidden_dim, output_dim)

# %% [markdown]
# ## Model graphs (torchview & torchviz)
#
# - **[torchview](https://github.com/mert-kurttutan/torchview)** — module-level graph with tensor shapes
#   (layers inside `Sequential`, repeated `Leaky` steps in the SNN loop).
# - **[torchviz](https://github.com/szagoruyko/pytorchviz)** (`from torchviz import make_dot`) — autograd
#   graph for one forward pass through ops (useful to see what backprop traverses).
#
# The SNN unrolls `num_steps` times; full training graphs are huge, so we visualize a clone with
# `viz_steps` (fewer loop iterations). Weights are the same shape; only the diagram shrinks.
#
# Graphs are rendered to PNG via Graphviz (`pipe`). Models are moved to **CPU** for tracing to avoid
# device mismatches with `init_leaky()`.

# %%
from IPython.display import Image, display

from torchview import draw_graph
from torchviz import make_dot

viz_batch = 2
viz_steps = 3
viz_x = torch.randn(viz_batch, input_dim)
viz_snn = SpikingRegressor(input_dim, hidden_dim, output_dim, viz_steps, beta)


def show_torchview(model: nn.Module, x: torch.Tensor, title: str) -> None:
    model_viz = model.cpu().train()
    graph = draw_graph(
        model_viz,
        input_data=x.cpu(),
        expand_nested=True,
        depth=4,
        graph_name=title.replace(" ", "_"),
        save_graph=False,
    )
    display(Image(graph.visual_graph.pipe(format="png")))


def show_torchviz(model: nn.Module, x: torch.Tensor, title: str) -> None:
    model_viz = model.cpu().train()
    x_viz = x.cpu().detach().clone().requires_grad_(True)
    loss = model_viz(x_viz).sum()
    dot = make_dot(loss, params=dict(model_viz.named_parameters()))
    dot.attr(label=title)
    display(Image(dot.pipe(format="png")))

print(f"SNN — torchview ({viz_steps} unrolled steps)")
show_torchview(viz_snn, viz_x, "SNN")
print("MLP — torchview (module graph)")
show_torchview(mlp_model, viz_x, "MLP")

# print(f"SNN — torchviz ({viz_steps} unrolled steps)")
# show_torchviz(viz_snn, viz_x, "SNN")
# print("MLP — torchviz (autograd graph)")
# show_torchviz(mlp_model, viz_x, "MLP")


# %% [markdown]
# ## Training (code)
#
# One **epoch** = full pass over the training set in mini-batches. For each batch:
#
# 1. Forward: $\hat y = g_\theta(x)$ (SNN unrolls `num_steps` internally).
# 2. $\mathcal{L} = \text{MSE}(\hat y, y)$.
# 3. `loss.backward()` — BPTT + surrogate derivatives through each `lif` call.
# 4. `optimizer.step()` — Adam updates $W_\text{in}, W_\text{out}$.
#
# Validation uses the same forward and loss **without** `backward()` or `step()` (`optimizer=None`).
# SNN and MLP share `learning_rate`, `batch_size`, and `epochs` so comparisons are aligned.
#
# Set `requested_device` at the top (`"cpu"` or `"cuda"`). Models are moved to `device` below; graph
# visualization above always traces on CPU, then this cell calls `.to(device)` again before training.

# %%
batch_size = 128
epochs = 60
learning_rate = 3e-3

snn_model.to(device)
mlp_model.to(device)

train_loader = make_loader(train_set, batch_size, shuffle=True)
val_loader = make_loader(val_set, batch_size, shuffle=False)


def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None):
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if train_mode:
            optimizer.zero_grad()
        pred = model(xb)
        loss = nn.functional.mse_loss(pred, yb)
        if train_mode:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    return total_loss / n


def fit(model: nn.Module, name: str):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"epoch": [], "train_mse": [], "val_mse": []}
    for epoch in range(1, epochs + 1):
        train_mse = run_epoch(model, train_loader, optimizer)
        val_mse = run_epoch(model, val_loader, None)
        history["epoch"].append(epoch)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"{name:4s} epoch {epoch:3d}  train MSE {train_mse:.4f}  val MSE {val_mse:.4f}")
    return history


print("Training spiking regressor...")
snn_history = fit(snn_model, "SNN")
print("\nTraining MLP baseline...")
mlp_history = fit(mlp_model, "MLP")

# %% [markdown]
# ## Evaluation and plots
#
# **Test MSE** uses held-out points never seen during training or model selection.
#
# **Validation curve:** if SNN val MSE plateaus above MLP, try more steps/hidden units, different
# encoding, or membrane vs spike readout before blaming "spikes can't fit $f$".
#
# **Parity plots** (predicted vs true per output dimension): points on the diagonal are perfect;
# scatter cloud thickness is error. Compare SNN vs MLP visually — one dimension can be easier than the other.
#
# **Function slices:** vary one input while holding the others at the train mean; compare true $f(x)$
# to model predictions on a dense grid. Use the **dropdown on the figure** to change which input
# axis is swept. **Error bars** (when bins have enough test points) show ±1 SEM of each model's
# predictions among test samples in that bin — spread along the slice, not Bayesian uncertainty.

# %%
test_loader = make_loader(test_set, batch_size=len(test_set), shuffle=False)
x_test, y_test = next(iter(test_loader))
x_test_raw = torch.stack([test_set[i][0] for i in range(len(test_set))])

with torch.inference_mode():
    snn_pred = snn_model(x_test.to(device))
    mlp_pred = mlp_model(x_test.to(device))

snn_pred = snn_pred.cpu()
mlp_pred = mlp_pred.cpu()
snn_test_mse = nn.functional.mse_loss(snn_pred, y_test).item()
mlp_test_mse = nn.functional.mse_loss(mlp_pred, y_test).item()
print(f"Test MSE — SNN: {snn_test_mse:.4f}   MLP: {mlp_test_mse:.4f}")

# %% [markdown]
# ## Hidden membrane trace (single input)
#
# For one test input $x$, run the trained SNN forward and record membrane $m_{i,t}$ at each step
# (snnTorch normalized units, threshold $\approx 1$). Use the **dropdown** to pick hidden unit index.
# Markers show times that unit spiked on this forward pass.

# %%
import numpy as np
import plotly.graph_objects as go

dt_ms = 1.0  # assumed ms per step (matches discrete-time interpretation elsewhere)
sample_idx = 0  # which test example to feed the SNN
lif_threshold = 1.0


@torch.inference_mode()
def record_membrane_trace(model: SpikingRegressor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mem and spk histories shaped [num_steps, hidden_dim] for batch size 1."""
    x = x.to(device)
    mem = model.lif.init_leaky()
    mem_hist, spk_hist = [], []
    for _ in range(model.n_steps):
        cur = model.fc_in(x)
        spk, mem = model.lif(cur, mem)
        mem_hist.append(mem.squeeze(0).cpu())
        spk_hist.append(spk.squeeze(0).cpu())
    return torch.stack(mem_hist), torch.stack(spk_hist)


x_single = x_test[sample_idx : sample_idx + 1]
mem_trace, spk_trace = record_membrane_trace(snn_model, x_single)
t_ms = np.arange(num_steps) * dt_ms
mem_np = mem_trace.numpy()
spk_np = spk_trace.numpy()

fig_mem = go.Figure()
default_neuron = 0
spk_mask_0 = spk_np[:, default_neuron] > 0
fig_mem.add_trace(
    go.Scatter(
        x=t_ms,
        y=mem_np[:, default_neuron],
        mode="lines",
        name="membrane",
        line=dict(color="#4C78A8", width=2),
    )
)
fig_mem.add_trace(
    go.Scatter(
        x=t_ms[spk_mask_0],
        y=mem_np[spk_mask_0, default_neuron],
        mode="markers",
        name="spikes",
        marker=dict(size=9, color="#222", symbol="line-ns-open"),
    )
)
fig_mem.add_hline(
    y=lif_threshold,
    line_dash="dash",
    line_color="#888",
    annotation_text="threshold",
)

neuron_buttons = []
for i in range(hidden_dim):
    spk_mask = spk_np[:, i] > 0
    neuron_buttons.append(
        dict(
            label=f"neuron {i}",
            method="update",
            args=[
                {
                    "y": [mem_np[:, i], mem_np[spk_mask, i]],
                    "x": [t_ms, t_ms[spk_mask]],
                },
                {"title": f"Hidden membrane (test sample {sample_idx}, neuron {i})"},
            ],
        )
    )

fig_mem.update_layout(
    template="plotly_white",
    height=420,
    width=800,
    title=f"Hidden membrane (test sample {sample_idx}, neuron {default_neuron})",
    xaxis_title="time (ms)",
    yaxis_title="membrane (a.u.)",
    updatemenus=[
        dict(
            type="dropdown",
            direction="down",
            active=default_neuron,
            x=1.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            buttons=neuron_buttons,
        )
    ],
    margin=dict(r=120),
)
fig_mem.show()

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig_loss = go.Figure()
fig_loss.add_trace(
    go.Scatter(x=snn_history["epoch"], y=snn_history["val_mse"], name="SNN val", line=dict(color="#4C78A8"))
)
fig_loss.add_trace(
    go.Scatter(x=mlp_history["epoch"], y=mlp_history["val_mse"], name="MLP val", line=dict(color="#E45756"))
)
fig_loss.update_layout(
    title="Validation MSE (log scale)",
    xaxis_title="epoch",
    yaxis_title="MSE",
    yaxis=dict(type="log"),
    template="plotly_white",
    height=400,
    width=700,
)
fig_loss.show()

dim_names = [f"y[{j}]" for j in range(output_dim)]
fig_parity = make_subplots(
    rows=1,
    cols=output_dim,
    subplot_titles=[f"{name} (test)" for name in dim_names],
)

y_np = y_test.numpy()
for j in range(output_dim):
    lo = float(min(y_np[:, j].min(), snn_pred[:, j].min(), mlp_pred[:, j].min()))
    hi = float(max(y_np[:, j].max(), snn_pred[:, j].max(), mlp_pred[:, j].max()))
    fig_parity.add_trace(
        go.Scatter(
            x=y_np[:, j],
            y=snn_pred[:, j].numpy(),
            mode="markers",
            marker=dict(size=5, opacity=0.5, color="#4C78A8"),
            name="SNN",
            showlegend=j == 0,
        ),
        row=1,
        col=j + 1,
    )
    fig_parity.add_trace(
        go.Scatter(
            x=y_np[:, j],
            y=mlp_pred[:, j].numpy(),
            mode="markers",
            marker=dict(size=5, opacity=0.5, color="#E45756"),
            name="MLP",
            showlegend=j == 0,
        ),
        row=1,
        col=j + 1,
    )
    fig_parity.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#888"), showlegend=False),
        row=1,
        col=j + 1,
    )
    fig_parity.update_xaxes(title_text="true", row=1, col=j + 1)
    fig_parity.update_yaxes(title_text="predicted", row=1, col=j + 1)

fig_parity.update_layout(height=400, width=max(320 * output_dim, 700), template="plotly_white", title="Predicted vs true (test)")
fig_parity.show()

# %%
n_grid = 150
n_bins = 20
min_bin_count = 3  # need at least this many test points to draw SEM error bars
traces_per_output = 5  # true, SNN grid, MLP grid, SNN binned, MLP binned
traces_per_slice = output_dim * traces_per_output

bin_edges = np.linspace(x_low, x_high, n_bins + 1)


def slice_hold_text(slice_dim: int) -> str:
    other = [d for d in range(input_dim) if d != slice_dim]
    hold = ", ".join(f"x[{d}] = train mean" for d in other)
    return f"x[{slice_dim}]  ({hold})"


def compute_slice_data(slice_dim: int):
    x_grid_raw = torch.zeros(n_grid, input_dim)
    for d in range(input_dim):
        if d == slice_dim:
            x_grid_raw[:, d] = torch.linspace(x_low, x_high, n_grid)
        else:
            x_grid_raw[:, d] = x_mean[d]
    x_grid_norm = normalize_x(x_grid_raw).to(device)
    with torch.inference_mode():
        y_true = target_function(x_grid_raw)
        snn_g = snn_model(x_grid_norm).cpu()
        mlp_g = mlp_model(x_grid_norm).cpu()

    x_axis = x_grid_raw[:, slice_dim].numpy()
    slice_test = x_test_raw[:, slice_dim].numpy()
    bin_idx = np.clip(np.digitize(slice_test, bin_edges) - 1, 0, n_bins - 1)

    rows = []
    for j in range(output_dim):
        bin_centers, snn_mean, snn_sem, mlp_mean, mlp_sem = [], [], [], [], []
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() < min_bin_count:
                continue
            bin_centers.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))
            snn_vals = snn_pred[:, j].numpy()[mask]
            mlp_vals = mlp_pred[:, j].numpy()[mask]
            n = int(mask.sum())
            snn_mean.append(snn_vals.mean())
            mlp_mean.append(mlp_vals.mean())
            snn_sem.append(snn_vals.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)
            mlp_sem.append(mlp_vals.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)
        rows.append(
            {
                "y_true": y_true[:, j].numpy(),
                "snn_grid": snn_g[:, j].numpy(),
                "mlp_grid": mlp_g[:, j].numpy(),
                "bin_x": bin_centers,
                "snn_mean": snn_mean,
                "snn_sem": snn_sem,
                "mlp_mean": mlp_mean,
                "mlp_sem": mlp_sem,
            }
        )
    return x_axis, rows


slice_data = [compute_slice_data(d) for d in range(input_dim)]
default_slice = 0

fig_slice = make_subplots(
    rows=output_dim,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.12,
    subplot_titles=[f"{dim_names[j]} vs x[{default_slice}]" for j in range(output_dim)],
)

for slice_dim, (x_axis, rows) in enumerate(slice_data):
    show = slice_dim == default_slice
    for j, row_data in enumerate(rows):
        row = j + 1
        legend_row = show and j == 0
        fig_slice.add_trace(
            go.Scatter(
                x=x_axis,
                y=row_data["y_true"],
                mode="lines",
                name="true f(x)",
                line=dict(color="#222", width=2),
                legendgroup="true",
                showlegend=legend_row,
                visible=show,
            ),
            row=row,
            col=1,
        )
        fig_slice.add_trace(
            go.Scatter(
                x=x_axis,
                y=row_data["snn_grid"],
                mode="lines",
                name="SNN (grid)",
                line=dict(color="#4C78A8", width=1.5),
                legendgroup="snn",
                showlegend=legend_row,
                visible=show,
            ),
            row=row,
            col=1,
        )
        fig_slice.add_trace(
            go.Scatter(
                x=x_axis,
                y=row_data["mlp_grid"],
                mode="lines",
                name="MLP (grid)",
                line=dict(color="#E45756", width=1.5),
                legendgroup="mlp",
                showlegend=legend_row,
                visible=show,
            ),
            row=row,
            col=1,
        )
        has_bins = bool(row_data["bin_x"])
        fig_slice.add_trace(
            go.Scatter(
                x=row_data["bin_x"] if has_bins else [None],
                y=row_data["snn_mean"] if has_bins else [None],
                error_y=dict(type="data", array=row_data["snn_sem"], visible=True) if has_bins else None,
                mode="markers",
                marker=dict(size=7, color="#4C78A8", symbol="circle-open", line=dict(width=2)),
                name="SNN (test binned)",
                legendgroup="snn_bin",
                showlegend=legend_row,
                visible=show,
            ),
            row=row,
            col=1,
        )
        fig_slice.add_trace(
            go.Scatter(
                x=row_data["bin_x"] if has_bins else [None],
                y=row_data["mlp_mean"] if has_bins else [None],
                error_y=dict(type="data", array=row_data["mlp_sem"], visible=True) if has_bins else None,
                mode="markers",
                marker=dict(size=7, color="#E45756", symbol="square-open", line=dict(width=2)),
                name="MLP (test binned)",
                legendgroup="mlp_bin",
                showlegend=legend_row,
                visible=show,
            ),
            row=row,
            col=1,
        )

for j in range(output_dim):
    fig_slice.update_yaxes(title_text=dim_names[j], row=j + 1, col=1)

n_traces = len(fig_slice.data)
slice_buttons = []
for slice_dim in range(input_dim):
    visible = [False] * n_traces
    start = slice_dim * traces_per_slice
    for k in range(traces_per_slice):
        visible[start + k] = True
    annotation_patch = []
    for j in range(output_dim):
        ann = fig_slice.layout.annotations[j]
        annotation_patch.append(
            dict(
                text=f"{dim_names[j]} vs x[{slice_dim}]",
                x=ann.x,
                y=ann.y,
                xref=ann.xref,
                yref=ann.yref,
                showarrow=False,
            )
        )
    slice_buttons.append(
        dict(
            label=f"sweep x[{slice_dim}]",
            method="update",
            args=[
                {"visible": visible},
                {
                    "title": f"Function slice: predictions vs true (sweep x[{slice_dim}])",
                    "xaxis.title": slice_hold_text(slice_dim),
                    "annotations": annotation_patch,
                },
            ],
        )
    )

fig_slice.update_xaxes(title_text=slice_hold_text(default_slice), row=output_dim, col=1)
fig_slice.update_layout(
    height=max(280 * output_dim, 500),
    width=800,
    template="plotly_white",
    title=f"Function slice: predictions vs true (sweep x[{default_slice}])",
    updatemenus=[
        dict(
            type="dropdown",
            direction="down",
            active=default_slice,
            x=1.02,
            xanchor="left",
            y=1.15,
            yanchor="top",
            buttons=slice_buttons,
        )
    ],
    margin=dict(r=120),
)
fig_slice.show()

# %% [markdown]
# ## Optional: rate encoding input
#
# **Constant current** (above) vs **rate encoding** (below) is a major design fork.
#
# - **Rate encoding:** map each feature to a spike probability in $(0,1)$, then `spikegen.rate`
#   draws independent Bernoulli spikes each step. Input is stochastic; re-run forward → different spikes
#   unless you fix seeds. Closer to the Poisson picture in `snntorch_snn_minimal`, but often **harder**
#   for regression unless `num_steps` is large or you average many forward passes.
# - **Constant current:** deterministic drive; easier optimization for static $f(x)$, weaker as a
#   model of sensory encoding.
#
# To try rate encoding: subclass as below, instantiate instead of `SpikingRegressor`, and re-run
# training. You may need more epochs or a lower learning rate.

# %%
# class SpikingRegressorRate(SpikingRegressor):
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x_prob = 0.05 + 0.9 * torch.sigmoid(x)
#         spk_in = spikegen.rate(x_prob, num_steps=self.n_steps)
#         mem = self.lif.init_leaky()
#         mem_acc = torch.zeros(x.size(0), self.fc_in.out_features, device=x.device)
#         for t in range(self.n_steps):
#             cur = self.fc_in(spk_in[t])
#             _spk, mem = self.lif(cur, mem)
#             mem_acc = mem_acc + mem
#         return self.readout(mem_acc / self.n_steps)
