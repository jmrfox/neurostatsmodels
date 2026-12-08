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
# # snnTorch: function fitting — spike readouts & structure variants
#
# Companion to `snntorch_function_fitting` (membrane readout baseline). Same regression setup
# $(x, y=f(x))$, but we compare **how** hidden spikes are turned into $\hat y$.
#
# **Baseline recap (`snntorch_function_fitting`):** constant current $I = W_\text{in}x + b$ each step,
# LIF hidden layer, then $\hat y = W_\text{out}\,\overline{m} + b$ where $\overline{m}$ is **time-averaged
# membrane**. Spikes affect training via LIF reset/surrogate gradients, but the **supervised readout is
# subthreshold membrane**, not spike counts.
#
# **This notebook:** implement readouts and structures where **spike trains** (and optional recurrence /
# rate input) carry the code that $W_\text{out}$ decodes into $f(x)$.

# %% [markdown]
# ## Design space (encoding × dynamics × readout)
#
# Pick one option per column (classes below map to rows in the table).
#
# | Axis | Options | Notes |
# |---|---|---|
# | **Input encoding** | Constant current $W_\text{in}x$; Poisson **rate** from $x$ (`spikegen.rate`) | Rate encoding is more “spike-native” but noisier; needs enough `num_steps`. |
# | **Hidden dynamics** | Feedforward LIF; **recurrent** LIF ($+W_\text{rec}\,s_{t-1}$) | Recurrence adds memory/computation across time; harder to train. |
# | **Readout** | Mean membrane $\overline{m}$; **mean spike rate** $\bar s$; (future) latency / first-spike time | $\bar s = \frac{1}{T}\sum_t s_t$ is the usual rate code for regression. |
# | **Depth** | Single hidden LIF; (future) stacked LIF layers | Deeper stacks = more capacity, slower BPTT. |
#
# **Implemented here**
#
# - `MembraneReadoutSNN` — same as original notebook (comparison anchor).
# - `SpikeRateReadoutSNN` — $\hat y = W_\text{out}\,\bar s + b$ (spikes drive the fit).
# - `RecurrentSpikeRateSNN` — recurrent hidden + spike-rate readout.
# - `RateInputSpikeRateSNN` — Poisson input spikes + feedforward LIF + spike-rate readout.
#
# Toggle `train_models` in the models cell to skip slow variants while iterating.

# %% [markdown]
# ## How learning works (shared across variants)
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
# 3. **Temporal pooling.** Either $\bar m_i = \frac{1}{T}\sum_t m_{i,t}$ or $\bar s_i = \frac{1}{T}\sum_t s_{i,t}$
#    depending on the model class (membrane vs spike-rate readout).
# 4. **Linear readout.** $\hat y = W_\text{out}\,\bar m + b$ or $W_\text{out}\,\bar s + b$.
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
# For **spike-rate readouts**, $\bar s$ is exactly what downstream layers consume; surrogate gradients
# must flow through spikes into $W_\text{in}$ (and $W_\text{rec}$ if recurrent).
#
# ### Next experiments (not all implemented)
#
# - Stacked LIF layers with spike or membrane readout from the last layer.
# - Latency coding readout (time-to-first-spike per neuron).
# - Separate time constants / trainable $\beta$ per layer.
# - Noise on input spikes as a regularizer.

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
    FXN = "square"
    if FXN=="id":
        return x
    elif FXN=="square":
        return torch.square(x)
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
# Set `train_models` to the keys you want to train. All SNNs share `hidden_dim`, `num_steps`, `beta`.

# %%
num_steps = 30
hidden_dim = 64
beta = 0.9
spike_grad = surrogate.fast_sigmoid(slope=25)

# Keys: membrane | spike_rate | recurrent_spike | rate_input_spike
train_models = ("membrane", "spike_rate", "recurrent_spike", "rate_input_spike")


class MembraneReadoutSNN(nn.Module):
    """Constant current in; readout on time-averaged membrane (original notebook)."""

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
            cur = self.fc_in(x)
            _spk, mem = self.lif(cur, mem)
            mem_acc = mem_acc + mem
        return self.readout(mem_acc / self.n_steps)


class SpikeRateReadoutSNN(nn.Module):
    """Constant current in; readout on time-averaged spike counts (rate code)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_steps: int, beta: float):
        super().__init__()
        self.n_steps = n_steps
        self.fc_in = nn.Linear(in_dim, hidden)
        self.lif = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.readout = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mem = self.lif.init_leaky()
        spk_acc = torch.zeros(x.size(0), self.fc_in.out_features, device=x.device)
        for _ in range(self.n_steps):
            cur = self.fc_in(x)
            spk, mem = self.lif(cur, mem)
            spk_acc = spk_acc + spk
        return self.readout(spk_acc / self.n_steps)


class RecurrentSpikeRateSNN(nn.Module):
    """Hidden recurrence via previous spikes; spike-rate readout."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_steps: int, beta: float):
        super().__init__()
        self.n_steps = n_steps
        self.fc_in = nn.Linear(in_dim, hidden)
        self.fc_rec = nn.Linear(hidden, hidden, bias=False)
        self.lif = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.readout = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mem = self.lif.init_leaky()
        spk_prev = torch.zeros(x.size(0), self.fc_in.out_features, device=x.device)
        spk_acc = torch.zeros_like(spk_prev)
        for _ in range(self.n_steps):
            cur = self.fc_in(x) + self.fc_rec(spk_prev)
            spk, mem = self.lif(cur, mem)
            spk_prev = spk
            spk_acc = spk_acc + spk
        return self.readout(spk_acc / self.n_steps)


class RateInputSpikeRateSNN(nn.Module):
    """Poisson spike input from x; feedforward LIF; spike-rate readout."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_steps: int, beta: float):
        super().__init__()
        self.n_steps = n_steps
        self.fc_in = nn.Linear(in_dim, hidden)
        self.lif = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.readout = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prob = 0.05 + 0.9 * torch.sigmoid(x)
        spk_in = spikegen.rate(x_prob, num_steps=self.n_steps)
        mem = self.lif.init_leaky()
        spk_acc = torch.zeros(x.size(0), self.fc_in.out_features, device=x.device)
        for t in range(self.n_steps):
            cur = self.fc_in(spk_in[t])
            spk, mem = self.lif(cur, mem)
            spk_acc = spk_acc + spk
        return self.readout(spk_acc / self.n_steps)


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


def build_snn(name: str) -> nn.Module:
    common = (input_dim, hidden_dim, output_dim, num_steps, beta)
    builders = {
        "membrane": MembraneReadoutSNN,
        "spike_rate": SpikeRateReadoutSNN,
        "recurrent_spike": RecurrentSpikeRateSNN,
        "rate_input_spike": RateInputSpikeRateSNN,
    }
    return builders[name](*common)


snn_models = {name: build_snn(name) for name in train_models}
mlp_model = MlpRegressor(input_dim, hidden_dim, output_dim)
primary_snn_key = "spike_rate" if "spike_rate" in snn_models else next(iter(snn_models))
membrane_model_key = "membrane" if "membrane" in snn_models else primary_snn_key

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
viz_snn = build_snn(primary_snn_key)
viz_snn.n_steps = viz_steps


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

for model in snn_models.values():
    model.to(device)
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


histories = {}
for name, model in snn_models.items():
    print(f"Training SNN [{name}]...")
    histories[name] = fit(model, name)
print("\nTraining MLP baseline...")
histories["mlp"] = fit(mlp_model, "MLP")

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

preds_test = {}
with torch.inference_mode():
    for name, model in snn_models.items():
        preds_test[name] = model(x_test.to(device)).cpu()
    preds_test["mlp"] = mlp_model(x_test.to(device)).cpu()

for name, pred in preds_test.items():
    mse = nn.functional.mse_loss(pred, y_test).item()
    print(f"Test MSE — {name:18s} {mse:.4f}")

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
def record_membrane_trace(model: MembraneReadoutSNN, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
if membrane_model_key in snn_models:
    mem_trace, spk_trace = record_membrane_trace(snn_models[membrane_model_key], x_single)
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
else:
    print("Skipping membrane plot — train 'membrane' model to include MembraneReadoutSNN.")

# %% [markdown]
# ## Hidden spike raster (`primary_snn_key`)
#
# For the same test input, raster of hidden spikes $s_{i,t}$ for the **primary** spike-readout model
# (first `max_raster_neurons` units). Compare to the membrane plot above when `membrane` is trained.

# %%
max_raster_neurons = 32


@torch.inference_mode()
def record_hidden_spikes(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = x.to(device)
    mem = model.lif.init_leaky()
    spk_hist = []
    spk_prev = torch.zeros(x.size(0), model.fc_in.out_features, device=x.device)
    if isinstance(model, RateInputSpikeRateSNN):
        x_prob = 0.05 + 0.9 * torch.sigmoid(x)
        spk_in = spikegen.rate(x_prob, num_steps=model.n_steps)
    for t in range(model.n_steps):
        if isinstance(model, RecurrentSpikeRateSNN):
            cur = model.fc_in(x) + model.fc_rec(spk_prev)
        elif isinstance(model, RateInputSpikeRateSNN):
            cur = model.fc_in(spk_in[t])
        else:
            cur = model.fc_in(x)
        spk, mem = model.lif(cur, mem)
        spk_prev = spk
        spk_hist.append(spk.squeeze(0).cpu())
    return torch.stack(spk_hist)


spk_model = snn_models[primary_snn_key]
spk_hist = record_hidden_spikes(spk_model, x_single)
n_show = min(max_raster_neurons, spk_hist.size(1))
t_spk, i_spk = (spk_hist[:, :n_show] > 0).nonzero(as_tuple=True)
fig_raster = go.Figure(
    go.Scattergl(
        x=(t_spk.numpy() * dt_ms),
        y=i_spk.numpy(),
        mode="markers",
        marker=dict(size=4, color="#222"),
    )
)
fig_raster.update_layout(
    title=f"Hidden spikes ({primary_snn_key}, test sample {sample_idx}, {n_show} neurons)",
    xaxis_title="time (ms)",
    yaxis_title="neuron index",
    template="plotly_white",
    height=360,
    width=800,
)
fig_raster.show()

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

snn_colors = {
    "membrane": "#4C78A8",
    "spike_rate": "#54A24B",
    "recurrent_spike": "#E45756",
    "rate_input_spike": "#B279A2",
    "mlp": "#F58518",
}
fig_loss = go.Figure()
for name, hist in histories.items():
    fig_loss.add_trace(
        go.Scatter(
            x=hist["epoch"],
            y=hist["val_mse"],
            name=f"{name} val",
            line=dict(color=snn_colors.get(name, "#888")),
        )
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
    all_pred_j = [preds_test[n][:, j] for n in preds_test]
    lo = float(min(y_np[:, j].min(), *[p.min().item() for p in all_pred_j]))
    hi = float(max(y_np[:, j].max(), *[p.max().item() for p in all_pred_j]))
    for k, (name, pred) in enumerate(preds_test.items()):
        fig_parity.add_trace(
            go.Scatter(
                x=y_np[:, j],
                y=pred[:, j].numpy(),
                mode="markers",
                marker=dict(size=5, opacity=0.45, color=snn_colors.get(name, "#888")),
                name=name,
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
min_bin_count = 3
slice_model_names = list(snn_models.keys()) + ["mlp"]
traces_per_output = 1 + 2 * len(slice_model_names)  # true + (grid + binned) per model
traces_per_slice = output_dim * traces_per_output

bin_edges = np.linspace(x_low, x_high, n_bins + 1)
all_models = {**snn_models, "mlp": mlp_model}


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
        grid_preds = {name: model(x_grid_norm).cpu() for name, model in all_models.items()}

    x_axis = x_grid_raw[:, slice_dim].numpy()
    slice_test = x_test_raw[:, slice_dim].numpy()
    bin_idx = np.clip(np.digitize(slice_test, bin_edges) - 1, 0, n_bins - 1)

    rows = []
    for j in range(output_dim):
        bin_pack = {name: {"x": [], "mean": [], "sem": []} for name in slice_model_names}
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() < min_bin_count:
                continue
            bx = 0.5 * (bin_edges[b] + bin_edges[b + 1])
            n = int(mask.sum())
            for name in slice_model_names:
                vals = preds_test[name][:, j].numpy()[mask]
                bin_pack[name]["x"].append(bx)
                bin_pack[name]["mean"].append(vals.mean())
                bin_pack[name]["sem"].append(vals.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)
        rows.append(
            {
                "y_true": y_true[:, j].numpy(),
                "grid": {name: grid_preds[name][:, j].numpy() for name in slice_model_names},
                "bin": bin_pack,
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
        for name in slice_model_names:
            color = snn_colors.get(name, "#888")
            fig_slice.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=row_data["grid"][name],
                    mode="lines",
                    name=f"{name} (grid)",
                    line=dict(color=color, width=1.5),
                    legendgroup=f"{name}_grid",
                    showlegend=legend_row,
                    visible=show,
                ),
                row=row,
                col=1,
            )
            bp = row_data["bin"][name]
            has_bins = bool(bp["x"])
            fig_slice.add_trace(
                go.Scatter(
                    x=bp["x"] if has_bins else [None],
                    y=bp["mean"] if has_bins else [None],
                    error_y=dict(type="data", array=bp["sem"], visible=True) if has_bins else None,
                    mode="markers",
                    marker=dict(size=6, color=color, symbol="circle-open", line=dict(width=2)),
                    name=f"{name} (test binned)",
                    legendgroup=f"{name}_bin",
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
