"""Plotting helpers for spike and population visualizations."""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_spike_raster(
    tsgroup,
    trial_idx=None,
    neuron_labels=None,
    figsize=None,
    title=None,
    xlabel="Time (s)",
    ylabel="Neuron",
    ax=None,
):
    """Plot a single-trial spike raster for a multi-neuron TsGroup.

    Draws one horizontal row per neuron with vertical tick marks at spike
    times, restricted to one trial interval from ``tsgroup.time_support``.
    Times are shown relative to trial onset (0 to trial duration). Intended
    for quick inspection of population spike patterns from
    :class:`~neurostatsmodels.populations.GaussianTunedPopulation` or other
    pynapple TsGroups with trial epochs.

    Parameters
    ----------
    tsgroup : nap.TsGroup
        Spike times for all neurons. Trial epochs come from ``time_support``.
    trial_idx : int or None, optional
        Which trial to plot. If None, uses trial 0. Default is None.
    neuron_labels : list of str, optional
        Y-axis labels for each neuron. If None, uses neuron indices.
    figsize : tuple, optional
        Figure size ``(width, height)``. If None, height scales with neuron count.
    title : str, optional
        Axes title.
    xlabel : str, optional
        X-axis label. Default is ``'Time (s)'``.
    ylabel : str, optional
        Y-axis label. Default is ``'Neuron'``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, creates a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the raster.
    ax : matplotlib.axes.Axes
        Axes with the raster.

    Examples
    --------
    >>> pop = GaussianTunedPopulation(n_neurons=10, max_rate=50.0)
    >>> pop.set_means_uniform(np.linspace(-200, 200, 100))
    >>> pop.set_sigmas(50.0)
    >>> spikes = pop.generate_spikes(0.0, duration=1.0, n_trials=5)
    >>> fig, ax = plot_spike_raster(spikes, trial_idx=0)
    """
    # Get trial interval
    trial_epochs = tsgroup.time_support
    n_trials = len(trial_epochs)

    # Handle trial_idx
    if trial_idx is None:
        trial_idx = 0

    if trial_idx >= n_trials:
        raise ValueError(
            f"trial_idx={trial_idx} but only {n_trials} trial(s) available"
        )

    trial_interval = trial_epochs[trial_idx]
    trial_start = trial_interval.start[0]
    trial_end = trial_interval.end[0]
    trial_duration = trial_end - trial_start

    n_neurons = len(tsgroup)
    neuron_indices = sorted(tsgroup.keys())

    # Create figure if needed
    if ax is None:
        if figsize is None:
            width = 10
            height = max(4, n_neurons * 0.3)
            figsize = (width, height)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Generate neuron labels
    if neuron_labels is None:
        neuron_labels = [str(i) for i in neuron_indices]

    # Collect spike times and positions for this trial
    for plot_idx, neuron_idx in enumerate(neuron_indices):
        # Restrict spikes to this trial
        trial_spikes = tsgroup[neuron_idx].restrict(trial_interval)

        if len(trial_spikes) > 0:
            # Convert to relative time within trial
            times = trial_spikes.t - trial_start

            # Plot spikes as vertical lines
            for time in times:
                ax.plot(
                    [time, time], [plot_idx - 0.4, plot_idx + 0.4], "k-", linewidth=1
                )

    # Set axis properties
    ax.set_xlim(0, trial_duration)
    ax.set_ylim(-0.5, n_neurons - 0.5)
    ax.set_yticks(range(n_neurons))
    ax.set_yticklabels(neuron_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title:
        ax.set_title(title)

    ax.grid(False)
    ax.invert_yaxis()

    return fig, ax


class SpikingRNNStructure:
    """Four views of a two-population spiking RNN's synapses.

    Neurons are indexed with excitatory cells first (``0 .. n_e - 1``) and
    inhibitory cells after them. Each synapse is one presynaptic index, one
    postsynaptic index, and the jump it adds to the postsynaptic current, in
    mV. Positive jumps are excitatory and negative jumps are inhibitory.
    Synapses whose jump is exactly 0 are omitted: they do not change the
    postsynaptic current.

    Parameters
    ----------
    n_e, n_i : int
        Number of excitatory and inhibitory cells.
    pre, post : array-like of int
        Presynaptic and postsynaptic indices of each synapse.
    weight_mV : array-like of float
        Jump in postsynaptic current for each synapse, in mV. A single number
        is applied to every synapse.
    title : str, optional
        Title used by :meth:`plot_all`.

    Examples
    --------
    >>> rnn = SpikingRNNStructure(2, 1, [0, 1], [1, 0], [1.5, -0.4])
    >>> fig = rnn.plot_all()
    """

    E_COLOR = "#4C78A8"
    I_COLOR = "#E45756"
    EXT_COLOR = "#888888"

    def __init__(self, n_e, n_i, pre, post, weight_mV, *, title=""):
        self.n_e = int(n_e)
        self.n_i = int(n_i)
        if self.n_e < 0 or self.n_i < 0:
            raise ValueError("n_e and n_i must be non-negative")
        pre = np.asarray(pre, dtype=int).ravel()
        post = np.asarray(post, dtype=int).ravel()
        weight = np.asarray(weight_mV, dtype=float)
        if weight.ndim == 0 or weight.size == 1:
            weight = np.full(pre.size, float(np.reshape(weight, -1)[0]) if pre.size else 0.0)
        else:
            weight = weight.ravel()
        if not (pre.size == post.size == weight.size):
            raise ValueError("pre, post, and weight_mV must have the same length")
        n = self.n_e + self.n_i
        if pre.size and (
            pre.min() < 0 or post.min() < 0 or pre.max() >= n or post.max() >= n
        ):
            raise ValueError("synapse indices are outside the neuron range")
        keep = weight != 0.0
        self.pre = pre[keep]
        self.post = post[keep]
        self.weight_mV = weight[keep]
        self.title = title

    @property
    def n(self):
        """Total number of neurons."""
        return self.n_e + self.n_i

    @staticmethod
    def brian_indices(synapses, pre_offset=0, post_offset=0):
        """Global neuron indices from a Brian2 ``Synapses`` object.

        ``Synapses.i`` and ``Synapses.j`` are indices into that object's source
        and target groups. Pass ``pre_offset`` or ``post_offset`` when the
        group is the inhibitory half of a population whose global indices start
        at ``n_e``.
        """
        pre = np.asarray(synapses.i[:], dtype=int) + int(pre_offset)
        post = np.asarray(synapses.j[:], dtype=int) + int(post_offset)
        return pre, post

    @classmethod
    def from_pathways(cls, n_e, n_i, pathways, *, title=""):
        """Build a network from ``(pre, post, weight_mV)`` groups.

        ``weight_mV`` may be one number for the whole group. Groups are
        concatenated in order.
        """
        pres, posts, weights = [], [], []
        for pathway in pathways:
            if len(pathway) != 3:
                raise ValueError("each pathway is (pre, post, weight_mV)")
            pre, post, weight = pathway
            pre = np.asarray(pre, dtype=int).ravel()
            post = np.asarray(post, dtype=int).ravel()
            if pre.size != post.size:
                raise ValueError("pre and post in a pathway must have the same length")
            weight = np.asarray(weight, dtype=float)
            if weight.ndim == 0 or weight.size == 1:
                weight = np.full(pre.size, float(weight) if weight.ndim == 0 else float(weight.ravel()[0]))
            else:
                weight = weight.ravel()
                if weight.size != pre.size:
                    raise ValueError("weight_mV must match the pathway length")
            pres.append(pre)
            posts.append(post)
            weights.append(weight)
        if not pres:
            return cls(n_e, n_i, [], [], [], title=title)
        return cls(
            n_e,
            n_i,
            np.concatenate(pres),
            np.concatenate(posts),
            np.concatenate(weights),
            title=title,
        )

    def pathway_stats(self):
        """Counts and mean jumps for E→E, E→I, I→E, and I→I.

        ``fraction`` is the number of synapses divided by the number of ordered
        pairs in that block, including the diagonal. A block with no synapses
        is still listed, with ``n_synapses`` 0.
        """
        pre_e = self.pre < self.n_e
        post_e = self.post < self.n_e
        blocks = (
            ("E→E", pre_e & post_e, self.n_e * self.n_e),
            ("E→I", pre_e & ~post_e, self.n_e * self.n_i),
            ("I→E", ~pre_e & post_e, self.n_i * self.n_e),
            ("I→I", ~pre_e & ~post_e, self.n_i * self.n_i),
        )
        stats = []
        for name, mask, n_pairs in blocks:
            count = int(np.count_nonzero(mask))
            mean = float(self.weight_mV[mask].mean()) if count else 0.0
            fraction = count / n_pairs if n_pairs else 0.0
            stats.append(
                dict(
                    name=name,
                    n_synapses=count,
                    n_pairs=int(n_pairs),
                    fraction=float(fraction),
                    mean_weight_mV=mean,
                )
            )
        return stats

    def weight_matrix(self):
        """Dense jump matrix. ``W[i, j]`` is the jump in cell ``i`` when cell ``j`` spikes."""
        matrix = np.zeros((self.n, self.n), dtype=float)
        if self.pre.size:
            np.add.at(matrix, (self.post, self.pre), self.weight_mV)
        return matrix

    def in_degrees(self):
        """Excitatory and inhibitory synapse counts onto each cell.

        Returns
        -------
        from_exc, from_inh : ndarray of shape (n,)
            In-degree of every neuron, excitatory sources and inhibitory
            sources separately.
        """
        from_exc = np.zeros(self.n, dtype=int)
        from_inh = np.zeros(self.n, dtype=int)
        if self.pre.size:
            exc = self.weight_mV > 0
            inh = ~exc
            if np.any(exc):
                from_exc = np.bincount(self.post[exc], minlength=self.n)
            if np.any(inh):
                from_inh = np.bincount(self.post[inh], minlength=self.n)
        return from_exc, from_inh

    def plot_schematic(self, external=None, *, fig=None, row=None, col=None):
        """Population diagram: E, I, recurrent pathways, and external drive.

        ``external`` is a list of dicts with keys ``name`` (node text),
        ``targets`` (``"E"``, ``"I"``, or ``"both"``), and ``label`` (text on
        the arrow). Returns the Plotly figure.
        """
        fig, refs = _figure_for(fig, row, col)
        xref, yref = refs
        stats = {stat["name"]: stat for stat in self.pathway_stats()}
        has_i = self.n_i > 0
        e_pos = np.array([-1.15, 0.0])
        i_pos = np.array([1.15, 0.0])
        # External drive sits above both populations and drops onto them,
        # so those arrows never cross the recurrent ones.
        drives = list(external or [])
        bus_y = 1.35
        if drives:
            _draw_external_drive(
                fig, drives, e_pos, i_pos if has_i else None, bus_y, xref, yref, row, col
            )

        if has_i and stats["E→I"]["n_synapses"]:
            _add_arrow(fig, e_pos, i_pos, self.E_COLOR, xref, yref, y_offset=0.46, pad=0.62, row=row, col=col)
            _add_text(fig, np.array([0.0, 0.92]), _pathway_label(stats["E→I"]), xref, yref, row, col)
        if has_i and stats["I→E"]["n_synapses"]:
            _add_arrow(fig, i_pos, e_pos, self.I_COLOR, xref, yref, y_offset=-0.46, pad=0.62, row=row, col=col)
            _add_text(fig, np.array([0.0, -0.92]), _pathway_label(stats["I→E"]), xref, yref, row, col)
        if stats["E→E"]["n_synapses"]:
            _add_text(fig, e_pos + np.array([0.0, -0.95]), _pathway_label(stats["E→E"]), xref, yref, row, col)
        if has_i and stats["I→I"]["n_synapses"]:
            _add_text(fig, i_pos + np.array([0.0, -0.95]), _pathway_label(stats["I→I"]), xref, yref, row, col)

        _add_population_node(fig, e_pos, f"E<br>{self.n_e}", self.E_COLOR, xref, yref, row, col)
        if has_i:
            _add_population_node(fig, i_pos, f"I<br>{self.n_i}", self.I_COLOR, xref, yref, row, col)

        _style_structure_axes(
            fig,
            row,
            col,
            xlim=(-2.55, 2.55),
            ylim=(-1.55, 2.65),
            title="Populations",
        )
        return fig

    def plot_matrix(self, *, fig=None, row=None, col=None):
        """Heatmap of synaptic jumps. Rows are postsynaptic, columns presynaptic."""
        fig, _refs = _figure_for(fig, row, col)
        matrix = self.weight_matrix()
        colorbar = dict(title="mV", thickness=12, len=0.38 if row else 0.75)
        if row == 1 and col == 2:
            colorbar.update(y=0.82, x=1.02)
        fig.add_trace(
            go.Heatmap(
                z=matrix,
                x=np.arange(self.n),
                y=np.arange(self.n),
                colorscale=[[0.0, self.I_COLOR], [0.5, "#f7f7f7"], [1.0, self.E_COLOR]],
                zmid=0.0,
                colorbar=colorbar,
                hovertemplate="presynaptic %{x}<br>postsynaptic %{y}<br>%{z:.3f} mV<extra></extra>",
                showscale=True,
            ),
            row=row,
            col=col,
        )
        if self.n_i and self.n_e:
            boundary = self.n_e - 0.5
            for axis in ("x", "y"):
                fig.add_shape(
                    type="line",
                    x0=boundary if axis == "x" else -0.5,
                    x1=boundary if axis == "x" else self.n - 0.5,
                    y0=-0.5 if axis == "x" else boundary,
                    y1=self.n - 0.5 if axis == "x" else boundary,
                    line=dict(color="#333333", width=1),
                    row=row,
                    col=col,
                )
        fig.update_xaxes(title_text="Presynaptic index", row=row, col=col)
        fig.update_yaxes(title_text="Postsynaptic index", autorange="reversed", row=row, col=col)
        _panel_title(fig, row, col, "Synaptic jumps W")
        return fig

    def sample_size(self, n_sample):
        """How many cells to draw.

        A nearly complete wiring is drawn with at most 8 cells. A sample of
        that size still shows all-to-all connections without filling the panel.
        """
        n_sample = int(min(max(int(n_sample), 0), self.n))
        fractions = [
            stat["fraction"]
            for stat in self.pathway_stats()
            if stat["n_pairs"] and stat["n_synapses"]
        ]
        if fractions and float(np.mean(fractions)) >= 0.5:
            n_sample = min(n_sample, 8)
        return n_sample

    def plot_sample(self, n_sample=16, seed=0, *, fig=None, row=None, col=None):
        """Synapses among a random subset of cells from this wiring.

        Color is the sign of the jump: blue excitatory, red inhibitory. The
        subset is only a drawing; it is not a different network. Dense
        networks use a smaller subset; see :meth:`sample_size`.
        """
        fig, _refs = _figure_for(fig, row, col)
        n_sample = self.sample_size(n_sample)
        exc_ids, inh_ids = self._sample_ids(n_sample, seed)
        chosen = np.concatenate([exc_ids, inh_ids]) if inh_ids.size else exc_ids
        positions = _sample_positions(exc_ids, inh_ids)
        if chosen.size:
            involved = np.isin(self.pre, chosen) & np.isin(self.post, chosen)
        else:
            involved = np.zeros(self.pre.size, dtype=bool)
        for sign, color, name in ((1, self.E_COLOR, "Excitatory"), (-1, self.I_COLOR, "Inhibitory")):
            if sign > 0:
                mask = involved & (self.weight_mV > 0)
            else:
                mask = involved & (self.weight_mV < 0)
            xs, ys = [], []
            for pre, post in zip(self.pre[mask], self.post[mask]):
                x0, y0 = positions[int(pre)]
                x1, y1 = positions[int(post)]
                xs.extend([x0, x1, None])
                ys.extend([y0, y1, None])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=color, width=1),
                    opacity=0.45,
                    name=name,
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
        _add_sample_nodes(fig, exc_ids, positions, self.E_COLOR, "Excitatory cells", row, col)
        _add_sample_nodes(fig, inh_ids, positions, self.I_COLOR, "Inhibitory cells", row, col)
        _style_structure_axes(
            fig,
            row,
            col,
            xlim=(-2.3, 2.3),
            ylim=(-1.7, 1.7),
            title=f"Sample of {int(chosen.size)} cells",
        )
        return fig

    def plot_degrees(self, *, fig=None, row=None, col=None):
        """Histograms of how many excitatory and inhibitory synapses land on each cell."""
        fig, _refs = _figure_for(fig, row, col)
        from_exc, from_inh = self.in_degrees()
        hi = int(max(from_exc.max() if from_exc.size else 0, from_inh.max() if from_inh.size else 0, 1))
        bin_kw = dict(xbins=dict(start=-0.5, end=hi + 0.5, size=1)) if hi <= 40 else dict(nbinsx=30)
        fig.add_trace(
            go.Histogram(
                x=from_exc,
                name="From excitatory cells",
                marker_color=self.E_COLOR,
                opacity=0.65,
                **bin_kw,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Histogram(
                x=from_inh,
                name="From inhibitory cells",
                marker_color=self.I_COLOR,
                opacity=0.65,
                **bin_kw,
            ),
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text="Synapses onto one cell", row=row, col=col)
        fig.update_yaxes(title_text="Cells", row=row, col=col)
        _panel_title(fig, row, col, "In-degree")
        fig.update_layout(barmode="overlay")
        return fig

    def plot_all(self, external=None, n_sample=16, seed=0):
        """Schematic, jump matrix, sampled graph, and in-degree histograms."""
        n_draw = self.sample_size(n_sample)
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=("Populations", "Synaptic jumps W", f"Sample of {n_draw} cells", "In-degree"),
            horizontal_spacing=0.12,
            vertical_spacing=0.14,
        )
        self.plot_schematic(external=external, fig=fig, row=1, col=1)
        self.plot_matrix(fig=fig, row=1, col=2)
        self.plot_sample(n_sample=n_draw, seed=seed, fig=fig, row=2, col=1)
        self.plot_degrees(fig=fig, row=2, col=2)
        # Subplot titles were set again by the panel helpers; one pass is enough.
        fig.update_layout(
            height=820,
            title=self.title or None,
            barmode="overlay",
            legend=dict(orientation="h", y=-0.08),
            margin=dict(t=80 if self.title else 50, b=40, l=40, r=40),
        )
        return fig

    def _sample_ids(self, n_sample, seed):
        rng = np.random.default_rng(seed)
        n_sample = int(min(max(int(n_sample), 0), self.n))
        if n_sample == 0 or self.n == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        if self.n_i == 0:
            return np.sort(rng.choice(self.n_e, size=min(n_sample, self.n_e), replace=False)), np.array([], dtype=int)
        if self.n_e == 0:
            return np.array([], dtype=int), np.sort(rng.choice(self.n, size=n_sample, replace=False))
        n_i_s = max(1, int(round(n_sample * self.n_i / self.n)))
        n_i_s = min(n_i_s, self.n_i, n_sample - 1)
        n_e_s = min(self.n_e, n_sample - n_i_s)
        exc_ids = rng.choice(self.n_e, size=n_e_s, replace=False)
        inh_ids = self.n_e + rng.choice(self.n_i, size=n_i_s, replace=False)
        return np.sort(exc_ids), np.sort(inh_ids)


def _figure_for(fig, row, col):
    if fig is None:
        fig = go.Figure()
        row = col = None
        return fig, ("x", "y")
    return fig, _axis_refs(row, col)


def _axis_refs(row, col, cols=2):
    if row is None or col is None:
        return "x", "y"
    index = (row - 1) * cols + col
    if index == 1:
        return "x", "y"
    return f"x{index}", f"y{index}"


def _panel_title(fig, row, col, text):
    if row is None:
        fig.update_layout(title=text)
        return
    # make_subplots stores titles as annotations. plot_* methods also set them
    # when called on a combined figure, which would duplicate the title.
    return


def _pathway_label(stat):
    n_pairs = stat["n_pairs"]
    count = stat["n_synapses"]
    fraction = stat["fraction"]
    n_pop = int(round(n_pairs**0.5)) if n_pairs else 0
    square = n_pop * n_pop == n_pairs
    if n_pairs and count == n_pairs:
        connected = "all pairs"
    elif square and count == n_pairs - n_pop:
        connected = "all but self"
    elif n_pairs and fraction >= 0.95:
        connected = "all pairs"
    elif n_pairs:
        connected = f"{fraction:.0%} of pairs"
    else:
        connected = "no pairs"
    return f"{stat['name']}  {stat['mean_weight_mV']:+.2f} mV<br>{connected}"


def _add_population_node(fig, center, text, color, xref, yref, row, col, size=64, font_size=13):
    fig.add_trace(
        go.Scatter(
            x=[center[0]],
            y=[center[1]],
            mode="markers+text",
            marker=dict(size=size, color=color),
            text=[text],
            textfont=dict(color="white", size=font_size),
            textposition="middle center",
            hoverinfo="skip",
            showlegend=False,
        ),
        row=row,
        col=col,
    )


def _add_text(fig, center, text, xref, yref, row, col):
    fig.add_annotation(
        x=float(center[0]),
        y=float(center[1]),
        xref=xref,
        yref=yref,
        text=text,
        showarrow=False,
        font=dict(size=10, color="#222222"),
        align="center",
        bgcolor="rgba(255,255,255,0.88)",
    )


def _add_arrow(fig, start, end, color, xref, yref, y_offset=0.0, pad=0.42, row=None, col=None):
    start = np.asarray(start, dtype=float) + np.array([0.0, y_offset])
    end = np.asarray(end, dtype=float) + np.array([0.0, y_offset])
    vector = end - start
    length = np.linalg.norm(vector)
    if length < 1e-9:
        return
    unit = vector / length
    if length <= 2 * pad:
        pad = 0.25 * length
    tail = start + unit * pad
    head = end - unit * pad
    fig.add_annotation(
        x=float(head[0]),
        y=float(head[1]),
        ax=float(tail[0]),
        ay=float(tail[1]),
        xref=xref,
        yref=yref,
        axref=xref,
        ayref=yref,
        showarrow=True,
        arrowhead=3,
        arrowwidth=1.6,
        arrowcolor=color,
        text="",
    )


def _add_segment(fig, start, end, color, row, col):
    fig.add_trace(
        go.Scatter(
            x=[float(start[0]), float(end[0])],
            y=[float(start[1]), float(end[1])],
            mode="lines",
            line=dict(color=color, width=1.6),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=row,
        col=col,
    )


def _draw_external_drive(fig, drives, e_pos, i_pos, bus_y, xref, yref, row, col):
    """Fork above the populations. One drop lands on each targeted group."""
    color = SpikingRNNStructure.EXT_COLOR
    n_drives = len(drives)
    for index, drive in enumerate(drives):
        origin = np.array([0.0, bus_y + 0.55 + (n_drives - 1 - index) * 0.85])
        targets = drive.get("targets", "both")
        drops = []
        if targets in ("E", "both"):
            drops.append(e_pos)
        if targets in ("I", "both") and i_pos is not None:
            drops.append(i_pos)
        if drops:
            bus = origin + np.array([0.0, -0.46])
            _add_segment(fig, origin + np.array([0.0, -0.28]), bus, color, row, col)
            corners = [np.array([drop[0], bus[1]]) for drop in drops]
            if len(corners) == 2:
                _add_segment(fig, corners[0], corners[1], color, row, col)
            elif len(corners) == 1 and abs(corners[0][0] - bus[0]) > 1e-6:
                _add_segment(fig, bus, corners[0], color, row, col)
            for drop, corner in zip(drops, corners):
                head = np.array([drop[0], drop[1] + 0.58])
                _add_arrow(fig, corner, head, color, xref, yref, pad=0.0, row=row, col=col)
        _add_population_node(
            fig,
            origin,
            str(drive.get("name", "drive")),
            color,
            xref,
            yref,
            row,
            col,
            size=42,
            font_size=11,
        )
        if drive.get("label"):
            _add_text(fig, origin + np.array([0.0, 0.48]), str(drive["label"]), xref, yref, row, col)


def _add_sample_nodes(fig, ids, positions, color, name, row, col):
    if ids.size == 0:
        return
    xs = [positions[int(i)][0] for i in ids]
    ys = [positions[int(i)][1] for i in ids]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=16, color=color, line=dict(width=0.5, color="white")),
            text=[str(int(i)) for i in ids],
            textposition="top center",
            textfont=dict(size=9, color="#222222"),
            name=name,
            hovertemplate="neuron %{text}<extra></extra>",
            showlegend=True,
        ),
        row=row,
        col=col,
    )


def _sample_positions(exc_ids, inh_ids):
    positions = {}
    if exc_ids.size:
        angles = np.linspace(0, 2 * np.pi, exc_ids.size, endpoint=False) - np.pi / 2
        for index, angle in zip(exc_ids, angles):
            positions[int(index)] = np.array([-1.15 + 0.7 * np.cos(angle), 0.7 * np.sin(angle)])
    if inh_ids.size:
        angles = np.linspace(0, 2 * np.pi, inh_ids.size, endpoint=False) - np.pi / 2
        for index, angle in zip(inh_ids, angles):
            positions[int(index)] = np.array([1.15 + 0.7 * np.cos(angle), 0.7 * np.sin(angle)])
    return positions


def _style_structure_axes(fig, row, col, xlim, ylim, title):
    fig.update_xaxes(range=list(xlim), visible=False, row=row, col=col)
    fig.update_yaxes(range=list(ylim), visible=False, row=row, col=col)
    _panel_title(fig, row, col, title)
