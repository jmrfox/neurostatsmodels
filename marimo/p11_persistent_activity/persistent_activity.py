"""Project 11: persistent activity and bistability."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from brian2 import (
        BrianLogger,
        Network,
        NeuronGroup,
        SpikeMonitor,
        Synapses,
        TimedArray,
        defaultclock,
        ms,
        mV,
        prefs,
        second,
        seed as brian_seed,
        start_scope,
    )

    BrianLogger.log_level_error()
    prefs.codegen.target = "numpy"
    np.set_printoptions(precision=4, suppress=True, linewidth=1000)
    return (
        Network,
        NeuronGroup,
        SpikeMonitor,
        Synapses,
        TimedArray,
        brian_seed,
        defaultclock,
        go,
        mo,
        ms,
        mV,
        np,
        second,
        start_scope,
    )


@app.cell
def _(
    Network,
    NeuronGroup,
    SpikeMonitor,
    Synapses,
    TimedArray,
    brian_seed,
    defaultclock,
    ms,
    mV,
    np,
    second,
    start_scope,
):
    from neurostatsmodels.plotting import SpikingRNNStructure

    TAU_M_MS = 20.0
    EL_MV = -70.0
    VTH_MV = -50.0
    VRESET_MV = -65.0
    TREF_MS = 2.0
    TAU_SYN_MS = 10.0
    DELAY_MS = 1.0
    BIN_MS = 5.0
    # Round cut, not a fitted boundary. The low state sits near 0 Hz.
    PERSIST_HZ = 20.0
    N_TRIALS = 12

    def _schedule(duration_ms, pulse_dur_ms, kick_dur_ms):
        """Pulse in the first half, knockdown later, both inside the trial."""
        duration_ms = float(duration_ms)
        pulse_on = 0.25 * duration_ms
        kick_on = 0.60 * duration_ms
        kick_dur = float(min(kick_dur_ms, 0.15 * duration_ms))
        pulse_dur = float(pulse_dur_ms)
        pulse_dur = min(pulse_dur, max(5.0, kick_on - pulse_on - 30.0))
        return pulse_on, pulse_dur, kick_on, kick_dur

    def _stimulus(duration_ms, pulse_on, pulse_dur, pulse_amp, kick_on, kick_dur, kick_amp):
        stim_dt = 1.0
        n_steps = int(np.ceil(duration_ms / stim_dt)) + 2
        t_ms = np.arange(n_steps) * stim_dt
        current = np.zeros(n_steps)
        during_pulse = (t_ms >= pulse_on) & (t_ms < pulse_on + pulse_dur)
        during_kick = (t_ms >= kick_on) & (t_ms < kick_on + kick_dur)
        current[during_pulse] += float(pulse_amp)
        current[during_kick] -= float(kick_amp)
        return TimedArray(current * mV, dt=stim_dt * ms)

    def simulate_memory(
        n_e,
        duration_ms,
        w_exc_mV,
        w_inh_mV,
        sigma_mV,
        pulse_amp_mV,
        pulse_dur_ms,
        kick_amp_mV,
        seed_value,
        kick_dur_ms=40.0,
        dt_ms=0.1,
    ):
        """Excitatory population with optional feedback inhibition and a current pulse.

        Each excitatory spike adds w_exc / N_E to I_syn. Each inhibitory spike
        subtracts w_inh / N_I from excitatory cells. I_ext(t) is the pulse minus
        the knockdown kick.
        """
        start_scope()
        defaultclock.dt = dt_ms * ms
        brian_seed(int(seed_value))

        n_e = int(n_e)
        n_i = max(int(round(0.2 * n_e)), 1)
        pulse_on, pulse_dur, kick_on, kick_dur = _schedule(duration_ms, pulse_dur_ms, kick_dur_ms)
        i_ext = _stimulus(
            duration_ms, pulse_on, pulse_dur, pulse_amp_mV, kick_on, kick_dur, kick_amp_mV
        )

        tau_m = TAU_M_MS * ms
        tau_syn = TAU_SYN_MS * ms
        EL = EL_MV * mV
        Vth = VTH_MV * mV
        Vreset = VRESET_MV * mV
        sigma = float(sigma_mV) * mV
        w_ee = (float(w_exc_mV) / n_e) * mV
        w_ie = (float(w_inh_mV) / n_i) * mV
        namespace = dict(
            tau_m=tau_m,
            tau_syn=tau_syn,
            EL=EL,
            sigma=sigma,
            w_ee=w_ee,
            w_ie=w_ie,
            Vth=Vth,
            Vreset=Vreset,
            I_ext=i_ext,
        )
        eqs = """
        dv/dt = (EL - v + I_syn + I_ext(t)) / tau_m + sigma * xi / sqrt(tau_m) : volt (unless refractory)
        dI_syn/dt = -I_syn / tau_syn : volt
        """
        group = NeuronGroup(
            n_e + n_i,
            eqs,
            threshold="v > Vth",
            reset="v = Vreset",
            refractory=TREF_MS * ms,
            method="euler",
            namespace=namespace,
        )
        group.v = EL
        exc = group[:n_e]
        inh = group[n_e:]
        syn_ee = Synapses(exc, exc, on_pre="I_syn_post += w_ee", namespace=namespace)
        syn_ei = Synapses(exc, inh, on_pre="I_syn_post += w_ee", namespace=namespace)
        syn_ie = Synapses(inh, exc, on_pre="I_syn_post -= w_ie", namespace=namespace)
        syn_ee.connect(condition="j != i")
        syn_ei.connect()
        syn_ie.connect()
        syn_ee.delay = DELAY_MS * ms
        syn_ei.delay = DELAY_MS * ms
        syn_ie.delay = DELAY_MS * ms
        spikes = SpikeMonitor(group)
        Network(group, syn_ee, syn_ei, syn_ie, spikes).run(float(duration_ms) * ms, report=None)
        pre_ee, post_ee = SpikingRNNStructure.brian_indices(syn_ee)
        pre_ei, post_ei = SpikingRNNStructure.brian_indices(syn_ei, post_offset=n_e)
        pre_ie, post_ie = SpikingRNNStructure.brian_indices(syn_ie, pre_offset=n_e)
        structure = SpikingRNNStructure.from_pathways(
            n_e,
            n_i,
            [
                (pre_ee, post_ee, float(w_exc_mV) / n_e),
                (pre_ei, post_ei, float(w_exc_mV) / n_e),
                (pre_ie, post_ie, -float(w_inh_mV) / n_i),
            ],
        )
        return dict(
            spike_t=np.asarray(spikes.t / second),
            spike_i=np.asarray(spikes.i, dtype=int),
            n_e=n_e,
            n_i=n_i,
            pulse_on_s=pulse_on / 1000.0,
            pulse_off_s=(pulse_on + pulse_dur) / 1000.0,
            kick_on_s=kick_on / 1000.0,
            kick_off_s=(kick_on + kick_dur) / 1000.0,
            duration_s=float(duration_ms) / 1000.0,
            structure=structure,
        )

    def _binned_rate(times, n, t0, t1, bin_s):
        edges = np.arange(t0, t1 + bin_s * 0.5, bin_s)
        if edges.size < 2:
            edges = np.array([t0, max(t1, t0 + bin_s)])
        counts, edges = np.histogram(times, bins=edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, counts / (max(n, 1) * bin_s)

    def _window_rate(times, n, t0, t1):
        span = t1 - t0
        if span <= 0 or n <= 0:
            return 0.0
        return float(np.sum((times >= t0) & (times < t1)) / (n * span))

    def summarize_trial(trial, w_inh_mV):
        """Excitatory rate is the one-dimensional state. Late window is after the kick."""
        t0 = 0.0
        t1 = trial["duration_s"]
        exc_t = trial["spike_t"][trial["spike_i"] < trial["n_e"]]
        inh_t = trial["spike_t"][trial["spike_i"] >= trial["n_e"]]
        bin_s = BIN_MS / 1000.0
        centers, exc_hz = _binned_rate(exc_t, trial["n_e"], t0, t1, bin_s)
        _, inh_hz = _binned_rate(inh_t, trial["n_i"], t0, t1, bin_s)
        pre_end = max(trial["pulse_on_s"] - 0.02, 0.05)
        pre_rate = _window_rate(exc_t, trial["n_e"], 0.05, pre_end) if pre_end > 0.05 else 0.0
        late_start = max(trial["kick_off_s"] + 0.05, t1 - 0.15)
        if late_start >= t1 - 0.02:
            late_start = max(trial["pulse_off_s"], t1 - 0.1)
        late_rate = _window_rate(exc_t, trial["n_e"], late_start, t1)
        return dict(
            centers=centers,
            exc_hz=exc_hz,
            inh_hz=inh_hz,
            pre_rate=pre_rate,
            late_rate=late_rate,
            late_start=late_start,
            persistent=late_rate >= PERSIST_HZ,
            show_inh=float(w_inh_mV) > 0.0,
            **trial,
        )

    return (
        BIN_MS,
        DELAY_MS,
        EL_MV,
        N_TRIALS,
        PERSIST_HZ,
        TAU_M_MS,
        TAU_SYN_MS,
        TREF_MS,
        VRESET_MV,
        VTH_MV,
        simulate_memory,
        summarize_trial,
    )


@app.cell(hide_code=True)
def _(DELAY_MS, EL_MV, PERSIST_HZ, TAU_M_MS, TAU_SYN_MS, TREF_MS, VRESET_MV, VTH_MV, mo):
    mo.md(rf"""
    # Persistent activity and bistability

    Project 11 asks when recurrent excitation is strong enough to store one bit:
    after a brief input, does the population stay in a high-rate state, or does
    it fall back to rest?

    ## Network

    The spike mechanism is the same current-based leaky integrate-and-fire cell
    as in Project 10. $N_E$ cells are excitatory and $N_I \approx 0.2 N_E$ are
    inhibitory. The membrane potential $v$, in mV, obeys

    $$
    \tau_m \dot v = E_L - v + I_{{\mathrm{{syn}}}} + I_{{\mathrm{{ext}}}}(t) + \sigma \sqrt{{\tau_m}}\,\xi.
    $$

    $\tau_m = {TAU_M_MS:g}$ ms is the membrane time constant. $E_L = {EL_MV:g}$ mV
    is the leak reversal. $I_{{\mathrm{{syn}}}}$ and $I_{{\mathrm{{ext}}}}$ are
    currents already scaled by the membrane resistance, so both are in mV.
    $\sigma$ is the noise amplitude in mV. $\xi$ is unit Gaussian white noise.
    The factor $\sqrt{{\tau_m}}$ puts $\sigma$ in millivolts, as in Project 10.
    A spike is emitted when $v$ reaches $V_{{\mathrm{{th}}}} = {VTH_MV:g}$ mV;
    $v$ then resets to $V_{{\mathrm{{reset}}}} = {VRESET_MV:g}$ mV and the cell
    is refractory for {TREF_MS:g} ms.

    Synaptic current decays as

    $$
    \tau_{{\mathrm{{syn}}}} \dot I_{{\mathrm{{syn}}}} = -I_{{\mathrm{{syn}}}},
    $$

    with $\tau_{{\mathrm{{syn}}}} = {TAU_SYN_MS:g}$ ms. Spikes act after a delay
    of {DELAY_MS:g} ms. An excitatory spike adds $w_{{\mathrm{{exc}}}}/N_E$ mV
    to every other cell, excitatory or inhibitory. An inhibitory spike subtracts
    $w_{{\mathrm{{inh}}}}/N_I$ mV from excitatory cells only; inhibitory cells do
    not inhibit each other. $w_{{\mathrm{{exc}}}}$ and $w_{{\mathrm{{inh}}}}$ are
    mean-field gains in mV: the total jump into a cell when the whole
    presynaptic population spikes once is $w$, not $w$ times $N$. This is the
    opposite convention from Project 10, where $w_{{\mathrm{{exc}}}}$ was the
    jump of a single synapse. $w_{{\mathrm{{inh}}}} = 0$ removes feedback
    inhibition.

    $I_{{\mathrm{{ext}}}}(t)$ is an external current in mV. It equals the pulse
    amplitude during the stimulus, equals the negative of the knockdown
    amplitude during the kick, and is zero otherwise. The pulse starts at a
    quarter of the trial; the kick starts at 60% of the trial and lasts 40 ms
    (less if the trial is short). The pulse width is shortened if it would run
    into the kick.

    ## Wiring

    The figure under **Run trial** is the synapses of that trial. It does not
    depend on the pulse or the kick, only on $N_E$, $w_{{\mathrm{{exc}}}}$, and
    $w_{{\mathrm{{inh}}}}$.

    The population diagram groups synapses that share a source population and a
    target population. An excitatory spike adds $w_{{\mathrm{{exc}}}}/N_E$ mV
    to every other cell, so $E \rightarrow E$ and $E \rightarrow I$ are labeled
    with that jump. An inhibitory spike subtracts $w_{{\mathrm{{inh}}}}/N_I$ mV
    from excitatory cells only. If $w_{{\mathrm{{inh}}}} = 0$, that pathway
    adds nothing and is left off the diagram. The external node is
    $I_{{\mathrm{{ext}}}}(t)$, applied to every cell.

    The matrix $W$ lists the same jumps per cell. $W_{{ij}}$ is the jump in
    $I_{{\mathrm{{syn}}}}$ of postsynaptic cell $i$, in mV, when presynaptic
    cell $j$ spikes. Indices $0$ through $N_E - 1$ are excitatory; the rest are
    inhibitory. Blue is a positive jump and red is a negative jump. Because
    the weights are mean-field, each entry is $w/N$ rather than $w$.

    The sample graph draws those synapses among a random subset of cells.
    In-degree is the number of synapses onto one cell. With all-to-all
    excitation, excitatory in-degree sits near $N_E$.

    ## Why the rate can be bistable

    Let $r_E$ be the excitatory population rate in Hz, and $r_I$ the inhibitory
    rate. In a steady state the mean synaptic current in an excitatory cell is
    approximately

    $$
    \langle I_{{\mathrm{{syn}}}} \rangle
    = \tau_{{\mathrm{{syn}}}} (w_{{\mathrm{{exc}}}} r_E - w_{{\mathrm{{inh}}}} r_I),
    $$

    with $\tau_{{\mathrm{{syn}}}}$ in seconds, because each excitatory spike
    contributes $w_{{\mathrm{{exc}}}}/N_E$ and an exponential synapse averages
    to weight times rate times $\tau_{{\mathrm{{syn}}}}$. The leaky
    integrate-and-fire firing-rate curve $\Phi(I)$, for a constant current
    $I$ in mV, is zero when that current leaves $v$ below
    $V_{{\mathrm{{th}}}}$, and it saturates near the reciprocal of the
    refractory period ({TREF_MS:g} ms) when the current is large. A fixed
    point solves $r_E = \Phi(\langle I_{{\mathrm{{syn}}}} \rangle)$.
    For small $w_{{\mathrm{{exc}}}}$ the only stable solution is the quiet
    state. For large $w_{{\mathrm{{exc}}}}$ the saturating part of $\Phi$ adds
    a second stable state at high rate, separated from rest by an unstable
    threshold. The pulse is a temporary $I_{{\mathrm{{ext}}}}$ that can carry
    $r_E$ across that threshold. With $w_{{\mathrm{{inh}}}} = 0$ the high state
    sits on the fast, refractory-limited plateau. Raising $w_{{\mathrm{{inh}}}}$
    subtracts current proportional to $r_I$ and can hold the same memory at a
    lower rate. That is inhibitory stabilization.

    The state variable plotted below is $r_E(t)$, the excitatory spike count
    per second. The late rate is the mean of $r_E$ from after the kick to the
    end of the trial. A late rate of at least {PERSIST_HZ:g} Hz is labeled the
    high state. That line is a fixed label, not an estimated bifurcation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## One trial

    The orange band is the pulse: $I_{\mathrm{ext}}$ equals the pulse amplitude,
    starting at 25% of the trial. The knockdown, if its amplitude is above zero,
    sets $I_{\mathrm{ext}}$ to the negative of that amplitude starting at 60%
    of the trial. **Run trial** simulates once. The late rate is the mean of
    $r_E$ after both of those windows. The basin comparison and the histogram
    below set the kick amplitude to zero, so they isolate the pulse.
    """)
    return


@app.cell
def _(mo):
    w_exc = mo.ui.slider(0.0, 120.0, value=60.0, step=5.0, label="w_exc (mV)")
    w_inh = mo.ui.slider(0.0, 80.0, value=0.0, step=5.0, label="w_inh (mV)")
    sigma = mo.ui.slider(0.0, 8.0, value=1.0, step=0.5, label="Noise σ (mV)")
    pulse_amp = mo.ui.slider(0.0, 60.0, value=40.0, step=5.0, label="Pulse (mV)")
    pulse_dur = mo.ui.slider(10.0, 100.0, value=40.0, step=5.0, label="Pulse width (ms)")
    kick_amp = mo.ui.slider(0.0, 60.0, value=0.0, step=5.0, label="Knockdown kick (mV)")
    n_exc = mo.ui.slider(100, 400, value=200, step=50, label="N_E")
    duration_ms = mo.ui.slider(400, 1200, value=800, step=100, label="Duration (ms)")
    sim_seed = mo.ui.number(0, 9999, value=1, step=1, label="Seed")
    run_trial = mo.ui.run_button(label="Run trial")
    mo.vstack(
        [
            mo.hstack([w_exc, w_inh, sigma], wrap=True),
            mo.hstack([pulse_amp, pulse_dur, kick_amp], wrap=True),
            mo.hstack([n_exc, duration_ms, sim_seed, run_trial], wrap=True),
        ]
    )
    return (
        duration_ms,
        kick_amp,
        n_exc,
        pulse_amp,
        pulse_dur,
        run_trial,
        sigma,
        sim_seed,
        w_exc,
        w_inh,
    )


@app.cell
def _(
    duration_ms,
    kick_amp,
    mo,
    n_exc,
    pulse_amp,
    pulse_dur,
    run_trial,
    sigma,
    sim_seed,
    simulate_memory,
    summarize_trial,
    w_exc,
    w_inh,
):
    mo.stop(not run_trial.value, mo.md("_Click **Run trial** to simulate._"))
    _trial = simulate_memory(
        n_e=int(n_exc.value),
        duration_ms=float(duration_ms.value),
        w_exc_mV=float(w_exc.value),
        w_inh_mV=float(w_inh.value),
        sigma_mV=float(sigma.value),
        pulse_amp_mV=float(pulse_amp.value),
        pulse_dur_ms=float(pulse_dur.value),
        kick_amp_mV=float(kick_amp.value),
        seed_value=int(sim_seed.value),
    )
    summary = summarize_trial(_trial, float(w_inh.value))
    return (summary,)


@app.cell
def _(mo, sim_seed, summary):
    fig_structure = summary["structure"].plot_all(
        external=[
            {
                "name": "I_ext(t)",
                "targets": "both",
                "label": "pulse and kick",
            }
        ],
        seed=int(sim_seed.value),
    )
    fig_structure
    return


@app.cell
def _(PERSIST_HZ, go, mo, summary):
    _exc = summary["spike_i"] < summary["n_e"]
    fig_raster = go.Figure()
    fig_raster.add_trace(
        go.Scattergl(
            x=summary["spike_t"][_exc],
            y=summary["spike_i"][_exc],
            mode="markers",
            name="Excitatory",
            marker=dict(size=3, color="#4C78A8"),
        )
    )
    if summary["show_inh"]:
        fig_raster.add_trace(
            go.Scattergl(
                x=summary["spike_t"][~_exc],
                y=summary["spike_i"][~_exc],
                mode="markers",
                name="Inhibitory",
                marker=dict(size=3, color="#E45756"),
            )
        )
    fig_raster.update_layout(
        height=420,
        title="Raster",
        xaxis_title="Time (s)",
        yaxis_title="Neuron",
        margin=dict(t=50, b=40),
    )

    fig_rate = go.Figure()
    fig_rate.add_trace(
        go.Scatter(x=summary["centers"], y=summary["exc_hz"], name="E rate", line=dict(color="#4C78A8"))
    )
    if summary["show_inh"]:
        fig_rate.add_trace(
            go.Scatter(x=summary["centers"], y=summary["inh_hz"], name="I rate", line=dict(color="#E45756"))
        )
    fig_rate.add_hline(y=PERSIST_HZ, line_dash="dash", line_color="#888888")
    fig_rate.add_vrect(
        x0=summary["pulse_on_s"],
        x1=summary["pulse_off_s"],
        fillcolor="#F58518",
        opacity=0.2,
        line_width=0,
    )
    fig_rate.update_layout(
        height=340,
        title="Excitatory population rate",
        xaxis_title="Time (s)",
        yaxis_title="Rate (Hz)",
        margin=dict(t=50, b=40),
    )
    _held = "high state" if summary["persistent"] else "quiet state"
    note = mo.md(
        f"Pre-pulse $r_E$ is **{summary['pre_rate']:.1f} Hz** "
        f"(mean rate before the orange pulse). "
        f"Late $r_E$ is **{summary['late_rate']:.1f} Hz** "
        f"(mean from {summary['late_start']:.2f} s to the end of the trial). "
        f"Relative to the {PERSIST_HZ:g} Hz label, that late rate is the **{_held}**. "
        "The dashed line on the rate plot is that same label, not a fitted threshold."
    )
    mo.vstack([fig_raster, fig_rate, note])
    return


@app.cell
def _(go, kick_amp, mo, summary):
    fig_kick = go.Figure()
    fig_kick.add_trace(
        go.Scatter(
            x=summary["centers"],
            y=summary["exc_hz"],
            name="E rate",
            line=dict(color="#4C78A8"),
        )
    )
    fig_kick.add_vrect(
        x0=summary["pulse_on_s"],
        x1=summary["pulse_off_s"],
        fillcolor="#F58518",
        opacity=0.2,
        line_width=0,
    )
    fig_kick.add_vrect(
        x0=summary["kick_on_s"],
        x1=summary["kick_off_s"],
        fillcolor="#B279A2",
        opacity=0.25,
        line_width=0,
    )
    fig_kick.update_layout(
        height=320,
        title=f"Knockdown kick of {float(kick_amp.value):.0f} mV (purple)",
        xaxis_title="Time (s)",
        yaxis_title="E rate (Hz)",
        margin=dict(t=50, b=40),
        showlegend=False,
    )
    if float(kick_amp.value) <= 0.0:
        _kick_text = (
            "The kick amplitude is 0 mV, so $I_{\\mathrm{ext}}$ is unchanged in the purple window. "
            "That window is only where a negative current would be applied. "
            "The late $r_E$ still reflects the pulse alone."
        )
    elif summary["persistent"]:
        _kick_text = (
            "After the negative kick, late $r_E$ is still in the high state. "
            "The perturbation did not carry the rate back across the unstable threshold."
        )
    else:
        _kick_text = (
            "After the negative kick, late $r_E$ is in the quiet state. "
            "The perturbation pushed the population out of the high basin."
        )
    mo.vstack([fig_kick, mo.md(_kick_text)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Two basins

    Same $w_{\mathrm{exc}}$, $w_{\mathrm{inh}}$, $\sigma$, pulse width, $N_E$,
    duration, and seed, with the kick amplitude set to zero. One trial has
    $I_{\mathrm{ext}} = 0$ for the whole trial. The other uses the pulse
    amplitude above. Both traces are $r_E(t)$. A gap that remains after the
    orange window means the pulse selected the high attractor. A gap that
    closes means the pulse was only a transient bump.
    """)
    return


@app.cell
def _(mo):
    run_basins = mo.ui.run_button(label="Compare pulse on and off")
    run_basins
    return (run_basins,)


@app.cell
def _(
    duration_ms,
    go,
    mo,
    n_exc,
    np,
    pulse_amp,
    pulse_dur,
    run_basins,
    sigma,
    sim_seed,
    simulate_memory,
    summarize_trial,
    w_exc,
    w_inh,
):
    mo.stop(not run_basins.value, mo.md("_Click **Compare pulse on and off**._"))
    _common = dict(
        n_e=int(n_exc.value),
        duration_ms=float(duration_ms.value),
        w_exc_mV=float(w_exc.value),
        w_inh_mV=float(w_inh.value),
        sigma_mV=float(sigma.value),
        pulse_dur_ms=float(pulse_dur.value),
        kick_amp_mV=0.0,
        seed_value=int(sim_seed.value),
    )
    quiet = summarize_trial(simulate_memory(pulse_amp_mV=0.0, **_common), float(w_inh.value))
    kicked = summarize_trial(
        simulate_memory(pulse_amp_mV=float(pulse_amp.value), **_common),
        float(w_inh.value),
    )
    fig_basins = go.Figure()
    fig_basins.add_trace(
        go.Scatter(x=quiet["centers"], y=quiet["exc_hz"], name="No pulse", line=dict(color="#54A24B"))
    )
    fig_basins.add_trace(
        go.Scatter(x=kicked["centers"], y=kicked["exc_hz"], name="Pulse", line=dict(color="#4C78A8"))
    )
    fig_basins.add_vrect(
        x0=kicked["pulse_on_s"],
        x1=kicked["pulse_off_s"],
        fillcolor="#F58518",
        opacity=0.2,
        line_width=0,
    )
    fig_basins.update_layout(
        height=360,
        title="Population rate from two input histories",
        xaxis_title="Time (s)",
        yaxis_title="E rate (Hz)",
        margin=dict(t=50, b=40),
    )
    _sep = abs(kicked["late_rate"] - quiet["late_rate"])
    basin_note = mo.md(
        f"No pulse, late $r_E$ **{quiet['late_rate']:.1f} Hz**. "
        f"Pulse, late $r_E$ **{kicked['late_rate']:.1f} Hz**. "
        f"The gap is **{_sep:.1f} Hz**. "
        "A gap that is still large at the end of the trial means two attractors. "
        "A small gap means the pulse did not leave $r_E$ in a different state."
    )
    mo.vstack([fig_basins, basin_note])
    return


@app.cell(hide_code=True)
def _(N_TRIALS, mo):
    mo.md(rf"""
    ## Final states

    {N_TRIALS} trials use the pulse and set the kick to zero. They differ only
    by the noise seed. Each bar counts trials by their late $r_E$. One peak
    means the pulse writes the same memory on every seed. A second peak, or a
    smear toward 0 Hz, means $\sigma$ or a weak pulse lets some trials fall
    back to the quiet state.
    """)
    return


@app.cell
def _(mo):
    run_hist = mo.ui.run_button(label="Run 12 trials")
    run_hist
    return (run_hist,)


@app.cell
def _(
    N_TRIALS,
    PERSIST_HZ,
    duration_ms,
    go,
    mo,
    n_exc,
    np,
    pulse_amp,
    pulse_dur,
    run_hist,
    sigma,
    sim_seed,
    simulate_memory,
    summarize_trial,
    w_exc,
    w_inh,
):
    mo.stop(not run_hist.value, mo.md("_Click **Run 12 trials**._"))
    _rates = []
    _base = int(sim_seed.value)
    for _k in mo.status.progress_bar(range(N_TRIALS), title="Trials"):
        _trial_k = simulate_memory(
            n_e=int(n_exc.value),
            duration_ms=float(duration_ms.value),
            w_exc_mV=float(w_exc.value),
            w_inh_mV=float(w_inh.value),
            sigma_mV=float(sigma.value),
            pulse_amp_mV=float(pulse_amp.value),
            pulse_dur_ms=float(pulse_dur.value),
            kick_amp_mV=0.0,
            seed_value=_base + _k,
        )
        _rates.append(summarize_trial(_trial_k, float(w_inh.value))["late_rate"])
    late_rates = np.asarray(_rates, dtype=float)
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=late_rates, nbinsx=8, marker_color="#4C78A8", name="Late rate"))
    fig_hist.add_vline(x=PERSIST_HZ, line_dash="dash", line_color="#888888")
    fig_hist.update_layout(
        height=340,
        title="Late excitatory rate across seeds",
        xaxis_title="Late rate (Hz)",
        yaxis_title="Trials",
        showlegend=False,
        margin=dict(t=50, b=40),
    )
    _n_high = int(np.sum(late_rates >= PERSIST_HZ))
    hist_note = mo.md(
        f"**{_n_high} / {N_TRIALS}** trials ended with late $r_E$ at or above "
        f"the {PERSIST_HZ:g} Hz label. "
        f"Median late $r_E$ **{np.median(late_rates):.1f} Hz** "
        f"(min {late_rates.min():.1f}, max {late_rates.max():.1f}). "
        "A tight cluster is a reliable memory; a spread down toward 0 Hz is a memory that noise erases on some trials."
    )
    mo.vstack([fig_hist, hist_note])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Takeaways

    - Recurrent excitation stores the bit when $w_{\mathrm{exc}}$ is large
      enough that $\Phi$ has a high-rate fixed point. The pulse has to carry
      $r_E$ across the unstable threshold; after that, $I_{\mathrm{ext}}$ can
      return to zero.
    - The memory fails if $w_{\mathrm{exc}}$ is too small, the pulse never
      crosses the threshold, $\sigma$ kicks $r_E$ back, or the negative kick
      does.
    - The gap between the no-pulse and pulsed late rates, and the width of the
      late-rate histogram, are how separated and how reliable the two states are.
    - On this slow timescale the spiking network behaves as a bistable
      dynamical system whose coordinate is $r_E$.
    """)
    return


if __name__ == "__main__":
    app.run()
