"""Render the Task 3 figures from the archived Webots traces.

Optional plotting dependencies: NumPy and Matplotlib.
Run from the group checkout: python tools/plot_nr_results.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "nr" / "figures"

INK = "#182637"
MUTED = "#535F73"
GRID = "#DBE3EC"
BLUE = "#2456A6"
ORANGE = "#AE4B18"
TEAL = "#007E79"
GREY = "#718198"


def load_trace(filename):
    return np.genfromtxt(RESULTS / filename, delimiter=",", names=True, encoding="utf-8-sig")


def junction_index(trace):
    return np.flatnonzero(trace["junction_spike"] == 1)[0]


def mark_events(ax, trace):
    cue_times = trace["time_s"][trace["dark_input"] == 1]
    if len(cue_times):
        ax.axvspan(cue_times[0], cue_times[-1], color="#E9EEF5", zorder=0)
    ax.axvline(trace["time_s"][junction_index(trace)], color=GREY, linestyle="--", linewidth=1.0)


def save(fig, filename):
    fig.savefig(FIGURES / filename, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_paths(a, b):
    fig, ax = plt.subplots(figsize=(7.6, 6.0), layout="constrained")
    ax.set_title("Baseline navigation trajectories", loc="left", pad=13)
    ax.axvline(-0.30, color=GREY, linestyle=":", linewidth=1.2)
    ax.axvline(0.30, color=GREY, linestyle=":", linewidth=1.2)
    for trace, label, color, style in (
        (a, "Maze A · left", BLUE, "-"),
        (b, "Maze B · right", ORANGE, "--"),
    ):
        ax.plot(trace["x"], trace["z"], color=color, linestyle=style, linewidth=2.2, label=label)
        ax.scatter(trace["x"][-1], trace["z"][-1], marker="s", color=color, s=45, zorder=4)
    ax.scatter(a["x"][0], a["z"][0], facecolor="white", edgecolor=INK, s=48, zorder=5)
    ax.annotate("Start", (a["x"][0], a["z"][0]), xytext=(10, -4), textcoords="offset points")
    text_z = -0.253
    ax.text(-0.30, text_z, "A reward boundary", ha="center", color=MUTED, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(0.30, text_z, "B reward boundary", ha="center", color=MUTED, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set(xlim=(-0.42, 0.42), ylim=(0.40, -0.28), xlabel="Webots x (m)", ylabel="Webots z (m)")
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    save(fig, "baseline_trajectories.png")


def plot_baseline_signals(a, b):
    fig, axes = plt.subplots(4, 2, figsize=(11, 8), sharex=True, sharey="row", layout="constrained")
    fig.suptitle("Baseline sensor-to-motor traces", x=0.02, ha="left", fontsize=17, fontweight="bold")
    for side, trace, title in (
        (0, a, "Maze A · no marker"),
        (1, b, "Maze B · black marker"),
    ):
        time = trace["time_s"]
        axes[0, side].set_title(title, loc="left", pad=9)
        for ax in axes[:, side]:
            mark_events(ax, trace)
        axes[0, side].plot(time, np.median([trace["gs0"], trace["gs1"], trace["gs2"]], axis=0), color=BLUE)
        axes[1, side].plot(time, np.maximum(trace["ps2"], trace["ps5"]), color=TEAL, label="Side IR maximum")
        axes[1, side].axhline(145, color=GREY, linestyle=":", linewidth=1, label="Opening threshold")
        axes[2, side].plot(time, trace["cue_voltage_before_reset"], color=ORANGE, label="Cue potential")
        axes[2, side].plot(time, trace["memory_trace"], color=BLUE, label="Memory")
        spike_times = time[trace["cue_spike"] == 1]
        axes[2, side].vlines(spike_times, 1.01, 1.12, color=INK, linewidth=0.8, label="Cue spike")
        axes[3, side].plot(time, trace["v_l"], color=BLUE, label="Left wheel")
        axes[3, side].plot(time, trace["v_r"], color=ORANGE, linestyle="--", label="Right wheel")
        axes[3, side].set_xlabel("Time (s)")
    for ax, label in zip(
        axes[:, 0],
        ("Ground IR median", "Side IR reading", "Network state (a.u.)", "Wheel speed (rad/s)"),
    ):
        ax.set_ylabel(label)
    axes[2, 0].set_ylim(-0.035, 1.2)
    axes[1, 1].legend(loc="upper left", fontsize=8)
    axes[2, 1].legend(loc="upper right", ncol=2, fontsize=8)
    axes[3, 1].legend(loc="lower right", fontsize=8)
    fig.supxlabel("Grey shading: marker detected   ·   Dashed vertical line: junction", fontsize=9, color=MUTED)
    save(fig, "baseline_sensor_to_motor_traces.png")


def plot_parameter_comparison(traces):
    fig, (memory_ax, spike_ax) = plt.subplots(
        2, 1, figsize=(9.5, 5.8), sharex=True, height_ratios=(3.1, 1), layout="constrained"
    )
    memory_ax.set_title("Maze B · one-parameter comparisons", loc="left", pad=12)
    labels = ("Baseline", "Short memory", "High threshold")
    colors = (BLUE, ORANGE, TEAL)
    styles = ("-", "--", "-.")
    for ax in (memory_ax, spike_ax):
        mark_events(ax, traces[0])

    for idx, (trace, label, color, style) in enumerate(zip(traces, labels, colors, styles)):
        times = trace["time_s"]
        values = trace["memory_trace"]
        junction = junction_index(trace)
        turn = "right" if trace["turn_right_spike"][junction] else "left"
        memory_ax.plot(
            times, values, color=color, linestyle=style, linewidth=2.0,
            label=f"{label} · {values[junction]:.3f} at junction · {turn}",
        )
        memory_ax.scatter(times[junction], values[junction], color=color, edgecolor="white", s=44, zorder=5)
        cue_spikes = times[trace["cue_spike"] == 1]
        level = len(labels) - 1 - idx
        offsets = np.full(len(cue_spikes), level)
        spike_ax.vlines(cue_spikes, offsets - 0.26, offsets + 0.26, color=color, linewidth=1.4)
    memory_ax.set_ylabel("Memory trace (a.u.)")
    memory_ax.set_ylim(-0.03, 1.06)
    memory_ax.legend(loc="upper right")
    at_junction = traces[0]["time_s"][junction_index(traces[0])]
    at_marker = traces[0]["time_s"][traces[0]["dark_input"] == 1][0]
    memory_ax.text(at_junction + 0.12, 0.19, "Junction", color=MUTED, fontsize=9)
    memory_ax.text(at_marker + 0.30, 0.06, "Marker", color=MUTED, fontsize=9)
    spike_ax.set_yticks([2, 1, 0], labels)
    spike_ax.set_ylim(-0.5, 2.5)
    spike_ax.set(xlabel="Time (s)", title="Cue spikes")
    save(fig, "maze_b_parameter_comparison.png")


def plot_replay(trace, replay):
    times = trace["time_s"]
    if not np.array_equal(trace["step"], replay["step"]):
        raise ValueError("Baseline and replay step IDs differ.")

    signals = (
        ("memory_trace", "Memory (a.u.)"),
        ("v_l", "Left wheel (rad/s)"),
        ("v_r", "Right wheel (rad/s)"),
    )
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.0), sharex=True, layout="constrained")
    axes[0].set_title("Maze B · recorded navigation and open-loop replay", loc="left", pad=12)
    for ax, (field, units) in zip(axes, signals):
        mark_events(ax, trace)
        ax.plot(times, replay[f"recorded_{field}"], color=BLUE, linewidth=2.8, label="Original")
        ax.plot(times, replay[f"replay_{field}"], color=ORANGE, linewidth=1.5, linestyle="--", label="Replay")
        ax.set_ylabel(units)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fields = [name.removeprefix("recorded_") for name in replay.dtype.names if name.startswith("recorded_")]
    error = max(np.max(np.abs(replay[f"recorded_{field}"] - replay[f"replay_{field}"])) for field in fields)
    fig.supxlabel(
        f"{len(replay)} steps · {len(fields)} signals compared · maximum absolute difference: {error:.3g}",
        fontsize=9, color=MUTED,
    )
    save(fig, "maze_b_open_loop_replay.png")


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    FIGURES.mkdir(parents=True, exist_ok=True)
    a = load_trace("nr_navigation_A_baseline.csv")
    b = load_trace("nr_navigation_B_baseline.csv")
    b_short = load_trace("nr_navigation_B_tau3.csv")
    b_high = load_trace("nr_navigation_B_threshold095.csv")
    replay = load_trace("nr_navigation_B_baseline_replay.csv")
    plot_paths(a, b)
    plot_baseline_signals(a, b)
    plot_parameter_comparison((b, b_short, b_high))
    plot_replay(b, replay)


if __name__ == "__main__":
    main()
