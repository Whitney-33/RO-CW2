"""Figures for the evolved (ER) controller: evolution progress, trajectories, memory traces.

Figure script only (not part of the Webots controllers).  It uses matplotlib,
which the brief allows for poster/video figures.  Run from the project root:

    python tools/plot_er_results.py

Inputs (written by controllers/supervisorGA - ER):
    results/er/evolution_log.csv            one row per generation
    results/er/evolution_population.csv     one row per individual per generation
    controllers/supervisorGA - ER/Best.npy  champion genotype
    results/er/traces/*.csv                 per-step traces of evaluation trials (ER_MODE=evaluate / lesion)
    results/er/*_eval_summary_*.csv         per-trial evaluation summaries
Missing inputs are skipped.  Figures are written to results/er/figures/.

Drafted with the help of a generative AI coding assistant; reviewed by the group.
"""

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ER_RESULTS = ROOT / "results" / "er"
BEST_PATH = ROOT / "controllers" / "supervisorGA - ER" / "Best.npy"
NETWORK_PATH = ROOT / "controllers" / "epuck_python - ER" / "elman_network.py"

# Wall boxes from worlds/e-puck_Robotics_TMaze_Webots2023.wbt: (centre x, centre z, size x, size z)
WALLS = [(-0.002842, -0.432401, 0.9, 0.03), (-0.002842, -0.242401, 0.9, 0.06),
         (-0.432842, -0.002401, 0.03, 0.9), (0.437158, -0.002401, 0.03, 0.9),
         (0.087, 0.181, 0.05, 0.5), (-0.07, 0.173, 0.05, 0.5),
         (-0.002842, 0.437599, 0.9, 0.03), (-0.244, -0.082401, 0.4, 0.05),
         (0.261, -0.082401, 0.4, 0.05)]
MARK = (0.01, 0.193, 0.11, 0.08)
ZONE_X = 0.30
COLORS = {"maze_A": "#1f77b4", "maze_B": "#d62728"}


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {(out_dir / name).relative_to(ROOT)}")


# --------------------------------------------------------------------------- evolution
def plot_evolution(out_dir):
    log_path = ER_RESULTS / "evolution_log.csv"
    if not log_path.exists():
        print("skip evolution plots: no evolution_log.csv")
        return
    rows = read_csv(log_path)
    gen = column(rows, "generation")
    best, mean, std = column(rows, "best_fitness"), column(rows, "mean_fitness"), column(rows, "std_fitness")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax1.fill_between(gen, mean - std, mean + std, color="tab:green", alpha=0.2, label="mean ± 1 std")
    ax1.plot(gen, best, color="tab:red", label="best")
    ax1.plot(gen, mean, color="tab:green", label="mean")
    ax1.plot(gen, column(rows, "min_fitness"), color="grey", lw=0.8, label="worst")
    ax1.set_ylabel("fitness (mean of trials)")
    ax1.set_title("ER fitness progression")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(gen, column(rows, "pop_success_rate_A"), color=COLORS["maze_A"], label="success T-maze A")
    ax2.plot(gen, column(rows, "pop_success_rate_B"), color=COLORS["maze_B"], label="success T-maze B")
    ax2.plot(gen, column(rows, "pop_both_solved_rate"), color="black", label="all trials solved")
    ax2.plot(gen, column(rows, "pop_wrong_turn_rate"), color="tab:orange", ls="--", label="wrong turns")
    ax2.set_xlabel("generation")
    ax2.set_ylabel("fraction of population trials")
    ax2.set_ylim(-0.02, 1.02)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax2.grid(alpha=0.3)
    save(fig, out_dir, "er_fitness_progression.png")

    pop_path = ER_RESULTS / "evolution_population.csv"
    if pop_path.exists():
        pop = read_csv(pop_path)
        generations = sorted({int(r["generation"]) for r in pop})
        data = [[float(r["fitness"]) for r in pop if int(r["generation"]) == g] for g in generations]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.boxplot(data, positions=generations, widths=0.6, showfliers=False)
        for g, values in zip(generations, data):
            ax.scatter(np.full(len(values), g), values, s=4, color="tab:blue", alpha=0.3)
        step = max(1, len(generations) // 10)
        ax.set_xticks(generations[::step])
        ax.set_xticklabels(generations[::step])
        ax.set_xlabel("generation")
        ax.set_ylabel("individual fitness")
        ax.set_title("Fitness variation across the population")
        ax.grid(alpha=0.3)
        save(fig, out_dir, "er_population_variation.png")


# --------------------------------------------------------------------------- trajectories
def draw_maze(ax, show_mark):
    for cx, cz, sx, sz in WALLS:
        ax.add_patch(Rectangle((cx - sx / 2, -(cz + sz / 2)), sx, sz, color="#b03030", alpha=0.6, lw=0))
    if show_mark:
        cx, cz, sx, sz = MARK
        ax.add_patch(Rectangle((cx - sx / 2, -(cz + sz / 2)), sx, sz, color="black"))
    for x0, x1 in ((-0.42, -ZONE_X), (ZONE_X, 0.42)):
        ax.add_patch(Rectangle((x0, 0.107), x1 - x0, 0.105, color="gold", alpha=0.35, lw=0))
    ax.set_xlim(-0.46, 0.46)
    ax.set_ylim(-0.46, 0.46)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]  (left  <->  right)")
    ax.set_ylabel("-z [m]  (start at bottom)")


def plot_trajectories(out_dir, prefix="er", title="Evolved controller", noise="clean"):
    traces = ER_RESULTS / "traces"
    found = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, maze, label in zip(axes, ("maze_A", "maze_B"), ("T-maze A (no marker)", "T-maze B (marker)")):
        draw_maze(ax, show_mark=(maze == "maze_B"))
        for path in sorted(traces.glob(f"{prefix}_{maze}_{noise}_trial*.csv")):
            rows = read_csv(path)
            ax.plot(column(rows, "x"), -column(rows, "z"), color=COLORS[maze], lw=1, alpha=0.8)
            ax.plot(float(rows[-1]["x"]), -float(rows[-1]["z"]), "o", color=COLORS[maze], ms=4)
            found = True
        ax.set_title(label)
    if not found:
        plt.close(fig)
        print(f"skip trajectory plot: no {prefix} {noise} traces")
        return
    fig.suptitle(f"{title} ({noise} sensors): representative trajectories")
    save(fig, out_dir, f"{prefix}_{noise}_trajectories.png")


# --------------------------------------------------------------------------- memory traces
def plot_memory_traces(out_dir):
    traces = ER_RESULTS / "traces"
    paths = {m: sorted(traces.glob(f"er_{m}_clean_trial1.csv")) for m in ("maze_A", "maze_B")}
    if not all(paths.values()):
        print("skip memory trace plot: need er_maze_A_clean_trial1.csv and er_maze_B_clean_trial1.csv")
        return
    data = {m: read_csv(p[0]) for m, p in paths.items()}
    hidden_names = [k for k in data["maze_A"][0] if k.startswith("h")]

    # Unit whose activation differs most between the mazes while still in the stem
    # (after the marker, before the junction) = candidate memory unit.
    def stem_mean(rows, name):
        vals = [float(r[name]) for r in rows if -0.06 < float(r["z"]) < 0.15]
        return np.mean(vals) if vals else 0.0

    gaps = {h: abs(stem_mean(data["maze_A"], h) - stem_mean(data["maze_B"], h)) for h in hidden_names}
    memory_unit = max(gaps, key=gaps.get)

    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for maze, rows in data.items():
        t = column(rows, "time_s")
        t = t - t[0]
        darkness = np.clip((840 - (column(rows, "gs0") + column(rows, "gs1") + column(rows, "gs2")) / 3) / 540, 0, 1)
        label = "A" if maze == "maze_A" else "B"
        axes[0].plot(t, darkness, color=COLORS[maze], label=f"T-maze {label}")
        axes[1].plot(t, column(rows, memory_unit), color=COLORS[maze], label=f"{memory_unit}, maze {label}")
        # The wheel commands alternate quickly, so the raw difference is drawn faintly and a
        # 0.5 s moving average shows the net steering.
        steering = column(rows, "v_l") - column(rows, "v_r")
        window = max(1, int(round(0.5 / np.median(np.diff(t))))) if len(t) > 1 else 1
        smoothed = np.convolve(steering, np.ones(window) / window, mode="same")
        axes[2].plot(t, steering, color=COLORS[maze], lw=0.4, alpha=0.25)
        axes[2].plot(t, smoothed, color=COLORS[maze], lw=1.8, label=f"maze {label} (0.5 s mean)")
        axes[3].plot(t, -column(rows, "z"), color=COLORS[maze], label=f"maze {label}")
        junction = np.argmax(column(rows, "z") < -0.10) if np.any(column(rows, "z") < -0.10) else None
        if junction:
            for ax in axes:
                ax.axvline(t[junction], color=COLORS[maze], ls=":", lw=0.8)
    axes[0].set_ylabel("ground darkness")
    axes[1].set_ylabel("hidden activation")
    axes[2].set_ylabel("v_l - v_r [rad/s]\n(>0: turning right)")
    axes[3].set_ylabel("-z [m]")
    axes[3].set_xlabel("time in trial [s]   (dotted: robot enters the junction)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    axes[0].set_title(f"Cue retention in the evolved network (unit {memory_unit} differs most between mazes)")
    save(fig, out_dir, "er_memory_traces.png")

    fig, axes = plt.subplots(len(hidden_names), 1, figsize=(9, 1.6 * len(hidden_names)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), hidden_names):
        for maze, rows in data.items():
            t = column(rows, "time_s")
            ax.plot(t - t[0], column(rows, name), color=COLORS[maze], lw=1)
        ax.set_ylabel(name)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].set_xlabel("time in trial [s]  (blue: maze A, red: maze B)")
    save(fig, out_dir, "er_hidden_units.png")


# --------------------------------------------------------------------------- network diagram
def plot_network(out_dir, threshold=1.5):
    if not BEST_PATH.exists():
        print("skip network plot: no Best.npy")
        return
    spec = importlib.util.spec_from_file_location("elman_network", NETWORK_PATH)
    net_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net_module)
    network = net_module.ElmanNetwork()
    genotype = np.load(BEST_PATH)
    if len(genotype) != network.genome_length:
        print("skip network plot: Best.npy does not match the network")
        return
    network.set_genome(genotype)

    inputs = ["gs0", "gs1", "gs2"] + [f"ps{i}" for i in range(8)] + ["bias"]
    hidden = [f"h{i}" for i in range(network.n_hidden)]
    outputs = ["left wheel", "right wheel"]
    pos = {}
    for i, n in enumerate(inputs):
        pos[n] = (0.0, 1 - i / (len(inputs) - 1))
    for i, n in enumerate(hidden):
        pos[n] = (1.0, 0.9 - 0.8 * i / max(1, len(hidden) - 1))
    for i, n in enumerate(outputs):
        pos[n] = (2.0, 0.7 - 0.4 * i)
    pos["bias_out"] = (1.0, -0.05)

    fig, ax = plt.subplots(figsize=(9, 7))

    def edge(a, b, w, curve=0.0):
        if abs(w) < threshold:
            return
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-", color="tab:red" if w > 0 else "tab:blue",
                                    lw=0.4 + 0.9 * abs(w), alpha=0.6,
                                    connectionstyle=f"arc3,rad={curve}"))

    for i, a in enumerate(inputs):
        for j, b in enumerate(hidden):
            edge(a, b, network.w_in[i, j])
    for i, a in enumerate(hidden):
        for j, b in enumerate(hidden):
            if i != j:
                edge(a, b, network.w_rec[i, j], curve=0.5)
    for i, a in enumerate(hidden + ["bias_out"]):
        for j, b in enumerate(outputs):
            edge(a, b, network.w_out[i, j])
    for j, name in enumerate(hidden):
        w = network.w_rec[j, j]
        x, y = pos[name]
        ax.text(x + 0.06, y + 0.035, f"self {w:+.1f}", fontsize=7, zorder=6,
                color="tab:red" if w > 0 else "tab:blue",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    # Nodes are drawn above the edges (zorder) so that their labels stay readable.
    for name, (x, y) in pos.items():
        if name == "bias_out":
            ax.plot(x, y, "s", color="lightgrey", ms=9, mec="k", zorder=4)
            ax.text(x, y - 0.05, "bias", ha="center", fontsize=8, zorder=5)
            continue
        ax.plot(x, y, "o", color="white", ms=20, mec="k", zorder=4)
        ax.text(x, y, name if len(name) < 5 else "", ha="center", va="center", fontsize=7, zorder=5)
        if len(name) >= 5:
            ax.text(x + 0.08, y, name, va="center", fontsize=9, zorder=5)
    ax.set_xlim(-0.2, 2.6)
    ax.set_ylim(-0.15, 1.1)
    ax.axis("off")
    ax.set_title(f"Evolved Elman network (edges with |w| >= {threshold}; red +, blue -)")
    save(fig, out_dir, "er_network.png")


# --------------------------------------------------------------------------- evaluation summary
def plot_evaluation(out_dir):
    summaries = sorted(ER_RESULTS.glob("er*_eval_summary_*.csv"))
    if not summaries:
        print("skip evaluation plot: no evaluation summaries")
        return
    labels, success, wrong, timeout = [], [], [], []
    for path in summaries:
        rows = read_csv(path)
        name = path.stem.replace("_eval_summary_", " ")
        for maze in ("maze_A", "maze_B"):
            maze_rows = [r for r in rows if r["maze"] == maze]
            if not maze_rows:
                continue
            n = len(maze_rows)
            labels.append(f"{name}\n{maze} (n={n})")
            success.append(sum(r["outcome"] == "success" for r in maze_rows) / n)
            wrong.append(sum(r["outcome"] == "wrong_turn" for r in maze_rows) / n)
            timeout.append(sum(r["outcome"] == "timeout" for r in maze_rows) / n)
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2, 4))
    x = np.arange(len(labels))
    ax.bar(x, success, color="tab:green", label="success")
    ax.bar(x, wrong, bottom=success, color="tab:orange", label="wrong turn")
    ax.bar(x, timeout, bottom=np.add(success, wrong), color="grey", label="timeout")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("fraction of trials")
    ax.set_title("ER evaluation outcomes")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    save(fig, out_dir, "er_evaluation_outcomes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ER_RESULTS / "figures"), help="output folder")
    out_dir = Path(parser.parse_args().out)
    plot_evolution(out_dir)
    plot_network(out_dir)
    for noise in ("clean", "noisy"):
        plot_trajectories(out_dir, noise=noise)
        plot_trajectories(out_dir, prefix="er_lesion", title="Memory-lesioned network", noise=noise)
    plot_memory_traces(out_dir)
    plot_evaluation(out_dir)


if __name__ == "__main__":
    main()
