"""Figures for Task 1 (BBR) from the Webots traces (figure script only, uses matplotlib).

Usage (from the repository root, after running worlds/bbr_eval.wbt or bbr_maze_A/B.wbt):
    python tools/plot_bbr_results.py            # clean traces
    python tools/plot_bbr_results.py noisy      # noisy traces

Reads   results/bbr/traces/bbr_maze_<A|B>_<tag>_trial*.csv
Writes  results/bbr/figures/bbr_trajectories_<tag>.png        all trials, both mazes
        results/bbr/figures/bbr_layer_timeline_<tag>.png      one maze-B trial: sensors -> layer -> wheels
"""
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRACE_DIR = os.path.join(ROOT, "results", "bbr", "traces")
OUT_DIR = os.path.join(ROOT, "results", "bbr", "figures")
sys.path.insert(0, ROOT)
import config  # noqa: E402

C_A, C_B, C_L2 = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
WALL, MARK = "#c9a9a6", "#3b3b3b"

# wall rectangles (xmin, xmax, zmin, zmax) from worlds/e-puck_Robotics_TMaze_Webots2023.wbt
WALLS = [(-0.4528, 0.4472, -0.4474, -0.4174), (-0.4528, 0.4472, -0.2724, -0.2124),
         (-0.4478, -0.4178, -0.4524, 0.4476), (0.4222, 0.4522, -0.4524, 0.4476),
         (0.062, 0.112, -0.069, 0.431), (-0.095, -0.045, -0.077, 0.423),
         (-0.4528, 0.4472, 0.4226, 0.4526), (-0.444, -0.044, -0.1074, -0.0574),
         (0.061, 0.461, -0.1074, -0.0574)]
MARKER = (-0.045, 0.065, 0.153, 0.233)


def read_trace(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    cols = {k: [r[k] for r in rows] for k in rows[0]} if rows else {}
    for k, v in cols.items():
        if k != "layer":
            cols[k] = [float(x) for x in v]
    return cols


def draw_maze(ax, with_marker):
    for xmin, xmax, zmin, zmax in WALLS:
        ax.add_patch(plt.Rectangle((xmin, zmin), xmax - xmin, zmax - zmin, color=WALL, lw=0))
    if with_marker:
        xmin, xmax, zmin, zmax = MARKER
        ax.add_patch(plt.Rectangle((xmin, zmin), xmax - xmin, zmax - zmin, color=MARK, lw=0))
    for x in (config.REWARD_A_X_MAX, config.REWARD_B_X_MIN):
        ax.axvline(x, color=MUTED, lw=1, ls=":")
    ax.set_xlim(-0.46, 0.46)
    ax.set_ylim(0.46, -0.46)          # robot drives "up" the page towards -z
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_trajectories(tag):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, maze, color, title in ((axes[0], "maze_A", C_A, "T-maze A (no marker) - correct: left"),
                                   (axes[1], "maze_B", C_B, "T-maze B (marker) - correct: right")):
        draw_maze(ax, maze == "maze_B")
        files = sorted(glob.glob(os.path.join(TRACE_DIR, f"bbr_{maze}_{tag}_trial*.csv")))
        for path in files:
            t = read_trace(path)
            ax.plot(t["x"], t["z"], color=color, lw=1.5, alpha=0.8)
        ax.set_title(f"{title}\n{len(files)} trials ({tag})", fontsize=10, color=INK)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"bbr_trajectories_{tag}.png")
    fig.savefig(out, dpi=300)
    print("Saved", os.path.relpath(out, ROOT))


def plot_layer_timeline(tag):
    files = sorted(glob.glob(os.path.join(TRACE_DIR, f"bbr_maze_B_{tag}_trial*.csv")))
    if not files:
        print("No maze-B trace found for the layer timeline.")
        return
    t = read_trace(files[0])
    time_s = t["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.3, 0.8, 1.2]})

    axes[0].plot(time_s, t["gs1"], color=INK, lw=1.5)
    axes[0].axhline(config.BLACK_MARKER_THRESHOLD, color=MUTED, lw=1, ls="--")
    axes[0].set_ylabel("ground gs1")

    axes[1].plot(time_s, t["ps5"], color=C_A, lw=1.5, label="ps5 left side")
    axes[1].plot(time_s, t["ps2"], color=C_B, lw=1.5, label="ps2 right side")
    axes[1].set_ylabel("IR (raw)")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)

    axes[2].step(time_s, t["layer_code"], where="post", color=INK, lw=1.8)
    axes[2].set_yticks([0, 1, 2])
    axes[2].set_yticklabels(["L0 left", "L1 right", "L2 avoid"])
    axes[2].set_ylim(-0.4, 2.4)
    axes[2].set_ylabel("in control")

    axes[3].plot(time_s, t["v_l"], color=C_A, lw=1.5, label="v_left")
    axes[3].plot(time_s, t["v_r"], color=C_B, lw=1.5, label="v_right")
    axes[3].set_ylabel("wheel (rad/s)")
    axes[3].set_xlabel("time (s)")
    axes[3].legend(loc="lower left", frameon=False, fontsize=9)

    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    axes[0].set_title(f"BBR in T-maze B: sensing -> layer in control -> wheels "
                      f"({os.path.basename(files[0])})", fontsize=10, color=INK)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"bbr_layer_timeline_{tag}.png")
    fig.savefig(out, dpi=300)
    print("Saved", os.path.relpath(out, ROOT))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "clean"
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_trajectories(tag)
    plot_layer_timeline(tag)


if __name__ == "__main__":
    main()
