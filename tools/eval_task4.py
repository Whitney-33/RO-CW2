"""Task 4 comparative evaluation and publication-style plotting for BBR, ER, and NR.

Reads standard 17-column CSV logs produced by eval_logger.py in results/:
    results/<controller>_<maze>_<clean|noisy>_trial<k>.csv

Outputs (written to results/task4/):
    task4_per_trial_metrics.csv          Per-trial metrics across all runs
    task4_summary_table.csv              Aggregated summary table (by maze and overall)
    task4_summary_table.md               Markdown table for poster and report
    figures/task4_trajectories_clean.png 2x3 trajectory comparison (clean)
    figures/task4_trajectories_noisy.png 2x3 trajectory comparison (noisy)
    figures/task4_robustness_success.png Clean vs noisy success rate comparison
    figures/task4_efficiency_safety.png  Completion time, wall contact, and wheel effort

Usage (from repository root):
    python tools/eval_task4.py
"""

import csv
import glob
import math
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
from matplotlib.patches import Rectangle  

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  

CONTROLLERS = ("bbr", "er", "nr")
CTRL_LABELS = {"bbr": "BBR", "er": "ER", "nr": "NR"}
MAZES = ("maze_A", "maze_B")
NOISES = ("clean", "noisy")

OUT_DIR = os.path.join(config.RESULTS_DIR, "task4")
FIG_DIR = os.path.join(OUT_DIR, "figures")

COLOR_CLEAN = "#6699CC"    
EDGE_CLEAN = "#4B79A8"
COLOR_NOISY = "#EE8866"       
EDGE_NOISY = "#C96A4B"
COLOR_ERR = "#334155"
COLOR_GRID = "#E2E8F0"
COLOR_SPINE = "#334155"
COLOR_TEXT = "#1E293B"

# Trajectory figure palette
CTRL_COLORS = {
    "bbr": "#2E6B9E",         
    "er": "#C86D3B",         
    "nr": "#2D7D6E",          
}
COLOR_FAIL = "#B83B3B"        
COLOR_WALL = "#B9B2AE"        
COLOR_MARKER = "#2B2D42"      
COLOR_REWARD = "#EDE0A6"      

# Wall geometry 
WALLS = [
    (-0.4528, 0.4472, -0.4474, -0.4174),
    (-0.4528, 0.4472, -0.2724, -0.2124),
    (-0.4478, -0.4178, -0.4524, 0.4476),
    (0.4222, 0.4522, -0.4524, 0.4476),
    (0.062, 0.112, -0.069, 0.431),
    (-0.095, -0.045, -0.077, 0.423),
    (-0.4528, 0.4472, 0.4226, 0.4526),
    (-0.444, -0.044, -0.1074, -0.0574),
    (0.061, 0.461, -0.1074, -0.0574),
]
MARKER_RECT = (-0.045, 0.065, 0.153, 0.233)
REWARD_LEFT_RECT = (-0.418, config.REWARD_A_X_MAX, -0.212, -0.107)
REWARD_RIGHT_RECT = (config.REWARD_B_X_MIN, 0.422, -0.212, -0.107)

FILE_PATTERN = re.compile(
    r"^(bbr|er|nr)_(maze_A|maze_B)_(clean|noisy)_trial(\d+)\.csv$"
)


def apply_academic_style():
    """Configure clean serif typography and print-ready matplotlib styling."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": COLOR_SPINE,
        "axes.linewidth": 0.9,
        "axes.labelcolor": COLOR_TEXT,
        "text.color": COLOR_TEXT,
        "xtick.color": COLOR_TEXT,
        "ytick.color": COLOR_TEXT,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def load_trial_csv(filepath):
    """Read a 17-column eval_logger CSV into numeric lists."""
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None
    return {
        "step": [int(float(r["step"])) for r in rows],
        "x": [float(r["x"]) for r in rows],
        "z": [float(r["y"]) for r in rows],  # eval_logger stores Supervisor z in column 'y'
        "v_l": [float(r["v_l"]) for r in rows],
        "v_r": [float(r["v_r"]) for r in rows],
        "collision": [int(float(r["collision"])) for r in rows],
    }


def compute_trial_metrics(ctrl, maze, noise, trial_id, data):
    """Compute standardized Task 4 metrics from one trial's telemetry."""
    xs, zs = data["x"], data["z"]
    vls, vrs = data["v_l"], data["v_r"]
    cols = data["collision"]

    steps = len(xs)
    dt = config.TIME_STEP / 1000.0
    time_s = steps * dt

    # Determine outcome from the first step entering either reward zone
    zone = None
    for x in xs:
        if x <= config.REWARD_A_X_MAX:
            zone = "left"
            break
        if x >= config.REWARD_B_X_MIN:
            zone = "right"
            break

    correct_side = "left" if maze == "maze_A" else "right"
    if zone is None:
        outcome = "timeout"
    elif zone == correct_side:
        outcome = "success"
    else:
        outcome = "wrong_turn"

    # Wall contact metrics
    collision_steps = sum(cols)
    collision_events = 0
    prev = 0
    for c in cols:
        if c == 1 and prev == 0:
            collision_events += 1
        prev = c
    collision_fraction = collision_steps / max(1, steps)

    # Path length (m) and cumulative wheel effort (rad)
    path_length = sum(
        math.hypot(xs[i] - xs[i - 1], zs[i] - zs[i - 1]) for i in range(1, steps)
    )
    wheel_effort = sum((abs(vl) + abs(vr)) * dt for vl, vr in zip(vls, vrs))

    return {
        "controller": ctrl,
        "maze": maze,
        "noise": noise,
        "trial": trial_id,
        "outcome": outcome,
        "success": int(outcome == "success"),
        "wrong_turn": int(outcome == "wrong_turn"),
        "timeout": int(outcome == "timeout"),
        "steps": steps,
        "time_s": round(time_s, 3),
        "collision_steps": collision_steps,
        "collision_events": collision_events,
        "collision_fraction": round(collision_fraction, 4),
        "path_length_m": round(path_length, 4),
        "wheel_effort_rad": round(wheel_effort, 3),
        "final_x": round(xs[-1], 4),
        "final_z": round(zs[-1], 4),
    }


def discover_trials():
    """Scan results/ for standard 17-column trial CSVs."""
    records = []
    trajectories = {}

    for path in sorted(glob.glob(os.path.join(config.RESULTS_DIR, "*.csv"))):
        name = os.path.basename(path)
        match = FILE_PATTERN.match(name)
        if not match:
            continue
        ctrl, maze, noise, trial_str = match.groups()
        trial_id = int(trial_str)
        data = load_trial_csv(path)
        if data is None:
            continue
        metrics = compute_trial_metrics(ctrl, maze, noise, trial_id, data)
        records.append(metrics)
        trajectories.setdefault((ctrl, maze, noise), []).append(
            (trial_id, data["x"], data["z"], metrics["outcome"])
        )

    records.sort(
        key=lambda r: (CONTROLLERS.index(r["controller"]), r["noise"], r["maze"], r["trial"])
    )
    return records, trajectories


def aggregate_group(rows, ctrl, noise, maze_label):
    """Aggregate summary statistics for a group of trials."""
    n = len(rows)
    succ_rows = [r for r in rows if r["success"] == 1]

    def mean_std(vals):
        if not vals:
            return float("nan"), float("nan")
        arr = np.array(vals, dtype=float)
        return float(np.mean(arr)), float(np.std(arr))

    t_mean, t_std = mean_std([r["time_s"] for r in succ_rows])
    all_t_mean, all_t_std = mean_std([r["time_s"] for r in rows])
    col_frac_mean, col_frac_std = mean_std([r["collision_fraction"] * 100.0 for r in rows])
    col_evt_mean, _ = mean_std([r["collision_events"] for r in rows])
    path_mean, path_std = mean_std([r["path_length_m"] for r in rows])
    eff_mean, eff_std = mean_std([r["wheel_effort_rad"] for r in rows])

    return {
        "controller": CTRL_LABELS[ctrl],
        "noise": noise,
        "maze": maze_label,
        "trials": n,
        "success_rate_pct": round(100.0 * sum(r["success"] for r in rows) / n, 1),
        "wrong_turn_rate_pct": round(100.0 * sum(r["wrong_turn"] for r in rows) / n, 1),
        "timeout_rate_pct": round(100.0 * sum(r["timeout"] for r in rows) / n, 1),
        "success_time_mean_s": round(t_mean, 2) if not math.isnan(t_mean) else "",
        "success_time_std_s": round(t_std, 2) if not math.isnan(t_std) else "",
        "all_time_mean_s": round(all_t_mean, 2),
        "all_time_std_s": round(all_t_std, 2),
        "collision_pct_mean": round(col_frac_mean, 1),
        "collision_pct_std": round(col_frac_std, 1),
        "collision_events_mean": round(col_evt_mean, 2),
        "path_length_mean_m": round(path_mean, 3),
        "path_length_std_m": round(path_std, 3),
        "wheel_effort_mean_rad": round(eff_mean, 1),
        "wheel_effort_std_rad": round(eff_std, 1),
    }


def build_summary_rows(records):
    """Build per-maze and combined summary rows."""
    summary = []
    for noise in NOISES:
        for ctrl in CONTROLLERS:
            for maze in MAZES:
                subset = [
                    r for r in records
                    if r["controller"] == ctrl and r["noise"] == noise and r["maze"] == maze
                ]
                if subset:
                    summary.append(aggregate_group(subset, ctrl, noise, maze))
            combined = [
                r for r in records
                if r["controller"] == ctrl and r["noise"] == noise
            ]
            if combined:
                summary.append(aggregate_group(combined, ctrl, noise, "overall"))
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path, summary_rows):
    """Write a clean Markdown table ready for reports and posters."""
    lines = [
        "# Task 4 Comparative Evaluation Summary",
        "",
        "| Controller | Condition | Maze | N | Success (%) | Wrong Turn (%) | Timeout (%) | Time (s, succ.) | Wall Contact (%) | Contacts | Path (m) | Wheel Effort (rad) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        t_str = f"{r['success_time_mean_s']} ± {r['success_time_std_s']}" if r["success_time_mean_s"] != "" else "-"
        c_str = f"{r['collision_pct_mean']} ± {r['collision_pct_std']}"
        p_str = f"{r['path_length_mean_m']} ± {r['path_length_std_m']}"
        e_str = f"{r['wheel_effort_mean_rad']} ± {r['wheel_effort_std_rad']}"
        lines.append(
            f"| {r['controller']} | {r['noise']} | {r['maze']} | {r['trials']} "
            f"| {r['success_rate_pct']} | {r['wrong_turn_rate_pct']} | {r['timeout_rate_pct']} "
            f"| {t_str} | {c_str} | {r['collision_events_mean']} | {p_str} | {e_str} |"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def draw_maze(ax, maze):
    """Draw Lab 4 T-maze walls, black marker (Maze B), and reward zone."""
    for xmin, xmax, zmin, zmax in WALLS:
        ax.add_patch(Rectangle((xmin, zmin), xmax - xmin, zmax - zmin, color=COLOR_WALL, lw=0))

    if maze == "maze_B":
        xmin, xmax, zmin, zmax = MARKER_RECT
        ax.add_patch(Rectangle((xmin, zmin), xmax - xmin, zmax - zmin, color=COLOR_MARKER, lw=0))

    rx0, rx1, rz0, rz1 = REWARD_LEFT_RECT if maze == "maze_A" else REWARD_RIGHT_RECT
    ax.add_patch(Rectangle((rx0, rz0), rx1 - rx0, rz1 - rz0, color=COLOR_REWARD, alpha=0.85, lw=0))

    ax.axvline(config.REWARD_A_X_MAX, color="#64748B", lw=0.8, ls=":")
    ax.axvline(config.REWARD_B_X_MIN, color="#64748B", lw=0.8, ls=":")
    ax.set_xlim(-0.46, 0.46)
    ax.set_ylim(0.46, -0.46)  # invert z so robot drives upward
    ax.set_aspect("equal")


def plot_trajectories(trajectories, noise):
    """Plot 2x3 trajectory grid (Maze A/B x BBR/ER/NR) for a given noise condition."""
    has_any = any((c, m, noise) in trajectories for c in CONTROLLERS for m in MAZES)
    if not has_any:
        return

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.0), sharex=True, sharey=True)
    for row_idx, maze in enumerate(MAZES):
        maze_title = "T-Maze A (No Marker → Left)" if maze == "maze_A" else "T-Maze B (Marker → Right)"
        for col_idx, ctrl in enumerate(CONTROLLERS):
            ax = axes[row_idx, col_idx]
            draw_maze(ax, maze)
            runs = trajectories.get((ctrl, maze, noise), [])
            if not runs:
                ax.text(0, 0, "No data", ha="center", va="center", color="#64748B", fontsize=10)
            else:
                succ = sum(1 for _, _, _, o in runs if o == "success")
                for _, xs, zs, outcome in runs:
                    color = CTRL_COLORS[ctrl] if outcome == "success" else COLOR_FAIL
                    alpha = 0.80 if outcome == "success" else 0.65
                    ls = "-" if outcome == "success" else "--"
                    ax.plot(xs, zs, color=color, lw=1.35, alpha=alpha, ls=ls, zorder=3)
                    ax.scatter(xs[-1], zs[-1], color=color, s=16, edgecolor="white", lw=0.4, zorder=4)
                ax.set_title(
                    f"{CTRL_LABELS[ctrl]} ({succ}/{len(runs)} success)",
                    fontsize=11,
                    fontweight="bold",
                    pad=6,
                )
            if col_idx == 0:
                ax.set_ylabel(f"{maze_title}\nz (m)", fontsize=10)
            if row_idx == 1:
                ax.set_xlabel("x (m)", fontsize=10)

    fig.suptitle(
        f"Task 4 Trajectory Comparison ({noise.capitalize()} Condition)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = os.path.join(FIG_DIR, f"task4_trajectories_{noise}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", os.path.relpath(out_path, ROOT_DIR))


def plot_robustness_success(records):
    """Plot Clean vs Noisy success rate per controller for Maze A and Maze B."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    x = np.arange(len(CONTROLLERS))
    width = 0.34

    for ax, maze, title in (
        (axes[0], "maze_A", "T-Maze A (No Marker → Left)"),
        (axes[1], "maze_B", "T-Maze B (Marker → Right)"),
    ):
        clean_vals, noisy_vals = [], []
        for ctrl in CONTROLLERS:
            c_rows = [r for r in records if r["controller"] == ctrl and r["maze"] == maze and r["noise"] == "clean"]
            n_rows = [r for r in records if r["controller"] == ctrl and r["maze"] == maze and r["noise"] == "noisy"]
            clean_vals.append(100.0 * sum(r["success"] for r in c_rows) / len(c_rows) if c_rows else np.nan)
            noisy_vals.append(100.0 * sum(r["success"] for r in n_rows) / len(n_rows) if n_rows else np.nan)

        bars1 = ax.bar(
            x - width / 2, clean_vals, width, label="Clean",
            color=COLOR_CLEAN, edgecolor=EDGE_CLEAN, lw=0.7, zorder=3,
        )
        bars2 = ax.bar(
            x + width / 2, noisy_vals, width, label="Noisy",
            color=COLOR_NOISY, edgecolor=EDGE_NOISY, lw=0.7, zorder=3,
        )

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                if not np.isnan(h):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 2.2,
                        f"{h:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=9.5,
                        fontweight="medium",
                    )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([CTRL_LABELS[c] for c in CONTROLLERS], fontsize=10.5)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", linestyle="--", color=COLOR_GRID, lw=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Success Rate (%)", fontsize=10.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=2, frameon=False, fontsize=10, handlelength=1.8, columnspacing=2.0,
    )
    fig.suptitle(
        "Task 4 Robustness: Clean vs. Noisy Success Rate",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    out_path = os.path.join(FIG_DIR, "task4_robustness_success.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", os.path.relpath(out_path, ROOT_DIR))


def plot_efficiency_safety(records):
    """Plot 3-panel comparison: Completion Time, Wall Contact %, and Wheel Effort."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
    x = np.arange(len(CONTROLLERS))
    width = 0.34

    specs = [
        ("time_s", "Completion Time (s)", "Speed (Successful Trials)", True),
        ("collision_fraction", "Wall-Contact Steps (%)", "Safety (All Trials)", False),
        ("wheel_effort_rad", "Wheel Effort (rad)", "Control Effort (All Trials)", False),
    ]

    for ax, (key, ylabel, title, succ_only) in zip(axes, specs):
        ymax = 0.0
        for offset, noise, color, edge in (
            (-width / 2, "clean", COLOR_CLEAN, EDGE_CLEAN),
            (width / 2, "noisy", COLOR_NOISY, EDGE_NOISY),
        ):
            means, stds = [], []
            for ctrl in CONTROLLERS:
                rows = [r for r in records if r["controller"] == ctrl and r["noise"] == noise]
                if succ_only:
                    rows = [r for r in rows if r["success"] == 1]
                if not rows:
                    means.append(np.nan)
                    stds.append(0.0)
                else:
                    vals = [r[key] * 100.0 if key == "collision_fraction" else r[key] for r in rows]
                    means.append(float(np.mean(vals)))
                    stds.append(float(np.std(vals)))

            means_arr = np.array(means, dtype=float)
            stds_arr = np.array(stds, dtype=float)
            # Clamp lower error bars at 0 for non-negative physical metrics
            lower_err = np.where(np.isnan(means_arr), 0.0, np.minimum(means_arr, stds_arr))
            upper_err = np.where(np.isnan(means_arr), 0.0, stds_arr)
            yerr = np.vstack([lower_err, upper_err])

            bars = ax.bar(
                x + offset,
                means_arr,
                width,
                yerr=yerr,
                capsize=3.2,
                error_kw={"ecolor": COLOR_ERR, "elinewidth": 1.0, "capthick": 0.9, "zorder": 4},
                label=noise.capitalize(),
                color=color,
                edgecolor=edge,
                lw=0.7,
                zorder=3,
            )

            valid_tops = [m + s for m, s in zip(means, stds) if not np.isnan(m)]
            if valid_tops:
                ymax = max(ymax, max(valid_tops))

            # Store positions to annotate once ymax is finalized
            ax._pending_labels = getattr(ax, "_pending_labels", [])
            for bar, m, s in zip(bars, means, stds):
                if not np.isnan(m):
                    ax._pending_labels.append((bar.get_x() + bar.get_width() / 2, m + s, f"{m:.1f}"))

        ylim_top = max(ymax * 1.18, 10.0)
        ax.set_ylim(0, ylim_top)
        pad = ylim_top * 0.022
        for lx, ly, txt in getattr(ax, "_pending_labels", []):
            ax.text(lx, ly + pad, txt, ha="center", va="bottom", fontsize=8.8)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([CTRL_LABELS[c] for c in CONTROLLERS], fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(axis="y", linestyle="--", color=COLOR_GRID, lw=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=2, frameon=False, fontsize=10, handlelength=1.8, columnspacing=2.0,
    )
    fig.suptitle(
        "Task 4 Efficiency and Safety Comparison (Mean ± SD)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    out_path = os.path.join(FIG_DIR, "task4_efficiency_safety.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", os.path.relpath(out_path, ROOT_DIR))


def main():
    apply_academic_style()
    os.makedirs(FIG_DIR, exist_ok=True)
    records, trajectories = discover_trials()
    if not records:
        raise SystemExit(f"No matching trial CSV files found in {config.RESULTS_DIR}.")

    # Report dataset coverage
    print(f"Found {len(records)} trial logs in {os.path.relpath(config.RESULTS_DIR, ROOT_DIR)}:")
    for ctrl in CONTROLLERS:
        for noise in NOISES:
            n_a = sum(1 for r in records if r["controller"] == ctrl and r["noise"] == noise and r["maze"] == "maze_A")
            n_b = sum(1 for r in records if r["controller"] == ctrl and r["noise"] == noise and r["maze"] == "maze_B")
            status = "OK" if (n_a > 0 and n_b > 0) else "MISSING"
            print(f"  {CTRL_LABELS[ctrl]:3s} | {noise:5s} | maze_A={n_a:2d}, maze_B={n_b:2d} [{status}]")

    summary_rows = build_summary_rows(records)
    write_csv(os.path.join(OUT_DIR, "task4_per_trial_metrics.csv"), records)
    write_csv(os.path.join(OUT_DIR, "task4_summary_table.csv"), summary_rows)
    write_markdown_table(os.path.join(OUT_DIR, "task4_summary_table.md"), summary_rows)

    plot_trajectories(trajectories, "clean")
    plot_trajectories(trajectories, "noisy")
    plot_robustness_success(records)
    plot_efficiency_safety(records)

    print(f"\nTask 4 outputs saved to: {os.path.relpath(OUT_DIR, ROOT_DIR)}")


if __name__ == "__main__":
    main()
