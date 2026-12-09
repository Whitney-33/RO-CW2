"""Draw the BBR subsumption-architecture diagram for the poster (figure script only).

Usage (from the repository root):  python tools/draw_bbr_architecture.py
Writes results/bbr/figures/bbr_architecture.png (300 dpi) and .pdf (vector).
Uses matplotlib, which is only needed for figures, not by the controllers.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "results", "bbr", "figures")

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C_L0, C_L1, C_L2 = "#257de0", "#f47230", "#00b894"   # fixed categorical order
SENSE = "#eef1f4"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def box(ax, x, y, w, h, title, sub, color, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=2.2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=13,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=9.5, color=MUTED)


def arrow(ax, p0, p1, color=INK, style="-|>", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def suppressor(ax, x, y, color):
    ax.add_patch(Circle((x, y), 0.17, fc="white", ec=color, lw=2.2, zorder=5))
    ax.text(x, y, "S", ha="center", va="center", fontsize=11, fontweight="bold", color=INK, zorder=6)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # sensors
    box(ax, 0.1, 3.45, 2.3, 1.0, "IR proximity", "ps0 - ps7", MUTED, SENSE)
    box(ax, 0.1, 1.05, 2.3, 1.0, "Ground sensors", "gs0 - gs2", MUTED, SENSE)

    # layers (higher = higher priority)
    lx, lw, lh = 3.3, 4.1, 0.95
    rows = {2: 4.25, 1: 2.65, 0: 1.05}
    box(ax, lx, rows[2], lw, lh, "Layer 2  AVOID", "front wall close -> rotate away (reflex)", C_L2)
    box(ax, lx, rows[1], lw, lh, "Layer 1  FOLLOW RIGHT WALL",
        "released by black floor, then persists", C_L1)
    box(ax, lx, rows[0], lw, lh, "Layer 0  FOLLOW LEFT WALL", "default competence", C_L0)

    # motors
    box(ax, 10.15, 1.05, 1.6, 1.0, "Wheels", "v_left, v_right", MUTED, SENSE)

    # sensor -> layer wires
    for row in rows:
        arrow(ax, (2.4, 3.95), (lx, rows[row] + lh / 2), color=GRID, lw=1.3)
    arrow(ax, (2.4, 1.55), (lx, rows[1] + 0.25), color=C_L1, lw=2.0)
    ax.text(2.45, 2.3, "release", color=INK, fontsize=9.5, rotation=36)

    # output bus with suppressors: L0 -> S1 -> S2 -> wheels
    bus_y = rows[0] + lh / 2
    s1x, s2x = 8.1, 9.2
    arrow(ax, (lx + lw, bus_y), (s1x - 0.17, bus_y), style="-", lw=2.0, color=C_L0)
    arrow(ax, (s1x + 0.17, bus_y), (s2x - 0.17, bus_y), style="-", lw=2.0)
    arrow(ax, (s2x + 0.17, bus_y), (10.15, bus_y), lw=2.0)
    suppressor(ax, s1x, bus_y, C_L1)
    suppressor(ax, s2x, bus_y, C_L2)
    arrow(ax, (lx + lw, rows[1] + lh / 2), (s1x, rows[1] + lh / 2), style="-", lw=2.0, color=C_L1)
    arrow(ax, (s1x, rows[1] + lh / 2), (s1x, bus_y + 0.17), lw=2.0, color=C_L1)
    arrow(ax, (lx + lw, rows[2] + lh / 2), (s2x, rows[2] + lh / 2), style="-", lw=2.0, color=C_L2)
    arrow(ax, (s2x, rows[2] + lh / 2), (s2x, bus_y + 0.17), lw=2.0, color=C_L2)

    # persistence loop on layer 1
    arrow(ax, (lx + lw - 0.25, rows[1] + lh + 0.03), (lx + lw - 1.25, rows[1] + lh + 0.03),
          color=C_L1, lw=1.8, rad=0.9)
    ax.text(lx + lw - 0.05, rows[1] + lh + 0.3, "persists", ha="left", fontsize=9.5, color=INK)

    ax.text(6.0, 0.35, "S = suppression node: when the higher layer is active, its command "
            "replaces the one coming from below.", ha="center", fontsize=10, color=MUTED)
    ax.text(10.75, 4.0, "priority", ha="center", fontsize=10, color=MUTED, rotation=90)
    arrow(ax, (10.95, 3.0), (10.95, 5.0), color=MUTED, lw=1.4)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"bbr_architecture.{ext}"), dpi=300, bbox_inches="tight")
    print("Saved", os.path.relpath(os.path.join(OUT_DIR, "bbr_architecture.png"), ROOT))


if __name__ == "__main__":
    main()
