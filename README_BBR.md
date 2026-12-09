# Task 1: Behaviour-Based Robotics (BBR), Member 1

A subsumption-architecture controller for the e-puck in the Lab 4 memory T-maze.
Maze A (no marker): the correct arm is on the left. Maze B (black floor marker): the correct arm is on the right.
The controller has **no memory variable**: the cue releases a behaviour, the behaviour persists,
and the turn at the junction comes from that behaviour meeting the maze geometry.

| File | Role |
|---|---|
| `controllers/bbr_controller/bbr_behaviours.py` | The behaviours and the subsumption arbiter. Plain Python, no Webots dependency. |
| `controllers/bbr_controller/bbr_controller.py` | Webots plumbing: devices, trial reset, `apply_sensor_noise`, `clamp_wheel_speeds`, `EvalLogger`, summary CSV. |
| `worlds/bbr_maze_A.wbt`, `worlds/bbr_maze_B.wbt` | One demonstration trial in maze A or maze B. |
| `worlds/bbr_eval.wbt` | Evaluation: 10 trials in A, then 10 in B (`controllerArgs [ "eval" "10" ]`). |
| `worlds/T_Maze_A.wbt`, `worlds/T_Maze_B.wbt` | Standard environment split (the base world; B only raises `DEF Mark` to `y = -0.0249`). |
| `tests/test_bbr_behaviours.py` | Unit tests for the layers: `python -m unittest discover -s tests`. |
| `tools/draw_bbr_architecture.py` | Architecture figure → `results/bbr/figures/bbr_architecture.png` (matplotlib; figures only). |
| `tools/plot_bbr_results.py` | Trajectory and layer-timeline figures from the Webots traces (matplotlib; figures only). |

The controllers use the Python standard library, NumPy and the Webots `controller` module only.

## Architecture

| Layer | Behaviour | Active when | Output |
|---|---|---|---|
| 2 (highest) | AVOID | `max(ps0, ps7) > 300` (wall about 1.5 cm ahead) | rotate in place away from the side with more front activity |
| 1 | FOLLOW RIGHT WALL | released when ≥ 2 ground sensors read < 550 (black marker); then stays engaged for the rest of the trial | right-wall following |
| 0 | FOLLOW LEFT WALL | default | left-wall following |

A higher layer that is active **suppresses** the motor command of every layer below it.
Wall following (`follow_wall`) has two terms:
- a distance term on the side sensor holds the side reading at `WALL_TARGET = 380`;
- an angle term on the diagonal sensor damps zig-zagging. The diagonal reading also drops when the followed wall ends ahead, which starts the turn round the corner.

If the side and diagonal sensors both lose the wall, the robot arcs towards that side (`CORNER_STEER`).

**How the cue is carried to the junction.** In maze B the marker releases layer 1, and layer 1 keeps control after the floor is white again (behaviour persistence).
Layer 1 moves the robot towards the right wall and keeps following it. Where the stem meets the T, that wall ends.
The right-wall follower then rounds the corner to the right, while in maze A the left-wall follower rounds the left corner.
No variable records the marker, and no rule asks which way to turn: there is no junction detector.

## Running (Webots R2023b)

Webots' Python command (Tools > Preferences > Python command) must point to a Python 3 (3.7–3.11) with numpy installed; the `python` on the system PATH may not be Python 3.

1. Open `worlds/bbr_maze_A.wbt` and press Run. The console prints which layer is in control and the outcome. Repeat with `worlds/bbr_maze_B.wbt`.
2. Evaluation: open `worlds/bbr_eval.wbt` and run it. To change the number of trials, edit the e-puck's `controllerArgs`, e.g. `[ "eval" "20" ]`.
3. Noise test (Task 4): set `PERTURBATION_ENABLED = True` in `config.py` (Member 4), then run `bbr_eval.wbt` again. Output files carry the tag `noisy`.
4. Figures: `python tools/plot_bbr_results.py` (or `... noisy`).

The e-puck node has `supervisor TRUE` so the controller can reset the start pose, set the marker, and read the true position.
It uses the position only for the logs and the reward-zone stop condition, the same protocol as the ER supervisor and the NR controller.
The behaviours receive only gs0–gs2 and ps0–ps7. No GPS node is used.

Every trial uses the same protocol as ER:
- Lab 4 start pose `0.007 0 0.35` / `-0.5 0.5 0.5 2.09`;
- marker at `y = -0.1` (A) or `y = -0.0249` (B);
- 10 settle steps;
- stop on `x ≤ -0.30` or `x ≥ 0.30`, or after `MAX_STEPS`;
- noise seed `RANDOM_SEED + 1000·maze_index + trial`.

Per-trial metrics come from `controllers/supervisorGA - ER/er_fitness.py`, so BBR and ER are scored identically.

## Outputs

| Path | Content |
|---|---|
| `results/bbr_maze_<A\|B>_<clean\|noisy>_trial<k>.csv` | Standard 17-column log from `eval_logger.py`. |
| `results/bbr/traces/bbr_maze_<A\|B>_<tag>_trial<k>.csv` | The same per-step data plus the layer in control and `follow_right_engaged`. |
| `results/bbr/bbr_eval_summary_<tag>.csv` | One row per trial: outcome, steps, contacts, path length, wheel effort, compute time per step. |

## Tuning

All parameters are constants at the top of `bbr_behaviours.py`. Their initial values come from raw sensor values logged in this world (`results/nr_navigation_*_baseline.csv`):
- white floor ≈ 845, marker ≈ 300;
- side sensors ≈ 220–330 when the robot is centred in the stem;
- contact ≈ 1800.

If the robot touches the stem walls, lower `WALL_TARGET` or raise `KD_DIAG`.
If it clips the corner at the junction, lower `BASE_SPEED`.

AI assistance: the code was drafted with a generative AI coding assistant, then reviewed, tested and run in Webots by Member 1 (see the group AI log).
