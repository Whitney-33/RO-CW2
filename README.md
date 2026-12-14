# Remembering a Cue in a Memory T-Maze

**F20/21RO Intelligent Robotics CW2 · Heriot-Watt University · Group 9**

## 1. Project Overview

An e-puck must turn **left in T-Maze A** (no marker) and **right in T-Maze B** (black floor marker). The marker is out of sensor range by the time the robot reaches the junction. We compare how three controllers retain the cue in Webots R2023b and how sensor noise affects their decisions.

| Member | Responsibility | Approach |
| --- | --- | --- |
| Sue Xiao | Task 1 · Behaviour-Based Robotics (BBR) | The marker activates right-wall following for the rest of the trial. |
| Zhixiang Cui | Task 2 · Evolutionary Robotics (ER) | A genetic algorithm evolves an Elman network whose recurrent state retains the cue. |
| Zhiheng Cai | Task 3 · Neurorobotics (NR) | Cue spikes build a decaying memory trace that biases the turn neurons. |
| Whitney Wang | Task 4 · Comparative evaluation | Shared protocol, robustness tests, performance metrics and figures. |

**Start here.** For a quick demonstration, open `worlds/bbr_maze_B.wbt` in Webots and press **Run**. To inspect the reported results without running Webots, open the [Task 4 summary](results/task4/task4_summary_table.md) and [figures](results/task4/figures/).

## 2. Environment & Dependencies

Use **Webots R2023b** and **Python 3**. The archived ER run used Python 3.11 and NumPy 1.26.4. Select the same Python interpreter in Webots and in your terminal.

```bash
python -m pip install numpy matplotlib
```

- The controllers use only the Python standard library, `numpy` and the Webots-supplied `controller` module. The permitted `scikit-learn` library is unused.
- Only offline scripts in `tools/` use `matplotlib` to generate figures.
- Extract the ZIP and run commands from the directory containing `config.py`. All local paths are project-relative, with no hard-coded machine paths. Webots may need internet access to fetch external PROTO files on first use.

## 3. Repository Structure

```text
.
├── config.py         Shared thresholds, timing, noise, seed and results directory
├── eval_logger.py    Sensor noise, wheel limits and per-step CSV logging
├── controllers/      BBR, ER robot and GA supervisor, NR and NR evaluation
├── worlds/           Webots demonstrations, evaluation worlds and ground texture
├── results/          Trial logs, controller summaries and Task 4 comparisons
├── tools/            Offline analysis and figure generation
└── tests/            BBR behaviour, ER network, fitness and GA selection tests
```

## 4. How to Run Each Controller

Open each world in Webots and press **Run**. A Task 4 batch evaluates one controller under one condition (Clean or Noisy). It runs **10 trials in Maze A, then 10 in Maze B** automatically. Wait for `Summary written to` in the console before switching worlds.

### Task 1 · BBR

- **Single trial** — Run `worlds/bbr_maze_A.wbt` or `worlds/bbr_maze_B.wbt`.
- **Task 4 batch (10 per maze)** — Run `worlds/bbr_eval.wbt`. Run demonstrations first, as each BBR demo writes to the corresponding trial 1 log.

### Task 2 · ER

Run `worlds/e-puck_Robotics_TMaze_Webots2023.wbt`. When the console menu appears, click the 3D view and press the desired key.

| Key | Action |
| --- | --- |
| **R** | Demonstrate the saved champion once in A and once in B. |
| **E** | Run one Task 4 batch with the saved champion (10 trials per maze). |
| **L** | Clear recurrent memory at every step for the separate lesion experiment in poster Figure 7. |
| **S** | Start a new evolution run. This replaces the saved champion and training records. |

**R** and **E** load [controllers/supervisorGA - ER/Best.npy](controllers/supervisorGA%20-%20ER/Best.npy) directly. Use a separate copy with noise disabled for retraining.

### Task 3 · NR

- **Single trial** — Run `worlds/nr_maze_A.wbt` or `worlds/nr_maze_B.wbt`.
- **Task 4 batch (10 per maze)** — Run `worlds/nr_eval.wbt`.
- **Open-loop replay** — Keep the baseline parameters and run this command outside Webots.

```bash
python controllers/nr_controller/replay_nr.py
```

The script reads `results/nr_navigation_B_baseline.csv` and writes `results/nr_navigation_B_baseline_replay.csv`. The archived run reproduced all 17 signals over 535 steps with a maximum absolute difference of zero.

## 5. Reproducing Task 4 Evaluation & Figures

### Trial counts and archived results

Each controller runs **10 trials per maze per condition**. The same 10 trial numbers are used in each maze and condition.

- **20 trials per batch** = 10 in Maze A + 10 in Maze B under one condition.
- **40 trials per controller** = 20 Clean + 20 Noisy (poster Table 7).
- **120 trials overall** = 3 controllers × 2 conditions × 2 mazes × 10 trials. This count excludes demonstrations, ER training, validation and lesion tests, and NR sensitivity and replay experiments.

The [archived trial records](results/task4/task4_per_trial_metrics.csv) give the following results. Poster Table 6 pools the two mazes in each row. Mean time includes successful trials only.

| Controller | Condition | Maze A successes | Maze B successes | Pooled successes | Mean time |
| --- | --- | ---: | ---: | ---: | ---: |
| BBR | Clean | 10/10 | 10/10 | 20/20 (100%) | 15.3 s |
| BBR | Noisy | 10/10 | 10/10 | 20/20 (100%) | 15.3 s |
| ER | Clean | 10/10 | 10/10 | 20/20 (100%) | 24.2 s |
| ER | Noisy | 3/10 | 10/10 | 13/20 (65%) | 29.2 s |
| NR | Clean | 10/10 | 10/10 | 20/20 (100%) | 17.3 s |
| NR | Noisy | 10/10 | 10/10 | 20/20 (100%) | 17.3 s |

All seven failures were ER timeouts in noisy Maze A. No controller entered the wrong arm in these 120 trials.

> **Work in a copy before regenerating results.** The ZIP contains only 60 of the 120 per-step logs used by the script. BBR noisy and both NR batches are missing. The ER clean logs yield a mean time of 23.76 s, compared with 24.15 s in the archived Task 4 table. Running the script before completing all six batches would overwrite the full comparison with partial results.

### Run a fresh comparison

1. **Clean** — Set `PERTURBATION_ENABLED = False` in [config.py](config.py). Run `bbr_eval.wbt`, the ER world with **E**, then `nr_eval.wbt` as described in Section 4.
2. **Noisy** — Set `PERTURBATION_ENABLED = True`. Reopen each world and repeat the three batches with the same controllers. This adds zero-mean Gaussian noise with standard deviations of 15 for proximity readings and 20 for ground readings.
3. **Check inputs** — Restore `PERTURBATION_ENABLED = False`. Verify 10 logs per maze per batch directly under `results/`, e.g. `nr_maze_B_noisy_trial10.csv`. The script ignores lesion runs and summary files.
4. **Generate the tables and four figures** from the project root.

```bash
python tools/eval_task4.py
```

Expect **120 trial logs** and `maze_A=10, maze_B=10` for all six batches. [results/task4/](results/task4/) contains `task4_per_trial_metrics.csv`, `task4_summary_table.csv` and `task4_summary_table.md`.

| Output in `results/task4/figures/` | What to compare |
| --- | --- |
| [task4_trajectories_clean.png](results/task4/figures/task4_trajectories_clean.png) | Clean paths in both mazes, corresponding to poster Figure 11 |
| [task4_trajectories_noisy.png](results/task4/figures/task4_trajectories_noisy.png) | Paths and failures under sensor noise |
| [task4_robustness_success.png](results/task4/figures/task4_robustness_success.png) | Clean and noisy success rates in Figure 12 |
| [task4_efficiency_safety.png](results/task4/figures/task4_efficiency_safety.png) | Completion time, wall-contact steps and wheel effort in Figure 12 |

Run the unit tests independently of Webots from the same directory.

```bash
python -m unittest discover -s tests
```

## 6. Reproducibility: Seeds & Saved Artifacts

### Shared Task 4 protocol

- **Seeds.** `RANDOM_SEED = 42` initialises the GA. Each evaluation batch uses `42 + 1000 * maze_index + trial` for sensor noise. Trials run from 1 to 10, giving seeds 43–52 for A (index 0) and 1043–1052 for B (index 1).
- **Scoring.** Each step lasts 32 ms and wheel speeds are limited to ±3.0 rad/s. The first zone reached determines the outcome, with the left zone at `x <= -0.30 m` and the right at `x >= 0.30 m`. A trial times out after 1,875 steps (60 s). A wall-contact step has at least one proximity reading of 1,000 or more.

### ER training and champion selection

To repeat the training run in poster Table 3, set `PERTURBATION_ENABLED = False` and press **S** in the ER world using a separate project copy. Leave `ER_POPULATION` and `ER_GENERATIONS` unset to use the defaults below. For Task 4, use **E** with the supplied champion and the default `ER_EVAL_TRIALS=10`.

| Parameter | Setting used for training |
| --- | --- |
| Elman network | 11 inputs (3 ground, 8 proximity), 6 recurrent hidden units and 2 wheel outputs. Hidden and output units use `tanh`. |
| Genotype | 122 real-valued genes initialised uniformly in `[-1, 1]`. Multiply each gene by 4 to decode the weights and biases. |
| Population and budget | 40 individuals, up to 100 generations, seed 42 |
| Selection and elitism | Tournament of 3 sampled with replacement. Copy the top 2 individuals unchanged. |
| Crossover | 50% probability of one-point crossover per offspring |
| Mutation | 5% probability per gene. Add Gaussian noise with mean 0 and standard deviation 0.2, then clip to `[-1, 1]`. |
| Training trials | 2 per maze for each individual in each generation. Fitness is the mean of these 4 trials. |
| Early stopping | The best individual solves all 4 trials for at least 10 consecutive generations and the best fitness has gone 15 generations without an improvement greater than 0.01. |

**Trial fitness.** [er_fitness.py](controllers/supervisorGA%20-%20ER/er_fitness.py) adds stem progress and correct-arm progress, then subtracts twice the wrong-arm progress and twice the fraction of steps in wall contact. Success adds `2 + (1 - steps / 1875)`. A timeout subtracts 0.5.

**Champion selection.** The supervisor combines the top 5 individuals from the final population with the best individual from each of the last 10 generations. It removes duplicates and tests each candidate **5 times per maze**. The candidate with the most successes wins, with mean fitness breaking ties.

The [archived run](results/er/evolution_summary.json) stopped after **71 generations** (71 × 40 × 4 = **11,360 training trials**). The saved champion passed [all 10 validation trials](results/er/champion_validation.csv). Task 4 then evaluated that fixed champion **10 times per maze per condition**.

### Saved artifacts and poster references

| Saved artifact | Evidence in the poster |
| --- | --- |
| [results/bbr/](results/bbr/) | Layer traces and architecture for Figures 3–4 |
| [controllers/supervisorGA - ER/Best.npy](controllers/supervisorGA%20-%20ER/Best.npy) | The 122-gene champion used for the ER demonstrations and evaluations |
| [results/er/](results/er/) | Network, [fitness history](results/er/evolution_log.csv) and lesion results for Figures 5–7 |
| [results/nr/](results/nr/) and `results/nr_navigation_*.csv` | Baseline traces, parameter changes and replay for Figures 8–10 and Table 5 |
| [results/task4/](results/task4/) | Per-trial metrics and pooled comparisons for Figures 11–12 and Table 6 |

For poster Table 7, average `mean_compute_us` across the 40 clean and noisy trials in each controller's two evaluation summaries. Compute times depend on the machine.

## 7. Credits & AI-Assisted Code

We adapted the T-Maze worlds, e-puck controller and genetic algorithm from the F20/21RO Lab 4 materials. The ER network extends the genotype representation in N. P. Rougier's BSD-licensed Lab 4 `mlp.py` with recurrent connections.

**AI assistance (Code Submission Guidelines, item 6).** We used generative AI to help draft parts of the BBR controller, ER robot and supervisor code, genetic algorithm, fitness functions and ER plotting script (`tools/plot_er_results.py`). We reviewed the generated code and tested the controllers. The accompanying **500-word AI Reflective Statement** gives the full account.
