# ER controller: evolved recurrent network for the memory T-maze (Task 2, Member 2)

The ER controller is an Elman recurrent neural network whose weights are evolved
by a genetic algorithm. Webots runs it as a supervisor/robot pair, extended from the
Lab 4 `supervisorGA` / `epuck_python` code.

| File | Role |
|---|---|
| `controllers/epuck_python - ER/epuck_python - ER.py` | Robot controller. Reads gs0–gs2 and ps0–ps7, applies `apply_sensor_noise`, runs the network, applies `clamp_wheel_speeds` and sends telemetry to the supervisor. |
| `controllers/epuck_python - ER/elman_network.py` | Elman network and sensor encoding. No Webots dependency. |
| `controllers/supervisorGA - ER/supervisorGA - ER.py` | Supervisor. Runs the GA loop, resets trials, scores fitness, and handles demo, evaluation, the memory-lesion test and all logging. |
| `controllers/supervisorGA - ER/ga.py` | GA operators: elitism, tournament selection, one-point crossover, Gaussian mutation. |
| `controllers/supervisorGA - ER/er_fitness.py` | Maze geometry, per-trial metrics, outcome classification and the fitness function. |
| `controllers/supervisorGA - ER/Best.npy` | Champion genotype: 122 genes in [-1, 1]. |
| `tools/plot_er_results.py` | Figures from the files in `results/er/`. Uses matplotlib; it is a figure script and is not used by the controllers. |
| `tests/test_er_network.py`, `tests/test_er_fitness.py`, `tests/test_ga_selection.py` | Unit tests. Run them with `python -m unittest discover -s tests`. |

The world file is `worlds/e-puck_Robotics_TMaze_Webots2023.wbt`, unchanged from the base:
- `DEF GA` runs `supervisorGA - ER` and `DEF Controller` runs `epuck_python - ER`.
- The supervisor talks to the robot on emitter channel 19 and listens on receiver channel 20.

## Network

| | |
|---|---|
| Inputs (11) | Ground darkness for gs0–gs2: `clip((840 - gs) / 540, 0, 1)`, so 0 is the white floor and 1 is the black marker. Proximity for ps0–ps7: `clip((ps - 70) / 1930, 0, 1)`. |
| Hidden layer (6) | `h(t) = tanh(W_in^T [x(t), 1] + W_rec^T h(t-1))`. The previous hidden state is the context layer and is set to 0 at the start of every trial. |
| Outputs (2) | `y(t) = tanh(W_out^T [h(t), 1])`, giving wheel speeds `y * config.MAX_WHEEL_SPEED`, which are then passed through `clamp_wheel_speeds`. |
| Genotype | 122 real genes in [-1, 1], in this order: `W_in` (12×6), `W_rec` (6×6), `W_out` (7×2), each row-major. A gene is multiplied by `WEIGHT_SCALE = 4` when decoded. |

The encoding constants (840, 300, 70, 2000) are raw sensor readings measured in this world in Webots R2023b.

## Genetic algorithm

| Parameter | Value |
|---|---|
| Population | 40 (environment variable `ER_POPULATION`) |
| Generations | up to 100 (`ER_GENERATIONS`) |
| Elitism | best 2 copied unchanged |
| Selection | tournament of 3, drawn with replacement |
| Crossover | one-point, rate 50 % (otherwise parent 1 is copied) |
| Mutation | per gene with probability 5 %: add N(0, 0.2), then clip to [-1, 1] |
| Trials per genotype per generation | 2 in T-maze A + 2 in T-maze B; fitness is the mean |
| Early stop | the generation best has solved all its trials for 10 generations in a row **and** the best fitness has not improved by more than 0.01 for 15 generations |
| Champion choice | After the GA stops, two sets of genotypes are re-tested with 5 trials per maze: the 5 best of the final population and the best genotype of each of the last 10 generations. The one with the most successes is saved to `Best.npy`; ties go to the higher mean fitness. |
| Random seed | `config.RANDOM_SEED` (42) for the GA. The noise seed of each trial is derived from it. |

## Trials and fitness

Every trial, in training and in evaluation, follows the same steps:
1. The supervisor stops the robot and places the black mark. For T-maze A the mark sits under the floor (`y = -0.1`). For T-maze B it is flush with the floor (`y = -0.0249`, the Lab 4 value).
2. The e-puck is reset to the Lab 4 start pose: translation `0.007 0 0.35`, rotation `-0.5 0.5 0.5 2.09`.
3. Physics is reset and the simulation runs for 10 settle steps.
4. The genotype is sent and the robot clears its hidden state.

A trial ends when either of these happens:
- The robot centre enters a reward zone, using the x thresholds from `config.py`: x ≤ -0.30 is left, x ≥ +0.30 is right. The correct side is left in T-maze A and right in T-maze B.
- `config.MAX_STEPS` steps have run (60 s).

During evolution only, a trial is also cut short if:
- the robot moves less than 1 cm in about 3 s, or
- its maze progress does not grow by 0.02 in about 15 s.

Fitness of one trial (`er_fitness.trial_fitness`):

```
fitness = stem_progress + correct_arm_progress - 2.0 * wrong_arm_progress - 2.0 * contact_fraction
          + (2 + (1 - steps / MAX_STEPS))   if the correct zone was reached
          - 0.5                             if no zone was reached
```

- `stem_progress` (0–1): the furthest point reached along the stem, measured from the start to the junction centre line.
- `correct_arm_progress` and `wrong_arm_progress` (0–1): the furthest point reached inside the horizontal corridor towards each reward zone.
- `contact_fraction`: the fraction of steps in which any proximity reading was ≥ `config.COLLISION_THRESHOLD`.
- The maximum fitness of a trial is 5.

## Running

**In the Webots GUI (R2023b).** Open the world, click the 3D view, then press a key:

| Key | Mode | Output |
|---|---|---|
| `S` | Evolve a new controller | `Best.npy` and the training files in `results/er/` (see below) |
| `R` | Demo: run `Best.npy` once in T-maze A, then once in T-maze B | Console output only |
| `E` | Evaluate `Best.npy`: 10 trials per maze (`ER_EVAL_TRIALS`) | `results/er_maze_{A,B}_{clean,noisy}_trial{N}.csv` from `EvalLogger`, with the supervisor's true `x=pos[0]`, `y=pos[2]` <br>`results/er/er_eval_summary_{clean,noisy}.csv` <br>`results/er/traces/` |
| `L` | As `E`, but the recurrent context is replaced by zeros at every step (memory lesion, an analysis tool) | The same files with the prefix `er_lesion` |

The noise condition comes from `config.PERTURBATION_ENABLED`; set it in `config.py`, which Member 4 maintains. Evaluation uses the fixed trial seeds `RANDOM_SEED + 1000 * maze_index + trial`.

**Batch, without the GUI.** Set `ER_MODE` to `evolve`, `demo`, `evaluate` or `lesion`. The supervisor runs that mode and then quits Webots. Example on macOS, from the project root:

```bash
ER_MODE=evolve /Applications/Webots.app/Contents/MacOS/webots --batch --mode=fast --no-rendering --stdout --stderr worlds/e-puck_Robotics_TMaze_Webots2023.wbt
```

```bash
ER_MODE=evaluate /Applications/Webots.app/Contents/MacOS/webots --batch --mode=fast --no-rendering --stdout --stderr worlds/e-puck_Robotics_TMaze_Webots2023.wbt
```

**Figures.** Matplotlib is needed only for this script:

```bash
python tools/plot_er_results.py
```

It writes to `results/er/figures/`:

| Figure | Content |
|---|---|
| `er_fitness_progression.png` | Best, mean ± std and worst fitness per generation; success and wrong-turn rates of the population |
| `er_population_variation.png` | Fitness of every individual per generation (box plots) |
| `er_network.png` | The evolved network, edges with \|w\| ≥ 1.5 |
| `er_{clean,noisy}_trajectories.png`, `er_lesion_{clean,noisy}_trajectories.png` | Robot paths of trials 1–3 in each maze |
| `er_memory_traces.png` | Ground darkness, the hidden unit that differs most between the mazes, steering and position over one trial in each maze |
| `er_hidden_units.png` | All six hidden units over the same two trials |
| `er_evaluation_outcomes.png` | Success, wrong turn and timeout fractions for every evaluation summary |

Each figure needs its input files. A figure whose files are missing is skipped.

## Training outputs (`results/er/`)

| File | Content |
|---|---|
| `evolution_log.csv` | One row per generation: best, mean, std, median and min fitness; `best_success_A/B` (1 if the generation best solved all its trials in that maze); population success rates in A and B; fraction of individuals that solved all trials; wrong-turn rate; wall time; simulation steps; number of trials |
| `evolution_population.csv` | Fitness and outcomes of every individual in every generation |
| `best_genotype_per_generation.npy` | The best genotype of every generation, with shape (generations, 122) |
| `champion_validation.csv` | Re-test results of the champion candidates |
| `evolution_summary.json` | All settings, the stop reason, run time and counts, and the software versions |

## Evaluation outputs

| File | Content |
|---|---|
| `results/er_maze_{A,B}_{clean,noisy}_trial{1..10}.csv` | `EvalLogger` log of one evaluation trial, one row per step: true position (`x = pos[0]`, `y = pos[2]`, passed in by the supervisor), gs0–gs2 and ps0–ps7 as the network received them (after `apply_sensor_noise`), wheel speeds and the collision flag |
| `results/er_lesion_maze_{A,B}_{clean,noisy}_trial{1..10}.csv` | The same for the memory-lesion test |
| `results/er/er_eval_summary_{clean,noisy}.csv`, `results/er/er_lesion_eval_summary_{clean,noisy}.csv` | One row per trial (columns below) |
| `results/er/traces/` | Trials 1–3 of each maze: position, sensors, wheel speeds and the six hidden-unit activations h0–h5 at every step |
| `results/er/figures/` | Figures made by `tools/plot_er_results.py` |

Columns of the evaluation summaries:
- `outcome`: `success` (correct reward zone), `wrong_turn` (the other reward zone) or `timeout` (no zone within `MAX_STEPS`).
- `steps`, `time_s`: length of the trial.
- `collision_steps`: steps in which any proximity reading was ≥ `config.COLLISION_THRESHOLD`. `collision_events` counts separate contacts: a run of consecutive contact steps counts once. `collision_fraction` is `collision_steps / steps`.
- `path_length_m`: distance travelled by the robot centre.
- `wheel_effort_rad`: sum of `(|v_l| + |v_r|) * dt` over the trial.
- `mean_compute_us`: mean wall-clock time of one controller update on the robot (sensor encoding, network step and speed clamping), in microseconds.
- `final_x`, `final_z`: final position. `fitness`: the training fitness of the trial, for reference.

## Committed training run

`Best.npy` and the training files in `results/er/` come from one run with the settings above
(seed 42, population 40). The run stopped by the early-stop rule after 71 generations
(`evolution_summary.json`: `stop_reason`, run time, number of trials). Training cost:
- 3,691 s wall time
- 11,360 trials
- 6,769,287 simulation steps, which is 216,617 s of simulated time

To reproduce it, run `ER_MODE=evolve`. This overwrites `Best.npy` and the training files.
- **Same Webots version on the same machine:** the run repeats exactly. Webots' built-in sensor noise is drawn from the world's fixed random seed.
- **Other platforms:** the results can differ slightly.

## Committed evaluation run

The evaluation files in `results/` were produced as follows:
- `Best.npy` was run with `ER_MODE=evaluate` and with `ER_MODE=lesion`, 10 trials per maze.
- The trial seeds are `RANDOM_SEED + 1000 * maze_index + trial`.
- **Clean files:** made with `PERTURBATION_ENABLED = False`. `config.py` in the repository stays at this value.
- **Noisy files:** made with `PERTURBATION_ENABLED = True`, i.e. Gaussian noise with std 15 on the proximity readings and std 20 on the ground readings, from `eval_logger.apply_sensor_noise`.
- **Repeatability:** repeating these runs on the same machine gave byte-identical `EvalLogger` CSVs. Only `mean_compute_us` in the summaries changes, because it is a timing measurement.

| Network | Sensors | Maze | Success | Wrong turn | Timeout | Mean steps | Mean contact events | Mean compute per step |
|---|---|---|---|---|---|---|---|---|
| er | clean | A | 10 | 0 | 0 | 484 | 1.0 | 44 µs |
| er | clean | B | 10 | 0 | 0 | 1001 | 5.8 | 41 µs |
| er | noisy | A | 3 | 0 | 7 | 1454 | 2.8 | 42 µs |
| er | noisy | B | 10 | 0 | 0 | 1043 | 7.9 | 25 µs |
| er_lesion | clean | A | 0 | 0 | 10 | 1875 | 1.0 | 62 µs |
| er_lesion | clean | B | 0 | 10 | 0 | 837 | 3.0 | 47 µs |
| er_lesion | noisy | A | 0 | 0 | 10 | 1875 | 1.0 | 48 µs |
| er_lesion | noisy | B | 0 | 10 | 0 | 755 | 3.4 | 36 µs |

- Counts are out of 10 trials per row.
- Mean steps are taken over all 10 trials, so a timeout counts as 1875 steps.
- `er_lesion` is the same genotype with the recurrent context set to zero at every step. It is an analysis of the memory, not a separate controller.

## Credits and AI use

- `epuck_python - ER.py`, `supervisorGA - ER.py` and `ga.py` are adapted from the F20/21RO Lab 4 code.
- `elman_network.py` extends the Lab 4 `mlp.py` genotype idea (N. P. Rougier, BSD licence) with a recurrent layer.
- Parts of all ER files were drafted with a generative AI coding assistant. The group reviewed and tested them. Each file's docstring says so.
