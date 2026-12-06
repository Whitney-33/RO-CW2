# Task 3: Neurorobotics (NR)

This directory is an addition to the group RO-CW2 repository. Copy its contents into the repository root, preserving the directory structure. It uses the existing shared `config.py` and Lab 4 `worlds/ground.png` from that repository.

## Run the baseline in Webots

1. Use Webots R2023b with a Python 3 interpreter. The NR controller itself uses Python's standard library and the Webots controller API.
2. Open `worlds/nr_maze_A.wbt`, then run the world until the console reports the outcome. Open `worlds/nr_maze_B.wbt` and repeat.
3. Maze A has no visible floor marker and its target is the left arm. Maze B has the floor marker and its target is the right arm. Both worlds use the group's ER starting pose and the same NR controller.
4. The controller writes `results/nr_navigation_A.csv` or `results/nr_navigation_B.csv`. Copy the output under a descriptive experiment filename before launching another run of the same maze.

The maze argument labels the trial and selects the reward side for scoring. The network receives the three ground and eight proximity sensor readings. Supervisor coordinates are used for logging and the stopping condition.

## Reproduce the parameter trials

Use the following settings in [nr_controller.py](controllers/nr_controller/nr_controller.py). Relaunch each world after changing a setting so it starts with a fresh network state. Preserve the existing archived logs if rerunning trials.

| Condition | Memory time constant | Cue-neuron firing threshold | Archived filename suffix |
| --- | ---: | ---: | --- |
| Baseline | 12.0 s | 0.72 | `_baseline.csv` |
| Short memory | 3.0 s | 0.72 | `_tau3.csv` |
| High threshold | 12.0 s | 0.95 | `_threshold095.csv` |

Edit `MEMORY_TAU_S` for the memory time constant. The last argument in `self.cue = LIF(dt, 0.08, 0.72)` is the cue-neuron threshold. Restore both baseline values before replaying the baseline trace.

## Run the open-loop replay

From the repository root:

```text
python controllers/nr_controller/replay_nr.py
```

The script reads the archived Maze B baseline and recomputes the neural and motor outputs with the same baseline parameters and initial state. It writes `results/nr_navigation_B_baseline_replay.csv`. The replay only requires Python 3 and reads each next input from the recorded CSV.

## Results and figures

- [Experiment results and source logs](results/nr/RESULTS.md)
- [Baseline trajectories](results/nr/figures/baseline_trajectories.png)
- [Baseline sensor-to-motor traces](results/nr/figures/baseline_sensor_to_motor_traces.png)
- [Maze B parameter comparison](results/nr/figures/maze_b_parameter_comparison.png)
- [Maze B open-loop replay](results/nr/figures/maze_b_open_loop_replay.png)

To render the figures again, run `python tools/plot_nr_results.py` from the repository root. The plotting script uses NumPy and Matplotlib. These libraries are optional for figure generation.
