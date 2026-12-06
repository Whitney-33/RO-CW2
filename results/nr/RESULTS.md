# Task 3 experiment records

The archived files contain one Webots run per condition and maze. Cue spikes are counted over the full run. The junction step is the first sample with `junction_spike = 1`. Completion time is the last recorded simulation time, excluding the warm-up.

## Baseline navigation and parameter trials

| Condition | Maze | Cue spikes | Junction step | Memory at junction | Turn | Outcome | Duration (s) | Source trace |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| Baseline | A | 0 | 301 | 0.000 | Left | Success | 17.440 | [A baseline](../nr_navigation_A_baseline.csv) |
| Baseline | B | 12 | 307 | 0.558 | Right | Success | 17.120 | [B baseline](../nr_navigation_B_baseline.csv) |
| Short memory | A | 0 | 301 | 0.000 | Left | Success | 17.440 | [A short memory](../nr_navigation_A_tau3.csv) |
| Short memory | B | 12 | 307 | 0.103 | Left | Wrong turn | 17.696 | [B short memory](../nr_navigation_B_tau3.csv) |
| High threshold | A | 0 | 301 | 0.000 | Left | Success | 17.440 | [A high threshold](../nr_navigation_A_threshold095.csv) |
| High threshold | B | 6 | 307 | 0.486 | Right | Success | 17.120 | [B high threshold](../nr_navigation_B_threshold095.csv) |

The Maze A reward boundary is `x <= -0.30 m`. The Maze B reward boundary is `x >= +0.30 m`.

## Open-loop replay

| Source | Recorded steps | Signals compared per step | Maximum absolute difference | Source trace |
| --- | ---: | ---: | ---: | --- |
| Maze B baseline | 535 | 17 | 0 | [Recorded and replayed values](../nr_navigation_B_baseline_replay.csv) |

The comparison covers the logged sensory encoding, neural states, spikes, and wheel outputs. Each replay input is read from the archived baseline trace. In the closed-loop Webots run, the robot's movement affects subsequent sensor readings.

## Figures

- [Baseline trajectories](figures/baseline_trajectories.png)
- [Baseline sensor-to-motor traces](figures/baseline_sensor_to_motor_traces.png)
- [Maze B parameter comparison](figures/maze_b_parameter_comparison.png)
- [Maze B open-loop replay](figures/maze_b_open_loop_replay.png)
