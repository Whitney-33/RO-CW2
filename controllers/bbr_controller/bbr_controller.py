"""Task 1 -- BBR (subsumption) controller for the e-puck in the memory T-maze. Webots R2023b.

Control logic: bbr_behaviours.py (no Webots dependency).
This file only does the Webots plumbing: devices, trial reset, noise, logging.

Run modes (set with the e-puck's `controllerArgs` in the world file):
    [ "A" ]          one trial in T-maze A (no marker, correct = LEFT)    -> worlds/bbr_maze_A.wbt
    [ "B" ]          one trial in T-maze B (marker,    correct = RIGHT)   -> worlds/bbr_maze_B.wbt
    [ "eval" ]       config-driven evaluation: N trials in A then N in B  -> worlds/bbr_eval.wbt
    [ "eval" "20" ]  same with 20 trials per maze (default 10)

Environment variable BBR_AUTO_QUIT=1 makes Webots quit when the run is finished
(for unattended command-line runs, e.g. webots --mode=fast --batch worlds/bbr_eval.wbt).

The e-puck node has `supervisor TRUE` only so that the controller can
  (1) put the robot back at the Lab 4 start pose and set the marker before each trial, and
  (2) read the true position for the CSV logs and the reward-zone stop condition
(the same protocol as the ER supervisor and the NR controller).
The position is NEVER given to the behaviours: they only receive gs0-gs2 and ps0-ps7.
No GPS node is used.

Outputs (relative to the repository root):
    results/bbr_maze_<A|B>_<clean|noisy>_trial<k>.csv       17-column standard log (eval_logger.py)
    results/bbr/traces/bbr_maze_<A|B>_<clean|noisy>_trial<k>.csv   + active layer per step
    results/bbr/bbr_eval_summary_<clean|noisy>.csv          one row per trial (eval mode)
"""

import csv
import os
import sys
import time

import numpy as np
from controller import Supervisor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ER_DIR = os.path.join(ROOT_DIR, "controllers", "supervisorGA - ER")
for path in (ROOT_DIR, HERE, ER_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import config  # noqa: E402
from eval_logger import EvalLogger, apply_sensor_noise, clamp_wheel_speeds  # noqa: E402
import bbr_behaviours as bbr  # noqa: E402

try:
    # Same per-trial metrics and outcome rules as the ER evaluation, for a fair Task 4 comparison.
    import er_fitness as metrics  # noqa: E402
except ImportError as error:  # pragma: no cover - only if the ER folder was renamed
    raise SystemExit("bbr_controller needs controllers/supervisorGA - ER/er_fitness.py "
                     f"for the shared trial metrics ({error}).")

# ------------------------------------------------------------------ protocol (identical to ER)
START_TRANSLATION = [0.007, 0.0, 0.35]
START_ROTATION = [-0.5, 0.5, 0.5, 2.09]
MARK_TRANSLATION = {metrics.MAZE_A: [0.01, -0.1, 0.193],      # hidden below the floor
                    metrics.MAZE_B: [0.01, -0.0249, 0.193]}   # top flush with the floor
SETTLE_STEPS = 10           # steps with motors stopped after a reset, so sensor values are valid
DEFAULT_EVAL_TRIALS = 10
BBR_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "bbr")
SUMMARY_COLUMNS = ["controller", "maze", "trial", "seed", "noise", "outcome", "success", "wrong_turn",
                   "steps", "time_s", "collision_steps", "collision_events", "collision_fraction",
                   "path_length_m", "wheel_effort_rad", "mean_compute_us", "final_x", "final_z",
                   "follow_right_engaged_step", "avoid_steps"]


class SimulationEnded(Exception):
    """Webots stopped the simulation (step returned -1)."""


def noise_tag():
    return "noisy" if config.PERTURBATION_ENABLED else "clean"


class BBRRunner:
    def __init__(self):
        self.robot = Supervisor()
        self.time_step = config.TIME_STEP

        self.body = self.robot.getSelf()
        self.trans_field = self.body.getField("translation")
        self.rot_field = self.body.getField("rotation")
        self.mark_node = self.robot.getFromDef("Mark")
        if self.mark_node is None:
            raise SystemExit("No DEF Mark node in the world file (Lab 4 T-maze expected).")
        self.mark_field = self.mark_node.getField("translation")

        self.ground = [self.robot.getDevice(f"gs{i}") for i in range(3)]
        self.prox = [self.robot.getDevice(f"ps{i}") for i in range(8)]
        for sensor in self.ground + self.prox:
            sensor.enable(self.time_step)
        self.left_motor = self.robot.getDevice("left wheel motor")
        self.right_motor = self.robot.getDevice("right wheel motor")
        for motor in (self.left_motor, self.right_motor):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

        self.controller = bbr.BBRController()

    # -------------------------------------------------------------- helpers
    def step(self):
        if self.robot.step(self.time_step) == -1:
            raise SimulationEnded()

    def set_wheels(self, v_l, v_r):
        self.left_motor.setVelocity(v_l)
        self.right_motor.setVelocity(v_r)

    def prepare_trial(self, maze):
        """Stop, place the marker for this maze, reset the e-puck to the Lab 4 start pose."""
        self.set_wheels(0.0, 0.0)
        self.step()
        self.mark_field.setSFVec3f(MARK_TRANSLATION[maze])
        self.mark_node.resetPhysics()
        self.trans_field.setSFVec3f(START_TRANSLATION)
        self.rot_field.setSFRotation(START_ROTATION)
        self.body.resetPhysics()
        for _ in range(SETTLE_STEPS):
            self.step()
        self.controller.reset()

    # -------------------------------------------------------------- one trial
    def run_trial(self, maze, trial, seed):
        self.prepare_trial(maze)
        rng = np.random.default_rng(seed)
        recorder = metrics.TrialRecorder(maze)
        logger = EvalLogger(controller_name="bbr", maze_name=maze, trial_id=trial)

        trace_dir = os.path.join(BBR_RESULTS_DIR, "traces")
        os.makedirs(trace_dir, exist_ok=True)
        trace_path = os.path.join(trace_dir, f"bbr_{maze}_{noise_tag()}_trial{trial}.csv")
        compute_us, engaged_step, avoid_steps, last_layer = [], "", 0, None

        with open(trace_path, "w", newline="", encoding="utf-8") as trace_file:
            trace = csv.writer(trace_file)
            trace.writerow(["step", "time_s", "x", "z", "gs0", "gs1", "gs2",
                            *[f"ps{i}" for i in range(8)], "v_l", "v_r",
                            "layer", "layer_code", "follow_right_engaged"])
            try:
                step = 0
                while not recorder.finished():
                    self.step()
                    raw_ground = [s.getValue() for s in self.ground]
                    raw_prox = [s.getValue() for s in self.prox]
                    ground, prox = apply_sensor_noise(raw_ground, raw_prox, rng)

                    start = time.perf_counter()
                    v_l, v_r, layer = self.controller.step(ground, prox)
                    compute_us.append((time.perf_counter() - start) * 1e6)
                    v_l, v_r = clamp_wheel_speeds(v_l, v_r)

                    x, _, z = self.body.getPosition()    # logging / stop condition only
                    logger.log_step(step, ground, prox, v_l, v_r, x=x, y=z)
                    recorder.add_step(x, z, prox, v_l, v_r)
                    trace.writerow([step, round((step + 1) * self.time_step / 1000.0, 3),
                                    round(x, 5), round(z, 5),
                                    *[round(g, 2) for g in ground], *[round(p, 2) for p in prox],
                                    round(v_l, 4), round(v_r, 4), layer, bbr.LAYER_CODES[layer],
                                    int(self.controller.follow_right_engaged)])

                    if layer != last_layer:
                        print(f"  step {step:4d}: {layer}", flush=True)
                        last_layer = layer
                    if engaged_step == "" and self.controller.follow_right_engaged:
                        engaged_step = step
                    avoid_steps += int(layer == bbr.AVOID)

                    self.set_wheels(v_l, v_r)
                    step += 1
            finally:
                logger.close()
                self.set_wheels(0.0, 0.0)

        summary = recorder.summary()
        summary.update({"controller": "bbr", "trial": trial, "seed": seed, "noise": noise_tag(),
                        "mean_compute_us": round(float(np.mean(compute_us)), 2) if compute_us else 0.0,
                        "follow_right_engaged_step": engaged_step, "avoid_steps": avoid_steps})
        return summary

    # -------------------------------------------------------------- modes
    def run_single(self, maze):
        print(f">>> BBR demo: {maze} ({noise_tag()})", flush=True)
        summary = self.run_trial(maze, trial=1, seed=config.RANDOM_SEED)
        print(f">>> {maze}: {summary['outcome']} in {summary['time_s']} s, "
              f"{summary['collision_events']} contact events, path {summary['path_length_m']} m",
              flush=True)

    def run_evaluation(self, trials):
        os.makedirs(BBR_RESULTS_DIR, exist_ok=True)
        summary_path = os.path.join(BBR_RESULTS_DIR, f"bbr_eval_summary_{noise_tag()}.csv")
        print(f">>> BBR evaluation ({noise_tag()}): {trials} trials per maze", flush=True)
        rows = []
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for maze_index, maze in enumerate((metrics.MAZE_A, metrics.MAZE_B)):
                for trial in range(1, trials + 1):
                    seed = config.RANDOM_SEED + 1000 * maze_index + trial   # same seeds as ER
                    print(f"{maze} trial {trial}", flush=True)
                    summary = self.run_trial(maze, trial, seed)
                    writer.writerow(summary)
                    file.flush()
                    rows.append(summary)
                    print(f"  -> {summary['outcome']} in {summary['steps']} steps, "
                          f"{summary['collision_events']} contact events", flush=True)
        for maze in (metrics.MAZE_A, metrics.MAZE_B):
            maze_rows = [r for r in rows if r["maze"] == maze]
            print(f"  {maze}: success {sum(r['success'] for r in maze_rows)}/{len(maze_rows)}, "
                  f"wrong turn {sum(r['wrong_turn'] for r in maze_rows)}/{len(maze_rows)}", flush=True)
        print(f">>> Summary written to {os.path.relpath(summary_path, ROOT_DIR)}", flush=True)


def main():
    args = sys.argv[1:]
    mode = args[0] if args else "A"
    runner = BBRRunner()
    try:
        if mode in ("A", "B"):
            runner.run_single(metrics.MAZE_A if mode == "A" else metrics.MAZE_B)
        elif mode == "eval":
            trials = int(args[1]) if len(args) > 1 else DEFAULT_EVAL_TRIALS
            runner.run_evaluation(trials)
        else:
            raise SystemExit('controllerArgs must be [ "A" ], [ "B" ] or [ "eval" "<trials>" ].')
        if os.environ.get("BBR_AUTO_QUIT") == "1":
            # command-line / batch runs: close Webots when the trials are finished
            runner.robot.simulationQuit(0)
            runner.step()
            return
        # keep the robot still (in the reward zone) until the user stops the simulation
        while True:
            runner.step()
    except SimulationEnded:
        pass


if __name__ == "__main__":
    main()
