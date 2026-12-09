"""Task 4 evaluation runner for the Neurorobotics (NR) controller in Webots R2023b.

"""

import csv
import os
import sys
import time

import numpy as np
from controller import Supervisor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
NR_DIR = os.path.join(ROOT_DIR, "controllers", "nr_controller")
ER_DIR = os.path.join(ROOT_DIR, "controllers", "supervisorGA - ER")
for path in (ROOT_DIR, NR_DIR, ER_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import config  # noqa: E402
from eval_logger import EvalLogger, apply_sensor_noise, clamp_wheel_speeds  # noqa: E402
from nr_controller import MazeNetwork  # noqa: E402
import er_fitness as metrics  # noqa: E402

# Shared evaluation protocol (aligned with ER and BBR)
START_TRANSLATION = [0.007, 0.0, 0.35]
START_ROTATION = [-0.5, 0.5, 0.5, 2.09]
MARK_TRANSLATION = {
    metrics.MAZE_A: [0.01, -0.1, 0.193],     # hidden below floor
    metrics.MAZE_B: [0.01, -0.0249, 0.193],  # flush with floor
}
SETTLE_STEPS = 10
DEFAULT_EVAL_TRIALS = 10
NR_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "nr")
SUMMARY_COLUMNS = [
    "controller", "maze", "trial", "seed", "noise", "outcome",
    "success", "wrong_turn", "steps", "time_s",
    "collision_steps", "collision_events", "collision_fraction",
    "path_length_m", "wheel_effort_rad", "mean_compute_us",
    "final_x", "final_z",
]


class SimulationEnded(Exception):
    """Raised when Webots stops the simulation."""


def noise_tag():
    return "noisy" if config.PERTURBATION_ENABLED else "clean"


class NREvalRunner:
    """Runs repeated NR trials across Maze A and Maze B with shared logging."""

    def __init__(self):
        self.robot = Supervisor()
        self.time_step = config.TIME_STEP
        self.dt = self.time_step / 1000.0

        self.body = self.robot.getSelf()
        self.trans_field = self.body.getField("translation")
        self.rot_field = self.body.getField("rotation")
        self.mark_node = self.robot.getFromDef("Mark")
        if self.mark_node is None:
            raise SystemExit("No DEF Mark node found in the world file.")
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

    def step(self):
        if self.robot.step(self.time_step) == -1:
            raise SimulationEnded()

    def set_wheels(self, v_l, v_r):
        self.left_motor.setVelocity(v_l)
        self.right_motor.setVelocity(v_r)

    def prepare_trial(self, maze):
        """Reset robot pose, marker position, physics, and let sensors settle."""
        self.set_wheels(0.0, 0.0)
        self.step()
        self.mark_field.setSFVec3f(MARK_TRANSLATION[maze])
        self.mark_node.resetPhysics()
        self.trans_field.setSFVec3f(START_TRANSLATION)
        self.rot_field.setSFRotation(START_ROTATION)
        self.body.resetPhysics()
        for _ in range(SETTLE_STEPS):
            self.step()

    def run_trial(self, maze, trial, seed):
        """Execute one trial and log standard 17-column telemetry."""
        self.prepare_trial(maze)
        rng = np.random.default_rng(seed)
        network = MazeNetwork(self.dt)
        recorder = metrics.TrialRecorder(maze)
        logger = EvalLogger(controller_name="nr", maze_name=maze, trial_id=trial)
        compute_us = []

        try:
            step = 0
            while not recorder.finished():
                self.step()
                raw_ground = [s.getValue() for s in self.ground]
                raw_prox = [s.getValue() for s in self.prox]
                ground, prox = apply_sensor_noise(raw_ground, raw_prox, rng)

                t0 = time.perf_counter()
                v_l, v_r, _ = network.step(ground, prox)
                compute_us.append((time.perf_counter() - t0) * 1e6)
                v_l, v_r = clamp_wheel_speeds(v_l, v_r)

                x, _, z = self.body.getPosition()  # logging and stop condition only
                logger.log_step(step, ground, prox, v_l, v_r, x=x, y=z)
                recorder.add_step(x, z, prox, v_l, v_r)

                self.set_wheels(v_l, v_r)
                step += 1
        finally:
            logger.close()
            self.set_wheels(0.0, 0.0)

        summary = recorder.summary()
        summary.update({
            "controller": "nr",
            "trial": trial,
            "seed": seed,
            "noise": noise_tag(),
            "mean_compute_us": round(float(np.mean(compute_us)), 2) if compute_us else 0.0,
        })
        return summary

    def run_evaluation(self, trials):
        """Run N trials on Maze A followed by N trials on Maze B."""
        os.makedirs(NR_RESULTS_DIR, exist_ok=True)
        summary_path = os.path.join(NR_RESULTS_DIR, f"nr_eval_summary_{noise_tag()}.csv")
        print(f">>> NR evaluation ({noise_tag()}): {trials} trials per maze", flush=True)

        rows = []
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for maze_index, maze in enumerate((metrics.MAZE_A, metrics.MAZE_B)):
                for trial in range(1, trials + 1):
                    seed = config.RANDOM_SEED + 1000 * maze_index + trial
                    summary = self.run_trial(maze, trial, seed)
                    writer.writerow(summary)
                    file.flush()
                    rows.append(summary)
                    print(
                        f"  {maze} trial {trial:2d}: {summary['outcome']:10s} "
                        f"steps={summary['steps']:4d} collisions={summary['collision_steps']:4d}",
                        flush=True,
                    )

        for maze in (metrics.MAZE_A, metrics.MAZE_B):
            maze_rows = [r for r in rows if r["maze"] == maze]
            succ = sum(r["success"] for r in maze_rows)
            wrong = sum(r["wrong_turn"] for r in maze_rows)
            print(f"  {maze}: success {succ}/{len(maze_rows)}, wrong_turn {wrong}/{len(maze_rows)}", flush=True)
        print(f">>> Summary written to {os.path.relpath(summary_path, ROOT_DIR)}", flush=True)


def main():
    args = sys.argv[1:]
    trials = DEFAULT_EVAL_TRIALS
    if len(args) >= 2 and args[0] == "eval":
        trials = int(args[1])
    elif len(args) == 1 and args[0].isdigit():
        trials = int(args[0])

    runner = NREvalRunner()
    try:
        runner.run_evaluation(trials)
        if os.environ.get("NR_AUTO_QUIT") == "1":
            runner.robot.simulationQuit(0)
            runner.step()
            return
        while True:
            runner.step()
    except SimulationEnded:
        pass


if __name__ == "__main__":
    main()
