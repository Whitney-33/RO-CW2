"""Evolved (ER) e-puck controller for the memory-dependent T-maze (Task 2).

The robot side of the Lab 4 supervisor/robot pair.  Every control step it
    1. reads the 3 ground sensors and 8 proximity sensors,
    2. passes them through eval_logger.apply_sensor_noise (shared Task 4 perturbation),
    3. encodes them and updates the Elman recurrent network (elman_network.py),
    4. converts the two network outputs into wheel speeds bounded by
       config.MAX_WHEEL_SPEED (eval_logger.clamp_wheel_speeds),
    5. sends one telemetry packet to the supervisor.

The genotype (network weights) and the start/stop of every trial come from the
supervisor ("supervisorGA - ER") over the Emitter/Receiver pair.  The robot
never receives its position: the supervisor uses the true position only to
score fitness and to log trajectories.  No GPS node is used.

Message protocol (space separated text):
    supervisor -> robot  "T <trial_id> <noise_seed> <lesion 0|1> <gene_0> ... <gene_n>"  start a trial
                         "X"                                                         stop, wheels to 0
    robot -> supervisor  "H <genome_length> <n_hidden>"                              while idle
                         "S <trial_id> <step> <time_ms> <gs0..gs2> <ps0..ps7> <v_l> <v_r>
                            <compute_us> <h_0..h_k>"                                  every trial step

Credits: structure adapted from the F20/21RO Lab 4 "epuck_python" controller.
Drafted with the help of a generative AI coding assistant; reviewed and tested
by the group.
"""

import os
import sys
import time

import numpy as np
from controller import Robot

# Make config.py and eval_logger.py (project root) importable with a relative path.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402
from eval_logger import apply_sensor_noise, clamp_wheel_speeds  # noqa: E402
from elman_network import ElmanNetwork, encode_inputs  # noqa: E402

HELLO_PERIOD_STEPS = 10   # how often an idle robot announces its genome length


class EvolvedController:
    """Runs the evolved recurrent network in a closed sensorimotor loop."""

    def __init__(self, robot):
        self.robot = robot
        self.time_step = config.TIME_STEP

        self.ground_sensors = [robot.getDevice(f"gs{i}") for i in range(3)]
        self.proximity_sensors = [robot.getDevice(f"ps{i}") for i in range(8)]
        for sensor in self.ground_sensors + self.proximity_sensors:
            sensor.enable(self.time_step)

        self.left_motor = robot.getDevice("left wheel motor")
        self.right_motor = robot.getDevice("right wheel motor")
        for motor in (self.left_motor, self.right_motor):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

        self.emitter = robot.getDevice("emitter")
        self.receiver = robot.getDevice("receiver")
        self.receiver.enable(self.time_step)

        self.network = ElmanNetwork()
        self.active = False
        self.trial_id = -1
        self.trial_step = 0
        self.use_memory = True
        self.rng = np.random.default_rng(config.RANDOM_SEED)
        self.idle_steps = 0

    # ------------------------------------------------------------------ messages
    def handle_messages(self):
        """Process every queued supervisor command (trial start or stop)."""
        while self.receiver.getQueueLength() > 0:
            message = self.receiver.getString().split()
            self.receiver.nextPacket()
            if not message:
                continue
            if message[0] == "T":
                self.start_trial(message[1:])
            elif message[0] == "X":
                self.stop()

    def start_trial(self, fields):
        """Load a genotype and reset the controller to its initial state."""
        self.trial_id = int(fields[0])
        self.rng = np.random.default_rng(int(fields[1]))
        self.use_memory = fields[2] == "0"
        self.network.set_genome(np.array(fields[3:], dtype=float))
        self.network.reset()
        self.trial_step = 0
        self.active = True

    def stop(self):
        self.active = False
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

    # ------------------------------------------------------------------ control
    def control_step(self):
        """One sense -> network update -> actuate cycle."""
        raw_ground = [sensor.getValue() for sensor in self.ground_sensors]
        raw_prox = [sensor.getValue() for sensor in self.proximity_sensors]
        ground, prox = apply_sensor_noise(raw_ground, raw_prox, self.rng)

        start = time.perf_counter()
        output = self.network.step(encode_inputs(ground, prox), use_memory=self.use_memory)
        v_l, v_r = clamp_wheel_speeds(output[0] * config.MAX_WHEEL_SPEED,
                                      output[1] * config.MAX_WHEEL_SPEED)
        compute_us = (time.perf_counter() - start) * 1e6

        self.left_motor.setVelocity(v_l)
        self.right_motor.setVelocity(v_r)
        self.send_telemetry(ground, prox, v_l, v_r, compute_us)
        self.trial_step += 1

    def send_telemetry(self, ground, prox, v_l, v_r, compute_us):
        time_ms = int(round(self.robot.getTime() * 1000))
        values = list(ground) + list(prox) + [v_l, v_r, compute_us] + list(self.network.hidden)
        text = " ".join(f"{value:.6g}" for value in values)
        self.emitter.send(f"S {self.trial_id} {self.trial_step} {time_ms} {text}")

    def run(self):
        while self.robot.step(self.time_step) != -1:
            self.handle_messages()
            if self.active:
                self.control_step()
            else:
                if self.idle_steps % HELLO_PERIOD_STEPS == 0:
                    self.emitter.send(f"H {self.network.genome_length} {self.network.n_hidden}")
                self.idle_steps += 1


if __name__ == "__main__":
    EvolvedController(Robot()).run()
