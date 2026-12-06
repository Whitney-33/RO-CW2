import csv
import sys
from math import exp
from pathlib import Path



ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config


WARMUP_STEPS = 10
TRAVEL_SPEED = 2.6
TURN_SPEED = 2.5
SIDE_OPEN_THRESHOLD = 145.0
TURN_TRACE_CUTOFF = 0.43
MEMORY_TAU_S = 12.0
MOTOR_SUBSTEPS = 16


class LIF:
    def __init__(self, dt, tau, threshold, soft_reset=False):
        self.decay = exp(-dt / tau)
        self.threshold = threshold
        self.soft_reset = soft_reset
        self.voltage = 0.0
        self.before_reset = 0.0

    def step(self, drive):
        self.before_reset = self.decay * self.voltage + (1.0 - self.decay) * drive
        self.voltage = self.before_reset
        if self.voltage < self.threshold:
            return 0

        self.voltage = self.voltage - self.threshold if self.soft_reset else 0.0
        return 1


class WheelDecoder:
    def __init__(self, dt):
        sub_dt = dt / MOTOR_SUBSTEPS
        self.forward = LIF(sub_dt, 0.14, 1.0, soft_reset=True)
        self.reverse = LIF(sub_dt, 0.14, 1.0, soft_reset=True)
        self.rate = 0.0
        self.decay = exp(-dt / 0.065)

    def step(self, drive):
        limit = config.MAX_WHEEL_SPEED
        duty = max(-1.0, min(1.0, drive / limit))
        scale = 1.0 / (1.0 - self.forward.decay)
        forward_drive = scale * max(0.0, duty)
        reverse_drive = scale * max(0.0, -duty)

        forward_spikes = sum(self.forward.step(forward_drive) for _ in range(MOTOR_SUBSTEPS))
        reverse_spikes = sum(self.reverse.step(reverse_drive) for _ in range(MOTOR_SUBSTEPS))
        signed_rate = (forward_spikes - reverse_spikes) / MOTOR_SUBSTEPS
        self.rate = self.decay * self.rate + (1.0 - self.decay) * signed_rate
        return limit * self.rate, forward_spikes, reverse_spikes


class MazeNetwork:
    def __init__(self, dt):
        self.cue = LIF(dt, 0.08, 0.72)
        self.junction = LIF(dt, 0.62, 0.60)
        self.turn_left = LIF(dt, 0.024, 0.53)
        self.turn_right = LIF(dt, 0.024, 0.53)
        self.left_wheel = WheelDecoder(dt)
        self.right_wheel = WheelDecoder(dt)

        self.memory = 0.0
        self.left_trace = 0.0
        self.right_trace = 0.0
        self.junction_inhibition = 0.0
        self.memory_decay = exp(-dt / MEMORY_TAU_S)
        self.turn_decay = exp(-dt / 1.0)
        self.inhibition_decay = exp(-dt / 30.0)

    def step(self, ground, proximity):
        dark_input = int(
            sum(value < config.BLACK_MARKER_THRESHOLD for value in ground) >= 2
        )
        cue_spike = self.cue.step(dark_input)
        self.memory *= self.memory_decay
        self.memory += 0.28 * cue_spike * (1.0 - self.memory)

        side_right, side_left = proximity[2], proximity[5]
        front_right, front_left = proximity[0], proximity[7]
        sides_open = int(max(side_left, side_right) < SIDE_OPEN_THRESHOLD)

        # A junction spike activates a slowly decaying inhibitory trace.
        self.junction_inhibition *= self.inhibition_decay
        junction_spike = self.junction.step(
            sides_open - 3.0 * self.junction_inhibition
        )
        if junction_spike:
            self.junction_inhibition = 1.0

        # The cue trace biases the drive to the two turn neurons.
        bias = 6.0 * (self.memory - 0.48)
        left_spike = self.turn_left.step(
            junction_spike * max(0.0, 0.74 - bias)
        )
        right_spike = self.turn_right.step(
            junction_spike * max(0.0, 0.74 + bias)
        )
        self.left_trace = max(left_spike, self.left_trace * self.turn_decay)
        self.right_trace = max(right_spike, self.right_trace * self.turn_decay)

        if max(self.left_trace, self.right_trace) >= TURN_TRACE_CUTOFF:
            turn_drive = TURN_SPEED * (
                self.right_trace - self.left_trace
            ) / max(self.left_trace, self.right_trace)
            left_drive, right_drive = turn_drive, -turn_drive
        else:
            error = 0.003 * (side_left - side_right)
            error += 0.002 * (front_left - front_right)
            steer = max(-1.15, min(1.15, error))
            left_drive = TRAVEL_SPEED + steer
            right_drive = TRAVEL_SPEED - steer

        left_speed, left_fwd, left_rev = self.left_wheel.step(left_drive)
        right_speed, right_fwd, right_rev = self.right_wheel.step(right_drive)

        trace = (
            dark_input, self.cue.before_reset, cue_spike, self.memory,
            sides_open, self.junction.before_reset, junction_spike,
            left_spike, right_spike, self.left_trace, self.right_trace,
            left_fwd, left_rev, right_fwd, right_rev,
            left_speed, right_speed,
        )
        return left_speed, right_speed, trace


def main():
    from controller import Supervisor
    maze = sys.argv[1] if len(sys.argv) > 1 else ""
    if maze not in ("A", "B"):
        raise SystemExit('Set controllerArgs to [ "A" ] or [ "B" ].')

    robot = Supervisor()
    step_ms = config.TIME_STEP
    dt = step_ms / 1000.0
    body = robot.getSelf()

    ground_sensors = [robot.getDevice(f"gs{i}") for i in range(3)]
    prox_sensors = [robot.getDevice(f"ps{i}") for i in range(8)]
    for sensor in ground_sensors + prox_sensors:
        sensor.enable(step_ms)

    left_motor = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")
    for motor in (left_motor, right_motor):
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)

    for _ in range(WARMUP_STEPS):
        if robot.step(step_ms) == -1:
            return

    network = MazeNetwork(dt)
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    output = results_dir / f"nr_navigation_{maze}.csv"

    print(f"NR navigation started: maze {maze}", flush=True)
    outcome = "timeout"

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "step", "time_s", "x", "z",
            *[f"gs{i}" for i in range(3)],
            *[f"ps{i}" for i in range(8)],
            "dark_input", "cue_voltage_before_reset", "cue_spike", "memory_trace",
            "sides_open", "junction_voltage", "junction_spike",
            "turn_left_spike", "turn_right_spike", "left_trace", "right_trace",
            "left_forward_spikes", "left_reverse_spikes",
            "right_forward_spikes", "right_reverse_spikes", "v_l", "v_r",
        ])

        for step in range(config.MAX_STEPS):
            if robot.step(step_ms) == -1:
                return

            ground = [sensor.getValue() for sensor in ground_sensors]
            proximity = [sensor.getValue() for sensor in prox_sensors]
            x, _, z = body.getPosition()

            left_speed, right_speed, trace = network.step(ground, proximity)
            writer.writerow([step, (step + 1) * dt, x, z, *ground, *proximity, *trace])

            if trace[6]:
                print(f"Junction: step={step}, memory={network.memory:.3f}", flush=True)
            if trace[7]:
                print(f"Turn neuron fired: LEFT at step {step}", flush=True)
            if trace[8]:
                print(f"Turn neuron fired: RIGHT at step {step}", flush=True)

            reached_left = x <= config.REWARD_A_X_MAX
            reached_right = x >= config.REWARD_B_X_MIN
            if reached_left or reached_right:
                reached = "A" if reached_left else "B"
                outcome = "success" if reached == maze else "wrong_turn"
                break

            left_motor.setVelocity(left_speed)
            right_motor.setVelocity(right_speed)

    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    print(f"NR navigation finished: {outcome}", flush=True)
    print(f"Saved trace: {output}", flush=True)

    while robot.step(step_ms) != -1:
        pass


if __name__ == "__main__":
    main()