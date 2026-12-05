import os
import csv
import math
import numpy as np
import config

# e-puck physical constants for fallback odometry (meters)
WHEEL_RADIUS = 0.0205
AXLE_LENGTH = 0.052


def clamp_wheel_speeds(v_l, v_r):
    """Clamp left and right wheel velocities to [-MAX_WHEEL_SPEED, MAX_WHEEL_SPEED]."""
    max_v = config.MAX_WHEEL_SPEED
    v_l = max(-max_v, min(max_v, float(v_l)))
    v_r = max(-max_v, min(max_v, float(v_r)))
    return v_l, v_r


def apply_sensor_noise(ground_vals, prox_vals, rng=None):
    """Add Gaussian noise to sensor readings if perturbation is enabled."""
    if not config.PERTURBATION_ENABLED:
        return list(ground_vals), list(prox_vals)

    if rng is None:
        rng = np.random.default_rng(config.RANDOM_SEED)

    noisy_ground = np.array(ground_vals, dtype=float) + rng.normal(
        0.0, config.GROUND_NOISE_STD, size=len(ground_vals)
    )
    noisy_prox = np.array(prox_vals, dtype=float) + rng.normal(
        0.0, config.PROX_NOISE_STD, size=len(prox_vals)
    )
    # Keep sensor readings non-negative
    noisy_ground = np.clip(noisy_ground, 0.0, None).tolist()
    noisy_prox = np.clip(noisy_prox, 0.0, None).tolist()
    return noisy_ground, noisy_prox


class EvalLogger:
    """Logs step-by-step robot telemetry to CSV for fair evaluation (Task 4)."""

    def __init__(self, controller_name, maze_name, trial_id=1):
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        noise_tag = "noisy" if config.PERTURBATION_ENABLED else "clean"
        filename = f"{controller_name}_{maze_name}_{noise_tag}_trial{trial_id}.csv"
        self.filepath = os.path.join(config.RESULTS_DIR, filename)

        self.file = open(self.filepath, mode="w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)

        # Write CSV header (17 columns)
        self.writer.writerow([
            "step", "x", "y",
            "gs0", "gs1", "gs2",
            "ps0", "ps1", "ps2", "ps3", "ps4", "ps5", "ps6", "ps7",
            "v_l", "v_r", "collision"
        ])

        # Fallback odometry state (used only when Supervisor coordinates are not provided)
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._odom_theta = 0.0
        self._dt = config.TIME_STEP / 1000.0

    def _update_odometry(self, v_l, v_r):
        """Estimate relative 2D position from wheel velocities (no GPS required)."""
        v = WHEEL_RADIUS * (v_l + v_r) / 2.0
        omega = WHEEL_RADIUS * (v_r - v_l) / AXLE_LENGTH
        self._odom_x += v * math.cos(self._odom_theta) * self._dt
        self._odom_y += v * math.sin(self._odom_theta) * self._dt
        self._odom_theta += omega * self._dt
        return self._odom_x, self._odom_y

    def log_step(self, step, ground_vals, prox_vals, v_l, v_r, x=None, y=None):
        """
        Record one simulation step.
        Pass Supervisor ground-truth (x, z) as (x, y) when available;
        otherwise, wheel odometry is used automatically.
        """
        if x is None or y is None:
            x, y = self._update_odometry(v_l, v_r)

        collision = 1 if max(prox_vals) >= config.COLLISION_THRESHOLD else 0

        gs = (list(ground_vals) + [0.0] * 3)[:3]
        ps = (list(prox_vals) + [0.0] * 8)[:8]

        row = [
            step, round(x, 4), round(y, 4),
            *[round(g, 2) for g in gs],
            *[round(p, 2) for p in ps],
            round(v_l, 4), round(v_r, 4),
            collision
        ]
        self.writer.writerow(row)

    def close(self):
        """Close the CSV file safely at the end of a trial."""
        if self.file and not self.file.closed:
            self.file.close()


# Self-test block: run `python eval_logger.py` to verify setup
if __name__ == "__main__":
    print("Running self-test for config.py and eval_logger.py...")

    # 1. Test wheel speed clamping
    vl, vr = clamp_wheel_speeds(9.9, -9.9)
    assert vl == config.MAX_WHEEL_SPEED and vr == -config.MAX_WHEEL_SPEED
    print(f"[PASS] Wheel clamping: (9.9, -9.9) -> ({vl}, {vr})")

    # 2. Test clean CSV logging and collision detection
    config.PERTURBATION_ENABLED = False
    logger = EvalLogger("test_ctrl", "maze_A", trial_id=0)
    rng = np.random.default_rng(config.RANDOM_SEED)

    g1, p1 = apply_sensor_noise([850, 850, 850], [75] * 8, rng)
    assert g1 == [850, 850, 850]
    logger.log_step(1, g1, p1, 2.0, 2.0)

    # Simulate a wall collision (ps0 = 1200 >= 1000.0)
    logger.log_step(2, [300, 300, 300], [1200, 75, 75, 75, 75, 75, 75, 75], 3.0, -3.0)
    logger.close()

    with open(logger.filepath, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3 and len(rows[0]) == 17
    assert rows[1][-1] == "0" and rows[2][-1] == "1"
    print(f"[PASS] CSV logging & collision check: {logger.filepath}")

    # 3. Test noise injection
    config.PERTURBATION_ENABLED = True
    g_noisy, _ = apply_sensor_noise([850, 850, 850], [75] * 8, rng)
    assert g_noisy != [850, 850, 850]
    print(f"[PASS] Noise injection: [850, 850, 850] -> {[round(v, 1) for v in g_noisy]}")

    print("\nAll checks passed! Remove the test CSV before sharing with teammates.")