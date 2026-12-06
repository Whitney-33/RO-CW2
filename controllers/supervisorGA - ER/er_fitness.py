"""T-maze geometry, per-trial metrics and the ER fitness function (Task 2.B).

No Webots dependency: the supervisor feeds one sample per control step
(true position from the Supervisor API + the sensor values and wheel speeds the
robot reported) into a TrialRecorder, then calls trial_fitness().

Coordinates follow the world file (coordinateSystem "NUE"): the floor is the
x-z plane, the robot starts at z = +0.35 and drives towards -z.  Facing -z,
"left" is -x and "right" is +x.

Geometry taken from worlds/e-puck_Robotics_TMaze_Webots2023.wbt:
    stem corridor        x in [-0.045, 0.062]  (centre line x = 0.0085)
    horizontal corridor  z in [-0.212, -0.107]  (centre line z = -0.16)
    arms                 x from -0.418 (left end) to +0.422 (right end)
The reward zones use the x thresholds of config.py.  config.REWARD_Z_MAX
(-0.24) lies inside the wall above the horizontal corridor (z in [-0.272, -0.212]),
so a robot centre can never satisfy z <= -0.24; only the x thresholds are used.
They are unambiguous because only the two arms extend beyond |x| > 0.11.

Drafted with the help of a generative AI coding assistant; reviewed and tested
by the group.
"""

import math
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402

# ----------------------------------------------------------------- geometry
START_Z = 0.35
JUNCTION_Z = -0.16
ARM_ENTRY_Z = -0.10            # robot centre past this line = inside the horizontal corridor
STEM_CENTRE_X = 0.0085
LEFT_ZONE_X = config.REWARD_A_X_MAX     # -0.30
RIGHT_ZONE_X = config.REWARD_B_X_MIN    # +0.30

MAZE_A = "maze_A"              # no marker -> correct turn is LEFT
MAZE_B = "maze_B"              # black marker -> correct turn is RIGHT
CORRECT_SIDE = {MAZE_A: "left", MAZE_B: "right"}

SUCCESS, WRONG_TURN, TIMEOUT = "success", "wrong_turn", "timeout"

# ----------------------------------------------------------------- fitness weights
STEM_WEIGHT = 1.0          # reward for driving up the stem to the junction
ARM_WEIGHT = 1.0           # reward for progress along the correct arm
SUCCESS_BONUS = 2.0        # reaching the correct reward zone
SPEED_BONUS = 1.0          # scaled by the unused fraction of the trial time
WRONG_ARM_PENALTY = 2.0    # scaled by progress along the wrong arm (1 at the wrong zone)
TIMEOUT_PENALTY = 0.5      # no reward zone reached within the trial limit
COLLISION_PENALTY = 2.0    # scaled by the fraction of steps in wall contact
MAX_TRIAL_FITNESS = STEM_WEIGHT + ARM_WEIGHT + SUCCESS_BONUS + SPEED_BONUS

# ----------------------------------------------------------------- early stopping (training only)
STUCK_WINDOW_STEPS = 94        # ~3 s
STUCK_MIN_DISPLACEMENT = 0.01  # m
STAGNATION_WINDOW_STEPS = 470  # ~15 s
STAGNATION_MIN_PROGRESS = 0.02


def reward_zone(x, z=None):
    """Return 'left', 'right' or None for a robot centre position (z is not needed)."""
    if x <= LEFT_ZONE_X:
        return "left"
    if x >= RIGHT_ZONE_X:
        return "right"
    return None


def _clip01(value):
    return max(0.0, min(1.0, value))


class TrialRecorder:
    """Accumulates one trial and classifies its outcome."""

    def __init__(self, maze, max_steps=config.MAX_STEPS):
        if maze not in CORRECT_SIDE:
            raise ValueError(f"unknown maze {maze!r}")
        self.maze = maze
        self.max_steps = max_steps
        self.dt = config.TIME_STEP / 1000.0
        self.steps = 0
        self.positions = []
        self.min_z = START_Z
        self.min_arm_x = STEM_CENTRE_X
        self.max_arm_x = STEM_CENTRE_X
        self.collision_steps = 0
        self.collision_events = 0
        self._in_collision = False
        self.path_length = 0.0
        self.wheel_effort = 0.0
        self.zone = None
        self.progress_history = []

    # ---------------------------------------------------------------- update
    def add_step(self, x, z, prox_values, v_l, v_r):
        """Record one control step; returns the reward zone entered at this step (or None)."""
        if self.positions:
            px, pz = self.positions[-1]
            self.path_length += math.hypot(x - px, z - pz)
        self.positions.append((x, z))
        self.steps += 1

        self.min_z = min(self.min_z, z)
        if z < ARM_ENTRY_Z:
            self.min_arm_x = min(self.min_arm_x, x)
            self.max_arm_x = max(self.max_arm_x, x)

        in_collision = max(prox_values) >= config.COLLISION_THRESHOLD
        self.collision_steps += int(in_collision)
        self.collision_events += int(in_collision and not self._in_collision)
        self._in_collision = in_collision
        self.wheel_effort += (abs(v_l) + abs(v_r)) * self.dt
        self.progress_history.append(self.stem_progress + max(self.left_progress, self.right_progress))

        if self.zone is None:
            self.zone = reward_zone(x, z)
        return self.zone

    # ---------------------------------------------------------------- progress measures
    @property
    def stem_progress(self):
        return _clip01((START_Z - self.min_z) / (START_Z - JUNCTION_Z))

    @property
    def left_progress(self):
        return _clip01((STEM_CENTRE_X - self.min_arm_x) / (STEM_CENTRE_X - LEFT_ZONE_X))

    @property
    def right_progress(self):
        return _clip01((self.max_arm_x - STEM_CENTRE_X) / (RIGHT_ZONE_X - STEM_CENTRE_X))

    # ---------------------------------------------------------------- termination
    def finished(self):
        return self.zone is not None or self.steps >= self.max_steps

    def stuck(self):
        """True if the robot moved less than STUCK_MIN_DISPLACEMENT over the last ~3 s."""
        if self.steps <= STUCK_WINDOW_STEPS:
            return False
        x0, z0 = self.positions[-STUCK_WINDOW_STEPS - 1]
        x1, z1 = self.positions[-1]
        return math.hypot(x1 - x0, z1 - z0) < STUCK_MIN_DISPLACEMENT

    def stagnating(self):
        """True if maze progress has not improved over the last ~15 s."""
        if self.steps <= STAGNATION_WINDOW_STEPS:
            return False
        before = self.progress_history[-STAGNATION_WINDOW_STEPS - 1]
        return self.progress_history[-1] - before < STAGNATION_MIN_PROGRESS

    # ---------------------------------------------------------------- results
    @property
    def outcome(self):
        if self.zone is None:
            return TIMEOUT
        return SUCCESS if self.zone == CORRECT_SIDE[self.maze] else WRONG_TURN

    def summary(self):
        correct_left = CORRECT_SIDE[self.maze] == "left"
        return {
            "maze": self.maze,
            "outcome": self.outcome,
            "success": int(self.outcome == SUCCESS),
            "wrong_turn": int(self.outcome == WRONG_TURN),
            "steps": self.steps,
            "time_s": round(self.steps * self.dt, 3),
            "collision_steps": self.collision_steps,
            "collision_events": self.collision_events,
            "collision_fraction": round(self.collision_steps / max(1, self.steps), 4),
            "path_length_m": round(self.path_length, 4),
            "wheel_effort_rad": round(self.wheel_effort, 3),
            "stem_progress": round(self.stem_progress, 4),
            "correct_arm_progress": round(self.left_progress if correct_left else self.right_progress, 4),
            "wrong_arm_progress": round(self.right_progress if correct_left else self.left_progress, 4),
            "final_x": round(self.positions[-1][0], 4) if self.positions else None,
            "final_z": round(self.positions[-1][1], 4) if self.positions else None,
        }


def trial_fitness(summary, max_steps=config.MAX_STEPS):
    """Fitness of one trial from TrialRecorder.summary() (higher is better)."""
    fitness = STEM_WEIGHT * summary["stem_progress"]
    fitness += ARM_WEIGHT * summary["correct_arm_progress"]
    fitness -= WRONG_ARM_PENALTY * summary["wrong_arm_progress"]
    fitness -= COLLISION_PENALTY * summary["collision_fraction"]
    if summary["outcome"] == SUCCESS:
        fitness += SUCCESS_BONUS + SPEED_BONUS * (1.0 - summary["steps"] / max_steps)
    elif summary["outcome"] == TIMEOUT:
        fitness -= TIMEOUT_PENALTY
    return fitness
