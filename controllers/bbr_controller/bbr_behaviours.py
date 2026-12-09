"""Task 1 -- Behaviour-Based Robotics (BBR): a subsumption architecture for the memory T-maze.

This module has NO Webots dependency, so it can be unit-tested with plain Python
(`python -m unittest discover -s tests`). `bbr_controller.py` calls
`BBRController.step(ground, proximity)` once per control step.

Architecture (three layers of competence; a higher layer, when active,
SUPPRESSES the motor output of every layer below it)
----------------------------------------------------------------------------
    Layer 2  AVOID          front IR sensors see a wall close ahead
                            -> rotate in place away from it                  (reflex, stateless)
    Layer 1  FOLLOW-RIGHT   RELEASED by the black floor (ground sensors);
                            once released it stays engaged
                            (behaviour persistence)                          (follows right wall)
    Layer 0  FOLLOW-LEFT    default competence, always ready                 (follows left wall)

Why there is no memory variable such as `saw_black`
----------------------------------------------------
* Nothing in the code records "a black marker was seen" and nothing at the
  junction asks which way to turn. There is no junction detector at all.
* The only persistent thing is which *behaviour* is in control: when the floor
  turns black, layer 1 is released and keeps control of the wheels
  (behaviour persistence, allowed by the brief).
* Being in control, layer 1 drives the robot across to the right wall of the
  stem and keeps following it. At the T-junction the followed wall ends, so a
  right-wall follower arcs right and a left-wall follower arcs left. The turn
  emerges from the behaviour interacting with the maze geometry; it is never
  computed from a stored cue.

Sensor layout (e-puck): ps0 front-right, ps1 right-diagonal, ps2 right side,
ps3 rear-right, ps4 rear-left, ps5 left side, ps6 left-diagonal, ps7 front-left.
gs0..gs2: downward ground sensors (white floor ~850, black marker ~300).
Raw IR values: ~65 nothing sensed, ~300 wall about 1.6 cm away,
~600 about 0.7 cm, >= 1000 contact (config.COLLISION_THRESHOLD).

The initial parameter values were chosen from raw readings logged in this world in
Webots R2023b (results/nr_navigation_*_baseline.csv). They must be confirmed in Webots.
"""

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402

# ----------------------------------------------------------------- layer names (for logs and plots)
FOLLOW_LEFT = "L0_follow_left"
FOLLOW_RIGHT = "L1_follow_right"
AVOID = "L2_avoid"
LAYER_CODES = {FOLLOW_LEFT: 0, FOLLOW_RIGHT: 1, AVOID: 2}

# ----------------------------------------------------------------- parameters
BASE_SPEED = 2.8          # rad/s straight-line wheel speed (limit: config.MAX_WHEEL_SPEED = 3.0)

# Wall following (layers 0 and 1)
WALL_TARGET = 380.0       # side-sensor value to hold (about 1.3 cm from the wall)
DIAG_NOMINAL = 160.0      # diagonal-sensor value when driving parallel to the wall at WALL_TARGET
KP_SIDE = 0.0035          # steering (rad/s) per unit of side-sensor error (distance term)
KD_DIAG = 0.0050          # steering per unit of diagonal error (angle term: damps zig-zag,
                          # and its drop at the end of a wall starts the corner early)
MAX_STEER = 1.5           # rad/s, limit on the steering term
SLOW_IN_TURN = 0.4        # forward speed given up per rad/s of steering
WALL_LOST = 150.0         # side AND diagonal below this: the followed wall has ended
CORNER_STEER = 1.15       # rad/s, steering while rounding the end of the followed wall

# Release of layer 1 (black floor)
CUE_MIN_SENSORS = 2       # >= 2 of 3 ground sensors below config.BLACK_MARKER_THRESHOLD

# Avoid (layer 2)
FRONT_LIMIT = 300.0       # ps0 or ps7 above this: wall about 1.5 cm straight ahead
AVOID_SPEED = 2.0         # rad/s, rotation in place


def _clip(value, low, high):
    return max(low, min(high, value))


def floor_is_black(ground):
    """Perception: True when at least CUE_MIN_SENSORS ground sensors see the black marker."""
    dark = sum(1 for g in ground if g < config.BLACK_MARKER_THRESHOLD)
    return dark >= CUE_MIN_SENSORS


def follow_wall(prox, side):
    """Wall-following behaviour for side 'left' or 'right' -> (v_left, v_right).

    `toward` > 0 turns the robot towards the followed wall:
      * distance term: the side sensor keeps the gap near WALL_TARGET;
      * angle term: the diagonal sensor rises when the robot points towards the
        wall and falls when it points away, so it damps the zig-zag;
      * when side and diagonal both lose the wall, the wall has ended: the robot
        arcs round its end (CORNER_STEER). At the T-junction this arc IS the turn.
    """
    if side == "left":
        side_val, diag_val = prox[5], prox[6]
    else:
        side_val, diag_val = prox[2], prox[1]

    if side_val < WALL_LOST and diag_val < WALL_LOST:
        toward = CORNER_STEER
    else:
        toward = KP_SIDE * (WALL_TARGET - side_val) + KD_DIAG * (DIAG_NOMINAL - diag_val)
        toward = _clip(toward, -MAX_STEER, MAX_STEER)

    base = BASE_SPEED - SLOW_IN_TURN * abs(toward)
    base = min(base, config.MAX_WHEEL_SPEED - abs(toward))   # keep the full steering difference
    if side == "left":      # towards the left wall = right wheel faster
        return base - toward, base + toward
    return base + toward, base - toward


def avoid(prox):
    """Reflex: rotate in place away from the side whose front sensors are more active."""
    left_front = prox[7] + prox[6]
    right_front = prox[0] + prox[1]
    if right_front > left_front:
        return -AVOID_SPEED, AVOID_SPEED      # obstacle more to the right -> rotate left
    return AVOID_SPEED, -AVOID_SPEED          # obstacle more to the left  -> rotate right


class BBRController:
    """Subsumption arbiter.

    `follow_right_engaged` is the persistence of the layer-1 behaviour (is layer 1
    currently in control?). It is switched on only by the environment (black floor)
    and is never read by any turning rule: the turn at the junction comes from
    `follow_wall` meeting the end of the wall it is following.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Start of a trial: only the default layer 0 is in control."""
        self.follow_right_engaged = False

    def step(self, ground, prox):
        """One control step -> (v_left, v_right, active_layer_name)."""
        # Layer 1 release: the black floor engages right-wall following (it then persists)
        if floor_is_black(ground):
            self.follow_right_engaged = True

        # Layer 2 AVOID suppresses everything below it
        if max(prox[0], prox[7]) > FRONT_LIMIT:
            v_l, v_r = avoid(prox)
            return v_l, v_r, AVOID

        # Layer 1 FOLLOW-RIGHT suppresses layer 0 while engaged
        if self.follow_right_engaged:
            v_l, v_r = follow_wall(prox, "right")
            return v_l, v_r, FOLLOW_RIGHT

        # Layer 0 FOLLOW-LEFT (default)
        v_l, v_r = follow_wall(prox, "left")
        return v_l, v_r, FOLLOW_LEFT
