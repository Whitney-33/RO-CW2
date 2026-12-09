"""Unit tests for the BBR subsumption logic (no Webots needed).

Run from the repository root:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "controllers", "bbr_controller"))

import bbr_behaviours as bbr  # noqa: E402

WHITE = [850.0, 850.0, 850.0]
BLACK = [300.0, 300.0, 300.0]
# centred in the stem: both side walls about 1.6 cm away, nothing ahead
CORRIDOR = [65.0, 150.0, 300.0, 66.0, 66.0, 300.0, 150.0, 65.0]
# T-junction: side walls have ended, top wall still far
OPEN = [70.0, 66.0, 66.0, 66.0, 66.0, 66.0, 66.0, 70.0]
# wall straight ahead, slightly more on the left
WALL_AHEAD = [600.0, 120.0, 70.0, 66.0, 66.0, 70.0, 160.0, 700.0]


class TestPerception(unittest.TestCase):
    def test_black_needs_two_dark_sensors(self):
        self.assertTrue(bbr.floor_is_black(BLACK))
        self.assertTrue(bbr.floor_is_black([300.0, 300.0, 850.0]))
        self.assertFalse(bbr.floor_is_black([300.0, 850.0, 850.0]))
        self.assertFalse(bbr.floor_is_black(WHITE))


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.ctl = bbr.BBRController()

    def test_default_layer_is_follow_left(self):
        _, _, layer = self.ctl.step(WHITE, CORRIDOR)
        self.assertEqual(layer, bbr.FOLLOW_LEFT)

    def test_black_floor_releases_follow_right(self):
        _, _, layer = self.ctl.step(BLACK, CORRIDOR)
        self.assertEqual(layer, bbr.FOLLOW_RIGHT)

    def test_follow_right_persists_after_marker(self):
        self.ctl.step(BLACK, CORRIDOR)
        for _ in range(50):
            _, _, layer = self.ctl.step(WHITE, CORRIDOR)
        self.assertEqual(layer, bbr.FOLLOW_RIGHT)

    def test_reset_returns_control_to_layer0(self):
        self.ctl.step(BLACK, CORRIDOR)
        self.ctl.reset()
        _, _, layer = self.ctl.step(WHITE, CORRIDOR)
        self.assertEqual(layer, bbr.FOLLOW_LEFT)

    def test_avoid_suppresses_both_followers(self):
        _, _, layer = self.ctl.step(WHITE, WALL_AHEAD)
        self.assertEqual(layer, bbr.AVOID)
        self.ctl.step(BLACK, CORRIDOR)
        _, _, layer = self.ctl.step(WHITE, WALL_AHEAD)
        self.assertEqual(layer, bbr.AVOID)

    def test_avoid_rotates_away_from_obstacle(self):
        v_l, v_r = bbr.avoid(WALL_AHEAD)          # more on the left -> rotate right
        self.assertGreater(v_l, 0.0)
        self.assertLess(v_r, 0.0)


class TestEmergentTurn(unittest.TestCase):
    """At the junction both side walls end. The turn comes from the follower in control."""

    def test_left_follower_arcs_left_when_its_wall_ends(self):
        v_l, v_r = bbr.follow_wall(OPEN, "left")
        self.assertGreater(v_r, v_l)
        self.assertGreater(v_l, 0.0)               # an arc, not a spin

    def test_right_follower_arcs_right_when_its_wall_ends(self):
        v_l, v_r = bbr.follow_wall(OPEN, "right")
        self.assertGreater(v_l, v_r)
        self.assertGreater(v_r, 0.0)

    def test_follower_steers_away_when_too_close(self):
        close_left = [65.0, 150.0, 200.0, 66.0, 66.0, 900.0, 300.0, 65.0]
        v_l, v_r = bbr.follow_wall(close_left, "left")
        self.assertGreater(v_l, v_r)

    def test_wheel_speeds_within_limit(self):
        for prox in (CORRIDOR, OPEN, WALL_AHEAD):
            for side in ("left", "right"):
                for v in bbr.follow_wall(prox, side):
                    self.assertLessEqual(abs(v), bbr.config.MAX_WHEEL_SPEED + 1e-9)


if __name__ == "__main__":
    unittest.main()
