"""Unit tests for trial recording and the ER fitness function (controllers/supervisorGA - ER/er_fitness.py)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

FITNESS_PATH = Path(__file__).resolve().parents[1] / "controllers" / "supervisorGA - ER" / "er_fitness.py"
FREE = [70.0] * 8          # proximity readings with no wall nearby
CONTACT = [1500.0] + [70.0] * 7


def load_fitness_module():
    spec = importlib.util.spec_from_file_location("er_fitness_under_test", FITNESS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def drive(fit, maze, path, prox=FREE, max_steps=None):
    """Feed a list of (x, z) positions into a TrialRecorder and return it."""
    recorder = fit.TrialRecorder(maze, max_steps=max_steps or fit.config.MAX_STEPS)
    for x, z in path:
        recorder.add_step(x, z, prox, 3.0, 3.0)
        if recorder.finished():
            break
    return recorder


def route(fit, turn_x, n_stem=200, n_arm=100):
    """Straight up the stem to the junction, then along an arm to turn_x."""
    stem = [(fit.STEM_CENTRE_X, z) for z in np.linspace(fit.START_Z, fit.JUNCTION_Z, n_stem)]
    arm = [(x, fit.JUNCTION_Z) for x in np.linspace(fit.STEM_CENTRE_X, turn_x, n_arm)]
    return stem + arm


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = load_fitness_module()

    def test_reward_zones_use_config_x_thresholds(self):
        self.assertEqual(self.fit.reward_zone(-0.35, -0.16), "left")
        self.assertEqual(self.fit.reward_zone(0.35, -0.16), "right")
        self.assertIsNone(self.fit.reward_zone(0.0, -0.16))
        self.assertIsNone(self.fit.reward_zone(0.0, 0.35))

    def test_correct_side_follows_the_task(self):
        self.assertEqual(self.fit.CORRECT_SIDE[self.fit.MAZE_A], "left")
        self.assertEqual(self.fit.CORRECT_SIDE[self.fit.MAZE_B], "right")


class OutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = load_fitness_module()

    def test_left_turn_solves_maze_a_and_is_wrong_in_maze_b(self):
        a = drive(self.fit, self.fit.MAZE_A, route(self.fit, -0.35))
        b = drive(self.fit, self.fit.MAZE_B, route(self.fit, -0.35))
        self.assertEqual(a.outcome, self.fit.SUCCESS)
        self.assertEqual(b.outcome, self.fit.WRONG_TURN)

    def test_trial_stops_at_first_zone_entry(self):
        recorder = drive(self.fit, self.fit.MAZE_B, route(self.fit, 0.40))
        self.assertTrue(recorder.finished())
        self.assertLess(recorder.positions[-1][0], 0.31)

    def test_timeout_when_no_zone_is_reached(self):
        path = [(self.fit.STEM_CENTRE_X, 0.35)] * 50
        recorder = drive(self.fit, self.fit.MAZE_A, path, max_steps=50)
        self.assertTrue(recorder.finished())
        self.assertEqual(recorder.outcome, self.fit.TIMEOUT)

    def test_stuck_detection(self):
        recorder = drive(self.fit, self.fit.MAZE_A, [(0.0, 0.3)] * (self.fit.STUCK_WINDOW_STEPS + 2))
        self.assertTrue(recorder.stuck())
        moving = drive(self.fit, self.fit.MAZE_A, route(self.fit, -0.2))
        self.assertFalse(moving.stuck())

    def test_collision_steps_and_events(self):
        recorder = self.fit.TrialRecorder(self.fit.MAZE_A)
        for prox in (FREE, CONTACT, CONTACT, FREE, CONTACT):
            recorder.add_step(0.0, 0.3, prox, 1.0, 1.0)
        summary = recorder.summary()
        self.assertEqual(summary["collision_steps"], 3)
        self.assertEqual(summary["collision_events"], 2)


class FitnessOrderingTests(unittest.TestCase):
    """The fitness must rank: correct turn > stopping at the junction > wrong turn."""

    @classmethod
    def setUpClass(cls):
        cls.fit = load_fitness_module()

    def fitness(self, maze, path, prox=FREE, max_steps=None):
        return self.fit.trial_fitness(drive(self.fit, maze, path, prox, max_steps).summary())

    def test_correct_turn_beats_stopping_beats_wrong_turn(self):
        stop_path = route(self.fit, self.fit.STEM_CENTRE_X, n_arm=1)
        correct = self.fitness(self.fit.MAZE_B, route(self.fit, 0.35))
        stopped = self.fitness(self.fit.MAZE_B, stop_path, max_steps=len(stop_path))
        wrong = self.fitness(self.fit.MAZE_B, route(self.fit, -0.35))
        self.assertGreater(correct, stopped)
        self.assertGreater(stopped, wrong)

    def test_faster_success_scores_higher(self):
        fast = self.fitness(self.fit.MAZE_A, route(self.fit, -0.35, n_stem=150))
        slow = self.fitness(self.fit.MAZE_A, route(self.fit, -0.35, n_stem=600))
        self.assertGreater(fast, slow)

    def test_wall_contact_is_penalised(self):
        clean = self.fitness(self.fit.MAZE_A, route(self.fit, -0.35))
        bumpy = self.fitness(self.fit.MAZE_A, route(self.fit, -0.35), prox=CONTACT)
        self.assertGreater(clean, bumpy)

    def test_fitness_never_exceeds_maximum(self):
        best = self.fitness(self.fit.MAZE_A, route(self.fit, -0.35, n_stem=2, n_arm=2))
        self.assertLessEqual(best, self.fit.MAX_TRIAL_FITNESS)


if __name__ == "__main__":
    unittest.main()
