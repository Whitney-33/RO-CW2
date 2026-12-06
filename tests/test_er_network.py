"""Unit tests for the ER Elman network and sensor encoding (controllers/epuck_python - ER/elman_network.py)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

NETWORK_PATH = Path(__file__).resolve().parents[1] / "controllers" / "epuck_python - ER" / "elman_network.py"
BEST_PATH = Path(__file__).resolve().parents[1] / "controllers" / "supervisorGA - ER" / "Best.npy"


def load_network_module():
    spec = importlib.util.spec_from_file_location("er_network_under_test", NETWORK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network_module()

    def test_ground_darkness_is_zero_on_white_and_one_on_black(self):
        darkness = self.net.encode_ground([840.0, 300.0, 570.0])
        np.testing.assert_allclose(darkness, [0.0, 1.0, 0.5])

    def test_encoding_is_clipped_to_unit_range(self):
        inputs = self.net.encode_inputs([1000.0, 100.0, 840.0], [0.0, 4095.0] + [70.0] * 6)
        self.assertEqual(inputs.shape, (self.net.N_INPUTS,))
        self.assertTrue(np.all((inputs >= 0.0) & (inputs <= 1.0)))
        self.assertEqual(inputs[3], 0.0)
        self.assertEqual(inputs[4], 1.0)


class ElmanNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_network_module()

    def make_network(self, seed=0):
        network = self.net.ElmanNetwork()
        genes = np.random.default_rng(seed).uniform(-1, 1, network.genome_length)
        network.set_genome(genes)
        return network

    def test_genome_length_matches_layer_sizes(self):
        n_in, n_hid, n_out = self.net.N_INPUTS, self.net.N_HIDDEN, self.net.N_OUTPUTS
        expected = (n_in + 1) * n_hid + n_hid * n_hid + (n_hid + 1) * n_out
        self.assertEqual(self.net.ElmanNetwork().genome_length, expected)

    def test_wrong_genome_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.net.ElmanNetwork().set_genome(np.zeros(3))

    def test_outputs_are_bounded(self):
        network = self.make_network()
        for value in (0.0, 0.5, 1.0):
            output = network.step(np.full(self.net.N_INPUTS, value))
            self.assertEqual(output.shape, (self.net.N_OUTPUTS,))
            self.assertTrue(np.all(np.abs(output) < 1.0))

    def test_reset_restores_identical_behaviour(self):
        network = self.make_network(seed=3)
        sequence = np.random.default_rng(1).uniform(0, 1, (20, self.net.N_INPUTS))
        first = [network.step(x) for x in sequence]
        network.reset()
        second = [network.step(x) for x in sequence]
        np.testing.assert_allclose(first, second)

    def test_hidden_state_carries_information_over_time(self):
        """With memory, the same input gives different outputs after different histories."""
        network = self.make_network(seed=5)
        quiet = np.zeros(self.net.N_INPUTS)
        cue = quiet.copy()
        cue[:3] = 1.0
        network.reset()
        for _ in range(10):
            network.step(cue)
        after_cue = network.step(quiet)
        network.reset()
        for _ in range(10):
            network.step(quiet)
        after_quiet = network.step(quiet)
        self.assertFalse(np.allclose(after_cue, after_quiet))

    def test_memory_lesion_removes_history_dependence(self):
        network = self.make_network(seed=5)
        quiet = np.zeros(self.net.N_INPUTS)
        cue = quiet.copy()
        cue[:3] = 1.0
        network.reset()
        for _ in range(10):
            network.step(cue, use_memory=False)
        after_cue = network.step(quiet, use_memory=False)
        network.reset()
        after_reset = network.step(quiet, use_memory=False)
        np.testing.assert_allclose(after_cue, after_reset)

    def test_saved_champion_fits_the_network(self):
        if not BEST_PATH.exists():
            self.skipTest("Best.npy not present")
        genotype = np.load(BEST_PATH)
        network = self.net.ElmanNetwork()
        network.set_genome(genotype)
        self.assertTrue(np.all(np.abs(genotype) <= 1.0))


if __name__ == "__main__":
    unittest.main()
