"""Unit tests for the completed ER genetic algorithm (controllers/supervisorGA - ER/ga.py).

Run from the project root:  python -m unittest discover tests
"""

import importlib.util
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy

GA_PATH = Path(__file__).resolve().parents[1] / "controllers" / "supervisorGA - ER" / "ga.py"


def load_ga():
    spec = importlib.util.spec_from_file_location("er_ga_under_test", GA_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TournamentSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ga = load_ga()

    def test_middle_individual_can_be_selected(self):
        population = [([0], 1.0), ([1], 10.0), ([2], 2.0)]
        # Always draw the second available choice: it must be the middle member.
        with patch.object(random, "choice", side_effect=lambda choices: choices[1]):
            parent = self.ga.selectParent(population)
        self.assertIs(parent, population[1])

    def test_tournament_draws_configured_number_of_candidates(self):
        population = [([0], 1.0), ([1], 2.0)]
        with patch.object(random, "choice", side_effect=lambda choices: choices[0]) as draw:
            self.ga.selectParent(population)
        self.assertEqual(draw.call_count, self.ga.TOURNAMENT_SIZE)

    def test_returns_highest_fitness_among_sampled_candidates(self):
        population = [([0], 1.0), ([1], 9.0), ([2], 4.0), ([3], 100.0)]
        indices = iter([0, 2, 1, 0, 2])
        with patch.object(random, "choice", side_effect=lambda choices: choices[next(indices)]):
            parent = self.ga.selectParent(population)
        self.assertIs(parent, population[1])


class FitnessAndMutationTests(unittest.TestCase):
    def setUp(self):
        self.ga = load_ga()

    def test_average_includes_every_individual(self):
        population = [([0], 2.0), ([1], 4.0), ([2], 6.0)]
        self.assertEqual(self.ga.getAverageGenotype(population), 4.0)

    def test_average_of_single_individual(self):
        self.assertEqual(self.ga.getAverageGenotype([([0], 6.0)]), 6.0)

    def test_best_genotype_does_not_reorder_population(self):
        population = [([0], 2.0), ([1], 9.0), ([2], 4.0)]
        self.assertIs(self.ga.getBestGenotype(population), population[1])
        self.assertEqual([f for _, f in population], [2.0, 9.0, 4.0])

    def test_mutation_percentages_include_the_boundary(self):
        for percentage in (0, 1, 50, 100):
            with self.subTest(percentage=percentage):
                # Exercise each equally likely integer draw once; every mutation adds +0.5.
                with patch.object(random, "randint", side_effect=range(1, 101)), patch.object(
                    self.ga.numpy.random, "normal", return_value=0.5
                ):
                    mutated = self.ga.mutation([0.0] * 100, mutation_rate=percentage)
                self.assertEqual(mutated.count(0.5), percentage)
                self.assertEqual(mutated.count(0.0), 100 - percentage)

    def test_mutation_clips_to_gene_range(self):
        with patch.object(random, "randint", return_value=1), patch.object(
            self.ga.numpy.random, "normal", return_value=5.0
        ):
            mutated = self.ga.mutation([0.9, -0.9], mutation_rate=100)
        self.assertEqual(mutated, [self.ga.GENE_MAX, self.ga.GENE_MAX])


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.ga = load_ga()
        random.seed(0)
        numpy.random.seed(0)

    def test_crossover_takes_a_prefix_from_each_parent(self):
        parent1 = (numpy.zeros(10), 1.0)
        parent2 = (numpy.ones(10), 1.0)
        for _ in range(20):
            child = self.ga.crossover(parent1, parent2)
            cut = child.index(1.0)
            self.assertTrue(1 <= cut <= 9)
            self.assertEqual(child, [0.0] * cut + [1.0] * (10 - cut))

    def test_reproduce_keeps_size_elites_and_gene_range(self):
        population = [(numpy.full(8, i / 10.0), float(i)) for i in range(10)]
        new_population = self.ga.population_reproduce(population, elite=2)
        self.assertEqual(len(new_population), len(population))
        numpy.testing.assert_array_equal(new_population[0], population[9][0])
        numpy.testing.assert_array_equal(new_population[1], population[8][0])
        for genotype in new_population:
            self.assertEqual(len(genotype), 8)
            self.assertTrue(numpy.all(genotype >= self.ga.GENE_MIN))
            self.assertTrue(numpy.all(genotype <= self.ga.GENE_MAX))
        # The input population must not be reordered (it is still used for logging).
        self.assertEqual([f for _, f in population], [float(i) for i in range(10)])

    def test_random_population_shape_and_range(self):
        population = self.ga.create_random_population(7, 5)
        self.assertEqual(len(population), 7)
        for genotype in population:
            self.assertEqual(genotype.shape, (5,))
            self.assertTrue(numpy.all(numpy.abs(genotype) <= 1.0))


if __name__ == "__main__":
    unittest.main()
