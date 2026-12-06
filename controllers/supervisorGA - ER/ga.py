"""Genetic operators for the ER controller (Task 2.B).

Generational real-valued genetic algorithm with elitism:
    * parent selection   : tournament of TOURNAMENT_SIZE individuals drawn with
                           replacement from the whole population
    * crossover          : one-point crossover, applied with CROSSOVER_RATE %
    * mutation           : each gene mutated with MUTATION_RATE % probability by
                           adding N(0, MUTATION_STD), then clipped to [GENE_MIN, GENE_MAX]
    * survivor selection : the `elite` best individuals are copied unchanged, the
                           rest of the next generation is replaced by offspring

A population is a list of (genotype, fitness) tuples, as in the Lab 4 code.
Randomness comes from the `random` and `numpy.random` modules, which the
supervisor seeds once at the start of evolution.

Credits: adapted from the F20/21RO Lab 4 ga.py (tournament selection, centre
crossover and uniform mutation).  Drafted with the help of a generative AI
coding assistant; reviewed and tested by the group.
"""

import random

import numpy

CROSSOVER_RATE = 50      # % of offspring produced by crossover (the rest copy parent 1)
MUTATION_RATE = 5        # % chance that each gene of an offspring is mutated
MUTATION_STD = 0.2       # standard deviation of the Gaussian mutation step
TOURNAMENT_SIZE = 3      # individuals drawn per tournament
GENE_MIN, GENE_MAX = -1.0, 1.0


def create_random_population(population_size, genome_length):
    """Initial population: genes drawn uniformly from [GENE_MIN, GENE_MAX]."""
    return [numpy.random.uniform(GENE_MIN, GENE_MAX, genome_length) for _ in range(population_size)]


def population_reproduce(genotypes, elite):
    """Create the next generation from a list of (genotype, fitness) tuples."""
    ranked = rankPopulation(list(genotypes))[::-1]          # highest fitness first
    new_population = [numpy.array(ranked[i][0], dtype=float) for i in range(min(elite, len(ranked)))]
    while len(new_population) < len(genotypes):
        parent1 = selectParent(genotypes)
        parent2 = selectParent(genotypes)
        if random.randint(1, 100) <= CROSSOVER_RATE:
            child = crossover(parent1, parent2)
        else:
            child = list(parent1[0])
        new_population.append(numpy.array(mutation(child), dtype=float))
    return new_population


def rankPopulation(genotypes):
    """Sort (in place) from lowest to highest fitness and return the list."""
    genotypes.sort(key=lambda item: item[1])
    return genotypes


def getBestGenotype(genotypes):
    return max(genotypes, key=lambda item: item[1])


def getAverageGenotype(genotypes):
    """Mean fitness of the population."""
    return sum(item[1] for item in genotypes) / len(genotypes)


def selectParent(genotypes):
    """Tournament selection: best of TOURNAMENT_SIZE random draws (with replacement)."""
    group = [random.choice(genotypes) for _ in range(TOURNAMENT_SIZE)]
    return rankPopulation(group)[-1]


def crossover(parent1, parent2):
    """One-point crossover: genes before a random cut from parent 1, the rest from parent 2."""
    genes1, genes2 = parent1[0], parent2[0]
    cut = random.randint(1, len(genes1) - 1)
    return list(genes1[:cut]) + list(genes2[cut:])


def mutation(child, mutation_rate=None):
    """Gaussian creep mutation applied gene by gene, clipped to the gene range."""
    rate = MUTATION_RATE if mutation_rate is None else mutation_rate
    after_mutation = []
    for gene in child:
        if random.randint(1, 100) <= rate:
            gene = gene + numpy.random.normal(0.0, MUTATION_STD)
            gene = min(GENE_MAX, max(GENE_MIN, gene))
        after_mutation.append(float(gene))
    return after_mutation
