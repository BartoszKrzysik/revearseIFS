import pytest
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import random
from evolution.evolutionary_algorithm import EvolutionaryAlgorithm

class TestEvolutionaryAlgorithm:
    @pytest.fixture
    def setup(self):
        # Mock fitness evaluator
        fitness_eval = MagicMock()
        fitness_eval.compute.return_value = 0.8  # default fitness value

        # Mock IFS and IFSIndividual
        ifs = MagicMock()
        ifs.copy.return_value = ifs  # return self when copied

        # Mock individual
        individual = MagicMock()
        individual.fitness = None
        individual.ifs = ifs
        individual.copy.return_value = individual
        individual.crossover.return_value = (individual, individual)
        individual.mutate.return_value = individual

        # Create EA instance
        ea = EvolutionaryAlgorithm(
            fitness_evaluator=fitness_eval,
            population_size=10,
            elite_size=2,
            mutation_rate=0.1,
            mutation_scale=0.05
        )

        return {
            'ea': ea,
            'fitness_eval': fitness_eval,
            'ifs': ifs,
            'individual': individual
        }

    def test_initialization(self, setup):
        ea = setup['ea']

        assert ea.population_size == 10
        assert ea.elite_size == 2
        assert ea.mutation_rate == 0.1
        assert ea.mutation_scale == 0.05
        assert ea.fitness is setup['fitness_eval']

    def test_initialize_population_with_seed(self, setup):
        ea = setup['ea']
        ifs = setup['ifs']
        individual = setup['individual']

        with patch('__main__.IFSIndividual', return_value=individual):
            ea.initialize_population(ifs)

            assert len(ea.population) == 10
            assert ifs.copy.call_count == 10  # called for each individual
            assert individual.copy.call_count == 0  # not called when initializing

    def test_initialize_population_random(self, setup):
        ea = setup['ea']
        ifs = setup['ifs']
        individual = setup['individual']

        with patch('__main__.IFSIndividual', return_value=individual), \
                patch('__main__.IFS.random_functions', return_value=ifs):
            ea.initialize_population(ifs, num_functions=3)

            assert len(ea.population) == 10
            assert ifs.copy.call_count == 1  # only called for first individual
            assert individual.copy.call_count == 0

    def test_evolve_fitness_evaluation(self, setup):
        ea = setup['ea']
        fitness_eval = setup['fitness_eval']
        individual = setup['individual']

        # Setup population
        ea.population = [individual] * 10

        # Run evolution
        with patch('random.sample', return_value=[individual, individual]):
            best = ea.evolve(generations=1)

            # Check fitness was evaluated for each individual
            assert fitness_eval.compute.call_count == 10
            assert best is individual

    def test_evolve_selection_and_reproduction(self, setup):
        ea = setup['ea']
        individual = setup['individual']

        # Create population with varying fitness
        ea.population = []
        for i in range(10):
            ind = MagicMock()
            ind.fitness = i / 10  # fitness from 0 to 0.9
            ea.population.append(ind)

        # Mock random selection to return first two individuals
        with patch('random.sample', side_effect=lambda x, k: [x[0], x[1]]):
            best = ea.evolve(generations=1)

            # Check elite preservation
            assert len(ea.population) == 10
            assert ea.population[0].fitness == 0.9  # highest fitness preserved
            assert ea.population[1].fitness == 0.8  # second highest preserved

            # Check crossover and mutation were called
            assert ea.population[0].crossover.call_count == 0  # elites don't crossover
            assert ea.population[-1].mutate.call_count == 1  # new individuals get mutated

    def test_evolve_multiple_generations(self, setup):
        ea = setup['ea']
        individual = setup['individual']

        # Setup population
        ea.population = [individual] * 10

        # Run for 5 generations
        with patch('random.sample', return_value=[individual, individual]):
            best = ea.evolve(generations=5)

            # Fitness should be evaluated 5*10 times
            assert setup['fitness_eval'].compute.call_count == 50

    def test_evolve_return_best(self, setup):
        ea = setup['ea']

        # Create population with one clearly best individual
        best_ind = MagicMock()
        best_ind.fitness = 1.0
        other_ind = MagicMock()
        other_ind.fitness = 0.5

        ea.population = [best_ind] + [other_ind] * 9

        result = ea.evolve(generations=1)
        assert result is best_ind


if __name__ == "__main__":
    unittest.main()