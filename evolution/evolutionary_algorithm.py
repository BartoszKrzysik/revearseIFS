import random
import numpy as np
from ifs.ifs_system import IFS
from evolution.individual import IFSIndividual
from typing import List


class EvolutionaryAlgorithm:
    def __init__(self, fitness_evaluator, population_size=50,
                 elite_size=5, mutation_rate=0.1, mutation_scale=0.05):
        """
        Initialize evolutionary algorithm.

        Args:
            fitness_evaluator: WeightedFitness instance
            population_size: Number of individuals in population
            elite_size: Number of top individuals preserved each generation
            mutation_rate: Probability of mutation per coefficient
            mutation_scale: Magnitude of mutations
        """
        self.fitness = fitness_evaluator
        self.population_size = population_size
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale

    def initialize_population(self, initial_ifs, num_functions=None):
        """
        Create initial population from an IFS seed.

        Args:
            initial_ifs: IFS object to seed population
            num_functions: Optional number of functions (if creating random variants)
        """
        self.population = []

        # Add the initial IFS
        self.population.append(IFSIndividual(initial_ifs.copy()))

        # Add random variants
        for _ in range(self.population_size - 1):
            if num_functions:
                # Create completely random IFS
                ifs = IFS.random_functions(
                    num_functions=num_functions,
                    min_value=-1,
                    max_value=1
                )
            else:
                # Create mutated version of initial IFS
                ifs = initial_ifs.copy()

            self.population.append(IFSIndividual(ifs))

    def evolve(self, generations=100):
        """
        Run evolutionary optimization.

        Args:
            generations: Number of generations to run

        Returns:
            Best IFSIndividual found
        """
        for gen in range(generations):
            # Evaluate fitness
            for ind in self.population:
                ind.fitness = self.fitness.compute(ind)

            # Sort by fitness (descending)
            self.population.sort(key=lambda x: -x.fitness if x.fitness is not None else -np.inf)

            # Select parents (tournament selection)
            parents = []
            while len(parents) < self.population_size - self.elite_size:
                # Tournament selection
                candidates = random.sample(self.population[:20], 2)  # Select from top 20
                parents.append(max(candidates, key=lambda x: x.fitness))

            # Create new generation
            new_population = self.population[:self.elite_size]  # Elitism

            # Crossover and mutation
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    child1, child2 = parents[i].crossover(parents[i + 1])
                    new_population.extend([
                        child1.mutate(self.mutation_rate, self.mutation_scale),
                        child2.mutate(self.mutation_rate, self.mutation_scale)
                    ])

            self.population = new_population[:self.population_size]

            # Print progress
            if gen % 10 == 0:
                best_fitness = self.population[0].fitness
                print(f"Generation {gen}: Best fitness = {best_fitness:.4f}")

        return self.population[0]  # Return best individual


