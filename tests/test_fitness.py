import numpy as np
import unittest
from unittest.mock import MagicMock
from evaluation.fitness_evaluator import WeightedFitness
import pytest
class TestWeightedFitness:
    @pytest.fixture
    def setup(self):
        # Create a simple 3x3 target image
        target = np.array([
            [1, 0, 1],
            [0, 1, 0],
            [1, 0, 1]
        ], dtype=np.uint8)

        # Mock rasterizer that returns a dummy image
        rasterizer = MagicMock()
        rasterizer.points_to_image.return_value = np.zeros_like(target)

        # Create fitness object
        fitness = WeightedFitness(target, rasterizer)

        # Mock individual
        individual = MagicMock()
        individual.ifs.draw_points.return_value = np.random.rand(100, 2)  # dummy points

        return {
            'target': target,
            'rasterizer': rasterizer,
            'fitness': fitness,
            'individual': individual
        }

    def test_initialization(self, setup):
        fitness = setup['fitness']
        target = setup['target']

        assert np.array_equal(fitness.target_image, target)
        assert fitness.weights.shape == target.shape
        assert np.all(fitness.weights == 1.0)  # initial weights should be 1

    def test_weight_updates(self, setup):
        fitness = setup['fitness']
        target = setup['target']

        # Test missing features (target=1 but generated=0)
        generated_img = np.zeros_like(target)
        fitness.update_weights(generated_img)

        # Weights should increase where target=1
        expected_weights = np.where(target == 1, 1.2, 1.0)
        assert np.allclose(fitness.weights, expected_weights)

        # Test extra features (target=0 but generated=1)
        generated_img = np.ones_like(target)
        fitness.update_weights(generated_img)

        # Weights should decrease where target=0
        expected_weights = np.where(target == 0, 0.8, 1.2)
        assert np.allclose(fitness.weights, expected_weights)

    def test_weight_clipping(self, setup):
        fitness = setup['fitness']
        target = setup['target']

        # Force extreme weight changes
        fitness.weights = np.full_like(target, 100, dtype=np.float32)
        fitness.update_weights(np.zeros_like(target))
        assert np.all(fitness.weights <= 10.0)  # clipped to max

        fitness.weights = np.full_like(target, 0.01, dtype=np.float32)
        fitness.update_weights(np.zeros_like(target))
        assert np.all(fitness.weights >= 0.1)  # clipped to min

    def test_fitness_calculation(self, setup):
        fitness = setup['fitness']
        individual = setup['individual']
        rasterizer = setup['rasterizer']
        target = setup['target']

        # Test perfect match
        rasterizer.points_to_image.return_value = target.copy()
        score = fitness.compute(individual)
        assert score == pytest.approx(1.0)  # perfect score

        # Test complete mismatch
        rasterizer.points_to_image.return_value = 1 - target.copy()
        score = fitness.compute(individual)
        assert score < 0  # should be negative for complete mismatch

        # Test partial match
        partial_img = target.copy()
        partial_img[0, 0] = 0  # flip one pixel
        rasterizer.points_to_image.return_value = partial_img
        score = fitness.compute(individual)
        assert 0 < score < 1  # should be between 0 and 1

    def test_weighted_fitness(self, setup):
        fitness = setup['fitness']
        individual = setup['individual']
        rasterizer = setup['rasterizer']
        target = setup['target']

        # Create a case where weights should affect the score
        generated_img = np.zeros_like(target)
        generated_img[0, 0] = 1  # correct (target is 1)
        generated_img[0, 1] = 1  # incorrect (target is 0)

        rasterizer.points_to_image.return_value = generated_img

        # First computation - weights are still 1.0
        score1 = fitness.compute(individual)

        # Second computation - weights should be updated
        score2 = fitness.compute(individual)

        # The correct pixel's weight increased, incorrect decreased
        # So the relative importance of the correct pixel is higher
        assert score2 > score1


if __name__ == "__main__":
    unittest.main()