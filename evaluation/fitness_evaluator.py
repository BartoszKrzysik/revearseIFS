import numpy as np


class WeightedFitness:
    def __init__(self, target_image, rasterizer):
        """
        Initialize with target image and rasterizer.

        Args:
            target_image: Binary numpy array (0/1) of target image
            rasterizer: ImageRasterization object
        """
        self.target_image = target_image
        self.rasterizer = rasterizer
        self.weights = np.ones_like(target_image, dtype=np.float32)
        self.height, self.width = target_image.shape

    def update_weights(self, generated_img):
        """
        Dynamically adjust weights based on reconstruction errors.
        """
        # Increase weights for missing features (target=1 but generated=0)
        missing = (self.target_image == 1) & (generated_img == 0)
        # Decrease weights for false positives (target=0 but generated=1)
        extra = (self.target_image == 0) & (generated_img == 1)

        self.weights[missing] *= 1.2
        self.weights[extra] *= 0.8
        self.weights = np.clip(self.weights, 0.1, 10.0)

    def compute(self, individual):
        """
        Compute fitness score for an individual.

        Args:
            individual: IFSIndividual to evaluate

        Returns:
            float: Fitness score (higher is better)
        """
        points = individual.ifs.draw_points(num_points=10000, discard=20)
        generated_img = self.rasterizer.points_to_image(points)

        # Update weights based on current errors
        self.update_weights(generated_img)

        # Calculate weighted fitness
        correct = (generated_img == self.target_image) * self.weights
        incorrect = (generated_img != self.target_image) * self.weights

        return (correct.sum() - 0.5 * incorrect.sum()) / self.weights.sum()