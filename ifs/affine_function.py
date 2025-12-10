import random
import math
import numpy as np

class AffineFunction:
    """
    Pojedyncza funkcja afiniczna:
    g(x, y) = (a*x + b*y + e, c*x + d*y + f).
    """

    def __init__( self, a: float, b: float, c: float, d: float, e: float, f: float) -> None:
        """
        Initializes an AffineFunction object with specified coefficients.

        Args:
            a (float): Coefficient of x in the first equation.
            b (float): Coefficient of y in the first equation.
            c (float): Offset in the first equation.
            d (float): Coefficient of x in the second equation.
            e (float): Coefficient of y in the second equation.
            f (float): Offset in the second equation.
        """
        if any(not isinstance(x, (int, float)) for x in [a, b, c, d, e, f]):
            raise TypeError("*args must be int or float")
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f

    def transform(self, x: float, y: float) -> tuple:
        """
        Transforms a point (x, y) according to the affine function.

        Args:
            x (float): The x-coordinate of the point to be transformed.
            y (float): The y-coordinate of the point to be transformed.

        Returns:
            tuple: The transformed point (x1, y1).
        """
        if any(not isinstance(x, (int, float)) for x in [x, y]):
            raise TypeError("*args must be int or float")
        x1 = self.a * x + self.b * y + self.c
        y1 = self.d * x + self.e * y + self.f
        return (x1, y1)

    @property
    def copy(self) -> "AffineFunction":
        """
        Creates a copy of the AffineFunction object with the same coefficients.

        Returns:
            AffineFunction: A new AffineFunction object with the same coefficients.
        """
        return AffineFunction(self.a, self.b, self.c, self.d, self.e, self.f)


    @staticmethod
    def random_initialization(min_value: float = -1, max_value: float = 1,
                              rng: np.random.Generator = None) -> "AffineFunction":
        """
        Initializes an AffineFunction object with random coefficients in a specified range.

        Args:
            min_value (float): The minimum value for the coefficients. Default is -1.
            max_value (float): The maximum value for the coefficients. Default is 1.
            rng (np.random.Generator, optional): A random number generator. If not provided, the default is used.

        Returns:
            AffineFunction: A new AffineFunction object with random coefficients.
        """
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng)
        if any(not isinstance(x, (int, float)) for x in [min_value, max_value]):
            raise TypeError("*args must be int or float")
        if min_value > max_value:
            raise ValueError("min_value must be less than max_value")
        a, b, c, d, e, f = rng.uniform(min_value, max_value, size=6)
        return AffineFunction(a, b, c, d, e, f)