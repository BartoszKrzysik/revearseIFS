
from types import NoneType
from itertools import repeat

import numpy as np
from ifs.affine_function import AffineFunction

class IFS:
    """
    Układ funkcji iterowanych składający się z listy AffineFunction.
    """

    def __init__(self, functions: list[AffineFunction] = None, probabilities: list[float] = None) -> None:
        """
               Initialize the IFS with a list of affine functions and their probabilities.

               Parameters:
                   functions (list[AffineFunction], optional): A list of affine functions. Defaults to None.
                   probabilities (list[float], optional): A list of probabilities corresponding to the functions.
                                                          Must sum to 1. Defaults to None.
        """
        if any(not isinstance(x, (list, NoneType)) for x in [functions, probabilities]):
            raise TypeError("*args must be list")
        if probabilities is not None and len(functions) != len(probabilities) and all(
                isinstance(x, list) for x in [functions, probabilities]):
            raise ValueError("list must be the same length")
        if isinstance(functions, list) and all(not isinstance(x, AffineFunction) for x in functions):
            raise ValueError("functions must be a list of AffineFunction objects")
        if isinstance(probabilities, list) and all(not isinstance(x, (int, float)) for x in probabilities):
            raise ValueError("probabilities must be list of numbers")
        if functions is None:
            self.functions = []
        else:
            self.functions = functions
        if probabilities is None:
            self.probabilities = np.array([1 / len(functions)] * len(functions))
        else:
            self.probabilities = np.array(probabilities)


    def __add__(self, other : 'IFS') -> 'IFS':
        """
                Add another IFS or a single affine function to the current system.

                Parameters:
                    other (IFS or AffineFunction): An IFS instance or an affine function.

                Returns:
                    IFS: The updated IFS instance.
        """
        if isinstance(other, IFS):
            self.functions.append(other.functions)
            self.probabilities = np.append(self.probabilities, other.probabilities)
            self.probabilities / sum(self.probabilities)
            return self
        elif isinstance(other, AffineFunction):
            self.functions.append(other)
            self.probabilities = np.append(self.probabilities, (1/len(self.probabilities)/(1/len(self.functions))) -1)
            self.probabilities / sum(self.probabilities)
            return self
        else:
            raise TypeError("Must add IFS or AffineFunction object")

    def append(self, function : AffineFunction, probability : float) -> None:
        """
        Append a single affine function and its probability to the IFS.

        Parameters:
            function (AffineFunction): The affine function to append.
            probability (float): The probability associated with the function.
        """
        if not isinstance(function, AffineFunction):
            raise TypeError("function must be an AffineFunction object")
        if not isinstance(probability, (float, int)):
            raise TypeError("probability must be an int or float")
        self.functions.append(function)
        probability = self.probabilities / (sum(self.probabilities) + probability)
        self.probabilities = np.append(self.probabilities, probability)

    def new_functions(self, functions : list[AffineFunction]) -> None:
        """
        Replace the current list of functions with a new list.

        Parameters:
            functions (list[AffineFunction]): A list of new affine functions.
        """
        if not isinstance(functions, list) and any(not isinstance(x, AffineFunction) for x in functions):
            raise TypeError("functions must be a list of AffineFunction objects")
        self.functions = functions

    def new_probabilities(self, probabilities : float = None) -> None:
        """
        Replace the current probabilities with a new list or reset to uniform probabilities.

        Parameters:
            probabilities (list[float], optional): A list of new probabilities. If None, probabilities
                                                   are reset to be uniform. Defaults to None.
        """
        if isinstance(probabilities, list) and all(isinstance(x, (float, int)) for x in probabilities):
            if len(probabilities) != len(self.functions):
                raise ValueError("probabilities must be same length as functions")
            else:
                self.probabilities = np.array(probabilities)
        elif isinstance(probabilities, NoneType):
            self.probabilities = np.array([1 / len(self.functions)] * len(self.functions))
        else:
            raise TypeError("probabilities must be a list of numbers")

    def validate_probabilities(self) -> None:
        """
        Normalize the probabilities to ensure they sum to 1.
        """
        self.probabilities = self.probabilities / sum(self.probabilities)

    def pick_function(self)-> AffineFunction:
        """
        Randomly pick an affine function based on the probabilities.

        Returns:
            AffineFunction: The selected affine function.
        """
        if not all(isinstance(x, AffineFunction) for x in self.functions):
            raise ValueError(f"{self}.functions must be a list of AffineFunction objects")
        if len(self.functions) != len(self.probabilities):
            raise ValueError(f"{self}.probabilities must be the same length as {self}.functions")
        if sum(self.probabilities) != 1:
            self.validate_probabilities()
        cumulative_sum = np.cumsum(self.probabilities)
        random_number = np.random.uniform(0, 1)
        idx = np.searchsorted(cumulative_sum, random_number)
        return self.functions[idx]

    def draw_points(self, num_points :int = 10000, discard :int = 20) -> list:
        """
        Generate a set of points using the IFS.

        Parameters:
            num_points (int, optional): Number of points to generate. Defaults to 10000.
            discard (int, optional): Number of initial iterations to discard. Defaults to 20.

        Returns:
            list: A list of (x, y) points.
        """
        x, y = 0.0, 0.0
        for _ in repeat(None, discard):
            fn = self.pick_function()
            x, y = fn.transform(x, y)
        points = []
        for _ in repeat(None, num_points):
            fn = self.pick_function()
            x, y = fn.transform(x, y)
            points.append((x, y))
        return points

    @staticmethod
    def random_functions(num_functions : int = 3, min_value : float = -1, max_value : float = 1) -> 'IFS':
        """
        Create a new IFS with randomly generated affine functions.

        Parameters:
            num_functions (int, optional): Number of affine functions to generate. Defaults to 3.
            min_value (float, optional): Minimum value for random coefficients. Defaults to -1.
            max_value (float, optional): Maximum value for random coefficients. Defaults to 1.

        Returns:
            IFS: An IFS instance with randomly generated functions.
        """
        funcs = []
        for _ in repeat(None, num_functions):
            fn = AffineFunction.random_initialization(min_value, max_value)
            funcs.append(fn)
        return IFS(funcs)