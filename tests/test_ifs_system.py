import unittest
import numpy as np
from itertools import repeat
from ifs.ifs_system import IFS, AffineFunction

class TestAffineFunction(unittest.TestCase):
    def test_initialization(self):
        fn = AffineFunction(1, 2, 3, 4, 5, 6)
        self.assertEqual(fn.a, 1)
        self.assertEqual(fn.b, 2)
        self.assertEqual(fn.c, 3)
        self.assertEqual(fn.d, 4)
        self.assertEqual(fn.e, 5)
        self.assertEqual(fn.f, 6)

    def test_transform(self):
        fn = AffineFunction(1, 2, 3, 4, 5, 6)
        x, y = 1, 1
        x1, y1 = fn.transform(x, y)
        self.assertEqual(x1, 1 * 1 + 2 * 1 + 3)
        self.assertEqual(y1, 4 * 1 + 5 * 1 + 6)

    def test_random_initialization(self):
        fn = AffineFunction.random_initialization(-1, 1)
        self.assertTrue(-1 <= fn.a <= 1)
        self.assertTrue(-1 <= fn.b <= 1)
        self.assertTrue(-1 <= fn.c <= 1)
        self.assertTrue(-1 <= fn.d <= 1)
        self.assertTrue(-1 <= fn.e <= 1)
        self.assertTrue(-1 <= fn.f <= 1)

    def test_copy(self):
        fn = AffineFunction(1, 2, 3, 4, 5, 6)
        fn_copy = fn.copy
        self.assertEqual(fn_copy.a, fn.a)
        self.assertEqual(fn_copy.b, fn.b)
        self.assertEqual(fn_copy.c, fn.c)
        self.assertEqual(fn_copy.d, fn.d)
        self.assertEqual(fn_copy.e, fn.e)
        self.assertEqual(fn_copy.f, fn.f)
        self.assertIsNot(fn_copy, fn)

class TestIFS(unittest.TestCase):
    def test_initialization(self):
        fn1 = AffineFunction(1, 0, 0, 0, 1, 0)
        fn2 = AffineFunction(0, 1, 0, 1, 0, 0)
        probabilities = [0.5, 0.5]
        ifs = IFS([fn1, fn2], probabilities)
        self.assertEqual(ifs.functions, [fn1, fn2])
        np.testing.assert_array_almost_equal(ifs.probabilities, probabilities)

    def test_append(self):
        fn1 = AffineFunction(1, 0, 0, 0, 1, 0)
        fn2 = AffineFunction(0, 1, 0, 1, 0, 0)
        ifs = IFS([fn1], [1.0])
        ifs.append(fn2, 0.5)
        self.assertIn(fn2, ifs.functions)
        self.assertEqual(len(ifs.functions), 2)

    def test_validate_probabilities(self):
        fn1 = AffineFunction(1, 0, 0, 0, 1, 0)
        fn2 = AffineFunction(0, 1, 0, 1, 0, 0)
        ifs = IFS([fn1, fn2], [0.3, 0.4])
        ifs.validate_probabilities()
        np.testing.assert_array_almost_equal(ifs.probabilities, [0.3 / 0.7, 0.4 / 0.7])

    def test_pick_function(self):
        fn1 = AffineFunction(1, 0, 0, 0, 1, 0)
        fn2 = AffineFunction(0, 1, 0, 1, 0, 0)
        probabilities = [0.5, 0.5]
        ifs = IFS([fn1, fn2], probabilities)
        counts = {fn1: 0, fn2: 0}
        for _ in repeat(None, 10000):
            picked = ifs.pick_function()
            counts[picked] += 1
        # Assert roughly equal distribution
        self.assertAlmostEqual(counts[fn1] / 10000, 0.5, delta=0.05)
        self.assertAlmostEqual(counts[fn2] / 10000, 0.5, delta=0.05)

    def test_draw_points(self):
        fn1 = AffineFunction(1, 0, 0, 0, 1, 0)
        fn2 = AffineFunction(0, 1, 0, 1, 0, 0)
        probabilities = [0.5, 0.5]
        ifs = IFS([fn1, fn2], probabilities)
        points = ifs.draw_points(num_points=10, discard=2)
        self.assertEqual(len(points), 10)
        self.assertTrue(all(isinstance(p, tuple) and len(p) == 2 for p in points))

    def test_random_functions(self):
        ifs = IFS.random_functions(3, -1, 1)
        self.assertEqual(len(ifs.functions), 3)
        self.assertTrue(all(isinstance(fn, AffineFunction) for fn in ifs.functions))
        self.assertAlmostEqual(sum(ifs.probabilities), 1.0)

if __name__ == "__main__":
    unittest.main()