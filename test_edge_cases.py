"""Small boundary tests for empty, singleton, zero, negative and duplicate inputs."""
import unittest
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

class BoundaryTests(unittest.TestCase):
    def test_empty_input_is_rejected_by_estimator(self):
        model = LinearRegression()
        with self.assertRaises(ValueError):
            model.fit(np.empty((0, 1)), np.array([]))

    def test_single_item_can_be_fit_by_dummy_baseline(self):
        model = DummyRegressor(strategy="mean").fit([[7.0]], [0.0])
        self.assertAlmostEqual(float(model.predict([[7.0]])[0]), 0.0)

    def test_zero_and_negative_numeric_values_are_valid(self):
        X = np.array([[-2.0], [0.0], [2.0]])
        y = np.array([-4.0, 0.0, 4.0])
        model = LinearRegression().fit(X, y)
        self.assertAlmostEqual(float(model.predict([[0.0]])[0]), 0.0, places=6)

    def test_duplicate_values_are_accepted(self):
        X = np.array([[1.0], [1.0], [2.0], [2.0]])
        y = np.array([3.0, 3.0, 6.0, 6.0])
        model = LinearRegression().fit(X, y)
        self.assertAlmostEqual(float(model.predict([[1.0]])[0]), 3.0, places=6)

    def test_split_rejects_too_few_rows(self):
        with self.assertRaises(ValueError):
            train_test_split([[1.0]], test_size=0.5, random_state=42)

if __name__ == "__main__":
    unittest.main()
