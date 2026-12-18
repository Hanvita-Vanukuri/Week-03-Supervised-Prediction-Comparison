import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from independent_task import make_delivery_data, validate_prediction_batch


class TestBoundaryAndRegression(unittest.TestCase):
    def test_synthetic_data_has_expected_rows_and_columns(self):
        data = make_delivery_data(n=12, seed=7)
        self.assertEqual(data.shape, (12, 5))
        self.assertTrue((data["delivery_time_min"] > 0).all())

    def test_single_valid_row_is_accepted(self):
        result = validate_prediction_batch([[3, 2, 0.4, 5]], expected_features=4)
        self.assertEqual(result.shape, (1, 4))

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_prediction_batch([], expected_features=4)

    def test_wrong_feature_count_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_prediction_batch([[1, 2]], expected_features=4)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_prediction_batch([[1, 2, np.nan, 4]], expected_features=4)

    def test_dataset_requires_at_least_two_rows(self):
        with self.assertRaises(ValueError):
            make_delivery_data(n=1)


if __name__ == "__main__":
    unittest.main()
