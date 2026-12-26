import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from data_preprocessing import CLEAN_PATH  # noqa: E402
from predict import predict, validate  # noqa: E402


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(CLEAN_PATH)

    def record(self, i=0):
        return self.df.iloc[[i]].to_dict("records")[0]

    def test_real_records(self):
        for i in (0, 1, 2, 488):
            out = predict(self.record(i))
            self.assertIn(out["churn"], ("Yes", "No"))
            self.assertTrue(0 <= out["churn_probability"] <= 1)
            self.assertIn(out["cluster"], range(4))

    def test_missing_field(self):
        r = self.record()
        del r["Contract"]
        with self.assertRaises(ValueError):
            validate(r)

    def test_bad_values(self):
        for key, value in [("Contract", "Weekly"), ("tenure", -1), ("MonthlyCharges", "abc"),
                           ("InternetService", "No")]:
            with self.assertRaises(ValueError, msg=key):
                validate({**self.record(), key: value})


if __name__ == "__main__":
    unittest.main()
