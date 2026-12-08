import unittest

from app import app, _parse_prediction_form


class CreditRiskAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.options = {
            "Sex": ["male", "female"],
            "Job": ["0", "1", "2", "3"],
            "Housing": ["own", "free", "rent"],
            "Saving accounts": ["little", "moderate", "rich", "quite rich"],
            "Checking account": ["little", "moderate", "rich"],
            "Purpose": ["car", "radio/TV"],
        }
        self.valid_form = {
            "Age": "35",
            "Sex": "male",
            "Job": "2",
            "Housing": "own",
            "Saving accounts": "unknown",
            "Checking account": "little",
            "Credit amount": "2500",
            "Duration": "12",
            "Purpose": "car",
        }

    def test_dashboard_and_read_only_pages_load(self):
        for path in ("/", "/evaluation", "/dataset"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_valid_unknown_categories_are_accepted_and_predict(self):
        values, errors = _parse_prediction_form(self.valid_form, self.options)
        self.assertEqual(errors, [])
        self.assertEqual(values["Saving accounts"], "unknown")
        response = self.client.post("/predict", data=self.valid_form)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Probabilitas kategori bad", response.data)

    def test_invalid_ranges_and_unknown_categories_are_rejected(self):
        invalid_form = dict(self.valid_form, Age="17", Purpose="not-a-category")
        _, errors = _parse_prediction_form(invalid_form, self.options)
        self.assertTrue(any("Age" in error for error in errors))
        self.assertTrue(any("Purpose" in error for error in errors))
        response = self.client.post("/predict", data=invalid_form)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Periksa kembali input Anda".encode(), response.data)


if __name__ == "__main__":
    unittest.main()
