import shutil
import tempfile
import unittest
from pathlib import Path

from services.model_persistence_service import get_artifact_directory
from services.prediction_service import run_prediction
from services.preprocessing_service import prepare_feature_dataframe
from services.training_service import run_training_pipeline


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        source_path = Path("datasets") / "Apple(AAPL) Historical Data.csv"
        self.dataset_path = Path(self.temp_dir.name) / "Test_Apple.csv"
        shutil.copy2(source_path, self.dataset_path)

        artifact_dir = get_artifact_directory(str(self.dataset_path), "Random Forest")
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir.parent, ignore_errors=True)

    def tearDown(self):
        artifact_parent = get_artifact_directory(str(self.dataset_path), "Random Forest").parent
        if artifact_parent.exists():
            shutil.rmtree(artifact_parent, ignore_errors=True)
        self.temp_dir.cleanup()

    def test_preprocessing_builds_expected_columns(self):
        prepared = prepare_feature_dataframe(str(self.dataset_path))
        self.assertIn("Target_Price", prepared.feature_df.columns)
        self.assertIn("Target_Date", prepared.feature_df.columns)
        self.assertEqual(
            prepared.feature_columns,
            [
                "Return_lag1",
                "Return_lag2",
                "Return_lag3",
                "Vol_lag1",
                "Vol_lag2",
                "Rolling_Mean_5",
                "Rolling_Std_5",
            ],
        )

    def test_random_forest_model_is_reused_when_data_is_unchanged(self):
        first_result = run_training_pipeline(str(self.dataset_path), "Random Forest")
        second_result = run_training_pipeline(str(self.dataset_path), "Random Forest")

        self.assertEqual(first_result["status"], "trained")
        self.assertEqual(second_result["status"], "loaded")
        self.assertTrue(Path(second_result["model_path"]).exists())

    def test_prediction_service_returns_requested_horizon(self):
        forecast = run_prediction(str(self.dataset_path), model_type="Random Forest", days=5)
        self.assertEqual(len(forecast["future_prices"]), 5)
        self.assertEqual(len(forecast["future_dates"]), 5)


if __name__ == "__main__":
    unittest.main()
