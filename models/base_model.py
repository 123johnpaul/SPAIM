import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


class BaseModel:
    """
    Abstract base class for all prediction models.
    Ensures consistent API across different algorithms.
    """

    def __init__(self, name="BaseModel"):
        self.name = name
        self.model = None

    def train(self, X_train, y_train):
        """
        Train the model.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Train method must be implemented.")

    def predict(self, X_test):
        """
        Generate predictions.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Predict method must be implemented.")

    def evaluate(self, y_true, y_pred):
        """
        Evaluate predictions using common metrics.
        """

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)

        results = {
            "Model": self.name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae
        }

        return results


# =====================================
# TEST BLOCK
# =====================================

if __name__ == "__main__":

    print("\n===== BASE MODEL TEST =====\n")

    dummy_true = np.array([0.01, -0.02, 0.03, -0.01])
    dummy_pred = np.array([0.011, -0.018, 0.025, -0.015])

    model = BaseModel("TestModel")

    metrics = model.evaluate(dummy_true, dummy_pred)

    print("Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    print("\n===== BASE MODEL STRUCTURE WORKING =====\n")