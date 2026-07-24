import os
import sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.base_model import BaseModel
from data.dataloader import DataLoader
from features.feature_engineer import FeatureEngineer


class RandomForestModel(BaseModel):

    def __init__(self):
        super().__init__(name="RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)


# =====================================
# TEST BLOCK
# =====================================

if __name__ == "__main__":

    print("\n===== RANDOM FOREST MODEL TEST =====\n")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "datasets")

    loader = DataLoader(dataset_path)
    df = loader.load_all_files()

    engineer = FeatureEngineer(df)
    feature_df = engineer.create_features()

    feature_columns = [
        "Return_lag1",
        "Return_lag2",
        "Return_lag3",
        "Vol_lag1",
        "Vol_lag2",
        "Rolling_Mean_5",
        "Rolling_Std_5"
    ]

    X = feature_df[feature_columns].values
    y = feature_df["Target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestModel()

    print("Training Random Forest model...")
    model.train(X_train, y_train)

    predictions = model.predict(X_test)

    results = model.evaluate(y_test, predictions)

    print("\nEvaluation Results:")
    for k, v in results.items():
        print(f"{k}: {v}")

    print("\n===== RANDOM FOREST MODEL TRAINING SUCCESSFUL =====\n")