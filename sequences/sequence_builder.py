import numpy as np
import os
import sys

# allow project-level imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import DataLoader
from features.feature_engineer import FeatureEngineer


class SequenceBuilder:

    def __init__(self, df, feature_columns, target_column, window_size=30):
        self.df = df
        self.features = feature_columns
        self.target = target_column
        self.window_size = window_size

    def build_sequences(self):

        data = self.df[self.features].values
        targets = self.df[self.target].values

        X = []
        y = []

        for i in range(len(data) - self.window_size):

            X.append(data[i:i+self.window_size])
            y.append(targets[i+self.window_size])

        X = np.array(X)
        y = np.array(y)

        return X, y


# =====================================
# TEST BLOCK
# =====================================

if __name__ == "__main__":

    print("\n===== SEQUENCE BUILDER TEST =====\n")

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

    target_column = "Target"

    builder = SequenceBuilder(
        feature_df,
        feature_columns,
        target_column,
        window_size=30
    )

    X, y = builder.build_sequences()

    print("\n----- SEQUENCE DATA SUMMARY -----")

    print("Window size:", 30)
    print("Feature count:", len(feature_columns))

    print("\nX shape:", X.shape)
    print("y shape:", y.shape)

    print("\nExample sequence (first sample):")
    print(X[0])

    print("\nExample target:")
    print(y[0])

    print("\n===== SEQUENCE BUILDING SUCCESSFUL =====\n")