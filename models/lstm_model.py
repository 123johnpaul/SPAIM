import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.base_model import BaseModel
from data.dataloader import DataLoader
from features.feature_engineer import FeatureEngineer
from sequences.sequence_builder import SequenceBuilder


class LSTMModel(BaseModel):

    def __init__(self, input_shape):
        super().__init__(name="LSTM")

        self.model = Sequential([
            Input(shape=input_shape),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(1)
        ])

        self.model.compile(
            optimizer="adam",
            loss="mse"
        )

    def train(self, X_train, y_train):

        self.model.fit(
            X_train,
            y_train,
            epochs=10,
            batch_size=32,
            verbose=0
        )

    def predict(self, X_test):

        predictions = self.model.predict(X_test, verbose=0)
        return predictions.flatten()


# =====================================
# TEST BLOCK
# =====================================

if __name__ == "__main__":

    print("\n===== LSTM MODEL TEST =====\n")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "datasets")

    # load dataset
    loader = DataLoader(dataset_path)
    df = loader.load_all_files()

    # feature engineering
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

    # build sequences
    builder = SequenceBuilder(
        feature_df,
        feature_columns,
        target_column,
        window_size=30
    )

    X, y = builder.build_sequences()

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    print("Training samples:", X_train.shape)
    print("Test samples:", X_test.shape)

    model = LSTMModel(input_shape=(X.shape[1], X.shape[2]))

    print("\nTraining LSTM model...\n")

    model.train(X_train, y_train)

    predictions = model.predict(X_test)

    results = model.evaluate(y_test, predictions)

    print("\nEvaluation Results:")

    for k, v in results.items():
        print(f"{k}: {v}")

    print("\n===== LSTM MODEL TRAINING SUCCESSFUL =====\n")
