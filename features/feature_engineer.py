import pandas as pd
import numpy as np
import os
import sys

# allow imports from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import DataLoader


class FeatureEngineer:

    def __init__(self, df):
        self.df = df.copy()

    def create_features(self):

        df = self.df

        if "Date" in df.columns:
            df["Target_Date"] = df["Date"].shift(-1)

        # -------------------------------
        # Log Returns
        # -------------------------------
        df["Log_Return"] = np.log(df["Price"] / df["Price"].shift(1))

        # -------------------------------
        # Lag Features
        # -------------------------------
        df["Return_lag1"] = df["Log_Return"].shift(1)
        df["Return_lag2"] = df["Log_Return"].shift(2)
        df["Return_lag3"] = df["Log_Return"].shift(3)

        # -------------------------------
        # Volume Lag
        # -------------------------------
        df["Vol_lag1"] = df["Vol."].shift(1)
        df["Vol_lag2"] = df["Vol."].shift(2)

        # -------------------------------
        # Rolling statistics
        # -------------------------------
        df["Rolling_Mean_5"] = df["Log_Return"].rolling(window=5).mean()
        df["Rolling_Std_5"] = df["Log_Return"].rolling(window=5).std()

        # -------------------------------
        # Target Variable
        # -------------------------------
        df["Target"] = df["Log_Return"].shift(-1)
        df["Target_Price"] = df["Price"].shift(-1)

        # Remove rows with NaN caused by shifts
        df = df.dropna().reset_index(drop=True)

        self.df = df

        return df


# =====================================
# TEST BLOCK
# =====================================

if __name__ == "__main__":

    print("\n===== FEATURE ENGINEERING TEST =====\n")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "datasets")

    loader = DataLoader(dataset_path)
    df = loader.load_all_files()

    engineer = FeatureEngineer(df)
    feature_df = engineer.create_features()

    print("\n----- FEATURE DATASET SUMMARY -----")

    print("Dataset shape:", feature_df.shape)

    print("\nFeature Columns:")
    print([
        "Return_lag1",
        "Return_lag2",
        "Return_lag3",
        "Vol_lag1",
        "Vol_lag2",
        "Rolling_Mean_5",
        "Rolling_Std_5"
    ])

    print("\nTarget Column: Target")

    print("\nFirst 5 rows:")
    print(feature_df.head())

    print("\n===== FEATURE ENGINEERING SUCCESSFUL =====\n")
