import pandas as pd
import numpy as np
import os
import glob


class DataLoader:
    """
    Loads and cleans stock datasets from a directory.
    Combines multiple stock CSV files into one dataframe.
    """

    def __init__(self, data_directory):
        self.data_directory = os.path.expanduser(data_directory)

    # ----------------------------------------------------
    # Load all CSV files
    # ----------------------------------------------------
    def load_all_files(self):

        if not os.path.isdir(self.data_directory):
            raise FileNotFoundError(f"Directory not found: {self.data_directory}")

        csv_files = glob.glob(os.path.join(self.data_directory, "*.csv"))

        if len(csv_files) == 0:
            raise ValueError("No CSV files found in directory.")

        datasets = []

        for file in csv_files:

            df = pd.read_csv(file)

            # Extract stock name from filename
            stock_name = os.path.basename(file).split("(")[0].strip()

            df["Stock"] = stock_name

            df = self.clean_data(df)

            datasets.append(df)

            print(f"Loaded: {stock_name} ({len(df)} rows)")

        combined_df = pd.concat(datasets, ignore_index=True)

        return combined_df

    # ----------------------------------------------------
    # Clean individual dataset
    # ----------------------------------------------------
    def clean_data(self, df):

        df.columns = df.columns.str.strip()

        # Convert Date
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"])
            df = df.sort_values("Date")

        # Clean numeric columns
        price_columns = ["Price", "Open", "High", "Low"]

        for col in price_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(",", "", regex=False)
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Volume conversion
        if "Vol." in df.columns:
            df["Vol."] = df["Vol."].apply(self.convert_volume)

        df = df.dropna(subset=["Price"])

        df = df.reset_index(drop=True)

        return df

    # ----------------------------------------------------
    # Convert Volume formats
    # ----------------------------------------------------
    def convert_volume(self, vol):

        if pd.isna(vol):
            return np.nan

        vol = str(vol).replace(",", "").strip()

        try:
            if "K" in vol:
                return float(vol.replace("K", "")) * 1_000
            elif "M" in vol:
                return float(vol.replace("M", "")) * 1_000_000
            elif "B" in vol:
                return float(vol.replace("B", "")) * 1_000_000_000
            else:
                return float(vol)
        except:
            return np.nan


# ==================================================
# TEST BLOCK
# ==================================================

if __name__ == "__main__":

    print("\n===== DATA LOADER TEST =====\n")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "datasets")

    try:

        loader = DataLoader(dataset_path)

        df = loader.load_all_files()

        print("\n----- DATA SUMMARY -----")

        print(f"\nTotal rows loaded: {len(df)}")
        print(f"Columns: {list(df.columns)}")

        print("\nStocks detected:")
        print(df["Stock"].unique())

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nDataset shape:", df.shape)

        print("\n===== DATA LOADING SUCCESSFUL =====\n")

    except Exception as e:

        print("\nERROR DURING DATA LOADING")
        print(e)