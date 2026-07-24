# AI Stock Prediction Backend

This project is a local Python stock-prediction application built around historical CSV files. It now uses one shared preprocessing, training, evaluation, plotting, caching, and forecasting pipeline across the GUI, trainer script, and prediction script.

## Current Workflow

1. `main.py` starts the Tkinter GUI in `ui/app.py`.
2. The GUI reads all datasets from `datasets/`.
3. You can upload a valid CSV file from the GUI.
   The file is validated, copied into `datasets/`, and automatically selected.
4. When a dataset and model are selected, the training columns are shown in a scrollable panel inside a redesigned dashboard-style UI.
5. Clicking `Train Model` calls the shared training pipeline in `services/training_service.py`.
6. The training pipeline:
   - loads the CSV
   - validates the required schema
   - parses and sorts dates in ascending order
   - cleans numeric columns consistently
   - creates one shared feature set
   - prepares aligned return targets and target prices
   - either loads an existing saved model or retrains if the dataset changed
7. The app supports:
   - `Random Forest`
   - `Linear Regression`
   - `LSTM`
8. Training now reports both:
   - return metrics
   - reconstructed price metrics
9. The GUI and `training/trainer.py` use the same plotting functions, so the graphs are based on the same arrays and the same reconstruction logic.
10. Every displayed graph now includes an automatically generated explanation inside the chart itself, and the GUI also shows that explanation in a dedicated insight panel.
11. Clicking `Forecast 30 Days` uses the shared prediction service and the saved model cache to generate a future forecast.

## Shared Pipeline Design

- `services/preprocessing_service.py` is the central path for dataset validation, cleaning, feature generation, and train/test dataset preparation.
- `services/training_service.py` is the central path for model training, cache reuse, return metrics, and price metrics.
- `services/model_persistence_service.py` is the central path for saved-model artifacts and metadata.
- `services/prediction_service.py` is the central forecasting path.
- `visualization/plotter.py` is the central plotting path for GUI, trainer, and predictor scripts.

## Project Layout

- `main.py`: GUI entry point
- `ui/app.py`: Tkinter dashboard interface with modern styling, metric cards, insight panel, upload flow, and feature display
- `services/preprocessing_service.py`: shared data cleaning and feature preparation
- `services/training_service.py`: shared model training and evaluation pipeline
- `services/model_persistence_service.py`: saved-model cache and metadata
- `services/prediction_service.py`: shared forecast generation
- `services/file_service.py`: dataset lookup, upload import, and file helpers
- `visualization/plotter.py`: shared plotting and text summaries
- `training/trainer.py`: model comparison script for one dataset using the shared pipeline
- `prediction/predictor.py`: CLI forecast entry point
- `models/`: model wrappers
- `features/feature_engineer.py`: feature generation logic
- `datasets/`: CSV input files
- `saved_models/`: cached trained models and metadata
- `tests/test_workflow.py`: basic automated workflow tests
- `requirements.txt`: dependency manifest

## Training Columns Used

All models now train from the same shared feature list:

- `Return_lag1`
- `Return_lag2`
- `Return_lag3`
- `Vol_lag1`
- `Vol_lag2`
- `Rolling_Mean_5`
- `Rolling_Std_5`

For LSTM, these columns are used inside a rolling time window of 30 steps.

## Saved Model Workflow

Saved models are stored in `saved_models/`.

Each saved model includes:

- the model artifact
- dataset signature metadata
- feature column metadata
- model type metadata
- window size metadata

The application now:

- loads the saved model if the dataset file is unchanged
- retrains only when the dataset has changed
- reuses the same saved model for future forecasts

## Metrics Reported

The project now reports both return-based and price-based metrics.

Return metrics:

- `return_mse`
- `return_rmse`
- `return_mae`

Price metrics:

- `price_mse`
- `price_rmse`
- `price_mae`
- `price_mape`

This fixes the earlier issue where the project only reported next-step return metrics, which could make model quality look better than practical price behavior.

## How To Run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the GUI:

```bash
python3 main.py
```

Run the model comparison script:

```bash
python3 training/trainer.py
```

Run the model comparison script for a specific dataset:

```bash
python3 training/trainer.py Apple
```

Run the forecast script:

```bash
python3 prediction/predictor.py Apple "Random Forest" 30
```

Run tests:

```bash
python3 -m unittest tests/test_workflow.py
```

## How To Run for arch

Setup virtual environment:

```bash
python3.11 -m venv .venv #this is an older version of python, at this time python is at version 3.14 and tensorflow is not yet compatible with it so i had to fall back on the older version I had on my system, you can run it with out the python version number beside it
```
Activate Virtual environment:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the GUI:

```bash
python3 main.py
```

Run the model comparison script:

```bash
python3 training/trainer.py
```

Run the model comparison script for a specific dataset:

```bash
python3 training/trainer.py Apple
```

Run the forecast script:

```bash
python3 prediction/predictor.py Apple "Random Forest" 30
```

Run tests:

```bash
python3 -m unittest tests/test_workflow.py
```

## What Works Now

- Uploading a valid CSV from the GUI adds it into the app dataset flow.
- The training columns are visible inside the GUI.
- The GUI has been redesigned into a more modern dashboard layout instead of a basic utility window.
- The data cleaning and feature engineering path is now centralized.
- `Random Forest`, `Linear Regression`, and `LSTM` all run through the same training pipeline.
- Saved models are reused when the dataset does not change.
- Forecasting now uses the shared prediction service instead of a disconnected script path.
- The GUI and `training/trainer.py` now use the same plotting logic.
- Every training, comparison, and forecast chart now ships with an automatic written explanation.
- Automated tests exist for preprocessing, cache reuse, and forecasting.

## Current Limitations

- The forecast path currently carries forward the last known volume value when generating future feature rows because future real volume is unknown.
- The app is still a local desktop workflow and does not provide a web API.
- There is still no hyperparameter tuning or experiment tracking.
- The trainer script defaults to the first dataset if no dataset argument is provided.
- In restricted environments, matplotlib may still log cache-directory warnings depending on how external libraries import it.

## Implemented Changes From The Suggestion List

1. Prediction service integration: completed.
   `services/prediction_service.py` now provides the shared forecast path and `prediction/predictor.py` uses it.
2. CSV upload usability: completed.
   Uploaded CSV files are now validated, copied into `datasets/`, and refreshed in the GUI.
3. Dependency file and setup instructions: completed.
   `requirements.txt` was added and this README now includes run commands.
4. Saved models and reload support: completed.
   The app now stores model artifacts and metadata in `saved_models/`.
5. Basic tests: completed.
   `tests/test_workflow.py` covers preprocessing, cache reuse, and forecasting.
6. Reusable central cleaning and feature path: completed.
   `services/preprocessing_service.py` is now the shared path.
7. Scrollable display of training columns: completed.
   The GUI now shows the active training columns in a scrollable list.
8. Load saved model and only retrain if data changed: completed.
   Dataset signature metadata now controls cache reuse.
9. Fix return-only evaluation: completed.
   The app now reports both return and price metrics.
10. Match GUI graphs and trainer graphs: completed.
    Both now use `visualization/plotter.py`.
11. Modernize the UI and add graph explanations: completed.
    `ui/app.py` now uses a dashboard layout and `visualization/plotter.py` now generates chart explanations.

## Files Changed In This Update

Modified:

- `README.md`
- `features/feature_engineer.py`
- `models/lstm_model.py`
- `utils/config.py`
- `training/trainer.py`
- `prediction/predictor.py`

Replaced or heavily rewritten:

- `ui/app.py`
- `services/training_service.py`
- `services/file_service.py`
- `services/prediction_service.py`
- `visualization/plotter.py`

Added:

- `services/preprocessing_service.py`
- `services/model_persistence_service.py`
- `requirements.txt`
- `tests/test_workflow.py`

## Verification Notes

The following checks were run during this update:

- `python3 -m py_compile` on the updated application files
- `python3 -m unittest tests/test_workflow.py`
- direct runtime checks for:
  - Random Forest training and cache reload
  - LSTM training and cache reload
  - shared forecast generation
  - shared model comparison output
