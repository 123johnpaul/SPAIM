from __future__ import annotations

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np

from utils import config  # noqa: F401  # ensures runtime directories are ready


FIGURE_BG = "#081421"
PANEL_BG = "#102235"
GRID = "#21415f"
TEXT = "#e8f1fb"
MUTED = "#90a8c3"
ACTUAL = "#f8fafc"
RETURN_LINE = "#4cc9f0"
PRICE_LINE = "#ffb703"
COMPARISON_COLORS = {
    "Linear Regression": "#6ee7b7",
    "Random Forest": "#4cc9f0",
    "LSTM": "#f97316",
}


def _style_axes(axis):
    axis.set_facecolor(PANEL_BG)
    axis.grid(True, color=GRID, alpha=0.45, linewidth=0.8)
    axis.tick_params(colors=MUTED, labelsize=9)
    for spine in axis.spines.values():
        spine.set_color(GRID)
    axis.title.set_color(TEXT)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)


def _apply_dark_figure(figure):
    figure.patch.set_facecolor(FIGURE_BG)


def _safe_percent_change(start, end):
    if start == 0:
        return 0.0
    return ((end - start) / start) * 100


def _format_direction_accuracy(actual_returns, predicted_returns):
    actual_direction = np.sign(actual_returns)
    predicted_direction = np.sign(predicted_returns)
    return float(np.mean(actual_direction == predicted_direction) * 100)


def summarize_training_result(result):
    actual_returns = np.asarray(result["y_true_returns"])
    predicted_returns = np.asarray(result["y_pred_returns"])
    actual_prices = np.asarray(result["y_true_prices"])
    predicted_prices = np.asarray(result["y_pred_prices"])

    direction_accuracy = _format_direction_accuracy(actual_returns, predicted_returns)
    correlation = float(np.corrcoef(actual_returns, predicted_returns)[0, 1]) if len(actual_returns) > 1 else 0.0
    if np.isnan(correlation):
        correlation = 0.0

    actual_volatility = float(np.std(actual_returns))
    predicted_volatility = float(np.std(predicted_returns))
    volatility_ratio = predicted_volatility / actual_volatility if actual_volatility else 0.0

    price_bias = float(np.mean(predicted_prices - actual_prices))
    price_trend = _safe_percent_change(actual_prices[0], actual_prices[-1]) if len(actual_prices) else 0.0

    if volatility_ratio < 0.75:
        volatility_comment = "The model is smoother than the market and is damping a lot of the real volatility."
    elif volatility_ratio > 1.25:
        volatility_comment = "The model is amplifying moves more aggressively than the true return series."
    else:
        volatility_comment = "The model is capturing market volatility at a fairly similar scale to the true series."

    bias_comment = "overestimates" if price_bias > 0 else "underestimates"

    return (
        f"{result['model_type']} achieved a direction match rate of {direction_accuracy:.1f}% on the held-out window, "
        f"with return correlation around {correlation:.2f}. Price RMSE came in at {result['price_rmse']:.2f} and "
        f"price MAPE at {result['price_mape']:.2f}%. The reconstructed price path generally {bias_comment} future closes "
        f"by about {abs(price_bias):.2f} on average while the true price series moved {price_trend:.2f}% across the test segment. "
        f"{volatility_comment}"
    )


def summarize_model_comparison(results):
    if not results:
        return "No model comparison results are available."

    best_price = min(results, key=lambda item: item["price_rmse"])
    best_return = min(results, key=lambda item: item["return_rmse"])
    most_directional = max(
        results,
        key=lambda item: _format_direction_accuracy(item["y_true_returns"], item["y_pred_returns"]),
    )

    return (
        f"{best_price['model_type']} produced the strongest price reconstruction with a price RMSE of "
        f"{best_price['price_rmse']:.2f}. {best_return['model_type']} delivered the lowest return RMSE at "
        f"{best_return['return_rmse']:.6f}. The best directional alignment came from {most_directional['model_type']}, "
        f"which matched the sign of the market most often in the test window. Use the price panel to judge practical tracking "
        f"quality and the return panel to judge signal sensitivity."
    )


def summarize_forecast_result(result):
    historical_prices = np.asarray(result["historical_prices"])
    future_prices = np.asarray(result["future_prices"])

    recent_move = _safe_percent_change(historical_prices[0], historical_prices[-1]) if len(historical_prices) else 0.0
    forecast_move = _safe_percent_change(future_prices[0], future_prices[-1]) if len(future_prices) > 1 else 0.0
    bridge_move = _safe_percent_change(historical_prices[-1], future_prices[-1]) if len(historical_prices) and len(future_prices) else 0.0

    recent_direction = "uptrend" if recent_move >= 0 else "downtrend"
    forecast_direction = "upward" if bridge_move >= 0 else "downward"

    return (
        f"The historical window ends in a {recent_direction} of {recent_move:.2f}% across the displayed lookback. "
        f"The {result['model_type']} forecast then projects a {forecast_direction} extension of {bridge_move:.2f}% from the latest known close "
        f"over the next {len(future_prices)} business days, with an internal step-to-step move of {forecast_move:.2f}% across the forecast segment. "
        f"This is a model-based continuation scenario, not a certainty, and it is still sensitive to the fact that future volume is being held constant."
    )


def plot_training_result(result, show=True):
    x_axis = np.arange(len(result["dates"]))
    explanation = summarize_training_result(result)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(13, 9),
        gridspec_kw={"height_ratios": [1.2, 1.2, 0.75]},
        sharex=False,
    )
    _apply_dark_figure(figure)

    for axis in axes[:2]:
        _style_axes(axis)

    axes[0].plot(x_axis, result["y_true_returns"], label="Actual Return", linewidth=2.2, color=ACTUAL)
    axes[0].plot(x_axis, result["y_pred_returns"], label=f"{result['model_type']} Return", linewidth=1.8, color=RETURN_LINE)
    axes[0].set_title(f"{result['model_type']} Return Prediction", loc="left", fontsize=13, pad=12)
    axes[0].legend(frameon=False, labelcolor=TEXT, loc="upper right")

    axes[1].plot(x_axis, result["y_true_prices"], label="Actual Price", linewidth=2.2, color=ACTUAL)
    axes[1].plot(x_axis, result["y_pred_prices"], label=f"{result['model_type']} Price", linewidth=1.8, color=PRICE_LINE)
    axes[1].set_title(f"{result['model_type']} Price Reconstruction", loc="left", fontsize=13, pad=12)
    axes[1].legend(frameon=False, labelcolor=TEXT, loc="upper right")

    axes[2].set_facecolor(PANEL_BG)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    for spine in axes[2].spines.values():
        spine.set_color(GRID)
    axes[2].text(0.02, 0.78, "Generated Chart Explanation", fontsize=12, fontweight="bold", color=TEXT, transform=axes[2].transAxes)
    axes[2].text(0.02, 0.58, fill(explanation, width=125), fontsize=10.2, color=MUTED, transform=axes[2].transAxes, va="top")

    figure.tight_layout(pad=1.4)

    if show:
        plt.show()

    return {
        "figure": figure,
        "explanation": explanation,
    }


def plot_model_comparison(results, show=True):
    if not results:
        return None

    first_result = results[0]
    x_axis = np.arange(len(first_result["dates"]))
    explanation = summarize_model_comparison(results)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(13, 9),
        gridspec_kw={"height_ratios": [1.2, 1.2, 0.75]},
        sharex=False,
    )
    _apply_dark_figure(figure)

    for axis in axes[:2]:
        _style_axes(axis)

    axes[0].plot(x_axis, first_result["y_true_returns"], label="Actual Return", linewidth=2.2, color=ACTUAL)
    for result in results:
        color = COMPARISON_COLORS.get(result["model_type"], RETURN_LINE)
        axes[0].plot(x_axis, result["y_pred_returns"], label=f"{result['model_type']} Return", linewidth=1.7, color=color)
    axes[0].set_title("Return Prediction Comparison", loc="left", fontsize=13, pad=12)
    axes[0].legend(frameon=False, labelcolor=TEXT, loc="upper right")

    axes[1].plot(x_axis, first_result["y_true_prices"], label="Actual Price", linewidth=2.2, color=ACTUAL)
    for result in results:
        color = COMPARISON_COLORS.get(result["model_type"], PRICE_LINE)
        axes[1].plot(x_axis, result["y_pred_prices"], label=f"{result['model_type']} Price", linewidth=1.7, color=color)
    axes[1].set_title("Price Reconstruction Comparison", loc="left", fontsize=13, pad=12)
    axes[1].legend(frameon=False, labelcolor=TEXT, loc="upper right")

    axes[2].set_facecolor(PANEL_BG)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    for spine in axes[2].spines.values():
        spine.set_color(GRID)
    axes[2].text(0.02, 0.78, "Generated Comparison Explanation", fontsize=12, fontweight="bold", color=TEXT, transform=axes[2].transAxes)
    axes[2].text(0.02, 0.58, fill(explanation, width=125), fontsize=10.2, color=MUTED, transform=axes[2].transAxes, va="top")

    figure.tight_layout(pad=1.4)

    if show:
        plt.show()

    return {
        "figure": figure,
        "explanation": explanation,
    }


def plot_forecast_result(result, show=True):
    explanation = summarize_forecast_result(result)

    historical_x = np.arange(len(result["historical_prices"]))
    future_x = np.arange(
        len(result["historical_prices"]),
        len(result["historical_prices"]) + len(result["future_prices"]),
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(13, 7.5),
        gridspec_kw={"height_ratios": [1.35, 0.75]},
    )
    _apply_dark_figure(figure)

    _style_axes(axes[0])
    axes[0].plot(historical_x, result["historical_prices"], label="Historical Price", linewidth=2.2, color=ACTUAL)
    axes[0].plot(future_x, result["future_prices"], label=f"{result['model_type']} Forecast", linewidth=2.0, color=PRICE_LINE)
    axes[0].axvline(historical_x[-1], color=GRID, linestyle="--", linewidth=1.2)
    axes[0].set_title(f"{result['model_type']} Forecast", loc="left", fontsize=13, pad=12)
    axes[0].legend(frameon=False, labelcolor=TEXT, loc="upper left")

    axes[1].set_facecolor(PANEL_BG)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for spine in axes[1].spines.values():
        spine.set_color(GRID)
    axes[1].text(0.02, 0.78, "Generated Forecast Explanation", fontsize=12, fontweight="bold", color=TEXT, transform=axes[1].transAxes)
    axes[1].text(0.02, 0.58, fill(explanation, width=125), fontsize=10.2, color=MUTED, transform=axes[1].transAxes, va="top")

    figure.tight_layout(pad=1.4)

    if show:
        plt.show()

    return {
        "figure": figure,
        "explanation": explanation,
    }


def format_result_summary(result):
    return (
        f"Model: {result['model_type']}\n"
        f"Status: {result['status']}\n"
        f"Return RMSE: {result['return_rmse']:.6f}\n"
        f"Return MAE: {result['return_mae']:.6f}\n"
        f"Price RMSE: {result['price_rmse']:.4f}\n"
        f"Price MAE: {result['price_mae']:.4f}\n"
        f"Price MAPE: {result['price_mape']:.2f}%\n"
        f"Features: {', '.join(result['feature_columns'])}\n"
        f"Saved model: {result['model_path']}\n"
    )
