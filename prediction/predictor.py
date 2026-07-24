import sys

from services.prediction_service import predict_stock
from visualization.plotter import plot_forecast_result


def main():
    if len(sys.argv) < 2:
        print("\nUsage: python3 prediction/predictor.py <stock_name> [model_type] [days]\n")
        return

    stock_name = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) >= 3 else "Random Forest"
    days = int(sys.argv[3]) if len(sys.argv) >= 4 else 30

    result = predict_stock(stock_name, model_type=model_type, days=days)

    print(f"\nForecast generated for {stock_name}")
    print(f"Model: {result['model_type']}")
    print(f"Status: {result['status']}")
    print(f"Saved model: {result['model_path']}")
    print(f"Forecast horizon: {days} business days\n")

    chart_payload = plot_forecast_result(result)
    print("Generated Forecast Explanation:\n")
    print(chart_payload["explanation"])
    print()


if __name__ == "__main__":
    main()
