import sys

from services.file_service import get_dataset_files, get_full_path
from services.training_service import run_model_comparison
from visualization.plotter import (
    format_result_summary,
    plot_model_comparison,
)


def resolve_dataset_from_args():
    dataset_files = get_dataset_files()
    if not dataset_files:
        raise ValueError("No datasets found in the datasets folder.")

    if len(sys.argv) >= 2:
        requested = sys.argv[1]
        for dataset_name in dataset_files:
            if requested.lower() in dataset_name.lower():
                return dataset_name
        raise ValueError(f"Dataset matching '{requested}' was not found.")

    return dataset_files[0]


def main():
    dataset_name = resolve_dataset_from_args()
    file_path = get_full_path(dataset_name)

    print("\n===== MODEL TRAINING PIPELINE =====\n")
    print(f"Dataset: {dataset_name}\n")

    results = run_model_comparison(file_path)

    print("===== MODEL COMPARISON =====\n")
    for result in results:
        print(format_result_summary(result))

    comparison_payload = plot_model_comparison(results)
    if comparison_payload:
        print("Generated Comparison Explanation:\n")
        print(comparison_payload["explanation"])
        print()

    print("\n===== PIPELINE COMPLETE =====\n")


if __name__ == "__main__":
    main()
