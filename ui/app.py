import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from services.file_service import get_dataset_files, get_full_path, import_dataset
from services.prediction_service import run_prediction
from services.training_service import get_training_feature_columns, run_training_pipeline
from visualization.plotter import (
    format_result_summary,
    plot_forecast_result,
    plot_training_result,
)


PALETTE = {
    "bg": "#07111f",
    "surface": "#0d1b2a",
    "surface_alt": "#10263b",
    "surface_soft": "#13304a",
    "border": "#23476a",
    "text": "#e8f1fb",
    "muted": "#8ea8c5",
    "accent": "#4cc9f0",
    "accent_2": "#8b5cf6",
    "accent_3": "#ffb703",
    "success": "#3ecf8e",
    "warning": "#ff7a59",
    "danger": "#ff5d73",
    "shadow": "#050b14",
}


def create_card(parent, *, bg=None, border=None, padx=18, pady=18):
    outer = tk.Frame(parent, bg=border or PALETTE["border"], bd=0, highlightthickness=0)
    inner = tk.Frame(outer, bg=bg or PALETTE["surface"], bd=0, highlightthickness=0)
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    content = tk.Frame(inner, bg=bg or PALETTE["surface"], bd=0)
    content.pack(fill="both", expand=True, padx=padx, pady=pady)
    return outer, content


def append_output(message):
    output_box.insert(tk.END, message)
    output_box.see(tk.END)


def set_text_widget(widget, message):
    widget.config(state=tk.NORMAL)
    widget.delete("1.0", tk.END)
    widget.insert("1.0", message.strip() + "\n")
    widget.config(state=tk.DISABLED)


def set_busy_state(is_busy):
    button_state = tk.DISABLED if is_busy else tk.NORMAL
    combo_state = tk.DISABLED if is_busy else "readonly"

    train_button.config(state=button_state)
    forecast_button.config(state=button_state)
    upload_button.config(state=button_state)
    dataset_dropdown.config(state=combo_state)
    model_dropdown.config(state=combo_state)

    status_badge_var.set("Working..." if is_busy else "Ready")
    status_badge.config(
        bg=PALETTE["accent_3"] if is_busy else PALETTE["success"],
        fg=PALETTE["bg"],
    )


def refresh_dataset_dropdown(selected_name=None):
    dataset_files = get_dataset_files()
    dataset_dropdown["values"] = dataset_files
    dataset_count_var.set(f"{len(dataset_files)} datasets loaded")

    if selected_name and selected_name in dataset_files:
        dataset_var.set(selected_name)
    elif dataset_files and dataset_var.get() not in dataset_files:
        dataset_var.set(dataset_files[0])

    selection_hint_var.set(
        "Upload a new CSV or choose a dataset and model to begin."
        if dataset_files
        else "No datasets found yet. Upload a CSV to get started."
    )




def run_in_thread(worker, on_success, on_error):
    def runner():
        try:
            result = worker()
            root.after(0, lambda: on_success(result))
        except Exception as error:
            root.after(0, lambda: on_error(error))

    threading.Thread(target=runner, daemon=True).start()


def update_metric_cards(metrics):
    for key, value in metrics.items():
        metric_vars[key].set(value)


def update_story_panel(title, body):
    story_title_var.set(title)
    set_text_widget(story_text, body)


def run_training():
    if not dataset_var.get():
        messagebox.showerror("Error", "Select a dataset")
        return

    file_name = dataset_var.get()
    model_type = model_var.get()
    file_path = get_full_path(file_name)

    set_busy_state(True)
    append_output(f"\nTraining started for {file_name} using {model_type}...\n")
    headline_var.set(f"Running {model_type} on {file_name}")

    run_in_thread(
        worker=lambda: run_training_pipeline(file_path, model_type),
        on_success=handle_training_success,
        on_error=handle_async_error,
    )


def handle_training_success(result):
    try:
        chart_payload = plot_training_result(result)
        explanation = chart_payload["explanation"]

        update_metric_cards(
            {
                "status": result["status"].title(),
                "return_rmse": f"{result['return_rmse']:.6f}",
                "return_mae": f"{result['return_mae']:.6f}",
                "price_rmse": f"{result['price_rmse']:.2f}",
                "price_mae": f"{result['price_mae']:.2f}",
                "price_mape": f"{result['price_mape']:.2f}%",
            }
        )
        update_story_panel("Generated Chart Explanation", explanation)
        append_output("\n=== TRAINING RESULT ===\n")
        append_output(format_result_summary(result))
        append_output("\nChart Explanation:\n")
        append_output(explanation + "\n")
        headline_var.set(f"{result['model_type']} evaluation completed")
    finally:
        set_busy_state(False)


def run_forecast():
    if not dataset_var.get():
        messagebox.showerror("Error", "Select a dataset")
        return

    file_name = dataset_var.get()
    model_type = model_var.get()
    file_path = get_full_path(file_name)

    set_busy_state(True)
    append_output(f"\nForecast started for {file_name} using {model_type}...\n")
    headline_var.set(f"Generating {model_type} forecast for {file_name}")

    run_in_thread(
        worker=lambda: run_prediction(file_path, model_type=model_type, days=30),
        on_success=handle_forecast_success,
        on_error=handle_async_error,
    )


def handle_forecast_success(result):
    try:
        chart_payload = plot_forecast_result(result)
        explanation = chart_payload["explanation"]
        last_close = result["historical_prices"][-1]
        forecast_close = result["future_prices"][-1]
        forecast_change = ((forecast_close - last_close) / last_close) * 100 if last_close else 0.0

        update_metric_cards(
            {
                "status": result["status"].title(),
                "return_rmse": "Forecast",
                "return_mae": f"{len(result['future_prices'])} days",
                "price_rmse": f"{last_close:.2f}",
                "price_mae": f"{forecast_close:.2f}",
                "price_mape": f"{forecast_change:.2f}%",
            }
        )
        update_story_panel("Generated Forecast Explanation", explanation)
        append_output("\n=== FORECAST RESULT ===\n")
        append_output(
            f"Model: {result['model_type']}\n"
            f"Status: {result['status']}\n"
            f"Saved model: {result['model_path']}\n"
            f"Forecast days: {len(result['future_prices'])}\n"
            f"Projected move vs last close: {forecast_change:.2f}%\n"
            f"Features: {', '.join(result['feature_columns'])}\n\n"
        )
        append_output("Chart Explanation:\n")
        append_output(explanation + "\n")
        headline_var.set(f"{result['model_type']} forecast ready")
    finally:
        set_busy_state(False)


def handle_async_error(error):
    set_busy_state(False)
    status_badge_var.set("Issue")
    status_badge.config(bg=PALETTE["danger"], fg=PALETTE["text"])
    messagebox.showerror("Error", str(error))


def upload_file():
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not file_path:
        return

    try:
        imported_name = import_dataset(file_path)
        refresh_dataset_dropdown(imported_name)
        append_output(
            f"\nUploaded dataset ready: {imported_name}\n"
            "The dataset list has been refreshed and the new file is selected.\n"
        )
        headline_var.set(f"Dataset imported: {imported_name}")
        status_badge_var.set("Uploaded")
        status_badge.config(bg=PALETTE["accent"], fg=PALETTE["bg"])
    except Exception as error:
        messagebox.showerror("Upload Error", str(error))


def build_metric_card(parent, title, key, accent):
    card, content = create_card(parent, bg=PALETTE["surface_alt"], border=PALETTE["border"], padx=14, pady=14)
    card.pack(side=tk.LEFT, fill="both", expand=True, padx=6)

    accent_bar = tk.Frame(content, bg=accent, height=4)
    accent_bar.pack(fill="x", pady=(0, 12))

    tk.Label(
        content,
        text=title,
        bg=PALETTE["surface_alt"],
        fg=PALETTE["muted"],
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w")

    value_var = tk.StringVar(value="--")
    tk.Label(
        content,
        textvariable=value_var,
        bg=PALETTE["surface_alt"],
        fg=PALETTE["text"],
        font=("Segoe UI Semibold", 17),
    ).pack(anchor="w", pady=(8, 2))

    metric_vars[key] = value_var


root = tk.Tk()
root.title("Stock Intelligence Studio")
root.geometry("1380x860")
root.minsize(1240, 760)
root.configure(bg=PALETTE["bg"])

style = ttk.Style(root)
style.theme_use("clam")
style.configure(
    "Dashboard.TCombobox",
    fieldbackground=PALETTE["surface_alt"],
    background=PALETTE["surface_alt"],
    foreground=PALETTE["text"],
    bordercolor=PALETTE["border"],
    lightcolor=PALETTE["border"],
    darkcolor=PALETTE["border"],
    arrowcolor=PALETTE["accent"],
    padding=8,
)
style.map(
    "Dashboard.TCombobox",
    fieldbackground=[("readonly", PALETTE["surface_alt"])],
    foreground=[("readonly", PALETTE["text"])],
)

root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)

headline_var = tk.StringVar(value="Beautiful, faster stock modeling from one clean dashboard")
dataset_count_var = tk.StringVar(value="0 datasets loaded")
selection_hint_var = tk.StringVar(value="Choose a dataset, choose a model, then train or forecast.")
feature_header_var = tk.StringVar(value="Training Columns")
story_title_var = tk.StringVar(value="Generated Chart Explanation")
status_badge_var = tk.StringVar(value="Ready")
metric_vars = {}

header_outer, header = create_card(root, bg=PALETTE["surface"], border=PALETTE["border"], padx=24, pady=20)
header_outer.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 12))
header.grid_columnconfigure(0, weight=1)

badge = tk.Label(
    header,
    text="AI STOCK PREDICTION STUDIO",
    bg=PALETTE["accent"],
    fg=PALETTE["bg"],
    font=("Segoe UI", 9, "bold"),
    padx=12,
    pady=6,
)
badge.grid(row=0, column=0, sticky="w")

status_badge = tk.Label(
    header,
    textvariable=status_badge_var,
    bg=PALETTE["success"],
    fg=PALETTE["bg"],
    font=("Segoe UI", 9, "bold"),
    padx=12,
    pady=6,
)
status_badge.grid(row=0, column=1, sticky="e")

tk.Label(
    header,
    text="Market Pulse Command Center",
    bg=PALETTE["surface"],
    fg=PALETTE["text"],
    font=("Segoe UI Semibold", 24),
).grid(row=1, column=0, sticky="w", pady=(14, 6))

tk.Label(
    header,
    textvariable=headline_var,
    bg=PALETTE["surface"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 11),
).grid(row=2, column=0, sticky="w")

tk.Label(
    header,
    textvariable=dataset_count_var,
    bg=PALETTE["surface"],
    fg=PALETTE["accent"],
    font=("Segoe UI", 10, "bold"),
).grid(row=2, column=1, sticky="e")

body = tk.Frame(root, bg=PALETTE["bg"])
body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
body.grid_columnconfigure(0, weight=0)
body.grid_columnconfigure(1, weight=1)
body.grid_rowconfigure(0, weight=1)

left_column = tk.Frame(body, bg=PALETTE["bg"], width=360)
left_column.grid(row=0, column=0, sticky="nsw", padx=(0, 14))
left_column.grid_propagate(False)

right_column = tk.Frame(body, bg=PALETTE["bg"])
right_column.grid(row=0, column=1, sticky="nsew")
right_column.grid_columnconfigure(0, weight=1)
right_column.grid_rowconfigure(2, weight=1)

control_outer, control_card = create_card(left_column, bg=PALETTE["surface_alt"], border=PALETTE["border"], padx=18, pady=18)
control_outer.pack(fill="x", pady=(0, 14))

tk.Label(
    control_card,
    text="Studio Controls",
    bg=PALETTE["surface_alt"],
    fg=PALETTE["text"],
    font=("Segoe UI Semibold", 16),
).pack(anchor="w")

tk.Label(
    control_card,
    textvariable=selection_hint_var,
    bg=PALETTE["surface_alt"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 10),
    wraplength=290,
    justify="left",
).pack(anchor="w", pady=(6, 18))

tk.Label(
    control_card,
    text="Dataset",
    bg=PALETTE["surface_alt"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 9, "bold"),
).pack(anchor="w")

dataset_var = tk.StringVar()
dataset_dropdown = ttk.Combobox(
    control_card,
    textvariable=dataset_var,
    style="Dashboard.TCombobox",
    state="readonly",
)
dataset_dropdown.pack(fill="x", pady=(8, 16))
dataset_dropdown.bind("<<ComboboxSelected>>")

tk.Label(
    control_card,
    text="Model",
    bg=PALETTE["surface_alt"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 9, "bold"),
).pack(anchor="w")

model_var = tk.StringVar(value="Random Forest")
model_dropdown = ttk.Combobox(
    control_card,
    textvariable=model_var,
    values=["Random Forest", "Linear Regression", "LSTM"],
    style="Dashboard.TCombobox",
    state="readonly",
)
model_dropdown.pack(fill="x", pady=(8, 18))
model_dropdown.bind("<<ComboboxSelected>>")

button_row = tk.Frame(control_card, bg=PALETTE["surface_alt"])
button_row.pack(fill="x")

train_button = tk.Button(
    button_row,
    text="Train Model",
    command=run_training,
    bg=PALETTE["accent"],
    fg=PALETTE["bg"],
    activebackground="#7ad7f5",
    activeforeground=PALETTE["bg"],
    relief="flat",
    bd=0,
    padx=18,
    pady=12,
    font=("Segoe UI", 10, "bold"),
    cursor="hand2",
)
train_button.pack(fill="x", pady=(0, 10))

forecast_button = tk.Button(
    button_row,
    text="Forecast 30 Days",
    command=run_forecast,
    bg=PALETTE["accent_2"],
    fg=PALETTE["text"],
    activebackground="#9d77ff",
    activeforeground=PALETTE["text"],
    relief="flat",
    bd=0,
    padx=18,
    pady=12,
    font=("Segoe UI", 10, "bold"),
    cursor="hand2",
)
forecast_button.pack(fill="x", pady=(0, 10))

upload_button = tk.Button(
    button_row,
    text="Upload CSV",
    command=upload_file,
    bg=PALETTE["surface_soft"],
    fg=PALETTE["text"],
    activebackground="#1a3d5e",
    activeforeground=PALETTE["text"],
    relief="flat",
    bd=0,
    padx=18,
    pady=12,
    font=("Segoe UI", 10, "bold"),
    cursor="hand2",
)
upload_button.pack(fill="x")

metrics_outer, metrics_card = create_card(right_column, bg=PALETTE["surface"], border=PALETTE["border"], padx=16, pady=16)
metrics_outer.grid(row=0, column=0, sticky="ew", pady=(0, 14))

tk.Label(
    metrics_card,
    text="Live Performance Snapshot",
    bg=PALETTE["surface"],
    fg=PALETTE["text"],
    font=("Segoe UI Semibold", 16),
).pack(anchor="w")

tk.Label(
    metrics_card,
    text="Training metrics and forecast highlights update here after every run.",
    bg=PALETTE["surface"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 10),
).pack(anchor="w", pady=(6, 14))

metric_row = tk.Frame(metrics_card, bg=PALETTE["surface"])
metric_row.pack(fill="x")

build_metric_card(metric_row, "State", "status", PALETTE["success"])
build_metric_card(metric_row, "Return RMSE", "return_rmse", PALETTE["accent"])
build_metric_card(metric_row, "Return MAE", "return_mae", PALETTE["accent_2"])
build_metric_card(metric_row, "Price RMSE", "price_rmse", PALETTE["accent_3"])
build_metric_card(metric_row, "Price MAE", "price_mae", PALETTE["warning"])
build_metric_card(metric_row, "Price MAPE", "price_mape", PALETTE["danger"])

story_outer, story_card = create_card(right_column, bg=PALETTE["surface_alt"], border=PALETTE["border"], padx=18, pady=18)
story_outer.grid(row=1, column=0, sticky="ew", pady=(0, 14))

tk.Label(
    story_card,
    textvariable=story_title_var,
    bg=PALETTE["surface_alt"],
    fg=PALETTE["text"],
    font=("Segoe UI Semibold", 16),
).pack(anchor="w")

tk.Label(
    story_card,
    text="Every chart now comes with an auto-generated interpretation so you can understand the shape, quality, and likely behavior without reading raw lines alone.",
    bg=PALETTE["surface_alt"],
    fg=PALETTE["muted"],
    font=("Segoe UI", 10),
    wraplength=780,
    justify="left",
).pack(anchor="w", pady=(6, 12))

story_text = tk.Text(
    story_card,
    height=8,
    bg=PALETTE["surface"],
    fg=PALETTE["text"],
    insertbackground=PALETTE["text"],
    relief="flat",
    bd=0,
    highlightthickness=0,
    wrap="word",
    font=("Segoe UI", 10),
    padx=14,
    pady=14,
)
story_text.pack(fill="both", expand=True)
story_text.config(state=tk.DISABLED)
update_story_panel(
    "Generated Chart Explanation",
    "Run a model or generate a forecast and the app will place an explanation here, while also embedding the same explanation directly inside the chart window.",
)

output_outer, output_card = create_card(right_column, bg=PALETTE["surface"], border=PALETTE["border"], padx=18, pady=18)
output_outer.grid(row=2, column=0, sticky="nsew")
output_card.grid_rowconfigure(1, weight=1)
output_card.grid_columnconfigure(0, weight=1)

tk.Label(
    output_card,
    text="Activity Feed",
    bg=PALETTE["surface"],
    fg=PALETTE["text"],
    font=("Segoe UI Semibold", 16),
).grid(row=0, column=0, sticky="w")

output_scrollbar = tk.Scrollbar(output_card, bg=PALETTE["surface"], troughcolor=PALETTE["surface_alt"], activebackground=PALETTE["accent"])
output_scrollbar.grid(row=1, column=1, sticky="ns")

output_box = tk.Text(
    output_card,
    yscrollcommand=output_scrollbar.set,
    bg=PALETTE["surface_alt"],
    fg=PALETTE["text"],
    insertbackground=PALETTE["text"],
    relief="flat",
    bd=0,
    highlightthickness=0,
    wrap="word",
    font=("JetBrains Mono", 10),
    padx=16,
    pady=16,
)
output_box.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
output_scrollbar.config(command=output_box.yview)

refresh_dataset_dropdown()
update_metric_cards(
    {
        "status": "Ready",
        "return_rmse": "--",
        "return_mae": "--",
        "price_rmse": "--",
        "price_mae": "--",
        "price_mape": "--",
    }
)
append_output(
    "Studio booted successfully.\n"
    "Choose a dataset, select a model, and run training to see live metrics, visual charts, and generated narrative explanations.\n"
)

root.mainloop()
