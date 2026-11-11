import tkinter as tk
from tkinter import ttk, messagebox
import sqlite3
import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import linear_regression as lr
print("DEBUG: Linear regression imported successfully")
root = tk.Tk()
print("DEBUG: Dashboard window created")
root.title("Stock Prediction Dashboard")
root.geometry("1100x750")

results_data = None

title = tk.Label(
    root,
    text="Stock Prediction Dashboard",
    font=("Arial", 22, "bold")
)
title.pack(pady=15)

controls = tk.Frame(root)
controls.pack(pady=10)

tk.Label(controls, text="Select stock:").pack(side="left", padx=5)

stock_choice = tk.StringVar(value="AAPL")

stock_menu = ttk.Combobox(
    controls,
    textvariable=stock_choice,
    values=["AAPL", "MSFT", "NVDA"],
    state="readonly",
    width=10
)
stock_menu.pack(side="left", padx=5)

metrics_label = tk.Label(
    root,
    text="Click Run Model to begin.",
    font=("Arial", 12)
)
metrics_label.pack(pady=10)

figure = Figure(figsize=(10, 5), dpi=100)

actual_plot = figure.add_subplot(121)
coefficient_plot = figure.add_subplot(122)

canvas = FigureCanvasTkAgg(figure, master=root)
canvas.get_tk_widget().pack(fill="both", expand=True)


def run_model():
    global results_data

    try:
        # Use the existing trained regression model
        data = lr.test.copy()

        # Generate predictions
        data["predicted_return"] = lr.final_model.predict(
            data[lr.best_features]
        )

        # Save results for the dashboard
        results_data = {
            "results": data,
            "features": lr.best_features,
            "coefficients": lr.final_model.coef_
        }

        update_dashboard()

    except Exception as e:
        messagebox.showerror(
            "Model Error",
            str(e)
        )

def update_dashboard():
    if results_data is None:
        return

    symbol = stock_choice.get()
    data = results_data["results"]

    stock_data = data[data["symbol"] == symbol].copy()

    if stock_data.empty:
        messagebox.showerror(
            "No Data",
            f"No testing data found for {symbol}."
        )
        return

    actual = stock_data["future_return"]
    predicted = stock_data["predicted_return"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    direction = (
        (np.sign(actual) == np.sign(predicted)).mean() * 100
    )

    metrics_label.config(
        text=(
            f"{symbol} | MAE: {mae:.5f} | "
            f"RMSE: {rmse:.5f} | R²: {r2:.4f} | "
            f"Direction Accuracy: {direction:.2f}%"
        )
    )

    actual_plot.clear()

    actual_plot.plot(
        actual.iloc[:200].to_numpy(),
        label="Actual Return"
    )

    actual_plot.plot(
        predicted.iloc[:200].to_numpy(),
        label="Predicted Return"
    )

    actual_plot.set_title(f"{symbol}: Actual vs Predicted")
    actual_plot.set_xlabel("Testing Records")
    actual_plot.set_ylabel("Future Return")
    actual_plot.legend()

    coefficient_plot.clear()

    coefficient_plot.barh(
        results_data["features"],
        results_data["coefficients"]
    )

    coefficient_plot.set_title("Regression Coefficients")
    coefficient_plot.set_xlabel("Coefficient")

    figure.tight_layout()
    canvas.draw()


run_button = tk.Button(
    controls,
    text="Run Model",
    command=run_model,
    font=("Arial", 11),
    padx=15
)
run_button.pack(side="left", padx=10)

stock_menu.bind(
    "<<ComboboxSelected>>",
    lambda event: update_dashboard()
)

root.mainloop()
print("DEBUG: Starting dashboard window")