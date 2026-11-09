"""
Creates a flowchart of the machine-learning workflow in check_dates_improved.py.

Run from the same folder as check_dates_improved.py:
    python visual_model.py

Output:
    stock_model_plots/machine_learning_model_diagram.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def create_model_diagram():
    output_folder = Path("stock_model_plots")
    output_folder.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 12)
    ax.axis("off")

    def add_box(x, y, width, height, title, details="", facecolor="#EAF2F8"):
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.18,rounding_size=0.18",
            linewidth=1.6,
            edgecolor="#24445C",
            facecolor=facecolor,
        )
        ax.add_patch(box)
        ax.text(
            x + width / 2, y + height * 0.68, title,
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="#17324D",
        )
        if details:
            ax.text(
                x + width / 2, y + height * 0.32, details,
                ha="center", va="center", fontsize=8.5,
                color="#263746", linespacing=1.35,
            )

    def add_arrow(start, end, label=None, label_offset=(0, 0)):
        arrow = FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=16,
            linewidth=1.5, color="#526777",
        )
        ax.add_patch(arrow)
        if label:
            mid_x = (start[0] + end[0]) / 2 + label_offset[0]
            mid_y = (start[1] + end[1]) / 2 + label_offset[1]
            ax.text(mid_x, mid_y, label, fontsize=8, ha="center",
                    va="center", color="#34495E",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    ax.text(
        7.5, 11.55, "STOCK RETURN PREDICTION — MACHINE-LEARNING MODEL",
        ha="center", va="center", fontsize=16, fontweight="bold",
        color="#17324D",
    )
    ax.text(
        7.5, 11.1, "Workflow represented by check_dates_improved.py",
        ha="center", va="center", fontsize=10, color="#526777",
    )

    # Main data-processing path.
    add_box(5.1, 9.65, 4.8, 0.9, "1. HISTORICAL STOCK DATA",
            "SQLite database • AAPL, MSFT, NVDA • 5-minute bars")
    add_box(5.1, 8.15, 4.8, 0.9, "2. DATA CLEANING",
            "Remove duplicate timestamps • invalid prices • bad OHLC rows")
    add_box(5.1, 6.55, 4.8, 1.0, "3. FEATURE ENGINEERING",
            "Recent returns • 3/6/12-bar returns • price range\n12-bar volatility • volume ratio")
    add_box(5.1, 4.95, 4.8, 0.95, "4. DEFINE THE PREDICTION TARGET",
            "Future percentage return exactly 15 minutes ahead")
    add_arrow((7.5, 9.65), (7.5, 9.05))
    add_arrow((7.5, 8.15), (7.5, 7.55))
    add_arrow((7.5, 6.55), (7.5, 5.9))

    # Split into training and validation.
    add_box(0.55, 3.35, 4.2, 1.05, "5A. TRAINING DATA",
            "Jan–Oct 2024\nFit candidate regression models",
            facecolor="#E8F5E9")
    add_box(5.4, 3.35, 4.2, 1.05, "5B. VALIDATION DATA",
            "Nov–Dec 2024\nCompare models using validation MAE",
            facecolor="#FFF4D6")
    add_box(10.25, 3.35, 4.2, 1.05, "5C. FINAL TEST DATA",
            "Jan–Jun 2025\nKept separate for final evaluation",
            facecolor="#FCE8E6")
    add_arrow((7.5, 4.95), (2.65, 4.4))
    add_arrow((7.5, 4.95), (7.5, 4.4))
    add_arrow((7.5, 4.95), (12.35, 4.4))

    # Model selection and final evaluation.
    add_box(2.1, 1.55, 5.0, 1.05, "6. MODEL COMPARISON & SELECTION",
            "Linear Regression vs. Ridge Regression\nDifferent feature sets and Ridge alpha values",
            facecolor="#EDE7F6")
    add_box(8.0, 1.55, 4.9, 1.05, "7. FINAL PREDICTION & EVALUATION",
            "Refit selected model on all 2024 training data\nPredict 2025 returns • calculate MAE, RMSE, R²,\ndirectional accuracy",
            facecolor="#E3F2FD")
    add_arrow((2.65, 3.35), (4.0, 2.6))
    add_arrow((7.5, 3.35), (5.7, 2.6))
    add_arrow((7.1, 2.08), (8.0, 2.08), "best configuration", (0, 0.25))
    add_arrow((12.35, 3.35), (10.5, 2.6))

    ax.text(
        7.5, 0.75,
        "OUTPUT: predicted 15-minute stock returns + performance graphs",
        ha="center", va="center", fontsize=11, fontweight="bold",
        color="#17324D",
    )
    ax.text(
        7.5, 0.3,
        "Note: the model predicts percentage returns, not guaranteed future stock prices.",
        ha="center", va="center", fontsize=8.5, color="#526777",
    )

    fig.savefig(
        output_folder / "machine_learning_model_diagram.png",
        dpi=220, bbox_inches="tight", facecolor="white",
    )
    fig.savefig(
        output_folder / "machine_learning_model_diagram.svg",
        bbox_inches="tight", facecolor="white",
    )
    plt.show()
    plt.close(fig)

    print("Diagram saved to:")
    print((output_folder / "machine_learning_model_diagram.png").resolve())
    print((output_folder / "machine_learning_model_diagram.svg").resolve())


if __name__ == "__main__":
    create_model_diagram()
