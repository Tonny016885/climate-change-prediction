"""
Visualization Utilities — Climate Change Prediction
Run separately to regenerate charts from saved results.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RESULTS_DIR = "results"
DATA_PATH   = "data/global_temperature.csv"
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_co2_correlation():
    """
    Plot simulated CO2 vs Temperature correlation.
    Replace with real Mauna Loa CO2 data for extra marks!
    """
    np.random.seed(42)
    years = np.arange(1958, 2025)
    co2   = 315 + (years - 1958) * 2.1 + np.random.normal(0, 1.5, len(years))
    temp  = -0.1 + (co2 - 315) * 0.012 + np.random.normal(0, 0.08, len(years))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CO₂ vs Global Temperature", fontsize=13, fontweight="bold")

    ax1.plot(years, co2, color="#FF5722", linewidth=2, label="CO₂ (ppm)")
    ax1b = ax1.twinx()
    ax1b.plot(years, temp, color="#2196F3", linewidth=2, label="Temp Anomaly (°C)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("CO₂ (ppm)", color="#FF5722")
    ax1b.set_ylabel("Temp Anomaly (°C)", color="#2196F3")
    ax1.set_title("Dual-Axis: CO₂ and Temperature")
    ax1.grid(alpha=0.3)

    ax2.scatter(co2, temp, c=years, cmap="RdYlBu_r", alpha=0.7, s=40)
    z = np.polyfit(co2, temp, 1)
    x_line = np.linspace(co2.min(), co2.max(), 100)
    ax2.plot(x_line, np.poly1d(z)(x_line), "r--", linewidth=2)
    sm = plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(years.min(), years.max()))
    fig.colorbar(sm, ax=ax2, label="Year")
    ax2.set_xlabel("CO₂ (ppm)")
    ax2.set_ylabel("Temp Anomaly (°C)")
    ax2.set_title("Correlation Scatter")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "co2_temperature_correlation.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved → {out}")
    plt.show()


def plot_warming_heatmap():
    """Annual temperature anomaly heatmap by year and month."""
    if not os.path.exists(DATA_PATH):
        print("[WARN] data/global_temperature.csv not found. Run preprocess.py first.")
        return

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df["Year"]  = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    pivot = df[df["Year"] >= 1950].pivot_table(
        values="Temperature_Anomaly", index="Year", columns="Month", aggfunc="mean"
    )
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1.5)
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_names)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title("Monthly Temperature Anomaly Heatmap (1950–Present)", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Temp Anomaly (°C)", shrink=0.8)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "warming_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved → {out}")
    plt.show()


if __name__ == "__main__":
    plot_co2_correlation()
    plot_warming_heatmap()
    print("\n✅ All visualizations saved in results/")
