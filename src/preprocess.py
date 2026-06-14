"""
Data Preprocessing — Climate Change Prediction
Handles data download, cleaning, and EDA
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import urllib.request

DATA_DIR  = "data"
DATA_PATH = os.path.join(DATA_DIR, "global_temperature.csv")

os.makedirs(DATA_DIR, exist_ok=True)


def download_nasa_data():
    """
    Download NASA GISS Surface Temperature data.
    Source: https://data.giss.nasa.gov/gistemp/
    Falls back to synthetic data if download fails.
    """
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    raw_path = os.path.join(DATA_DIR, "nasa_raw.csv")

    try:
        print("[INFO] Downloading NASA GISS data...")
        urllib.request.urlretrieve(url, raw_path)
        df = _parse_nasa(raw_path)
        df.to_csv(DATA_PATH, index=False)
        print(f"[INFO] NASA data saved to {DATA_PATH} ({len(df)} records)")
        return df
    except Exception as e:
        print(f"[WARN] Download failed ({e}). Using synthetic data.")
        return generate_synthetic_data()


def _parse_nasa(path):
    """Parse NASA GISS CSV format into clean monthly time series."""
    raw = pd.read_csv(path, skiprows=1, na_values=["***"])
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    records = []
    for _, row in raw.iterrows():
        year = int(row["Year"])
        if year > 2100:
            continue
        for i, m in enumerate(months):
            val = row.get(m, np.nan)
            if pd.notna(val):
                records.append({
                    "Date": pd.Timestamp(year=year, month=i+1, day=1),
                    "Temperature_Anomaly": float(val)
                })
    df = pd.DataFrame(records).sort_values("Date").reset_index(drop=True)
    return df


def generate_synthetic_data():
    """Generate realistic synthetic data (used as fallback)."""
    np.random.seed(42)
    dates = pd.date_range("1880-01-01", "2024-12-01", freq="MS")
    n     = len(dates)
    trend    = np.linspace(-0.5, 1.2, n)
    months   = np.array([d.month for d in dates])
    seasonal = 0.3 * np.sin(2 * np.pi * (months - 7) / 12)
    noise    = np.random.normal(0, 0.15, n)
    df = pd.DataFrame({"Date": dates, "Temperature_Anomaly": np.round(trend + seasonal + noise, 4)})
    df.to_csv(DATA_PATH, index=False)
    print(f"[INFO] Synthetic data saved to {DATA_PATH}")
    return df


def load_and_clean():
    """Load from disk or generate if missing. Return clean DataFrame."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    else:
        print("[INFO] No data found. Generating synthetic data...")
        df = generate_synthetic_data()

    df = df.dropna(subset=["Temperature_Anomaly"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Fill small gaps with interpolation
    df["Temperature_Anomaly"] = df["Temperature_Anomaly"].interpolate(method="linear")
    return df


def run_eda(df):
    """Exploratory Data Analysis — generates eda.png in results/."""
    os.makedirs("results", exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Exploratory Data Analysis — Global Temperature Anomaly", fontsize=14, fontweight="bold")

    # 1. Full time series
    ax = axes[0, 0]
    ax.plot(df["Date"], df["Temperature_Anomaly"], color="#2196F3", linewidth=0.8, alpha=0.7)
    z = np.polyfit(range(len(df)), df["Temperature_Anomaly"], 1)
    trend_line = np.poly1d(z)(range(len(df)))
    ax.plot(df["Date"], trend_line, "r--", linewidth=2, label=f"Trend (+{z[0]*1200:.2f}°C/century)")
    ax.set_title("Global Temperature Anomaly (Full History)")
    ax.set_xlabel("Year"); ax.set_ylabel("Anomaly (°C)")
    ax.legend(); ax.grid(alpha=0.3)

    # 2. Decadal averages
    ax = axes[0, 1]
    df["Decade"] = (df["Date"].dt.year // 10) * 10
    dec_avg = df.groupby("Decade")["Temperature_Anomaly"].mean()
    ax.bar(dec_avg.index, dec_avg.values, width=8, color="#4CAF50", alpha=0.8, edgecolor="white")
    ax.set_title("Decadal Average Temperature Anomaly")
    ax.set_xlabel("Decade"); ax.set_ylabel("Avg Anomaly (°C)")
    ax.grid(axis="y", alpha=0.3)

    # 3. Seasonal pattern
    ax = axes[1, 0]
    df["Month"] = df["Date"].dt.month
    monthly = df.groupby("Month")["Temperature_Anomaly"].mean()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    ax.plot(month_names, monthly.values, "o-", color="#FF5722", linewidth=2, markersize=6)
    ax.fill_between(range(12), monthly.values, alpha=0.15, color="#FF5722")
    ax.set_xticks(range(12)); ax.set_xticklabels(month_names)
    ax.set_title("Average Seasonal Pattern")
    ax.set_xlabel("Month"); ax.set_ylabel("Avg Anomaly (°C)")
    ax.grid(alpha=0.3)

    # 4. Rolling average (5-year)
    ax = axes[1, 1]
    roll = df.set_index("Date")["Temperature_Anomaly"].rolling("1825D").mean()
    ax.plot(df["Date"], df["Temperature_Anomaly"], color="#2196F3", alpha=0.3, linewidth=0.8, label="Monthly")
    ax.plot(roll.index, roll.values, color="#E91E63", linewidth=2, label="5-Year Rolling Avg")
    ax.set_title("5-Year Rolling Average")
    ax.set_xlabel("Year"); ax.set_ylabel("Anomaly (°C)")
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = "results/eda.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[INFO] EDA plot saved → {out}")
    plt.show()

    # Stats
    print("\n📊 Dataset Statistics:")
    print(df["Temperature_Anomaly"].describe().round(4).to_string())
    print(f"\nDate range : {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"Total records : {len(df)}")


if __name__ == "__main__":
    # Try NASA download first, else use synthetic
    try:
        df = download_nasa_data()
    except Exception:
        df = load_and_clean()

    run_eda(df)
    print("\n✅ Preprocessing complete. Run src/model.py to train.")
