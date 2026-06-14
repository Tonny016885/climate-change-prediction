"""
Climate Change Prediction - LSTM Model
Author: [Your Name]
Description: Temperature prediction using LSTM neural network
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
import os
warnings.filterwarnings('ignore')

# ─── Configuration ───────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 12      # 12 months lookback window
EPOCHS          = 100
BATCH_SIZE      = 16
LSTM_UNITS      = 64
DROPOUT_RATE    = 0.2
TEST_SPLIT      = 0.2
RESULTS_DIR     = "results"
DATA_PATH       = "data/global_temperature.csv"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── 1. Load & Preprocess Data ───────────────────────────────────────────────
def load_data(path=DATA_PATH):
    """Load climate dataset. Falls back to synthetic data if file not found."""
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        print(f"[INFO] Loaded dataset: {len(df)} records from {df['Date'].min()} to {df['Date'].max()}")
    else:
        print("[INFO] Dataset not found. Generating synthetic climate data for demo...")
        df = generate_synthetic_data()
    return df


def generate_synthetic_data():
    """Generate realistic synthetic global temperature data (1880-2024)."""
    np.random.seed(42)
    dates = pd.date_range(start="1880-01-01", end="2024-12-01", freq="MS")
    n = len(dates)

    # Long-term warming trend (approx +1.2°C over 144 years)
    trend = np.linspace(-0.5, 1.2, n)

    # Seasonal cycle
    months = np.array([d.month for d in dates])
    seasonal = 0.3 * np.sin(2 * np.pi * (months - 7) / 12)

    # Random noise
    noise = np.random.normal(0, 0.15, n)

    temp = trend + seasonal + noise
    df = pd.DataFrame({"Date": dates, "Temperature_Anomaly": np.round(temp, 4)})
    df.to_csv(DATA_PATH, index=False)
    print(f"[INFO] Synthetic data saved to {DATA_PATH}")
    return df


def create_sequences(data, seq_len=SEQUENCE_LENGTH):
    """Convert time series to supervised learning format."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)


# ─── 2. Build LSTM Model ─────────────────────────────────────────────────────
def build_model(input_shape):
    """Build stacked LSTM model."""
    model = Sequential([
        LSTM(LSTM_UNITS, return_sequences=True, input_shape=input_shape),
        Dropout(DROPOUT_RATE),
        LSTM(LSTM_UNITS // 2, return_sequences=False),
        Dropout(DROPOUT_RATE),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    print("\n[INFO] Model Architecture:")
    model.summary()
    return model


# ─── 3. Train & Evaluate ─────────────────────────────────────────────────────
def train_and_evaluate():
    # Load data
    df = load_data()
    values = df["Temperature_Anomaly"].values.reshape(-1, 1)

    # Scale to [0, 1]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    # Create sequences
    X, y = create_sequences(scaled)
    split = int(len(X) * (1 - TEST_SPLIT))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n[INFO] Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    # Build model
    model = build_model((SEQUENCE_LENGTH, 1))

    # Callbacks
    callbacks = [
        EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(patience=7, factor=0.5, verbose=1)
    ]

    # Train
    print("\n[INFO] Training LSTM model...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    # Predict
    y_pred_scaled = model.predict(X_test)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_actual = scaler.inverse_transform(y_test)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mae  = mean_absolute_error(y_actual, y_pred)
    r2   = r2_score(y_actual, y_pred)
    print(f"\n📊 Results:")
    print(f"   RMSE : {rmse:.4f}°C")
    print(f"   MAE  : {mae:.4f}°C")
    print(f"   R²   : {r2:.4f}")

    # Dates for test period
    test_dates = df["Date"].values[split + SEQUENCE_LENGTH:]

    return model, scaler, history, y_actual, y_pred, test_dates, df


# ─── 4. Future Forecast ──────────────────────────────────────────────────────
def forecast_future(model, scaler, df, months=60):
    """Forecast next N months using recursive prediction."""
    values = df["Temperature_Anomaly"].values.reshape(-1, 1)
    scaled = scaler.transform(values)
    last_seq = scaled[-SEQUENCE_LENGTH:].reshape(1, SEQUENCE_LENGTH, 1)

    future_preds = []
    seq = last_seq.copy()
    for _ in range(months):
        pred = model.predict(seq, verbose=0)
        future_preds.append(pred[0, 0])
        seq = np.roll(seq, -1, axis=1)
        seq[0, -1, 0] = pred[0, 0]

    future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))
    last_date = df["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=months, freq="MS")
    return future_dates, future_preds.flatten()


# ─── 5. Visualizations ───────────────────────────────────────────────────────
def plot_all(history, y_actual, y_pred, test_dates, df, future_dates, future_preds):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Climate Change Prediction — LSTM Model Results", fontsize=16, fontweight="bold", y=1.02)
    plt.rcParams.update({"font.size": 11})

    # 1. Training History
    ax = axes[0, 0]
    ax.plot(history.history["loss"], label="Train Loss", color="#2196F3")
    ax.plot(history.history["val_loss"], label="Val Loss", color="#FF5722")
    ax.set_title("Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Actual vs Predicted
    ax = axes[0, 1]
    ax.plot(test_dates, y_actual, label="Actual", color="#2196F3", linewidth=1.5)
    ax.plot(test_dates, y_pred,   label="Predicted", color="#FF5722", linestyle="--", linewidth=1.5)
    ax.set_title("Actual vs Predicted Temperature Anomaly")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temp Anomaly (°C)")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Full historical + future forecast
    ax = axes[1, 0]
    ax.plot(df["Date"], df["Temperature_Anomaly"], color="#2196F3", linewidth=1, label="Historical", alpha=0.7)
    ax.plot(future_dates, future_preds, color="#FF5722", linewidth=2, linestyle="--", label="Forecast (5yr)")
    ax.axvline(df["Date"].max(), color="gray", linestyle=":", linewidth=1.5, label="Forecast start")
    ax.fill_between(future_dates, future_preds - 0.1, future_preds + 0.1, color="#FF5722", alpha=0.15)
    ax.set_title("Historical Trend + 5-Year Forecast")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temp Anomaly (°C)")
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Scatter: Actual vs Predicted
    ax = axes[1, 1]
    ax.scatter(y_actual, y_pred, alpha=0.5, color="#4CAF50", s=20)
    min_v, max_v = min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5, label="Perfect fit")
    ax.set_title("Prediction Accuracy Scatter")
    ax.set_xlabel("Actual (°C)")
    ax.set_ylabel("Predicted (°C)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "climate_prediction_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[INFO] Plot saved → {out_path}")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, scaler, history, y_actual, y_pred, test_dates, df = train_and_evaluate()
    future_dates, future_preds = forecast_future(model, scaler, df, months=60)
    plot_all(history, y_actual, y_pred, test_dates, df, future_dates, future_preds)

    model.save(os.path.join(RESULTS_DIR, "lstm_climate_model.h5"))
    print("\n✅ Model saved to results/lstm_climate_model.h5")
    print("✅ Done! Check the results/ folder for outputs.")
