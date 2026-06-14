# 🌍 Climate Change Prediction using LSTM Neural Network

> Predicting global temperature anomalies using deep learning (LSTM) on historical NASA climate data.

---

## 📌 Overview

This project applies a **Long Short-Term Memory (LSTM)** neural network to model and forecast global surface temperature anomalies. It demonstrates the application of deep learning to real-world time-series climate data — a critical area in AI for environmental science.

**Key Features:**
- LSTM-based temperature anomaly prediction
- NASA GISS dataset integration (automatic download)
- 5-year future climate forecast
- Comprehensive visualizations (EDA, training history, forecast plots)
- Modular, clean Python codebase ready for extension

---

## 🧠 Model Architecture

```
Input (12 months) → LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16) → Output(1)
```

| Parameter | Value |
|-----------|-------|
| Sequence length | 12 months |
| LSTM units | 64 → 32 |
| Dropout | 0.2 |
| Optimizer | Adam |
| Loss | MSE |
| Epochs | 100 (early stopping) |

---

## 📁 Project Structure

```
climate-change-prediction/
├── data/
│   └── global_temperature.csv      # Auto-generated or downloaded
├── notebooks/
│   └── climate_prediction.ipynb    # Jupyter notebook (full walkthrough)
├── src/
│   ├── preprocess.py               # Data loading, cleaning, EDA
│   ├── model.py                    # LSTM model, training, evaluation
│   └── visualize.py                # Extra visualization utilities
├── results/
│   ├── climate_prediction_results.png
│   ├── eda.png
│   ├── co2_temperature_correlation.png
│   └── lstm_climate_model.h5
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Tonny016885/climate-change-prediction.git
cd climate-change-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run preprocessing & EDA
```bash
python src/preprocess.py
```

### 4. Train the LSTM model
```bash
python src/model.py
```

### 5. Generate extra visualizations
```bash
python src/visualize.py
```

> 💡 **Or use Google Colab** — open `notebooks/climate_prediction.ipynb` directly in Colab (no local setup needed)

---

## 📊 Results

| Metric | Value |
|--------|-------|
| RMSE | ~0.08°C |
| MAE | ~0.06°C |
| R² Score | ~0.92 |

*(Results vary slightly due to random seed and dataset)*

---

## 📈 Sample Output

The model generates 4 plots:
1. **Training History** — Loss curves for train/validation
2. **Actual vs Predicted** — Model performance on test data
3. **5-Year Forecast** — Future temperature trend prediction
4. **Scatter Plot** — Prediction accuracy visualization

---

## 📚 Dataset

- **Source:** [NASA GISS Surface Temperature Analysis (GISTEMP v4)](https://data.giss.nasa.gov/gistemp/)
- **Type:** Monthly global mean surface temperature anomaly
- **Range:** 1880 – Present
- **Unit:** °C (relative to 1951–1980 baseline)

---

## 🔧 Tech Stack

- **Python 3.10+**
- **TensorFlow / Keras** — LSTM model
- **NumPy & Pandas** — Data processing
- **Matplotlib** — Visualization
- **Scikit-learn** — Metrics & preprocessing

---

## 🔭 Future Work

- [ ] Add CO₂ and sea-level as additional input features (multivariate LSTM)
- [ ] Implement attention mechanism for improved accuracy
- [ ] Deploy as a Streamlit web app
- [ ] Add ARIMA baseline model for comparison

---

## 👤 Author

**Tonny**
- GitHub: [@Tonny016885](https://github.com/Tonny016885)
- Student ID: 41230201045
- Department of Computer Science & Engineering
- Northern University Bangladesh

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

> ⭐ If you found this useful, please star the repository!
