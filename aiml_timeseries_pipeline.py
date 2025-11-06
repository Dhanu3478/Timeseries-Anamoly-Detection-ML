"""
AIML Engineer (Fresher) Assignment - Time Series Anomaly Detection for IoT Sensors
File: aiml_timeseries_pipeline.py

This script implements a complete demonstrative pipeline:
- Synthetic multivariate time series generation (with injected anomalies)
- Data preparation & EDA (missing values, outliers)
- Feature engineering (rolling stats, seasonal decomposition-like features)
- Two anomaly detection approaches:
    * Approach 1: Isolation Forest (unsupervised statistical)
    * Approach 2: LSTM Autoencoder (deep learning)
- Evaluation (precision, recall, F1) using synthetic labels
- Visualization and outputs saved to disk

Designed to be modular, production-aware (logging, argument handling, reproducibility).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping
import logging
import argparse
import joblib

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

def generate_synthetic_data(n_sensors=3, n_steps=2000, seed=42, anomaly_fraction=0.02):
    """
    Generate multivariate time series with sinusoidal trends + noise and injected anomalies.
    Returns DataFrame with time index, sensor columns, and a boolean 'anomaly' label column.
    """
    np.random.seed(seed)
    time = np.arange(n_steps)
    data = {}
    for i in range(n_sensors):
        freq = 0.01 + 0.005 * i
        baseline = np.sin(2 * np.pi * freq * time) * (1 + 0.2 * i)
        trend = 0.0005 * time * (1 + 0.1 * i)
        noise = np.random.normal(scale=0.2 + 0.05 * i, size=n_steps)
        data[f'sensor_{i+1}'] = baseline + trend + noise

    df = pd.DataFrame(data)
    df.index = pd.date_range(start='2020-01-01', periods=n_steps, freq='T')

    # Inject anomalies
    n_anomalies = max(1, int(n_steps * anomaly_fraction))
    anomaly_idx = np.random.choice(n_steps, size=n_anomalies, replace=False)
    labels = np.zeros(n_steps, dtype=int)
    for idx in anomaly_idx:
        sensor_to_affect = np.random.choice(n_sensors)
        magnitude = np.random.choice([5, -5]) * (1 + np.random.rand())
        df.iloc[idx, sensor_to_affect] += magnitude
        labels[idx] = 1

    df['anomaly'] = labels
    return df

def handle_missing_and_outliers(df):
    """ Introduce missing values artificially (for demo) & handle outliers """
    df_clean = df.copy()

    if df_clean.isna().sum().sum() == 0:
        df_clean.iloc[::500, :-1] = np.nan

    df_clean.fillna(method='ffill', inplace=True)
    df_clean.fillna(df_clean.median(), inplace=True)

    for col in df_clean.columns:
        if col == 'anomaly': continue
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 5 * iqr, q3 + 5 * iqr
        df_clean[col] = df_clean[col].clip(lower, upper)

    return df_clean

def feature_engineering(df, window=10):
    """ Create rolling window and rate-of-change features """
    df_feat = df.copy()
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

    for col in sensor_cols:
        df_feat[f'{col}_roll_mean'] = df_feat[col].rolling(window=window, min_periods=1).mean()
        df_feat[f'{col}_roll_std'] = df_feat[col].rolling(window=window, min_periods=1).std().fillna(0)
        df_feat[f'{col}_diff1'] = df_feat[col].diff().fillna(0)
        df_feat[f'{col}_diff2'] = df_feat[col].diff(2).fillna(0)

    return df_feat

def prepare_features(df_feat):
    features = [c for c in df_feat.columns if c != 'anomaly']
    scaler = StandardScaler()
    X = scaler.fit_transform(df_feat[features])
    return X, df_feat['anomaly'].values, scaler, features

def train_isolation_forest(X, contamination=0.02):
    clf = IsolationForest(contamination=contamination, random_state=42)
    clf.fit(X)

    scores = -clf.decision_function(X)
    threshold = np.percentile(scores, 98)
    preds = (scores > threshold).astype(int)

    return clf, preds, threshold

def create_lstm_autoencoder(timesteps, n_features, latent_dim=8):

    inputs = Input(shape=(timesteps, n_features))
    encoded = LSTM(latent_dim, activation='tanh', return_sequences=False)(inputs)
    decoded = RepeatVector(timesteps)(encoded)
    decoded = LSTM(n_features, activation='tanh', return_sequences=True)(decoded)
    outputs = TimeDistributed(Dense(n_features))(decoded)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def reshape_for_lstm(X, timesteps):
    n_rows, n_features = X.shape
    n_sequences = n_rows - timesteps + 1
    X_seq = np.array([X[i:i+timesteps] for i in range(n_sequences)])
    return X_seq

def evaluate(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    return {"precision": float(p), "recall": float(r), "f1": float(f)}

def main_demo(out_dir='output'):
    os.makedirs(out_dir, exist_ok=True)

    logging.info("Generating synthetic dataset...")
    df = generate_synthetic_data()
    df.to_csv(os.path.join(out_dir, "data.csv"))

    logging.info("Cleaning data...")
    df_clean = handle_missing_and_outliers(df)

    logging.info("Engineering features...")
    df_feat = feature_engineering(df_clean)

    X, y, scaler, feat_names = prepare_features(df_feat)

    logging.info("Training Isolation Forest...")
    clf, iso_preds, iso_threshold = train_isolation_forest(X)
    joblib.dump(clf, os.path.join(out_dir, "isolation_forest.joblib"))

    iso_eval = evaluate(y, iso_preds)
    logging.info(f"Isolation Forest: {iso_eval}")

    plt.figure(figsize=(12,4))
    plt.plot(df.index, df['sensor_1'], label="Sensor 1")
    plt.scatter(df.index[y==1], df['sensor_1'][y==1], color="red", label="True Anomaly")
    plt.scatter(df.index[iso_preds==1], df['sensor_1'][iso_preds==1], color="black", marker="x", label="Detected")
    plt.legend()
    plt.title("Isolation Forest Detection")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "isolation_forest_plot.png"))
    plt.close()

    timesteps = 20
    X_seq = reshape_for_lstm(X, timesteps)
    y_seq = np.array([y[i:i+timesteps].max() for i in range(len(X_seq))])

    logging.info("Training LSTM Autoencoder...")
    model = create_lstm_autoencoder(timesteps, X.shape[1])
    es = EarlyStopping(monitor='loss', patience=3)
    model.fit(X_seq[y_seq==0], X_seq[y_seq==0], epochs=5, batch_size=32, verbose=0)

    recon = model.predict(X_seq)
    mse = np.mean((recon - X_seq)**2, axis=(1,2))
    lstm_threshold = np.percentile(mse, 98)
    lstm_preds_seq = (mse > lstm_threshold).astype(int)

    lstm_preds = np.zeros_like(y)
    lstm_preds[timesteps-1:] = lstm_preds_seq

    plt.figure(figsize=(12,4))
    plt.plot(df.index, df['sensor_1'], label="Sensor 1")
    plt.scatter(df.index[y==1], df['sensor_1'][y==1], color="red", label="True Anomaly")
    plt.scatter(df.index[lstm_preds==1], df['sensor_1'][lstm_preds==1], marker="x", label="LSTM Detected")
    plt.legend()
    plt.title("LSTM Autoencoder Detection")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lstm_plot.png"))
    plt.close()

    lstm_eval = evaluate(y, lstm_preds)
    logging.info(f"LSTM Autoencoder: {lstm_eval}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="output")
    args = parser.parse_args()
    main_demo(out_dir=args.out_dir)
