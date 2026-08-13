"""
Preprocessing: Scaling, Sequencing, Chronological Splits (Req 13 - NO LEAKAGE).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Dict, List, Tuple, Optional, Any
from src.config import DATA_DIR, SEQ_LENGTH, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, N_FEATURES

def select_features(raw_data: Dict) -> np.ndarray:
    """
    Selects and flattens features for ML model.
    Input: Dict from GridSimulator
    Output: (T, N_FEATURES) matrix.
    """
    vm = raw_data['vm_pu'] # (T, 14)
    return vm.astype(np.float32)

def create_sequences(data: np.ndarray, labels: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates sliding window sequences.
    X: (N_samples, seq_length, n_features)
    y: (N_samples,) -> Label of the LAST timestep in window.
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(labels[i + seq_length])
    return np.array(X), np.array(y)

def chronological_split(X: np.ndarray, y: np.ndarray) -> Tuple[Tuple, Tuple, Tuple]:
    """Splits data chronologically: Train -> Val -> Test. No Shuffle."""
    n = len(X)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    
    print(f"Split Sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def fit_scaler_on_train(X_train: np.ndarray) -> StandardScaler:
    """
    Fits scaler ONLY on training data.
    X_train shape: (N, Seq, Feat). Reshape to (N*Seq, Feat) for scaling.
    """
    scaler = StandardScaler()
    n_samples, seq_len, n_feats = X_train.shape
    X_train_flat = X_train.reshape(-1, n_feats)
    scaler.fit(X_train_flat)
    return scaler

def transform_data(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    n_samples, seq_len, n_feats = X.shape
    X_flat = X.reshape(-1, n_feats)
    X_scaled_flat = scaler.transform(X_flat)
    return X_scaled_flat.reshape(n_samples, seq_len, n_feats)

def save_preprocessing_artifacts(scaler: StandardScaler, feature_names: List):
    joblib.dump(scaler, DATA_DIR / "scaler.pkl")
    joblib.dump(feature_names, DATA_DIR / "feature_names.pkl")

def load_preprocessing_artifacts() -> Tuple[StandardScaler, List]:
    scaler = joblib.load(DATA_DIR / "scaler.pkl")
    feature_names = joblib.load(DATA_DIR / "feature_names.pkl")
    return scaler, feature_names

def prepare_pipeline(raw_data: Dict, labels: np.ndarray) -> Tuple[Tuple, Tuple, Tuple, StandardScaler, List]:
    """
    Full Offline Pipeline: Select -> Split -> Scale (Train only) -> Sequence -> Save.
    Returns processed splits and scaler.
    """
    features = select_features(raw_data)
    feature_names = [f"Vm_Bus_{i}" for i in range(features.shape[1])]
    
    n = len(features)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    
    y_train_raw = labels[:train_end]
    y_val_raw = labels[train_end:val_end]
    y_test_raw = labels[val_end:]
    
    feat_train = features[:train_end]
    feat_val = features[train_end:val_end]
    feat_test = features[val_end:]
    
    scaler = StandardScaler()
    scaler.fit(feat_train)
    
    feat_train_s = scaler.transform(feat_train)
    feat_val_s = scaler.transform(feat_val)
    feat_test_s = scaler.transform(feat_test)
    
    X_train, y_train = create_sequences(feat_train_s, y_train_raw, SEQ_LENGTH)
    X_val, y_val = create_sequences(feat_val_s, y_val_raw, SEQ_LENGTH)
    X_test, y_test = create_sequences(feat_test_s, y_test_raw, SEQ_LENGTH)
    
    save_preprocessing_artifacts(scaler, feature_names)
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler, feature_names
