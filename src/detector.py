"""
Detectors: Baseline (Z-Score) + CNN-BiLSTM (Keras) (Req 11, 12).
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from src.config import (CNN_FILTERS, KERNEL_SIZE, LSTM_UNITS, DROPOUT_RATE, 
                        LEARNING_RATE, BATCH_SIZE, EPOCHS, PATIENCE, MODEL_DIR,
                        FDIA_PROB_THRESHOLD, Z_SCORE_THRESHOLD, SEQ_LENGTH, N_FEATURES)
import joblib
from typing import Dict, List, Tuple, Optional, Any

# --- Baseline Detector (Statistical) ---
class BaselineDetector:
    def __init__(self):
        self.mean = None
        self.std = None
        self.threshold = Z_SCORE_THRESHOLD
        
    def fit(self, X_train: np.ndarray):
        # X_train: (N, Seq, Feat) -> Flatten to (N*Seq, Feat)
        flat = X_train.reshape(-1, X_train.shape[-1])
        self.mean = np.mean(flat, axis=0)
        self.std = np.std(flat, axis=0) + 1e-8
        
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # X: (N, Seq, Feat)
        # Compute Z-score on last timestep features
        last_step = X[:, -1, :] # (N, Feat)
        z_scores = np.abs((last_step - self.mean) / self.std)
        max_z = np.max(z_scores, axis=1)
        # Convert to probability-like score [0, 1] using sigmoid on (z - threshold)
        prob = 1 / (1 + np.exp(-(max_z - self.threshold)))
        return prob
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) > 0.5).astype(int)

# --- CNN-BiLSTM Detector ---
def build_cnn_bilstm(input_shape: Tuple) -> models.Model:
    """Builds the CNN-BiLSTM Architecture (Req 12)."""
    inputs = layers.Input(shape=input_shape) # (Seq_Len, N_Feats)
    
    # 1D CNN
    x = layers.Conv1D(filters=CNN_FILTERS, kernel_size=KERNEL_SIZE, 
                      padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    
    # Bidirectional LSTM
    x = layers.Bidirectional(layers.LSTM(LSTM_UNITS, return_sequences=False))(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    
    # Dense Head
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(DROPOUT_RATE/2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs, name="CNN_BiLSTM_FDIA")
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), 
                 tf.keras.metrics.Precision(name='precision'), 
                 tf.keras.metrics.Recall(name='recall')]
    )
    return model

class CNNBilateralLSTMDetector:
    def __init__(self, input_shape: Tuple):
        self.model = build_cnn_bilstm(input_shape)
        self.history = None
        self.threshold = FDIA_PROB_THRESHOLD
        
    def train(self, X_train, y_train, X_val, y_train_val, class_weight: Optional[Dict] = None):
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1
        )
        reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_train_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop, reduce_lr],
            class_weight=class_weight,
            verbose=1
        )
        return self.history
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0).flatten()
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) > self.threshold).astype(int)
    
    def save(self, path: str = None):
        if path is None: path = MODEL_DIR / "cnn_bilstm_model.keras"
        self.model.save(path)
        
    @classmethod
    def load(cls, path: str, input_shape: Tuple):
        detector = cls(input_shape)
        detector.model = tf.keras.models.load_model(path)
        return detector

def evaluate_detector(y_true, y_pred, y_prob, name: str) -> Dict:
    """Computes standard metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    
    # False Positive Rate
    tn, fp, fn, tp = 0,0,0,0
    for yt, yp in zip(y_true, y_pred):
        if yt==0 and yp==0: tn+=1
        elif yt==0 and yp==1: fp+=1
        elif yt==1 and yp==0: fn+=1
        elif yt==1 and yp==1: tp+=1
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "AUC-ROC": round(auc, 4),
        "FPR": round(fpr, 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }
