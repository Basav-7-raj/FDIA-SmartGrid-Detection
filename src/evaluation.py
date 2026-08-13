"""
Evaluation: Metrics, Curves, Tables (Req 18).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from typing import Dict, List, Tuple, Any, Optional

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=['Pred Normal', 'Pred Attack'], y=['True Normal', 'True Attack'],
        colorscale='Blues', text=cm, texttemplate="%{text}", textfont={"size": 16}
    ))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual", width=400, height=400)
    return fig

def plot_roc_curve(y_true, y_prob, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f'AUC = {roc_auc:.3f}', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name='Random', line=dict(dash='dash', color='gray')))
    fig.update_layout(title=title, xaxis_title="FPR", yaxis_title="TPR", width=500, height=400)
    return fig

def plot_pr_curve(y_true, y_prob, title="Precision-Recall Curve"):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec, y=prec, name=f'AUC = {pr_auc:.3f}', line=dict(color='green')))
    fig.update_layout(title=title, xaxis_title="Recall", yaxis_title="Precision", width=500, height=400)
    return fig

def plot_training_history(history) -> Optional[go.Figure]:
    if not history: return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history.history['loss'], name='Train Loss'))
    fig.add_trace(go.Scatter(y=history.history['val_loss'], name='Val Loss'))
    fig.add_trace(go.Scatter(y=history.history['accuracy'], name='Train Acc'))
    fig.add_trace(go.Scatter(y=history.history['val_accuracy'], name='Val Acc'))
    fig.update_layout(title="Training History", xaxis_title="Epoch", yaxis_title="Value")
    return fig

def create_metrics_table(metrics_list: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(metrics_list)
