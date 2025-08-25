# src/modeling.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)

@dataclass
class TrainResult:
    model: Pipeline
    metrics: Dict[str, float]
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray


def build_preprocess(num_cols, cat_cols) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop"
    )


def train_churn_model(df: pd.DataFrame, target_col: str = "is_churned", random_state: int = 42) -> TrainResult:
    df = df.copy()
    y = df[target_col].astype(int)

    cat_cols = [c for c in ["gender", "preferred_category"] if c in df.columns]
    num_cols = [c for c in [
        "age","income","tenure_months","orders_count","avg_order_value",
        "total_spent","last_order_days","satisfaction_score","orders_per_month",
        "is_recent_30","is_recent_90"
    ] if c in df.columns]

    X = df[num_cols + cat_cols]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    preprocess = build_preprocess(num_cols, cat_cols)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)

    pipe = Pipeline(steps=[("prep", preprocess), ("clf", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_prob)
    }

    return TrainResult(model=pipe, metrics=metrics, y_test=y_test, y_pred=y_pred, y_proba=y_prob)


from sklearn.cluster import KMeans

def segment_customers(data, n_clusters=3):
    """
    Segment customers using KMeans clustering.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input features (already scaled).
    n_clusters : int, optional
        Number of clusters. Default is 3.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with an added 'segment' column.
    """
    km = KMeans(n_clusters=n_clusters, random_state=42)
    segments = km.fit_predict(data)
    
    data = data.copy()  # avoid overwriting original
    data['segment'] = segments
    return data

