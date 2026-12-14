"""Model definitions, training and inference helpers."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import CATEGORICAL, NUMERIC, add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "price_model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"


def preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def candidate_models() -> dict[str, Pipeline]:
    """All models predict log(price); TransformedTargetRegressor maps it back to rupees."""
    def wrap(pre, est):
        return TransformedTargetRegressor(regressor=Pipeline([("pre", pre), ("model", est)]), func=np.log, inverse_func=np.exp)

    return {
        "Ridge regression": wrap(preprocessor(True), Ridge(alpha=1.0)),
        "Random forest": wrap(preprocessor(False), RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        "XGBoost": wrap(preprocessor(False), XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.85, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=42, n_jobs=2)),
    }


def feature_importance(model, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Model-agnostic permutation importance on held-out data (drop in R² when a column is shuffled)."""
    r = permutation_importance(model, X, y, n_repeats=5, random_state=42, scoring="r2", n_jobs=1)
    out = pd.DataFrame({"feature": X.columns, "importance": np.clip(r.importances_mean, 0, None)})
    out["importance"] = out["importance"] / out["importance"].sum()
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def load_model():
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return model.predict(add_features(rows))
