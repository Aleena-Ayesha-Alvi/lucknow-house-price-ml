"""Train, compare and save the Lucknow house-price models.

Usage: python train.py
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src.features import CATEGORICAL, NUMERIC, TARGET, add_features, clean
from src.model import META_PATH, MODEL_PATH, ROOT, candidate_models, feature_importance

raw = pd.read_csv(ROOT / "data" / "lucknow_properties.csv")
df, cleaning_report = clean(raw)
X = add_features(df)[NUMERIC + CATEGORICAL]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
results, fitted = [], {}
for name, model in candidate_models().items():
    t0 = time.time()
    cv_mape = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_percentage_error").mean()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({
        "model": name,
        "cv_mape_pct": round(float(cv_mape) * 100, 2),
        "test_mape_pct": round(float(mean_absolute_percentage_error(y_test, pred)) * 100, 2),
        "test_mae_lakh": round(mean_absolute_error(y_test, pred) / 1e5, 2),
        "test_rmse_lakh": round(float(np.sqrt(mean_squared_error(y_test, pred))) / 1e5, 2),
        "test_r2": round(float(r2_score(y_test, pred)), 4),
        "train_seconds": round(time.time() - t0, 1),
    })
    fitted[name] = (model, pred)
    print(results[-1])

best = min(results, key=lambda r: r["cv_mape_pct"])  # chosen on CV, not on the test set
model, test_pred = fitted[best["model"]]

# Empirical 80% prediction interval from the test-set error ratios.
ratio = y_test.to_numpy() / test_pred
lo, hi = np.quantile(ratio, [0.10, 0.90])

joblib.dump(model, MODEL_PATH, compress=3)
importance = feature_importance(model, X_test, y_test)
meta = {
    "best_model": best["model"],
    "comparison": results,
    "interval_ratio": [round(float(lo), 4), round(float(hi), 4)],
    "cleaning_report": cleaning_report,
    "n_train": len(X_train), "n_test": len(X_test),
    "feature_importance": importance.round(4).to_dict(orient="records"),
    "localities": sorted(df["locality"].unique().tolist()),
    "locality_zone": df.groupby("locality")["zone"].first().to_dict(),
    "locality_median_ppsf": (df["price"] / df["area_sqft"]).groupby(df["locality"]).median().round().astype(int).to_dict(),
}
META_PATH.write_text(json.dumps(meta, indent=2))
pd.DataFrame({"actual": y_test.to_numpy(), "predicted": test_pred.round(-3)}).to_csv(ROOT / "reports" / "test_predictions.csv", index=False)

lines = ["# Model comparison", "", f"Cleaning: {cleaning_report}", "",
         "| Model | CV MAPE % | Test MAPE % | MAE (₹ lakh) | RMSE (₹ lakh) | R² |", "|---|---|---|---|---|---|"]
lines += [f"| {r['model']} | {r['cv_mape_pct']} | {r['test_mape_pct']} | {r['test_mae_lakh']} | {r['test_rmse_lakh']} | {r['test_r2']} |" for r in results]
lines += ["", f"Selected on cross-validation: **{best['model']}**. 80% interval multiplier: {lo:.3f}–{hi:.3f}", "",
          "## Top features (permutation importance on the test set)", ""] + [f"- {r.feature}: {r.importance:.1%}" for r in importance.head(10).itertuples()]
(ROOT / "reports" / "model_report.md").write_text("\n".join(lines) + "\n")
print("best:", best["model"])
