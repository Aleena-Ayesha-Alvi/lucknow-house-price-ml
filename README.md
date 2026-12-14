# Lucknow Property Valuation Engine

An end-to-end machine-learning project that estimates residential property prices in Lucknow. It covers data cleaning, feature engineering, model comparison with cross-validation, prediction intervals, per-prediction what-if analysis and an optional LLM explanation (Gemini), all served through a Streamlit app.

**Live demo:** https://lucknow-property-valuation.streamlit.app/

> **Data disclaimer:** the dataset is **synthetic**. `data/generate_data.py` generates it from hand-set, approximate locality rates and deliberately injects data-quality problems. It is for demonstration only. It is not real market data, and the app is not a valuation tool.

## Pipeline

1. **Data:** 4,040 listings across 18 Lucknow localities, with 15 raw features: locality, zone, type, BHK, bathrooms, area, floor, age, furnishing, parking, amenities, metro distance, RERA status and listing month.
2. **Cleaning** (`src/features.py`):
   - removes 40 duplicate listings
   - converts 25 areas that were entered in sq m into sq ft
   - removes 16 price outliers using a per-locality IQR rule on ₹/sq ft
   - median/mode-imputes 577 missing values inside the model pipeline
3. **Feature engineering:**
   - area per room
   - floor ratio
   - new-build flag
   - log area
   - one-hot encoded locality, zone, type and furnishing
4. **Models:** Ridge regression, Random Forest and XGBoost. All three are scikit-learn pipelines that predict **log(price)** through `TransformedTargetRegressor`.
5. **Selection:** the model is chosen by 5-fold cross-validated MAPE and reported on a 20% held-out test set.
6. **Uncertainty:** an empirical 80% prediction interval is built from the test-set error ratios.
7. **Explainability:**
   - permutation feature importance
   - per-prediction what-if effects, such as area +10% or 5 years older
   - a plain-language explanation from Gemini, grounded only in the model's numbers, with a rule-based fallback

## Results (held-out test set)

| Model | CV MAPE % | Test MAPE % | MAE (₹ lakh) | R² |
|---|---|---|---|---|
| **Ridge regression** | **6.66** | **6.78** | **7.80** | **0.960** |
| XGBoost | 7.97 | 8.03 | 9.33 | 0.940 |
| Random forest | 11.18 | 11.12 | 12.96 | 0.867 |

**Why a linear model wins:** prices here are multiplicative (locality rate × area × adjustments). On the log scale that becomes additive, which is exactly what Ridge regression models. The tree ensembles have to approximate the same structure with piecewise-constant splits. Choosing the target transform mattered more than choosing a more complex model.

The full report is in [`reports/model_report.md`](reports/model_report.md).

## Run locally

```bash
pip install -r requirements.txt
python data/generate_data.py   # optional: regenerate data
python train.py                # trains, compares, saves models/ and reports/
streamlit run app.py
pytest -q                      # unit tests
```

To enable the LLM explanation, add `GEMINI_API_KEY = "..."` to `.streamlit/secrets.toml` locally, or to the app's secrets on Streamlit Community Cloud. Without a key, the app falls back to a rule-based summary.

## Project structure

```
data/generate_data.py   synthetic dataset generator
src/features.py         cleaning + feature engineering
src/model.py            pipelines, permutation importance, inference
src/explain.py          grounded Gemini prompt + rule-based fallback
train.py                training, CV model selection, reports
app.py                  Streamlit app
tests/                  pytest unit tests
```
