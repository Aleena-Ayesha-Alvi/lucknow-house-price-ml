"""Data cleaning and feature engineering for the Lucknow price model."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["locality", "zone", "property_type", "furnishing"]
NUMERIC = [
    "bhk", "bathrooms", "area_sqft", "floor", "total_floors", "age_years", "parking",
    "amenities_count", "metro_distance_km", "listing_month", "rera_registered",
    "area_per_room", "floor_ratio", "is_new_build", "log_area",
]
TARGET = "price"
SQM_TO_SQFT = 10.764


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix the known data-quality problems and return (clean_df, report)."""
    report: dict[str, int] = {"rows_in": len(df)}
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # Areas far too small for the BHK count were entered in sq m: convert to sq ft.
    sqm_mask = df["area_sqft"] < 120 * df["bhk"]
    df.loc[sqm_mask, "area_sqft"] = (df.loc[sqm_mask, "area_sqft"] * SQM_TO_SQFT).round()
    report["area_unit_fixes"] = int(sqm_mask.sum())

    # Price-per-sq-ft outliers (e.g. an extra zero) are removed using a per-locality IQR rule.
    ppsf = df["price"] / df["area_sqft"]
    q1 = ppsf.groupby(df["locality"]).transform(lambda s: s.quantile(0.25))
    q3 = ppsf.groupby(df["locality"]).transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    keep = (ppsf >= q1 - 3 * iqr) & (ppsf <= q3 + 3 * iqr)
    report["price_outliers_removed"] = int((~keep).sum())
    df = df[keep]

    report["missing_values_imputed"] = int(df[["bathrooms", "age_years", "metro_distance_km", "furnishing"]].isna().sum().sum())
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features. Missing inputs are left as NaN for the pipeline's imputers."""
    df = df.copy()
    df["rera_registered"] = df["rera_registered"].astype(float)
    rooms = df["bhk"] + df["bathrooms"].fillna(df["bhk"])
    df["area_per_room"] = df["area_sqft"] / rooms
    df["floor_ratio"] = df["floor"] / df["total_floors"].replace(0, np.nan)
    df["floor_ratio"] = df["floor_ratio"].fillna(0)
    df["is_new_build"] = (df["age_years"] <= 1).astype(float).where(df["age_years"].notna())
    df["log_area"] = np.log(df["area_sqft"])
    return df
