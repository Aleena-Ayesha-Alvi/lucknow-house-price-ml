import pandas as pd
import pytest

from src.features import add_features, clean
from src.model import load_model, predict

BASE = {"locality": "Gomti Nagar", "zone": "East", "property_type": "Apartment", "bhk": 3, "bathrooms": 3,
        "area_sqft": 1400.0, "floor": 4, "total_floors": 12, "age_years": 3, "furnishing": "Semi-furnished",
        "parking": 1, "amenities_count": 4, "rera_registered": True, "metro_distance_km": 2.0, "listing_month": 24}


@pytest.fixture(scope="module")
def model():
    return load_model()[0]


def test_clean_fixes_units_and_duplicates():
    df = pd.DataFrame([BASE, BASE, {**BASE, "area_sqft": 130.0, "price": 1.2e7}]).assign(price=[1.2e7, 1.2e7, 1.2e7])
    out, rep = clean(df)
    assert rep["duplicates_removed"] == 1 and rep["area_unit_fixes"] == 1
    assert out["area_sqft"].min() > 1000


def test_features_handle_missing():
    f = add_features(pd.DataFrame([{**BASE, "bathrooms": None, "age_years": None}]))
    assert f["area_per_room"].notna().all()


def test_prediction_is_sane(model):
    p = predict(model, pd.DataFrame([BASE]))[0]
    assert 60e5 < p < 2.5e7


def test_monotonic_in_area_and_locality(model):
    small, big = predict(model, pd.DataFrame([BASE, {**BASE, "area_sqft": 2000.0}]))
    assert big > small
    cheap, dear = predict(model, pd.DataFrame([{**BASE, "locality": "Chinhat", "zone": "East"}, {**BASE, "locality": "Hazratganj", "zone": "Central"}]))
    assert dear > cheap
