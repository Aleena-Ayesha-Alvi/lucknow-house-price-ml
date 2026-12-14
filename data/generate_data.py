"""Generate a synthetic Lucknow residential-property dataset.

The base rates per sq ft are rough, hand-set approximations used only to make
the demo realistic. This is NOT scraped or official market data. The generator
deliberately injects missing values, duplicates, unit errors and outliers so the
pipeline has real cleaning work to do.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
N = 4000

LOCALITIES = {  # name: (zone, base ₹/sq ft, typical km to nearest metro)
    "Hazratganj": ("Central", 12000, 0.5), "Gomti Nagar": ("East", 9000, 2.0),
    "Vibhuti Khand": ("East", 9500, 2.5), "Gomti Nagar Extension": ("East", 7500, 6.0),
    "Mahanagar": ("North", 8500, 1.5), "Indira Nagar": ("East", 7500, 1.0),
    "Aliganj": ("North", 7000, 2.0), "Jankipuram": ("North", 5000, 4.0),
    "Sushant Golf City": ("South", 6500, 7.0), "Ashiana": ("South", 5500, 5.0),
    "Alambagh": ("South", 6000, 0.8), "Raebareli Road": ("South", 4500, 9.0),
    "Sultanpur Road": ("South-East", 4800, 10.0), "Faizabad Road": ("East", 5200, 5.0),
    "Chinhat": ("East", 4200, 8.0), "Kanpur Road": ("South-West", 5000, 3.0),
    "Vrindavan Yojana": ("South", 5500, 8.0), "Rajajipuram": ("West", 5500, 4.0),
}
TYPE_MULT = {"Apartment": 1.0, "Independent House": 1.15, "Villa": 1.35}
FURN_MULT = {"Unfurnished": 1.0, "Semi-furnished": 1.05, "Furnished": 1.10}


def generate(n: int = N) -> pd.DataFrame:
    locs = RNG.choice(list(LOCALITIES), size=n)
    ptype = RNG.choice(list(TYPE_MULT), size=n, p=[0.68, 0.22, 0.10])
    bhk = RNG.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.36, 0.35, 0.14, 0.05])
    area = np.clip(RNG.normal(420 + bhk * 390, 140), 380, None)
    area = np.where(ptype == "Villa", area * 1.3, area).round()
    baths = np.clip(bhk + RNG.choice([-1, 0, 0, 1], size=n), 1, 6)
    total_floors = np.where(ptype == "Apartment", RNG.integers(4, 21, size=n), RNG.integers(1, 4, size=n))
    floor = np.array([RNG.integers(0, t + 1) for t in total_floors])
    age = RNG.choice([0, 1, 2, 3, 5, 8, 10, 15, 20, 25], size=n)
    furn = RNG.choice(list(FURN_MULT), size=n, p=[0.45, 0.35, 0.20])
    parking = RNG.choice([0, 1, 2], size=n, p=[0.2, 0.6, 0.2])
    amenities = RNG.integers(0, 10, size=n)
    rera = RNG.random(n) < 0.7
    metro = np.array([max(0.2, RNG.normal(LOCALITIES[l][2], 1.2)) for l in locs]).round(1)
    month = RNG.integers(1, 25, size=n)  # months since Jan 2024

    base = np.array([LOCALITIES[l][1] for l in locs])
    ppsf = (
        base
        * np.vectorize(TYPE_MULT.get)(ptype)
        * np.vectorize(FURN_MULT.get)(furn)
        * (1 - np.minimum(age, 25) * 0.009)
        * (1 + amenities * 0.012)
        * (1 + parking * 0.02)
        * (1 - np.clip(metro - 2, 0, None) * 0.012)
        * np.where(rera, 1.04, 1.0)
        * (1 + month * 0.003)  # gentle market appreciation
        * np.where((ptype == "Apartment") & (floor >= 3), 1.02, 1.0)
        * RNG.lognormal(0, 0.08, size=n)
    )
    price = (area * ppsf).round(-3)

    df = pd.DataFrame({
        "locality": locs, "zone": [LOCALITIES[l][0] for l in locs], "property_type": ptype,
        "bhk": bhk, "bathrooms": baths, "area_sqft": area, "floor": floor, "total_floors": total_floors,
        "age_years": age, "furnishing": furn, "parking": parking, "amenities_count": amenities,
        "rera_registered": rera, "metro_distance_km": metro, "listing_month": month, "price": price,
    })

    # --- realistic data-quality problems ---
    for col, frac in [("bathrooms", 0.03), ("age_years", 0.04), ("metro_distance_km", 0.05), ("furnishing", 0.03)]:
        df.loc[RNG.random(n) < frac, col] = np.nan
    idx = RNG.choice(n, 25, replace=False)
    df.loc[idx, "area_sqft"] = df.loc[idx, "area_sqft"] / 10.764  # entered in sq m by mistake
    idx = RNG.choice(n, 12, replace=False)
    df.loc[idx, "price"] = df.loc[idx, "price"] * 10  # extra zero typo
    df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)  # duplicate listings
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


if __name__ == "__main__":
    out = Path(__file__).with_name("lucknow_properties.csv")
    d = generate()
    d.to_csv(out, index=False)
    print(f"wrote {len(d)} rows to {out}")
