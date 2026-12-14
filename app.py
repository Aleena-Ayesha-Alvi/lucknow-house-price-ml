"""Lucknow Property Valuation Engine: Streamlit app."""
import pandas as pd
import streamlit as st

from src.explain import build_facts, gemini, rule_based
from src.model import ROOT, load_model, predict

st.set_page_config(page_title="Lucknow Property Valuation Engine", page_icon="🏛️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, .stText, button, input, select { font-family: 'Plus Jakarta Sans', sans-serif; }
    .block-container { padding-top: 1.6rem; max-width: 1180px; }
    [data-testid="stSidebar"] { background: #14213d; }
    [data-testid="stSidebar"] * { color: #e9edf7 !important; }
    [data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] * { color: #14213d !important; }
    .hero { background: linear-gradient(120deg, #14213d 0%, #1f4e79 60%, #2a7f8f 100%); color: #fff; border-radius: 22px; padding: 26px 30px; margin-bottom: 18px; }
    .hero h1 { color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0 0 6px; letter-spacing: -0.02em; }
    .hero p { color: #d7e3f4; margin: 0; max-width: 760px; }
    .hero .pill { display: inline-block; margin-top: 12px; background: rgba(255,255,255,.14); border-radius: 999px; padding: 4px 12px; font-size: .82rem; color: #fff; }
    .value-card { background: #fff; border: 1px solid #e4e8f0; border-radius: 20px; padding: 22px 24px; box-shadow: 0 10px 28px rgba(20,33,61,.08); }
    .value-card .label { color: #5b6476; font-weight: 600; font-size: .9rem; }
    .value-card .big { font-size: 2.6rem; font-weight: 800; color: #14213d; letter-spacing: -0.03em; line-height: 1.1; }
    .value-card .range { color: #2a7f8f; font-weight: 700; margin-top: 4px; }
    .stat { background: #f5f7fb; border-radius: 16px; padding: 16px 18px; height: 100%; }
    .stat .label { color: #5b6476; font-size: .85rem; font-weight: 600; }
    .stat .val { font-size: 1.5rem; font-weight: 800; color: #14213d; }
    .stat .up { color: #b23b3b; font-weight: 700; font-size: .9rem; }
    .stat .down { color: #1f8a5b; font-weight: 700; font-size: .9rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] { background: #eef1f7; border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 700; }
    .stTabs [aria-selected="true"] { background: #14213d; color: #fff !important; }
    .stButton > button { background: #2a7f8f; color: #fff; border: 0; border-radius: 12px; font-weight: 700; padding: .55rem 1.1rem; }
    .stButton > button:hover { background: #1f6a78; color: #fff; }
    </style>
    """,
    unsafe_allow_html=True,
)


def secret(name: str, default: str = "") -> str:
    """Read a Streamlit secret without failing when no secrets file exists."""
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource
def get_model():
    return load_model()


model, meta = get_model()
LOW, HIGH = meta["interval_ratio"]

st.markdown(
    f"""
    <div class="hero">
      <h1>Lucknow Property Valuation Engine</h1>
      <p>Describe a home in the sidebar to get a machine-learning valuation, a likely price range, and what moves the price.
      The model ({meta['best_model']}) was chosen by 5-fold cross-validation against Random Forest and XGBoost.</p>
      <span class="pill">Trained on a synthetic demo dataset, not real market data</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Property details")
    locality = st.selectbox("Locality", meta["localities"], index=meta["localities"].index("Gomti Nagar"))
    ptype = st.selectbox("Property type", ["Apartment", "Independent House", "Villa"])
    bhk = st.slider("BHK", 1, 5, 3)
    area = st.number_input("Carpet area (sq ft)", 300, 10000, 1400, step=50)
    baths = st.slider("Bathrooms", 1, 6, min(bhk, 3))
    c1, c2 = st.columns(2)
    total_floors = c1.number_input("Total floors", 1, 30, 12 if ptype == "Apartment" else 2)
    floor = c2.number_input("Floor", 0, 30, min(4, total_floors) if ptype == "Apartment" else 0)
    age = st.slider("Age (years)", 0, 30, 3)
    furnishing = st.selectbox("Furnishing", ["Unfurnished", "Semi-furnished", "Furnished"], index=1)
    parking = st.slider("Parking spaces", 0, 2, 1)
    amenities = st.slider("Amenities (lift, gym, pool, security…)", 0, 9, 4)
    metro = st.number_input("Distance to metro (km)", 0.1, 20.0, 2.0, step=0.5)
    rera = st.checkbox("RERA registered", True)

if floor > total_floors:
    st.sidebar.error("Floor cannot be higher than total floors.")
    st.stop()

inputs = {
    "locality": locality, "zone": meta["locality_zone"][locality], "property_type": ptype, "bhk": bhk,
    "bathrooms": baths, "area_sqft": float(area), "floor": floor, "total_floors": total_floors, "age_years": age,
    "furnishing": furnishing, "parking": parking, "amenities_count": amenities, "rera_registered": rera,
    "metro_distance_km": metro, "listing_month": 24,
}


def price_of(**overrides) -> float:
    return float(predict(model, pd.DataFrame([{**inputs, **overrides}]))[0])


price = price_of()
low, high = price * LOW, price * HIGH
ppsf = price / area
median_ppsf = meta["locality_median_ppsf"][locality]
diff = (ppsf - median_ppsf) / median_ppsf * 100

tab_pred, tab_model, tab_market = st.tabs(["Valuation", "Model performance", "Market explorer"])

with tab_pred:
    fmt = (lambda v: f"₹{v/1e5:,.1f} lakh" if v < 1e7 else f"₹{v/1e7:,.2f} Cr")
    c1, c2, c3 = st.columns([1.5, 1, 1])
    c1.markdown(
        f"""<div class="value-card"><div class="label">Estimated value, {bhk} BHK {ptype.lower()} in {locality}</div>
        <div class="big">{fmt(price)}</div><div class="range">Likely range {fmt(low)} to {fmt(high)} (80%)</div></div>""",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"""<div class="stat"><div class="label">Price per sq ft</div><div class="val">₹{ppsf:,.0f}</div>
        <div class="{'up' if diff > 0 else 'down'}">{abs(diff):.0f}% {'above' if diff > 0 else 'below'} the {locality} median</div></div>""",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"""<div class="stat"><div class="label">{locality} median</div><div class="val">₹{median_ppsf:,}</div>
        <div class="label">per sq ft, from the training data</div></div>""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.subheader("What moves this estimate")
    scenarios = [
        ("Area +10%", {"area_sqft": area * 1.1}),
        ("5 years older", {"age_years": age + 5}),
        ("Fully furnished", {"furnishing": "Furnished"}),
        ("+3 amenities", {"amenities_count": min(amenities + 3, 9)}),
        ("Metro 3 km further", {"metro_distance_km": metro + 3}),
        ("Not RERA registered" if rera else "RERA registered", {"rera_registered": not rera}),
    ]
    drivers = [{"change": name, "delta_pct": (price_of(**o) - price) / price * 100} for name, o in scenarios]
    st.bar_chart(pd.DataFrame(drivers).set_index("change")["delta_pct"], horizontal=True, y_label="Change in predicted price (%)", color="#2a7f8f")

    st.subheader("Explain this estimate")
    api_key, llm_model = secret("GEMINI_API_KEY"), secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
    facts = build_facts(inputs, price, low, high, median_ppsf, drivers)
    if st.button("Explain this valuation"):
        if api_key:
            try:
                with st.spinner("Asking Gemini…"):
                    st.markdown(gemini(facts, api_key, llm_model))
                st.caption("Generated by an LLM from the model's own numbers (grounded prompt).")
            except Exception as e:  # network / quota / model errors fall back gracefully
                st.warning(f"LLM unavailable ({type(e).__name__}); showing the rule-based summary.")
                st.markdown(rule_based(facts))
        else:
            st.markdown(rule_based(facts))
            st.caption("Rule-based summary. Add GEMINI_API_KEY to the app's secrets to enable the LLM explanation.")

with tab_model:
    st.subheader("Model comparison (held-out test set)")
    comp = pd.DataFrame(meta["comparison"]).rename(columns={
        "model": "Model", "cv_mape_pct": "CV MAPE %", "test_mape_pct": "Test MAPE %", "test_mae_lakh": "MAE (₹ L)",
        "test_rmse_lakh": "RMSE (₹ L)", "test_r2": "R²", "train_seconds": "Train s"})
    st.dataframe(comp, hide_index=True, width="stretch")
    st.markdown(
        "All models predict **log(price)**. Ridge regression wins because, in this data, price is driven by "
        "multiplicative effects (locality rate × area × adjustments), which become additive on the log scale. "
        "The tree ensembles must approximate those effects with step functions."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Predicted vs. actual (test set, ₹ lakh)**")
        tp = pd.read_csv(ROOT / "reports" / "test_predictions.csv") / 1e5
        st.scatter_chart(tp, x="actual", y="predicted", height=320)
    with c2:
        st.markdown("**Permutation feature importance**")
        fi = pd.DataFrame(meta["feature_importance"]).head(10).set_index("feature")
        st.bar_chart(fi["importance"], horizontal=True, height=320, color="#1f3a5f")
    st.markdown("**Data cleaning applied**")
    st.json(meta["cleaning_report"])

with tab_market:
    st.subheader("Median price per sq ft by locality")
    med = pd.Series(meta["locality_median_ppsf"]).sort_values(ascending=False).rename("₹ / sq ft")
    st.bar_chart(med, horizontal=True, height=520, color="#2a7f8f")
    st.caption("Computed from the cleaned synthetic training data.")
