"""Plain-language explanation of a prediction: Gemini when a key is configured, rule-based otherwise."""
from __future__ import annotations

import requests


def build_facts(inputs: dict, price: float, low: float, high: float, locality_median_ppsf: int, drivers: list[dict]) -> str:
    ppsf = price / inputs["area_sqft"]
    diff = (ppsf - locality_median_ppsf) / locality_median_ppsf * 100
    lines = [
        f"Property: {inputs['bhk']} BHK {inputs['property_type']} in {inputs['locality']}, Lucknow; {inputs['area_sqft']:.0f} sq ft; "
        f"{inputs['age_years']} years old; {inputs['furnishing']}; {inputs['amenities_count']} amenities; metro {inputs['metro_distance_km']} km away; "
        f"RERA {'registered' if inputs['rera_registered'] else 'not registered'}.",
        f"Predicted price: ₹{price/1e5:.1f} lakh (80% range ₹{low/1e5:.1f}–{high/1e5:.1f} lakh), ₹{ppsf:,.0f}/sq ft, "
        f"{abs(diff):.0f}% {'above' if diff >= 0 else 'below'} the locality median of ₹{locality_median_ppsf:,}/sq ft.",
        "What-if effects computed by the model: " + "; ".join(f"{d['change']}: {d['delta_pct']:+.1f}%" for d in drivers) + ".",
    ]
    return "\n".join(lines)


def rule_based(facts: str) -> str:
    return (
        "**Summary of the model's estimate**\n\n" + facts.replace("\n", "\n\n")
        + "\n\nLocality and carpet area drive most of the price in this model. The what-if effects show how much each "
        "change would move this particular estimate. This estimate comes from a model trained on synthetic data, so "
        "treat it as a demo and not a valuation."
    )


def gemini(facts: str, api_key: str, model: str = "gemini-3.5-flash-lite", timeout: int = 20) -> str:
    prompt = (
        "You are a careful real-estate analyst. Using ONLY the facts below, explain this price estimate to a home buyer "
        "in under 140 words: what drives it, whether it looks high or low for the locality, and one thing to check before buying. "
        "Do not invent numbers. Mention that the model is trained on synthetic demo data.\n\nFACTS:\n" + facts
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r = requests.post(url, params={"key": api_key}, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=timeout)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
