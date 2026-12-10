"""
calculator.py - Plastic Footprint Calculation Engine.
Normalizes daily, weekly, and monthly consumption to a common weekly baseline,
computes mass estimates, polymer recyclability metrics, CO2e lifecycle estimates,
target reductions, and interactive recommendation simulations.
"""

import math
from typing import Dict, List, Any

from product_data import PRODUCT_DATABASE

DAYS_PER_WEEK = 7.0
DAYS_PER_YEAR = 365.0
WEEKS_PER_YEAR = DAYS_PER_YEAR / DAYS_PER_WEEK  # 52.142857...
WEEKS_PER_MONTH = WEEKS_PER_YEAR / 12.0

DEFAULT_CO2E_FACTOR = 2.6
DEFAULT_RECYCLABILITY_SCORE = 0.15


def _safe_non_negative_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce a value to a finite non-negative float."""
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed < 0.0:
        return default
    return parsed


def normalize_to_weekly(quantity: float, frequency: str) -> float:
    """Normalize a daily, weekly, or monthly item count to a weekly rate."""
    if not isinstance(frequency, str) or not frequency.strip():
        raise ValueError(f"Unknown frequency '{frequency}'. Must be daily, weekly, or monthly.")
    freq = frequency.strip().lower()
    safe_qty = _safe_non_negative_float(quantity, 0.0)
    if freq == "daily":
        return safe_qty * DAYS_PER_WEEK
    if freq == "weekly":
        return safe_qty
    if freq == "monthly":
        return safe_qty / WEEKS_PER_MONTH
    raise ValueError(f"Unknown frequency '{frequency}'. Must be daily, weekly, or monthly.")


def calculate_footprint(items_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate total and per-category plastic footprint, polymer, and CO2e metrics."""
    raw_totals: Dict[str, Dict[str, Any]] = {}
    total_weekly_grams = 0.0
    total_weekly_items = 0.0
    total_annual_co2e_kg = 0.0
    total_recyclable_annual_kg = 0.0

    for item in items_data:
        category = str(item.get("category") or "Other Plastic Packaging").strip() or "Other Plastic Packaging"
        quantity = _safe_non_negative_float(item.get("quantity"), 0.0)
        frequency = item.get("frequency") or "weekly"
        unit_weight_g = _safe_non_negative_float(item.get("weight_g"), 0.0)

        weekly_items = normalize_to_weekly(quantity, frequency)
        weekly_grams = weekly_items * unit_weight_g

        meta = PRODUCT_DATABASE.get(category, {})
        plastic_type = item.get("plastic_type") or meta.get("plastic_type", "General Plastic")
        resin_code = item.get("resin_code") or meta.get("resin_code", "Mixed")
        recyclability_score = _safe_non_negative_float(
            item.get("recyclability_score", meta.get("recyclability_score")),
            DEFAULT_RECYCLABILITY_SCORE,
        )
        recyclability_score = min(1.0, recyclability_score)
        recyclability_tier = item.get("recyclability_tier") or meta.get("recyclability_tier", "Low")
        co2e_factor = _safe_non_negative_float(
            item.get("co2e_kg_per_kg", meta.get("co2e_kg_per_kg")),
            DEFAULT_CO2E_FACTOR,
        )
        uncertainty = item.get("uncertainty") or meta.get("uncertainty_level", "Estimated")

        if category not in raw_totals:
            raw_totals[category] = {
                "input_quantity": 0.0,
                "frequency": str(frequency).strip().lower(),
                "unit_weight_g": unit_weight_g,
                "weekly_items": 0.0,
                "weekly_grams": 0.0,
                "plastic_type": plastic_type,
                "resin_code": resin_code,
                "recyclability_score": recyclability_score,
                "recyclability_tier": recyclability_tier,
                "co2e_kg_per_kg": co2e_factor,
                "uncertainty": uncertainty,
            }
        else:
            # If the same category appears multiple times (e.g. custom entry + standard row),
            # accumulate weekly mass and items rather than overwriting.
            if raw_totals[category]["frequency"] != str(frequency).strip().lower():
                raw_totals[category]["frequency"] = "mixed"

        raw_totals[category]["input_quantity"] += quantity
        raw_totals[category]["weekly_items"] += weekly_items
        raw_totals[category]["weekly_grams"] += weekly_grams

        annual_kg_item = (weekly_grams * WEEKS_PER_YEAR) / 1000.0
        total_weekly_grams += weekly_grams
        total_weekly_items += weekly_items
        total_annual_co2e_kg += annual_kg_item * co2e_factor
        total_recyclable_annual_kg += annual_kg_item * recyclability_score

    category_breakdown: Dict[str, Dict[str, Any]] = {}
    polymer_totals: Dict[str, Dict[str, Any]] = {}
    top_category = None
    max_weekly_g = -1.0

    for cat_name, raw in raw_totals.items():
        wg = raw["weekly_grams"]
        wi = raw["weekly_items"]
        annual_grams = wg * WEEKS_PER_YEAR
        monthly_grams = wg * WEEKS_PER_MONTH
        annual_kg = annual_grams / 1000.0
        pct = (wg / total_weekly_grams) * 100.0 if total_weekly_grams > 0 else 0.0
        co2e_kg = annual_kg * raw["co2e_kg_per_kg"]

        effective_unit_weight = (wg / wi) if wi > 0 else raw["unit_weight_g"]

        category_breakdown[cat_name] = {
            "input_quantity": round(raw["input_quantity"], 2),
            "frequency": raw["frequency"],
            "unit_weight_g": round(effective_unit_weight, 2),
            "weekly_items": round(wi, 2),
            "weekly_grams": round(wg, 2),
            "weekly_kg": round(wg / 1000.0, 3),
            "monthly_grams": round(monthly_grams, 2),
            "monthly_kg": round(monthly_grams / 1000.0, 3),
            "annual_grams": round(annual_grams, 2),
            "annual_kg": round(annual_kg, 3),
            "percentage": round(pct, 1),
            "plastic_type": raw["plastic_type"],
            "resin_code": raw["resin_code"],
            "recyclability_tier": raw["recyclability_tier"],
            "recyclability_score": raw["recyclability_score"],
            "estimated_co2e_kg": round(co2e_kg, 2),
            "uncertainty": raw["uncertainty"],
        }

        if wg > 0:
            resin = raw["resin_code"]
            if resin not in polymer_totals:
                polymer_totals[resin] = {
                    "resin_code": resin,
                    "annual_kg": 0.0,
                    "recyclability_tier": raw["recyclability_tier"],
                    "recyclability_score": raw["recyclability_score"],
                }
            polymer_totals[resin]["annual_kg"] += annual_kg

        if wg > max_weekly_g:
            max_weekly_g = wg
            top_category = cat_name

    total_annual_kg = (total_weekly_grams * WEEKS_PER_YEAR) / 1000.0
    polymer_breakdown: Dict[str, Dict[str, Any]] = {}
    for resin, pdata in polymer_totals.items():
        p_annual_kg = pdata["annual_kg"]
        p_pct = (p_annual_kg / total_annual_kg) * 100.0 if total_annual_kg > 0 else 0.0
        polymer_breakdown[resin] = {
            "annual_kg": round(p_annual_kg, 3),
            "percentage": round(p_pct, 1),
            "recyclability_tier": pdata["recyclability_tier"],
            "recyclability_score": pdata["recyclability_score"],
        }

    recyclability_weighted_pct = (
        (total_recyclable_annual_kg / total_annual_kg) * 100.0 if total_annual_kg > 0 else 100.0
    )
    unrecyclable_annual_kg = max(0.0, total_annual_kg - total_recyclable_annual_kg)

    total_daily_grams = total_weekly_grams / DAYS_PER_WEEK
    total_monthly_grams = total_weekly_grams * WEEKS_PER_MONTH
    total_annual_grams = total_weekly_grams * WEEKS_PER_YEAR

    return {
        "weekly_grams": round(total_weekly_grams, 2),
        "weekly_kg": round(total_weekly_grams / 1000.0, 3),
        "daily_grams": round(total_daily_grams, 2),
        "daily_kg": round(total_daily_grams / 1000.0, 3),
        "monthly_grams": round(total_monthly_grams, 2),
        "monthly_kg": round(total_monthly_grams / 1000.0, 3),
        "annual_grams": round(total_annual_grams, 2),
        "annual_kg": round(total_annual_kg, 3),
        "total_weekly_items": round(total_weekly_items, 2),
        "total_annual_items": round(total_weekly_items * WEEKS_PER_YEAR, 0),
        "estimated_co2e_annual_kg": round(total_annual_co2e_kg, 2),
        "recyclability_weighted_pct": round(recyclability_weighted_pct, 1),
        "unrecyclable_annual_kg": round(unrecyclable_annual_kg, 3),
        "polymer_breakdown": polymer_breakdown,
        "category_breakdown": category_breakdown,
        "highest_contributor": top_category if total_weekly_grams > 0 else "None (Zero Consumption)",
    }


def calculate_target_reduction(current_annual_kg: float, reduction_percentage: float) -> Dict[str, float]:
    """Calculate annual and weekly plastic reduction targets for a percentage goal."""
    safe_annual = _safe_non_negative_float(current_annual_kg, 0.0)
    safe_pct = max(0.0, min(100.0, _safe_non_negative_float(reduction_percentage, 0.0)))
    target_annual_kg = safe_annual * (1.0 - (safe_pct / 100.0))
    difference_annual_kg = safe_annual - target_annual_kg

    return {
        "reduction_percentage": safe_pct,
        "target_annual_kg": round(target_annual_kg, 2),
        "difference_annual_kg": round(difference_annual_kg, 2),
        "target_weekly_kg": round(target_annual_kg / WEEKS_PER_YEAR, 3),
        "difference_weekly_kg": round(difference_annual_kg / WEEKS_PER_YEAR, 3),
    }


def simulate_recommendation_plan(
    footprint_results: Dict[str, Any],
    selected_recommendations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Simulate the projected footprint if the user adopts selected recommendations."""
    current_annual_kg = _safe_non_negative_float(footprint_results.get("annual_kg"), 0.0)
    current_co2e_kg = _safe_non_negative_float(footprint_results.get("estimated_co2e_annual_kg"), 0.0)
    breakdown = footprint_results.get("category_breakdown", {})

    saved_annual_kg = 0.0
    saved_co2e_kg = 0.0
    for rec in selected_recommendations:
        cat = rec.get("category", "")
        cat_saved = _safe_non_negative_float(rec.get("potential_annual_saved_kg"), 0.0)
        cat_stats = breakdown.get(cat, {})
        cat_annual_kg = _safe_non_negative_float(cat_stats.get("annual_kg"), cat_saved)
        capped_saved = min(cat_saved, cat_annual_kg) if cat_annual_kg > 0 else cat_saved
        saved_annual_kg += capped_saved

        co2e_factor = _safe_non_negative_float(
            PRODUCT_DATABASE.get(cat, {}).get("co2e_kg_per_kg"),
            DEFAULT_CO2E_FACTOR,
        )
        saved_co2e_kg += capped_saved * co2e_factor

    saved_annual_kg = min(saved_annual_kg, current_annual_kg)
    projected_annual_kg = max(0.0, current_annual_kg - saved_annual_kg)
    projected_co2e_kg = max(0.0, current_co2e_kg - saved_co2e_kg)
    reduction_pct = (saved_annual_kg / current_annual_kg) * 100.0 if current_annual_kg > 0 else 0.0

    return {
        "current_annual_kg": round(current_annual_kg, 2),
        "saved_annual_kg": round(saved_annual_kg, 2),
        "projected_annual_kg": round(projected_annual_kg, 2),
        "saved_co2e_kg": round(saved_co2e_kg, 2),
        "projected_co2e_kg": round(projected_co2e_kg, 2),
        "effective_reduction_pct": round(reduction_pct, 1),
    }


def normalize_assessment_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Hydrate a stored SQLite assessment row into the full runtime results schema."""
    breakdown = record.get("breakdown") or record.get("category_breakdown") or {}
    weekly_kg = _safe_non_negative_float(record.get("weekly_kg"), 0.0)
    monthly_kg = _safe_non_negative_float(record.get("monthly_kg"), 0.0)
    annual_kg = _safe_non_negative_float(record.get("annual_kg"), 0.0)

    # Reconstruct exact gram totals from breakdown when present to avoid rounding drift.
    if breakdown:
        exact_weekly_g = sum(_safe_non_negative_float(s.get("weekly_grams"), 0.0) for s in breakdown.values())
        total_weekly_items = sum(_safe_non_negative_float(s.get("weekly_items"), 0.0) for s in breakdown.values())
    else:
        exact_weekly_g = weekly_kg * 1000.0
        total_weekly_items = 0.0

    polymer_totals: Dict[str, Dict[str, Any]] = {}
    total_co2e = 0.0
    total_recyclable_kg = 0.0
    for cat_name, stats in breakdown.items():
        meta = PRODUCT_DATABASE.get(cat_name, {})
        cat_annual_kg = _safe_non_negative_float(stats.get("annual_kg"), 0.0)
        if cat_annual_kg <= 0:
            continue
        resin = stats.get("resin_code") or meta.get("resin_code", "Mixed")
        rec_score = _safe_non_negative_float(
            stats.get("recyclability_score", meta.get("recyclability_score")),
            DEFAULT_RECYCLABILITY_SCORE,
        )
        rec_tier = stats.get("recyclability_tier") or meta.get("recyclability_tier", "Low")
        co2_factor = _safe_non_negative_float(meta.get("co2e_kg_per_kg"), DEFAULT_CO2E_FACTOR)
        total_co2e += _safe_non_negative_float(stats.get("estimated_co2e_kg"), cat_annual_kg * co2_factor)
        total_recyclable_kg += cat_annual_kg * min(1.0, rec_score)

        if resin not in polymer_totals:
            polymer_totals[resin] = {
                "annual_kg": 0.0,
                "recyclability_tier": rec_tier,
                "recyclability_score": rec_score,
            }
        polymer_totals[resin]["annual_kg"] += cat_annual_kg

    polymer_breakdown = {}
    for resin, pdata in polymer_totals.items():
        p_kg = pdata["annual_kg"]
        polymer_breakdown[resin] = {
            "annual_kg": round(p_kg, 3),
            "percentage": round((p_kg / annual_kg) * 100.0, 1) if annual_kg > 0 else 0.0,
            "recyclability_tier": pdata["recyclability_tier"],
            "recyclability_score": pdata["recyclability_score"],
        }

    rec_pct = (total_recyclable_kg / annual_kg) * 100.0 if annual_kg > 0 else 100.0

    return {
        "assessment_id": record.get("id"),
        "display_date": record.get("display_date"),
        "reduction_target_pct": _safe_non_negative_float(record.get("reduction_target_pct"), 20.0),
        "target_annual_kg": _safe_non_negative_float(record.get("target_annual_kg"), 0.0),
        "weekly_grams": round(exact_weekly_g if exact_weekly_g > 0 else weekly_kg * 1000.0, 2),
        "weekly_kg": round(weekly_kg, 3),
        "daily_grams": round((exact_weekly_g if exact_weekly_g > 0 else weekly_kg * 1000.0) / DAYS_PER_WEEK, 2),
        "daily_kg": round(weekly_kg / DAYS_PER_WEEK, 3),
        "monthly_grams": round(monthly_kg * 1000.0, 2),
        "monthly_kg": round(monthly_kg, 3),
        "annual_grams": round(annual_kg * 1000.0, 2),
        "annual_kg": round(annual_kg, 3),
        "total_weekly_items": round(total_weekly_items, 2),
        "total_annual_items": round(total_weekly_items * WEEKS_PER_YEAR, 0),
        "estimated_co2e_annual_kg": round(total_co2e, 2),
        "recyclability_weighted_pct": round(rec_pct, 1),
        "unrecyclable_annual_kg": round(max(0.0, annual_kg - total_recyclable_kg), 3),
        "polymer_breakdown": polymer_breakdown,
        "category_breakdown": breakdown,
        "highest_contributor": record.get("highest_contributor", "None (Zero Consumption)"),
    }
