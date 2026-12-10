"""
recommendations.py - Offline-First AI Recommendation Engine & Action Plan Builder.
Generates prioritized, data-backed plastic reduction recommendations,
30-day phased action plans, and deterministic diagnostic coaching
that works identically offline and online with zero API keys.
"""

from typing import Any, Dict, List

from product_data import BENCHMARKS, PRODUCT_DATABASE

RECOMMENDATION_CATALOG: Dict[str, Dict[str, Any]] = {
    "Plastic Water Bottles": {
        "problem": "Frequent purchase of single-use bottled water contributes significantly to non-biodegradable PET waste.",
        "action": "Switch to an insulated stainless steel or BPA-free reusable water bottle and utilize refill stations.",
        "reduction_factor": 0.85,
        "explanation": "Calculated assuming an 85% reduction in disposable bottles by carrying a personal reusable bottle.",
        "difficulty": "Easy",
        "timeline": "Week 1 (Quick Win)",
        "co_benefits": "Saves significant household money and avoids microplastic leaching from warm bottles.",
    },
    "Plastic Shopping Bags": {
        "problem": "Single-use thin carry bags frequently leak into stormwater drains and aquatic ecosystems.",
        "action": "Keep 2-3 foldable cotton or jute tote bags in your backpack or vehicle for unplanned purchases.",
        "reduction_factor": 0.90,
        "explanation": "Calculated assuming a 90% replacement of retail carry bags with durable cloth alternatives.",
        "difficulty": "Easy",
        "timeline": "Week 1 (Quick Win)",
        "co_benefits": "Durable cloth bags do not tear easily and carry greater load volumes.",
    },
    "Snack Wrappers & Food Packaging": {
        "problem": "Multi-Layered Plastics (MLP) cannot be easily mechanically recycled due to bonded foil/plastic layers.",
        "action": "Buy snacks in bulk containers, choose fresh local produce, and opt for cardboard/tin-packaged alternatives.",
        "reduction_factor": 0.50,
        "explanation": "Calculated assuming a 50% shift toward bulk-dispensed snacks and recyclable packaging.",
        "difficulty": "Medium",
        "timeline": "Weeks 2-4 (Habit Shift)",
        "co_benefits": "Healthier diet with reduced preservatives and ultra-processed foods.",
    },
    "Disposable Cups & Plates": {
        "problem": "Single-use party cups and plates are used for minutes but persist in landfills for centuries.",
        "action": "Carry a compact reusable silicone travel mug and opt for steel or biodegradable areca-palm plates.",
        "reduction_factor": 0.80,
        "explanation": "Calculated assuming an 80% reduction by keeping personal mugs at college/office.",
        "difficulty": "Easy",
        "timeline": "Week 1 (Quick Win)",
        "co_benefits": "Hot drinks stay warmer in insulated tumblers and prevent plastic micro-fragmentation.",
    },
    "Takeaway Food Containers": {
        "problem": "Rigid polypropylene food delivery containers generate high volume by weight in landfills.",
        "action": "Dine in when possible, order from restaurants with reusable tiffin schemes, or decline extra delivery containers.",
        "reduction_factor": 0.60,
        "explanation": "Calculated assuming a 60% reduction through meal preparation and dining in.",
        "difficulty": "Medium",
        "timeline": "Weeks 2-4 (Habit Shift)",
        "co_benefits": "Fresher meals, lower delivery surcharges, and reduced food packaging footprint.",
    },
    "Plastic Straws & Cutlery": {
        "problem": "Small disposable cutlery and straws escape recycling sorting and directly threaten wildlife.",
        "action": "Request 'No Cutlery / No Straw' when ordering online, and keep a travel set of bamboo/steel utensils.",
        "reduction_factor": 0.95,
        "explanation": "Calculated assuming a 95% reduction by opting out of disposable utensils.",
        "difficulty": "Very Easy",
        "timeline": "Week 1 (Quick Win)",
        "co_benefits": "Zero-cost habit with immediate environmental impact.",
    },
    "Personal-Care Product Packaging": {
        "problem": "Heavy shampoo and body wash bottles with metal spring pumps are notoriously difficult to recycle.",
        "action": "Switch to packaging-free solid shampoo bars, bamboo toothbrushes, and refillable glass dispensers.",
        "reduction_factor": 0.70,
        "explanation": "Calculated assuming a 70% reduction by substituting bottled soaps with concentrated solid bars.",
        "difficulty": "Medium",
        "timeline": "Month 2+ (Structural Swap)",
        "co_benefits": "Solid bars last longer, avoid synthetic water fillers, and are leak-proof for travel.",
    },
    "Other Plastic Packaging": {
        "problem": "E-commerce bubble wrap, poly-mailers, and cling film represent high-volume unsegregated plastic waste.",
        "action": "Consolidate online deliveries into fewer shipments and replace kitchen cling film with beeswax wraps.",
        "reduction_factor": 0.50,
        "explanation": "Calculated assuming a 50% cut in packaging through grouped shipping and reusable silicone covers.",
        "difficulty": "Medium",
        "timeline": "Weeks 2-4 (Habit Shift)",
        "co_benefits": "Reduces clutter at home and cuts unrecyclable mixed film waste.",
    },
}


def generate_recommendations(footprint_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate sorted, quantified plastic reduction recommendations for non-zero categories."""
    breakdown = footprint_results.get("category_breakdown") or footprint_results.get("breakdown") or {}
    recommendations: List[Dict[str, Any]] = []

    for category, stats in breakdown.items():
        weekly_g = float(stats.get("weekly_grams", 0.0) or 0.0)
        annual_kg = float(stats.get("annual_kg", 0.0) or 0.0)

        if weekly_g > 0:
            catalog_item = RECOMMENDATION_CATALOG.get(
                category,
                {
                    "problem": f"Noticeable plastic consumption identified in {category}.",
                    "action": "Look for reusable alternatives or reduce single-use occurrences.",
                    "reduction_factor": 0.50,
                    "explanation": "Estimated 50% reduction achievable via reusable substitutes.",
                    "difficulty": "Medium",
                    "timeline": "Weeks 2-4 (Habit Shift)",
                    "co_benefits": "Reduces overall plastic accumulation.",
                },
            )

            factor = float(catalog_item["reduction_factor"])
            potential_weekly_g_saved = weekly_g * factor
            potential_annual_kg_saved = annual_kg * factor
            co2_factor = float(PRODUCT_DATABASE.get(category, {}).get("co2e_kg_per_kg", 2.6))
            potential_co2e_saved_kg = potential_annual_kg_saved * co2_factor

            if potential_annual_kg_saved >= 3.0:
                impact = "High Impact"
            elif potential_annual_kg_saved >= 1.0:
                impact = "Medium Impact"
            else:
                impact = "Low Impact"

            recommendations.append(
                {
                    "category": category,
                    "impact": impact,
                    "difficulty": catalog_item["difficulty"],
                    "timeline": catalog_item.get("timeline", "Weeks 2-4 (Habit Shift)"),
                    "reduction_factor": factor,
                    "current_weekly_g": round(weekly_g, 2),
                    "current_annual_kg": round(annual_kg, 3),
                    "problem": catalog_item["problem"],
                    "action": catalog_item["action"],
                    "potential_weekly_saved_g": round(potential_weekly_g_saved, 1),
                    "potential_annual_saved_kg": round(potential_annual_kg_saved, 2),
                    "potential_co2e_saved_kg": round(potential_co2e_saved_kg, 2),
                    "explanation": catalog_item["explanation"],
                    "co_benefits": catalog_item["co_benefits"],
                }
            )

    recommendations.sort(key=lambda x: x["potential_annual_saved_kg"], reverse=True)
    return recommendations


def generate_30_day_action_plan(recommendations: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group recommendations into a phased 30-day rollout by implementation difficulty/timeline."""
    phases: Dict[str, List[Dict[str, Any]]] = {
        "Week 1 (Quick Win)": [],
        "Weeks 2-4 (Habit Shift)": [],
        "Month 2+ (Structural Swap)": [],
    }
    for rec in recommendations:
        phase = rec.get("timeline", "Weeks 2-4 (Habit Shift)")
        phases.setdefault(phase, []).append(rec)
    return phases


def get_diagnostic_summary(
    footprint_results: Dict[str, Any],
    top_recommendations: List[Dict[str, Any]],
) -> str:
    """Generate a tailored, deterministic offline/online diagnostic overview."""
    annual_kg = float(footprint_results.get("annual_kg", 0.0) or 0.0)
    top_cat = str(footprint_results.get("highest_contributor", "None"))
    rec_pct = float(footprint_results.get("recyclability_weighted_pct", 0.0) or 0.0)

    if annual_kg == 0:
        return (
            "🌱 **Zero Plastic Footprint Detected!** You have recorded zero single-use plastic "
            "consumption. Continue prioritizing zero-waste habits to maintain this gold standard."
        )

    india_avg = BENCHMARKS["India Average"]["annual_kg"]
    global_avg = BENCHMARKS["Global Average"]["annual_kg"]
    if annual_kg <= india_avg:
        bench_note = f"below the India baseline ({india_avg:.0f} kg/year)"
    elif annual_kg <= global_avg:
        bench_note = f"below the global average ({global_avg:.0f} kg/year) but above the India baseline ({india_avg:.0f} kg/year)"
    else:
        bench_note = f"above the global average ({global_avg:.0f} kg/year)"

    top_saving = top_recommendations[0] if top_recommendations else None
    total_possible = sum(float(r.get("potential_annual_saved_kg", 0.0)) for r in top_recommendations)
    total_co2_possible = sum(float(r.get("potential_co2e_saved_kg", 0.0)) for r in top_recommendations)

    top_saving_text = (
        f"Targeting **{top_saving['category']}** first saves up to **{top_saving['potential_annual_saved_kg']} kg/year** "
        f"({top_saving['difficulty'].lower()} difficulty)."
        if top_saving
        else ""
    )

    return (
        f"📊 **Diagnostic Overview:** Your projected annual plastic consumption is **{annual_kg:.2f} kg/year** "
        f"({bench_note}), with an estimated weighted recyclability of **{rec_pct:.1f}%**. "
        f"Your primary hotspot is **{top_cat}**. {top_saving_text} "
        f"Adopting all suggested swaps can eliminate up to **{total_possible:.2f} kg/year** "
        f"(~**{total_co2_possible:.1f} kg CO₂e** avoided)."
    )


def get_llm_enhanced_summary_detailed(
    footprint_results: Dict[str, Any],
    top_recommendations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return structured diagnostic summary completely offline without API keys."""
    return {
        "summary": get_diagnostic_summary(footprint_results, top_recommendations),
        "used_llm": False,
        "error": None,
    }


def get_llm_enhanced_summary(
    footprint_results: Dict[str, Any],
    top_recommendations: List[Dict[str, Any]],
) -> str:
    """Backward-compatible string summary helper."""
    return get_diagnostic_summary(footprint_results, top_recommendations)
