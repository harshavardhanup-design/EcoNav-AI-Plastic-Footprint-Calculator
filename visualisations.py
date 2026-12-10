"""
visualisations.py - Theme-Aware Interactive Visualizations with Plotly.
Adheres to the minimal-chrome Zinc + Eco design system with light/dark mode support,
non-clipped outside labels, and unique chronological history markers.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

THEME_COLORS = {
    "primary": "#16a34a",
    "palette": [
        "#16a34a",
        "#22c55e",
        "#0d9488",
        "#2563eb",
        "#0284c7",
        "#d97706",
        "#dc2626",
        "#7c3aed",
    ],
}


def _base_layout(is_dark: bool = False) -> Dict[str, Any]:
    text_color = "#e4e4e7" if is_dark else "#27272a"
    grid_color = "rgba(255,255,255,0.08)" if is_dark else "rgba(0,0,0,0.06)"
    return {
        "template": "plotly_dark" if is_dark else "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Segoe UI, system-ui, sans-serif", "color": text_color, "size": 11},
        "legend": {"font": {"color": text_color, "size": 10}},
        "xaxis": {
            "gridcolor": grid_color,
            "zerolinecolor": grid_color,
            "tickfont": {"size": 10, "color": text_color},
            "title": {"font": {"size": 11, "color": text_color}},
            "automargin": True,
        },
        "yaxis": {
            "gridcolor": grid_color,
            "zerolinecolor": grid_color,
            "tickfont": {"size": 10, "color": text_color},
            "title": {"font": {"size": 11, "color": text_color}},
            "automargin": True,
        },
    }


def _empty_figure(message: str, is_dark: bool = False, height: int = 340) -> go.Figure:
    fig = go.Figure()
    color = "#22c55e" if is_dark else "#16a34a"
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"size": 14, "color": color, "family": "DM Sans, sans-serif"},
    )
    layout = _base_layout(is_dark)
    layout.update({"height": height, "margin": {"l": 16, "r": 16, "t": 20, "b": 20}})
    layout["xaxis"]["visible"] = False
    layout["yaxis"]["visible"] = False
    fig.update_layout(**layout)
    return fig


def create_category_pie_chart(category_breakdown: Dict[str, Any], is_dark: bool = False) -> go.Figure:
    labels: List[str] = []
    values: List[float] = []
    for cat, stats in category_breakdown.items():
        if float(stats.get("weekly_grams", 0.0)) > 0:
            labels.append(cat)
            values.append(float(stats["weekly_grams"]))

    if not values:
        return _empty_figure("No plastic consumption recorded (0 g)", is_dark=is_dark, height=350)

    palette = THEME_COLORS["palette"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker={"colors": colors, "line": {"color": "#0c0c0f" if is_dark else "#ffffff", "width": 2}},
                textinfo="percent",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>%{value:.1f} g/week (%{percent})<extra></extra>",
            )
        ]
    )
    text_color = "#e4e4e7" if is_dark else "#27272a"
    layout = _base_layout(is_dark)
    layout.update(
        {
            "showlegend": True,
            "legend": {
                "orientation": "h",
                "yanchor": "top",
                "y": -0.18,
                "xanchor": "center",
                "x": 0.5,
                "font": {"size": 10, "color": text_color},
            },
            "margin": {"l": 12, "r": 12, "t": 12, "b": 84},
            "height": 390,
        }
    )
    fig.update_layout(**layout)
    return fig


def create_category_bar_chart(category_breakdown: Dict[str, Any], is_dark: bool = False) -> go.Figure:
    data = []
    for cat, stats in category_breakdown.items():
        annual = float(stats.get("annual_kg", 0.0))
        if annual > 0:
            data.append({"Category": cat, "Annual (kg)": annual})

    if not data:
        return _empty_figure("No plastic items to display", is_dark=is_dark, height=350)

    df = pd.DataFrame(data).sort_values("Annual (kg)", ascending=True)
    max_val = float(df["Annual (kg)"].max())

    fig = px.bar(
        df,
        x="Annual (kg)",
        y="Category",
        orientation="h",
        color="Annual (kg)",
        color_continuous_scale=["#86efac", "#16a34a", "#14532d"],
        text="Annual (kg)",
    )
    fig.update_traces(
        texttemplate="%{text:.2f} kg",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.2f} kg/year<extra></extra>",
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "xaxis_title": "Estimated Annual Plastic (kg)",
            "yaxis_title": "",
            "coloraxis_showscale": False,
            "height": 370,
            "margin": {"l": 12, "r": 64, "t": 12, "b": 36},
        }
    )
    layout["xaxis"]["range"] = [0, max_val * 1.22 if max_val > 0 else 1]
    fig.update_layout(**layout)
    return fig


def create_polymer_breakdown_chart(polymer_breakdown: Dict[str, Any], is_dark: bool = False) -> go.Figure:
    """Visualize annual plastic mass grouped by polymer resin code and recyclability."""
    if not polymer_breakdown:
        return _empty_figure("No polymer resin data available", is_dark=is_dark, height=320)

    tier_colors = {
        "High": "#16a34a",
        "Moderate": "#2563eb",
        "Low": "#d97706",
        "Very Low": "#dc2626",
    }
    rows = []
    for resin, pdata in polymer_breakdown.items():
        if float(pdata.get("annual_kg", 0.0)) > 0:
            rows.append(
                {
                    "Resin": resin,
                    "Annual (kg)": float(pdata["annual_kg"]),
                    "Recyclability": pdata.get("recyclability_tier", "Low"),
                    "Color": tier_colors.get(pdata.get("recyclability_tier", "Low"), "#71717a"),
                }
            )

    if not rows:
        return _empty_figure("No polymer resin data available", is_dark=is_dark, height=320)

    df = pd.DataFrame(rows).sort_values("Annual (kg)", ascending=True)
    max_val = float(df["Annual (kg)"].max())

    fig = go.Figure(
        go.Bar(
            x=df["Annual (kg)"],
            y=df["Resin"],
            orientation="h",
            marker_color=df["Color"],
            text=[f"{v:.2f} kg ({t})" for v, t in zip(df["Annual (kg)"], df["Recyclability"])],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:.2f} kg/year<extra></extra>",
        )
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "xaxis_title": "Annual Mass by Resin (kg)",
            "yaxis_title": "",
            "height": 320,
            "margin": {"l": 12, "r": 110, "t": 12, "b": 36},
        }
    )
    layout["xaxis"]["range"] = [0, max_val * 1.32 if max_val > 0 else 1]
    fig.update_layout(**layout)
    return fig


def create_benchmark_comparison_chart(
    user_annual_kg: float,
    benchmarks: Dict[str, Any],
    is_dark: bool = False,
) -> go.Figure:
    categories = ["Your Footprint"] + list(benchmarks.keys())
    values = [float(user_annual_kg)] + [float(benchmarks[k]["annual_kg"]) for k in benchmarks.keys()]

    india_avg = float(benchmarks.get("India Average", {}).get("annual_kg", 11.0))
    global_avg = float(benchmarks.get("Global Average", {}).get("annual_kg", 28.0))

    if user_annual_kg <= india_avg:
        user_color = "#16a34a"
    elif user_annual_kg <= global_avg:
        user_color = "#d97706"
    else:
        user_color = "#dc2626"

    neutral_bar = "#52525b" if is_dark else "#a1a1aa"
    colors = [user_color] + [neutral_bar] * len(benchmarks)
    max_val = max(values) if values else 1.0

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=values,
            marker_color=colors,
            text=[f"{v:.1f} kg" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>%{y:.1f} kg/year<extra></extra>",
        )
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "yaxis_title": "Kilograms of Plastic / Year",
            "height": 360,
            "margin": {"l": 16, "r": 16, "t": 28, "b": 36},
        }
    )
    layout["yaxis"]["range"] = [0, max_val * 1.18 if max_val > 0 else 10]
    fig.update_layout(**layout)
    return fig


def create_reduction_target_chart(
    current_kg: float,
    target_kg: float,
    is_dark: bool = False,
    saved_kg: Optional[float] = None,
) -> go.Figure:
    resolved_saved = max(0.0, float(current_kg) - float(target_kg)) if saved_kg is None else max(0.0, float(saved_kg))
    max_val = max(float(current_kg), float(target_kg), 0.1)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current Footprint",
            x=["Current Annual", "Target Annual", "Annual Reduction"],
            y=[float(current_kg), float(target_kg), resolved_saved],
            marker_color=["#ef4444", "#16a34a", "#2563eb"],
            text=[f"{current_kg:.2f} kg", f"{target_kg:.2f} kg", f"-{resolved_saved:.2f} kg"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>%{y:.2f} kg/year<extra></extra>",
        )
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "showlegend": False,
            "yaxis_title": "Kilograms / Year",
            "height": 320,
            "margin": {"l": 16, "r": 16, "t": 28, "b": 30},
        }
    )
    layout["yaxis"]["range"] = [0, max_val * 1.22]
    fig.update_layout(**layout)
    return fig


def create_savings_waterfall_chart(
    simulation: Dict[str, Any],
    is_dark: bool = False,
) -> go.Figure:
    """Compare baseline annual footprint against simulated habit savings."""
    current_kg = float(simulation.get("current_annual_kg", 0.0))
    saved_kg = float(simulation.get("saved_annual_kg", 0.0))
    projected_kg = float(simulation.get("projected_annual_kg", 0.0))
    max_val = max(current_kg, projected_kg, 0.1)

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Current Baseline", "Projected Savings", "New Footprint"],
                y=[current_kg, saved_kg, projected_kg],
                marker_color=["#71717a", "#2563eb", "#16a34a"],
                text=[f"{current_kg:.2f} kg", f"-{saved_kg:.2f} kg", f"{projected_kg:.2f} kg"],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "yaxis_title": "Annual Plastic (kg)",
            "height": 300,
            "margin": {"l": 16, "r": 16, "t": 28, "b": 28},
        }
    )
    layout["yaxis"]["range"] = [0, max_val * 1.22]
    fig.update_layout(**layout)
    return fig


def create_history_trend_chart(assessments: List[Dict[str, Any]], is_dark: bool = False) -> go.Figure:
    if not assessments:
        return _empty_figure("No assessments recorded yet", is_dark=is_dark, height=340)

    chronological = list(reversed(assessments))
    # Include record ID so multiple assessments within the same minute stay distinct on x-axis.
    labels = [f"#{a['id']} · {a['display_date']}" for a in chronological]
    actual_kg = [float(a["annual_kg"]) for a in chronological]
    target_kg = [float(a["target_annual_kg"]) for a in chronological]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=actual_kg,
            mode="lines+markers",
            name="Estimated Footprint (kg/yr)",
            line={"color": "#16a34a", "width": 3},
            marker={"size": 8, "color": "#15803d"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=target_kg,
            mode="lines+markers",
            name="Reduction Target (kg/yr)",
            line={"color": "#d97706", "width": 2, "dash": "dash"},
            marker={"size": 6, "color": "#f59e0b"},
        )
    )
    layout = _base_layout(is_dark)
    layout.update(
        {
            "xaxis_title": "Assessment Record",
            "yaxis_title": "Annual Plastic (kg)",
            "height": 380,
            "margin": {"l": 16, "r": 16, "t": 48, "b": 64},
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.03,
                "xanchor": "left",
                "x": 0.0,
                "font": {"color": "#e4e4e7" if is_dark else "#27272a", "size": 11},
            },
        }
    )
    layout["xaxis"]["tickangle"] = -20
    fig.update_layout(**layout)
    return fig
