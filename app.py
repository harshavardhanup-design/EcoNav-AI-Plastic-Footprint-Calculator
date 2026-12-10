"""
app.py - Main Streamlit Web Application.
EcoNav • AI-Based Plastic Footprint Calculator.
Tagline: Measure Your Plastic. Reduce Your Footprint.
"""

import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import streamlit as st

from calculator import (
    calculate_footprint,
    calculate_target_reduction,
    normalize_assessment_record,
    simulate_recommendation_plan,
)
from database import (
    clear_history,
    delete_assessment,
    export_assessments_csv,
    export_assessments_json,
    get_all_assessments,
    get_latest_assessment,
    init_db,
    save_assessment,
    update_assessment_target,
)
from image_classifier import classify_plastic_image_detailed
from product_data import BENCHMARKS, PRESETS, PRODUCT_DATABASE
from recommendations import (
    generate_30_day_action_plan,
    generate_recommendations,
    get_diagnostic_summary,
)
from visualisations import (
    create_benchmark_comparison_chart,
    create_category_bar_chart,
    create_category_pie_chart,
    create_history_trend_chart,
    create_polymer_breakdown_chart,
    create_reduction_target_chart,
    create_savings_waterfall_chart,
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload cap
APP_DIR = Path(__file__).resolve().parent
SUPPORTED_SAMPLES_DIR = APP_DIR / "supported_sample_images"
SAMPLE_IMAGES_DIR = APP_DIR / "sample_images"
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
PLOT_CONFIG = {"displayModeBar": False}

st.set_page_config(
    page_title="EcoNav • AI Plastic Footprint Calculator",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_db()

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "light"
if "current_results" not in st.session_state:
    st.session_state.current_results = None
if "reduction_target_pct" not in st.session_state:
    st.session_state.reduction_target_pct = 20.0
if "target_results" not in st.session_state:
    st.session_state.target_results = None
if "preset_select" not in st.session_state:
    st.session_state.preset_select = "Custom Manual Entry"
if "last_vision_result" not in st.session_state:
    st.session_state.last_vision_result = None

for _cat, _info in PRODUCT_DATABASE.items():
    st.session_state.setdefault(f"q_{_cat}", 0.0)
    st.session_state.setdefault(f"f_{_cat}", "weekly")
    st.session_state.setdefault(f"w_{_cat}", float(_info["default_weight_g"]))


def toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


def apply_preset_values(preset_name: str) -> None:
    """Synchronize form widget keys in session_state when a preset is chosen."""
    preset_map = PRESETS.get(preset_name, {})
    for cat, info in PRODUCT_DATABASE.items():
        qty, freq = preset_map.get(cat, (0.0, "weekly"))
        st.session_state[f"q_{cat}"] = float(qty)
        st.session_state[f"f_{cat}"] = freq
        st.session_state[f"w_{cat}"] = float(info["default_weight_g"])


def on_preset_change() -> None:
    apply_preset_values(st.session_state.preset_select)


def reset_form_to_zero() -> None:
    st.session_state.preset_select = "Custom Manual Entry"
    apply_preset_values("Custom Manual Entry")


IS_DARK = st.session_state.theme == "dark"

# ---------------------------------------------------------------------------
# Theme-Aware Design System CSS (Zinc + Eco Semantic Palette)
# ---------------------------------------------------------------------------
css_vars = {
    "bg": "#09090b" if IS_DARK else "#ffffff",
    "bg_subtle": "#0c0c0f" if IS_DARK else "#f9fafb",
    "card": "#0c0c0f" if IS_DARK else "#ffffff",
    "card_hover": "#131316" if IS_DARK else "#f4f4f5",
    "border": "#1e1e24" if IS_DARK else "#e4e4e7",
    "border_subtle": "#16161a" if IS_DARK else "#f0f0f2",
    "text": "#fafafa" if IS_DARK else "#09090b",
    "text_muted": "#a1a1aa" if IS_DARK else "#71717a",
    "text_dim": "#71717a" if IS_DARK else "#a1a1aa",
    "accent": "#2563eb",
    "eco": "#22c55e" if IS_DARK else "#16a34a",
    "eco_muted": "rgba(34,197,94,0.12)" if IS_DARK else "rgba(22,163,74,0.08)",
    "red": "#ef4444" if IS_DARK else "#dc2626",
    "red_muted": "rgba(239,68,68,0.12)" if IS_DARK else "rgba(220,38,38,0.08)",
    "amber": "#f59e0b" if IS_DARK else "#d97706",
    "amber_muted": "rgba(245,158,11,0.12)" if IS_DARK else "rgba(217,119,6,0.08)",
    "blue_muted": "rgba(37,99,235,0.14)" if IS_DARK else "rgba(37,99,235,0.08)",
    "shadow": "none" if IS_DARK else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)",
}

st.markdown(
    f"""
<style>
:root {{
    --bg: {css_vars['bg']};
    --bg-subtle: {css_vars['bg_subtle']};
    --card: {css_vars['card']};
    --card-hover: {css_vars['card_hover']};
    --border: {css_vars['border']};
    --border-subtle: {css_vars['border_subtle']};
    --text: {css_vars['text']};
    --text-muted: {css_vars['text_muted']};
    --text-dim: {css_vars['text_dim']};
    --accent: {css_vars['accent']};
    --green: {css_vars['eco']};
    --green-muted: {css_vars['eco_muted']};
    --red: {css_vars['red']};
    --red-muted: {css_vars['red_muted']};
    --amber: {css_vars['amber']};
    --amber-muted: {css_vars['amber_muted']};
    --blue-muted: {css_vars['blue_muted']};
    --shadow: {css_vars['shadow']};
    --radius: 10px;
    --font-sans: 'Segoe UI', 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'Cascadia Code', 'Consolas', 'Courier New', monospace;
}}

header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"],
.main, .block-container, section[data-testid="stMain"] {{
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-sans) !important;
}}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {{
    color: var(--text) !important;
}}
[data-testid="stMarkdownContainer"] code {{
    background-color: var(--bg-subtle) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    font-family: var(--font-mono) !important;
    padding: 0.1rem 0.35rem !important;
    border-radius: 5px !important;
}}

.block-container {{
    padding: 1.75rem 2.25rem 3rem !important;
    max-width: 1360px !important;
}}

[data-testid="stHorizontalBlock"] {{
    gap: 1.15rem !important;
}}
[data-testid="stVerticalBlock"] > div:has(> [data-testid="stHorizontalBlock"]) {{
    margin-bottom: 0.45rem !important;
}}

/* Theme-aware native Streamlit widget styling */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stCheckbox label p,
.stSlider label p,
.stSelectbox label p,
.stNumberInput label p,
.stTextInput label p,
.stFileUploader label p {{
    color: var(--text) !important;
}}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {{
    color: var(--text-muted) !important;
}}

[data-testid="stBaseButton-secondary"],
[data-testid="stPopover"] > div > button,
[data-testid="stDownloadButton"] > button,
[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    transition: all 0.15s ease !important;
}}
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopover"] > div > button:hover,
[data-testid="stDownloadButton"] > button:hover {{
    background-color: var(--card-hover) !important;
    border-color: var(--green) !important;
    color: var(--text) !important;
}}
[data-testid="stBaseButton-secondary"]:disabled,
[data-testid="stBaseButton-secondary"][disabled] {{
    color: var(--text-muted) !important;
    background-color: var(--bg-subtle) !important;
    border-color: var(--border) !important;
    opacity: 0.65 !important;
}}
[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button {{
    background-color: var(--green) !important;
    color: #ffffff !important;
    border: 1px solid var(--green) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] svg,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
[data-baseweb="base-input"] > input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stNumberInputContainer"],
[data-testid="stNumberInputContainer"] input,
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    border-color: var(--border) !important;
}}
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg {{
    color: var(--text-muted) !important;
    stroke: var(--text-muted) !important;
}}
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
    background-color: var(--card-hover) !important;
    color: var(--text) !important;
}}
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-baseweb="notification"] {{
    background-color: var(--bg-subtle) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}}
[data-testid="stAlert"] *,
[data-baseweb="notification"] * {{
    color: var(--text) !important;
}}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stThumbValue"] {{
    color: var(--text-muted) !important;
}}
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    border-radius: var(--radius) !important;
}}
[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important;
}}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {{
    color: var(--text) !important;
    fill: var(--text) !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--bg-subtle) !important;
    border: 1px dashed var(--border) !important;
    color: var(--text) !important;
}}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {{
    color: var(--text-muted) !important;
}}
[data-testid="stTabs"] button:not([data-baseweb="tab"]),
[data-testid="stTabs"] button[aria-label*="scroll"],
[data-testid="stTabs"] button[aria-label*="Scroll"],
[data-baseweb="tab-list"] button[aria-hidden="true"] {{
    background: var(--card) !important;
    background-color: var(--card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}}

/* Tabs (pill-style) */
[data-baseweb="tab-list"] {{
    gap: 4px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    flex-wrap: wrap !important;
    overflow: visible !important;
}}
button[data-baseweb="tab"] {{
    background: transparent !important;
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.8rem !important;
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    transition: all 0.18s ease !important;
}}
button[data-baseweb="tab"]:hover {{
    color: var(--text) !important;
    background: var(--card-hover) !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--text) !important;
    background: var(--card) !important;
    border-color: var(--border) !important;
    box-shadow: var(--shadow) !important;
}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* Header */
.brand-wrap {{
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}}
.brand-title {{
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text);
    margin: 0;
    line-height: 1.2;
}}
.brand-sub {{
    font-size: 0.86rem;
    color: var(--text-muted);
    margin: 0;
}}

/* Cards */
.metric-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.05rem 1.2rem;
    min-height: 112px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: var(--shadow);
    transition: border-color 0.18s ease, transform 0.18s ease;
}}
.metric-card:hover {{
    border-color: var(--green);
}}
.metric-label {{
    font-size: 0.74rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.metric-value {{
    font-family: var(--font-mono);
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.03em;
    margin-top: 0.2rem;
    white-space: nowrap;
}}
.metric-value-sm {{
    font-family: var(--font-sans);
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text);
    margin-top: 0.45rem;
    line-height: 1.35;
}}
.metric-delta {{
    font-size: 0.74rem;
    font-weight: 500;
    margin-top: 0.45rem;
    padding: 2px 8px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
}}
.delta-up {{ color: var(--green); background: var(--green-muted); }}
.delta-down {{ color: var(--red); background: var(--red-muted); }}
.delta-warn {{ color: var(--amber); background: var(--amber-muted); }}
.delta-info {{ color: var(--accent); background: var(--blue-muted); }}

.chart-wrap {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.15rem 1.25rem 0.5rem;
    box-shadow: var(--shadow);
    margin-bottom: 0.85rem;
}}
.chart-title {{
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text);
}}
.chart-subtitle {{
    font-size: 0.75rem;
    color: var(--text-dim);
    margin-bottom: 0.45rem;
}}

.info-card {{
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-left: 4px solid var(--green);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
    color: var(--text);
    font-size: 0.88rem;
    line-height: 1.55;
}}

.rec-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--shadow);
    transition: border-color 0.18s ease;
}}
.rec-card:hover {{
    border-color: var(--green);
}}

/* Badges */
.badge {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}}
.badge-green {{ color: var(--green); background: var(--green-muted); }}
.badge-red {{ color: var(--red); background: var(--red-muted); }}
.badge-amber {{ color: var(--amber); background: var(--amber-muted); }}
.badge-blue {{ color: var(--accent); background: var(--blue-muted); }}

/* Tables */
.table-wrap {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.75rem 1rem;
    overflow-x: auto;
    box-shadow: var(--shadow);
}}
.data-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.82rem;
}}
.data-table th {{
    text-align: left;
    padding: 0.65rem 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
}}
.data-table td {{
    padding: 0.65rem 0.75rem;
    color: var(--text);
    border-bottom: 1px solid var(--border-subtle);
    vertical-align: middle;
}}
.data-table tr:last-child td {{
    border-bottom: none;
}}
.mono {{
    font-family: var(--font-mono);
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------
def esc(val: Any) -> str:
    return html.escape(str(val))


def md_bold_to_html(val: str) -> str:
    """Safely escape HTML then convert Markdown **bold** spans to <strong>."""
    escaped = esc(val)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def metric_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_type: str = "info",
    small_value: bool = False,
) -> None:
    val_cls = "metric-value-sm" if small_value else "metric-value"
    delta_html = (
        f'<div class="metric-delta delta-{esc(delta_type)}">{esc(delta)}</div>'
        if delta
        else ""
    )
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{esc(label)}</div>
            <div class="{val_cls}">{esc(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_card_start(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="chart-wrap">
            <div class="chart-title">{esc(title)}</div>
            <div class="chart-subtitle">{esc(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def chart_card_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def recyclability_badge(tier: str) -> str:
    cls_map = {
        "High": "badge-green",
        "Moderate": "badge-blue",
        "Low": "badge-amber",
        "Very Low": "badge-red",
    }
    cls = cls_map.get(tier, "badge-amber")
    return f'<span class="badge {cls}">{esc(tier)}</span>'


def get_active_results() -> Optional[Dict[str, Any]]:
    """Return active session results or cleanly hydrate the latest DB record."""
    if st.session_state.current_results is not None:
        return st.session_state.current_results
    latest = get_latest_assessment()
    if latest:
        hydrated = normalize_assessment_record(latest)
        st.session_state.current_results = hydrated
        return hydrated
    return None


def benchmark_badge(annual_kg: float) -> tuple[str, str]:
    india_avg = BENCHMARKS["India Average"]["annual_kg"]
    global_avg = BENCHMARKS["Global Average"]["annual_kg"]
    if annual_kg == 0:
        return "Zero single-use plastic", "up"
    if annual_kg <= india_avg:
        return f"Below India avg ({india_avg:.0f} kg/yr)", "up"
    if annual_kg <= global_avg:
        return f"Below Global avg ({global_avg:.0f} kg/yr)", "warn"
    return f"Above Global avg ({global_avg:.0f} kg/yr)", "down"


# ---------------------------------------------------------------------------
# Header Bar
# ---------------------------------------------------------------------------
head_left, head_right = st.columns([8.2, 1.8])
with head_left:
    st.markdown(
        """
        <div class="brand-wrap">
            <h1 class="brand-title">🌱 EcoNav · AI Plastic Footprint Calculator</h1>
            <p class="brand-sub">Measure Your Plastic. Reduce Your Footprint. • Works 100% Offline &amp; Online</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with head_right:
    theme_label = "☀️ Light Mode" if IS_DARK else "🌙 Dark Mode"
    st.button(theme_label, on_click=toggle_theme, use_container_width=True, key="theme_toggle_btn")


# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
(
    tab_home,
    tab_calc,
    tab_results,
    tab_recs,
    tab_goal,
    tab_history,
    tab_about,
) = st.tabs(
    [
        "🏠 Overview",
        "📝 Calculate Footprint",
        "📊 Results Dashboard",
        "💡 AI Recommendations",
        "🎯 Reduction Goal",
        "📜 Assessment History",
        "📖 Methodology",
    ]
)


# ===========================================================================
# TAB 1: OVERVIEW
# ===========================================================================
with tab_home:
    active = get_active_results()
    all_history = get_all_assessments()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val = f"{active['weekly_kg']:.2f} kg" if active else "—"
        delta = f"{active['weekly_grams']:.0f} g/week" if active else "No assessment yet"
        metric_card("Weekly Footprint", val, delta=delta, delta_type="info")
    with c2:
        val = f"{active['annual_kg']:.2f} kg" if active else "—"
        if active:
            b_txt, b_type = benchmark_badge(active["annual_kg"])
        else:
            b_txt, b_type = "Complete assessment", "info"
        metric_card("Annual Projection", val, delta=b_txt, delta_type=b_type)
    with c3:
        if active and active.get("target_annual_kg") is not None:
            t_val = f"{active['target_annual_kg']:.2f} kg"
            t_pct = active.get("reduction_target_pct", st.session_state.reduction_target_pct)
            t_delta = f"-{t_pct:.0f}% target goal"
        else:
            t_val = "—"
            t_delta = "Set target in Goal tab"
        metric_card("Reduction Target", t_val, delta=t_delta, delta_type="up")
    with c4:
        val = active["highest_contributor"] if active else "—"
        metric_card(
            "Primary Hotspot",
            val,
            delta=f"{len(all_history)} saved record(s)",
            delta_type="warn" if active and active["annual_kg"] > 0 else "info",
            small_value=True,
        )

    st.markdown(
        """
        <div class="info-card">
            <b>🔬 EVS Scientific Distinction:</b> This calculator quantifies <b>plastic consumption mass</b>
            (grams &amp; kilograms), weights each category by <b>polymer resin recyclability</b> (#1 PET through #7 MLP),
            and estimates indicative cradle-to-gate <b>CO₂e emissions</b>. Measuring consumption mass is the prerequisite
            baseline before estimating municipal recovery potential or ecological leakage.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 📚 Standard Product Baselines & Polymer Reference")
    ref_rows = []
    for cat, info in PRODUCT_DATABASE.items():
        ref_rows.append(
            f"<tr>"
            f"<td><b>{esc(info['icon'])} {esc(cat)}</b><br><span style='color:var(--text-muted);font-size:0.75rem;'>{esc(info['unit_description'])}</span></td>"
            f"<td class='mono'>{info['default_weight_g']:.1f} g</td>"
            f"<td class='mono'>{esc(info['typical_range'])}</td>"
            f"<td>{esc(info['resin_code'])}</td>"
            f"<td>{recyclability_badge(info['recyclability_tier'])}</td>"
            f"<td class='mono'>{info['co2e_kg_per_kg']:.1f} kg/kg</td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="table-wrap">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Category &amp; Reference Unit</th>
                        <th>Default Weight</th>
                        <th>Typical Range</th>
                        <th>Resin</th>
                        <th>Recyclability</th>
                        <th>CO₂e Factor</th>
                    </tr>
                </thead>
                <tbody>{''.join(ref_rows)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# TAB 2: CALCULATE FOOTPRINT
# ===========================================================================
with tab_calc:
    st.markdown("### 📝 Plastic Usage Assessment")

    with st.expander("📷 Optional: AI Photo Identification & Sample Tester"):
        img_col1, img_col2 = st.columns([1.2, 1.8])
        selected_image: Optional[Image.Image] = None
        image_source_label = ""

        with img_col1:
            uploaded_img = st.file_uploader(
                "Upload Product Photo (JPG/PNG, max 10 MB)",
                type=["jpg", "jpeg", "png"],
                key="photo_uploader",
            )
            sample_entries: Dict[str, Path] = {}
            if SUPPORTED_SAMPLES_DIR.exists():
                for p in sorted(SUPPORTED_SAMPLES_DIR.iterdir()):
                    if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                        sample_entries[f"Supported · {p.name}"] = p
            if SAMPLE_IMAGES_DIR.exists():
                for p in sorted(SAMPLE_IMAGES_DIR.iterdir()):
                    if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                        sample_entries[f"Legacy Sample · {p.name}"] = p

            sample_choice = st.selectbox(
                "Or test a bundled sample image:",
                ["None"] + list(sample_entries.keys()),
                key="sample_img_select",
                help="Supported samples cover all 8 plastic categories (.jpg/.jpeg/.png); legacy samples also include non-plastic stress-test photos.",
            )

        if uploaded_img is not None:
            if uploaded_img.size > MAX_IMAGE_BYTES:
                st.error("Uploaded file exceeds 10 MB limit. Please choose a smaller image.")
            else:
                try:
                    selected_image = Image.open(uploaded_img)
                    selected_image.load()
                    image_source_label = uploaded_img.name
                except Exception as exc:
                    st.error(f"Could not decode image: {exc}")
        elif sample_choice != "None" and sample_choice in sample_entries:
            sample_path = sample_entries[sample_choice]
            if sample_path.exists():
                selected_image = Image.open(sample_path)
                selected_image.load()
                image_source_label = sample_choice

        with img_col2:
            if selected_image is not None:
                pv_col, res_col = st.columns([1, 2.0])
                with pv_col:
                    st.image(selected_image, caption=image_source_label, use_container_width=True)
                with res_col:
                    vision_res = classify_plastic_image_detailed(selected_image)
                    st.session_state.last_vision_result = vision_res
                    backend_badge = {
                        "mobilenet_v2": "Local MobileNetV2 (Offline)",
                        "local_vision": "Offline Visual Feature Analyzer",
                    }.get(vision_res["backend"], "Local Classifier")

                    st.caption(f"Backend: **{backend_badge}**")
                    if vision_res["category"]:
                        st.success(vision_res["message"])
                        if vision_res.get("reasoning"):
                            st.caption(f"Reasoning: {vision_res['reasoning']}")
                        pred_cat = vision_res["category"]
                        if st.button(
                            "➕ Add +1 to Form",
                            key="apply_vision_btn",
                            help=f"Increment {pred_cat} quantity by 1 in the form below",
                        ):
                            st.session_state[f"q_{pred_cat}"] = float(st.session_state.get(f"q_{pred_cat}", 0.0)) + 1.0
                            st.toast(f"Added +1 to {pred_cat} in the form below!")
                    else:
                        st.info(vision_res["message"])
                        if vision_res.get("reasoning"):
                            st.caption(f"Details: {vision_res['reasoning']}")
            else:
                st.info("Upload a product photo or pick a sample image on the left to classify it.")

    ctrl_col1, ctrl_col2 = st.columns([3.5, 1])
    with ctrl_col1:
        st.selectbox(
            "⚡ Quick Lifestyle Preset (updates values below)",
            list(PRESETS.keys()),
            key="preset_select",
            on_change=on_preset_change,
        )
    with ctrl_col2:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        st.button("↺ Reset to Zero", on_click=reset_form_to_zero, use_container_width=True, key="reset_form_btn")

    with st.form("plastic_form"):
        form_data: List[Dict[str, Any]] = []
        freq_options = ["daily", "weekly", "monthly"]

        for category, info in PRODUCT_DATABASE.items():
            st.markdown(f"**{info['icon']} {category}**")
            c1, c2, c3, c4 = st.columns([1.8, 1.8, 1.8, 3.2])
            with c1:
                qty = st.number_input(
                    "Quantity",
                    min_value=0.0,
                    max_value=500.0,
                    step=1.0,
                    key=f"q_{category}",
                )
            with c2:
                freq = st.selectbox(
                    "Frequency",
                    freq_options,
                    key=f"f_{category}",
                )
            with c3:
                wt = st.number_input(
                    "Unit Weight (g)",
                    min_value=0.1,
                    max_value=500.0,
                    step=0.5,
                    key=f"w_{category}",
                )
            with c4:
                st.caption(f"**Polymer:** {info['plastic_type']}")
                st.caption(f"**Typical:** {info['typical_range']} • **Recyclability:** {info['recyclability_tier']}")

            form_data.append(
                {
                    "category": category,
                    "quantity": qty,
                    "frequency": freq,
                    "weight_g": wt,
                    "plastic_type": info["plastic_type"],
                    "resin_code": info["resin_code"],
                    "recyclability_tier": info["recyclability_tier"],
                    "recyclability_score": info["recyclability_score"],
                    "co2e_kg_per_kg": info["co2e_kg_per_kg"],
                    "uncertainty": info["uncertainty_level"],
                }
            )
            st.divider()

        with st.expander("➕ Optional: Add Extra / Custom Plastic Item"):
            ec1, ec2, ec3, ec4 = st.columns([2.4, 1.6, 1.6, 1.6])
            with ec1:
                extra_cat = st.selectbox(
                    "Assign to Category",
                    list(PRODUCT_DATABASE.keys()),
                    index=len(PRODUCT_DATABASE) - 1,
                    key="extra_cat",
                )
            with ec2:
                extra_qty = st.number_input("Extra Quantity", min_value=0.0, max_value=500.0, value=0.0, step=1.0, key="extra_qty")
            with ec3:
                extra_freq = st.selectbox("Extra Frequency", freq_options, index=1, key="extra_freq")
            with ec4:
                extra_wt = st.number_input("Extra Unit Weight (g)", min_value=0.1, max_value=1000.0, value=15.0, step=0.5, key="extra_wt")

        submitted = st.form_submit_button("🧮 Calculate & Save Footprint", type="primary", use_container_width=True)

    if submitted:
        if extra_qty > 0:
            extra_meta = PRODUCT_DATABASE[extra_cat]
            form_data.append(
                {
                    "category": extra_cat,
                    "quantity": extra_qty,
                    "frequency": extra_freq,
                    "weight_g": extra_wt,
                    "plastic_type": extra_meta["plastic_type"],
                    "resin_code": extra_meta["resin_code"],
                    "recyclability_tier": extra_meta["recyclability_tier"],
                    "recyclability_score": extra_meta["recyclability_score"],
                    "co2e_kg_per_kg": extra_meta["co2e_kg_per_kg"],
                    "uncertainty": extra_meta["uncertainty_level"],
                }
            )

        results = calculate_footprint(form_data)
        target_calc = calculate_target_reduction(results["annual_kg"], st.session_state.reduction_target_pct)
        saved_id = save_assessment(results, st.session_state.reduction_target_pct, target_calc["target_annual_kg"])
        results["assessment_id"] = saved_id
        results["reduction_target_pct"] = st.session_state.reduction_target_pct
        results["target_annual_kg"] = target_calc["target_annual_kg"]

        st.session_state.current_results = results
        st.session_state.target_results = target_calc
        st.success(
            f"✅ Assessment saved (Record #{saved_id})! Annual projection: **{results['annual_kg']:.2f} kg/year** "
            f"(~{results['estimated_co2e_annual_kg']:.1f} kg CO₂e). Open **Results Dashboard** or **AI Recommendations** above."
        )


# ===========================================================================
# TAB 3: RESULTS DASHBOARD
# ===========================================================================
with tab_results:
    st.markdown("### 📊 Plastic Footprint & Polymer Dashboard")
    results = get_active_results()
    if results is None:
        st.warning("No assessment found. Complete an assessment in **Calculate Footprint** first.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("Daily Estimate", f"{results['daily_grams']:.1f} g", delta=f"{results['daily_kg']:.3f} kg/day", delta_type="info")
        with m2:
            metric_card("Weekly Total", f"{results['weekly_grams']:.1f} g", delta=f"{results['total_weekly_items']:.1f} items/week", delta_type="info")
        with m3:
            metric_card("Monthly Estimate", f"{results['monthly_kg']:.2f} kg", delta=f"{results['monthly_grams']:.0f} g/month", delta_type="info")
        with m4:
            b_txt, b_type = benchmark_badge(results["annual_kg"])
            metric_card("Annual Projection", f"{results['annual_kg']:.2f} kg", delta=b_txt, delta_type=b_type)

        s1, s2, s3 = st.columns(3)
        with s1:
            metric_card(
                "Est. Lifecycle CO₂e",
                f"{results.get('estimated_co2e_annual_kg', 0.0):.1f} kg/yr",
                delta="Cradle-to-gate resin estimate",
                delta_type="info",
            )
        with s2:
            rec_pct = float(results.get("recyclability_weighted_pct", 0.0))
            rec_type = "up" if rec_pct >= 60 else ("warn" if rec_pct >= 30 else "down")
            metric_card(
                "Weighted Recyclability",
                f"{rec_pct:.1f}%",
                delta="Mass-weighted infrastructure score",
                delta_type=rec_type,
            )
        with s3:
            unrec_kg = float(results.get("unrecyclable_annual_kg", 0.0))
            metric_card(
                "Hard-to-Recycle Mass",
                f"{unrec_kg:.2f} kg/yr",
                delta="Likely landfill / leakage risk",
                delta_type="down" if unrec_kg > 5 else "warn",
            )

        c1, c2 = st.columns(2)
        with c1:
            chart_card_start("Weekly Footprint Share", "Proportion of weekly plastic mass (grams) by category")
            st.plotly_chart(
                create_category_pie_chart(results["category_breakdown"], is_dark=IS_DARK),
                use_container_width=True,
                theme=None,
                config=PLOT_CONFIG,
                key="res_pie_chart",
            )
            chart_card_end()
        with c2:
            chart_card_start("Annual Mass by Category", "Projected annual consumption (kg/year) ranked by category")
            st.plotly_chart(
                create_category_bar_chart(results["category_breakdown"], is_dark=IS_DARK),
                use_container_width=True,
                theme=None,
                config=PLOT_CONFIG,
                key="res_bar_chart",
            )
            chart_card_end()

        c3, c4 = st.columns(2)
        with c3:
            chart_card_start("Polymer Resin & Recyclability Profile", "Annual mass grouped by resin type (#1 PET to #7 MLP)")
            st.plotly_chart(
                create_polymer_breakdown_chart(results.get("polymer_breakdown", {}), is_dark=IS_DARK),
                use_container_width=True,
                theme=None,
                config=PLOT_CONFIG,
                key="res_polymer_chart",
            )
            chart_card_end()
        with c4:
            chart_card_start("Regional Per-Capita Benchmarks", "Your annual footprint compared against India, Global, EU, and US averages")
            st.plotly_chart(
                create_benchmark_comparison_chart(results["annual_kg"], BENCHMARKS, is_dark=IS_DARK),
                use_container_width=True,
                theme=None,
                config=PLOT_CONFIG,
                key="res_benchmark_chart",
            )
            chart_card_end()

        st.markdown("#### 📋 Category Breakdown")
        bd_rows = []
        for cat, stats in sorted(
            results["category_breakdown"].items(),
            key=lambda kv: float(kv[1].get("annual_kg", 0.0)),
            reverse=True,
        ):
            meta = PRODUCT_DATABASE.get(cat, {})
            resin = stats.get("resin_code") or meta.get("resin_code", "Mixed")
            tier = stats.get("recyclability_tier") or meta.get("recyclability_tier", "Low")
            co2e = stats.get("estimated_co2e_kg")
            if co2e is None:
                co2e = float(stats.get("annual_kg", 0.0)) * float(meta.get("co2e_kg_per_kg", 2.6))
            bd_rows.append(
                f"<tr>"
                f"<td><b>{esc(cat)}</b></td>"
                f"<td>{esc(resin)}</td>"
                f"<td class='mono'>{float(stats.get('weekly_items', 0.0)):.1f}</td>"
                f"<td class='mono'>{float(stats.get('weekly_grams', 0.0)):.1f} g</td>"
                f"<td class='mono'>{float(stats.get('annual_kg', 0.0)):.2f} kg</td>"
                f"<td class='mono'>{float(stats.get('percentage', 0.0)):.1f}%</td>"
                f"<td>{recyclability_badge(tier)}</td>"
                f"<td class='mono'>{float(co2e):.1f} kg</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="table-wrap">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Category</th>
                            <th>Resin</th>
                            <th>Items/Wk</th>
                            <th>Grams/Wk</th>
                            <th>Annual (kg)</th>
                            <th>Share</th>
                            <th>Recyclability</th>
                            <th>Est. CO₂e</th>
                        </tr>
                    </thead>
                    <tbody>{''.join(bd_rows)}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 4: AI RECOMMENDATIONS & INTERACTIVE SIMULATOR
# ===========================================================================
with tab_recs:
    st.markdown("### 💡 AI Recommendations & What-If Simulator")
    results = get_active_results()
    if results is None:
        st.warning("No assessment found. Complete an assessment in **Calculate Footprint** first.")
    else:
        recs = generate_recommendations(results)
        if not recs:
            st.success("🎉 Zero single-use plastic recorded! Outstanding job maintaining zero-waste habits.")
        else:
            summary_text = get_diagnostic_summary(results, recs)
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="font-size:0.74rem;font-weight:600;color:var(--green);text-transform:uppercase;margin-bottom:0.3rem;">
                        Local Diagnostic Engine (Offline &amp; Online Ready)
                    </div>
                    {md_bold_to_html(summary_text)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            sim_left, sim_right = st.columns([1.25, 1.25])
            selected_recs: List[Dict[str, Any]] = []
            with sim_left:
                st.markdown("#### 🎛️ Interactive Habit Simulator")
                st.caption("Toggle habits you plan to adopt to preview your projected reduction:")
                for idx, rec in enumerate(recs):
                    checked = st.checkbox(
                        f"{rec['category']} (-{rec['potential_annual_saved_kg']} kg/yr · {rec['difficulty']})",
                        value=idx < 3,
                        key=f"sim_chk_{rec['category']}",
                    )
                    if checked:
                        selected_recs.append(rec)

                sim = simulate_recommendation_plan(results, selected_recs)
                sc1, sc2 = st.columns(2)
                with sc1:
                    metric_card(
                        "Simulated Savings",
                        f"-{sim['saved_annual_kg']:.2f} kg/yr",
                        delta=f"-{sim['effective_reduction_pct']:.1f}% footprint",
                        delta_type="up",
                    )
                with sc2:
                    metric_card(
                        "CO₂e Avoided",
                        f"-{sim['saved_co2e_kg']:.1f} kg",
                        delta=f"New total: {sim['projected_annual_kg']:.2f} kg/yr",
                        delta_type="info",
                    )

                if sim["effective_reduction_pct"] > 0 and st.button(
                    "🎯 Set Simulated Reduction as My Goal",
                    key="apply_sim_goal_btn",
                    use_container_width=True,
                ):
                    clamped_pct = max(5.0, min(90.0, round(sim["effective_reduction_pct"], 0)))
                    st.session_state.reduction_target_pct = clamped_pct
                    new_calc = calculate_target_reduction(results["annual_kg"], clamped_pct)
                    st.session_state.target_results = new_calc
                    if results.get("assessment_id"):
                        update_assessment_target(
                            int(results["assessment_id"]),
                            clamped_pct,
                            new_calc["target_annual_kg"],
                        )
                        results["reduction_target_pct"] = clamped_pct
                        results["target_annual_kg"] = new_calc["target_annual_kg"]
                    st.success(f"Updated reduction goal to {clamped_pct:.0f}% ({new_calc['target_annual_kg']:.2f} kg/yr)!")

            with sim_right:
                chart_card_start("What-If Impact Projection", "Current baseline vs simulated savings from checked habits")
                st.plotly_chart(
                    create_savings_waterfall_chart(sim, is_dark=IS_DARK),
                    use_container_width=True,
                    theme=None,
                    config=PLOT_CONFIG,
                    key="recs_waterfall_chart",
                )
                chart_card_end()

            st.markdown("#### 🗓️ Phased 30-Day Action Plan")
            phases = generate_30_day_action_plan(recs)
            for phase_name, phase_recs in phases.items():
                if not phase_recs:
                    continue
                st.markdown(f"**{phase_name}**")
                for r in phase_recs:
                    imp_cls = (
                        "badge-red"
                        if r["impact"] == "High Impact"
                        else ("badge-amber" if r["impact"] == "Medium Impact" else "badge-blue")
                    )
                    st.markdown(
                        f"""
                        <div class="rec-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                                <span style="font-weight:700;font-size:0.96rem;color:var(--green);">{esc(r['category'])}</span>
                                <span>
                                    <span class="badge {imp_cls}">{esc(r['impact'])}</span>
                                    <span class="badge badge-green">-{r['potential_annual_saved_kg']} kg/yr</span>
                                    <span class="badge badge-blue">{esc(r['difficulty'])}</span>
                                </span>
                            </div>
                            <p style="margin:0.55rem 0 0.35rem;font-size:0.86rem;"><b>Problem:</b> {esc(r['problem'])}</p>
                            <p style="margin:0 0 0.35rem;font-size:0.86rem;"><b>Action:</b> {esc(r['action'])}</p>
                            <p style="margin:0;font-size:0.78rem;color:var(--text-muted);">
                                <b>Co-benefit:</b> {esc(r['co_benefits'])} • <i>{esc(r['explanation'])}</i>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ===========================================================================
# TAB 5: REDUCTION GOAL
# ===========================================================================
with tab_goal:
    st.markdown("### 🎯 Plastic Reduction Target Planner")
    results = get_active_results()
    if results is None:
        st.warning("No assessment found. Complete an assessment in **Calculate Footprint** first.")
    else:
        target_pct = st.slider(
            "Select Reduction Target (%):",
            min_value=5.0,
            max_value=90.0,
            value=float(st.session_state.reduction_target_pct),
            step=5.0,
            key="goal_slider",
        )
        st.session_state.reduction_target_pct = target_pct
        calc = calculate_target_reduction(results["annual_kg"], target_pct)
        st.session_state.target_results = calc

        g1, g2, g3 = st.columns(3)
        with g1:
            metric_card("Target Annual Footprint", f"{calc['target_annual_kg']:.2f} kg/yr", delta=f"{calc['target_weekly_kg']:.3f} kg/week", delta_type="up")
        with g2:
            metric_card("Annual Plastic Prevented", f"{calc['difference_annual_kg']:.2f} kg/yr", delta=f"-{target_pct:.0f}% reduction", delta_type="info")
        with g3:
            metric_card("Weekly Plastic Prevented", f"{calc['difference_weekly_kg']:.3f} kg/wk", delta=f"{calc['difference_weekly_kg'] * 1000:.0f} g saved/week", delta_type="up")

        chart_card_start("Annual Target Comparison", "Baseline annual footprint vs reduced target and avoided plastic mass")
        st.plotly_chart(
            create_reduction_target_chart(
                results["annual_kg"],
                calc["target_annual_kg"],
                is_dark=IS_DARK,
                saved_kg=calc["difference_annual_kg"],
            ),
            use_container_width=True,
            theme=None,
            config=PLOT_CONFIG,
            key="goal_chart",
        )
        chart_card_end()

        if results.get("assessment_id"):
            if st.button("💾 Save Target to Latest Assessment", type="primary", key="save_goal_btn"):
                updated = update_assessment_target(
                    int(results["assessment_id"]),
                    target_pct,
                    calc["target_annual_kg"],
                )
                if updated:
                    results["reduction_target_pct"] = target_pct
                    results["target_annual_kg"] = calc["target_annual_kg"]
                    st.success(f"Saved {target_pct:.0f}% target ({calc['target_annual_kg']:.2f} kg/yr) to Record #{results['assessment_id']}.")


# ===========================================================================
# TAB 6: ASSESSMENT HISTORY
# ===========================================================================
with tab_history:
    st.markdown("### 📜 Assessment History & Exports")
    history = get_all_assessments()
    if not history:
        st.info("No assessments recorded yet. Complete an assessment to build your longitudinal trend.")
    else:
        chart_card_start("Plastic Footprint Trend Over Time", "Chronological comparison of estimated annual plastic vs target goals")
        st.plotly_chart(
            create_history_trend_chart(history, is_dark=IS_DARK),
            use_container_width=True,
            theme=None,
            config=PLOT_CONFIG,
            key="history_trend_chart",
        )
        chart_card_end()

        exp1, exp2, _ = st.columns([1.2, 1.2, 3.6])
        with exp1:
            st.download_button(
                "⬇ Export CSV",
                data=export_assessments_csv(history),
                file_name="plastic_footprint_history.csv",
                mime="text/csv",
                use_container_width=True,
                key="export_csv_btn",
            )
        with exp2:
            st.download_button(
                "⬇ Export JSON",
                data=export_assessments_json(history),
                file_name="plastic_footprint_history.json",
                mime="application/json",
                use_container_width=True,
                key="export_json_btn",
            )

        hist_rows = []
        for rec in history:
            b_txt, b_type = benchmark_badge(float(rec["annual_kg"]))
            badge_cls = "badge-green" if b_type == "up" else ("badge-amber" if b_type == "warn" else "badge-red")
            hist_rows.append(
                f"<tr>"
                f"<td class='mono'>#{int(rec['id'])}</td>"
                f"<td>{esc(rec['display_date'])}</td>"
                f"<td class='mono'>{float(rec['weekly_kg']):.3f} kg</td>"
                f"<td class='mono'>{float(rec['annual_kg']):.2f} kg</td>"
                f"<td class='mono'>{float(rec['target_annual_kg']):.2f} kg ({float(rec['reduction_target_pct']):.0f}%)</td>"
                f"<td>{esc(rec['highest_contributor'])}</td>"
                f"<td><span class='badge {badge_cls}'>{esc(b_txt)}</span></td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <div class="table-wrap" style="margin-top:0.5rem;">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Timestamp</th>
                            <th>Weekly</th>
                            <th>Annual</th>
                            <th>Target</th>
                            <th>Primary Hotspot</th>
                            <th>Benchmark Status</th>
                        </tr>
                    </thead>
                    <tbody>{''.join(hist_rows)}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 🛠️ Manage Records")
        mg1, mg2 = st.columns(2)
        with mg1:
            id_options = [int(r["id"]) for r in history]
            del_id = st.selectbox("Delete single record by ID:", id_options, key="del_single_select")
            if st.button("🗑️ Delete Selected Record", key="del_single_btn"):
                delete_assessment(del_id)
                if st.session_state.current_results and st.session_state.current_results.get("assessment_id") == del_id:
                    st.session_state.current_results = None
                st.success(f"Deleted Record #{del_id}.")
                st.rerun()
        with mg2:
            confirm_clear = st.checkbox("Confirm permanent deletion of all history records", key="confirm_clear_chk")
            if st.button("🗑️ Clear All History", disabled=not confirm_clear, key="clear_all_btn"):
                clear_history()
                st.session_state.current_results = None
                st.session_state.target_results = None
                st.success("All assessment history cleared.")
                st.rerun()


# ===========================================================================
# TAB 7: ABOUT & METHODOLOGY
# ===========================================================================
with tab_about:
    st.markdown("### 📖 EVS Scientific Methodology & Architecture")
    st.markdown(
        """
        **Project Title:** EcoNav — AI-Based Plastic Footprint Calculator  
        **Tagline:** *Measure Your Plastic. Reduce Your Footprint.*

        #### 1. Normalization & Mass Accounting
        All user-entered quantities are normalized to a **Weekly Baseline** before calculating daily, monthly, and annual totals:
        - `daily` → `quantity × 7.0`
        - `weekly` → `quantity × 1.0`
        - `monthly` → `quantity ÷ (52.142857 ÷ 12)`
        - `annual_kg = (weekly_items × unit_weight_g × 365 / 7) / 1000`

        #### 2. Polymer Recyclability & CO₂e Estimates
        - **Recyclability Index (0–100%):** Mass-weighted indicative recoverability based on polymer resin structure (e.g., #1 PET ~85%, #5 PP ~45%, #7 Multi-Layered Plastic ~5%). Actual municipal recovery varies by local sorting infrastructure.
        - **Cradle-to-Gate CO₂e (kg/yr):** Indicative resin production emissions factor (`~2.1–3.2 kg CO₂e / kg plastic`), useful for relative comparison across habit swaps rather than formal ISO-14040 LCA auditing.

        #### 3. Local-First Offline & Online Architecture
        - **Zero API Keys Required:** All calculations, SQLite persistence, interactive charts, photo classification, and reduction coaching execute locally without external API calls or internet access.
        - **Vision Classifier:** Uses cached local **PyTorch MobileNetV2** when installed, and always includes a built-in **NumPy/Pillow Visual Feature Analyzer** for offline geometry, texture, and palette classification.
        - **Recommendation Engine:** Deterministic mass-savings ranking paired with an interactive What-If habit simulator and 30-day phased action plan.

        #### 4. Citations
        - **UNEP / CPCB:** Single-Use Plastics LCA Meta-Analysis & India Plastic Waste Management baselines (`11 kg/person/year`).
        - **Our World in Data / UNEP Global Plastics Outlook:** Global average (`28 kg/person/year`).
        - **EPA / National Academy of Sciences, Eurostat, DEFRA UK, WRAP UK, Ellen MacArthur Foundation.**
        """
    )
