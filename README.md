# EcoNav — AI-Based Plastic Footprint Calculator

**Tagline:** *Measure Your Plastic. Reduce Your Footprint.*

An offline-first Environmental Studies (EVS) & interactive analytics application built with Streamlit, Plotly, and SQLite. Works 100% locally offline and online with zero API keys required, complete Light & Dark mode support, polymer resin recyclability analysis, cradle-to-gate CO₂e estimation, habit simulation, and local image classification.

## Architecture

- **`app.py`**: Streamlit UI with Light/Dark mode toggle, KPI cards, interactive What-If habit simulator, local photo scanner, target planner, and SQLite history exports.
- **`product_data.py`**: 8 standard plastic categories with UNEP/EPA/CPCB/WRAP/DEFRA weight baselines, polymer resin codes (`#1 PET` through `#7 MLP`), indicative recyclability scores, CO₂e factors, regional benchmarks, and lifestyle presets.
- **`calculator.py`**: Weekly-normalized mass engine with duplicate-category aggregation, input sanitization, polymer & CO₂e calculations, target reduction math, and habit-plan simulation.
- **`database.py`**: SQLite persistence (`plastic_footprint.db`) with deterministic connection closing, single-record deletion, target updates, and CSV/JSON exports.
- **`image_classifier.py`**: 100% offline-capable classifier (cached local `MobileNetV2` if installed, plus built-in NumPy/Pillow local visual feature analyzer).
- **`supported_sample_images/`**: Curated studio sample photos (`.jpg`) covering all 8 supported plastic product categories for instant testing in the UI.
- **`recommendations.py`**: Mass-ranked reduction recommendations, 30-day phased action plan, and deterministic local diagnostic coaching.
- **`visualisations.py`**: Theme-aware Plotly charts (donut, horizontal bar, polymer resin profile, regional benchmarks, reduction target, what-if waterfall, and chronological trend).

## Setup & Execution

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```powershell
.venv\Scripts\python.exe -m pytest test_calculator.py -v
```
