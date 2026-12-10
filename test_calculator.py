import json
import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from calculator import (
    calculate_footprint,
    calculate_target_reduction,
    normalize_assessment_record,
    normalize_to_weekly,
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
from image_classifier import IMAGENET_TO_CATEGORY_MAP, classify_plastic_image_detailed
from product_data import BENCHMARKS, PRESETS, PRODUCT_DATABASE
from recommendations import (
    generate_30_day_action_plan,
    generate_recommendations,
    get_diagnostic_summary,
    get_llm_enhanced_summary_detailed,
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


class TestPlasticCalculator(unittest.TestCase):
    def test_normalize_to_weekly(self):
        self.assertEqual(normalize_to_weekly(2.0, "daily"), 14.0)
        self.assertEqual(normalize_to_weekly(5.0, "weekly"), 5.0)
        self.assertAlmostEqual(normalize_to_weekly(4.3452, "monthly"), 1.0, places=2)
        self.assertEqual(normalize_to_weekly(-5.0, "daily"), 0.0)
        with self.assertRaises(ValueError):
            normalize_to_weekly(1.0, "yearly")

    def test_zero_footprint(self):
        items = [{"category": "Plastic Water Bottles", "quantity": 0, "frequency": "weekly", "weight_g": 12.0}]
        res = calculate_footprint(items)
        self.assertEqual(res["weekly_grams"], 0.0)
        self.assertEqual(res["annual_kg"], 0.0)
        self.assertEqual(res["recyclability_weighted_pct"], 100.0)
        self.assertEqual(res["highest_contributor"], "None (Zero Consumption)")

    def test_single_category_calculation(self):
        items = [{"category": "Plastic Water Bottles", "quantity": 1, "frequency": "daily", "weight_g": 12.0}]
        res = calculate_footprint(items)
        self.assertEqual(res["weekly_grams"], 84.0)
        self.assertAlmostEqual(res["annual_kg"], 4.38, places=1)
        self.assertGreater(res["estimated_co2e_annual_kg"], 0.0)
        self.assertIn("#1 PET", res["polymer_breakdown"])

    def test_duplicate_categories_accumulate_instead_of_overwriting(self):
        items = [
            {"category": "Plastic Water Bottles", "quantity": 2, "frequency": "weekly", "weight_g": 10.0},
            {"category": "Plastic Water Bottles", "quantity": 1, "frequency": "weekly", "weight_g": 20.0},
        ]
        res = calculate_footprint(items)
        self.assertEqual(res["weekly_grams"], 40.0)
        self.assertEqual(res["category_breakdown"]["Plastic Water Bottles"]["weekly_items"], 3.0)

    def test_sanitizes_malformed_inputs(self):
        items = [
            {"category": "Plastic Water Bottles", "quantity": None, "frequency": "weekly", "weight_g": float("nan")},
            {"category": "Plastic Shopping Bags", "quantity": "bad", "frequency": "weekly", "weight_g": -10},
        ]
        res = calculate_footprint(items)
        self.assertEqual(res["weekly_grams"], 0.0)

    def test_target_reduction_and_simulation(self):
        target = calculate_target_reduction(10.0, 20.0)
        self.assertEqual(target["target_annual_kg"], 8.0)
        self.assertEqual(target["difference_annual_kg"], 2.0)

        items = [
            {"category": "Plastic Water Bottles", "quantity": 7, "frequency": "weekly", "weight_g": 12.0},
            {"category": "Takeaway Food Containers", "quantity": 3, "frequency": "weekly", "weight_g": 25.0},
        ]
        res = calculate_footprint(items)
        recs = generate_recommendations(res)
        self.assertEqual(len(recs), 2)
        sim = simulate_recommendation_plan(res, recs)
        self.assertGreater(sim["saved_annual_kg"], 0.0)
        self.assertLess(sim["projected_annual_kg"], res["annual_kg"])


class TestDatabaseLayer(unittest.TestCase):
    def test_crud_and_exports(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            init_db(db_path)

            res = calculate_footprint(
                [{"category": "Plastic Water Bottles", "quantity": 4, "frequency": "weekly", "weight_g": 12.0}]
            )
            rec_id = save_assessment(res, 20.0, 2.0, db_path=db_path)
            self.assertGreater(rec_id, 0)

            latest = get_latest_assessment(db_path=db_path)
            self.assertIsNotNone(latest)
            self.assertEqual(latest["id"], rec_id)

            hydrated = normalize_assessment_record(latest)
            self.assertEqual(hydrated["annual_kg"], res["annual_kg"])
            self.assertIn("category_breakdown", hydrated)

            self.assertTrue(update_assessment_target(rec_id, 30.0, 1.75, db_path=db_path))
            updated = get_latest_assessment(db_path=db_path)
            self.assertEqual(updated["reduction_target_pct"], 30.0)
            self.assertEqual(updated["target_annual_kg"], 1.75)

            all_recs = get_all_assessments(db_path=db_path)
            csv_str = export_assessments_csv(all_recs)
            self.assertIn("Plastic Water Bottles", csv_str)
            parsed_json = json.loads(export_assessments_json(all_recs))
            self.assertEqual(len(parsed_json), 1)

            self.assertTrue(delete_assessment(rec_id, db_path=db_path))
            self.assertIsNone(get_latest_assessment(db_path=db_path))

            save_assessment(res, 20.0, 2.0, db_path=db_path)
            clear_history(db_path=db_path)
            self.assertEqual(get_all_assessments(db_path=db_path), [])


class TestRecommendationsAndVision(unittest.TestCase):
    def test_action_plan_and_offline_summary(self):
        res = calculate_footprint(
            [{"category": "Plastic Straws & Cutlery", "quantity": 5, "frequency": "weekly", "weight_g": 3.5}]
        )
        recs = generate_recommendations(res)
        plan = generate_30_day_action_plan(recs)
        self.assertTrue(any(plan.values()))

        diag = get_llm_enhanced_summary_detailed(res, recs)
        self.assertFalse(diag["used_llm"])
        self.assertIn("Diagnostic Overview", diag["summary"])
        self.assertEqual(diag["summary"], get_diagnostic_summary(res, recs))

    def test_imagenet_mapping_uses_spaces(self):
        for key in IMAGENET_TO_CATEGORY_MAP:
            self.assertNotIn("_", key)

    def test_offline_vision_classifier_on_sample_images(self):
        base_dir = os.path.dirname(__file__)
        supported_dir = os.path.join(base_dir, "supported_sample_images")
        expected_supported = {
            "plastic_water_bottle.jpg": "Plastic Water Bottles",
            "plastic_shopping_bag.jpg": "Plastic Shopping Bags",
            "snack_wrapper.jpg": "Snack Wrappers & Food Packaging",
            "disposable_cup_plate.jpg": "Disposable Cups & Plates",
            "takeaway_container.jpg": "Takeaway Food Containers",
            "plastic_straw_cutlery.jpg": "Plastic Straws & Cutlery",
            "personal_care_bottle.jpg": "Personal-Care Product Packaging",
            "other_plastic_packaging.jpg": "Other Plastic Packaging",
        }
        for filename, expected_cat in expected_supported.items():
            fpath = os.path.join(supported_dir, filename)
            self.assertTrue(os.path.exists(fpath), msg=f"Missing supported sample: {fpath}")
            with Image.open(fpath) as img:
                res = classify_plastic_image_detailed(img)
            self.assertEqual(res["category"], expected_cat, msg=f"Mismatch on {filename}: {res}")

        sample_dir = os.path.join(base_dir, "sample_images")
        shampoo_path = os.path.join(sample_dir, "shampoo_bottle.jpg")
        outdoor_path = os.path.join(sample_dir, "water_bottle.jpg")
        if os.path.exists(shampoo_path):
            with Image.open(shampoo_path) as img:
                res = classify_plastic_image_detailed(img)
            self.assertEqual(res["backend"], "local_vision")
            self.assertEqual(res["category"], "Personal-Care Product Packaging")
            self.assertGreater(res["confidence"], 50.0)
        if os.path.exists(outdoor_path):
            with Image.open(outdoor_path) as img:
                res = classify_plastic_image_detailed(img)
            self.assertEqual(res["backend"], "local_vision")
            self.assertIsNone(res["category"])

    def test_offline_vision_classifier_synthetic_metallic(self):
        img = Image.new("RGB", (160, 120), color=(160, 175, 190))
        res = classify_plastic_image_detailed(img)
        self.assertIn(res["backend"], ("local_vision", "mobilenet_v2"))


class TestVisualisationsAndDataIntegrity(unittest.TestCase):
    def test_presets_align_with_product_database(self):
        for preset_name, mapping in PRESETS.items():
            for cat in mapping:
                self.assertIn(cat, PRODUCT_DATABASE, msg=f"Invalid category {cat} in preset {preset_name}")

    def test_all_charts_render_in_light_and_dark_mode(self):
        res = calculate_footprint(
            [{"category": "Plastic Water Bottles", "quantity": 4, "frequency": "weekly", "weight_g": 12.0}]
        )
        recs = generate_recommendations(res)
        sim = simulate_recommendation_plan(res, recs)
        history = [
            {"id": 1, "display_date": "Oct 15, 2026 - 01:55 PM", "annual_kg": 10.0, "target_annual_kg": 8.0},
            {"id": 2, "display_date": "Oct 15, 2026 - 01:55 PM", "annual_kg": 9.0, "target_annual_kg": 7.2},
        ]

        for dark in (False, True):
            self.assertIsNotNone(create_category_pie_chart(res["category_breakdown"], is_dark=dark))
            self.assertIsNotNone(create_category_bar_chart(res["category_breakdown"], is_dark=dark))
            self.assertIsNotNone(create_polymer_breakdown_chart(res["polymer_breakdown"], is_dark=dark))
            self.assertIsNotNone(create_benchmark_comparison_chart(res["annual_kg"], BENCHMARKS, is_dark=dark))
            self.assertIsNotNone(create_reduction_target_chart(res["annual_kg"], 1.5, is_dark=dark))
            self.assertIsNotNone(create_savings_waterfall_chart(sim, is_dark=dark))
            hist_fig = create_history_trend_chart(history, is_dark=dark)
            self.assertEqual(len(hist_fig.data[0].x), 2)
            self.assertNotEqual(hist_fig.data[0].x[0], hist_fig.data[0].x[1])


class TestStreamlitAppIntegration(unittest.TestCase):
    def test_app_renders_presets_and_theme_toggle(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "apptest.db")
            with patch("database.DB_PATH", tmp_db):
                at = AppTest.from_file("app.py", default_timeout=15)
                at.run()
                self.assertFalse(at.exception, msg=f"AppTest raised exception: {at.exception}")

                # Toggle theme light -> dark -> light
                at.button(key="theme_toggle_btn").click().run()
                self.assertEqual(at.session_state["theme"], "dark")
                self.assertFalse(at.exception)

                at.button(key="theme_toggle_btn").click().run()
                self.assertEqual(at.session_state["theme"], "light")
                self.assertFalse(at.exception)

                # Verify preset callback updates form number_input values
                at.selectbox(key="preset_select").set_value("Typical College Student").run()
                self.assertEqual(at.session_state["q_Plastic Water Bottles"], 4.0)
                self.assertEqual(at.session_state["q_Takeaway Food Containers"], 3.0)
                self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
