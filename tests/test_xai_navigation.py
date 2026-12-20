"""Model-free cross-page selection and explicit execution regression tests."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from test_xai_attribution import make_response

from visual_asset_intelligence.schemas.xai import XaiConfig

# Dashboard dependencies are optional in the core CI environment.
try:
    from frontend.api_client import ApiError
    from frontend.xai_navigation import (
        ASSET,
        BACKEND,
        FOCUS,
        LAST_RESPONSE,
        PENDING,
        RANKING,
        SOURCE,
        VERSION,
        VISUAL,
        aesthetic_visual_handoff,
        evidence_prefix,
        initialize_navigation,
        ranking_handoff,
        recommendation_visual_handoff,
        visual_handoff,
    )
except ModuleNotFoundError as exc:
    if exc.name != "requests":
        raise
    raise unittest.SkipTest("Dashboard HTTP dependencies are not installed.") from exc

URL = "http://127.0.0.1:8000"
OTHER = "http://127.0.0.1:8001"
PIN = "sha256-" + "f" * 64
PAGES = Path(__file__).resolve().parents[1] / "frontend" / "pages"


def saved_response():
    data = make_response(personalized=False).model_dump(mode="json")
    data["aesthetic_model_version"] = PIN
    for row in data["results"]:
        if row["aesthetic_prediction_available"]:
            row["aesthetic_model_version"] = PIN
    return {"data": data, "backend": URL}


def configured():
    return XaiConfig(
        operations=["attribution", "shap", "what_if", "counterfactual"],
        visual_lime_available=True,
        visual_lime={"enabled": True, "available": True, "status": "configured"},
    ).model_dump(mode="json")


class NavigationTests(unittest.TestCase):
    def test_exact_recorded_rank_is_selected_and_consumed_once(self):
        saved = saved_response()
        selection = ranking_handoff(saved, URL, 2)
        state = {
            "dashboard_recommendations": saved,
            PENDING: selection,
            "xai_results": {"attribution": {"old": True}, "visual": {"old": True}},
        }
        self.assertEqual(initialize_navigation(state, URL), RANKING)
        self.assertNotIn(PENDING, state)
        self.assertEqual(state[SOURCE], LAST_RESPONSE)
        prefix = evidence_prefix(URL, saved["data"])
        self.assertEqual(state[f"{prefix}_target_rank"], 2)
        self.assertEqual(state[f"{prefix}_operation"], "attribution")
        self.assertEqual(state[FOCUS], {"prefix": prefix, "rank": 2})
        self.assertNotIn("attribution", state["xai_results"])
        self.assertIn("visual", state["xai_results"])
        self.assertIsNone(initialize_navigation(state, URL))

    def test_changed_evidence_is_not_silently_substituted(self):
        saved = saved_response()
        selection = ranking_handoff(saved, URL, 2)
        saved["data"]["query"] = "different query"
        state = {"dashboard_recommendations": saved, PENDING: selection}
        with self.assertRaisesRegex(ValueError, "changed"):
            initialize_navigation(state, URL)
        self.assertNotIn(PENDING, state)
        self.assertNotIn(SOURCE, state)
        self.assertIsNone(initialize_navigation(state, URL))

    def test_wrong_backend_clears_previous_context_and_rejects_pending(self):
        saved = saved_response()
        state = {
            BACKEND: URL,
            "xai_workspace": VISUAL,
            ASSET: "a" * 64,
            VERSION: PIN,
            SOURCE: LAST_RESPONSE,
            FOCUS: {"prefix": "old", "rank": 1},
            "xai_results": {"visual": {"old": True}},
            PENDING: ranking_handoff(saved, URL, 1),
            "dashboard_recommendations": saved,
        }
        with self.assertRaisesRegex(ValueError, "different backend"):
            initialize_navigation(state, OTHER)
        for key in (PENDING, ASSET, VERSION, SOURCE, FOCUS, "xai_results"):
            self.assertNotIn(key, state)
        self.assertEqual(state[BACKEND], OTHER)

    def test_missing_and_invalid_rank_evidence(self):
        saved = saved_response()
        for rank in (0, 3, True, "1"):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                ranking_handoff(saved, URL, rank)
        with self.assertRaises(ValueError):
            ranking_handoff(saved, OTHER, 1)

    def test_pinned_visual_selection_never_falls_back_to_latest_version(self):
        row = saved_response()["data"]["results"][0]
        selection = recommendation_visual_handoff(row, URL)
        state = {PENDING: selection, "xai_results": {"visual": {"old": True}}}
        self.assertEqual(initialize_navigation(state, URL), VISUAL)
        self.assertEqual(state[ASSET], row["asset_id"])
        self.assertEqual(state[VERSION], PIN)
        self.assertNotIn(PENDING, state)
        self.assertNotIn("visual", state["xai_results"])
        for bad in (None, "", "unversioned"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                visual_handoff(row["asset_id"], bad, URL)
        with self.assertRaises(ValueError):
            recommendation_visual_handoff(
                dict(row, aesthetic_prediction_available=False), URL
            )

    def test_stored_aesthetic_result_requires_matching_asset_and_backend(self):
        asset_id = "a" * 64
        saved = {
            "identity": ("stored", asset_id, URL),
            "prediction": {"asset_id": asset_id, "model_version": PIN},
        }
        self.assertEqual(
            aesthetic_visual_handoff(saved, URL, asset_id),
            visual_handoff(asset_id, PIN, URL),
        )
        with self.assertRaises(ValueError):
            aesthetic_visual_handoff(saved, OTHER, asset_id)
        saved["prediction"]["asset_id"] = "b" * 64
        with self.assertRaises(ValueError):
            aesthetic_visual_handoff(saved, URL, asset_id)
        saved["prediction"]["asset_id"] = asset_id
        saved["identity"] = ("upload", asset_id, URL)
        with self.assertRaises(ValueError):
            aesthetic_visual_handoff(saved, URL, asset_id)

    def test_unexpected_fields_in_visual_selection_are_rejected(self):
        selection = visual_handoff("a" * 64, PIN, URL)
        selection["path"] = "untrusted.jpg"
        state = {PENDING: selection}
        with self.assertRaises(ValueError):
            initialize_navigation(state, URL)
        self.assertNotIn(ASSET, state)
        self.assertNotIn(PENDING, state)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit not installed")
class HandoffUITests(unittest.TestCase):
    def test_destination_rank_prefilled_without_automatic_inference(self):
        from streamlit.testing.v1 import AppTest
        from test_xai_dashboard import FakeClient

        saved = saved_response()
        client = FakeClient()
        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch("frontend.api_client.ApiClient.get", return_value=configured()),
            patch(
                "frontend.api_client.ApiClient.post", side_effect=client.post
            ) as post,
        ):
            app = AppTest.from_file(
                str(PAGES / "7_Explainable_AI.py"), default_timeout=30
            )
            app.session_state["dashboard_recommendations"] = saved
            app.session_state[PENDING] = ranking_handoff(saved, URL, 2)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="xai_workspace").value, RANKING)
            self.assertEqual(app.radio(key=SOURCE).value, LAST_RESPONSE)
            target = next(s for s in app.selectbox if s.label == "Target asset")
            self.assertEqual(target.value, 2)
            post.assert_not_called()
            self.assertNotIn(PENDING, app.session_state)
            app.button(key="xai_run_attribution").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(post.call_count, 1)
            self.assertEqual(post.call_args.args[1]["compare_ranks"], [2, 1])

    def test_destination_visual_prefilled_without_automatic_inference(self):
        from streamlit.testing.v1 import AppTest

        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch("frontend.api_client.ApiClient.get", return_value=configured()),
            patch("frontend.api_client.ApiClient.post") as post,
        ):
            app = AppTest.from_file(
                str(PAGES / "7_Explainable_AI.py"), default_timeout=30
            )
            app.session_state[PENDING] = visual_handoff("a" * 64, PIN, URL)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="xai_workspace").value, VISUAL)
            self.assertEqual(app.text_input(key=ASSET).value, "a" * 64)
            self.assertEqual(app.text_input(key=VERSION).value, PIN)
            post.assert_not_called()
            self.assertNotIn(PENDING, app.session_state)

    def test_recommendation_buttons_transfer_current_row(self):
        from streamlit.testing.v1 import AppTest

        from visual_asset_intelligence.services.recommendation_config import (
            get_recommendation_configuration,
        )

        saved = saved_response()
        model = {
            "model_name": saved["data"]["aesthetic_model_name"],
            "model_version": PIN,
            "coverage_percent": 100.0,
            "predicted_assets": 2,
        }
        paths = {
            "/recommendation/config": (
                get_recommendation_configuration().model_dump(mode="json")
            ),
            "/recommendation/stats": {"available_aesthetic_models": [model]},
        }
        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch(
                "frontend.api_client.ApiClient.get",
                side_effect=lambda path, **kwargs: paths[path],
            ),
            patch(
                "frontend.api_client.ApiClient.post", return_value=saved["data"]
            ) as post,
            patch(
                "frontend.api_client.ApiClient.thumbnail",
                side_effect=ApiError("No thumbnail"),
            ),
            patch("frontend.ui.st.switch_page") as switch_page,
        ):
            app = AppTest.from_file(
                str(PAGES / "3_Recommendations.py"), default_timeout=30
            ).run()
            app.text_area(key="rec_query").set_value("mountains").run()
            next(b for b in app.button if b.label == "Generate recommendations").click()
            app.run()
            self.assertFalse(app.exception)
            selected = saved["data"]["results"][1]
            asset_id = selected["asset_id"]
            app.button(key=f"rec_xai_rank_{asset_id}").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state[PENDING], ranking_handoff(saved, URL, 2))
            switch_page.assert_called_with("pages/7_Explainable_AI.py")
            app.button(key=f"rec_xai_visual_{asset_id}").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.session_state[PENDING], visual_handoff(asset_id, PIN, URL)
            )
            self.assertEqual(post.call_count, 1)

    def test_aesthetics_button_only_from_matching_stored_prediction(self):
        from streamlit.testing.v1 import AppTest

        asset = "a" * 64
        paths = {
            "/aesthetics/model-info": {
                "enabled": True,
                "checkpoints_available": True,
                "model_name": "test",
                "backbone": "test",
                "device": "cpu",
            },
            "/aesthetics/stats": {
                "total_assets": 1,
                "predicted_assets": 1,
                "coverage_percent": 100,
            },
            f"/aesthetics/results/{asset}": {
                "asset_id": asset,
                "overall_score": 0.6,
                "scene": {"label": "landscape", "confidence": 0.9},
                "inference_time_ms": 3.5,
                "attributes": [{"name": "ColorHarmony", "score": -0.3}],
                "model_name": "test",
                "model_version": PIN,
                "predicted_at": "2026-01-01",
            },
        }
        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch(
                "frontend.api_client.ApiClient.get",
                side_effect=lambda path, **kwargs: paths[path],
            ),
            patch(
                "frontend.api_client.ApiClient.thumbnail",
                side_effect=ApiError("No thumbnail"),
            ),
            patch("frontend.ui.st.switch_page") as switch_page,
            patch("frontend.api_client.ApiClient.post") as post,
        ):
            app = AppTest.from_file(
                str(PAGES / "2_Aesthetic_Intelligence.py"), default_timeout=30
            ).run()
            self.assertFalse(any(b.label == "Explain image (LIME)" for b in app.button))
            app.text_input(key="aesthetic_asset").set_value(asset).run()
            next(b for b in app.button if b.label == "Load prediction").click().run()
            self.assertFalse(app.exception)
            app.button(key="aesthetic_xai_visual").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.session_state[PENDING], visual_handoff(asset, PIN, URL)
            )
            switch_page.assert_called_with("pages/7_Explainable_AI.py")
            post.assert_not_called()
            app.radio(key="aesthetic_mode").set_value("Upload image").run()
            self.assertFalse(any(b.label == "Explain image (LIME)" for b in app.button))


if __name__ == "__main__":
    unittest.main()
