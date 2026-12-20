"""Model-free frontend contracts and Streamlit rerun regression probes."""

import base64
import copy
import importlib.util
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from test_xai_attribution import make_response

from visual_asset_intelligence.schemas.recommendation import RecommendationResponse
from visual_asset_intelligence.schemas.xai import XaiConfig
from visual_asset_intelligence.xai.counterfactual import (
    Goal,
    Scenario,
    find_counterfactual,
    simulate,
)
from visual_asset_intelligence.xai.ranking import audit_response
from visual_asset_intelligence.xai.shapley import explain_shap

# The core CI job does not install dashboard optional dependencies.
try:
    from frontend.api_client import ApiError
    from frontend.xai_client import (
        TARGETS,
        fingerprint,
        matching_result,
        ranking_request,
        recorded_evidence,
        request_identity,
        run_ranking,
        run_visual,
        session_evidence,
        uploaded_evidence,
        visual_request,
    )
except ModuleNotFoundError as exc:
    if exc.name != "requests":
        raise
    raise unittest.SkipTest("Dashboard HTTP dependencies are not installed.") from exc

# Exercise genuine ranking functions rather than hard-coding success numbers.
URL = "http://127.0.0.1:8000"
PAGE = Path(__file__).resolve().parents[1] / "frontend/pages/7_Explainable_AI.py"


def evidence():
    return recorded_evidence(make_response().model_dump(mode="json"))


def envelope(operation, payload):
    response = RecommendationResponse.model_validate(payload["recommendation"])
    if operation == "attribution":
        result = audit_response(response, compare_ranks=payload.get("compare_ranks"))
    elif operation == "shap":
        result = explain_shap(
            response,
            target_rank=payload["target_rank"],
            reference_ranks=payload["reference_ranks"],
        )
    elif operation == "what_if":
        result = simulate(response, Scenario.model_validate(payload["scenario"]))
    else:
        result = find_counterfactual(response, Goal.model_validate(payload["goal"]))
    return {
        "schema_version": 1,
        "operation": operation,
        "evidence_origin": "client_supplied_recommendation",
        "evidence_authenticated": False,
        "evidence_sha256": fingerprint(payload["recommendation"]),
        "result": result,
    }


def visual_response(payload):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), "navy").save(buffer, format="PNG")
    png = base64.b64encode(buffer.getvalue()).decode("ascii")
    target = {
        "metrics": {
            "original_prediction": 0.6,
            "all_off_prediction": 0.1,
            "surrogate_original": 0.5,
            "original_absolute_error": 0.1,
            "train": {"weighted_mae": 0.1, "weighted_r2": 0.7},
            "heldout": {"weighted_mae": 0.2, "weighted_r2": -0.5},
        },
        "parity": {"recorded": 0.6, "live": 0.6, "absolute_error": 0.0},
        "coefficients": [-0.1, 0.3] * 4,
        "intercept": 0.1,
        "overlay_png_base64": png,
    }
    return {
        "schema_version": 1,
        "status": "completed",
        "asset_id": payload["asset_id"],
        "filename": "image.jpg",
        "prediction_id": 1,
        "model_name": "test",
        "model_version": "sha256-" + "f" * 64,
        "scene_label": "landscape",
        "scene_index": 5,
        "request": payload,
        "source_width": 40,
        "source_height": 30,
        "preview_width": 4,
        "preview_height": 3,
        "actual_regions": 8,
        "fit_count": payload["samples"] - max(16, payload["samples"] // 4),
        "heldout_count": max(16, payload["samples"] // 4),
        "model_calls": payload["samples"],
        "elapsed_seconds": 1.0,
        "original_png_base64": png,
        "boundaries_png_base64": png,
        "targets": {name: copy.deepcopy(target) for name in TARGETS},
    }


class FakeClient:
    base_url = URL

    def __init__(self):
        self.calls = []
        self.mutate = None

    def post(self, path, payload, **kwargs):
        self.calls.append((path, kwargs))
        if path == "/xai/visual/lime":
            result = visual_response(payload)
        else:
            operation = path.rsplit("/", 1)[-1].replace("-", "_")
            result = envelope(operation, payload)
        if self.mutate:
            self.mutate(result)
        return result


class DashboardContractTests(unittest.TestCase):
    def test_bad_uploads_and_session_backend(self):
        for raw in (
            b"",
            b"[]",
            b'{"a":1,"a":2}',
            b'{"a":NaN}',
            b"x" * (2 * 1024 * 1024 + 1),
        ):
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                uploaded_evidence(raw)
        saved = {"data": evidence(), "backend": URL}
        self.assertIsNone(session_evidence(saved, "http://another.example"))
        self.assertEqual(session_evidence(saved, URL), evidence())

    def test_all_ranking_paths_with_real_numerical_evidence(self):
        client = FakeClient()
        for operation, arguments in (
            ("attribution", {"compare_ranks": [1, 2]}),
            ("shap", {"target_rank": 1, "reference_ranks": [2]}),
            ("what_if", {"scenario": {}}),
            (
                "counterfactual",
                {
                    "goal": {
                        "asset_rank": 2,
                        "desired_rank": 1,
                        "feature": "aesthetic",
                    }
                },
            ),
        ):
            with self.subTest(operation=operation):
                payload = ranking_request(operation, evidence(), arguments)
                result = run_ranking(client, operation, payload)
                self.assertEqual(result["evidence_sha256"], fingerprint(evidence()))
                self.assertFalse(result["evidence_authenticated"])
        self.assertEqual(client.calls[2][0], "/xai/ranking/what-if")

    def test_omitted_scene_is_not_null_override(self):
        payload = ranking_request("what_if", evidence(), {"scenario": {}})
        self.assertNotIn("target_scene", payload["scenario"])

    def test_mismatched_response_and_stale_identity(self):
        client = FakeClient()
        payload = ranking_request("attribution", evidence(), {})
        client.mutate = lambda data: data.update(evidence_sha256="b" * 64)
        with self.assertRaises(ApiError):
            run_ranking(client, "attribution", payload)
        key = request_identity(URL, "attribution", payload)
        state = {"attribution": {"identity": key, "data": {"example": True}}}
        self.assertTrue(matching_result(state, "attribution", key)["example"])
        self.assertIsNone(
            matching_result(
                state, "attribution", request_identity("other", "attribution", payload)
            )
        )
        changed = dict(payload, compare_ranks=[2, 1])
        self.assertIsNone(
            matching_result(
                state, "attribution", request_identity(URL, "attribution", changed)
            )
        )

    def test_visual_contract_and_negative_r2(self):
        client = FakeClient()
        payload = visual_request(asset_id="a" * 64)
        result = run_visual(client, payload)
        self.assertEqual(set(result["targets"]), set(TARGETS))
        heldout = result["targets"]["overall_score"]["metrics"]["heldout"]
        self.assertEqual(heldout["weighted_r2"], -0.5)
        self.assertEqual(client.calls, [("/xai/visual/lime", {"timeout": 300})])
        for mutate in (
            lambda data: data.update(asset_id="b" * 64),
            lambda data: data.update(model_calls=2),
            lambda data: data.update(original_png_base64="invalid"),
            lambda data: data["targets"].pop("Symmetry"),
        ):
            with self.subTest(mutate=mutate):
                client.mutate = mutate
                with self.assertRaises(ApiError):
                    run_visual(client, payload)

    def test_visual_request_bounds_and_no_client_scene(self):
        for args in (
            {"samples": 257},
            {"scene_label": "night"},
            {"model_version": "bad"},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                visual_request(asset_id="a" * 64, **args)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit not installed")
class DashboardRerunTests(unittest.TestCase):
    def test_recorded_session_ranking_is_explicit_and_controls_hide_results(self):
        from streamlit.testing.v1 import AppTest

        client = FakeClient()
        config = XaiConfig(
            operations=["attribution", "shap", "what_if", "counterfactual"]
        ).model_dump(mode="json")
        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch("frontend.api_client.ApiClient.get", return_value=config),
            patch("frontend.api_client.ApiClient.post", side_effect=client.post),
        ):
            app = AppTest.from_file(str(PAGE), default_timeout=15)
            app.session_state["dashboard_recommendations"] = {
                "data": evidence(),
                "backend": URL,
            }
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(client.calls, [])
            app.button(key="xai_run_attribution").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(client.calls), 1)
            self.assertTrue(any(m.label == "Final score" for m in app.metric))
            selector = next(s for s in app.selectbox if s.label == "Target asset")
            selector.set_value(2).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(client.calls), 1)
            self.assertFalse(any(m.label == "Final score" for m in app.metric))

    def test_visual_target_change_does_not_run_again_and_settings_hide_results(self):
        from streamlit.testing.v1 import AppTest

        client = FakeClient()
        config = XaiConfig(
            operations=["attribution", "shap", "what_if", "counterfactual"],
            visual_lime_available=True,
            visual_lime={"enabled": True, "available": True, "status": "configured"},
        ).model_dump(mode="json")
        with (
            patch.dict(os.environ, {"VAI_API_URL": URL}),
            patch("frontend.api_client.ApiClient.get", return_value=config),
            patch("frontend.api_client.ApiClient.post", side_effect=client.post),
        ):
            app = AppTest.from_file(str(PAGE), default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertEqual(client.calls, [])
            app.radio(key="xai_workspace").set_value("Visual LIME").run()
            app.text_input[0].set_value("a" * 64).run()
            self.assertEqual(client.calls, [])
            app.button(key="xai_run_visual").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(client.calls), 1)
            app.selectbox(key="xai_visual_target").set_value("Symmetry").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(client.calls), 1)
            slider = next(s for s in app.slider if s.label == "LIME samples")
            slider.set_value(64).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(client.calls), 1)
            self.assertFalse(
                any(box.label == "Prediction to explain" for box in app.selectbox)
            )


if __name__ == "__main__":
    unittest.main()
