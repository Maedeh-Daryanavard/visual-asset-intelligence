"""Validate personalized recommendations through real HTTP."""

import json
import math
from pathlib import Path
from uuid import uuid4

import requests

BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = 120

MODEL_VERSION = (
    "sha256-2fd39c2e131d57cea0b2b6d54a98bcc83a1c008e07229cecb609cf5e7fe2c0fe"
)

OUTPUT_PATH = Path("outputs/personalized_api_validation.json")


def validate_ranking(result, *, personalized):
    """Validate ranking consistency and score decomposition."""

    assert result["personalization_active"] is personalized
    assert result["count"] == 5
    assert result["candidate_count"] == 20
    assert result["candidates_with_predictions"] == 20
    assert result["candidates_without_predictions"] == 0

    items = result["results"]

    assert len(items) == 5
    assert len({item["asset_id"] for item in items}) == 5

    scores = [item["recommendation_score"] for item in items]

    assert scores == sorted(scores, reverse=True)

    for rank, item in enumerate(items, start=1):
        assert item["rank"] == rank

        assert math.isclose(
            sum(item["effective_weights"].values()),
            1.0,
            abs_tol=1e-8,
        )

        assert math.isclose(
            sum(item["contributions"].values()),
            item["recommendation_score"],
            abs_tol=1e-8,
        )

        if personalized:
            match = item["preference_match"]

            assert match is not None
            assert match["coverage"] == 1.0
            assert match["score"] is not None
            assert not match["missing_attributes"]

            attribute_contribution = sum(
                attribute["ranking_contribution"] for attribute in match["matches"]
            )

            assert math.isclose(
                attribute_contribution,
                item["contributions"]["preference"],
                abs_tol=1e-8,
            )

        else:
            assert item["preference_match"] is None
            assert item["contributions"]["preference"] == 0.0


def main():
    """Execute the complete HTTP validation."""

    profile_id = None
    report = {}

    profile = {
        "name": f"Temporary API validation {uuid4()}",
        "preferences": [
            {
                "attribute_name": "ColorHarmony",
                "target": 1.0,
                "importance": 1.0,
            },
            {
                "attribute_name": "VividColor",
                "target": 1.0,
                "importance": 0.8,
            },
        ],
    }

    base_request = {
        "retrieval": {
            "query": "A beautiful mountain landscape",
            "top_k": 20,
            "candidate_k": 20,
        },
        "top_k": 5,
        "target_scene": "landscape",
        "aesthetic_model_version": MODEL_VERSION,
    }

    endpoint = f"{BASE_URL}/recommendation/recommend"

    with requests.Session() as session:
        try:
            # 1. Configuration endpoint

            response = session.get(
                f"{BASE_URL}/recommendation/config",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            config = response.json()

            assert config["personalization_supported"]
            assert config["inline_preferences_supported"]
            assert config["stored_profiles_supported"]
            assert config["attribute_explanations_supported"]

            assert len(config["supported_preference_attributes"]) == 11

            assert config["default_weights"]["preference"] == 0.0

            assert config["default_personalized_weights"]["preference"] == 0.2

            report["configuration"] = config

            print("PASS: Personalized configuration")

            # 2. Initial profile count

            response = session.get(
                f"{BASE_URL}/profiles",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            initial_count = response.json()["total"]

            # 3. Standard recommendation

            response = session.post(
                endpoint,
                json=base_request,
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            baseline = response.json()

            validate_ranking(
                baseline,
                personalized=False,
            )

            report["baseline"] = baseline

            print("PASS: Standard recommendation")

            # 4. Inline personalization

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile": profile,
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            inline = response.json()

            validate_ranking(
                inline,
                personalized=True,
            )

            assert inline["preference_profile_id"] is None
            assert inline["preference_profile_name"] == profile["name"]

            report["inline"] = inline

            print("PASS: Inline personalized recommendation")

            # 5. Persist profile

            response = session.post(
                f"{BASE_URL}/profiles",
                json=profile,
                timeout=TIMEOUT,
            )

            assert response.status_code == 201, response.text

            profile_id = response.json()["profile_id"]

            print("PASS: Persist preference profile")

            # 6. Stored personalization

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile_id": profile_id,
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            stored = response.json()

            validate_ranking(
                stored,
                personalized=True,
            )

            assert stored["preference_profile_id"] == profile_id

            report["stored"] = stored

            print("PASS: Stored personalized recommendation")

            # 7. Inline/stored equivalence

            assert inline["results"] == stored["results"]

            assert inline["requested_weights"] == stored["requested_weights"]

            print("PASS: Inline/stored ranking equivalence")

            # 8. Unknown stored profile

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile_id": str(uuid4()),
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 404, response.text

            print("PASS: Unknown profile returns HTTP 404")

            # 9. Conflicting profile sources

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile": profile,
                    "preference_profile_id": profile_id,
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Conflicting profile sources rejected")

            # 10. Preference weight without profile

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "weights": {
                        "retrieval": 0.45,
                        "aesthetic": 0.20,
                        "context": 0.15,
                        "preference": 0.20,
                    },
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Preference weight requires a profile")

            # 11. Invalid preference policy

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile": profile,
                    "preference_missing_policy": "invalid",
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Invalid preference policy rejected")

            # 12. Explicitly disabled personalization

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile": profile,
                    "weights": {
                        "retrieval": 0.60,
                        "aesthetic": 0.25,
                        "context": 0.15,
                        "preference": 0.0,
                    },
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            disabled = response.json()

            validate_ranking(
                disabled,
                personalized=False,
            )

            assert disabled["results"] == baseline["results"]

            print("PASS: Disabled personalization preserves ranking")

            # 13. Delete temporary profile

            response = session.delete(
                f"{BASE_URL}/profiles/{profile_id}",
                timeout=TIMEOUT,
            )

            assert response.status_code == 204, response.text

            deleted_id = profile_id
            profile_id = None

            response = session.post(
                endpoint,
                json={
                    **base_request,
                    "preference_profile_id": deleted_id,
                },
                timeout=TIMEOUT,
            )

            assert response.status_code == 404, response.text

            print("PASS: Deleted profile cannot be used")

            # 14. Verify database cleanup

            response = session.get(
                f"{BASE_URL}/profiles",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text
            assert response.json()["total"] == initial_count

            print("PASS: Original profile count restored")

            baseline_ids = {item["asset_id"] for item in baseline["results"]}

            personalized_ids = {item["asset_id"] for item in inline["results"]}

            report["top_k_overlap"] = len(baseline_ids & personalized_ids) / 5

            report["status"] = "passed"

            OUTPUT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            OUTPUT_PATH.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

            print(f"Top-5 overlap: {report['top_k_overlap']:.1%}")

            print(f"Report saved: {OUTPUT_PATH}")

            print("\nALL PERSONALIZED API CHECKS PASSED")

        finally:
            if profile_id is not None:
                response = session.delete(
                    f"{BASE_URL}/profiles/{profile_id}",
                    timeout=TIMEOUT,
                )

                if response.status_code in {204, 404}:
                    print("Temporary profile cleaned up")
                else:
                    print(
                        "WARNING: Manual cleanup required:",
                        profile_id,
                    )


if __name__ == "__main__":
    main()
