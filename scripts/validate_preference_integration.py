"""Validate stored profiles and batch attribute loading."""

import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import event

from scripts.evaluate_personalized_ranking import (
    ASSET_ID,
    MODEL_VERSION,
    build_profiles,
    build_request,
    validate_response,
)
from visual_asset_intelligence.core.config import get_settings
from visual_asset_intelligence.core.exceptions import (
    ProfileNotFoundError,
)
from visual_asset_intelligence.database.repositories.aesthetic_repository import (
    AestheticRepository,
)
from visual_asset_intelligence.database.repositories.preference_repository import (
    PreferenceRepository,
)
from visual_asset_intelligence.database.session import (
    create_session,
    get_engine,
)
from visual_asset_intelligence.database.vector_store_manager import (
    VectorStoreManager,
)
from visual_asset_intelligence.recommendation.engine import (
    RecommendationEngine,
)
from visual_asset_intelligence.retrieval.hybrid_search import (
    HybridSearchEngine,
)
from visual_asset_intelligence.schemas.recommendation import (
    RecommendationRequest,
)

OUTPUT_PATH = Path("outputs/preference_integration_validation.json")


def count_batch_queries(asset_ids, include_attributes):
    """Measure SELECT statements used by batch loading."""

    engine = get_engine()
    statements = []

    def listener(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    event.listen(
        engine,
        "before_cursor_execute",
        listener,
    )

    try:
        with create_session() as session:
            repository = AestheticRepository(session)

            records = repository.get_latest_batch(
                asset_ids,
                "scene-aware-vit",
                MODEL_VERSION,
                include_attributes=include_attributes,
            )

        attribute_count = 0

        if include_attributes:
            # Access after session closure to verify eager loading.
            attribute_count = sum(len(record.attributes) for record in records.values())

        return {
            "query_count": len(statements),
            "prediction_count": len(records),
            "attribute_count": attribute_count,
        }

    finally:
        event.remove(
            engine,
            "before_cursor_execute",
            listener,
        )


def compare_responses(inline, stored):
    """Compare ranking results independently of latency."""

    assert inline.count == stored.count

    for left, right in zip(
        inline.results,
        stored.results,
        strict=True,
    ):
        assert left.model_dump() == right.model_dump()

    assert inline.requested_weights == stored.requested_weights

    assert inline.candidate_count == stored.candidate_count

    assert inline.preference_profile_name == stored.preference_profile_name

    assert stored.preference_profile_id is not None


def build_stored_request(profile_id):
    """Build a request referencing a persisted profile."""

    values = build_request(None).model_dump(
        exclude={
            "weights",
            "preference_profile",
            "preference_profile_id",
        }
    )

    values["preference_profile_id"] = profile_id

    return RecommendationRequest.model_validate(values)


def main():
    """Run integration checks with temporary profile cleanup."""

    assert get_settings().db_name == ("visual_asset_intelligence")

    manager = VectorStoreManager()
    profile_id = None

    try:
        hybrid_engine = HybridSearchEngine(manager)
        engine = RecommendationEngine(hybrid_engine)

        profile = build_profiles()["color_focused"]

        assert profile is not None

        # Warm up the engine.
        engine.recommend(build_request(None))

        with create_session() as session:
            repository = PreferenceRepository(session)
            initial_count = repository.count()

        # Persist a temporary synthetic profile.
        with create_session() as session:
            repository = PreferenceRepository(session)
            stored_profile = repository.create(profile)
            profile_id = stored_profile.profile_id
            session.commit()

        print(f"Temporary profile created: {profile_id}")

        inline_response = engine.recommend(build_request(profile))

        stored_response = engine.recommend(build_stored_request(profile_id))

        validate_response(inline_response, profile)
        validate_response(stored_response, profile)

        compare_responses(
            inline_response,
            stored_response,
        )

        assert stored_response.preference_profile_id == profile_id

        print("PASS: Inline and stored profile equivalence")

        # Verify missing-profile handling.
        try:
            engine.recommend(build_stored_request(uuid4()))

        except ProfileNotFoundError:
            print("PASS: Missing profile handling")

        else:
            raise AssertionError("Missing profile did not raise ProfileNotFoundError.")

        # Retrieve the full candidate pool.
        retrieval_response = hybrid_engine.search(build_request(None).retrieval)

        asset_ids = [item.asset_id for item in retrieval_response.results]

        assert len(asset_ids) == 19
        assert ASSET_ID not in asset_ids

        legacy_loading = count_batch_queries(
            asset_ids,
            include_attributes=False,
        )

        personalized_loading = count_batch_queries(
            asset_ids,
            include_attributes=True,
        )

        assert legacy_loading["query_count"] == 1
        assert personalized_loading["query_count"] == 2

        assert legacy_loading["prediction_count"] == 19

        assert personalized_loading["prediction_count"] == 19

        assert personalized_loading["attribute_count"] == 209

        print("PASS: Legacy loading uses one SELECT")
        print("PASS: Personalized loading uses two SELECTs")
        print("PASS: All 209 attributes loaded")
        print("PASS: Attributes accessible after session closure")

        report = {
            "inline_stored_equivalence": True,
            "missing_profile_handling": True,
            "legacy_loading": legacy_loading,
            "personalized_loading": personalized_loading,
            "detached_attribute_access": True,
        }

    finally:
        try:
            if profile_id is not None:
                with create_session() as session:
                    repository = PreferenceRepository(session)

                    assert repository.delete(profile_id)

                    session.commit()

                with create_session() as session:
                    repository = PreferenceRepository(session)

                    assert repository.count() == initial_count

                    assert repository.get(profile_id) is None

                print("PASS: Temporary profile cleaned up")

        finally:
            manager.close()

    report["temporary_profile_cleanup"] = True

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nALL INTEGRATION CHECKS PASSED")
    print(f"Report saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
