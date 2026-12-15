"""Concurrent request tests for the recommendation API."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from unittest.mock import MagicMock, patch
from uuid import NAMESPACE_URL, uuid5

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")
pytest.importorskip("numpy")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import PointStruct  # noqa: E402

from visual_asset_intelligence.database.repositories.aesthetic_repository import (  # noqa: E402, E501
    AestheticRepository,
)
from visual_asset_intelligence.database.vector_store_manager import (  # noqa: E402, E501
    VectorStoreManager,
)
from visual_asset_intelligence.main import app  # noqa: E402

MANAGER_PATH = (
    "visual_asset_intelligence.database.vector_store_manager.VectorStoreManager"
)

ENDPOINT = "/recommendation/recommend"
CONFIG_ENDPOINT = "/recommendation/config"

ASSET_IDS = [
    "a" * 64,
    "b" * 64,
    "c" * 64,
    "d" * 64,
    "e" * 64,
    "f" * 64,
]

UNKNOWN_ASSET = "0" * 64

MODEL_NAME = "facebook/dinov2-small"


def create_test_vectors(client, manager):
    """Populate an isolated collection with synthetic vectors."""

    points = []

    for index, asset_id in enumerate(ASSET_IDS):
        vector = [0.0] * 384
        vector[index] = 1.0

        points.append(
            PointStruct(
                id=str(uuid5(NAMESPACE_URL, asset_id)),
                vector=vector,
                payload={
                    "asset_id": asset_id,
                    "filename": f"image_{index}.jpg",
                    "model_name": MODEL_NAME,
                    "file_path": (f"synthetic/image_{index}.jpg"),
                    "embedding_dim": 384,
                    "normalized": True,
                },
            )
        )

    client.upsert(
        collection_name=(manager.dinov2_store.collection_name),
        points=points,
        wait=True,
    )


@pytest.fixture
def concurrent_setup():
    """Run the real API with isolated retrieval resources."""

    vector_client = QdrantClient(":memory:")

    manager = VectorStoreManager(
        client=vector_client,
    )

    create_test_vectors(
        vector_client,
        manager,
    )

    def mock_session_factory():
        """Provide an independent mock session per request."""
        return MagicMock()

    try:
        with (
            patch(
                MANAGER_PATH,
                return_value=manager,
            ) as manager_factory,
            patch.object(
                AestheticRepository,
                "get_latest_batch",
                return_value={},
            ) as metadata_lookup,
            TestClient(app) as client,
            patch.object(
                app.state.recommendation_engine,
                "session_factory",
                new=mock_session_factory,
            ),
        ):
            yield {
                "client": client,
                "manager": manager,
                "engine": app.state.recommendation_engine,
                "manager_factory": manager_factory,
                "metadata_lookup": metadata_lookup,
            }

    finally:
        vector_client.close()


def make_payload(
    asset_id=ASSET_IDS[0],
    top_k=3,
):
    """Create an indexed-image recommendation request."""

    return {
        "retrieval": {
            "asset_id": asset_id,
            "top_k": 5,
            "candidate_k": 6,
            "visual_weight": 1.0,
            "semantic_weight": 0.0,
            "exclude_self": True,
        },
        "top_k": top_k,
        "weights": {
            "retrieval": 0.60,
            "aesthetic": 0.25,
            "context": 0.15,
        },
        "aesthetic_model_name": "scene-aware-vit",
        "aesthetic_model_version": "test-version",
        "missing_prediction_policy": "retrieval_only",
    }


def send_concurrent_requests(client, payloads):
    """Start a small batch of overlapping HTTP requests."""

    barrier = Barrier(len(payloads))

    def send(payload):
        barrier.wait(timeout=15)

        return client.post(
            ENDPOINT,
            json=payload,
        )

    with ThreadPoolExecutor(max_workers=len(payloads)) as executor:
        futures = [
            executor.submit(
                send,
                deepcopy(payload),
            )
            for payload in payloads
        ]

        return [future.result(timeout=30) for future in futures]


def ranking_signature(data):
    """Compare ranking results without variable latency fields."""

    return [
        (
            item["asset_id"],
            item["rank"],
            item["recommendation_score"],
        )
        for item in data["results"]
    ]


def test_sequential_reference_request(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    response = client.post(
        ENDPOINT,
        json=make_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 3
    assert data["candidate_count"] == 5

    assert data["candidates_without_predictions"] == 5


@pytest.mark.parametrize(
    "workers",
    [2, 4, 8],
)
def test_concurrent_identical_requests(
    concurrent_setup,
    workers,
):
    client = concurrent_setup["client"]

    payload = make_payload()

    baseline = client.post(
        ENDPOINT,
        json=payload,
    )

    assert baseline.status_code == 200

    expected = ranking_signature(baseline.json())

    responses = send_concurrent_requests(
        client,
        [payload] * workers,
    )

    assert len(responses) == workers

    for response in responses:
        assert response.status_code == 200

        assert ranking_signature(response.json()) == expected


def test_concurrent_distinct_query_assets(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    payloads = [make_payload(asset_id=asset_id) for asset_id in ASSET_IDS[:4]]

    responses = send_concurrent_requests(
        client,
        payloads,
    )

    for payload, response in zip(
        payloads,
        responses,
        strict=True,
    ):
        assert response.status_code == 200

        data = response.json()

        query_id = payload["retrieval"]["asset_id"]

        assert data["query_asset_id"] == query_id

        assert all(item["asset_id"] != query_id for item in data["results"])


def test_concurrent_different_top_k(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    limits = [1, 2, 3, 5]

    payloads = [make_payload(top_k=limit) for limit in limits]

    responses = send_concurrent_requests(
        client,
        payloads,
    )

    for limit, response in zip(
        limits,
        responses,
        strict=True,
    ):
        assert response.status_code == 200

        data = response.json()

        assert data["count"] == limit

        assert len(data["results"]) == limit


def test_concurrent_different_missing_policies(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    policies = [
        "retrieval_only",
        "redistribute",
        "exclude",
    ]

    payloads = []

    for policy in policies:
        payload = make_payload()

        payload["missing_prediction_policy"] = policy

        payloads.append(payload)

    responses = send_concurrent_requests(
        client,
        payloads,
    )

    for policy, response in zip(
        policies,
        responses,
        strict=True,
    ):
        assert response.status_code == 200

        data = response.json()

        assert data["missing_prediction_policy"] == policy

        if policy == "exclude":
            assert data["count"] == 0
            assert data["excluded_candidates"] == 5

        else:
            assert data["count"] == 3

            for item in data["results"]:
                assert item["effective_weights"]["retrieval"] == pytest.approx(1.0)


def test_invalid_request_does_not_affect_others(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    invalid = make_payload()
    invalid["top_k"] = 0

    payloads = [
        make_payload(),
        invalid,
        make_payload(top_k=2),
        make_payload(),
    ]

    responses = send_concurrent_requests(
        client,
        payloads,
    )

    assert [response.status_code for response in responses] == [200, 422, 200, 200]

    assert responses[2].json()["count"] == 2


def test_unknown_asset_does_not_affect_others(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    payloads = [
        make_payload(),
        make_payload(asset_id=UNKNOWN_ASSET),
        make_payload(),
        make_payload(top_k=1),
    ]

    responses = send_concurrent_requests(
        client,
        payloads,
    )

    assert [response.status_code for response in responses] == [200, 404, 200, 200]

    assert responses[3].json()["count"] == 1


def test_shared_engine_during_concurrent_requests(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    responses = send_concurrent_requests(
        client,
        [make_payload()] * 8,
    )

    assert all(response.status_code == 200 for response in responses)

    assert app.state.recommendation_engine is concurrent_setup["engine"]

    assert app.state.vector_store_manager is concurrent_setup["manager"]

    concurrent_setup["manager_factory"].assert_called_once()


def test_repeated_concurrent_batches(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    baseline = client.post(
        ENDPOINT,
        json=make_payload(),
    )

    assert baseline.status_code == 200

    expected = ranking_signature(baseline.json())

    for _ in range(3):
        responses = send_concurrent_requests(
            client,
            [make_payload()] * 4,
        )

        for response in responses:
            assert response.status_code == 200

            assert ranking_signature(response.json()) == expected


def test_concurrent_requests_do_not_modify_vectors(
    concurrent_setup,
):
    client = concurrent_setup["client"]
    manager = concurrent_setup["manager"]

    with manager.lock:
        before = manager.dinov2_store.count()

    responses = send_concurrent_requests(
        client,
        [make_payload()] * 4,
    )

    assert all(response.status_code == 200 for response in responses)

    with manager.lock:
        after = manager.dinov2_store.count()

    assert before == after == len(ASSET_IDS)


def test_configuration_and_recommendation_concurrently(
    concurrent_setup,
):
    client = concurrent_setup["client"]

    barrier = Barrier(4)

    def recommend():
        barrier.wait(timeout=15)

        return client.post(
            ENDPOINT,
            json=make_payload(),
        )

    def configuration():
        barrier.wait(timeout=15)

        return client.get(CONFIG_ENDPOINT)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(recommend),
            executor.submit(configuration),
            executor.submit(recommend),
            executor.submit(configuration),
        ]

        responses = [future.result(timeout=30) for future in futures]

    assert all(response.status_code == 200 for response in responses)

    assert responses[0].json()["count"] == 3
    assert responses[2].json()["count"] == 3

    assert responses[1].json()["default_top_k"] == 5

    assert responses[1].json() == responses[3].json()
