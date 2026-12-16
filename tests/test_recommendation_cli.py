"""Unit tests for the recommendation command-line interface."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.recommend_images import build_request

pytest.importorskip("torch")
pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pydantic_settings")
pytest.importorskip("qdrant_client")

from visual_asset_intelligence.schemas.recommendation import (  # noqa: E402
    RecommendationResponse,
    RecommendationWeights,
)

CLI_PATH = Path(__file__).resolve().parents[1] / "scripts" / "recommend_images.py"

SPEC = importlib.util.spec_from_file_location(
    "recommend_images",
    CLI_PATH,
)

cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)

MODEL_VERSION = "test-model-v1"
ASSET_ID = "a" * 64


def parse_args(*arguments):
    """Parse arguments using the production CLI parser."""

    return cli.build_parser().parse_args(list(arguments))


@pytest.fixture
def sample_response():
    """Create a valid recommendation response."""

    return RecommendationResponse(
        query="Mountain landscape",
        target_scene="landscape",
        context_matching_mode="exact",
        requested_weights=RecommendationWeights(),
        aesthetic_model_name="scene-aware-vit",
        aesthetic_model_version=MODEL_VERSION,
        missing_prediction_policy="retrieval_only",
        candidate_count=1,
        candidates_with_predictions=1,
        candidates_without_predictions=0,
        excluded_candidates=0,
        count=1,
        results=[
            {
                "asset_id": ASSET_ID,
                "filename": "mountain.jpg",
                "rank": 1,
                "retrieval_rank": 2,
                "retrieval_fusion_score": 0.01,
                "aesthetic_prediction_available": True,
                "overall_aesthetic_score": 0.8,
                "scene_label": "landscape",
                "scene_confidence": 0.9,
                "aesthetic_model_name": "scene-aware-vit",
                "aesthetic_model_version": MODEL_VERSION,
                "components": {
                    "retrieval": 0.8,
                    "aesthetic": 0.8,
                    "context": 1.0,
                },
                "effective_weights": {
                    "retrieval": 0.6,
                    "aesthetic": 0.25,
                    "context": 0.15,
                },
                "contributions": {
                    "retrieval": 0.48,
                    "aesthetic": 0.20,
                    "context": 0.15,
                },
                "recommendation_score": 0.83,
                "explanation": ["The predicted scene matches the target scene."],
            }
        ],
        retrieval_latency_ms=12.0,
        metadata_latency_ms=2.0,
        reranking_latency_ms=0.5,
        total_latency_ms=14.5,
    )


@pytest.fixture
def mocked_runtime(monkeypatch, sample_response):
    """Replace runtime dependencies with controlled mocks."""

    manager = Mock()
    hybrid_engine = Mock()
    engine = Mock()

    engine.recommend.return_value = sample_response

    manager_factory = Mock(return_value=manager)
    hybrid_factory = Mock(return_value=hybrid_engine)
    engine_factory = Mock(return_value=engine)
    set_threads = Mock()

    monkeypatch.setattr(
        cli,
        "VectorStoreManager",
        manager_factory,
    )

    monkeypatch.setattr(
        cli,
        "HybridSearchEngine",
        hybrid_factory,
    )

    monkeypatch.setattr(
        cli,
        "RecommendationEngine",
        engine_factory,
    )

    monkeypatch.setattr(
        cli.torch,
        "set_num_threads",
        set_threads,
    )

    return SimpleNamespace(
        manager=manager,
        engine=engine,
        manager_factory=manager_factory,
        hybrid_factory=hybrid_factory,
        engine_factory=engine_factory,
        set_threads=set_threads,
    )


# ---------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------


def test_default_arguments():
    args = parse_args("--query", "mountain")

    assert args.top_k == 5
    assert args.candidate_k == 20
    assert args.threads == 4
    assert args.rrf_k == 60

    assert args.retrieval_weight is None
    assert args.aesthetic_weight is None
    assert args.context_weight is None
    assert args.preference_weight is None

    assert args.profile_id is None
    assert args.profile_json is None
    assert args.preference_missing_policy == "strict"

    assert args.context_mode == "exact"
    assert args.missing_policy == "retrieval_only"
    assert args.include_self is False
    assert args.json is False
    assert args.explain is False


def test_image_and_asset_id_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        parse_args(
            "--image",
            "sample.jpg",
            "--asset-id",
            ASSET_ID,
        )

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("--target-scene", "unknown"),
        ("--context-mode", "invalid"),
        ("--missing-policy", "invalid"),
        ("--orientation", "invalid"),
        ("--image-format", "TIFF"),
    ],
)
def test_invalid_argument_choices(argument, value):
    with pytest.raises(SystemExit) as error:
        parse_args(argument, value)

    assert error.value.code == 2


def test_help_output(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])

    assert error.value.code == 0

    output = capsys.readouterr().out

    assert "--query" in output
    assert "--candidate-k" in output
    assert "--target-scene" in output
    assert "--model-version" in output


# ---------------------------------------------------------
# Asset ID resolution
# ---------------------------------------------------------


def test_resolve_asset_id_from_image(tmp_path):
    image = tmp_path / "sample.jpg"

    content = b"synthetic-image-content"

    image.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert (
        cli.resolve_asset_id(
            image,
            None,
        )
        == expected
    )


def test_resolve_explicit_asset_id():
    assert (
        cli.resolve_asset_id(
            None,
            f" {ASSET_ID} ",
        )
        == ASSET_ID
    )


def test_resolve_missing_asset_id():
    assert (
        cli.resolve_asset_id(
            None,
            None,
        )
        is None
    )


def test_missing_image_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.resolve_asset_id(
            tmp_path / "missing.jpg",
            None,
        )


# ---------------------------------------------------------
# Model version resolution
# ---------------------------------------------------------


def test_explicit_model_version(monkeypatch):
    settings = Mock(side_effect=AssertionError("Settings should not be accessed."))

    monkeypatch.setattr(
        cli,
        "get_settings",
        settings,
    )

    result = cli.resolve_model_version(
        "scene-aware-vit",
        " test-v1 ",
    )

    assert result == "test-v1"

    settings.assert_not_called()


def test_explicit_version_for_custom_model():
    result = cli.resolve_model_version(
        "hybrid-ann-snn",
        "snn-v1",
    )

    assert result == "snn-v1"


def test_empty_explicit_model_version():
    with pytest.raises(ValueError):
        cli.resolve_model_version(
            "scene-aware-vit",
            "   ",
        )


def test_custom_model_requires_version():
    with pytest.raises(ValueError):
        cli.resolve_model_version(
            "hybrid-ann-snn",
            None,
        )


def test_automatic_checkpoint_version(
    monkeypatch,
    tmp_path,
):
    checkpoint = tmp_path / "model.pt"

    content = b"synthetic-checkpoint"

    checkpoint.write_bytes(content)

    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(iaqa_checkpoint=checkpoint),
    )

    expected = hashlib.sha256(content).hexdigest()

    result = cli.resolve_model_version(
        "scene-aware-vit",
        None,
    )

    assert result == f"sha256-{expected}"


def test_missing_checkpoint(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(iaqa_checkpoint=tmp_path / "missing.pt"),
    )

    with pytest.raises(FileNotFoundError):
        cli.resolve_model_version(
            "scene-aware-vit",
            None,
        )


# ---------------------------------------------------------
# Metadata filters
# ---------------------------------------------------------


def test_no_metadata_filters():
    args = parse_args("--query", "mountain")

    assert cli.build_metadata_filters(args) is None


def test_direct_metadata_filters():
    args = parse_args(
        "--min-width",
        "256",
        "--image-format",
        "JPEG",
        "--orientation",
        "square",
    )

    filters = cli.build_metadata_filters(args)

    assert filters.min_width == 256
    assert filters.image_format == "JPEG"
    assert filters.orientation == "square"


def test_json_metadata_filters():
    args = parse_args(
        "--filters",
        '{"min_width": 100, "orientation": "portrait"}',
    )

    filters = cli.build_metadata_filters(args)

    assert filters.min_width == 100
    assert filters.orientation == "portrait"


def test_direct_filters_override_json():
    args = parse_args(
        "--filters",
        '{"min_width": 100, "image_format": "PNG"}',
        "--min-width",
        "256",
        "--image-format",
        "JPEG",
    )

    filters = cli.build_metadata_filters(args)

    assert filters.min_width == 256
    assert filters.image_format == "JPEG"


@pytest.mark.parametrize(
    "value",
    [
        "invalid-json",
        "[]",
        "123",
        '{"unknown_field": 10}',
        '{"min_width": -1}',
        '{"min_width": 500, "max_width": 100}',
    ],
)
def test_invalid_metadata_filters(value):
    args = parse_args("--filters", value)

    with pytest.raises(ValueError):
        cli.build_metadata_filters(args)


# ---------------------------------------------------------
# Recommendation request construction
# ---------------------------------------------------------


def test_text_only_request():
    args = parse_args(
        "--query",
        "Mountain landscape",
        "--model-version",
        MODEL_VERSION,
    )

    request = cli.build_request(args)

    assert request.retrieval.query == "Mountain landscape"
    assert request.retrieval.asset_id is None

    assert request.top_k == 5
    assert request.retrieval.top_k == 20
    assert request.retrieval.candidate_k == 20

    assert request.aesthetic_model_version == MODEL_VERSION


def test_image_only_request():
    args = parse_args(
        "--asset-id",
        ASSET_ID,
        "--model-version",
        MODEL_VERSION,
    )

    request = cli.build_request(args)

    assert request.retrieval.asset_id == ASSET_ID
    assert request.retrieval.query is None
    assert request.retrieval.exclude_self is True


def test_hybrid_request():
    args = parse_args(
        "--asset-id",
        ASSET_ID,
        "--query",
        "Mountain landscape",
        "--target-scene",
        "landscape",
        "--model-version",
        MODEL_VERSION,
        "--top-k",
        "3",
        "--candidate-k",
        "15",
    )

    request = cli.build_request(args)

    assert request.retrieval.asset_id == ASSET_ID
    assert request.retrieval.query == "Mountain landscape"
    assert request.target_scene == "landscape"

    assert request.top_k == 3
    assert request.retrieval.top_k == 15
    assert request.retrieval.candidate_k == 15


def test_include_self_request():
    args = parse_args(
        "--asset-id",
        ASSET_ID,
        "--include-self",
        "--model-version",
        MODEL_VERSION,
    )

    request = cli.build_request(args)

    assert request.retrieval.exclude_self is False


def test_custom_recommendation_weights():
    args = parse_args(
        "--query",
        "mountain",
        "--target-scene",
        "landscape",
        "--retrieval-weight",
        "0.4",
        "--aesthetic-weight",
        "0.3",
        "--context-weight",
        "0.3",
        "--model-version",
        MODEL_VERSION,
    )

    request = cli.build_request(args)

    assert request.weights.retrieval == pytest.approx(0.4)
    assert request.weights.aesthetic == pytest.approx(0.3)
    assert request.weights.context == pytest.approx(0.3)


def test_context_mode_and_missing_policy():
    args = parse_args(
        "--query",
        "mountain",
        "--target-scene",
        "landscape",
        "--context-mode",
        "confidence_weighted",
        "--missing-policy",
        "exclude",
        "--model-version",
        MODEL_VERSION,
    )

    request = cli.build_request(args)

    assert request.context_matching_mode == "confidence_weighted"
    assert request.missing_prediction_policy == "exclude"


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--query", "   "],
        ["--query", "mountain", "--threads", "0"],
        ["--query", "mountain", "--top-k", "0"],
        [
            "--query",
            "mountain",
            "--top-k",
            "10",
            "--candidate-k",
            "5",
        ],
        ["--asset-id", "invalid"],
        [
            "--query",
            "mountain",
            "--retrieval-weight",
            "0",
            "--aesthetic-weight",
            "0",
            "--context-weight",
            "0",
        ],
        [
            "--query",
            "mountain",
            "--retrieval-weight",
            "0",
            "--aesthetic-weight",
            "0",
            "--context-weight",
            "1",
        ],
    ],
)
def test_invalid_recommendation_requests(arguments):
    args = parse_args(
        *arguments,
        "--model-version",
        MODEL_VERSION,
    )

    with pytest.raises(ValueError):
        cli.build_request(args)


# ---------------------------------------------------------
# Console and JSON output
# ---------------------------------------------------------


def test_format_optional_score():
    assert cli.format_optional_score(None) == "N/A"
    assert cli.format_optional_score(0.0) == "0.0000"
    assert cli.format_optional_score(0.83214) == "0.8321"


def test_console_response(
    sample_response,
    capsys,
):
    cli.print_console_response(sample_response)

    output = capsys.readouterr().out

    assert "mountain.jpg" in output
    assert "landscape" in output
    assert "0.8300" in output
    assert "Candidates: 1" in output
    assert "Returned: 1" in output
    assert "PERFORMANCE" in output


def test_console_explanations(
    sample_response,
    capsys,
):
    cli.print_console_response(
        sample_response,
        explain=True,
    )

    output = capsys.readouterr().out

    assert "Original retrieval rank: 2" in output
    assert "Rank change: +1" in output
    assert "Effective weights:" in output
    assert "Contributions:" in output
    assert "The predicted scene matches" in output


def test_empty_console_response(
    sample_response,
    capsys,
):
    response = sample_response.model_copy(
        update={
            "candidate_count": 0,
            "candidates_with_predictions": 0,
            "count": 0,
            "results": [],
        }
    )

    cli.print_console_response(response)

    output = capsys.readouterr().out

    assert "No eligible recommendations found." in output
    assert "Returned: 0" in output


def test_save_json_response(
    sample_response,
    tmp_path,
):
    output_path = tmp_path / "nested" / "recommendations.json"

    cli.save_json_response(
        sample_response,
        output_path,
    )

    assert output_path.is_file()

    data = json.loads(output_path.read_text(encoding="utf-8"))

    restored = RecommendationResponse.model_validate(data)

    assert restored == sample_response


# ---------------------------------------------------------
# Main CLI execution
# ---------------------------------------------------------


def test_main_success(
    mocked_runtime,
    capsys,
):
    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
        ]
    )

    assert status == 0

    mocked_runtime.set_threads.assert_called_once_with(4)

    mocked_runtime.engine.recommend.assert_called_once()

    request = mocked_runtime.engine.recommend.call_args.args[0]

    assert request.retrieval.query == "mountain"

    mocked_runtime.manager.close.assert_called_once()

    output = capsys.readouterr().out

    assert "mountain.jpg" in output


def test_main_json_output(
    mocked_runtime,
    sample_response,
    capsys,
):
    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
            "--json",
        ]
    )

    assert status == 0

    captured = capsys.readouterr()

    data = json.loads(captured.out)

    assert data == sample_response.model_dump(mode="json")

    mocked_runtime.manager.close.assert_called_once()


def test_main_json_file_output(
    mocked_runtime,
    tmp_path,
    capsys,
):
    output_path = tmp_path / "result.json"

    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
            "--json",
            "--output",
            str(output_path),
        ]
    )

    assert status == 0

    captured = capsys.readouterr()

    console_data = json.loads(captured.out)

    file_data = json.loads(output_path.read_text(encoding="utf-8"))

    assert console_data == file_data

    assert "Report saved:" in captured.err

    mocked_runtime.manager.close.assert_called_once()


def test_main_invalid_request_does_not_open_store(
    mocked_runtime,
):
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--model-version",
                MODEL_VERSION,
            ]
        )

    assert error.value.code == 2

    mocked_runtime.manager_factory.assert_not_called()


def test_main_unknown_asset(
    mocked_runtime,
    capsys,
):
    mocked_runtime.engine.recommend.side_effect = KeyError("Unknown asset")

    status = cli.main(
        [
            "--asset-id",
            ASSET_ID,
            "--model-version",
            MODEL_VERSION,
        ]
    )

    assert status == 1

    assert "not indexed" in capsys.readouterr().err

    mocked_runtime.manager.close.assert_called_once()


def test_main_runtime_error_closes_store(
    mocked_runtime,
    capsys,
):
    mocked_runtime.engine.recommend.side_effect = RuntimeError(
        "Simulated runtime failure"
    )

    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
        ]
    )

    assert status == 1

    assert "Simulated runtime failure" in capsys.readouterr().err

    mocked_runtime.manager.close.assert_called_once()


def test_main_store_initialization_failure(
    mocked_runtime,
    capsys,
):
    mocked_runtime.manager_factory.side_effect = RuntimeError(
        "Vector store unavailable"
    )

    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
        ]
    )

    assert status == 1

    assert "Vector store unavailable" in capsys.readouterr().err

    mocked_runtime.engine.recommend.assert_not_called()


def test_main_output_failure_closes_store(
    mocked_runtime,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        cli,
        "save_json_response",
        Mock(side_effect=OSError("Cannot write output file")),
    )

    status = cli.main(
        [
            "--query",
            "mountain",
            "--model-version",
            MODEL_VERSION,
            "--output",
            "unused.json",
        ]
    )

    assert status == 1

    assert "Cannot write output file" in capsys.readouterr().err

    mocked_runtime.manager.close.assert_called_once()


def test_standard_request_default_weights():
    args = parse_args(
        "--query",
        "mountain",
        "--target-scene",
        "landscape",
        "--model-version",
        "test-version",
    )

    request = build_request(args)

    assert request.weights.retrieval == pytest.approx(0.60)
    assert request.weights.aesthetic == pytest.approx(0.25)
    assert request.weights.context == pytest.approx(0.15)
    assert request.weights.preference == pytest.approx(0.0)


def test_personalized_request_default_weights():
    args = parse_args(
        "--query",
        "mountain",
        "--target-scene",
        "landscape",
        "--model-version",
        "test-version",
        "--profile-id",
        "00000000-0000-0000-0000-000000000001",
    )

    request = build_request(args)

    assert request.weights.retrieval == pytest.approx(0.45)
    assert request.weights.aesthetic == pytest.approx(0.20)
    assert request.weights.context == pytest.approx(0.15)
    assert request.weights.preference == pytest.approx(0.20)


def test_personalized_request_partial_weight_override():
    args = parse_args(
        "--query",
        "mountain",
        "--target-scene",
        "landscape",
        "--model-version",
        "test-version",
        "--profile-id",
        "00000000-0000-0000-0000-000000000001",
        "--preference-weight",
        "0.40",
    )

    request = build_request(args)

    assert request.weights.retrieval == pytest.approx(0.45)
    assert request.weights.aesthetic == pytest.approx(0.20)
    assert request.weights.context == pytest.approx(0.15)
    assert request.weights.preference == pytest.approx(0.40)


def test_profile_sources_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exc_info:
        parse_args(
            "--query",
            "mountain",
            "--profile-id",
            "00000000-0000-0000-0000-000000000001",
            "--profile-json",
            "profile.json",
        )

    assert exc_info.value.code == 2


def test_preference_weight_without_profile_is_rejected():
    args = parse_args(
        "--query",
        "mountain",
        "--model-version",
        "test-version",
        "--preference-weight",
        "0.20",
    )

    with pytest.raises(ValueError):
        build_request(args)
