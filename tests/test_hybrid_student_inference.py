"""CPU checks using a synthetic state dict, with no external model download."""

import hashlib

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("albumentations")
pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from scripts.check_hybrid_student import (  # noqa: E402
    notebook_reference,
    result_vector,
)
from visual_asset_intelligence.datasets.aadb import ATTRIBUTES  # noqa: E402
from visual_asset_intelligence.models.hybrid_student.architecture import (  # noqa: E402
    HybridStudent,
    two_if_head,
)
from visual_asset_intelligence.models.hybrid_student.config import (  # noqa: E402
    ARCHITECTURE,
    ATTRIBUTE_SCALES,
    EXPECTED_PARAMETERS,
)
from visual_asset_intelligence.models.hybrid_student.predictor import (  # noqa: E402
    HybridStudentPredictor,
    validate_state,
)


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(original)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("hybrid") / "student.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = HybridStudent().eval()
    model.score_mu.fill_(0.45)
    model.score_sd.fill_(0.2)
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "mode": "snn",
            "T": 4,
            "run_config": {"student_size": 280, "tta_views": 2},
            "teacher_config": {
                "img_size": 336,
                "num_scenes": 10,
                "attr_cols": list(ATTRIBUTES),
                "attribute_scales": dict(ATTRIBUTE_SCALES),
            },
            "attributes": list(ATTRIBUTES),
            "model": model.state_dict(),
        },
        path,
    )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return path, digest


@pytest.fixture(scope="module")
def predictor(checkpoint):
    path, digest = checkpoint
    return HybridStudentPredictor(path, expected_sha256=digest)


def test_two_if_head_against_numpy():
    current = np.array([[-0.25, 0.375, 1.25], [0.25, 0.0, 0.75]], dtype=np.float32)
    weights = np.array([[0.5, -0.5, 0.375], [-0.25, 0.75, 0.5]], dtype=np.float32)
    bias = np.array([0.125, -0.125], dtype=np.float32)
    layer = torch.nn.Linear(3, 2)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(weights))
        layer.bias.copy_(torch.from_numpy(bias))
        actual = two_if_head(torch.from_numpy(current), layer, 4)
    v1 = np.full(current.shape, 0.5, dtype=np.float32)
    v2 = np.full((2, 2), 0.5, dtype=np.float32)
    total = np.zeros_like(v2)
    for _ in range(4):
        v1 += current.clip(0, 1)
        spikes1 = (v1 >= 1).astype(np.float32)
        v1 -= spikes1
        v2 += spikes1 @ weights.T + bias
        spikes2 = (v2 >= 1).astype(np.float32)
        v2 -= spikes2
        total += spikes2
    np.testing.assert_array_equal(actual.numpy(), total / 4)


def test_predictor_matches_notebook_reference(predictor, checkpoint):
    image = Image.new("RGB", (95, 61), color=(100, 145, 180))
    image.paste((225, 100, 30), (0, 0, 20, 15))
    result = predictor.predict(image, 5)
    assert predictor.parameter_count == EXPECTED_PARAMETERS
    assert result["model_version"] == f"sha256-{checkpoint[1]}"
    assert result["time_steps"] == 4
    assert result["tta_views"] == 2
    assert tuple(result["attributes"]) == ATTRIBUTES
    reference = notebook_reference(predictor.model, predictor.config, image, 5)
    np.testing.assert_allclose(
        result_vector(result, ATTRIBUTES), reference, atol=1e-6, rtol=1e-6
    )
    predictor.predict(Image.new("L", (41, 58), 120), 3)
    repeat = predictor.predict(image, 5)
    np.testing.assert_allclose(
        result_vector(result, ATTRIBUTES),
        result_vector(repeat, ATTRIBUTES),
        atol=1e-6,
        rtol=1e-6,
    )


def test_reject_wrong_checksum(checkpoint):
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        HybridStudentPredictor(checkpoint[0], expected_sha256="0" * 64)


@pytest.mark.parametrize("scene", [-1, 10, True, 5.0])
def test_invalid_scene(predictor, scene):
    with pytest.raises(ValueError, match="scene index"):
        predictor.predict(Image.new("RGB", (4, 4)), scene)


def test_reject_invalid_state(predictor):
    model = predictor.model
    state = model.state_dict()
    for name, value in (
        ("score_sd", torch.tensor(0.0)),
        ("score_mu", torch.tensor(float("nan"))),
        ("is01", ~state["is01"]),
        ("fc1.weight", state["fc1.weight"].double()),
        ("adapter.weight", torch.zeros(1)),
    ):
        modified = dict(state)
        modified[name] = value
        with pytest.raises(ValueError):
            validate_state(model, modified)
