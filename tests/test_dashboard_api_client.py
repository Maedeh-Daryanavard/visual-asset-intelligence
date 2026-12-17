"""HTTP client tests without a live backend."""

from unittest.mock import Mock, patch

import pytest

requests = pytest.importorskip("requests")

from frontend.api_client import ApiClient, ApiError, get_api_url  # noqa: E402


def test_get(monkeypatch):
    monkeypatch.setenv("VAI_API_URL", "http://localhost:8000/")
    response = Mock(status_code=200)
    response.json.return_value = {"total": 15}
    with patch("frontend.api_client.requests.request", return_value=response) as call:
        result = ApiClient().get("/assets", limit=3)
    assert result == {"total": 15}
    assert call.call_args.args == ("GET", "http://localhost:8000/assets")
    assert call.call_args.kwargs["params"] == {"limit": 3}


def test_upload():
    response = Mock(status_code=200)
    response.json.return_value = {"count": 0, "results": []}
    with patch("frontend.api_client.requests.request", return_value=response) as call:
        ApiClient("http://localhost:8000").upload(
            "/retrieval/search-by-image", "a.jpg", b"abc", "image/jpeg", {"top_k": 5}
        )
    assert call.call_args.kwargs["files"] == {"file": ("a.jpg", b"abc", "image/jpeg")}
    assert call.call_args.kwargs["data"] == {"top_k": 5}


def test_timeout():
    with (
        patch("frontend.api_client.requests.request", side_effect=requests.Timeout),
        pytest.raises(ApiError, match="timed out"),
    ):
        ApiClient("http://localhost:8000").get("/assets")


def test_no_content():
    response = Mock(status_code=204)
    with patch("frontend.api_client.requests.request", return_value=response):
        assert ApiClient("http://localhost:8000").delete("/profiles/uuid") is None


def test_validation_error():
    response = Mock(status_code=422)
    response.json.return_value = {
        "detail": [
            {"loc": ["query", "limit"], "msg": "Invalid limit", "input": "secret"}
        ]
    }
    with patch("frontend.api_client.requests.request", return_value=response):
        with pytest.raises(ApiError, match="query.limit: Invalid limit") as exc:
            ApiClient("http://localhost:8000").get("/assets")
    assert exc.value.status == 422
    assert "secret" not in str(exc.value)


def test_service_error():
    response = Mock(status_code=503)
    response.json.return_value = {"detail": "Connection details"}
    with patch("frontend.api_client.requests.request", return_value=response):
        with pytest.raises(ApiError, match="HTTP 503") as exc:
            ApiClient("http://localhost:8000").get("/assets")
    assert "Connection details" not in str(exc.value)


def test_thumbnail():
    response = Mock(status_code=200, headers={"Content-Type": "image/jpeg"})
    response.content = b"image"
    with patch("frontend.api_client.requests.request", return_value=response):
        assert ApiClient("http://localhost:8000").thumbnail("a" * 64) == b"image"


def test_invalid_thumbnail():
    response = Mock(status_code=200, headers={"Content-Type": "application/json"})
    with patch("frontend.api_client.requests.request", return_value=response):
        with pytest.raises(ApiError, match="image preview"):
            ApiClient("http://localhost:8000").thumbnail("a" * 64)


@pytest.mark.parametrize("url", ("file:///tmp/test", "http://[", "http://example:bad"))
def test_invalid_url(monkeypatch, url):
    monkeypatch.setenv("VAI_API_URL", url)
    with pytest.raises(ApiError):
        get_api_url()
