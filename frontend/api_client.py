"""Shared HTTP adapter for the Streamlit dashboard."""

import os
from urllib.parse import urlsplit

import requests

DEFAULT_API_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 180
READ_TIMEOUT = 8


class ApiError(RuntimeError):
    """A safe, user-facing API failure."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def get_api_url():
    value = os.getenv("VAI_API_URL", DEFAULT_API_URL).rstrip("/")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as exc:
        raise ApiError("VAI_API_URL must be a valid HTTP(S) backend URL.") from exc
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or (port is not None and port <= 0)
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ApiError("VAI_API_URL must be a valid HTTP(S) backend URL.")
    return value


def error_detail(response):
    """Render FastAPI validation messages without echoing raw input or tracebacks."""
    status = response.status_code
    if status >= 500:
        return f"Backend service unavailable (HTTP {status}). Try again later."
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str):
        return detail[:300]
    if isinstance(detail, list):
        messages = []
        for item in detail[:4]:
            if isinstance(item, dict):
                field = ".".join(str(part) for part in item.get("loc", []))
                message = str(item.get("msg", "Invalid value"))[:200]
                messages.append(f"{field}: {message}" if field else message)
        if messages:
            return "; ".join(messages)
    return f"Request failed (HTTP {status})."


class ApiClient:
    """Stateless API calls with explicit timeouts and consistent failures."""

    def __init__(self, base_url=None):
        self.base_url = (base_url or get_api_url()).rstrip("/")

    def request(self, method, path, *, timeout=READ_TIMEOUT, **kwargs):
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("API path must be relative to the configured backend")
        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                timeout=timeout,
                allow_redirects=False,
                **kwargs,
            )
        except requests.Timeout as exc:
            raise ApiError("The backend request timed out.") from exc
        except requests.RequestException as exc:
            raise ApiError(
                "Cannot connect to the backend. Is the API running?"
            ) from exc
        if not 200 <= response.status_code < 300:
            raise ApiError(error_detail(response), response.status_code)
        return response

    def json(self, method, path, *, timeout=READ_TIMEOUT, **kwargs):
        response = self.request(method, path, timeout=timeout, **kwargs)
        if response.status_code == 204:
            return None
        try:
            data = response.json()
        except ValueError as exc:
            raise ApiError("Backend returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise ApiError("Backend returned an unexpected response.")
        return data

    def get(self, path, **params):
        return self.json("GET", path, params=params)

    def post(self, path, payload, *, timeout=REQUEST_TIMEOUT):
        return self.json("POST", path, json=payload, timeout=timeout)

    def put(self, path, payload):
        return self.json("PUT", path, json=payload)

    def delete(self, path):
        return self.json("DELETE", path)

    def upload(self, path, filename, content, media_type, data=None):
        return self.json(
            "POST",
            path,
            files={
                "file": (filename, content, media_type or "application/octet-stream"),
            },
            data=data or {},
            timeout=REQUEST_TIMEOUT,
        )

    def thumbnail(self, asset_id):
        response = self.request("GET", f"/retrieval/thumbnail/{asset_id}")
        if not response.headers.get("Content-Type", "").lower().startswith("image/"):
            raise ApiError("Backend did not return an image preview.")
        return response.content
