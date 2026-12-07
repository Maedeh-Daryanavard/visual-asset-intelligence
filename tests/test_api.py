from fastapi.testclient import TestClient

from visual_asset_intelligence.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "Visual Asset Intelligence"
    assert response.json()["message"] == "API is running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "visual-asset-intelligence",
    }


def test_invalid_endpoint():
    response = client.get("/invalid-endpoint")

    assert response.status_code == 404
