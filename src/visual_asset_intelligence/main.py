from importlib.metadata import version

from fastapi import FastAPI

APP_VERSION = version("visual-asset-intelligence")

app = FastAPI(
    title="Visual Asset Intelligence API",
    description=(
        "An explainable and context-aware platform for visual asset intelligence."
    ),
    version=APP_VERSION,
)


@app.get("/")
def root() -> dict[str, str]:
    """Return basic application information."""
    return {
        "project": "Visual Asset Intelligence",
        "version": APP_VERSION,
        "message": "API is running",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Check whether the API process is healthy."""
    return {
        "status": "healthy",
        "service": "visual-asset-intelligence",
    }
