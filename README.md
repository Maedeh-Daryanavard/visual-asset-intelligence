# visual-asset-intelligence
An explainable, context-aware multimodal AI platform for visual asset retrieval, recommendation, and intelligent decision-making.

## Current Features

- Modular Python package architecture.
- FastAPI backend with root and health-check endpoints.
- Interactive API documentation using Swagger UI.
- Automated API testing with Pytest.
- Code quality and formatting checks using Ruff.
- Continuous integration using GitHub Actions.
- Docker build and container smoke-test workflow.

## Getting Started

### Requirements

- Python 3.11
- Git
- Docker (optional for local development)

### Local Installation

Clone the repository:

```bash
git clone https://github.com/Maedeh-Daryanavard/visual-asset-intelligence.git
cd visual-asset-intelligence
```

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the application:

```bash
python -m uvicorn visual_asset_intelligence.main:app --reload
```

### API Endpoints

| Endpoint | Description |
|---|---|
| `/` | Application information |
| `/health` | Service health check |
| `/docs` | Interactive API documentation |

### Automated Testing

```bash
python -m pytest -v
```

### Code Quality

```bash
python -m ruff check .
python -m ruff format --check .
```

### Continuous Integration

GitHub Actions automatically performs dependency installation, code quality checks, automated testing, Docker image builds, and container smoke testing.

### Containerization

The project includes a Dockerfile for reproducible container-based execution.

Local development does not require Docker. Docker builds and container smoke tests are configured to run in the GitHub Actions Linux environment.

For environments with Docker installed:

```bash
docker build -t visual-asset-intelligence:0.1.0 .
docker run --name vai-api -d -p 127.0.0.1:8000:8000 visual-asset-intelligence:0.1.0
```

API documentation is available at:

http://localhost:8000/docs