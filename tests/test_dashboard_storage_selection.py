"""Verify the runtime vector storage override without opening a real store."""

import asyncio
import sys
import types

import pytest
from fastapi import FastAPI

from visual_asset_intelligence import main


@pytest.fixture
def fake_manager(monkeypatch):
    calls = []
    closed = []

    class Manager:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            self.dinov2_store = object()
            self.clip_store = object()

        def close(self):
            closed.append(True)

    module = types.ModuleType("visual_asset_intelligence.database.vector_store_manager")
    module.VectorStoreManager = Manager
    monkeypatch.setitem(sys.modules, module.__name__, module)

    # Keep the test independent of PostgreSQL and optional recommendation imports.
    def unavailable(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(main, "import_module", unavailable)
    return calls, closed


def run_lifespan():
    async def start():
        app = FastAPI()
        async with main.lifespan(app):
            assert app.state.vector_store_manager is not None

    asyncio.run(start())


def test_default_storage_unchanged(monkeypatch, fake_manager):
    monkeypatch.delenv("VAI_VECTOR_STORAGE", raising=False)
    calls, closed = fake_manager
    run_lifespan()
    assert calls == [((), {})]
    assert closed == [True]


def test_explicit_storage_override(monkeypatch, tmp_path, fake_manager):
    monkeypatch.setenv("VAI_VECTOR_STORAGE", str(tmp_path))
    calls, closed = fake_manager
    run_lifespan()
    assert calls == [((), {"storage_path": tmp_path.resolve()})]
    assert closed == [True]


def test_missing_override_fails_without_creating_store(
    monkeypatch, tmp_path, fake_manager
):
    missing = tmp_path / "missing"
    monkeypatch.setenv("VAI_VECTOR_STORAGE", str(missing))
    calls, closed = fake_manager
    with pytest.raises(RuntimeError, match="Vector storage does not exist"):
        run_lifespan()
    assert calls == []
    assert closed == []
    assert not missing.exists()
