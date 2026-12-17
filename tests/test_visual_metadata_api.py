"""Read API tests with an injected reader; no database, weights or network."""

import builtins
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from visual_asset_intelligence.api.visual_metadata import get_metadata_reader, router
from visual_asset_intelligence.generation.smolvlm import (
    MODEL_500_ID,
    MODEL_500_REVISION,
)
from visual_asset_intelligence.schemas.visual_metadata import VisualMetadata
from visual_asset_intelligence.schemas.visual_metadata_api import VisualMetadataPage
from visual_asset_intelligence.services.visual_metadata_query import (
    StoredEvidenceError,
    project_record,
)

ASSET_ID = "a" * 64


def make_row():
    def response(text):
        return {
            "provenance": {
                "provider": "smolvlm",
                "task": "vision",
                "model": MODEL_500_ID,
                "kind": "local",
            },
            "text": text,
            "usage": {"output_tokens": 5},
            "elapsed_ms": 1.0,
        }

    metadata = VisualMetadata(
        asset_id=ASSET_ID,
        model_revision=MODEL_500_REVISION,
        caption="A tree.",
        scene_label="plant",
        scene_status="accepted",
        objects=("tree",),
        objects_status="accepted",
        caption_response=response("A tree."),
        scene_response=response("plant"),
        objects_response=response("tree"),
    )
    return SimpleNamespace(
        id=1,
        asset_id=ASSET_ID,
        provider="smolvlm",
        model_name=MODEL_500_ID,
        model_revision=MODEL_500_REVISION,
        prompt_version=metadata.prompt_version,
        schema_version=metadata.schema_version,
        caption=metadata.caption,
        caption_budget_status="below_limit",
        review_status="unreviewed",
        created_at=datetime.now(timezone.utc),
        payload=metadata.model_dump(mode="json"),
        source_context={"manifest_sha256": "b" * 64, "file_path": "private/path"},
    )


class MetadataApiTests(unittest.TestCase):
    def setUp(self):
        self.row = make_row()
        self.reader = Mock()
        self.summary = project_record(self.row, "sample.jpg")
        self.detail = project_record(self.row, "sample.jpg", detailed=True)
        self.reader.list_predictions.return_value = VisualMetadataPage(
            total=1,
            count=1,
            limit=20,
            offset=0,
            predictions=[self.summary],
        )
        self.reader.asset_exists.return_value = True
        self.reader.get_prediction.return_value = self.detail
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.dependency_overrides[get_metadata_reader] = lambda: self.reader
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_list_filters_and_public_fields(self):
        response = self.client.get(
            "/visual-metadata",
            params={
                "limit": 10,
                "offset": 2,
                "model_name": MODEL_500_ID,
                "review_status": "unreviewed",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.reader.list_predictions.assert_called_once_with(
            limit=10,
            offset=2,
            model_name=MODEL_500_ID,
            review_status="unreviewed",
        )
        row = response.json()["predictions"][0]
        self.assertEqual(row["evidence_kind"], "generated_observation")
        self.assertEqual(row["generated_scene_label"], "plant")
        self.assertEqual(row["review_status"], "unreviewed")
        self.assertNotIn("raw_evidence", row)
        self.assertNotIn("file_path", row)

    def test_known_asset_versions(self):
        response = self.client.get(f"/visual-metadata/assets/{ASSET_ID}")
        self.assertEqual(response.status_code, 200)
        self.reader.asset_exists.assert_called_once_with(ASSET_ID)
        self.reader.list_predictions.assert_called_once_with(
            asset_id=ASSET_ID,
            limit=20,
            offset=0,
            model_name=None,
            review_status=None,
        )

    def test_known_asset_without_metadata(self):
        self.reader.list_predictions.return_value = VisualMetadataPage(
            total=0,
            count=0,
            limit=20,
            offset=0,
            predictions=[],
        )
        response = self.client.get(f"/visual-metadata/assets/{ASSET_ID}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predictions"], [])

    def test_unknown_asset(self):
        self.reader.asset_exists.return_value = False
        self.assertEqual(
            self.client.get(f"/visual-metadata/assets/{ASSET_ID}").status_code, 404
        )
        self.reader.list_predictions.assert_not_called()

    def test_detail_evidence_and_context(self):
        response = self.client.get("/visual-metadata/records/1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["raw_evidence"]["caption_response"]["text"], "A tree.")
        self.assertEqual(data["source_context"]["manifest_sha256"], "b" * 64)
        self.assertNotIn("file_path", data["source_context"])
        self.reader.get_prediction.assert_called_once_with(1)

    def test_unknown_prediction(self):
        self.reader.get_prediction.return_value = None
        self.assertEqual(
            self.client.get("/visual-metadata/records/99").status_code, 404
        )

    def test_invalid_queries(self):
        for path in (
            "/visual-metadata?limit=0",
            "/visual-metadata?limit=101",
            "/visual-metadata?offset=-1",
            "/visual-metadata?review_status=verified",
            "/visual-metadata/assets/invalid",
            "/visual-metadata/records/0",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 422)
        self.reader.list_predictions.assert_not_called()
        self.reader.get_prediction.assert_not_called()

    def test_read_only(self):
        self.assertEqual(self.client.post("/visual-metadata", json={}).status_code, 405)
        self.assertEqual(
            self.client.delete("/visual-metadata/records/1").status_code, 405
        )

    def test_tampered_stored_identity_is_rejected(self):
        self.row.caption = "Tampered caption."
        with self.assertRaises(StoredEvidenceError):
            project_record(self.row, "sample.jpg")

    def test_database_and_stored_evidence_errors_are_sanitized(self):
        self.app.dependency_overrides.clear()

        class FakeSQLAlchemyError(Exception):
            pass

        modules = {
            "sqlalchemy": SimpleNamespace(),
            "sqlalchemy.exc": SimpleNamespace(SQLAlchemyError=FakeSQLAlchemyError),
            (
                "visual_asset_intelligence.database.repositories.visual_metadata_reader"
            ): SimpleNamespace(
                PostgresVisualMetadataReader=Mock(return_value=self.reader)
            ),
            "visual_asset_intelligence.database.session": SimpleNamespace(
                create_session=MagicMock(),
            ),
        }
        for error in (
            FakeSQLAlchemyError("private connection details"),
            StoredEvidenceError("private evidence details"),
        ):
            with (
                self.subTest(error=type(error).__name__),
                patch.dict(sys.modules, modules),
            ):
                self.reader.list_predictions.side_effect = error
                response = self.client.get("/visual-metadata")
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("private", response.text)

    def test_missing_optional_database_dependency(self):
        self.app.dependency_overrides.clear()
        original = builtins.__import__

        def simulate_missing_sqlalchemy(name, *args, **kwargs):
            if name == "sqlalchemy.exc":
                raise ModuleNotFoundError("Optional dependency", name="sqlalchemy")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=simulate_missing_sqlalchemy):
            response = self.client.get("/visual-metadata")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"], "Visual metadata database is unavailable."
        )


if __name__ == "__main__":
    unittest.main()
