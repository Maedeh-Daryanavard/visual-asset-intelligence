"""Preview or explicitly execute one supported catalog question."""

import argparse
import json
from contextlib import contextmanager

from sqlalchemy import text

from visual_asset_intelligence.agent.catalog_questions import plan_catalog_question
from visual_asset_intelligence.agent.live_runtime import read_only_session
from visual_asset_intelligence.database.catalog_queries import (
    CatalogQueryService,
    parameterized_sql,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--expected-database")
    args = parser.parse_args()
    if args.execute and not args.expected_database:
        parser.error("--execute requires --expected-database.")

    query = plan_catalog_question(args.question)
    if query is None:
        print("CLARIFY: unsupported or ambiguous catalog question. No query executed.")
        return
    print(
        json.dumps(
            {
                "query": query.model_dump(mode="json"),
                "sql_template": parameterized_sql(
                    query, aesthetic_model_version=args.model_version
                ),
                "mode": "execute" if args.execute else "preview",
            },
            indent=2,
        )
    )
    if not args.execute:
        print("PREVIEW ONLY (NO DATABASE CONNECTION OR QUERY)")
        return

    @contextmanager
    def verified_session():
        with read_only_session() as session:
            database = session.scalar(text("SELECT current_database()"))
            if database != args.expected_database:
                raise RuntimeError(
                    "Connected database does not match the expected name."
                )
            if session.scalar(text("SHOW transaction_read_only")) != "on":
                raise RuntimeError("Expected a read-only transaction.")
            yield session

    service = CatalogQueryService(
        aesthetic_model_version=args.model_version,
        session_factory=verified_session,
    )
    print(service.execute(query).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
