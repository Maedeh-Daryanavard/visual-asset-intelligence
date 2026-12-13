"""Demonstrate structured PostgreSQL metadata filtering."""

import json

from visual_asset_intelligence.database.repositories.metadata_filter_repository import (
    MetadataFilterRepository,
)
from visual_asset_intelligence.database.session import (
    create_session,
)
from visual_asset_intelligence.schemas.metadata_filter import (
    MetadataFilter,
)


def main() -> None:
    experiments = {
        "all_assets": MetadataFilter(),
        "jpeg_images": MetadataFilter(
            image_format="JPEG",
        ),
        "landscape_images": MetadataFilter(
            orientation="landscape",
        ),
        "portrait_images": MetadataFilter(
            orientation="portrait",
        ),
        "square_images": MetadataFilter(
            orientation="square",
        ),
        "minimum_resolution": MetadataFilter(
            min_width=400,
            min_height=300,
        ),
        "combined_filters": MetadataFilter(
            image_format="JPEG",
            orientation="landscape",
            min_width=400,
        ),
        "no_matching_assets": MetadataFilter(
            min_width=100000,
        ),
    }

    results = []

    with create_session() as session:
        repository = MetadataFilterRepository(session)

        for name, filters in experiments.items():
            asset_ids = repository.find_asset_ids(
                filters,
            )

            result = {
                "experiment": name,
                "filters": filters.model_dump(
                    exclude_none=True,
                ),
                "matching_assets": len(asset_ids),
                "asset_ids": asset_ids,
            }

            results.append(result)

            print(f"{name}: {len(asset_ids)} matching assets")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
