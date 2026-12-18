"""Conservative English catalog-question recognition, no free-form SQL."""

import re
from typing import get_args

from visual_asset_intelligence.schemas.agent_tools import SceneLabel
from visual_asset_intelligence.schemas.catalog_query import CatalogQuery

_SCENES = "|".join(re.escape(value) for value in get_args(SceneLabel))
_IMAGES = r"(?:images|assets|photos|pictures|photographs)"
_CATALOG = r"(?: in (?:the |this )?catalog)?"
_PATTERNS = (
    (
        "visual_metadata_coverage",
        rf"(?:how many {_IMAGES} have (?:generated )?visual metadata"
        r"|(?:show )?(?:the )?visual metadata coverage)",
    ),
    (
        "scene_distribution",
        rf"(?:(?:count|show|group) {_IMAGES} by scene"
        r"|(?:show )?(?:the )?scene distribution)",
    ),
    (
        "scene_count",
        rf"(?:how many|count) (?P<scene>{_SCENES}) {_IMAGES}{_CATALOG}",
    ),
    (
        "asset_count",
        rf"(?:(?:how many|count) {_IMAGES}{_CATALOG}"
        rf"|how many {_IMAGES} are (?:there|in (?:the |this )?catalog)"
        rf"|(?:total|number of) {_IMAGES}{_CATALOG})",
    ),
    (
        "aesthetic_summary",
        r"(?:(?:what is (?:the )?|show (?:the )?)?"
        r"(?:average|mean) aesthetic score"
        rf"(?: (?:for|of) (?P<scene>{_SCENES}) {_IMAGES})?"
        rf"{_CATALOG}|(?:show )?(?:the )?aesthetic summary)",
    ),
    (
        "top_aesthetic",
        rf"(?:show (?:me )?(?:the )?)?top (?P<limit>[0-9]{{1,2}}) "
        rf"(?:(?P<scene>{_SCENES}) )?{_IMAGES} by aesthetic score",
    ),
)


def plan_catalog_question(question: str) -> CatalogQuery | None:
    """Map only complete supported questions; never guess missing arguments."""
    if not isinstance(question, str) or not 1 <= len(question) <= 512:
        return None
    normalized = " ".join(question.casefold().split()).removesuffix("?")
    for operation, pattern in _PATTERNS:
        match = re.fullmatch(pattern, normalized)
        if match is None:
            continue
        fields = {
            name: value
            for name, value in match.groupdict().items()
            if value is not None
        }
        if "limit" in fields:
            limit = int(fields["limit"])
            if not 1 <= limit <= 10:
                return None
            fields["limit"] = limit
        return CatalogQuery(operation=operation, **fields)
    return None
