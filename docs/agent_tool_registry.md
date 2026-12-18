# Controlled agent tool registry

## Rationale

The typed-generation CPU check accepted eight of eight JSON objects and
matched seven of eight expected payloads. One new asset-details intent
was incorrectly predicted as image search. Valid syntax and types do not
establish user intent. Tool selection and grounding require separate
evaluation and an explicit clarify/unsupported path.

## Static catalog

| Name | Allowed input | Intended implementation |
|---|---|---|
| image_search | query, top_k | Semantic text-to-image retrieval |
| visual_similarity | asset_id, top_k | Indexed visual similarity |
| asset_details | asset_id | Stored public asset metadata |
| aesthetic_results | asset_id | Stored specialist aesthetic predictions only |
| visual_metadata | asset_id, limit | Bounded stored generated observations |
| recommend_images | query, top_k, optional target_scene | Recommendation ranking |
| catalog_query | operation, applicable scene and limit | Trusted parameterized catalog SELECT recipes |

Only trusted application code can bind callbacks for these names. An empty
registry exposes no executable tools. Catalog definitions are not live
integrations. The current smoke test binds synthetic handlers only.
Unconfigured tools fail closed. There is no shell, arbitrary URL fetching,
arbitrary SQL, uploaded file/path, model override or mutation tool here.

All model-selected arguments are untrusted. A strict proposal schema
restricts names and fields; the registry uses the tool-specific schema,
rejecting unknown/extra fields, missing identifiers, non-string queries,
coerced types and out-of-range values. Asset IDs must be exact lowercase
64-character SHA-256 strings; a syntactically valid ID is not proof of
existence, ownership or user intent. Search text is at most 512 characters,
result request sizes at most ten. The registry does not guess missing
parameters, retry, or silently substitute another tool.

Only validated calls with an explicitly bound handler can execute. A
trusted handler receives its typed arguments. Return values must be JSON
objects with finite numbers and at most 64 KiB of serialized UTF-8 data.
This is a post-execution evidence bound, not a memory/time sandbox. Actual
handlers must independently enforce read-only behavior, authorization,
resource limits and safe evidence projections; model text and returned
metadata are untrusted data rather than instructions or guaranteed facts.

The [assistant API](assistant_api.md) now exposes guarded previews and one-time
confirmed execution of the bound tools. The [catalog query contract](catalog_queries.md)
defines the additional finite database operations.

## Offline validation

```powershell
python -m scripts.check_agent_tools
python -m scripts.check_agent_tools --catalog
python -m pytest tests/test_agent_tools.py -q
```

No real inference, model download, database connection or retrieval is
required for these tests.
