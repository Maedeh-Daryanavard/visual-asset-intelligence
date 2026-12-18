# Dashboard visual refresh

The v0.3.0 dashboard uses Streamlit's built-in dark theme across the
home page and seven workspaces, with a consistent navy canvas, slightly
lighter dark-blue control surfaces, light text, teal accents and a subtle
blue ambient gradient. Native page links sit in an original navigation
grid with larger assistant and search entry points. Hover and focus
transitions respect reduced-motion preferences.
The single theme configuration avoids separate per-page styles and
requires no external CSS template, custom component, or new dependency.

- Home: service status, live counters, and native navigation cards.
  There is no hero image gallery or decorative introductory panel.
  Missing data is shown as unavailable, not replaced with published
  benchmark counts.
- Explorer: consistent gallery previews with full-image containment, a
  primary assistant action and expandable search/analysis actions.
- Search, recommendations and assistant: consistent image previews,
  existing scores and provenance. Assistant execution still requires the
  original confirmation token and explicit approval.
- Aesthetic intelligence: source/result panels, signed attribute chart with
  the original scores and a detailed values table.
- Evaluation analytics: count heatmap with reference scenes on rows and
  predicted scenes on columns, and legible ranking and timing charts.
- Preference profiles: grouped edit controls, with existing behavior.

The shared CSS is static and limited to presentation (including the
ambient gradient, native navigation cards, hover transitions, readability,
button contrast and image containment); no user or
backend values are concatenated into executable HTML. Styles can vary with
Streamlit releases and browser width. Live images come only from the
configured backend. The existing RAG corpus, model settings, databases,
retrieval rules and API contracts are not changed by this refresh.

## Run locally

Use the CPU-local startup in [Assistant dashboard](assistant_dashboard.md).
Run Streamlit from the repository root to load `.streamlit/config.toml`.
If the app was already running, stop and restart it to reload the theme.
If a browser session retains a previous Streamlit theme selection, select
the custom theme from Settings or open a fresh browser session.

## Validate

```powershell
python -m ruff check .
python -m ruff format --check .
python -m compileall -q frontend
$tests = Get-ChildItem tests/test_dashboard*.py | Select-Object -ExpandProperty FullName
python -m pytest $tests -q
```

The design tests use offline fixtures to verify live-count handling,
absence of home thumbnail requests, palette contrast, backend failure
behavior, signed scores and
confusion-matrix orientation, plus the stored aesthetic prediction flow.
The styles are inspired by modern dark web product interfaces without
copying another template or importing sales features. They do not provide
React-style route transitions. The tests do not load models or require
database access. Inspect the pages
against the real local API separately, including reconfirming the
assistant preview/confirm/cancel lifecycle and document-source display.
