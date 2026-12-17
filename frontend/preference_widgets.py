"""Shared profile editor for inline preferences and stored profiles."""

import streamlit as st

from frontend.recommendation_payloads import ATTRIBUTES


def preference_inputs(prefix, existing=None):
    """Render normalized target and importance controls."""
    previous = {row["attribute_name"]: row for row in (existing or [])}
    selected = st.multiselect(
        "Preferred aesthetic attributes",
        ATTRIBUTES,
        default=list(previous) if existing else ["ColorHarmony", "VividColor"],
        key=f"{prefix}_attributes",
    )
    st.caption(
        "Targets use the normalized 0–1 scale; importance controls relative "
        "influence within the preference profile."
    )
    rows = []
    for name in selected:
        left, right = st.columns(2)
        default = previous.get(name, {})
        target = left.slider(
            f"{name} · target",
            0.0,
            1.0,
            float(default.get("target", 0.8)),
            0.01,
            key=f"{prefix}_{name}_target",
        )
        importance = right.slider(
            f"{name} · importance",
            0.0,
            1.0,
            float(default.get("importance", 1.0)),
            0.01,
            key=f"{prefix}_{name}_importance",
        )
        rows.append(
            {"attribute_name": name, "target": target, "importance": importance}
        )
    return rows
