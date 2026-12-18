"""Readable, data-faithful visualizations for the dashboard."""

import altair as alt

TEAL = "#66D9CF"
INDIGO = "#AEC5FF"


def attribute_chart(rows):
    """Distinguish negative from nonnegative scores without changing their scale."""
    return (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusEnd=3, size=17)
        .encode(
            x=alt.X("score:Q", title="Predicted score", scale=alt.Scale(zero=True)),
            y=alt.Y("name:N", title=None, sort="-x"),
            color=alt.condition(
                alt.datum.score < 0, alt.value(INDIGO), alt.value(TEAL)
            ),
            tooltip=[
                alt.Tooltip("name:N", title="Attribute"),
                alt.Tooltip("score:Q", title="Score", format=".4f"),
            ],
        )
        .properties(height=max(190, len(rows) * 29))
    )


def confusion_chart(labels, matrix):
    """Raw reference-by-prediction counts, with an explicit row/column orientation."""
    values = [
        {"reference": reference, "predicted": predicted, "count": count}
        for reference, row in zip(labels, matrix, strict=True)
        for predicted, count in zip(labels, row, strict=True)
    ]
    maximum = max((row["count"] for row in values), default=0)
    base = alt.Chart(alt.Data(values=values)).encode(
        x=alt.X("predicted:N", title="Predicted scene", sort=list(labels)),
        y=alt.Y("reference:N", title="Reference scene", sort=list(labels)),
        tooltip=[
            alt.Tooltip("reference:N", title="Reference"),
            alt.Tooltip("predicted:N", title="Predicted"),
            alt.Tooltip("count:Q", title="Count", format="d"),
        ],
    )
    cells = base.mark_rect(stroke="#10243A", strokeWidth=1).encode(
        color=alt.Color(
            "count:Q",
            title="Count",
            scale=alt.Scale(
                range=["#203B55", "#5AD7C5"],
                domain=[0, max(1, maximum)],
                nice=False,
                interpolate="rgb",
            ),
        )
    )
    text = base.mark_text(fontSize=13, fontWeight=600).encode(
        text=alt.Text("count:Q", format="d"),
        color=alt.condition(
            alt.datum.count > max(1, maximum) * 0.44,
            alt.value("#000000"),
            alt.value("#FFFFFF"),
        ),
    )
    return (cells + text).properties(height=max(200, 30 * len(labels)))
