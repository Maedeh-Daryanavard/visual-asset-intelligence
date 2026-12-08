import os
import time

import requests
import streamlit as st

API_URL = os.getenv(
    "VAI_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

st.set_page_config(
    page_title="Aesthetic Intelligence",
    page_icon="🎨",
    layout="wide",
)

st.title("Aesthetic Intelligence")

st.write(
    "Scene-aware image aesthetic quality assessment using a pretrained research model."
)


def get_api_data(endpoint):
    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


with st.sidebar:
    st.header("Model Information")

    info = get_api_data("/aesthetics/model-info")

    if info is not None:
        st.write("**Model:**", info["model_name"])
        st.write("**Backbone:**", info["backbone"])
        st.write("**Device:**", info["device"])
        st.write("**Threads:**", info["threads"])

        if not info["enabled"]:
            st.warning("IAQA service is disabled.")

        elif not info["checkpoints_available"]:
            st.warning("Model checkpoints are unavailable.")

        elif info["model_loaded"]:
            st.success("Model loaded")

        else:
            st.info("Model will load on the first request.")

    else:
        st.warning("Aesthetic API is unavailable.")

    st.divider()

    stats = get_api_data("/aesthetics/stats")

    if stats is not None:
        st.metric(
            "Registered assets",
            stats["total_assets"],
        )

        st.metric(
            "Analyzed assets",
            stats["predicted_assets"],
        )

        st.metric(
            "Prediction coverage",
            f"{stats['coverage_percent']:.1f}%",
        )


uploaded_file = st.file_uploader(
    "Upload an image for aesthetic analysis",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error("Image exceeds the 25 MiB upload limit.")
        st.stop()

    image_bytes = uploaded_file.getvalue()

    col_image, col_result = st.columns(2)

    with col_image:
        st.image(
            image_bytes,
            caption=uploaded_file.name,
            use_container_width=True,
        )

    if st.button(
        "Analyze image",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.pop("iaqa_result", None)

        with st.spinner("Running scene-aware inference..."):
            try:
                start = time.perf_counter()

                response = requests.post(
                    f"{API_URL}/aesthetics/predict",
                    files={
                        "file": (
                            uploaded_file.name,
                            image_bytes,
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                    timeout=180,
                )

                response.raise_for_status()

                st.session_state["iaqa_result"] = {
                    "prediction": response.json(),
                    "image_bytes": image_bytes,
                    "elapsed_seconds": (time.perf_counter() - start),
                }

            except requests.RequestException as exc:
                st.error(f"Prediction failed: {exc}")

    saved = st.session_state.get("iaqa_result")

    if saved is not None and saved["image_bytes"] == image_bytes:
        result = saved["prediction"]

        with col_result:
            st.metric(
                "Overall aesthetic score",
                f"{result['overall_score']:.4f}",
            )

            st.metric(
                "Predicted scene",
                result["scene"]["label"].title(),
            )

            confidence = result["scene"]["confidence"]

            if confidence is not None:
                st.metric(
                    "Scene confidence",
                    f"{confidence:.1%}",
                )

            st.metric(
                "Model inference time",
                f"{result['inference_time_ms']:.1f} ms",
            )

            st.caption(f"API round-trip time: {saved['elapsed_seconds']:.2f} seconds")

        st.divider()

        st.subheader("Aesthetic Attribute Analysis")

        st.bar_chart(
            result["attributes"],
            x="name",
            y="score",
            horizontal=True,
        )

        st.caption(
            "Repetition and Symmetry use a [0, 1] scale. "
            "Other attributes use a [-1, 1] scale."
        )

        st.subheader("Detailed Attribute Scores")

        st.dataframe(
            result["attributes"],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Raw prediction response"):
            st.json(result)

        st.caption(
            "Predictions represent learned aesthetic "
            "judgments, not objective measures of beauty."
        )

else:
    st.info("Upload an image to begin aesthetic analysis.")
