import io
import os
import sys
import hashlib

import streamlit as st
from PIL import Image
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.alert_system import generate_alert
from src.database import (
    init_database,
    is_database_configured,
    list_recent_analysis_records,
    save_analysis_record,
)
from src.gemma_analysis import (
    generate_analysis_details,
    generate_fallback_report,
    get_gemma_backend,
    get_gemma_model_id,
)
from src.predict import predict_from_bytes
from src.utils import (
    CLASS_DISPLAY,
    CLASS_ICONS,
    SEVERITY_COLORS,
    plot_probabilities,
    severity_gauge_html,
)


def build_download_report(location: str, result: dict, report: str) -> str:
    label = CLASS_DISPLAY.get(result["label"], result["label"])
    return (
        "AquaShield AI Report\n"
        + "=" * 40
        + f"\nLocation: {location}\n"
        + f"Detection: {label}\n"
        + f"Confidence: {result['confidence']}%\n"
        + f"Severity: {result['severity']}\n\n"
        + report
    )


def build_analysis_fingerprint(
    image_bytes: bytes,
    location: str,
    result: dict,
    use_gemma: bool,
    report_source: str,
) -> str:
    payload = "|".join(
        [
            hashlib.sha256(image_bytes).hexdigest(),
            location,
            result["label"],
            str(result["confidence"]),
            result["severity"],
            str(use_gemma),
            report_source,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    load_dotenv()

    st.set_page_config(
        page_title="AquaShield AI",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    db_ready = False
    db_status_message = "DATABASE_URL is not configured."
    if is_database_configured():
        try:
            init_database()
            db_ready = True
            db_status_message = "Connected. Analysis runs will be stored in Neon PostgreSQL."
        except Exception as exc:
            db_status_message = f"Configured but unavailable: {exc}"

    st.markdown(
        """
<style>
    .main-header {
        background: linear-gradient(135deg, #065A82 0%, #1C7293 50%, #028090 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 5px solid #1C7293;
        margin-bottom: 1rem;
    }
    .alert-card {
        border-radius: 10px;
        padding: 1.2rem;
        margin: 1rem 0;
        border: 2px solid;
    }
    .gemma-box {
        background: #f0f7ff;
        border: 1px solid #1C7293;
        border-radius: 10px;
        padding: 1.5rem;
        white-space: pre-wrap;
        font-size: 0.95rem;
    }
    .footer {
        text-align: center;
        color: #888;
        font-size: 0.8rem;
        margin-top: 3rem;
    }
</style>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="main-header">
    <h1>🌊 AquaShield AI</h1>
    <p style="font-size:1.1rem;">Remote Sensing for Water Body Pollution Detection</p>
    <p style="font-size:0.85rem; opacity:0.8;">EfficientNetB0 + Gemma analysis | Team: Dangling Pointers</p>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Settings")
        location = st.text_input("Location / Region", placeholder="e.g. Ganga River, UP India")
        use_gemma = st.toggle(
            "Enable Gemma Analysis",
            value=False,
            help="Uses Ollama by default. Falls back to rule-based analysis if the model is unavailable.",
        )
        st.markdown("---")
        st.markdown("### Gemma Backend")
        st.markdown(f"Backend: **{get_gemma_backend()}**")
        st.markdown(f"Model: **{get_gemma_model_id()}**")
        st.markdown("---")
        st.markdown("### Pollution Classes")
        for class_id, icon in CLASS_ICONS.items():
            st.markdown(f"{icon} **{CLASS_DISPLAY[class_id]}**")
        st.markdown("---")
        st.markdown("### Severity Levels")
        for severity, color in SEVERITY_COLORS.items():
            if severity != "None":
                st.markdown(
                    f"<span style='color:{color};font-weight:bold;'>{severity}</span>",
                    unsafe_allow_html=True,
                )
        st.markdown("---")
        st.markdown("### Database")
        st.markdown(db_status_message)
        st.markdown("---")
        st.markdown(
            "<div class='footer'>AquaShield AI v1.0<br>Canonical build</div>",
            unsafe_allow_html=True,
        )

    st.markdown("## Upload Satellite / Water Body Image")
    uploaded = st.file_uploader(
        "Upload a satellite image (JPG, PNG, JPEG)",
        type=["jpg", "jpeg", "png"],
        help="Upload any water body satellite image for pollution analysis.",
    )

    if uploaded is None:
        st.info("Upload a satellite or water body image to begin pollution analysis.")
        st.markdown(
            """
### What AquaShield AI Can Detect
| Type | Description |
|------|-------------|
| Clean Water | Normal water body, no contamination |
| Algal Bloom | Harmful algae growth |
| Oil Spill | Petroleum contamination on the water surface |
| Sewage | Municipal wastewater discharge |
| Industrial Waste | Chemical or industrial effluent discharge |
"""
        )
        return

    image_bytes = uploaded.read()
    image = Image.open(io.BytesIO(image_bytes))
    default_location = location or "Unknown Location"

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### Input Image")
        st.image(image, use_container_width=True, caption=f"Uploaded: {uploaded.name}")

    with st.spinner("Running CNN pollution analysis..."):
        try:
            result = predict_from_bytes(image_bytes)
        except Exception as exc:
            st.error(f"Model error: {exc}. Train the canonical model first with `python src/train.py`.")
            return

    label = result["label"]
    confidence = result["confidence"]
    severity = result["severity"]
    all_probs = result["all_probs"]

    with col2:
        st.markdown("### Detection Results")
        icon = CLASS_ICONS.get(label, "🌊")
        color = SEVERITY_COLORS.get(severity, "#28a745")
        st.markdown(
            f"""
<div class="metric-card">
    <h2 style="margin:0;">{icon} {CLASS_DISPLAY.get(label, label)}</h2>
    <p style="color:#555;margin:4px 0;">Detected Pollution Type</p>
    <h3 style="color:{color};margin:8px 0;">Confidence: {confidence}%</h3>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("**Pollution Severity**")
        st.markdown(severity_gauge_html(severity), unsafe_allow_html=True)
        st.markdown("")
        st.markdown("**Class Probability Distribution**")
        st.image(plot_probabilities(all_probs), use_container_width=True)

    st.markdown("---")

    alert = generate_alert(result, default_location)
    st.markdown("## Early Warning Alert")
    st.markdown(
        f"""
<div class="alert-card" style="border-color:{alert.color};background:{alert.color}15;">
    <h3 style="color:{alert.color};">{alert.icon} {alert.title}</h3>
    <p>{alert.message}</p>
    <p><strong>Timestamp:</strong> {alert.timestamp}</p>
    <p><strong>Recommended Actions:</strong></p>
    {"".join(f"<p>- {action}</p>" for action in alert.actions)}
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("## Gemma Intelligent Environmental Analysis")

    if use_gemma:
        with st.spinner("Gemma is generating an environmental report..."):
            analysis_details = generate_analysis_details(result, default_location)
            report = analysis_details["report"]
            report_source = analysis_details["source"]
            gemma_model_id = analysis_details["model_id"]
            if analysis_details["error"]:
                st.warning(f"Gemma failed ({analysis_details['error']}). Showing fallback report.")
    else:
        st.info("Gemma is disabled. Showing rule-based analysis instead.")
        analysis_details = {
            "report": generate_fallback_report(result),
            "source": "fallback",
            "model_id": None,
            "error": None,
        }
        report = analysis_details["report"]
        report_source = "fallback"
        gemma_model_id = None

    if hasattr(st, "session_state"):
        st.session_state.setdefault("saved_analysis_fingerprints", set())

    saved_record_id = None
    if db_ready:
        fingerprint = build_analysis_fingerprint(
            image_bytes=image_bytes,
            location=default_location,
            result=result,
            use_gemma=use_gemma,
            report_source=report_source,
        )
        already_saved = hasattr(st, "session_state") and fingerprint in st.session_state["saved_analysis_fingerprints"]
        if not already_saved:
            try:
                saved_record_id = save_analysis_record(
                    image_sha256=hashlib.sha256(image_bytes).hexdigest(),
                    image_bytes=image_bytes,
                    uploaded_filename=getattr(uploaded, "name", None),
                    uploaded_mime_type=getattr(uploaded, "type", None),
                    location=default_location,
                    prediction=result,
                    alert=alert,
                    report=report,
                    gemma_enabled=use_gemma,
                    report_source=report_source,
                    gemma_model_id=gemma_model_id,
                )
                if hasattr(st, "session_state"):
                    st.session_state["saved_analysis_fingerprints"].add(fingerprint)
                st.info(f"Saved this analysis to Neon PostgreSQL. Record ID: {saved_record_id}")
            except Exception as exc:
                st.warning(f"Database save failed ({exc}). The analysis still completed locally.")

    st.markdown(f"<div class='gemma-box'>{report}</div>", unsafe_allow_html=True)
    st.download_button(
        "Download Analysis Report",
        data=build_download_report(default_location, result, report),
        file_name=f"aquashield_report_{label}.txt",
        mime="text/plain",
    )

    st.markdown("---")
    st.markdown("## Summary Dashboard")
    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Detection", CLASS_DISPLAY.get(label, label))
    metric_2.metric("Confidence", f"{confidence}%")
    metric_3.metric("Severity", severity)
    metric_4.metric("Alert Level", alert.level)

    if db_ready:
        try:
            recent_records = list_recent_analysis_records(limit=5)
        except Exception as exc:
            st.warning(f"Could not load recent database records ({exc}).")
            recent_records = []

        if recent_records:
            st.markdown("---")
            st.markdown("## Recent Stored Analyses")
            for record in recent_records:
                record_label = CLASS_DISPLAY.get(record["label"], record["label"])
                st.markdown(
                    f"""
<div class="metric-card">
    <strong>{record_label}</strong> at {record["location"]}<br>
    Confidence: {record["confidence"]}% | Severity: {record["severity"]} | Alert: {record.get("alert_level", "N/A")}<br>
    Source: {record["report_source"]} | File: {record.get("uploaded_filename") or "uploaded image"}
</div>
""",
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
