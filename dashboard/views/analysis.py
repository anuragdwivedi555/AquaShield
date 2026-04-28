"""
AquaShield AI - Pollution Analysis Page
Image upload, CNN prediction, severity assessment, and Gemma analysis.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.predict import PollutionDetector
from src.model.severity import SeverityPredictor
from src.gemma.gemma_analyzer import GemmaAnalyzer
from src.alerts.alert_system import AlertSystem
from src.data.preprocessing import preprocess_for_prediction, extract_water_indices
from config.config import CLASS_LABELS, SEVERITY_COLORS


@st.cache_resource
def load_models():
    """Load all models (cached)."""
    detector = PollutionDetector()
    severity_predictor = SeverityPredictor()
    gemma = GemmaAnalyzer()
    alert_system = AlertSystem()
    return detector, severity_predictor, gemma, alert_system


def create_probability_chart(probabilities: dict) -> go.Figure:
    """Create an animated bar chart of class probabilities."""
    labels = list(probabilities.keys())
    values = [v * 100 for v in probabilities.values()]

    colors = {
        "Clean Water": "#2ecc71",
        "Algal Bloom": "#27ae60",
        "Oil Spill": "#2c3e50",
        "Sewage": "#8e44ad",
        "Industrial Waste": "#e74c3c",
    }

    bar_colors = [colors.get(l, "#3498db") for l in labels]

    fig = go.Figure(data=[
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="rgba(255,255,255,0.1)", width=1),
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
            textfont=dict(color="white", size=13, family="Inter"),
        )
    ])

    fig.update_layout(
        title=dict(
            text="Classification Confidence",
            font=dict(color="#00d4ff", size=16, family="Inter"),
        ),
        xaxis=dict(
            title="Confidence (%)",
            range=[0, 100],
            color="#6b8299",
            gridcolor="rgba(255,255,255,0.05)",
        ),
        yaxis=dict(color="#8ba4c4"),
        plot_bgcolor="rgba(15,25,35,0.8)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter"),
    )

    return fig


def create_severity_gauge(score: float, severity: str) -> go.Figure:
    """Create a severity gauge chart."""
    color = SEVERITY_COLORS.get(severity, "#f39c12")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score * 100,
        number=dict(
            suffix="%",
            font=dict(color=color, size=40, family="Inter"),
        ),
        title=dict(
            text=f"Severity: {severity}",
            font=dict(color="#8ba4c4", size=16, family="Inter"),
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickcolor="#4a6a8a",
                dtick=25,
            ),
            bar=dict(color=color),
            bgcolor="rgba(15,25,35,0.8)",
            borderwidth=2,
            bordercolor="rgba(0,200,255,0.1)",
            steps=[
                dict(range=[0, 40], color="rgba(46,204,113,0.15)"),
                dict(range=[40, 70], color="rgba(243,156,18,0.15)"),
                dict(range=[70, 100], color="rgba(231,76,60,0.15)"),
            ],
            threshold=dict(
                line=dict(color="white", width=2),
                thickness=0.8,
                value=score * 100,
            ),
        ),
    ))

    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=20, r=20, t=50, b=20),
        font=dict(family="Inter"),
    )

    return fig


def render_analysis_page():
    """Render the main pollution analysis page."""
    detector, severity_predictor, gemma, alert_system = load_models()

    col_upload, col_settings = st.columns([2, 1])

    with col_upload:
        st.markdown("### 📤 Upload Satellite Image")
        uploaded_file = st.file_uploader(
            "Upload a satellite/aerial water body image for analysis",
            type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
            key="image_uploader",
        )

    with col_settings:
        st.markdown("### ⚙️ Analysis Settings")
        location = st.text_input(
            "📍 Location (optional)",
            placeholder="e.g., Lake Erie, Ohio",
            key="location_input",
        )
        if not location:
            location = "Unknown Location"

        use_gemma = st.checkbox("🤖 Enable Gemma 4 Analysis", value=True, key="gemma_toggle")

    if uploaded_file is not None:
        # Load and display image
        image = Image.open(uploaded_file)
        image_array = np.array(image)

        st.markdown("---")

        # Display image and run analysis
        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.markdown("#### 🖼️ Uploaded Image")
            st.image(image, width="stretch")

            # Extract water indices
            water_indices = extract_water_indices(image_array)
            with st.expander("📊 Water Quality Indices"):
                idx_col1, idx_col2, idx_col3 = st.columns(3)
                with idx_col1:
                    st.metric("NDWI", f"{water_indices['ndwi']:.4f}")
                with idx_col2:
                    st.metric("G/B Ratio", f"{water_indices['gb_ratio']:.4f}")
                with idx_col3:
                    st.metric("Turbidity", f"{water_indices['turbidity']:.4f}")

        with col_result:
            with st.spinner("🔬 Running CNN Analysis..."):
                # CNN Pollution Detection
                pollution_result = detector.predict(image_array)

                # Severity Prediction
                severity_result = severity_predictor.predict(image_array, pollution_result)

            # Display Detection Result
            pollution_class = pollution_result["class"]
            confidence = pollution_result["confidence"]
            severity = severity_result["severity"]
            severity_score = severity_result["score"]

            # Pollution Type Card
            icon_map = {
                "Clean Water": "🟢",
                "Algal Bloom": "🟡",
                "Oil Spill": "⚫",
                "Sewage": "🟤",
                "Industrial Waste": "🔴",
            }
            icon = icon_map.get(pollution_class, "❓")

            st.markdown(f"""
            <div class="result-card">
                <div style="text-align: center;">
                    <span style="font-size: 3rem;">{icon}</span>
                    <h2 style="color: #00d4ff; margin: 0.5rem 0 0.2rem 0; font-weight: 800;">{pollution_class}</h2>
                    <p style="color: #8ba4c4; font-size: 0.9rem;">Detected Pollution Type</p>
                    <div style="margin-top: 0.8rem;">
                        <span style="font-size: 1.5rem; font-weight: 700; color: {severity_result['color']};">
                            {severity} Severity
                        </span>
                        <p style="color: #6b8299; font-size: 0.85rem;">
                            Confidence: {confidence:.1%} | Score: {severity_score:.2f}
                        </p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Severity Gauge
            st.plotly_chart(
                create_severity_gauge(severity_score, severity),
                width="stretch",
                key="severity_gauge",
            )

        # Classification Probabilities
        st.markdown("---")
        st.plotly_chart(
            create_probability_chart(pollution_result["all_probabilities"]),
            width="stretch",
            key="prob_chart",
        )

        # Gemma 4 Analysis
        st.markdown("---")
        if use_gemma:
            st.markdown("### 🤖 Gemma 4 Intelligent Analysis")
            with st.spinner("🧠 Generating AI analysis with Gemma 4..."):
                gemma_result = gemma.analyze_pollution(
                    pollution_class=pollution_class,
                    severity=severity,
                    confidence=confidence,
                    severity_score=severity_score,
                    location=location,
                    water_indices=water_indices,
                )

            model_badge = "🟢 Gemma 4" if gemma_result.get("model_used") != "fallback" else "🟡 Offline Mode"

            st.markdown(f"""
            <div class="gemma-report">
                <h3>🧠 AI-Powered Environmental Analysis <span style="font-size:0.7rem; opacity:0.7;">({model_badge})</span></h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(gemma_result["analysis"])

        # Generate Alert
        st.markdown("---")
        st.markdown("### 🚨 Early Warning Alert")

        alert = alert_system.generate_alert(
            pollution_class=pollution_class,
            severity=severity,
            confidence=confidence,
            severity_score=severity_score,
            location=location,
            gemma_alert=gemma_result.get("analysis", "") if use_gemma else "",
        )

        if alert.get("triggered"):
            alert_class = "alert-critical" if alert["priority"] == "CRITICAL" else (
                "alert-warning" if alert["priority"] == "WARNING" else "alert-info"
            )

            st.markdown(f"""
            <div class="{alert_class}">
                <strong>{alert['icon']} {alert['priority']} — Alert ID: {alert['id']}</strong><br>
                <span style="color: #8ba4c4;">{alert['timestamp']}</span><br><br>
                {alert['message']}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success("✅ No alert triggered. Water quality within acceptable limits.")

        # Save to session history
        st.session_state.prediction_history.append({
            "timestamp": datetime.now().isoformat(),
            "pollution_class": pollution_class,
            "confidence": confidence,
            "severity": severity,
            "severity_score": severity_score,
            "location": location,
        })

    else:
        # No image uploaded - show instructions
        st.markdown("---")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">5</div>
                <div class="metric-label">Pollution Types</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">3</div>
                <div class="metric-label">Severity Levels</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">AI</div>
                <div class="metric-label">Gemma 4 Analysis</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem; color: #4a6a8a;">
            <p style="font-size: 3rem; margin-bottom: 0.5rem;">📤</p>
            <h3 style="color: #6b8299;">Upload a satellite image to begin analysis</h3>
            <p>Supports JPG, PNG, TIFF, and BMP formats</p>
            <p style="font-size: 0.85rem; margin-top: 1rem;">
                The CNN model will detect pollution type, predict severity, and
                Gemma 4 will provide intelligent risk analysis and recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)
