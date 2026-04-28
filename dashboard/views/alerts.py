"""
AquaShield AI - Alerts Management Page
"""
import streamlit as st
import plotly.graph_objects as go
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.alerts.alert_system import AlertSystem
from config.config import SEVERITY_COLORS


def render_alerts_page():
    alert_system = AlertSystem()

    st.markdown("### 🚨 Early Warning Alert System")

    # Stats row
    stats = alert_system.get_alert_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="metric-card"><div class="metric-value">{stats["total"]}</div><div class="metric-label">Total Alerts</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#e74c3c;">{stats["critical"]}</div><div class="metric-label">Critical</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#f39c12;">{stats["warning"]}</div><div class="metric-label">Warning</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#2ecc71;">{stats["active"]}</div><div class="metric-label">Active</div></div>', unsafe_allow_html=True)

    st.markdown("")

    # Alert distribution chart
    if stats["total"] > 0:
        by_type = stats.get("by_type", {})
        if by_type:
            fig = go.Figure(go.Bar(
                x=list(by_type.keys()), y=list(by_type.values()),
                marker=dict(color=["#2ecc71","#27ae60","#2c3e50","#8e44ad","#e74c3c"][:len(by_type)]),
                text=list(by_type.values()), textposition="auto",
                textfont=dict(color="white", size=13),
            ))
            fig.update_layout(
                title=dict(text="Alerts by Pollution Type", font=dict(color="#00d4ff", size=16)),
                xaxis=dict(color="#6b8299"), yaxis=dict(color="#6b8299", title="Count"),
                plot_bgcolor="rgba(15,25,35,0.8)", paper_bgcolor="rgba(0,0,0,0)", height=300,
            )
            st.plotly_chart(fig, width="stretch", key="alert_bar")

    # Active Alerts
    st.markdown("### 🔴 Active Alerts")
    active = alert_system.get_active_alerts()

    if active:
        for alert in sorted(active, key=lambda x: x.get("timestamp",""), reverse=True):
            cls = "alert-critical" if alert["priority"] == "CRITICAL" else "alert-warning" if alert["priority"] == "WARNING" else "alert-info"
            sc = SEVERITY_COLORS.get(alert.get("severity","Medium"), "#f39c12")

            st.markdown(f"""
            <div class="{cls}">
                <strong>{alert['icon']} {alert['priority']} — {alert['id']}</strong>
                <span style="float:right;color:#6b8299;font-size:0.8rem;">{alert['timestamp'][:19]}</span><br>
                <span style="color:#00d4ff;font-weight:600;">{alert.get('pollution_type','N/A')}</span>
                <span style="color:#6b8299;"> | </span>
                <span style="color:{sc};">Severity: {alert.get('severity','N/A')}</span>
                <span style="color:#6b8299;"> | </span>
                <span style="color:#8ba4c4;">Confidence: {alert.get('confidence',0):.1%}</span>
                <span style="color:#6b8299;"> | </span>
                <span style="color:#4a6a8a;">📍 {alert.get('location','N/A')}</span>
                <p style="color:#8ba4c4;margin-top:0.5rem;font-size:0.9rem;">{alert.get('message','')}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-info">
            <strong>✅ No Active Alerts</strong><br>
            <span style="color:#8ba4c4;">All monitored water bodies are within safe parameters.
            Upload and analyze images to trigger the early warning system.</span>
        </div>
        """, unsafe_allow_html=True)

    # Recent Alerts History
    st.markdown("### 📜 Alert History")
    recent = alert_system.get_recent_alerts(20)

    if recent:
        for alert in recent:
            status_icon = "🔴" if alert.get("status") == "active" else "✅"
            st.markdown(f"""
            <div class="result-card" style="margin-bottom:0.4rem;padding:0.6rem 1rem;">
                {status_icon} <strong style="color:#00d4ff;">{alert.get('pollution_type','N/A')}</strong>
                — <span style="color:{SEVERITY_COLORS.get(alert.get('severity','Medium'),'#f39c12')};">{alert.get('severity','N/A')}</span>
                — <span style="color:#6b8299;">{alert.get('priority','N/A')}</span>
                <span style="float:right;color:#4a6a8a;font-size:0.75rem;">{alert.get('timestamp','')[:19]}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No alert history available.")

    # Controls
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ Clear All Alerts", type="secondary", key="clear_alerts"):
            alert_system.clear_all_alerts()
            st.success("All alerts cleared!")
            st.rerun()
