"""
AquaShield AI - Dashboard Overview Page
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np, pandas as pd
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import CLASS_LABELS, SEVERITY_COLORS
from src.alerts.alert_system import AlertSystem


def _demo_data():
    np.random.seed(42)
    dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
    rows = []
    for d in dates:
        for l in CLASS_LABELS:
            rows.append({"date": d, "type": l,
                         "count": np.random.poisson(15 if l == "Clean Water" else 3),
                         "severity": np.random.uniform(.1, .9),
                         "confidence": np.random.uniform(.6, .98)})
    return pd.DataFrame(rows)


def render_dashboard_page():
    df = _demo_data()
    a = AlertSystem()
    s = a.get_alert_stats()
    h = st.session_state.get("prediction_history", [])

    st.markdown("### 📊 System Overview")
    c1, c2, c3, c4 = st.columns(4)
    for c, val, lab in [(c1, str(len(h)), "Total Scans"),
                        (c2, str(s.get("active", 0)), "Active Alerts"),
                        (c3, str(len([x for x in h if x.get("pollution_class") != "Clean Water"])), "Pollution Events"),
                        (c4, f'{np.mean([x.get("confidence",0) for x in h]):.0%}' if h else "N/A", "Avg Confidence")]:
        c.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div><div class="metric-label">{lab}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    col1, col2 = st.columns(2)
    colors = {"Clean Water":"#2ecc71","Algal Bloom":"#27ae60","Oil Spill":"#2c3e50","Sewage":"#8e44ad","Industrial Waste":"#e74c3c"}

    # Timeline
    fig1 = go.Figure()
    for l in CLASS_LABELS:
        ld = df[df["type"] == l]
        fig1.add_trace(go.Scatter(x=ld["date"], y=ld["count"], name=l, mode="lines+markers",
                                  line=dict(color=colors.get(l), width=2), marker=dict(size=5)))
    fig1.update_layout(title=dict(text="Detection Trends (30 Days)", font=dict(color="#00d4ff", size=16)),
                       xaxis=dict(color="#6b8299", gridcolor="rgba(255,255,255,0.05)"),
                       yaxis=dict(color="#6b8299", gridcolor="rgba(255,255,255,0.05)"),
                       plot_bgcolor="rgba(15,25,35,0.8)", paper_bgcolor="rgba(0,0,0,0)",
                       legend=dict(font=dict(color="#8ba4c4")), height=400)
    col1.plotly_chart(fig1, width="stretch", key="tl")

    # Pie
    totals = df.groupby("type")["count"].sum().reset_index()
    fig2 = go.Figure(go.Pie(labels=totals["type"], values=totals["count"],
                            marker=dict(colors=list(colors.values()), line=dict(color="rgba(0,0,0,0.3)", width=2)),
                            textinfo="percent+label", textfont=dict(color="white", size=12), hole=.45))
    fig2.update_layout(title=dict(text="Pollution Distribution", font=dict(color="#00d4ff", size=16)),
                       plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       legend=dict(font=dict(color="#8ba4c4")), height=400)
    col2.plotly_chart(fig2, width="stretch", key="pie")

    # Heatmap
    pivot = df.pivot_table(index="type", columns=df["date"].dt.strftime("%m/%d"), values="severity", aggfunc="mean")
    fig3 = go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index,
                                colorscale=[[0,"#0a1628"],[.3,"#2ecc71"],[.6,"#f39c12"],[1,"#e74c3c"]]))
    fig3.update_layout(title=dict(text="Severity Heatmap", font=dict(color="#00d4ff", size=16)),
                       xaxis=dict(color="#6b8299", tickangle=45), yaxis=dict(color="#8ba4c4"),
                       plot_bgcolor="rgba(15,25,35,0.8)", paper_bgcolor="rgba(0,0,0,0)", height=350)
    st.plotly_chart(fig3, width="stretch", key="hm")

    # History
    st.markdown("### 📜 Recent Analysis History")
    if h:
        for row in sorted(h, key=lambda x: x.get("timestamp",""), reverse=True)[:15]:
            sc = SEVERITY_COLORS.get(row.get("severity","Medium"), "#f39c12")
            st.markdown(f'<div class="result-card" style="margin-bottom:0.5rem;padding:0.8rem 1.2rem;">'
                        f'<span style="color:{sc};font-weight:700;">●</span> '
                        f'<strong style="color:#00d4ff;">{row.get("pollution_class","N/A")}</strong> | '
                        f'<span style="color:{sc};">{row.get("severity","N/A")}</span> | '
                        f'<span style="color:#8ba4c4;">{row.get("confidence",0):.1%}</span> | '
                        f'<span style="color:#4a6a8a;">📍 {row.get("location","N/A")}</span>'
                        f'</div>', unsafe_allow_html=True)
    else:
        st.info("No analysis history yet. Upload an image in the Analysis tab to get started.")
