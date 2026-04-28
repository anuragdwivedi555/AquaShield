"""
AquaShield AI - Location-Based Monitoring Page
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np, pandas as pd
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import CLASS_LABELS, SEVERITY_COLORS

DEMO_LOCATIONS = [
    {"name": "Lake Erie, Ohio", "lat": 41.68, "lon": -81.38, "type": "Algal Bloom", "severity": "High", "score": 0.82},
    {"name": "Gulf of Mexico", "lat": 28.50, "lon": -89.50, "type": "Oil Spill", "severity": "High", "score": 0.91},
    {"name": "Ganges River, Varanasi", "lat": 25.32, "lon": 83.00, "type": "Sewage", "severity": "Medium", "score": 0.65},
    {"name": "Yamuna River, Delhi", "lat": 28.63, "lon": 77.23, "type": "Industrial Waste", "severity": "High", "score": 0.88},
    {"name": "Lake Baikal, Russia", "lat": 53.56, "lon": 108.16, "type": "Clean Water", "severity": "Low", "score": 0.12},
    {"name": "Thames River, London", "lat": 51.50, "lon": -0.08, "type": "Sewage", "severity": "Low", "score": 0.35},
    {"name": "Chesapeake Bay, USA", "lat": 37.80, "lon": -76.07, "type": "Algal Bloom", "severity": "Medium", "score": 0.55},
    {"name": "Pearl River Delta, China", "lat": 22.77, "lon": 113.63, "type": "Industrial Waste", "severity": "High", "score": 0.85},
]


def render_monitoring_page():
    st.markdown("### 🗺️ Location-Based Water Body Monitoring")
    st.markdown("Monitor water bodies worldwide with satellite-based pollution detection.")

    # Map
    df = pd.DataFrame(DEMO_LOCATIONS)
    color_map = {"Clean Water": "#2ecc71", "Algal Bloom": "#f1c40f", "Oil Spill": "#2c3e50",
                 "Sewage": "#8e44ad", "Industrial Waste": "#e74c3c"}
    size_map = {"Low": 12, "Medium": 18, "High": 26}

    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Scattergeo(
            lat=[row["lat"]], lon=[row["lon"]],
            text=f"{row['name']}<br>{row['type']} ({row['severity']})",
            marker=dict(size=size_map.get(row["severity"], 15),
                        color=color_map.get(row["type"], "#3498db"),
                        line=dict(width=1, color="white"), opacity=0.85),
            name=row["name"], showlegend=False,
        ))

    fig.update_layout(
        geo=dict(showframe=False, showcoastlines=True, coastlinecolor="#1a3a5c",
                 showland=True, landcolor="#0a1628", showocean=True, oceancolor="#0d1f36",
                 showlakes=True, lakecolor="#162436", showcountries=True, countrycolor="#1a3a5c",
                 projection_type="natural earth"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=500, margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig, width="stretch", key="map")

    # Location cards
    st.markdown("### 📍 Monitored Locations")
    cols = st.columns(2)
    for i, loc in enumerate(DEMO_LOCATIONS):
        sc = SEVERITY_COLORS.get(loc["severity"], "#f39c12")
        with cols[i % 2]:
            st.markdown(f"""
            <div class="result-card" style="margin-bottom:0.8rem;">
                <strong style="color:#00d4ff;font-size:1rem;">{loc['name']}</strong><br>
                <span style="color:{sc};font-weight:700;">● {loc['type']}</span>
                <span style="color:#6b8299;"> | </span>
                <span style="color:{sc};">Severity: {loc['severity']}</span>
                <span style="color:#6b8299;"> | </span>
                <span style="color:#8ba4c4;">Score: {loc['score']:.2f}</span>
                <div style="background:#1a2a3a;border-radius:8px;height:8px;margin-top:0.5rem;overflow:hidden;">
                    <div style="width:{loc['score']*100}%;height:100%;background:{sc};border-radius:8px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Data Sources
    st.markdown("### 🛰️ Supported Data Sources")
    src_cols = st.columns(5)
    sources = [("Kaggle", "📦"), ("NASA EarthData", "🚀"), ("USGS Landsat", "🛰️"),
               ("Sentinel-2", "🌍"), ("Google Earth Engine", "🗺️")]
    for col, (name, icon) in zip(src_cols, sources):
        col.markdown(f"""
        <div class="metric-card" style="padding:1rem;">
            <div style="font-size:1.8rem;">{icon}</div>
            <div class="metric-label" style="margin-top:0.5rem;">{name}</div>
        </div>
        """, unsafe_allow_html=True)
