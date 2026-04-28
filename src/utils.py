from __future__ import annotations

from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

CLASS_DISPLAY = {
    "clean_water": "Clean Water",
    "algal_bloom": "Algal Bloom",
    "oil_spill": "Oil Spill",
    "sewage": "Sewage",
    "industrial_waste": "Industrial Waste",
}

CLASS_ICONS = {
    "clean_water": "🌊",
    "algal_bloom": "🦠",
    "oil_spill": "🛢️",
    "sewage": "💧",
    "industrial_waste": "🏭",
}

SEVERITY_COLORS = {
    "None": "#28a745",
    "Low": "#ffc107",
    "Medium": "#fd7e14",
    "High": "#dc3545",
}


def plot_probabilities(all_probs: dict) -> bytes:
    """Return a horizontal matplotlib bar chart as PNG bytes."""
    labels = [CLASS_DISPLAY.get(label, label) for label in all_probs]
    values = list(all_probs.values())
    colors = ["#28a745" if label == "Clean Water" else "#dc3545" for label in labels]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", fontsize=10)
    ax.set_title("Pollution Classification Probabilities", fontsize=12, fontweight="bold")

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    buffer = BytesIO()
    plt.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer.read()


def severity_gauge_html(severity: str) -> str:
    """Return a simple HTML severity gauge."""
    levels = ["None", "Low", "Medium", "High"]
    index = levels.index(severity) if severity in levels else 0
    percentage = [0, 33, 66, 100][index]
    color = SEVERITY_COLORS.get(severity, "#28a745")
    return f"""
    <div style='background:#e0e0e0;border-radius:10px;height:24px;width:100%;'>
        <div style='background:{color};width:{percentage}%;height:24px;border-radius:10px;
                    display:flex;align-items:center;justify-content:center;
                    color:white;font-weight:bold;font-size:13px;'>
            {severity} ({percentage}%)
        </div>
    </div>
    """
