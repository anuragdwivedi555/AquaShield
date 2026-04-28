from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

AlertLevel = Literal["GREEN", "YELLOW", "ORANGE", "RED"]


@dataclass
class Alert:
    level: AlertLevel
    title: str
    message: str
    actions: list[str]
    timestamp: str
    color: str
    icon: str


def generate_alert(prediction: dict, location: str = "Unknown") -> Alert:
    label = prediction["label"]
    severity = prediction["severity"]
    confidence = prediction["confidence"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if label == "clean_water":
        return Alert(
            level="GREEN",
            color="#28a745",
            icon="OK",
            title="No Pollution Detected",
            message=f"Water quality is normal at {location}. No immediate action required.",
            actions=["Continue routine monitoring", "Log this reading for trend analysis"],
            timestamp=timestamp,
        )

    readable_label = label.replace("_", " ").title()

    if severity == "Low":
        return Alert(
            level="YELLOW",
            color="#ffc107",
            icon="ALERT",
            title=f"Low-Level Pollution Detected - {readable_label}",
            message=(
                f"Low-severity {label.replace('_', ' ')} detected at {location} "
                f"with {confidence}% confidence. Monitor closely."
            ),
            actions=[
                "Increase monitoring frequency",
                "Collect water samples for lab analysis",
                "Notify the local environmental officer",
            ],
            timestamp=timestamp,
        )

    if severity == "Medium":
        return Alert(
            level="ORANGE",
            color="#fd7e14",
            icon="WARN",
            title=f"Medium Alert - {readable_label} at {location}",
            message=(
                f"Medium-severity pollution ({label.replace('_', ' ')}) detected "
                f"with {confidence}% confidence. Immediate attention is required."
            ),
            actions=[
                "Issue an advisory to downstream communities",
                "Dispatch a field inspection team within 24 hours",
                "Restrict water body access for recreation and fishing",
                "Report to the pollution control board",
            ],
            timestamp=timestamp,
        )

    return Alert(
        level="RED",
        color="#dc3545",
        icon="CRITICAL",
        title=f"Critical Alert - Severe {readable_label} Detected",
        message=(
            f"Critical: high-severity {label.replace('_', ' ')} detected at {location} "
            f"with {confidence}% confidence. Emergency response is required now."
        ),
        actions=[
            "Shut down water intake from this source immediately",
            "Call the emergency environmental response hotline",
            "Issue a public health emergency advisory",
            "Deploy containment and cleanup teams within 2 hours",
            "File an incident report with the environmental authority",
        ],
        timestamp=timestamp,
    )
