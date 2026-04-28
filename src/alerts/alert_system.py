"""
AquaShield AI - Early Warning Alert System
Generates and manages pollution alerts based on detection results.
"""

import json
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import ALERT_THRESHOLDS, SEVERITY_COLORS, BASE_DIR


class AlertSystem:
    """Early Warning Alert System for water pollution events."""

    def __init__(self):
        self.alerts = []
        self.alert_log_path = BASE_DIR / "logs" / "alerts.json"
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._load_alerts()

    def _load_alerts(self):
        """Load existing alerts from log file."""
        if self.alert_log_path.exists():
            try:
                with open(self.alert_log_path, "r") as f:
                    self.alerts = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                self.alerts = []

    def _save_alerts(self):
        """Save alerts to log file."""
        with open(self.alert_log_path, "w") as f:
            json.dump(self.alerts, f, indent=2, default=str)

    def generate_alert(
        self,
        pollution_class: str,
        severity: str,
        confidence: float,
        severity_score: float,
        location: str = "Unknown",
        gemma_alert: str = "",
        image_path: str = "",
    ) -> dict:
        """Generate an alert based on detection results."""
        threshold_config = ALERT_THRESHOLDS.get(
            pollution_class, {"alert": True, "level": "warning"}
        )

        # Determine if alert should be triggered
        should_alert = threshold_config["alert"]

        # Override: always alert for High severity
        if severity == "High":
            should_alert = True

        if not should_alert:
            return {"triggered": False, "reason": "Below alert threshold"}

        # Determine alert priority
        if severity == "High" or threshold_config["level"] == "critical":
            priority = "CRITICAL"
            icon = "🔴"
        elif severity == "Medium" or threshold_config["level"] == "warning":
            priority = "WARNING"
            icon = "🟡"
        else:
            priority = "ADVISORY"
            icon = "🟢"

        # Build alert
        alert = {
            "id": f"AQ-{datetime.now().strftime('%Y%m%d%H%M%S')}-{len(self.alerts) + 1:04d}",
            "timestamp": datetime.now().isoformat(),
            "priority": priority,
            "icon": icon,
            "pollution_type": pollution_class,
            "severity": severity,
            "severity_score": severity_score,
            "confidence": confidence,
            "location": location,
            "image_path": image_path,
            "gemma_analysis": gemma_alert,
            "status": "active",
            "triggered": True,
            "color": SEVERITY_COLORS.get(severity, "#f39c12"),
            "message": self._build_alert_message(
                pollution_class, severity, confidence, location, priority
            ),
        }

        self.alerts.append(alert)
        self._save_alerts()

        return alert

    def _build_alert_message(
        self,
        pollution_class: str,
        severity: str,
        confidence: float,
        location: str,
        priority: str,
    ) -> str:
        """Build human-readable alert message."""
        action_map = {
            "CRITICAL": "Immediate action required. Deploy response team immediately.",
            "WARNING": "Increased monitoring needed. Investigate pollution source.",
            "ADVISORY": "Continue monitoring. Schedule inspection if levels persist.",
        }

        return (
            f"{priority}: {pollution_class} detected at {location}. "
            f"Severity: {severity} ({confidence:.1%} confidence). "
            f"{action_map.get(priority, 'Monitor situation.')}"
        )

    def get_active_alerts(self) -> list:
        """Get all active (unresolved) alerts."""
        return [a for a in self.alerts if a.get("status") == "active"]

    def get_recent_alerts(self, count: int = 10) -> list:
        """Get most recent alerts."""
        return sorted(
            self.alerts, key=lambda x: x.get("timestamp", ""), reverse=True
        )[:count]

    def resolve_alert(self, alert_id: str) -> bool:
        """Mark an alert as resolved."""
        for alert in self.alerts:
            if alert["id"] == alert_id:
                alert["status"] = "resolved"
                alert["resolved_at"] = datetime.now().isoformat()
                self._save_alerts()
                return True
        return False

    def get_alert_stats(self) -> dict:
        """Get alert statistics summary."""
        if not self.alerts:
            return {
                "total": 0,
                "active": 0,
                "resolved": 0,
                "critical": 0,
                "warning": 0,
                "advisory": 0,
                "by_type": {},
            }

        active = [a for a in self.alerts if a.get("status") == "active"]
        resolved = [a for a in self.alerts if a.get("status") == "resolved"]

        by_type = {}
        for alert in self.alerts:
            ptype = alert.get("pollution_type", "Unknown")
            by_type[ptype] = by_type.get(ptype, 0) + 1

        return {
            "total": len(self.alerts),
            "active": len(active),
            "resolved": len(resolved),
            "critical": len([a for a in self.alerts if a.get("priority") == "CRITICAL"]),
            "warning": len([a for a in self.alerts if a.get("priority") == "WARNING"]),
            "advisory": len([a for a in self.alerts if a.get("priority") == "ADVISORY"]),
            "by_type": by_type,
        }

    def clear_all_alerts(self):
        """Clear all alerts (for testing)."""
        self.alerts = []
        self._save_alerts()
