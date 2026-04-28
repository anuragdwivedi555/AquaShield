def test_fallback_report_no_crash():
    from src.gemma_analysis import generate_fallback_report

    result = {
        "label": "oil_spill",
        "severity": "High",
        "confidence": 88.0,
        "is_polluted": True,
    }
    report = generate_fallback_report(result)
    assert len(report) > 50
    assert "RISK LEVEL" in report


def test_generate_analysis_falls_back_when_model_unavailable(monkeypatch):
    import src.gemma_analysis as gemma_analysis

    monkeypatch.setattr(
        gemma_analysis,
        "get_gemma_backend",
        lambda: "ollama",
    )
    monkeypatch.setattr(
        gemma_analysis,
        "_call_ollama",
        lambda _prompt: (_ for _ in ()).throw(RuntimeError("Ollama unavailable")),
    )
    prediction = {
        "label": "sewage",
        "severity": "Medium",
        "confidence": 77.5,
        "is_polluted": True,
    }
    report = gemma_analysis.generate_analysis(prediction, "Demo River")
    assert "RISK LEVEL" in report


def test_generate_analysis_uses_ollama_when_available(monkeypatch):
    import src.gemma_analysis as gemma_analysis

    monkeypatch.setattr(gemma_analysis, "get_gemma_backend", lambda: "ollama")
    monkeypatch.setattr(gemma_analysis, "_call_ollama", lambda _prompt: "OLLAMA REPORT")

    details = gemma_analysis.generate_analysis_details(
        {
            "label": "oil_spill",
            "severity": "High",
            "confidence": 88.0,
            "is_polluted": True,
        },
        "Demo Lake",
    )

    assert details["report"] == "OLLAMA REPORT"
    assert details["source"] == "ollama"


def test_alert_generation():
    from src.alert_system import generate_alert

    result = {
        "label": "industrial_waste",
        "confidence": 91.0,
        "severity": "High",
        "is_polluted": True,
    }
    alert = generate_alert(result, "Mumbai Industrial Zone")
    assert alert.level == "RED"
    assert len(alert.actions) > 0
