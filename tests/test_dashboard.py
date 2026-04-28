import importlib

import pytest


class FakeBlock:
    def __init__(self, parent):
        self.parent = parent

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __getattr__(self, name):
        return getattr(self.parent, name)


class FakeUpload:
    def __init__(self, data: bytes, name: str = "upload.png"):
        self._data = data
        self.name = name

    def read(self):
        return self._data


class FakeStreamlit:
    def __init__(self, uploaded=None, location="Demo Lake", use_gemma=False):
        self._uploaded = uploaded
        self._location = location
        self._use_gemma = use_gemma
        self.sidebar = FakeBlock(self)
        self.session_state = {}
        self.infos = []
        self.warnings = []
        self.errors = []
        self.downloads = []
        self.metrics = []
        self.markdowns = []

    def set_page_config(self, **kwargs):
        return None

    def markdown(self, body, unsafe_allow_html=False):
        self.markdowns.append(body)

    def text_input(self, label, placeholder=None):
        return self._location

    def toggle(self, label, value=False, help=None):
        return self._use_gemma

    def file_uploader(self, label, type=None, help=None):
        return self._uploaded

    def columns(self, spec, gap=None):
        count = len(spec) if isinstance(spec, (list, tuple)) else spec
        return [FakeBlock(self) for _ in range(count)]

    def image(self, *args, **kwargs):
        return None

    def info(self, message):
        self.infos.append(message)

    def warning(self, message):
        self.warnings.append(message)

    def error(self, message):
        self.errors.append(message)

    def metric(self, label, value):
        self.metrics.append((label, value))

    def download_button(self, label, data, file_name, mime):
        self.downloads.append((label, file_name, mime, data))

    def spinner(self, text):
        return FakeBlock(self)


@pytest.fixture
def app_module():
    pytest.importorskip("streamlit")
    return importlib.import_module("dashboard.app")


def test_dashboard_no_upload(app_module, monkeypatch):
    fake_st = FakeStreamlit(uploaded=None)
    monkeypatch.setattr(app_module, "st", fake_st)
    monkeypatch.setattr(app_module, "is_database_configured", lambda: False)
    app_module.main()
    assert any("Upload a satellite or water body image" in message for message in fake_st.infos)


def test_dashboard_upload_before_training(app_module, monkeypatch):
    fake_st = FakeStreamlit(uploaded=FakeUpload(b"fake"), use_gemma=False)
    monkeypatch.setattr(app_module, "st", fake_st)
    monkeypatch.setattr(app_module, "is_database_configured", lambda: False)
    monkeypatch.setattr(app_module.Image, "open", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        app_module,
        "predict_from_bytes",
        lambda _image_bytes: (_ for _ in ()).throw(FileNotFoundError("Model missing")),
    )

    app_module.main()

    assert fake_st.errors
    assert "Train the canonical model first" in fake_st.errors[0]


def test_dashboard_gemma_disabled_uses_fallback(app_module, monkeypatch):
    fake_st = FakeStreamlit(uploaded=FakeUpload(b"fake"), use_gemma=False)
    monkeypatch.setattr(app_module, "st", fake_st)
    monkeypatch.setattr(app_module, "is_database_configured", lambda: False)
    monkeypatch.setattr(app_module.Image, "open", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        app_module,
        "predict_from_bytes",
        lambda _image_bytes: {
            "label": "oil_spill",
            "confidence": 92.3,
            "severity": "High",
            "all_probs": {
                "clean_water": 1.0,
                "algal_bloom": 2.0,
                "oil_spill": 92.3,
                "sewage": 3.0,
                "industrial_waste": 1.7,
            },
            "is_polluted": True,
        },
    )
    monkeypatch.setattr(app_module, "plot_probabilities", lambda _probs: b"plot")
    monkeypatch.setattr(
        app_module,
        "generate_alert",
        lambda _result, _location: type(
            "Alert",
            (),
            {
                "level": "RED",
                "title": "Critical",
                "message": "Take action",
                "actions": ["Action 1"],
                "timestamp": "2026-04-28 10:00:00",
                "color": "#dc3545",
                "icon": "CRITICAL",
            },
        )(),
    )
    monkeypatch.setattr(
        app_module,
        "generate_analysis_details",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("Should not call Gemma")),
    )
    monkeypatch.setattr(
        app_module,
        "generate_analysis_details",
        lambda *_args, **_kwargs: {"report": "fallback report", "source": "fallback", "model_id": None, "error": None},
    )

    app_module.main()

    assert any("Gemma is disabled" in message for message in fake_st.infos)
    assert len(fake_st.downloads) == 1


def test_dashboard_gemma_enabled_falls_back_cleanly(app_module, monkeypatch):
    fake_st = FakeStreamlit(uploaded=FakeUpload(b"fake"), use_gemma=True)
    monkeypatch.setattr(app_module, "st", fake_st)
    monkeypatch.setattr(app_module, "is_database_configured", lambda: False)
    monkeypatch.setattr(app_module.Image, "open", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        app_module,
        "predict_from_bytes",
        lambda _image_bytes: {
            "label": "sewage",
            "confidence": 84.1,
            "severity": "Medium",
            "all_probs": {
                "clean_water": 3.0,
                "algal_bloom": 4.0,
                "oil_spill": 5.0,
                "sewage": 84.1,
                "industrial_waste": 3.9,
            },
            "is_polluted": True,
        },
    )
    monkeypatch.setattr(app_module, "plot_probabilities", lambda _probs: b"plot")
    monkeypatch.setattr(
        app_module,
        "generate_alert",
        lambda _result, _location: type(
            "Alert",
            (),
            {
                "level": "ORANGE",
                "title": "Warning",
                "message": "Investigate quickly",
                "actions": ["Action 1"],
                "timestamp": "2026-04-28 10:00:00",
                "color": "#fd7e14",
                "icon": "WARN",
            },
        )(),
    )
    monkeypatch.setattr(
        app_module,
        "generate_analysis_details",
        lambda *_args, **_kwargs: {
            "report": "fallback report",
            "source": "fallback",
            "model_id": None,
            "error": "Ollama unavailable",
        },
    )

    app_module.main()

    assert fake_st.warnings
    assert len(fake_st.downloads) == 1


def test_dashboard_saves_to_database_when_configured(app_module, monkeypatch):
    fake_st = FakeStreamlit(uploaded=FakeUpload(b"fake"), use_gemma=False)
    saved = {}
    monkeypatch.setattr(app_module, "st", fake_st)
    monkeypatch.setattr(app_module, "is_database_configured", lambda: True)
    monkeypatch.setattr(app_module, "init_database", lambda: None)
    monkeypatch.setattr(app_module.Image, "open", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        app_module,
        "predict_from_bytes",
        lambda _image_bytes: {
            "label": "oil_spill",
            "confidence": 92.3,
            "severity": "High",
            "all_probs": {
                "clean_water": 1.0,
                "algal_bloom": 2.0,
                "oil_spill": 92.3,
                "sewage": 3.0,
                "industrial_waste": 1.7,
            },
            "is_polluted": True,
        },
    )
    monkeypatch.setattr(app_module, "plot_probabilities", lambda _probs: b"plot")
    monkeypatch.setattr(
        app_module,
        "generate_alert",
        lambda _result, _location: type(
            "Alert",
            (),
            {
                "level": "RED",
                "title": "Critical",
                "message": "Take action",
                "actions": ["Action 1"],
                "timestamp": "2026-04-28 10:00:00",
                "color": "#dc3545",
                "icon": "CRITICAL",
            },
        )(),
    )
    monkeypatch.setattr(
        app_module,
        "generate_analysis_details",
        lambda *_args, **_kwargs: {
            "report": "fallback report",
            "source": "fallback",
            "model_id": None,
            "error": None,
        },
    )
    monkeypatch.setattr(
        app_module,
        "save_analysis_record",
        lambda **kwargs: saved.setdefault("payload", kwargs) or "record-123",
    )
    monkeypatch.setattr(app_module, "list_recent_analysis_records", lambda limit=5: [])

    app_module.main()

    assert "payload" in saved
    assert saved["payload"]["location"] == "Demo Lake"
    assert saved["payload"]["prediction"]["label"] == "oil_spill"
