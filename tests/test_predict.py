import numpy as np


def test_predict_output_keys(monkeypatch):
    import src.predict as predict

    class DummyModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 224, 224, 3)
            return np.array([[0.05, 0.05, 0.80, 0.05, 0.05]], dtype=np.float32)

    monkeypatch.setattr(predict, "_load", lambda: None)
    monkeypatch.setattr(predict, "_model", DummyModel())
    monkeypatch.setattr(
        predict,
        "_labels",
        {
            0: "clean_water",
            1: "algal_bloom",
            2: "oil_spill",
            3: "sewage",
            4: "industrial_waste",
        },
    )
    monkeypatch.setattr(
        predict,
        "load_from_bytes",
        lambda _image_bytes: np.zeros((224, 224, 3), dtype=np.float32),
    )

    result = predict.predict_from_bytes(b"demo-image")

    assert set(result) == {"label", "confidence", "severity", "all_probs", "is_polluted"}
    assert result["label"] == "oil_spill"
    assert result["severity"] == "High"
    assert result["is_polluted"] is True
    assert set(result["all_probs"]) == {
        "clean_water",
        "algal_bloom",
        "oil_spill",
        "sewage",
        "industrial_waste",
    }


def test_severity_logic():
    from src.predict import _get_severity

    assert _get_severity("clean_water", 0.95) == "None"
    assert _get_severity("oil_spill", 0.80) == "High"
    assert _get_severity("algal_bloom", 0.60) == "Medium"
    assert _get_severity("industrial_waste", 0.40) == "Low"
