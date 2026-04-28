import pickle
from pathlib import Path

import numpy as np


class DummyGenerator:
    def __init__(self):
        self.class_indices = {
            "clean_water": 0,
            "algal_bloom": 1,
            "oil_spill": 2,
            "sewage": 3,
            "industrial_waste": 4,
        }
        self.classes = np.array([0, 1, 2, 3, 4], dtype=np.int32)


class DummyHistory:
    history = {"accuracy": [0.8], "val_accuracy": [0.75]}


class DummyModel:
    def __init__(self):
        self.saved_path = None

    def compile(self, optimizer=None, loss=None, metrics=None):
        self.compile_args = (optimizer, loss, metrics)

    def summary(self):
        return None

    def fit(self, train_gen, validation_data=None, epochs=None, callbacks=None, class_weight=None):
        self.fit_args = {
            "epochs": epochs,
            "callbacks": callbacks,
            "class_weight": class_weight,
        }
        return DummyHistory()

    def save(self, path):
        self.saved_path = Path(path)
        self.saved_path.write_text("dummy model artifact")


class DummyCallback:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class DummyTF:
    class keras:
        class optimizers:
            @staticmethod
            def Adam(learning_rate):
                return {"learning_rate": learning_rate}


def test_train_smoke(monkeypatch, tmp_path):
    import src.train as train_module

    model_path = tmp_path / "models" / "aquashield_efficientnet.h5"
    label_path = tmp_path / "models" / "label_encoder.pkl"

    monkeypatch.setattr(train_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(train_module, "LABEL_PATH", label_path)
    monkeypatch.setattr(train_module, "get_generators", lambda: (DummyGenerator(), DummyGenerator()))
    monkeypatch.setattr(train_module, "build_model", lambda _count: DummyModel())
    monkeypatch.setattr(
        train_module,
        "_require_training_stack",
        lambda: (
            DummyTF,
            None,
            None,
            None,
            None,
            DummyCallback,
            DummyCallback,
            DummyCallback,
        ),
    )

    history = train_module.train()

    assert model_path.exists()
    assert label_path.exists()
    with open(label_path, "rb") as file_obj:
        labels = pickle.load(file_obj)
    assert labels["oil_spill"] == 2
    assert history.history["accuracy"] == [0.8]
