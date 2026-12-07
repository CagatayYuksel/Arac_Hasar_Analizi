import pytest


@pytest.fixture
def train_kwargs(tmp_path, monkeypatch):
    """Eğiticiye giden ayarları yakalar; başlangıç ağırlığı "model" anahtarındadır.

    Gerçek eğitim dakikalar sürdüğü için yalnızca YOLO sınıfı sahtesiyle değiştirilir.
    """
    received = {}

    class FakeYOLO:
        def __init__(self, weights):
            received["model"] = weights

        def train(self, **kwargs):
            received.update(kwargs)
            self.trainer = type("Trainer", (), {"best": tmp_path / "best.pt"})()

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    return received
