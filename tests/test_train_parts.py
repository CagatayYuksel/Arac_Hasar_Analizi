from pathlib import Path

import pytest
import yaml

from hasar.train_parts import resolve_data_yaml, train_parts

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_resolve_data_yaml_makes_path_absolute(tmp_path):
    cfg_dir = tmp_path / "cfg dir"  # boşluklu yol
    cfg_dir.mkdir()
    original = cfg_dir / "d.yaml"
    original.write_text(
        "path: ../data/x\ntrain: images/train\nval: images/val\nnames:\n  0: a\n",
        encoding="utf-8",
    )
    resolved = resolve_data_yaml(original, tmp_path / "out")
    cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    assert Path(cfg["path"]).is_absolute()
    assert Path(cfg["path"]) == (tmp_path / "data" / "x").resolve()
    assert cfg["train"] == "images/train"
    assert cfg["names"] == {0: "a"}
    assert "path: ../data/x" in original.read_text(encoding="utf-8")  # orijinal değişmedi


@pytest.fixture
def train_kwargs(tmp_path, monkeypatch):
    """Eğiticiye giden ayarları yakalar.

    Gerçek eğitim dakikalar sürdüğü için yalnızca YOLO sınıfı sahtesiyle değiştirilir.
    """
    received = {}

    class FakeYOLO:
        def __init__(self, weights):
            pass

        def train(self, **kwargs):
            received.update(kwargs)
            self.trainer = type("Trainer", (), {"best": tmp_path / "best.pt"})()

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    return received


def test_train_parts_disables_horizontal_flip_by_default(tmp_path, train_kwargs):
    # Aynalama sağ/sol sınıf adlarını değiştirmediği için bu veri setinde kapalı olmalı.
    train_parts(REPO_ROOT / "configs" / "parts.yaml", project=tmp_path)
    assert train_kwargs["fliplr"] == 0.0


def test_train_parts_passes_fliplr_and_name_to_trainer(tmp_path, train_kwargs):
    train_parts(
        REPO_ROOT / "configs" / "parts.yaml",
        project=tmp_path,
        fliplr=0.5,
        name="deneme",
    )
    assert train_kwargs["fliplr"] == 0.5
    assert train_kwargs["name"] == "deneme"


@pytest.mark.slow
def test_train_parts_smoke(tmp_path):
    data_yaml = REPO_ROOT / "configs" / "parts.yaml"
    if not (REPO_ROOT / "data" / "carparts-seg-resplit").exists():
        pytest.skip("yeniden bölünmüş veri seti yok")
    best = train_parts(
        data_yaml, epochs=1, imgsz=320, device="cpu", fraction=0.01, project=tmp_path
    )
    assert best.exists()
    assert best.suffix == ".pt"
