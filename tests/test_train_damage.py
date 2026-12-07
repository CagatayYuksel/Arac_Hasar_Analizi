from pathlib import Path

import yaml

from hasar.train_damage import train_damage

DAMAGE_YAML = Path(__file__).resolve().parent.parent / "configs" / "damage.yaml"


def test_damage_training_uses_horizontal_flip(tmp_path, train_kwargs):
    # Hasar sınıflarında sağ/sol yok; aynalama güvenli bir veri artırımıdır.
    train_damage(DAMAGE_YAML, project=tmp_path)
    assert train_kwargs["fliplr"] == 0.5
    assert train_kwargs["name"] == "damage"


def test_damage_training_passes_weights_batch_and_size(tmp_path, train_kwargs):
    train_damage(DAMAGE_YAML, project=tmp_path, weights="yolo11s-seg.pt", batch=8, imgsz=1024)
    assert train_kwargs["model"] == "yolo11s-seg.pt"
    assert train_kwargs["batch"] == 8
    assert train_kwargs["imgsz"] == 1024


def test_damage_config_lists_the_six_classes():
    names = yaml.safe_load(DAMAGE_YAML.read_text(encoding="utf-8"))["names"]
    assert [names[i] for i in range(len(names))] == [
        "dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat",
    ]
