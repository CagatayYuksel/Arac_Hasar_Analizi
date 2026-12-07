"""Hasar segmentasyon modeli eğitimi.

Kullanım:
    python -m hasar.train_damage [--imgsz 1024 --batch 8 --name damage-1024]
"""
import argparse
from pathlib import Path

from hasar.train_parts import train_parts


def train_damage(
    data_yaml: Path,
    name: str = "damage",
    imgsz: int = 640,
    batch: int = 16,
    weights: str = "yolo11n-seg.pt",
    device: str = "0",
    epochs: int = 50,
    project: Path = Path("runs"),
) -> Path:
    """Parça eğitimiyle aynı akışı kullanır; en iyi ağırlık dosyasının yolunu döndürür.

    Hasar sınıflarında sağ/sol ayrımı olmadığı için yatay aynalama açık (0,5).
    """
    return train_parts(
        data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        project=project,
        fliplr=0.5,
        name=name,
        weights=weights,
        batch=batch,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hasar modeli eğitimi")
    parser.add_argument("--data", type=Path, default=Path("configs/damage.yaml"))
    parser.add_argument("--name", default="damage")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weights", default="yolo11n-seg.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()
    best = train_damage(
        args.data,
        args.name,
        args.imgsz,
        args.batch,
        args.weights,
        args.device,
        args.epochs,
        args.project,
    )
    print(f"En iyi ağırlık: {best}")


if __name__ == "__main__":
    main()
