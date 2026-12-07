import argparse
from pathlib import Path

import yaml


def resolve_data_yaml(data_yaml: Path, out_dir: Path) -> Path:
    """YAML'daki göreli `path` alanını mutlak yola çevirip yeni bir YAML yazar.

    Ultralytics göreli yolu kendi `datasets_dir` ayarına göre çözer; klasör
    taşındığında bu ayar eskiyebilir. Mutlak yol bu sorunu ortadan kaldırır.
    Orijinal dosya değişmez; yeni dosyanın yolu döner.
    """
    data_yaml = Path(data_yaml)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    cfg["path"] = str((data_yaml.parent / cfg["path"]).resolve())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = out_dir / data_yaml.name
    resolved.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return resolved


def train_parts(
    data_yaml: Path,
    epochs: int = 50,
    imgsz: int = 640,
    device: str = "cpu",
    fraction: float = 1.0,
    project: Path = Path("runs"),
    workers: int = 2,
    fliplr: float = 0.0,
    name: str = "parts",
    weights: str = "yolo11n-seg.pt",
    batch: int = 16,
) -> Path:
    """Parça segmentasyon modelini eğitir ve en iyi ağırlık dosyasının (best.pt) yolunu döndürür.

    workers: veri yükleme süreci sayısı. Windows'ta her worker ~600 MB tutar ve
    doğrulama bunun iki katını açar; 8 worker 13,7 GB RAM'de çöktüğü için varsayılan 2.
    fliplr: resmin yatay aynalanma olasılığı. Segmentasyonda aynalama sağ/sol sınıf
    adlarını değiştirmediği için varsayılan 0 (Ultralytics'te 0,5). Kapatmak test
    mask mAP50-95'i 0,534'ten 0,634'e çıkardı (docs/results/parts-baseline.md).
    name: `project` altında açılacak çalışma klasörünün adı.
    """
    from ultralytics import YOLO  # ağır içe aktarma, yalnızca eğitimde gerekir

    project = Path(project).resolve()
    resolved = resolve_data_yaml(data_yaml, project / "_resolved")
    model = YOLO(weights)
    model.train(
        data=str(resolved),
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        fraction=fraction,
        workers=workers,
        project=str(project),
        name=name,
        fliplr=fliplr,
        batch=batch,
    )
    return Path(model.trainer.best)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parça modeli eğitimi")
    parser.add_argument("--data", type=Path, default=Path("configs/parts.yaml"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fliplr", type=float, default=0.0)
    parser.add_argument("--name", default="parts")
    args = parser.parse_args()
    best = train_parts(
        args.data,
        args.epochs,
        args.imgsz,
        args.device,
        args.fraction,
        args.project,
        args.workers,
        args.fliplr,
        args.name,
    )
    print(f"En iyi ağırlık: {best}")


if __name__ == "__main__":
    main()
