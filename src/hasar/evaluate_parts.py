from pathlib import Path

import yaml

from hasar.train_parts import resolve_data_yaml


def split_image_dir(data_yaml: Path, split: str) -> Path:
    """Veri ayar dosyasındaki bir bölümün görüntü klasörünü mutlak yol olarak verir."""
    data_yaml = Path(data_yaml)
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    return (data_yaml.parent / config["path"] / config[split]).resolve()


def weakest_classes(per_class: dict[str, float], k: int = 5) -> list[tuple[str, float]]:
    """En düşük skorlu k sınıfı (ad, skor) olarak artan sırada döndürür."""
    return sorted(per_class.items(), key=lambda kv: kv[1])[:k]


def evaluate_parts(
    weights: Path,
    data_yaml: Path,
    split: str = "test",
    device: str = "0",
) -> dict:
    """Parça modelini verilen bölümde değerlendirir (maske metrikleri).

    Dönen sözlük: mask_map50, mask_map50_95 ve per_class (sınıf adı -> mask mAP50-95).
    per_class yalnızca bölümde gerçekten örneği olan sınıfları içerir; Ultralytics
    olmayan sınıflar için ortalama değer yazdığından onlar elenir.
    """
    from ultralytics import YOLO  # ağır içe aktarma

    resolved = resolve_data_yaml(data_yaml, Path("runs") / "_resolved")
    model = YOLO(str(weights))
    metrics = model.val(data=str(resolved), split=split, device=device, plots=False)
    seg = metrics.seg
    per_class = {
        metrics.names[int(i)]: float(seg.maps[int(i)]) for i in seg.ap_class_index
    }
    return {
        "mask_map50": float(seg.map50),
        "mask_map50_95": float(seg.map),
        "per_class": per_class,
    }
