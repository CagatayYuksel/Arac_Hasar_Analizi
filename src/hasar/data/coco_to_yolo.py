"""COCO biçimindeki örnek segmentasyon etiketlerini YOLO-seg biçimine çevirir."""
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ConversionStats:
    images: int = 0
    instances: int = 0
    skipped_instances: int = 0  # RLE maske ya da 3 noktadan az çokgen


def _yolo_points(segmentation, width: int, height: int) -> np.ndarray | None:
    """COCO çokgen(ler)ini 0-1 arası tek bir nokta dizisine çevirir; kullanılamazsa None."""
    from ultralytics.data.converter import merge_multi_segment  # ağır içe aktarma

    if not isinstance(segmentation, list):  # RLE maske sözlük olarak gelir
        return None
    polygons = [p for p in segmentation if len(p) >= 6]
    if not polygons:
        return None
    if len(polygons) > 1:
        points = np.concatenate(merge_multi_segment(polygons), axis=0)
    else:
        points = np.array(polygons[0], dtype=float).reshape(-1, 2)
    return np.clip(points / (width, height), 0.0, 1.0)


def _check_image_size(path: Path, width: int, height: int) -> None:
    """Etiketteki boyut gerçek görüntüyle uyuşmuyorsa maskeler kayar; hata verir."""
    if not path.is_file():
        raise FileNotFoundError(f"Görüntü bulunamadı: {path}")
    image = cv2.imread(str(path))  # EXIF döndürmesini uygular
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    if image.shape[:2] != (height, width):
        raise ValueError(
            f"Boyut uyuşmuyor: {path.name} gerçekte {image.shape[1]}x{image.shape[0]}, "
            f"etikette {width}x{height}"
        )


def coco_to_yolo_seg(
    coco_json: Path,
    images_dir: Path,
    out_root: Path,
    split: str,
    class_names: list[str],
) -> ConversionStats:
    """Bir bölümü out_root/images/<split> ve out_root/labels/<split> altına yazar.

    Sınıf numarası category_id'ye göre değil, kategori adının class_names içindeki
    sırasına göre verilir. Hedef klasör doluysa FileExistsError yükseltir.
    """
    coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))

    class_ids = {}
    for category in coco["categories"]:
        if category["name"] not in class_names:
            raise ValueError(f"Bilinmeyen kategori: {category['name']!r}")
        class_ids[category["id"]] = class_names.index(category["name"])

    image_out = Path(out_root) / "images" / split
    label_out = Path(out_root) / "labels" / split
    for folder in (image_out, label_out):
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Hedef klasör dolu: {folder}")
        folder.mkdir(parents=True, exist_ok=True)

    annotations: dict[int, list[dict]] = {}
    for annotation in coco["annotations"]:
        annotations.setdefault(annotation["image_id"], []).append(annotation)

    stats = ConversionStats()
    for info in coco["images"]:
        source = Path(images_dir) / info["file_name"]
        width, height = info["width"], info["height"]
        _check_image_size(source, width, height)

        lines = []
        for annotation in annotations.get(info["id"], []):
            points = _yolo_points(annotation["segmentation"], width, height)
            if points is None:
                stats.skipped_instances += 1
                continue
            coords = " ".join(f"{value:.6g}" for value in points.reshape(-1))
            lines.append(f"{class_ids[annotation['category_id']]} {coords}")
            stats.instances += 1

        shutil.copy2(source, image_out / source.name)
        (label_out / f"{source.stem}.txt").write_text(
            "".join(f"{line}\n" for line in lines), encoding="utf-8"
        )
        stats.images += 1
    return stats
