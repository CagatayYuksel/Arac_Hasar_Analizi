import random
import shutil
from pathlib import Path

from hasar.data.verify_dataset import IMAGE_EXTENSIONS, source_id

SPLITS = ("train", "val", "test")


def _collect_by_source(src_root: Path) -> dict[str, list[tuple[Path, Path | None]]]:
    """Tüm bölümlerdeki (görüntü, etiket) çiftlerini kaynak kimliğine göre gruplar."""
    groups: dict[str, list[tuple[Path, Path | None]]] = {}
    images_dir = src_root / "images"
    for split_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        for image in sorted(split_dir.iterdir()):
            if not (image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            label = src_root / "labels" / split_dir.name / f"{image.stem}.txt"
            groups.setdefault(source_id(image.name), []).append(
                (image, label if label.exists() else None)
            )
    return groups


def resplit_by_source(
    src_root: Path,
    dst_root: Path,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, int]:
    """Veri setini kaynak fotoğrafa göre yeniden böler (veri sızıntısını önler).

    Aynı kaynaktan üretilen bütün kopyalar tek bir bölüme girer. Orijinal veri
    değişmez; çiftler dst_root altına kopyalanır. Bölüm adı -> görüntü sayısı döner.
    """
    if dst_root.exists() and any(dst_root.iterdir()):
        raise FileExistsError(f"Hedef klasör boş değil: {dst_root}")

    groups = _collect_by_source(src_root)
    source_ids = sorted(groups)
    random.Random(seed).shuffle(source_ids)

    n = len(source_ids)
    cut1 = round(n * ratios[0])
    cut2 = round(n * (ratios[0] + ratios[1]))
    assignment = {
        "train": source_ids[:cut1],
        "val": source_ids[cut1:cut2],
        "test": source_ids[cut2:],
    }

    counts = {split: 0 for split in SPLITS}
    for split, ids in assignment.items():
        img_out = dst_root / "images" / split
        lbl_out = dst_root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for sid in ids:
            for image, label in groups[sid]:
                if (img_out / image.name).exists():
                    raise ValueError(f"Aynı ada sahip iki görüntü var: {image.name}")
                shutil.copy2(image, img_out / image.name)
                if label is not None:
                    shutil.copy2(label, lbl_out / label.name)
                counts[split] += 1
    return counts
