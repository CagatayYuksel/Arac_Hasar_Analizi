from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class DatasetReport:
    images: dict[str, int] = field(default_factory=dict)
    missing_labels: list[str] = field(default_factory=list)
    empty_labels: int = 0
    bad_class_ids: list[str] = field(default_factory=list)
    cross_split_duplicates: list[str] = field(default_factory=list)


def source_id(filename: str) -> str:
    """Roboflow dosya adından kaynak fotoğraf kimliğini çıkarır.

    "car10_jpg.rf.abc.jpg" -> "car10_jpg"; ".rf." yoksa uzantısız ad döner.
    """
    if ".rf." in filename:
        return filename.split(".rf.")[0]
    return Path(filename).stem


def _has_valid_class(line: str, num_classes: int) -> bool:
    """Etiket satırının ilk sözcüğü 0 ile num_classes-1 arasında bir tam sayı mı?"""
    first = line.split()[0]
    return first.isdigit() and int(first) < num_classes


def verify_yolo_dataset(root: Path, num_classes: int) -> DatasetReport:
    """YOLO düzenindeki (root/images/<bölüm>, root/labels/<bölüm>) veri setini denetler."""
    report = DatasetReport()
    splits_by_source: dict[str, set[str]] = {}

    images_dir = root / "images"
    if not images_dir.exists():
        return report

    for split_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        split = split_dir.name
        images = sorted(
            p for p in split_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        report.images[split] = len(images)

        for image in images:
            splits_by_source.setdefault(source_id(image.name), set()).add(split)

            label = root / "labels" / split / f"{image.stem}.txt"
            if not label.exists():
                report.missing_labels.append(image.name)
                continue

            lines = [ln for ln in label.read_text().splitlines() if ln.strip()]
            if not lines:
                report.empty_labels += 1
                continue
            if not all(_has_valid_class(ln, num_classes) for ln in lines):
                report.bad_class_ids.append(label.name)

    report.cross_split_duplicates = sorted(
        src for src, splits in splits_by_source.items() if len(splits) > 1
    )
    return report
