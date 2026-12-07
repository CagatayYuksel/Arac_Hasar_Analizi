"""Farklı bölümlere düşmüş neredeyse aynı görüntüleri bulur (veri sızıntısı denetimi)."""
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from hasar.data.verify_dataset import IMAGE_EXTENSIONS


def _average_hash(path: Path) -> np.ndarray:
    """8x8 gri küçültmede ortalamadan parlak pikselleri 1 yapan 64 bitlik özet."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    return (small > small.mean()).reshape(-1)


def find_cross_split_near_duplicates(
    root: Path, max_distance: int = 4
) -> list[tuple[Path, Path, int]]:
    """root/images/<bölüm> altında, farklı bölümlerdeki benzer çiftleri döndürür.

    Her öğe (birinci, ikinci, uzaklık); uzaklık iki özette farklı olan bit sayısıdır.
    Özet kaba olduğu için sonuçlar gözle doğrulanmalıdır.
    """
    splits = []
    for folder in sorted(p for p in (Path(root) / "images").iterdir() if p.is_dir()):
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if paths:
            hashes = np.stack([_average_hash(p) for p in paths]).astype(np.int16)
            splits.append((paths, hashes))

    pairs = []
    for (paths_a, a), (paths_b, b) in combinations(splits, 2):
        distances = a @ (1 - b).T + (1 - a) @ b.T
        for i, j in zip(*np.nonzero(distances <= max_distance)):
            pairs.append((paths_a[i], paths_b[j], int(distances[i, j])))
    return pairs
