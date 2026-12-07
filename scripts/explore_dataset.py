"""Veri setini inceler: sınıf dağılımını yazdırır ve rastgele görüntülere etiketleri çizip kaydeder.

Kullanım:
    python scripts/explore_dataset.py --split train --n 20
"""
import argparse
import random
from pathlib import Path

import cv2

from hasar.data.explore import class_distribution, draw_polygons, load_class_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/carparts-seg-resplit"))
    parser.add_argument("--yaml", type=Path, default=Path("data/carparts-seg/carparts-seg.yaml"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("runs/explore"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    names = load_class_names(args.yaml)
    labels_dir = args.root / "labels" / args.split
    dist = class_distribution(labels_dir, names)

    print(f"Sınıf dağılımı ({args.split}), azdan çoğa:")
    for name, count in sorted(dist.items(), key=lambda kv: kv[1]):
        print(f"  {name:<18} {count}")

    images = sorted((args.root / "images" / args.split).glob("*.jpg"))
    random.Random(args.seed).shuffle(images)
    args.out.mkdir(parents=True, exist_ok=True)
    for image_path in images[: args.n]:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Okunamadı: {image_path.name}")
            continue
        label = labels_dir / f"{image_path.stem}.txt"
        drawn = draw_polygons(image, label, names)
        cv2.imwrite(str(args.out / image_path.name), drawn)
    print(f"{min(args.n, len(images))} görüntü kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
