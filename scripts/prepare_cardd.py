"""CarDD'yi (COCO) YOLO-seg biçimine çevirir ve denetler.

Kullanım:
    python scripts/prepare_cardd.py --src data/cardd --out data/cardd-yolo
"""
import argparse
from pathlib import Path

import yaml

from hasar.data.coco_to_yolo import coco_to_yolo_seg
from hasar.data.near_duplicates import find_cross_split_near_duplicates
from hasar.data.verify_dataset import verify_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/cardd"))
    parser.add_argument("--out", type=Path, default=Path("data/cardd-yolo"))
    parser.add_argument("--config", type=Path, default=Path("configs/damage.yaml"))
    args = parser.parse_args()

    names = yaml.safe_load(args.config.read_text(encoding="utf-8"))["names"]
    class_names = [names[i] for i in range(len(names))]

    for split in ("train", "val", "test"):
        stats = coco_to_yolo_seg(
            args.src / "annotations" / f"instances_{split}2017.json",
            args.src / f"{split}2017",
            args.out,
            split,
            class_names,
        )
        print(f"{split}: {stats}")

    print(verify_yolo_dataset(args.out, len(class_names)))

    pairs = find_cross_split_near_duplicates(args.out)
    print(f"Bölümler arası benzer çift: {len(pairs)}")
    for first, second, distance in sorted(pairs, key=lambda p: p[2]):
        print(f"  {distance}  {first.parent.name}/{first.name}  {second.parent.name}/{second.name}")


if __name__ == "__main__":
    main()
