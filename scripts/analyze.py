"""Bir fotoğraftaki hasarları parça, yüzde ve şiddetle raporlar.

Kullanım:
    python scripts/analyze.py yol/foto.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from hasar.analyze import analyze, detections_from_result


def read_image(path: Path) -> np.ndarray:
    # cv2.imread Windows'ta Türkçe karakterli yolları açamaz.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Görüntü okunamadı: {path}")
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--parts-weights", type=Path, default=Path("runs/parts-fliplr0-r2/weights/best.pt"))
    parser.add_argument("--damage-weights", type=Path, default=Path("runs/damage/weights/best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=Path("runs/analyze"))
    args = parser.parse_args()

    for weights in (args.parts_weights, args.damage_weights):
        if not weights.is_file():
            raise SystemExit(f"Model dosyası yok: {weights}")

    from ultralytics import YOLO  # ağır içe aktarma

    image = read_image(args.image)
    damages, parts = (
        detections_from_result(
            YOLO(str(weights)).predict(image, conf=args.conf, device=args.device, verbose=False)[0]
        )
        for weights in (args.damage_weights, args.parts_weights)
    )
    report = analyze(damages, parts)

    if not report.findings:
        print("Hasar bulunamadı.")
    for f in report.findings:
        where = f"{f.part}: %{f.percent:.1f} ({f.severity})" if f.part else "parça belirlenemedi"
        print(f"{f.damage:<14} güven {f.confidence:.2f}  {where}")
    if report.parts:
        print("\nParça özeti:")
        for p in report.parts:
            print(f"  {p.part:<18} %{p.percent:.1f} ({p.severity}): {', '.join(p.damages)}")

    overlay = image.copy()
    for damage in damages:
        overlay[damage.mask] = (0, 0, 255)
    drawn = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
    damaged_parts = {p.part for p in report.parts}
    for part in parts:
        if part.label in damaged_parts:
            contours, _ = cv2.findContours(
                part.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(drawn, contours, -1, (0, 255, 0), 2)
            x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
            cv2.putText(drawn, part.label, (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.image.stem}.jpg"
    cv2.imencode(".jpg", drawn)[1].tofile(out_path)
    print(f"\nÇizim: {out_path}")


if __name__ == "__main__":
    main()
