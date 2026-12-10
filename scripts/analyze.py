"""Bir fotoğraftaki hasarları parça, yüzde ve şiddetle raporlar.

Kullanım:
    python scripts/analyze.py yol/foto.jpg
"""
import argparse
from pathlib import Path

import cv2

from hasar.pipeline import decode_image, draw_report, load_analyzer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--parts-weights", type=Path, default=Path("runs/parts-fliplr0-r2/weights/best.pt"))
    parser.add_argument("--damage-weights", type=Path, default=Path("runs/damage/weights/best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=Path("runs/analyze"))
    args = parser.parse_args()

    # read_bytes + imdecode: cv2.imread Windows'ta Türkçe karakterli yolları açamaz.
    image = decode_image(args.image.read_bytes())
    analyze_image = load_analyzer(args.parts_weights, args.damage_weights, args.device)
    damages, parts, report = analyze_image(image, args.conf)

    if not report.findings:
        print("Hasar bulunamadı.")
    for f in report.findings:
        where = f"{f.part}: %{f.percent:.1f} ({f.severity})" if f.part else "parça belirlenemedi"
        print(f"{f.damage:<14} güven {f.confidence:.2f}  {where}")
    if report.parts:
        print("\nParça özeti:")
        for p in report.parts:
            print(f"  {p.part:<18} %{p.percent:.1f} ({p.severity}): {', '.join(p.damages)}")

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.image.stem}.jpg"
    drawn = draw_report(image, damages, parts, report)
    cv2.imencode(".jpg", drawn)[1].tofile(out_path)
    print(f"\nÇizim: {out_path}")


if __name__ == "__main__":
    main()
