"""Parça modelini test setinde değerlendirir, en zayıf sınıfları yazdırır ve örnek tahminleri kaydeder.

Kullanım:
    python scripts/evaluate_parts.py --weights runs/parts-2/weights/best.pt
"""
import argparse
import json
import random
from pathlib import Path

from hasar.evaluate_parts import evaluate_parts, weakest_classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("configs/parts.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="0")
    parser.add_argument("--n-images", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/eval_parts"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_parts(args.weights, args.data, split=args.split, device=args.device)
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"mask mAP50     : {metrics['mask_map50']:.3f}")
    print(f"mask mAP50-95  : {metrics['mask_map50_95']:.3f}")
    print("En zayıf 5 sınıf (mask mAP50-95):")
    for name, score in weakest_classes(metrics["per_class"], k=5):
        print(f"  {name:<18} {score:.3f}")

    from ultralytics import YOLO

    images = sorted((args.data.parent.parent / "data" / "carparts-seg-resplit" / "images"
                     / args.split).glob("*.jpg"))
    random.Random(0).shuffle(images)
    model = YOLO(str(args.weights))
    model.predict(
        source=[str(p) for p in images[: args.n_images]],
        device=args.device,
        conf=0.25,
        save=True,
        project=str(args.out.resolve()),
        name="predictions",
        exist_ok=True,
        verbose=False,
    )
    print(f"Tahminler: {args.out / 'predictions'}")


if __name__ == "__main__":
    main()
