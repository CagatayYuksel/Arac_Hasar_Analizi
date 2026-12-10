"""Fotoğraftan rapora giden ortak adımlar: görüntüyü oku, iki modeli çalıştır, çiz."""
from pathlib import Path

import cv2
import numpy as np

from hasar.analyze import Detection, Report, analyze, detections_from_result

# Telefon fotoğrafları çok büyük; yüzdeler oran olduğu için küçültmek sonucu değiştirmez.
MAX_SIDE = 1600


def decode_image(data: bytes) -> np.ndarray:
    """Dosya içeriğini BGR görüntüye çevirir (telefonun döndürme bilgisi uygulanır)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("Bu dosya okunabilir bir fotoğraf değil.")
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def draw_report(
    image: np.ndarray, damages: list[Detection], parts: list[Detection], report: Report
) -> np.ndarray:
    """Hasarları kırmızı boyar ve raporla aynı sırada numaralar; hasarlı parçaları çizer."""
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

    for number, damage in enumerate((d for d in damages if d.mask.any()), start=1):
        ys, xs = np.nonzero(damage.mask)
        position = (int(np.median(xs)), int(np.median(ys)))
        cv2.putText(drawn, str(number), position, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(drawn, str(number), position, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return drawn


def load_analyzer(parts_weights: Path, damage_weights: Path, device: str = "0"):
    """Modelleri bir kez yükler; analyze_image(image, conf) -> (hasarlar, parçalar, rapor) döndürür."""
    for weights in (parts_weights, damage_weights):
        if not Path(weights).is_file():
            raise SystemExit(f"Model dosyası yok: {weights}")

    from ultralytics import YOLO  # ağır içe aktarma

    damage_model, parts_model = YOLO(str(damage_weights)), YOLO(str(parts_weights))

    def analyze_image(image: np.ndarray, conf: float = 0.25):
        damages, parts = (
            detections_from_result(
                model.predict(image, conf=conf, device=device, verbose=False)[0]
            )
            for model in (damage_model, parts_model)
        )
        return damages, parts, analyze(damages, parts)

    return analyze_image
