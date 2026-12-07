from pathlib import Path

import cv2
import numpy as np
import yaml


def load_class_names(yaml_path: Path) -> list[str]:
    """Ultralytics veri yapılandırmasındaki 'names' alanını sınıf numarası sırasıyla döndürür."""
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    return list(names)


def _parse_polygon_line(line: str) -> tuple[int, list[float]] | None:
    """'sınıf x1 y1 x2 y2 ...' satırını ayrıştırır; bozuk satırda None döner."""
    parts = line.split()
    if len(parts) < 7 or len(parts) % 2 == 0 or not parts[0].isdigit():
        return None
    try:
        return int(parts[0]), [float(p) for p in parts[1:]]
    except ValueError:
        return None


def class_distribution(labels_dir: Path, class_names: list[str]) -> dict[str, int]:
    """Etiket klasöründeki her sınıfın örnek (poligon) sayısını döndürür.

    Hiç geçmeyen sınıflar 0 ile listelenir. Tanımlı aralığın dışındaki sınıf
    numaraları sayılmaz (onları verify_yolo_dataset raporlar).
    """
    counts = {name: 0 for name in class_names}
    for label_file in sorted(Path(labels_dir).glob("*.txt")):
        for line in label_file.read_text().splitlines():
            parsed = _parse_polygon_line(line)
            if parsed is not None and parsed[0] < len(class_names):
                counts[class_names[parsed[0]]] += 1
    return counts


def _color_for(class_id: int) -> tuple[int, int, int]:
    """Sınıf numarasından deterministik, canlı bir renk üretir (BGR)."""
    hue = (class_id * 37) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_polygons(image: np.ndarray, label_path: Path, class_names: list[str]) -> np.ndarray:
    """Etiket poligonlarını ve sınıf adlarını görüntünün bir KOPYASINA çizer."""
    out = image.copy()
    h, w = out.shape[:2]
    for line in Path(label_path).read_text().splitlines():
        parsed = _parse_polygon_line(line)
        if parsed is None:
            continue
        class_id, coords = parsed
        points = np.array(
            [[coords[i] * w, coords[i + 1] * h] for i in range(0, len(coords), 2)],
            dtype=np.int32,
        )
        color = _color_for(class_id)
        cv2.polylines(out, [points], isClosed=True, color=color, thickness=2)
        name = class_names[class_id] if class_id < len(class_names) else str(class_id)
        x, y = int(points[0][0]), int(points[0][1])
        cv2.putText(out, name, (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out
