"""Hasar ve parça maskelerini birleştirir: hangi parça, yüzde kaç, hafif/orta/ağır."""
from dataclasses import dataclass, field

import cv2
import numpy as np

# Geçici eşikler (tasarım belgesi bölüm 7); uzman etiketleri gelince değişecek.
MEDIUM_FROM = 5.0
SEVERE_FROM = 20.0
# Hasar alanının en az bu kadarı bir parçanın içindeyse o parçaya atanır (geçici).
MIN_OVERLAP = 0.1
# Parça modelinin araç parçası olmayan sınıfı.
NOT_A_PART = {"object"}


@dataclass
class Detection:
    label: str
    mask: np.ndarray  # bool, görüntü boyutunda
    confidence: float = 1.0


@dataclass
class Finding:
    damage: str
    confidence: float
    part: str | None = None
    percent: float | None = None  # hasarın parça içinde kapladığı alan / parça alanı
    severity: str | None = None


@dataclass
class PartSummary:
    part: str
    percent: float  # parçadaki tüm hasarların birleşimi
    severity: str
    damages: list[str] = field(default_factory=list)


@dataclass
class Report:
    findings: list[Finding]
    parts: list[PartSummary]


def severity(percent: float) -> str:
    if percent < MEDIUM_FROM:
        return "hafif"
    if percent < SEVERE_FROM:
        return "orta"
    return "ağır"


def _best_part(damage: np.ndarray, parts: list[Detection]) -> int | None:
    """Hasarla en çok örtüşen parçanın sırası; eşitlikte küçük (daha özgül) parça."""
    best, best_key = None, None
    for index, part in enumerate(parts):
        overlap = np.count_nonzero(damage & part.mask)
        if overlap < MIN_OVERLAP * np.count_nonzero(damage):
            continue
        key = (overlap, -np.count_nonzero(part.mask))
        if best_key is None or key > best_key:
            best, best_key = index, key
    return best


def analyze(damages: list[Detection], parts: list[Detection]) -> Report:
    """Her hasarı en çok örtüştüğü parçaya atar ve parça bazında özet çıkarır.

    Yüzdeler görüntüde görünen alana göredir; açı ve mesafeyle değişir. İki parçaya
    yayılan hasar yalnızca daha çok örtüştüğü parçaya yazılır.
    """
    parts = [p for p in parts if p.label not in NOT_A_PART and p.mask.any()]
    if len({d.mask.shape for d in damages + parts}) > 1:
        raise ValueError("Hasar ve parça maskeleri aynı boyutta olmalı")

    findings = []
    per_part: dict[int, list[Detection]] = {}
    for damage in damages:
        if not damage.mask.any():
            continue
        finding = Finding(damage.label, damage.confidence)
        index = _best_part(damage.mask, parts)
        if index is not None:
            part = parts[index]
            overlap = np.count_nonzero(damage.mask & part.mask)
            finding.part = part.label
            finding.percent = float(100 * overlap / np.count_nonzero(part.mask))
            finding.severity = severity(finding.percent)
            per_part.setdefault(index, []).append(damage)
        findings.append(finding)

    summaries = []
    for index, found in sorted(per_part.items()):
        part = parts[index]
        union = np.logical_or.reduce([d.mask for d in found]) & part.mask
        percent = float(100 * np.count_nonzero(union) / np.count_nonzero(part.mask))
        summaries.append(
            PartSummary(part.label, percent, severity(percent), [d.label for d in found])
        )
    return Report(findings, summaries)


def detections_from_result(result) -> list[Detection]:
    """Ultralytics segmentasyon çıktısını özgün görüntü boyutunda maskelere çevirir."""
    if result.masks is None:
        return []
    detections = []
    for polygon, class_id, confidence in zip(result.masks.xy, result.boxes.cls, result.boxes.conf):
        if len(polygon) < 3:
            continue
        mask = np.zeros(result.orig_shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
        detections.append(
            Detection(result.names[int(class_id)], mask.astype(bool), float(confidence))
        )
    return detections
