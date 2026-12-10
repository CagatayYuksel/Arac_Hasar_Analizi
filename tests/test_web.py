import base64
import io
import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
from PIL import Image

from hasar import web
from hasar.analyze import Detection, analyze
from hasar.pipeline import decode_image, draw_report


def jpeg_bytes(height=40, width=60):
    return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()


def box(label, top, left, bottom, right):
    mask = np.zeros((40, 60), bool)
    mask[top:bottom, left:right] = True
    return Detection(label, mask, 0.8)


def test_decode_image_rejects_non_images():
    with pytest.raises(ValueError):
        decode_image(b"resim degil")


def test_decode_image_applies_phone_rotation():
    exif = Image.Exif()
    exif[0x0112] = 6  # telefon dik tutulmuş: 90 derece döndür
    buffer = io.BytesIO()
    Image.new("RGB", (60, 40)).save(buffer, "JPEG", exif=exif)
    assert decode_image(buffer.getvalue()).shape[:2] == (60, 40)


def test_draw_report_marks_damage_without_changing_the_original():
    image = np.zeros((40, 60, 3), np.uint8)
    damages, parts = [box("dent", 5, 5, 15, 15)], [box("hood", 0, 0, 40, 40)]
    drawn = draw_report(image, damages, parts, analyze(damages, parts))
    assert drawn[10, 10, 2] > 0  # kırmızı kanal
    assert drawn[35, 55].sum() == 0
    assert image.sum() == 0


@pytest.fixture
def server():
    """Sahte çözümleyiciyle gerçek HTTP sunucusu."""
    calls = []

    def fake_analyze(image, conf):
        calls.append((image.shape[:2], conf))
        damages, parts = [box("dent", 0, 0, 10, 10)], [box("hood", 0, 0, 20, 20)]
        return damages, parts, analyze(damages, parts)

    httpd = web.create_server(fake_analyze, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", calls
    httpd.shutdown()
    httpd.server_close()


def post(url, data):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST")))


def test_page_is_served(server):
    url, _ = server
    response = urllib.request.urlopen(url + "/")
    assert response.headers["Content-Type"].startswith("text/html")
    assert 'type="file"' in response.read().decode("utf-8")


def test_analyze_returns_findings_and_drawing(server):
    url, calls = server
    body = post(url + "/analyze?conf=0.5", jpeg_bytes())
    assert calls == [((40, 60), 0.5)]
    [finding] = body["findings"]
    assert (finding["damage"], finding["part"], finding["percent"], finding["severity"]) == (
        "dent", "hood", 25.0, "ağır",
    )
    assert body["parts"][0]["damages"] == ["dent"]
    assert decode_image(base64.b64decode(body["image"])).shape[:2] == (40, 60)


@pytest.mark.parametrize("query, expected", [("", 0.25), ("?conf=9", 0.9), ("?conf=abc", 0.25)])
def test_confidence_is_defaulted_and_clamped(server, query, expected):
    url, calls = server
    post(url + "/analyze" + query, jpeg_bytes())
    assert calls[-1][1] == expected


def test_broken_upload_gets_400(server):
    url, _ = server
    with pytest.raises(urllib.error.HTTPError) as error:
        post(url + "/analyze", b"resim degil")
    assert error.value.code == 400


def test_too_large_upload_gets_413(server, monkeypatch):
    url, calls = server
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(urllib.error.HTTPError) as error:
        post(url + "/analyze", jpeg_bytes())
    assert error.value.code == 413
    assert calls == []
