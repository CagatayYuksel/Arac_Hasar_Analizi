"""Demo web sayfası. Yalnızca standart kütüphane; yüklenen fotoğraflar diske yazılmaz."""
import base64
import json
import threading
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import cv2

from hasar.pipeline import decode_image, draw_report

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Araç Hasar Analizi — deneme</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 0 auto; padding: 16px; color: #1c1c1c; }
  h1 { font-size: 1.4rem; }
  .uyari { background: #fff4d6; border: 1px solid #e0b646; border-radius: 8px; padding: 10px 12px; font-size: .92rem; }
  label { display: block; margin: 14px 0 6px; font-weight: 600; }
  input, select { font-size: 1rem; max-width: 100%; }
  img { max-width: 100%; border-radius: 8px; margin-top: 14px; }
  table { border-collapse: collapse; width: 100%; margin-top: 12px; font-size: .95rem; }
  th, td { border-bottom: 1px solid #ddd; padding: 6px; text-align: left; }
  #durum { margin-top: 14px; font-weight: 600; }
</style>
</head>
<body>
<h1>Araç Hasar Analizi</h1>
<p class="uyari">Deneme sürümü. <b>Olmayan hasarı gösterebilir</b> ve parçayı bulamayabilir.
Sonuçlar ekspertiz yerine geçmez. En iyi sonuç için parçanın tamamı kadrajda olsun.</p>

<label for="dosya">Fotoğraf</label>
<input id="dosya" type="file" accept="image/*">
<label for="esik">Hassasiyet</label>
<select id="esik">
  <option value="0.25">Daha çok bul (yanlış alarm artar)</option>
  <option value="0.5">Yalnızca emin olduklarını göster</option>
</select>

<div id="durum" aria-live="polite"></div>
<img id="sonuc" alt="İşaretlenmiş fotoğraf" hidden>
<div id="tablolar"></div>

<script>
const dosya = document.getElementById("dosya");
const esik = document.getElementById("esik");
const durum = document.getElementById("durum");
const sonuc = document.getElementById("sonuc");
const tablolar = document.getElementById("tablolar");

function tablo(baslik, sutunlar, satirlar) {
  const h = document.createElement("h2");
  h.textContent = baslik;
  const t = document.createElement("table");
  for (const [i, satir] of [sutunlar, ...satirlar].entries()) {
    const tr = t.insertRow();
    for (const deger of satir) {
      const hucre = document.createElement(i ? "td" : "th");
      hucre.textContent = deger;
      tr.appendChild(hucre);
    }
  }
  tablolar.append(h, t);
}

const yuzde = v => v === null ? "—" : "%" + v.toFixed(1);

async function incele() {
  if (!dosya.files.length) return;
  durum.textContent = "İnceleniyor…";
  sonuc.hidden = true;
  tablolar.replaceChildren();
  try {
    const yanit = await fetch("/analyze?conf=" + esik.value, { method: "POST", body: dosya.files[0] });
    const veri = await yanit.json();
    if (!yanit.ok) throw new Error(veri.error);
    sonuc.src = "data:image/jpeg;base64," + veri.image;
    sonuc.hidden = false;
    durum.textContent = veri.findings.length ? veri.findings.length + " hasar bulundu." : "Hasar bulunamadı.";
    if (veri.findings.length) {
      tablo("Hasarlar", ["No", "Tür", "Parça", "Alan", "Şiddet", "Güven"],
        veri.findings.map((f, i) => [i + 1, f.damage, f.part ?? "belirlenemedi", yuzde(f.percent),
          f.severity ?? "—", Math.round(f.confidence * 100) + "%"]));
    }
    if (veri.parts.length) {
      tablo("Parça özeti", ["Parça", "Hasarlı alan", "Şiddet", "Hasarlar"],
        veri.parts.map(p => [p.part, yuzde(p.percent), p.severity, p.damages.join(", ")]));
    }
  } catch (hata) {
    durum.textContent = "Hata: " + hata.message;
  }
}

dosya.addEventListener("change", incele);
esik.addEventListener("change", incele);
</script>
</body>
</html>
"""


def _confidence(query: str) -> float:
    try:
        value = float(parse_qs(query)["conf"][0])
    except (KeyError, ValueError):
        return 0.25
    return min(max(value, 0.05), 0.9)


def create_server(analyze_fn, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """analyze_fn(image, conf) -> (hasarlar, parçalar, rapor) kullanan sunucuyu kurar."""
    model_lock = threading.Lock()  # modeller aynı anda tek istek işler

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path != "/":
                return self._json(404, {"error": "Sayfa yok."})
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/analyze":
                return self._json(404, {"error": "Sayfa yok."})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD_BYTES:
                while length > 0 and (chunk := self.rfile.read(min(length, 65536))):
                    length -= len(chunk)  # okumadan yanıt verilirse bağlantı kopar
                return self._json(413, {"error": "Fotoğraf çok büyük (en fazla 20 MB)."})
            try:
                image = decode_image(self.rfile.read(length))
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            try:
                with model_lock:
                    damages, parts, report = analyze_fn(image, _confidence(url.query))
                drawn = cv2.imencode(".jpg", draw_report(image, damages, parts, report))[1]
            except Exception:
                traceback.print_exc()
                return self._json(500, {"error": "Fotoğraf incelenirken hata oluştu."})
            self._json(200, {**asdict(report), "image": base64.b64encode(drawn).decode("ascii")})

        def _json(self, status: int, body: dict):
            self._send(status, "application/json; charset=utf-8", json.dumps(body).encode("utf-8"))

        def _send(self, status: int, content_type: str, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)
