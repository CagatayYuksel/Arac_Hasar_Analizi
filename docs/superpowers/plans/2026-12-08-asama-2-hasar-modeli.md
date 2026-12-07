# Aşama 2: Hasar Modeli Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fotoğrafta hasarı bulup maskesini ve türünü veren, CarDD test setinde ölçülmüş bir segmentasyon modeli.

**Architecture:** CarDD'nin COCO biçimindeki etiketleri YOLO-seg biçimine çevrilir, makalenin kendi train/val/test bölünmesi korunur ve bölümler arası neredeyse aynı görüntüler denetlenir. Eğitim ve değerlendirme parça modelinde kurulan akışı kullanır.

**Tech Stack:** Python 3.12, PyTorch (cu132), Ultralytics 8.4 (`yolo11n-seg`), OpenCV, pytest. RTX 4060 Laptop 8 GB.

**Spec:** `docs/superpowers/specs/2026-11-24-arac-hasar-analizi-design.md`

## Global Constraints

- Sınıflar (makaledeki adlarla): `dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`. Gerçek JSON'daki yazım farklıysa Görev 5'te JSON esas alınır ve `configs/damage.yaml` güncellenir.
- Bölünme: makaledeki gibi 2.816 train / 810 val / 374 test. Test seti hiçbir seçimde kullanılmaz.
- **CarDD yalnızca ödev ve araştırma içindir.** Ticari kullanım (ticari sistemi test etmek dahil) PIC Lab izni ister; veri üçüncü kişilere verilemez.
- CarDD verisi `data/cardd*` altında kalır, git'e girmez. Eğitilmiş ağırlıklar da git'e girmez.
- Her kod görevi önce başarısız testle başlar. Her görev sonunda commit; push ayrıca istenir.

## Review Focus

- Tek bir hasar birden çok çokgen parçasından oluşuyorsa tek örnek (tek etiket satırı) kalmalı. (Görev 2)
- `category_id` numaraları JSON'lar arasında farklıysa sınıflar karışmamalı; eşleme ada göre yapılır. (Görev 2)
- JSON'daki genişlik/yükseklik gerçek görüntüyle uyuşmuyorsa (ör. döndürülmüş telefon fotoğrafı) sessizce kaymış maske üretmek yerine hata verilmeli. (Görev 2)
- Aynı hasarlı aracın neredeyse aynı iki fotoğrafı farklı bölümlerdeyse raporlanmalı. (Görev 3)
- Hasarsız araç fotoğrafında model hasar uydurmamalı; CarDD'de hasarsız araç olmadığı için ayrıca ölçülür. (Görev 6)

---

### Görev 1: Lisans kaydı ve veriye erişim

**Files:** Create: `docs/data-licenses.md`

- [ ] **Adım 1:** `docs/data-licenses.md` yaz. Her veri seti için: ad, kaynak bağlantısı, izin verilen kullanım, ticari kullanım durumu, atıf metni, şartların okunduğu tarih.
  - CarDD: <https://cardd-ustc.github.io/docs/CarDD_license.pdf>. Araştırma amaçlı; önceden izin gerekir; ticari kullanım ayrıca izne bağlı; dağıtılamaz; atıf zorunlu. **Belgede eğitilmiş model ağırlıklarından söz edilmiyor** → izin alınmadan ürüne konmaz.
  - Carparts-seg: lisansını Ultralytics veri seti sayfasından ve kaynağından oku; bulunamayan bilgiyi "bulunamadı" diye yaz.
- [ ] **Adım 2 (kullanıcı yapar):** Formu indir, `Affiliation / Name / Email / Signature` alanlarını doldur, `wangxk0624@mail.ustc.edu.cn` adresine gönder. Okul e-postasından göndermek önerilir (belgede şart olarak geçmiyor).
- [ ] **Adım 3:** Commit: `docs: veri seti lisans kayıtları`

Görev 2-4 veri gelmeden yapılabilir. Görev 5 ve sonrası CarDD'yi bekler.

### Görev 2: COCO → YOLO-seg dönüştürücü

**Files:** Create: `src/hasar/data/coco_to_yolo.py` · Test: `tests/test_coco_to_yolo.py`

**Interfaces — Produces:**

```python
@dataclass
class ConversionStats:
    images: int = 0
    instances: int = 0
    skipped_instances: int = 0   # RLE maske ya da 3 noktadan az çokgen

def coco_to_yolo_seg(coco_json: Path, images_dir: Path, out_root: Path,
                     split: str, class_names: list[str]) -> ConversionStats
```

Çıktı: `out_root/images/<split>/` (kopya) ve `out_root/labels/<split>/<ad>.txt`; satır: `sınıf x1 y1 x2 y2 ...` (0-1 arası). Çok parçalı çokgenler `ultralytics.data.converter.merge_multi_segment` ile birleştirilir.

- [ ] **Adım 1:** Küçük sahte COCO JSON ve 100×50 piksel görüntülerle testleri yaz:
  - `test_polygon_is_normalized`: `[10,5, 50,5, 50,25]` → `0 0.1 0.1 0.5 0.1 0.5 0.5`
  - `test_class_id_follows_name_not_category_id`: kategori `{"id": 7, "name": "scratch"}`, `class_names=["dent","scratch"]` → satır `1` ile başlar
  - `test_unknown_category_raises`: `ValueError`, mesajda kategori adı
  - `test_multipart_instance_stays_one_line`: iki çokgenli tek etiket → 1 satır, `instances == 1`
  - `test_coordinates_are_clipped`: görüntü dışındaki nokta → 0 ve 1'e kırpılır
  - `test_rle_and_degenerate_are_counted`: `skipped_instances == 2`, satır yazılmaz
  - `test_image_without_annotations_gets_empty_label`
  - `test_size_mismatch_raises`: JSON `width` gerçek görüntüden farklı → `ValueError`, mesajda dosya adı
  - `test_missing_image_raises`: `FileNotFoundError`
  - `test_refuses_to_overwrite_split`: dolu `labels/<split>` → `FileExistsError`
- [ ] **Adım 2:** `pytest tests/test_coco_to_yolo.py -q` → import hatasıyla FAIL.
- [ ] **Adım 3:** `coco_to_yolo_seg` fonksiyonunu uygula.
- [ ] **Adım 4:** Aynı komut → 10 passed.
- [ ] **Adım 5:** Commit: `feat: COCO etiketlerini YOLO-seg biçimine çevir`

### Görev 3: Neredeyse aynı görüntü denetimi

**Files:** Create: `src/hasar/data/near_duplicates.py` · Test: `tests/test_near_duplicates.py`

**Interfaces — Produces:** `find_cross_split_near_duplicates(root: Path, max_distance: int = 4) -> list[tuple[Path, Path, int]]` — `root/images/<bölüm>` altında, farklı bölümlerdeki çiftler ve 64 bitlik ortalama özet (8×8 gri, ortalamadan büyük = 1) Hamming uzaklığı.

- [ ] **Adım 1:** Testler: aynı desenin küçültülmüş + JPEG kopyası farklı bölümde → 1 çift; belirgin farklı iki desen → boş liste; aynı bölümdeki kopya → boş liste.
- [ ] **Adım 2:** `pytest tests/test_near_duplicates.py -q` → FAIL.
- [ ] **Adım 3:** Uygula (OpenCV + NumPy; yeni bağımlılık yok).
- [ ] **Adım 4:** → 3 passed.
- [ ] **Adım 5:** Commit: `feat: bölümler arası benzer görüntü denetimi`

### Görev 4: Eğitim ve tahmin görsellerini iki model için ortaklaştır

**Files:** Create: `src/hasar/train_damage.py`, `configs/damage.yaml`, `tests/test_train_damage.py`, `tests/conftest.py` · Modify: `src/hasar/train_parts.py`, `src/hasar/evaluate_parts.py`, `scripts/evaluate_parts.py`, `tests/test_train_parts.py`, `tests/test_evaluate_parts.py`

**Interfaces — Produces:**
- `train_parts(..., weights: str = "yolo11n-seg.pt", batch: int = 16)` — yeni iki ayar; mevcut varsayılanlar korunur.
- `train_damage(data_yaml: Path, name: str = "damage", imgsz: int = 640, batch: int = 16, weights: str = "yolo11n-seg.pt", device: str = "0", epochs: int = 50, project: Path = Path("runs")) -> Path` — `train_parts`'ı `fliplr=0.5` ile çağırır (hasar sınıflarında sağ/sol yok). CLI: `python -m hasar.train_damage [--imgsz N] [--batch N] [--name AD]`, `--data` varsayılanı `configs/damage.yaml`.
- `split_image_dir(data_yaml: Path, split: str) -> Path` (`evaluate_parts.py` içinde) — betikteki sabit `carparts-seg-resplit` yolunun yerini alır.

- [ ] **Adım 1:** Testler: `train_damage` eğiticiye `fliplr == 0.5`, `name == "damage"`, verilen `weights` (`model` olarak YOLO'ya) ve `batch` iletir (mevcut sahte-YOLO fixture'ı `tests/conftest.py`'ye taşınır); `split_image_dir` geçici YAML'da `path` + `test` birleşimini mutlak yol döndürür.
- [ ] **Adım 2:** `pytest -q` → yeni testler FAIL.
- [ ] **Adım 3:** Uygula. `configs/damage.yaml`: `path: ../data/cardd-yolo`, `train/val/test: images/<bölüm>`, 6 sınıf.
- [ ] **Adım 4:** `pytest -q` → hepsi PASS.
- [ ] **Adım 5:** Commit: `feat: hasar modeli eğitim girişi ve ortak değerlendirme`

### Görev 5: CarDD'yi dönüştür ve incele (veri geldikten sonra)

**Files:** Create: `scripts/prepare_cardd.py`, `docs/results/damage-data.md`

- [ ] **Adım 1:** Arşivi `data/cardd/` altına aç. JSON dosyalarının yerini ve `categories` adlarını oku; `configs/damage.yaml` ile karşılaştır.
- [ ] **Adım 2:** `scripts/prepare_cardd.py`: üç bölüm için `coco_to_yolo_seg` çağırır, ardından `verify_yolo_dataset(root, 6)` ve `find_cross_split_near_duplicates(root)` sonuçlarını yazdırır.
- [ ] **Adım 3:** Çalıştır. Beklenen: 2816 / 810 / 374 görüntü, eksik etiket 0, hatalı sınıf 0. Fark varsa dur ve nedenini bul.
- [ ] **Adım 4:** Benzer çiftleri gözle kontrol et. Gerçek kopya train↔test arasındaysa train'deki çıkarılır (test seti değişmez) ve sayısı rapora yazılır.
- [ ] **Adım 5:** `scripts/explore_dataset.py` ile sınıf dağılımını ve 12 etiketli örneği çıkar, gözle incele, `docs/results/damage-data.md`'ye yaz.
- [ ] **Adım 6:** Commit: `feat: CarDD hazırlığı ve veri raporu`

### Görev 6: Baseline eğitim ve ölçüm

**Files:** Create: `docs/results/damage-baseline.md`

- [ ] **Adım 1:** `python -m hasar.train_damage` (arka planda; çökme ve takılmayı izleyen gözlemciyle).
- [ ] **Adım 2:** `python scripts/evaluate_parts.py --weights runs/damage/weights/best.pt --data configs/damage.yaml --out runs/eval_damage`
- [ ] **Adım 3:** 374 test görüntüsünden en az 12 tahmini gözle incele; kaçan ve uydurulan hasarları not et.
- [ ] **Adım 4:** Hasarsız fotoğraf denemesi: kullanıcının sokakta çektiği en az 20 hasarsız araç fotoğrafı (yoksa Carparts-seg'den gözle hasarsız olduğu seçilenler). `conf=0.25` ile kaçında hasar bulunduğunu say. Görüntüler `data/` altında kalır.
- [ ] **Adım 5:** Raporu yaz. Makaledeki mask AP ile yan yana koy (Mask R-CNN R-101: 49,4; DCN+: 57,0; sınıf bazında `crack` 10,3-16,6) ve hesaplama araçları farklı olduğu için birebir karşılaştırılamayacağını belirt. Sayısal hedefleri kullanıcıyla bu rapordan sonra belirle.
- [ ] **Adım 6:** Commit: `docs: hasar modeli baseline sonuçları`

### Görev 7: Küçük hasarlar için tek deney

**Files:** Modify: `docs/results/damage-baseline.md`

`crack` ve `scratch` küçük/ince olduğu için çözünürlüğün etkisi ölçülür. Yalnızca çözünürlük değişir (bellek zorlarsa batch de küçülür ve rapora yazılır).

- [ ] **Adım 1:** `python -m hasar.train_damage --imgsz 1024 --batch 8 --name damage-1024`. Bellek yetmezse `--batch 4`.
- [ ] **Adım 2:** Aynı değerlendirme komutuyla ölç; val skoru yüksek olanı seçili model yap, test farkını sınıf bazında rapora yaz.
- [ ] **Adım 3:** Commit: `docs: hasar modeli çözünürlük deneyi`
