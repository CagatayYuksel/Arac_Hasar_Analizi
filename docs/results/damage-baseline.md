# Hasar Modeli: Baseline Sonuçları

Tarih: 2026-12-10 · Plan: `docs/superpowers/plans/2026-12-08-asama-2-hasar-modeli.md` (Görev 6) · Veri: `docs/results/damage-data.md`

## Kurulum

| | |
|---|---|
| Veri | CarDD (train 2.816 · val 810 · test 374), yalnızca araştırma lisansı |
| Model | `yolo11n-seg` (COCO ön eğitimli), 640 px, 50 epoch, batch 16, `fliplr=0.5` |
| Donanım / süre | RTX 4060 Laptop 8 GB, yaklaşık 34 dakika |
| Ağırlık | `runs/damage/weights/best.pt` (epoch 50, val mask mAP50-95 0,552) |

En iyi tur sonuncusu: model hâlâ iyileşiyordu, daha uzun eğitim bir miktar kazandırabilir.

## Test sonucu (maske)

mAP50 **0,725** · mAP50-95 **0,540**

| Sınıf | Bizim | Makale: Mask R-CNN R-101 | Makale: DCN+ R-101 |
|---|---|---|---|
| glass shatter | 0,899 | 0,889 | 0,896 |
| tire flat | 0,871 | 0,816 | 0,900 |
| lamp broken | 0,715 | 0,654 | 0,708 |
| dent | 0,317 | 0,279 | 0,405 |
| scratch | 0,274 | 0,223 | 0,343 |
| crack | 0,165 | 0,103 | 0,166 |
| **Genel** | **0,540** | 0,494 | 0,570 |

Makale sayıları COCO değerlendirme aracıyla, bizimkiler Ultralytics ile hesaplandı; **birebir karşılaştırılamaz**. Yalnızca aynı büyüklükte olduklarını gösterir.

## Gözle inceleme

12 test tahmini: büyük hasarlar ve cam kırıkları iyi bulunuyor. İki belirgin yanlış: sağlam arka camda `glass shatter` (0,39), tampon bölgesinde `lamp broken` (0,28).

## Sorun 1: hasarsız araçlarda yanlış alarm

Parça veri setinin test bölümünden, küçük önizlemede hasarsız görünen ve dik duran 27 araç seçildi.

| Eşik | Alarm veren araç |
|---|---|
| conf ≥ 0,25 | **20 / 27** (31 alarm: 12 scratch, 7 lamp broken, 5 dent, 4 crack, 3 tire flat) |
| conf ≥ 0,50 | 8 / 27 |

Sağlam tekerlek "patlak", sağlam far "kırık", ön cam "ezik" olarak işaretlenebiliyor.

**Olası neden (sınanmadı):** CarDD'nin her fotoğrafında hasar var; model hasarsız araç hiç görmedi.

**Sınırlar:** küçük ve gözle seçilmiş bir örneklem; görüntülerin bir kısmı gri tonlu ya da hafif döndürülmüş kopyalar; kullanıcının kendi çektiği fotoğraflar henüz yok.

## Sorun 2: yakın çekimde parça bulunamıyor

İki model birlikte CarDD test setinde çalıştırıldı (`conf` 0,25):

- Bulunan 806 hasarın yalnızca **325'i (%40)** bir parçaya atanabildi.
- 374 görüntünün **106'sında** hiç parça bulunamadı.
- Yanlış parça da veriliyor (örnek: arka far ve çamurluk `front_glass`).

**Olası neden (sınanmadı):** Carparts-seg çoğunlukla aracın tamamını gösteriyor, CarDD yakın çekim. Parça modeli yakın çekim görmedi.

Atanan %40'ın ne kadarının **doğru** parça olduğu ölçülmedi.

## Sıradaki deneyler (öneri)

1. Hasar eğitimine hasarsız araç fotoğrafları eklemek (boş etiketle). Sorun 1.
2. Parça eğitiminde güçlü yakınlaştırma/kırpma artırımı. Sorun 2.
3. Planın 7. görevi (1024 px). İlk ikisi daha önemli olduğu için ertelenmesi önerilir.

Sayısal hedefler henüz belirlenmedi. Öneri: hasarsız araçlarda alarm oranı ve parçaya atama oranı da mAP kadar hedef olsun.
