# Parça Modeli: Baseline Sonuçları

Tarih: 2026-12-01 · Plan: `docs/superpowers/plans/2026-11-24-asama-0-1-parca-modeli.md` (Görev 4-5)

## Kurulum

| | |
|---|---|
| Veri | Carparts-seg, **kaynak fotoğrafa göre yeniden bölünmüş** (`data/carparts-seg-resplit`) |
| Bölümler | train 2.688 · val 581 · test 564 görüntü (bölümler arası ortak kaynak: 0) |
| Model | `yolo11n-seg` (COCO ön eğitimli, 5,8 MB) |
| Ayarlar | 50 epoch, 640 px, optimizer otomatik (AdamW), `workers=2`, Ultralytics varsayılan augmentation |
| Donanım / süre | RTX 4060 Laptop 8 GB, yaklaşık 29 dakika |
| Ağırlık | `runs/parts-2/weights/best.pt` (en iyi epoch val'e göre seçildi: epoch 44) |

## Sonuç (test seti, maske metrikleri)

| Metrik | Değer |
|---|---|
| mask mAP50 | **0,700** |
| mask mAP50-95 | **0,534** |

`best.pt` val setindeki skora göre seçildi (epoch 44, val mAP50-95 = 0,557); test seti hiçbir seçimde kullanılmadı. Test skoru val'den 0,023 düşük, beklenen bir fark.

## Eğitim eğrisi

| Epoch | train seg_loss | val seg_loss | val mask mAP50-95 |
|---|---|---|---|
| 1 | 2,76 | 2,19 | 0,170 |
| 10 | 1,44 | 1,47 | 0,469 |
| 20 | 1,26 | 1,31 | 0,519 |
| 30 | 1,15 | 1,29 | 0,532 |
| 40 | 1,07 | 1,24 | 0,529 |
| 50 | 0,85 | 1,25 | 0,547 |

- Val skoru 20. epoch'tan sonra yavaş yükseliyor (0,519 → 0,557 en iyi).
- Train kaybı düşmeye devam ederken (1,26 → 0,85) val kaybı 1,25 civarında duruyor: **hafif aşırı öğrenme** başlıyor. Daha uzun eğitim tek başına büyük kazanç getirmez.

## Sınıf bazında skorlar (test, mask mAP50-95)

| Sınıf | Skor | Sınıf | Skor |
|---|---|---|---|
| front_glass | 0,837 | front_right_door | 0,564 |
| front_door | 0,806 | front_light | 0,560 |
| hood | 0,787 | back_right_door | 0,520 |
| back_door | 0,769 | back_left_door | 0,473 |
| front_bumper | 0,744 | front_left_door | 0,445 |
| trunk | 0,735 | front_left_light | 0,403 |
| tailgate | 0,717 | front_right_light | 0,389 |
| back_glass | 0,702 | right_mirror | 0,347 |
| back_bumper | 0,646 | left_mirror | 0,332 |
| back_light | 0,575 | back_left_light | 0,331 |
| | | wheel | 0,315 |
| | | back_right_light | 0,282 |
| | | object | 0,000 |

### En zayıf sınıflar ve güvenilirlik

| Sınıf | Test skoru | Train örneği | Test örneği | Yorum |
|---|---|---|---|---|
| object | 0,000 | 10 | **1** | Test'te tek örnek var; skor **anlamsız**, dikkate alma. |
| back_right_light | 0,282 | 166 | 42 | Yeterli örnek var, gerçek zayıflık. |
| wheel | 0,315 | 601 | 139 | Çok örnek olmasına rağmen zayıf; aşağıya bak. |
| back_left_light | 0,331 | 197 | 49 | Gerçek zayıflık. |
| left_mirror | 0,332 | 354 | 60 | Gerçek zayıflık. |

## Gözlemler

Tahminleri 8 test görüntüsü üzerinde çizdim, **3'ünü gözle inceledim** (bu küçük bir örneklem; aşağıdakiler kesin bulgu değil, ipucudur):

1. **Tekerlek birleşmesi:** Yandan bir görüntüde tek bir `wheel` maskesi iki tekerleği birden kapsıyordu. Bu, `wheel` skorunun düşük olmasını açıklayabilir.
2. **Bölge karışması:** `back_left_door` / `front_left_door` ve `back_door` / `front_door` maskeleri üst üste biniyor.
3. **Sol/sağ örüntüsü (sayılardan):** Yönü olmayan sınıflar iyi (`front_door` 0,806, `hood` 0,787), sol/sağ ayrımı içerenler belirgin biçimde kötü (`front_left_door` 0,445, `back_right_light` 0,282, `left_mirror` 0,332).

**Hipotez (test edilmedi):** Ultralytics varsayılan olarak görüntüleri yatay çevirir (`fliplr=0,5`). Çevirme "sol" bir parçayı "sağ" görünüme sokar ama etiket aynı kalır; bu, sol/sağ sınıflarını birbirine karıştırabilir. Doğrulamak için `fliplr=0` ile yeniden eğitip karşılaştırmak gerekir.

## Deney: aynalamasız eğitim (`fliplr=0`), 2026-12-07

Yukarıdaki hipotezi sınamak için model aynı veri ve ayarlarla, yalnızca `fliplr=0` yapılarak yeniden eğitildi (50 epoch). Ağırlık: `runs/parts-fliplr0-r2/weights/best.pt`.

```
python -m hasar.train_parts --fliplr 0 --name parts-fliplr0-r2
```

Bu deneyden sonra `fliplr=0` eğitim kodunda varsayılan yapıldı. İlk modeli yeniden üretmek için `--fliplr 0.5` verin.

| Test seti (maske) | İlk model | Aynalamasız | Fark |
|---|---|---|---|
| mAP50 | 0,700 | **0,847** | +0,148 |
| mAP50-95 | 0,534 | **0,634** | +0,100 |
| Sağ/sol içeren 10 sınıfın mAP50-95 ortalaması | 0,409 | **0,648** | +0,239 |
| Diğer 12 sınıfın ortalaması (`object` hariç) | 0,683 | 0,676 | -0,007 |

**Sonuç: hipotez destekleniyor.** Kazancın tamamı sağ/sol sınıflarından geliyor (10 sınıfın 10'u yükseldi); diğer sınıflar neredeyse aynı. Ultralytics kaynak kodu da bunu doğruluyor: segmentasyonda yatay aynalama sınıf adlarını değiştirmiyor.

| Sınıf | İlk | Aynalamasız |
|---|---|---|
| front_left_door | 0,445 | 0,776 |
| back_left_light | 0,331 | 0,630 |
| back_left_door | 0,473 | 0,754 |
| back_right_light | 0,282 | 0,557 |
| left_mirror | 0,332 | 0,552 |
| right_mirror | 0,347 | 0,483 |
| wheel | 0,315 | 0,330 |

`wheel` değişmedi; sorunu aynalama değil. `tailgate` 0,717 → 0,648 düştü; nedeni incelenmedi.

Not: İlk deneme 5. epoch'tan sonra `cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDART` ile çöktü. Aynı ayarlarla yeniden başlatılan eğitim sorunsuz bitti; çökmenin nedeni bulunamadı.

## Sınırlamalar

- **Val/test'te artırılmış kopyalar var.** Roboflow aynı kaynaktan döndürülmüş/kırpılmış kopyalar üretmiş. Kaynak bazında bölündüğü için sızıntı yok, ama gerçek telefon fotoğraflarındaki başarı büyük ihtimalle bu sayıdan düşük olur. Gerçek ölçüm için aşama 4'te kendi çekimlerinle araç bazlı bir test seti gerekiyor.
- **Etiket gürültüsü:** Veri keşfinde bazı etiketlerin hatalı olduğunu gördük (örneğin ızgara altında "front_door"). Bu, tavan skoru sınırlar.
- **Tek eğitim, tek tohum:** Güven aralığı yok; 0,01-0,02'lik farklar gürültü olabilir.
- **Aynı aracın farklı fotoğrafları** (ör. `car10`, `car11`) farklı bölümlere düşmüş olabilir; veriden ayıramadık.

## Sayısal hedefler için öneri (karar senin)

Plan, bu hedeflerin baseline ölçüldükten sonra birlikte belirlenmesini söylüyor. Önerim:

| Hedef | Değer |
|---|---|
| Test mask mAP50-95 | ≥ 0,60 (şu an 0,534) |
| En az 20 test örneği olan her sınıfta mask mAP50-95 | ≥ 0,40 |
| Sol/sağ sınıflarının ortalaması | yönsüz sınıflarla farkı yarıya indir |

Denenebilecekler (etkisi ölçülmemiş fikirler): `fliplr=0` ile yeniden eğitim; daha büyük model (`yolo11s-seg` / `yolo11m-seg`, 8 GB'a sığması beklenir); `object` sınıfını çıkarmak veya birleştirmek (1 test örneği); etiket gürültüsünü azaltmak için en zayıf sınıflarda etiket temizliği.
