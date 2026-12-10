# Hasar Verisi (CarDD): Hazırlık Raporu

Tarih: 2026-12-10 · Plan: `docs/superpowers/plans/2026-12-08-asama-2-hasar-modeli.md` (Görev 5)

Lisans: yalnızca araştırma (`docs/data-licenses.md`). Dosyayı (`CarDD_release.zip`) kullanıcı indirdi; izin formu gönderildi ve kabul edildi (kullanıcı bildirimi, 2026-12-10).

## Dönüştürme

`python scripts/prepare_cardd.py` → `data/cardd-yolo`

| Bölüm | Görüntü | Hasar örneği | Atlanan |
|---|---|---|---|
| train | 2.816 | 6.211 | 0 |
| val | 810 | 1.744 | 0 |
| test | 374 | 785 | 0 |

Sınıf adları `configs/damage.yaml` ile birebir aynı. Eksik etiket 0, boş etiket 0, hatalı sınıf 0.

## Sınıf dağılımı (train)

| scratch | dent | crack | lamp broken | glass shatter | tire flat |
|---|---|---|---|---|---|
| 2.560 | 1.806 | 651 | 494 | 475 | 225 |

Dengesiz: en çok olan sınıf en az olanın yaklaşık 11 katı.

## Bölümler arası kopya denetimi

- Kaba özet (8×8 ortalama) 410 çift işaretledi; incelenenlerin çoğu yanlış alarm.
- Çiftler 64×64 gri korelasyonla yeniden sıralandı. 0,97 üstünde tek çift var: `train/000473` ve `val/000798` (aynı fotoğraf). Test bölümünü içeren çiftlerin hiçbiri 0,90'a ulaşmıyor.
- En yüksek 6 çift gözle incelendi: biri gerçek kopya, diğer beşi farklı araçlar.
- Plan gereği yalnızca train↔test kopyaları çıkarılacaktı; bulunmadığı için veri değiştirilmedi.
- **Sınır:** aynı aracın farklı açıdan çekilmiş fotoğraflarını bu yöntem yakalamaz.

## Etiket kontrolü

Train'den 12 rastgele örnek (`runs/explore_cardd`) gözle incelendi: maskeler hasarların üzerine oturuyor, kayma görülmedi. Küçük bir örneklem olduğu için etiket hatası olmadığı anlamına gelmez.
