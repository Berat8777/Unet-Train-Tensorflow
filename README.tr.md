# U-Net ile şerit bölütleme

🇬🇧 [Read in English](README.md)

[![CI](https://github.com/Berat8777/Unet-Train-Tensorflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Berat8777/Unet-Train-Tensorflow/actions/workflows/ci.yml)

Yol görüntülerinde şeritleri piksel düzeyinde ayıran bir U-Net modelinin eğitimi ve bu modelle şerit takibi. İlk sürümünü Şubat 2024'te, Türkiye ikincisi olduğumuz **TEKNOFEST Robotaksi 2024** yarışması için yazdım.

## Dosyalar

| Dosya | Ne yapıyor? |
|---|---|
| `train.py` | 512x512 görüntü ve maskelerle U-Net eğitir |
| `pred.py` | Eğitilen modelle video veya kamera görüntüsünde şeridi bulur |
| `lane.py` | Şerit maskesinden hedef noktayı ve direksiyon değerini hesaplar |

## Model

- Dört kademeli kodlayıcı ve kod çözücü, 64'ten 1024'e kadar filtre
- Aşırı öğrenmeye karşı dropout
- Kayıp fonksiyonu: binary cross-entropy
- Optimizasyon: Adam, öğrenme oranı 0,0001
- Başarı ölçüsü: şerit piksellerinin IoU değeri. Doğrulama IoU değeri en yüksek olan model kaydedilir

## Çalıştırma

```bash
pip install -r requirements.txt

python train.py --images veri/frames --masks veri/lane-masks --output unet.keras
python pred.py --model unet.keras --source yol.mp4
```

Her görüntünün aynı adlı bir maskesi olmalı; maskede şerit beyaz, diğer yerler siyahtır. Dosya adı sırasındaki son %20 doğrulamaya ayrılır. `--source 0` kamerayı açar, `--output sonuc.mp4 --no-window` sonucu videoya yazar. İki betiğin bütün seçenekleri için `--help`.

## Bilinen sorunlar

- Direksiyon değeri hesaplanıyor ama araca gönderilmiyor.
- Şerit bölgeleri sabit, kamera konumu değişirse yeniden ayarlanmalı.
- PID denetleyicinin varsayılan olarak yalnızca oransal terimi açık (`--pid 1.8 0 0`). İntegral ve türev katsayıları araçta veya simülasyonda ayarlanmalı.
- Sonuç ölçümü henüz yayınlanmadı.
