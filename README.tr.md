# U-Net ile şerit bölütleme

🇬🇧 [Read in English](README.md)

Yol görüntülerinde şeritleri piksel düzeyinde ayıran bir U-Net modelinin eğitimi ve bu modelle şerit takibi. İlk sürümünü Şubat 2024'te, Türkiye ikincisi olduğumuz **TEKNOFEST Robotaksi 2024** yarışması için yazdım.

## Dosyalar

| Dosya | Ne yapıyor? |
|---|---|
| `train.py` | 512x512 görüntü ve maskelerle U-Net eğitir |
| `pred.py` | Eğitilen modelle videoda şeridi bulur, hedef noktayı ve direksiyon açısını hesaplar |

## Model

- Dört kademeli kodlayıcı ve kod çözücü, 64'ten 1024'e kadar filtre
- Aşırı öğrenmeye karşı dropout
- Kayıp fonksiyonu: binary cross-entropy
- Optimizasyon: Adam, öğrenme oranı 0,0001

## Çalıştırma

```bash
pip install tensorflow opencv-python numpy
python train.py
```

`train.py` içindeki görüntü, maske ve kayıt yollarını kendi bilgisayarına göre değiştir. `pred.py` ek olarak ROS ve `simple-pid` ister.

## Bilinen sorunlar

- Eğitim yalnızca ilk 100 görüntüyle yapılıyor.
- Görüntü ve maske listeleri sıralanmıyor. Eşleşmenin bozulmaması için dosya adına göre sıralanmalı.
- Başarı ölçüsü olarak doğruluk kullanılıyor. Şerit, görüntünün küçük bir kısmı olduğu için IoU daha doğru bir ölçü olur.
- Güncel TensorFlow sürümlerinde `Adam(lr=...)` yerine `Adam(learning_rate=...)` yazılmalı.
- Sonuç ölçümü henüz yayınlanmadı.
