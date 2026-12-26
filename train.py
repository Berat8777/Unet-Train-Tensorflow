"""Yol görüntülerindeki şeritleri ayıran U-Net modelini eğitir."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

SIZE = 512


def find_pairs(image_dir, mask_dir):
    """Görüntüleri aynı adlı maskelerle eşleştirir (uzantılar farklı olabilir)."""
    images = {p.stem: p for p in Path(image_dir).iterdir() if p.is_file()}
    masks = {p.stem: p for p in Path(mask_dir).iterdir() if p.is_file()}
    unmatched = images.keys() ^ masks.keys()
    if unmatched:
        print(f"Uyarı: {len(unmatched)} dosyanın eşi yok, kullanılmayacak. Örnek: {sorted(unmatched)[:3]}")
    return [(images[name], masks[name]) for name in sorted(images.keys() & masks.keys())]


def read(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


class LaneDataset(tf.keras.utils.PyDataset):
    """Görüntüleri parça parça okur, böylece hepsinin belleğe sığması gerekmez."""

    def __init__(self, pairs, batch_size, shuffle=False):
        super().__init__()
        self.pairs = list(pairs)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.pairs) / self.batch_size))

    def __getitem__(self, index):
        batch = self.pairs[index * self.batch_size:(index + 1) * self.batch_size]
        images = [cv2.resize(read(image, cv2.IMREAD_COLOR), (SIZE, SIZE)) for image, _ in batch]
        masks = [cv2.resize(read(mask, cv2.IMREAD_GRAYSCALE), (SIZE, SIZE)) for _, mask in batch]
        # Küçültürken oluşan ara değerler atılır: maske yalnızca 0 ve 1 içerir.
        return (np.array(images, np.float32) / 255,
                (np.array(masks) > 127).astype(np.float32)[..., np.newaxis])

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.pairs)


def UNET(input_shape=(SIZE, SIZE, 3), last_activation='sigmoid'):

    inputs = Input(shape=input_shape)

    c1 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(inputs)
    c1 = tf.keras.layers.Dropout(0.1)(c1)
    c1 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)

    c2 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = tf.keras.layers.Dropout(0.1)(c2)
    c2 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)

    c3 = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    c3 = tf.keras.layers.Dropout(0.2)(c3)
    c3 = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)

    c4 = tf.keras.layers.Conv2D(512, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p3)
    c4 = tf.keras.layers.Dropout(0.2)(c4)
    c4 = tf.keras.layers.Conv2D(512, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c4)
    p4 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(c4)

    c5 = tf.keras.layers.Conv2D(1024, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p4)
    c5 = tf.keras.layers.Dropout(0.3)(c5)
    c5 = tf.keras.layers.Conv2D(1024, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c5)

    #Expansive path
    u6 = tf.keras.layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = tf.keras.layers.concatenate([u6, c4])
    c6 = tf.keras.layers.Conv2D(512, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u6)
    c6 = tf.keras.layers.Dropout(0.2)(c6)
    c6 = tf.keras.layers.Conv2D(512, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c6)

    u7 = tf.keras.layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = tf.keras.layers.concatenate([u7, c3])
    c7 = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u7)
    c7 = tf.keras.layers.Dropout(0.2)(c7)
    c7 = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c7)

    u8 = tf.keras.layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = tf.keras.layers.concatenate([u8, c2])
    c8 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u8)
    c8 = tf.keras.layers.Dropout(0.1)(c8)
    c8 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c8)

    u9 = tf.keras.layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = tf.keras.layers.concatenate([u9, c1], axis=3)
    c9 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u9)
    c9 = tf.keras.layers.Dropout(0.1)(c9)
    c9 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c9)

    outputs = Conv2D(1, (1, 1), activation=last_activation, padding='same', kernel_initializer='he_normal')(c9)

    model = Model(inputs=inputs, outputs=outputs)

    # Şerit, görüntünün küçük bir kısmıdır. Doğruluk yanıltıcı olur, bu yüzden şerit için IoU ölçülür.
    iou = tf.keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name='lane_iou')
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=[iou])
    return model


def main():
    parser = argparse.ArgumentParser(description="Şerit bölütleme için U-Net eğitimi")
    parser.add_argument("--images", required=True, help="görüntü klasörü")
    parser.add_argument("--masks", required=True, help="maske klasörü (şerit beyaz, diğer yerler siyah)")
    parser.add_argument("--output", default="unet.keras", help="modelin kaydedileceği dosya (varsayılan: unet.keras)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, help="yalnızca ilk N görüntüyü kullan")
    args = parser.parse_args()

    pairs = find_pairs(args.images, args.masks)[:args.limit]
    if len(pairs) < 2:
        parser.error("Eğitim için aynı adlı en az iki görüntü ve maske gerekir.")
    # Son %20 doğrulamaya ayrılır. Art arda gelen video kareleri böylece iki gruba dağılmaz.
    split = min(int(len(pairs) * 0.8), len(pairs) - 1)
    print(f"{split} görüntü eğitim, {len(pairs) - split} görüntü doğrulama için")

    model = UNET()
    model.summary()
    model.fit(
        LaneDataset(pairs[:split], args.batch_size, shuffle=True),
        validation_data=LaneDataset(pairs[split:], args.batch_size),
        epochs=args.epochs,
        # En yüksek doğrulama IoU değerine ulaşan model kaydedilir.
        callbacks=[tf.keras.callbacks.ModelCheckpoint(
            args.output, monitor='val_lane_iou', mode='max', save_best_only=True, verbose=1)],
    )


if __name__ == "__main__":
    main()
