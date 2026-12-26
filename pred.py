"""Eğitilen U-Net modeliyle videoda şerit takibi. Ali Berat Algün"""

import argparse

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from lane import SIZE, add_arguments, run

LANE_OFFSET = 200  # tek şerit görünürken şeritten uzaklık (piksel)
LANE_COLOR = np.array([0, 0, 164])


def load_predictor(path):
    model = load_model(path, compile=False)  # model hazır, yeniden derlemeye gerek yok

    def predict(frame):
        frame = cv2.resize(frame, (SIZE, SIZE))
        batch = frame[np.newaxis].astype(np.float32) / 255
        mask = model(batch, training=False).numpy().reshape(SIZE, SIZE)
        # Şerit olasılığı yükseldikçe piksel kırmızıya yaklaşır.
        weight = mask[..., np.newaxis]
        return mask, (frame * (1 - weight) + LANE_COLOR * weight).astype(np.uint8)

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="U-Net ile şerit takibi")
    parser.add_argument("--model", default="unet.keras", help="model dosyası (varsayılan: unet.keras)")
    add_arguments(parser)
    args = parser.parse_args()
    run(args, load_predictor(args.model), LANE_OFFSET)
