"""Şerit maskesinden hedef noktayı ve direksiyon değerini hesaplar."""

import math

import cv2
import numpy as np
from simple_pid import PID

SIZE = 512
CENTER = SIZE // 2
MIN_PIXELS = 800  # bir şeridin görünüyor sayılması için gereken piksel sayısı

# Şeritlerin arandığı bölgeler. Kamera konumu değişirse yeniden ayarlanmalı.
LEFT_REGION = np.array([(0, 290), (197, 290), (197, 512), (0, 512)])
RIGHT_REGION = np.array([(315, 290), (512, 290), (512, 512), (315, 512)])

WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
GREEN = (0, 255, 0)
REGION_COLOR = (69, 15, 28)


def find_lane(mask, region):
    """Bölgedeki şerit piksellerinin ağırlık merkezi. Yeterli piksel yoksa None."""
    area = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(area, [region], 1)
    lane = np.where(area == 1, mask, 0).astype(np.float32)
    if np.count_nonzero(lane > 0.01) <= MIN_PIXELS:
        return None
    moments = cv2.moments(lane)
    return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])


def find_target(left, right, offset):
    """Aracın gitmesi gereken nokta. İki şerit de yoksa None."""
    if left and right:
        return (left[0] + right[0]) // 2, (left[1] + right[1]) // 2
    if left:
        return left[0] + offset, left[1]
    if right:
        return right[0] - offset, right[1]
    return None


def target_angle(target):
    """Görüntünün alt ortasından hedefe olan açı (derece). Sol negatif, sağ pozitif."""
    x, y = target
    return int(math.degrees(math.atan2(x - CENTER, SIZE - y)))


class Steering:
    """Açıyı -1 ile 1 arasında bir direksiyon değerine çevirir."""

    def __init__(self, gains):
        # Tek bir PID nesnesi kullanılır: I ve D terimleri önceki kareleri hatırlamalı.
        self.pid = PID(*gains, setpoint=0, output_limits=(-15, 15))

    def update(self, angle):
        """angle None ise şerit yoktur: değer üretilmez ve PID geçmişi silinir."""
        if angle is None:
            self.pid.reset()
            return None
        output = self.pid(angle)
        if angle > 8:
            output -= 6
        elif angle < -8:
            output += 6
        return output / 90


def track(mask, image, steering, offset):
    """Bir kareyi işler, sonucu image üzerine çizer ve direksiyon değerini döndürür.

    mask: 512x512, şerit pikselleri 1'e, diğerleri 0'a yakın. image: 512x512 BGR.
    """
    for region in (LEFT_REGION, RIGHT_REGION):
        cv2.polylines(image, [region], True, REGION_COLOR, 3)

    left = find_lane(mask, LEFT_REGION)
    right = find_lane(mask, RIGHT_REGION)
    for name, lane in (("Sol M", left), ("Sag M", right)):
        if lane:
            cv2.circle(image, lane, 3, WHITE, -1)
            cv2.putText(image, name, lane, cv2.FONT_HERSHEY_COMPLEX, 0.5, WHITE, 1)

    target = find_target(left, right, offset)
    if target is None:
        cv2.putText(image, "Serit yok", (10, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, YELLOW, 2)
        return steering.update(None)

    angle = target_angle(target)
    cv2.line(image, (target[0], SIZE), (target[0], 400), YELLOW, 3)
    cv2.line(image, (CENTER, SIZE), (target[0], 400), GREEN, 3)
    cv2.putText(image, f"{angle} derece", (target[0], 400), cv2.FONT_HERSHEY_SIMPLEX, 1, YELLOW, 1, cv2.LINE_AA)
    return steering.update(angle)


def add_arguments(parser):
    parser.add_argument("--source", default="0", help="video dosyası veya kamera numarası (varsayılan: 0)")
    parser.add_argument("--output", help="sonucun yazılacağı video dosyası, örneğin sonuc.mp4")
    parser.add_argument("--no-window", action="store_true", help="pencere açma")
    parser.add_argument("--pid", nargs=3, type=float, default=(1.8, 0, 0), metavar=("P", "I", "D"),
                        help="PID katsayıları (varsayılan: 1.8 0 0)")


def run(args, predict, offset):
    """Videoyu kare kare işler. predict(frame) -> (maske, çizim yapılacak görüntü)"""
    capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not capture.isOpened():
        raise SystemExit(f"Görüntü kaynağı açılamadı: {args.source}")
    steering = Steering(args.pid)
    writer = None
    timer = cv2.TickMeter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break  # video bitti veya kamera bağlantısı koptu
            timer.start()
            mask, image = predict(frame)
            value = track(mask, image, steering, offset)
            timer.stop()
            print("Şerit yok" if value is None else f"Direksiyon: {value:+.3f}")
            cv2.putText(image, f"FPS: {timer.getFPS():.1f}", (5, 30), cv2.FONT_HERSHEY_COMPLEX, 1, GREEN, 2)

            if args.output:
                if writer is None:
                    fps = capture.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE))
                writer.write(image)
            if not args.no_window:
                cv2.imshow("Serit takibi", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
