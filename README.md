# Lane segmentation with U-Net

🇹🇷 [Türkçe oku](README.tr.md)

[![CI](https://github.com/Berat8777/Unet-Train-Tensorflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Berat8777/Unet-Train-Tensorflow/actions/workflows/ci.yml)

Training code for a U-Net model that segments lanes in road images at pixel level, plus lane tracking with that model. I wrote the first version in February 2024 for the **TEKNOFEST Robotaxi 2024** competition, where our team placed second in Türkiye.

## Files

| File | What it does |
|---|---|
| `train.py` | Trains the U-Net on 512x512 images and masks |
| `pred.py` | Finds the lane in a video or camera image with the trained model |
| `lane.py` | Calculates the target point and steering value from the lane mask |

## Model

- Four-level encoder and decoder, with 64 to 1024 filters
- Dropout against overfitting
- Loss function: binary cross-entropy
- Optimizer: Adam, learning rate 0.0001
- Metric: IoU of the lane pixels. The model with the best validation IoU is saved

## Running it

```bash
pip install -r requirements.txt

python train.py --images data/frames --masks data/lane-masks --output unet.keras
python pred.py --model unet.keras --source road.mp4
```

Each image needs a mask with the same file name, with white lanes on black. The last 20% of the images, in file name order, are used for validation. `--source 0` opens the camera, and `--output result.mp4 --no-window` writes the result to a video. `--help` lists every option of both scripts.

## Known issues

- The steering value is calculated but not sent to the vehicle.
- The lane regions are fixed and must be adjusted again if the camera position changes.
- Only the proportional term of the PID controller is on by default (`--pid 1.8 0 0`). The integral and derivative gains have to be tuned on the vehicle or in simulation.
- No measured results have been published yet.
