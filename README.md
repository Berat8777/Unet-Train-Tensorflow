# Lane segmentation with U-Net

🇹🇷 [Türkçe oku](README.tr.md)

Training code for a U-Net model that segments lanes in road images at pixel level, plus lane tracking with that model. I wrote the first version in February 2024 for the **TEKNOFEST Robotaxi 2024** competition, where our team placed second in Türkiye.

## Files

| File | What it does |
|---|---|
| `train.py` | Trains the U-Net on 512x512 images and masks |
| `pred.py` | Finds the lane in a video with the trained model, then calculates the target point and steering angle |

## Model

- Four-level encoder and decoder, with 64 to 1024 filters
- Dropout against overfitting
- Loss function: binary cross-entropy
- Optimizer: Adam, learning rate 0.0001

## Running it

```bash
pip install tensorflow opencv-python numpy
python train.py
```

Change the image, mask and save paths in `train.py` to match your computer. `pred.py` also needs ROS and `simple-pid`.

## Known issues

- Training uses only the first 100 images.
- The image and mask lists are not sorted. They should be sorted by file name so that the pairs always match.
- Accuracy is used as the metric. Lanes cover only a small part of the image, so IoU would be a better measure.
- In current TensorFlow versions, `Adam(lr=...)` must be written as `Adam(learning_rate=...)`.
- No measured results have been published yet.
