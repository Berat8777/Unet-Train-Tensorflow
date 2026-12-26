import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import lane


def road(*lanes):
    """Verilen x konumlarında dikey şeritler olan maske"""
    mask = np.zeros((512, 512), np.float32)
    for x in lanes:
        mask[:, x - 8:x + 8] = 1
    return mask


def drive(mask, offset=120, steering=None):
    image = np.zeros((512, 512, 3), np.uint8)
    return lane.track(mask, image, steering or lane.Steering((1.8, 0, 0)), offset)


def test_stays_straight_in_the_middle():
    assert drive(road(100, 412)) == 0


def test_steers_towards_the_middle():
    assert drive(road(40, 340)) == -drive(road(172, 472)) != 0


def test_one_lane_is_enough():
    assert lane.find_target((100, 400), None, 120) == (220, 400)
    assert lane.find_target(None, (400, 400), 120) == (280, 400)


def test_too_few_pixels_are_not_a_lane():
    mask = np.zeros((512, 512), np.float32)
    mask[300:320, 100:140] = 1  # tam 800 piksel
    assert lane.find_lane(mask, lane.LEFT_REGION) is None
    mask[320, 100] = 1
    assert lane.find_lane(mask, lane.LEFT_REGION) is not None


def test_no_steering_without_a_lane():
    steering = lane.Steering((1.8, 0, 0))
    assert drive(road(40, 340), steering=steering) is not None
    assert drive(road(), steering=steering) is None


def test_pid_remembers_previous_frames():
    steering = lane.Steering((0, 1, 0))
    for _ in range(3):
        steering.pid(5, dt=1)
    assert steering.pid(5, dt=1) == -15  # 4 kare boyunca biriken hata, sınıra dayanır
    steering.update(None)
    assert steering.pid.components[1] == 0


@pytest.mark.parametrize("target, angle", [((256, 400), 0), ((156, 412), -45), ((356, 412), 45), ((0, 512), -90)])
def test_target_angle(target, angle):
    assert lane.target_angle(target) == angle


def test_stops_when_the_video_ends(tmp_path, capsys):
    source, output = str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4")
    writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for _ in range(5):
        writer.write(np.zeros((360, 640, 3), np.uint8))
    writer.release()

    import argparse
    parser = argparse.ArgumentParser()
    lane.add_arguments(parser)
    args = parser.parse_args(["--source", source, "--output", output, "--no-window"])
    lane.run(args, lambda frame: (road(100, 412), cv2.resize(frame, (512, 512))), 120)

    assert capsys.readouterr().out.count("Direksiyon") == 5
    assert cv2.VideoCapture(output).get(cv2.CAP_PROP_FRAME_COUNT) == 5


def test_missing_source_is_reported(tmp_path):
    import argparse
    parser = argparse.ArgumentParser()
    lane.add_arguments(parser)
    with pytest.raises(SystemExit):
        lane.run(parser.parse_args(["--source", str(tmp_path / "yok.mp4"), "--no-window"]), None, 120)
