import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("tensorflow")
sys.path.insert(0, str(Path(__file__).parent.parent))
import train


@pytest.fixture
def data(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    for number in (10, 2, 1):
        name = f"{number:03}"
        cv2.imwrite(str(tmp_path / "images" / f"{name}.png"), np.full((20, 20, 3), number, np.uint8))
        cv2.imwrite(str(tmp_path / "masks" / f"{name}.png"), np.full((20, 20), 255 if number == 2 else 0, np.uint8))
    return tmp_path


def test_pairs_have_the_same_name_and_are_sorted(data):
    (data / "images" / "999.png").write_bytes(b"no mask")
    pairs = train.find_pairs(data / "images", data / "masks")
    assert [image.stem for image, _ in pairs] == [mask.stem for _, mask in pairs] == ["001", "002", "010"]


def test_batches(data):
    dataset = train.LaneDataset(train.find_pairs(data / "images", data / "masks"), batch_size=2)
    images, masks = dataset[0]
    assert len(dataset) == 2
    assert images.shape == (2, 512, 512, 3) and masks.shape == (2, 512, 512, 1)
    assert images[1].max() == pytest.approx(2 / 255)
    assert masks[0].max() == 0 and masks[1].min() == 1


def test_broken_image_is_reported(data):
    (data / "images" / "001.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="001"):
        train.LaneDataset(train.find_pairs(data / "images", data / "masks"), batch_size=2)[0]
