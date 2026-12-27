import numpy as np

from scripts.make_yolo_dataset import label_line


def parse(line):
    values = np.array(line.split()[1:], float)
    return values[:4], values[4:].reshape(4, 3)


def test_corners_can_be_recovered_from_the_label():
    quad = np.array([[100, 200], [500, 210], [480, 600], [90, 580]], float)
    _, points = parse(label_line(quad, width=720, height=1280, pad=128))
    recovered = points[:, :2] * [720 + 256, 1280 + 256] - 128
    assert np.allclose(recovered, quad, atol=0.01)
    assert (points[:, 2] == 2).all()


def test_corner_just_outside_the_photo_stays_in_the_padding():
    quad = np.array([[-50, 200], [500, 210], [480, 600], [90, 580]], float)
    _, points = parse(label_line(quad, width=720, height=1280, pad=128))
    assert points[:, 2].tolist() == [1, 2, 2, 2]


def test_corner_beyond_the_padding_is_ignored_and_values_stay_legal():
    quad = np.array([[-400, 200], [500, 210], [480, 600], [90, 580]], float)
    box, points = parse(label_line(quad, width=720, height=1280, pad=128))
    assert points[0, 2] == 0
    assert ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all() and ((box >= 0) & (box <= 1)).all()
