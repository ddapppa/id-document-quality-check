import cv2
import numpy as np

from src import baseline, geometry


def test_finds_a_clear_card_on_a_plain_table():
    image = np.full((800, 600, 3), 60, np.uint8)
    card = np.float32([[150, 300], [450, 320], [440, 510], [140, 490]])
    cv2.fillPoly(image, [card.astype(np.int32)], (230, 230, 220))
    assert geometry.quad_iou(baseline.find_document(image), card) > 0.9


def test_returns_none_when_there_is_nothing_to_find():
    assert baseline.find_document(np.full((800, 600, 3), 60, np.uint8)) is None
