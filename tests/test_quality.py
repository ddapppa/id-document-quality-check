import numpy as np
import pandas as pd
import pytest

from scripts.make_quality_dataset import EXTRA_VARIANTS, apply_recipe, draw_recipe, normal_light
from src import degrade
from src.dataset import split_of
from src.quality import DARK_UP_TO, LABELS, LIT_FROM, light_amount, quality_signals
from src.quality_evaluation import LABELS_DIR, best_threshold, choose_thresholds, measure_labels
from src.quality_model import to_input


def text_like_image():
    image = np.full((504, 800, 3), 200, np.uint8)
    for y in range(40, 480, 30):
        image[y:y + 12, 40:760:8] = 30
    return image


def test_defocus_lowers_sharpness_and_darkness_lowers_light():
    image = text_like_image()
    assert quality_signals(degrade.defocus(image, 3.0))["sharpness"] < 0.5 * quality_signals(image)["sharpness"]
    assert np.isclose(light_amount(degrade.expose(image, 0.4)), 0.4 * light_amount(image), rtol=0.05)


def test_best_threshold_separates_the_two_groups():
    limit = best_threshold(pd.Series([0, 1, 0, 1]), pd.Series([0.1, 0.8, 0.3, 0.6]))
    assert 0.3 < limit < 0.6


def test_thresholds_use_certain_val_images_only():
    table = pd.DataFrame({"split": ["val"] * 4 + ["train"], **{label: [0, 1, 1, np.nan, 1] for label in LABELS},
                          **{f"score_{label}": [0.3, 0.7, 0.9, 0.95, 0.1] for label in LABELS}})
    assert all(0.3 < limit < 0.7 for limit in choose_thresholds(table).values())


def test_unsure_labels_are_not_counted():
    table = pd.DataFrame({"source": "real_photo", "split": "val", **{label: [1, 0, np.nan] for label in LABELS},
                          **{f"score_{label}": [0.9, 0.8, 0.9] for label in LABELS}})
    row = measure_labels(table, dict.fromkeys(LABELS, 0.5)).loc[("real_photo", "val", "blur")]
    assert (row["images"], row["found"], row["false_alarms"], row["missed"]) == (2, 1, 1, 0)
    assert row["precision"] == 0.5 and row["recall"] == 1.0


def test_model_input_has_the_expected_shape():
    assert to_input(text_like_image()).shape == (3, 320, 512)


@pytest.mark.parametrize("label", LABELS)
def test_noise_and_compression_do_not_reveal_the_label(label):
    """Versi pertama memberi foto gelap lebih banyak bintik, lalu model menghafal bintiknya."""
    recipes = pd.DataFrame([draw_recipe(np.random.default_rng(seed)) for seed in range(3000)]).astype(float)
    assert recipes[["noise", "jpeg_quality"]].corrwith(recipes[label]).abs().max() < 0.1


def test_made_images_follow_the_light_rule_of_real_photos():
    normal = text_like_image()
    dim_photo = degrade.expose(normal, 0.7)  # foto bersih yang memang sedikit lebih redup dari dokumen sejenis
    for light in (0.2, DARK_UP_TO, LIT_FROM, 1.2):
        recipe = {"glare": False, "shake": 0.0, "defocus": 0.0, "noise": 1.0, "light": light}
        made = apply_recipe(dim_photo, recipe, 0.7, np.random.default_rng(0))
        assert np.isclose(light_amount(made) / light_amount(normal), light, rtol=0.05)


def test_real_train_examples_are_unique_and_never_come_from_val_or_test():
    frames = pd.read_csv(LABELS_DIR / "train_frames.csv")
    assert not frames.duplicated(["document_type", "number", "frame"]).any()
    assert set(frames["material"]) < set(EXTRA_VARIANTS)
    assert {split_of(*key) for key in zip(frames["document_type"], frames["number"])} == {"train"}


def test_real_glare_is_labelled_but_not_painted_twice():
    image = text_like_image()
    for seed in range(200):
        recipe = draw_recipe(np.random.default_rng(seed), "glare_photo")
        assert recipe["glare"] and not recipe["dark"] and not recipe["overexposed"]
    plain = {"glare": True, "shake": 0.0, "defocus": 0.0, "noise": 0.5, "light": 1.0}
    painted, untouched = (light_amount(apply_recipe(image, plain, 1.0, np.random.default_rng(0), m)) for m in ("clean_photo", "glare_photo"))
    assert np.isclose(untouched, light_amount(image), rtol=0.02) and painted > 1.02 * untouched


def test_real_glare_stays_white_when_the_photo_gets_darker():
    image = text_like_image()
    image[:, 300:360] = 255
    recipe = {"glare": True, "shake": 0.0, "defocus": 0.0, "noise": 0.5, "light": 0.65}
    made = apply_recipe(image, recipe, 1.3, np.random.default_rng(0), "glare_photo")
    assert made[:, 305:355].mean() > 250 and made[:35, :30].mean() < 160
    assert degrade.expose(image, 0.5).max() < 200  # tanpa headroom pantulannya menjadi abu-abu
    edge = np.full((40, 40, 3), (255, 248, 238), np.uint8)  # tepi pantulan yang sedikit kekuningan
    red, green, blue = degrade.expose(edge, 0.5, headroom=4.0)[20, 20].astype(int)
    assert red >= green >= blue and red - blue < 25  # tidak berubah menjadi warna-warni


def test_soft_frames_are_never_made_a_little_softer():
    recipes = pd.DataFrame([draw_recipe(np.random.default_rng(seed), "soft_frame") for seed in range(300)])
    assert (recipes.loc[~recipes["blur"], ["defocus", "shake"]] == 0).all(axis=None)
    assert (recipes.loc[recipes["blur"], ["defocus", "shake"]].max(axis=1) >= 2).all()


def test_normal_light_never_uses_val_or_test_photos():
    photos = pd.DataFrame({"document_type": ["esp_id"] * 4 + ["alb_id"], "split": ["train", "train", "val", "test", "test_unseen"],
                           "light": [0.4, 0.4, 0.9, 0.9, 0.5]})
    assert normal_light(photos).to_dict() == {"alb_id": 0.5, "esp_id": 0.4}
