"""Halaman demo dijalankan tanpa browser, dengan model yang sebenarnya. Paspornya tiruan dari dataset MIDV-2020."""
import pytest

from src import config

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def page():
    page = AppTest.from_file(config.ROOT / "streamlit_app" / "demo.py", default_timeout=60).run()
    assert not page.exception
    return page


def click(page, *labels):
    for label in labels:
        [button] = [button for button in page.button if button.label == label]
        button.click().run()
        assert not page.exception


def test_corrected_name_is_marked_for_a_second_check(page):
    click(page, "Foto ulang", "Foto ulang", "Lanjut")
    page.text_input(key="surname").input("CELMIŅŠ").run()
    click(page, "Data sudah benar")
    assert "Nama belakang" in page.warning[0].value and "Nomor paspor" not in page.warning[0].value
    click(page, "Ulangi simulasi", "Foto ulang")


def test_data_can_be_sent_as_it_was_read(page):
    click(page, "Foto ulang", "Foto ulang", "Lanjut", "Data sudah benar")
    assert not page.warning


def test_every_sample_photo_can_be_tried(page):
    choices = page.segmented_control[0]
    for name in choices.options[:-1]:  # yang terakhir untuk mengunggah foto
        page.segmented_control[0].set_value(name).run()
        assert not page.exception
