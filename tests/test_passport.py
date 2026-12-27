"""Contoh kodenya dari standar ICAO 9303: paspor negara khayalan Utopia."""
from datetime import date

import cv2
import numpy as np
import pytest

from src.passport import DIGITS, LETTERS, OnnxTextReader, PassportData, check_digit, find_lines, name_quality, parse, to_date

FIRST = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
SECOND = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
TODAY = date(2026, 12, 27)


@pytest.mark.parametrize("text, digit", [("L898902C3", 6), ("740812", 2), ("120415", 9), ("ZE184226B<<<<<", 1)])
def test_check_digit_follows_the_standard(text, digit):
    assert check_digit(text) == digit


def test_every_field_is_taken_from_its_place():
    assert parse(FIRST, SECOND, TODAY) == PassportData("ERIKSSON", "ANNA MARIA", "L898902C3", "UTO", date(1974, 8, 12), "F", date(2012, 4, 15))


@pytest.mark.parametrize("place", [*range(10), *range(13, 20), *range(21, 28)])
def test_one_misread_character_is_noticed(place):
    wrong = "4" if SECOND[place] == "3" else "3"
    assert parse(FIRST, SECOND[:place] + wrong + SECOND[place + 1:], TODAY) is None


def test_similar_characters_are_fixed_by_their_place():
    """Tanggal hanya berisi angka dan negara hanya berisi huruf, jadi O dan 0 di sana bisa dibetulkan."""
    assert parse(FIRST, SECOND.replace("UTO740812", "UT074O8I2"), TODAY) == parse(FIRST, SECOND, TODAY)


def test_name_keeps_its_first_letter_when_a_sign_before_it_is_lost():
    assert parse(FIRST.replace("P<", "P", 1), SECOND, TODAY).surname == "ERIKSSON"


@pytest.mark.parametrize("first, second", [("", ""), (FIRST, SECOND[:27]), ("P<UTO<<<<<<<", SECOND), ("KARTU<<BIASA", SECOND)])
def test_incomplete_code_gives_nothing(first, second):
    assert parse(first, second, TODAY) is None


@pytest.mark.parametrize("text, expected", [("261227", TODAY), ("261228", date(1926, 12, 28)), ("000229", date(2000, 2, 29)), ("991301", None)])
def test_birth_date_is_never_in_the_future(text, expected):
    assert to_date(text, latest=TODAY) == expected


def test_expiry_date_may_be_in_the_future():
    assert to_date("350101") == date(2035, 1, 1)


def test_name_with_a_clean_ending_wins_then_the_longest():
    names = ["P<UTOERIKSSONK<ANNA<<CC<<C", "P<UTOERIKSSON<<ANN<<<<", "P<UTOERIKSSON<<ANNA<<<<"]
    assert max(names, key=name_quality) == names[2]


@pytest.mark.parametrize("slope, bend", [(0, 0), (0.03, 0), (-0.03, 0), (0.01, 14)])
def test_tilted_and_bent_lines_become_straight(slope, bend):
    code = np.full((293, 1600, 3), 230, np.uint8)
    for x in range(30, 1560, 35):  # setiap huruf digambar sebagai kotak
        shift = slope * (x - 800) + bend * ((x - 800) / 800) ** 2
        for center in (115 + shift, 190 + shift):
            cv2.rectangle(code, (x, round(center) - 16), (x + 18, round(center) + 16), (30, 30, 30), 5)
    flat, first, second = find_lines(code)
    for part in np.array_split(flat[:, 40:1560, 0] < 130, 8, axis=1):
        rows = np.flatnonzero(part.any(axis=1))
        for center in (first, second):
            assert abs(rows[abs(rows - center) < 30].mean() - center) < 4


def test_scores_become_text():
    class FakeSession:
        def run(self, _, inputs):
            assert inputs["x"].shape == (1, 3, 48, 640)
            return [np.eye(6)[["-ABO0<".index(character) for character in "AA-AB0<<-<"]][None]]  # tanda - berarti tidak ada huruf

    reader = OnnxTextReader.__new__(OnnxTextReader)
    reader.session, reader.input_name, reader.index = FakeSession(), "x", {character: i for i, character in enumerate("ABO0<", start=1)}
    line = np.zeros((36, 480, 3), np.uint8)
    assert reader.read(line, LETTERS + DIGITS + "<") == "AAB0<<"
    assert reader.read(line, LETTERS + "<") == "AABO<<"  # nama tidak berisi angka, jadi 0 dibaca O
