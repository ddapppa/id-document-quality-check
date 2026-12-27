"""Baca data paspor dari dua baris kode di bagian bawahnya (MRZ, standar ICAO 9303).

Baris pertama berisi nama. Baris kedua berisi nomor, kewarganegaraan, tanggal lahir, jenis kelamin, dan masa berlaku.
Nomor dan kedua tanggal punya angka pemeriksa, jadi salah baca di sana langsung ketahuan. Nama tidak punya, dan huruf
khusus seperti Š ditulis tanpa tanda, jadi nama tetap perlu dicek pemiliknya.
"""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from src import geometry
from src.inference import open_session

PAGE_SIZE = (1600, 1126)  # dua kali ukuran biasa, supaya huruf kodenya cukup besar
CODE_FROM = 0.74          # kedua baris kode selalu berada di bawah batas ini
LETTER_HEIGHT = 36        # tinggi huruf kode pada PAGE_SIZE, dalam piksel
NAME_CUTS, NUMBER_CUTS = (18, 21), (21, 24, 18)  # setengah tinggi potongan setiap baris, dalam piksel
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
SAME_SHAPE = {"O": "0", "I": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}  # huruf dan angka yang mudah tertukar
TO_DIGITS, TO_LETTERS = str.maketrans(SAME_SHAPE), str.maketrans({digit: letter for letter, digit in SAME_SHAPE.items()})


@dataclass(frozen=True)
class PassportData:
    surname: str
    given_names: str
    number: str
    nationality: str
    birth_date: date
    sex: str
    expiry_date: date


def check_digit(text: str) -> int:
    """Angka 0-9 bernilai sama, A-Z bernilai 10-35, dan < bernilai 0. Semuanya dikali 7, 3, 1 bergantian."""
    values = [0 if character == "<" else int(character, 36) for character in text]
    return sum(value * (7, 3, 1)[i % 3] for i, value in enumerate(values)) % 10


def to_date(text: str, latest: date = date.max) -> date | None:
    """YYMMDD menjadi tanggal tahun 2000-an, atau 1900-an kalau tanggal itu melewati latest."""
    year, month, day = 2000 + int(text[:2]), int(text[2:4]), int(text[4:])
    try:
        found = date(year, month, day)
        return found if found <= latest else date(year - 100, month, day)
    except ValueError:
        return None


def parse(first: str, second: str, today: date | None = None) -> PassportData | None:
    """None kalau angka pemeriksanya tidak cocok atau isinya tidak masuk akal."""
    number, nationality, sex = second[:9], second[10:13].translate(TO_LETTERS), second[20:21]
    birth, expiry = second[13:19].translate(TO_DIGITS), second[21:27].translate(TO_DIGITS)
    checks = [second[i:i + 1].translate(TO_DIGITS) for i in (9, 19, 27)]
    if len(second) < 28 or not (birth + expiry + "".join(checks)).isdigit() or sex not in "MF<":
        return None
    if any(check_digit(text) != int(check) for text, check in zip((number, birth, expiry), checks)):
        return None

    # Nama dimulai setelah kode negara, biasanya P<LVA. Tanda < di depannya kadang tidak terbaca, jadi negaranya dicari.
    country = first.find(nationality, 1, 6)
    surname, _, given_names = first[country + 3 if country > 0 else 5:].partition("<<")
    birth_date, expiry_date = to_date(birth, latest=today or date.today()), to_date(expiry)
    if not (first.startswith("P") and surname and birth_date and expiry_date):
        return None
    clean = [text.replace("<", " ").strip() for text in (surname, given_names.split("<<")[0], number, nationality)]
    return PassportData(*clean, birth_date, sex.replace("<", ""), expiry_date)


def line_scores(strokes: np.ndarray, tops: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    """Tinggi kalau ada tulisan di baris top dan top + pitch, tetapi kosong di antaranya. Satu baris hasil per pitch."""
    rows = strokes.mean(axis=1)
    text, gap = (np.convolve(rows, np.ones(size) / size, "same") for size in (LETTER_HEIGHT, LETTER_HEIGHT // 2))
    return np.array([text[tops] + text[tops + pitch] - 2 * gap[tops + pitch // 2] for pitch in pitches])


def find_lines(code: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Datarkan kedua baris kode, lalu kembalikan gambarnya beserta titik tengah baris pertama dan kedua."""
    height, width = code.shape[:2]
    strokes = cv2.morphologyEx(cv2.cvtColor(code, cv2.COLOR_RGB2GRAY), cv2.MORPH_BLACKHAT, np.ones((21, 21), np.uint8))
    edges, tops, pitches = np.linspace(60, width - 60, 11).astype(int), np.arange(50, 180), np.arange(60, 92)
    parts = np.array([line_scores(strokes[:, a:b], tops, pitches) for a, b in zip(edges, edges[1:])])  # bagian x pitch x top
    best = int(parts.max(axis=2).sum(axis=0).argmax())
    pitch, parts = int(pitches[best]), parts[:, best]

    # Kertas paspor sering miring atau melengkung. Barisnya diikuti dari bagian yang paling jelas ke kiri dan ke kanan.
    start = int(parts.max(axis=1).argmax())
    found = {start: int(parts[start].argmax())}
    for step, stop in ((1, len(parts)), (-1, -1)):
        for i in range(start + step, stop, step):
            low = max(found[i - step] - 9, 0)
            found[i] = low + int(parts[i, low:found[i - step] + 10].argmax())
    path = tops[[found[i] for i in range(len(parts))]]
    curve = np.polyfit((edges[:-1] + edges[1:]) / 2, path, 2, w=np.maximum(parts.max(axis=1), 0) + 1e-6)

    top = int(np.median(path))
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    flat = cv2.remap(code, x, y + np.polyval(curve, x).astype(np.float32) - top, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return flat, top, top + pitch


class OnnxTextReader:
    """Pembaca tulisan PP-OCRv4 dari PaddleOCR. Hanya huruf yang mungkin muncul yang dipertimbangkan."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        self.session = open_session(path, threads)
        self.input_name = self.session.get_inputs()[0].name
        characters = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.index = {character: i for i, character in enumerate(characters, start=1)}  # 0 berarti tidak ada huruf

    def twins(self, character: str, allowed: str) -> list[int]:
        """Kolom satu huruf beserta kembarannya: huruf kecil, huruf lebar, dan angka yang bentuknya sama."""
        names = {character, character.lower(), chr(ord(character) + 0xFEE0)}
        if SAME_SHAPE.get(character, character) not in allowed:
            names.add(SAME_SHAPE[character])
        return [self.index[name] for name in names if name in self.index]

    def read(self, line: np.ndarray, allowed: str) -> str:
        width = round(line.shape[1] * 48 / line.shape[0])  # model ini dilatih dengan tulisan setinggi 48 piksel
        resized = cv2.resize(line, (width, 48), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        batch = resized.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        scores = self.session.run(None, {self.input_name: batch})[0][0]  # satu baris per potongan lebar, satu kolom per huruf
        best = np.argmax([scores[:, 0], *(scores[:, self.twins(character, allowed)].sum(axis=1) for character in allowed)], axis=0)
        changed = np.append(True, best[1:] != best[:-1])  # huruf yang sama berturut-turut adalah satu huruf
        return "".join(allowed[i - 1] for i in best[changed] if i)


def name_quality(text: str) -> tuple[int, int]:
    """Makin besar makin baik. Setelah nama depan seharusnya hanya ada tanda <, jadi huruf di sana pasti salah baca."""
    letters = [len(part.replace("<", "")) for part in text.split("<<")]
    return -sum(letters[2:]), sum(letters[:2])  # kesalahan lain hampir selalu berupa huruf yang hilang


def read_code(code: np.ndarray, reader: OnnxTextReader) -> PassportData | None:
    """Data dari gambar bagian bawah paspor yang sudah diluruskan."""
    flat, first, second = find_lines(code)
    names = [reader.read(flat[first - cut:first + cut], LETTERS + "<") for cut in NAME_CUTS]
    names = [text for text in names if text.startswith("P") and "<<" in text]
    if not names:
        return None  # kartu identitas dan paspor tanpa kode berhenti di sini
    best = max(names, key=name_quality)
    for cut in NUMBER_CUTS:
        data = parse(best, reader.read(flat[second - cut:second + cut], LETTERS + DIGITS + "<"))
        if data:
            return data
    return None


def read_passport(photo: np.ndarray, quad: np.ndarray, reader: OnnxTextReader) -> PassportData | None:
    """Data dari foto RGB dan empat sudut dokumennya. None kalau tidak ada kode yang terbaca dengan pasti."""
    page = geometry.rectify(photo, quad, *PAGE_SIZE)
    return read_code(page[int(PAGE_SIZE[1] * CODE_FROM):], reader)
