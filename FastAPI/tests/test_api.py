"""API diuji dengan model pengganti, jadi tes ini tidak butuh file model."""
import base64
import io

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.core.config import Settings
from app.main import app
from app.services.document_service import DocumentService
from src.config import ROOT
from src.detector import Detection
from src.quality import LABELS

CARD = np.array([[0.2, 0.3], [0.8, 0.3], [0.8, 0.584], [0.2, 0.584]])  # berbentuk kartu pada foto 600 x 800


class FakeDetector:
    corners, confidence = CARD, 0.9

    def find(self, image, minimum_confidence):
        height, width = image.shape[:2]
        return Detection(self.corners * [width, height], self.confidence) if self.confidence >= minimum_confidence else None


class FakeQuality:
    problems: dict = {}

    def score(self, document):
        return {label: self.problems.get(label, 0.1) for label in LABELS}


class FakeReader:
    """Selalu membaca paspor contoh dari standar ICAO 9303, apa pun gambarnya."""

    def read(self, line, allowed):
        return "L898902C36UTO7408122F1204159ZE184226B<<<<<10" if "0" in allowed else "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"


@pytest.fixture
def service():
    service = DocumentService.__new__(DocumentService)
    service.settings = Settings(max_upload_mb=1, max_megapixels=2)
    service.limits = {"model_version": "pengganti", "minimum_confidence": 0.5, "quality_thresholds": dict.fromkeys(LABELS, 0.5)}
    service.detector, service.quality, service.reader = FakeDetector(), FakeQuality(), FakeReader()
    app.state.service = service
    return service


def send(data=None, size=(600, 800), **save):
    if data is None:
        buffer = io.BytesIO()
        Image.new("RGB", size, "gray").save(buffer, "JPEG", **save)
        data = buffer.getvalue()
    return TestClient(app).post("/api/v1/check", files={"photo": ("foto.jpg", data, "image/jpeg")})


def test_good_photo_is_accepted_and_straightened(service):
    answer = send().json()
    assert answer["document_found"] and answer["accepted"] and answer["messages"] == ["Foto layak dipakai."]
    assert np.allclose(answer["corners"], CARD * [600, 800], atol=0.1)
    assert Image.open(io.BytesIO(base64.b64decode(answer["document_image"]))).size == (800, 504)


def test_problem_gives_advice(service):
    service.quality.problems = {"blur": 0.9}
    answer = send().json()
    assert not answer["accepted"] and "buram" in answer["messages"][0]
    assert [problem["name"] for problem in answer["problems"] if problem["detected"]] == ["blur"]


def test_passport_is_only_read_from_an_accepted_photo(service):
    assert send().json()["passport"] == {"surname": "ERIKSSON", "given_names": "ANNA MARIA", "number": "L898902C3", "nationality": "UTO",
                                         "birth_date": "1974-08-12", "sex": "F", "expiry_date": "2012-04-15"}
    service.quality.problems = {"glare": 0.9}
    assert send().json()["passport"] is None


def test_document_outside_the_photo_is_cut_off(service):
    service.detector.corners = CARD - [0.3, 0]
    answer = send().json()
    assert not answer["accepted"] and "terpotong" in answer["messages"][0]


def test_photo_without_document(service):
    service.detector.confidence = 0.2
    answer = send().json()
    assert not answer["document_found"] and not answer["accepted"] and answer["corners"] is None


def test_sideways_photo_is_turned_upright(service):
    exif = Image.Exif()
    exif[0x0112] = 6  # disimpan menyamping, seperti foto Samsung di dataset
    assert send(size=(800, 600), exif=exif).json()["image_size"] == [600, 800]


@pytest.mark.parametrize("data, status", [(b"bukan foto", 422), (b"", 422), (b"x" * (1024 * 1024 + 1), 413)])
def test_bad_files_are_refused(service, data, status):
    response = send(data)
    assert response.status_code == status and isinstance(response.json()["detail"], str)


def test_huge_photo_is_refused_before_it_is_opened(service):
    assert send(size=(2000, 1500)).status_code == 413


def test_page_and_health(service):
    client = TestClient(app)
    assert "Periksa foto dokumen" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"


needs_models = pytest.mark.skipif(not (Settings().model_dir / "settings.json").exists(), reason="model belum disalin ke FastAPI/app/ml")


@needs_models
def test_real_models_load_and_see_no_document_in_an_empty_photo():
    photo = io.BytesIO()
    Image.new("RGB", (600, 800), "gray").save(photo, "JPEG")
    with TestClient(app) as client:  # dengan `with`, model yang sebenarnya ikut dimuat
        assert set(app.state.service.limits["quality_thresholds"]) == set(LABELS)
        assert client.post("/api/v1/check", files={"photo": ("kosong.jpg", photo.getvalue(), "image/jpeg")}).json()["document_found"] is False


@needs_models
def test_real_models_read_the_sample_passport():
    with TestClient(app) as client:
        answer = client.post("/api/v1/check", files={"photo": (ROOT / "data" / "samples" / "bank_3_accepted.jpg").read_bytes()}).json()
    assert answer["accepted"] and answer["passport"] == {
        "surname": "CELMINS", "given_names": "KRISTERS", "number": "LV4041821", "nationality": "LVA",
        "birth_date": "2002-09-30", "sex": "M", "expiry_date": "2023-08-03"}
