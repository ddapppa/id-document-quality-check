from pydantic import BaseModel, Field

from src.passport import PassportData


class Problem(BaseModel):
    name: str = Field(description="cut_off, blur, glare, dark, atau overexposed")
    score: float = Field(description="Nilai 0-1 dari model. Untuk cut_off: persen dokumen di luar foto")
    limit: float = Field(description="Dianggap bermasalah kalau score melewati angka ini")
    detected: bool


class CheckResponse(BaseModel):
    document_found: bool
    accepted: bool = Field(description="True kalau dokumen ditemukan dan tidak ada masalah")
    messages: list[str] = Field(description="Saran untuk pengguna, dalam bahasa Indonesia")
    confidence: float | None = None
    corners: list[tuple[float, float]] | None = Field(None, description="Empat sudut dalam piksel foto, urut dari kiri atas dokumen")
    problems: list[Problem] = []
    document_image: str | None = Field(None, description="Dokumen yang sudah diluruskan, JPEG dalam base64")
    passport: PassportData | None = Field(None, description="Isi kode di bagian bawah paspor, hanya untuk foto yang diterima. "
                                                            "Kosong kalau dokumennya tidak punya kode itu atau kodenya tidak terbaca")
    image_size: tuple[int, int] = Field(description="Lebar dan tinggi foto setelah rotasi EXIF diterapkan")
    milliseconds: float
