from fastapi import APIRouter, File, Request, UploadFile

from app.core.exceptions import InvalidImageError
from app.schemas.check import CheckResponse

router = APIRouter(prefix="/api/v1", tags=["check"])


@router.post("/check", response_model=CheckResponse, summary="Cari dokumen di foto dan periksa kualitasnya")
def check(request: Request, photo: UploadFile = File(description="Foto JPEG, PNG, atau WebP")) -> CheckResponse:
    # Fungsi biasa, bukan async, supaya hitungan model berjalan di thread sendiri dan server tetap menjawab.
    service = request.app.state.service
    limit = service.settings.max_upload_mb * 1024 * 1024
    data = photo.file.read(limit + 1)
    if len(data) > limit:
        raise InvalidImageError(f"File terlalu besar. Batasnya {service.settings.max_upload_mb} MB.", 413)
    return service.check(data)
