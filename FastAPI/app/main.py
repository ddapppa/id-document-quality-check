"""API pemeriksa foto dokumen. Jalankan dari folder proyek: python -m uvicorn app.main:app --app-dir FastAPI"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.check import router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.services.document_service import DocumentService

APP_DIR = Path(__file__).resolve().parent
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = DocumentService(settings)  # kalau file model tidak ada, aplikasi gagal sejak awal
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
register_exception_handlers(app)
app.include_router(router)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


@app.get("/", include_in_schema=False)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"app_name": settings.app_name, "max_upload_mb": settings.max_upload_mb})


@app.get("/health", tags=["monitoring"])
def health(request: Request) -> dict:
    return {"status": "ok", "app_version": settings.app_version, "model_version": request.app.state.service.limits["model_version"]}
