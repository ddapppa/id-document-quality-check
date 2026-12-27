# Image untuk menjalankan API. Hanya berisi kode, tiga model ONNX, dan paket yang diperlukan, tanpa PyTorch dan dataset.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /project

COPY FastAPI/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src src
COPY FastAPI FastAPI
RUN useradd --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "FastAPI", "--host", "0.0.0.0", "--port", "8000"]
