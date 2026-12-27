"""Kesalahan yang bisa dijelaskan ke pengguna."""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class InvalidImageError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message, self.status_code = message, status_code


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(InvalidImageError)
    async def invalid_image(_: Request, error: InvalidImageError) -> JSONResponse:
        return JSONResponse({"detail": error.message}, status_code=error.status_code)
