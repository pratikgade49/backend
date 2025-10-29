"""Global exception handlers."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exception import AppError
from app.utils.response import ResponseBuilder

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach shared exception handlers to the FastAPI instance."""

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        logger.error("AppError at %s: %s", request.url.path, exc, exc_info=exc)
        return ResponseBuilder.error(
            message=exc.message,
            status_code=exc.status_code,
            errors=exc.extra,
            code=exc.code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
        return ResponseBuilder.error(
            "Invalid request parameters",
            status_code=422,
            errors={"detail": exc.errors()},
            code="validation_error",
        )

    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_exception_handler(request: Request, exc: StarletteHTTPException):
        logger.warning("HTTP error on %s: %s", request.url.path, exc.detail)
        return ResponseBuilder.error(exc.detail, status_code=exc.status_code, code="http_error")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error at %s", request.url.path, exc_info=exc)
        return ResponseBuilder.error("Unexpected server error", status_code=500, code="unexpected_error")
