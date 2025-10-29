"""Middleware for handling CORS (Cross-Origin Resource Sharing)."""

from fastapi.middleware.cors import CORSMiddleware


def register_cors_middleware(app, settings=None):
    """Register CORS middleware with the FastAPI app."""
    # Default CORS settings
    allow_origins = ["*"]
    allow_credentials = True
    allow_methods = ["*"]
    allow_headers = ["*"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_credentials,
        allow_methods=allow_methods,
        allow_headers=allow_headers,
    )
