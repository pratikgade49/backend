"""API package."""

from fastapi import FastAPI

from .routes import register_routes

__all__ = ["register_routes"]
