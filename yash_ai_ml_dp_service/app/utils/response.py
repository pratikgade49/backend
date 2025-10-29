# 

from typing import Any, Union
from fastapi.responses import JSONResponse
from pydantic import BaseModel

def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize data to ensure JSON serializability."""
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except Exception:
            return str(obj)
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(sanitize_for_json(item) for item in obj)
    elif isinstance(obj, set):
        return list(sanitize_for_json(item) for item in obj)
    else:
        return obj

class ResponseBuilder:
    """Helper for consistent API responses."""

    @staticmethod
    def success(data: Any, message: str = "Success", status_code: int = 200) -> JSONResponse:
        sanitized_data = sanitize_for_json(data)
        payload = {"success": True, "message": message, "data": sanitized_data}
        return JSONResponse(status_code=status_code, content=payload)

    @staticmethod
    def error(message: Union[str, bytes], status_code: int = 400, errors: Any = None, code: Union[str, None] = None) -> JSONResponse:
        sanitized_message = sanitize_for_json(message)
        sanitized_errors = sanitize_for_json(errors)
        sanitized_code = sanitize_for_json(code)

        payload = {
            "success": False,
            "message": sanitized_message,
            "errors": sanitized_errors,
            "code": sanitized_code
        }
        return JSONResponse(status_code=status_code, content=payload)


def success_response(data: Any, message: str = "Success", status_code: int = 200) -> JSONResponse:
    # Convert Pydantic model to dict
    if isinstance(data, BaseModel):
        data = data.dict()
    elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], BaseModel):
        data = [item.dict() for item in data]

    payload = {
        "success": True,
        "message": message,
        "data": data
    }
    return JSONResponse(status_code=status_code, content=payload)


# def error_response(message: str, status_code: int = 500):
#     # str 
#     if isinstance(message, bytes):
#         message = message.decode('utf-8', errors='replace')
#     payload = {
#         "success": False,
#         "message": message,
#         "errors": None,
#         "code": "unexpected_error"
#     }
#     return JSONResponse(status_code=status_code, content=payload)


def error_response(message: str, status_code: int = 400, headers: dict = None):
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "message": message,
            "code": "unexpected_error"
        },
        headers=headers
    )

