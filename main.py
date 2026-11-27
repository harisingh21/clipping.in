"""Root ASGI entrypoint for clipping.in (`uvicorn main:app --reload`)."""

import uvicorn

from app.main import app  # noqa: F401

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
