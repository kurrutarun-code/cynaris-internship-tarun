"""Convenience entry point allowing `uvicorn app:app` or `python app.py`."""

import uvicorn

from app.main import app  # noqa: F401
from src.model_utils import load_config

if __name__ == "__main__":
    cfg = load_config()
    uvicorn.run(
        "app.main:app",
        host=cfg["api"]["host"],
        port=int(cfg["api"]["port"]),
        reload=False,
    )
