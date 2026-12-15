"""Windows 11 friendly entry point for running PolicyMind AI locally.

Usage:
    python run.py
"""

from __future__ import annotations

import uvicorn

from backend.config.settings import settings
from backend.database.init_db import init_database


def main() -> None:
    """Initialize SQLite and launch the FastAPI server with low-RAM settings."""
    init_database()
    uvicorn.run(
        "backend.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.APP_ENV == "development",
        workers=1,
    )


if __name__ == "__main__":
    main()
