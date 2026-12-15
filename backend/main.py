"""FastAPI application entry point for PolicyMind AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.api.ai_routes import router as ai_router
from backend.api.auth_routes import handle_google_oauth_callback, router as auth_router
from backend.api.hr_dashboard_routes import router as hr_dashboard_router
from backend.api.policy_routes import router as policy_router
from backend.api.user_routes import router as user_router
from backend.api.version_routes import employee_policy_router, hr_version_router
from backend.auth.dependencies import get_optional_user
from backend.config.settings import settings
from backend.database.init_db import init_database


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema and local storage directories on startup."""
    init_database()
    yield


app = FastAPI(
    title="PolicyMind AI",
    description="Enterprise AI-powered company policy platform (Stage 5: Local RAG Intelligence Engine)",
    version="1.4.0",
    lifespan=lifespan,
)

# Register API routers
app.include_router(auth_router)
app.include_router(user_router)
app.include_router(hr_version_router)
app.include_router(employee_policy_router)
app.include_router(policy_router)
app.include_router(hr_dashboard_router)
app.include_router(ai_router)

# Mount frontend static assets (CSS, JS, brand imagery)
app.mount(
    "/static",
    StaticFiles(directory=str(settings.FRONTEND_DIR)),
    name="static",
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Simple health verification endpoint."""
    return {"status": "ok", "service": "PolicyMind AI"}


@app.get("/auth/callback", include_in_schema=False)
@app.get("/auth/callback/", include_in_schema=False)
def google_oauth_callback(request: Request):
    """Complete Google OAuth 2.0 / OIDC sign-in callback."""
    return handle_google_oauth_callback(request)


@app.get("/", include_in_schema=False)
@app.get("/login", include_in_schema=False)
def serve_login_page(request: Request):
    """Serve the PolicyMind AI login page, or redirect authenticated users to their dashboard."""
    user = get_optional_user(request)
    if user:
        target = "/hr-dashboard" if user["role"] == "hr_admin" else "/employee-dashboard"
        return RedirectResponse(url=target, status_code=302)
    return FileResponse(settings.FRONTEND_DIR / "pages" / "login.html")


@app.get("/hr-dashboard", include_in_schema=False)
def serve_hr_dashboard(request: Request):
    """Serve the HR/Admin dashboard strictly to authenticated HR/Admin users."""
    user = get_optional_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if user["role"] != "hr_admin":
        return RedirectResponse(url="/employee-dashboard", status_code=302)
    return FileResponse(settings.FRONTEND_DIR / "pages" / "hr-dashboard.html")


@app.get("/employee-dashboard", include_in_schema=False)
@app.get("/employee-chat", include_in_schema=False)
def serve_employee_dashboard(request: Request):
    """Serve the Employee AI Chatbot workspace strictly to authenticated users."""
    user = get_optional_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    return FileResponse(settings.FRONTEND_DIR / "pages" / "employee-dashboard.html")
