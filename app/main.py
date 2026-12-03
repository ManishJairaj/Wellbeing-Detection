"""
Wellbeing Detective — FastAPI application factory.

Startup sequence:
  1. Ensure database tables exist and apply backward-compatible migrations
  2. Load local NLP models (all-MiniLM-L6-v2, optional spaCy) & check Gemini config
  3. Register API routers
  4. Mount static files and Jinja2 templates
"""
from __future__ import annotations
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import settings

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    # ---- STARTUP ----
    logger.info(f"Starting {settings.APP_TITLE} v{settings.APP_VERSION}")

    # 1. Create database tables
    from app.models.database import create_all_tables
    create_all_tables()

    # 2. Load local NLP models & check Gemini configuration
    try:
        from app.nlp.model_registry import ModelRegistry
        try:
            ModelRegistry.initialize(settings)
        except Exception as e:
            logger.critical(f"Local NLP model initialization failed: {e}")
            sys.exit(1)
    except ImportError:
        logger.warning("app.nlp.model_registry not found. NLP models will not be loaded.")

    if not settings.is_gemini_configured:
        logger.warning(
            "GEMINI_API_KEY is not configured. Journal analysis will fail until a valid key is set."
        )

    logger.info("Application startup complete.")
    yield

    # ---- SHUTDOWN ----
    logger.info("Application shutting down.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.APP_TITLE,
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/api/docs" if settings.DEBUG else None,
    )

    # Static files
    app.mount(
        "/static",
        StaticFiles(directory="app/static"),
        name="static",
    )

    # API Routers
    from app.api.journal import router as journal_router
    from app.api.analysis import router as analysis_router
    from app.api.system import router as system_router
    from app.api.discoveries import router as discoveries_router
    from app.api.timeline import router as timeline_router
    from app.api.search import router as search_router

    app.include_router(journal_router)
    app.include_router(analysis_router)
    app.include_router(system_router)
    app.include_router(discoveries_router)
    app.include_router(timeline_router)
    app.include_router(search_router)

    # Jinja2 Templates
    templates = Jinja2Templates(directory="app/templates")

    # Page routes
    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request):
        return templates.TemplateResponse("dashboard.html", {"request": request})

    @app.get("/journal", response_class=HTMLResponse)
    async def journal_page(request: Request):
        return templates.TemplateResponse("journal.html", {"request": request})

    @app.get("/analysis", response_class=HTMLResponse)
    async def analysis_page_default(request: Request):
        return templates.TemplateResponse("analysis.html", {"request": request, "entry_id": None})

    @app.get("/analysis/{entry_id}", response_class=HTMLResponse)
    async def analysis_page(request: Request, entry_id: int):
        return templates.TemplateResponse("analysis.html", {"request": request, "entry_id": entry_id})

    @app.get("/timeline", response_class=HTMLResponse)
    async def timeline_page(request: Request):
        return templates.TemplateResponse("timeline.html", {"request": request})

    @app.get("/discoveries", response_class=HTMLResponse)
    async def discoveries_page(request: Request):
        return templates.TemplateResponse("discoveries.html", {"request": request})

    @app.get("/search", response_class=HTMLResponse)
    async def search_page(request: Request):
        return templates.TemplateResponse("search.html", {"request": request})

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page(request: Request):
        return templates.TemplateResponse("settings.html", {"request": request})

    return app


app = create_app()
