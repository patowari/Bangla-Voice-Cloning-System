"""
FastAPI REST API for Bangla Voice Cloning.

Main application entry point.
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from .routes import health, synthesis, voices, users
from .middleware import RateLimitMiddleware, AuthMiddleware
from .dependencies import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management."""
    logger.info("Starting Bangla Voice Cloning API...")
    
    # Startup
    settings = get_settings()
    logger.info(f"Environment: {settings.environment}")
    logger.info(f"Device: {settings.device}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Bangla Voice Cloning API...")


# Create FastAPI app
app = FastAPI(
    title="Bangla Voice Cloning API",
    description="""
    Production-ready API for Bangla (Bengali) voice cloning.
    
    ## Features
    
    * **Voice Registration**: Upload voice samples (5-60 minutes) to create voice profiles
    * **Voice Synthesis**: Generate Bangla speech in cloned voices
    * **Voice Management**: List, update, and delete voice profiles
    * **Batch Processing**: Process multiple synthesis requests efficiently
    
    ## Quick Start
    
    1. Get an API key from `/users/register`
    2. Upload voice samples to `/voices/register`
    3. Synthesize speech with `/synthesis/speak`
    
    ## Ethical Use
    
    This API requires verified consent for voice cloning.
    All synthesized audio is watermarked.
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Add custom middleware
app.add_middleware(RateLimitMiddleware)
app.add_middleware(AuthMiddleware)


# Request timing middleware
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    """Add processing time header to responses."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": "An unexpected error occurred",
            "detail": str(exc) if get_settings().debug else None
        }
    )


# Include routers
app.include_router(health.router, tags=["Health"])
app.include_router(voices.router, prefix="/voices", tags=["Voices"])
app.include_router(synthesis.router, prefix="/synthesis", tags=["Synthesis"])
app.include_router(users.router, prefix="/users", tags=["Users"])


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Bangla Voice Cloning API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


def create_app() -> FastAPI:
    """Factory function to create the app."""
    return app
