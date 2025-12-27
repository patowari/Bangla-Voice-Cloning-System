"""
Health Check Routes.
"""

from datetime import datetime

from fastapi import APIRouter

from ..dependencies import get_settings, get_voice_store, get_user_manager


router = APIRouter()


@router.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and basic info.
    """
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "Bangla Voice Cloning API",
        "version": "1.0.0"
    }


@router.get("/health/detailed")
async def detailed_health_check():
    """
    Detailed health check with component status.
    """
    settings = get_settings()
    
    # Check components
    components = {}
    
    try:
        voice_store = get_voice_store()
        stats = voice_store.get_stats()
        components["voice_store"] = {
            "status": "healthy",
            "voices": stats["total_voices"]
        }
    except Exception as e:
        components["voice_store"] = {
            "status": "unhealthy",
            "error": str(e)
        }
    
    try:
        user_manager = get_user_manager()
        stats = user_manager.get_stats()
        components["user_manager"] = {
            "status": "healthy",
            "users": stats["total_users"]
        }
    except Exception as e:
        components["user_manager"] = {
            "status": "unhealthy",
            "error": str(e)
        }
    
    # Overall status
    all_healthy = all(
        c.get("status") == "healthy"
        for c in components.values()
    )
    
    return {
        "status": "healthy" if all_healthy else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "environment": settings.environment,
        "device": settings.device,
        "components": components
    }


@router.get("/health/ready")
async def readiness_check():
    """
    Readiness check for Kubernetes.
    
    Returns 200 if service is ready to accept traffic.
    """
    # Check if models are loaded
    # In production, this would check actual model status
    return {"ready": True}


@router.get("/health/live")
async def liveness_check():
    """
    Liveness check for Kubernetes.
    
    Returns 200 if service is alive.
    """
    return {"alive": True}
