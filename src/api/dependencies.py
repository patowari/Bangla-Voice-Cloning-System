"""
API Dependencies - Shared dependencies for route handlers.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from ..inference import BanglaSynthesizer, VoiceCloner, BatchProcessor
from ..storage import VoiceStore, UserManager
from config.settings import Settings


@lru_cache()
def get_settings() -> Settings:
    """Get application settings (cached)."""
    return Settings()


@lru_cache()
def get_voice_store() -> VoiceStore:
    """Get voice store instance (cached)."""
    settings = get_settings()
    return VoiceStore(
        storage_path=settings.voice_storage_path,
        cache_embeddings=True
    )


@lru_cache()
def get_user_manager() -> UserManager:
    """Get user manager instance (cached)."""
    settings = get_settings()
    return UserManager(storage_path=settings.user_storage_path)


@lru_cache()
def get_synthesizer() -> BanglaSynthesizer:
    """Get synthesizer instance (cached)."""
    settings = get_settings()
    return BanglaSynthesizer(device=settings.device)


@lru_cache()
def get_voice_cloner() -> VoiceCloner:
    """Get voice cloner instance (cached)."""
    settings = get_settings()
    return VoiceCloner(
        device=settings.device,
        voice_store_path=settings.voice_storage_path
    )


@lru_cache()
def get_batch_processor() -> BatchProcessor:
    """Get batch processor instance (cached)."""
    synthesizer = get_synthesizer()
    return BatchProcessor(synthesizer=synthesizer)


async def get_current_user(
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
    user_manager: UserManager = Depends(get_user_manager)
):
    """
    Get current authenticated user.
    
    Supports:
    - X-API-Key header
    - Authorization: Bearer <api_key>
    """
    api_key = None
    
    # Check X-API-Key header
    if x_api_key:
        api_key = x_api_key
    # Check Authorization header
    elif authorization and authorization.startswith("Bearer "):
        api_key = authorization[7:]
    
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required"
        )
    
    user = user_manager.validate_api_key(api_key)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )
    
    return user


async def require_admin(
    current_user = Depends(get_current_user)
):
    """Require admin privileges."""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required"
        )
    return current_user


async def check_voice_ownership(
    voice_id: str,
    current_user = Depends(get_current_user),
    voice_store: VoiceStore = Depends(get_voice_store)
):
    """Check if user owns the voice."""
    if not voice_store.exists(voice_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice not found: {voice_id}"
        )
    
    metadata = voice_store.get_metadata(voice_id)
    
    # Admin can access any voice
    if current_user.is_admin:
        return True
    
    # Check ownership
    if metadata.owner_id != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this voice"
        )
    
    return True


# Type aliases for dependency injection
SettingsDep = Annotated[Settings, Depends(get_settings)]
VoiceStoreDep = Annotated[VoiceStore, Depends(get_voice_store)]
UserManagerDep = Annotated[UserManager, Depends(get_user_manager)]
SynthesizerDep = Annotated[BanglaSynthesizer, Depends(get_synthesizer)]
VoiceClonerDep = Annotated[VoiceCloner, Depends(get_voice_cloner)]
BatchProcessorDep = Annotated[BatchProcessor, Depends(get_batch_processor)]
CurrentUserDep = Annotated[object, Depends(get_current_user)]
AdminUserDep = Annotated[object, Depends(require_admin)]
