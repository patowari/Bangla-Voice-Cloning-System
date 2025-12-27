"""
User Management Routes.
"""

from pydantic import BaseModel, Field, EmailStr

from fastapi import APIRouter, HTTPException, status

from ..dependencies import (
    CurrentUserDep,
    AdminUserDep,
    UserManagerDep,
    get_user_manager,
)


router = APIRouter()


# Request/Response Models

class UserRegisterRequest(BaseModel):
    """Request to register a new user."""
    username: str = Field(..., min_length=3, max_length=50)
    email: EmailStr | None = None


class UserRegisterResponse(BaseModel):
    """Response for user registration."""
    user_id: str
    username: str
    api_key: str
    message: str


class UserProfileResponse(BaseModel):
    """User profile information."""
    user_id: str
    username: str
    email: str | None
    is_admin: bool
    voice_count: int
    quotas: dict
    usage: dict


class UserUpdateRequest(BaseModel):
    """Request to update user profile."""
    username: str | None = None
    email: EmailStr | None = None


class ApiKeyResponse(BaseModel):
    """Response containing new API key."""
    api_key: str
    message: str


class UserListItem(BaseModel):
    """User item in list response."""
    user_id: str
    username: str
    is_active: bool
    voice_count: int


class UserListResponse(BaseModel):
    """Response for user list (admin only)."""
    users: list[UserListItem]
    total: int


# Routes

@router.post("/register", response_model=UserRegisterResponse)
async def register_user(
    request: UserRegisterRequest,
    user_manager: UserManagerDep
):
    """
    Register a new user account.
    
    Returns an API key that must be used for all authenticated requests.
    
    **Important:** Save your API key securely. It cannot be retrieved later.
    """
    # Check if username exists
    existing = user_manager.get_user_by_username(request.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already taken"
        )
    
    # Create user
    user, api_key = user_manager.create_user(
        username=request.username,
        email=request.email
    )
    
    return UserRegisterResponse(
        user_id=user.user_id,
        username=user.username,
        api_key=api_key,
        message="User registered successfully. Save your API key securely!"
    )


@router.get("/me", response_model=UserProfileResponse)
async def get_current_profile(current_user: CurrentUserDep):
    """
    Get the current user's profile.
    """
    return UserProfileResponse(
        user_id=current_user.user_id,
        username=current_user.username,
        email=current_user.email,
        is_admin=current_user.is_admin,
        voice_count=len(current_user.voice_ids),
        quotas=current_user.quotas,
        usage=current_user.usage
    )


@router.patch("/me", response_model=UserProfileResponse)
async def update_profile(
    request: UserUpdateRequest,
    current_user: CurrentUserDep,
    user_manager: UserManagerDep
):
    """
    Update the current user's profile.
    """
    updates = {k: v for k, v in request.model_dump().items() if v is not None}
    
    if "username" in updates:
        # Check if username is taken
        existing = user_manager.get_user_by_username(updates["username"])
        if existing and existing.user_id != current_user.user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username already taken"
            )
    
    if updates:
        current_user = user_manager.update_user(current_user.user_id, **updates)
    
    return UserProfileResponse(
        user_id=current_user.user_id,
        username=current_user.username,
        email=current_user.email,
        is_admin=current_user.is_admin,
        voice_count=len(current_user.voice_ids),
        quotas=current_user.quotas,
        usage=current_user.usage
    )


@router.post("/me/regenerate-key", response_model=ApiKeyResponse)
async def regenerate_api_key(
    current_user: CurrentUserDep,
    user_manager: UserManagerDep
):
    """
    Regenerate API key.
    
    The old API key will be invalidated immediately.
    
    **Warning:** This action cannot be undone.
    """
    new_key = user_manager.regenerate_api_key(current_user.user_id)
    
    return ApiKeyResponse(
        api_key=new_key,
        message="API key regenerated. Your old key is now invalid."
    )


@router.delete("/me")
async def delete_account(
    current_user: CurrentUserDep,
    user_manager: UserManagerDep
):
    """
    Delete the current user's account.
    
    **Warning:** This action is irreversible and will delete all associated voices.
    """
    user_manager.delete_user(current_user.user_id)
    
    return {"message": "Account deleted successfully"}


# Admin routes

@router.get("/", response_model=UserListResponse)
async def list_users(
    admin_user: AdminUserDep,
    user_manager: UserManagerDep,
    active_only: bool = True
):
    """
    List all users (admin only).
    """
    users = user_manager.list_users(active_only=active_only)
    
    return UserListResponse(
        users=[
            UserListItem(
                user_id=u.user_id,
                username=u.username,
                is_active=u.is_active,
                voice_count=len(u.voice_ids)
            )
            for u in users
        ],
        total=len(users)
    )


@router.get("/{user_id}", response_model=UserProfileResponse)
async def get_user(
    user_id: str,
    admin_user: AdminUserDep,
    user_manager: UserManagerDep
):
    """
    Get a specific user's profile (admin only).
    """
    user = user_manager.get_user(user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User not found: {user_id}"
        )
    
    return UserProfileResponse(
        user_id=user.user_id,
        username=user.username,
        email=user.email,
        is_admin=user.is_admin,
        voice_count=len(user.voice_ids),
        quotas=user.quotas,
        usage=user.usage
    )


@router.delete("/{user_id}")
async def admin_delete_user(
    user_id: str,
    admin_user: AdminUserDep,
    user_manager: UserManagerDep
):
    """
    Delete a user (admin only).
    """
    if not user_manager.delete_user(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User not found: {user_id}"
        )
    
    return {"message": f"User {user_id} deleted successfully"}


@router.get("/stats/overview")
async def get_stats(
    admin_user: AdminUserDep,
    user_manager: UserManagerDep
):
    """
    Get system statistics (admin only).
    """
    return user_manager.get_stats()
