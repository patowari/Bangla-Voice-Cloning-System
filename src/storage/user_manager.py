"""
User Manager - User and voice ownership management.

Provides:
1. User authentication and authorization
2. Voice ownership management
3. Usage tracking and quotas
"""

import json
import secrets
import time
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

from loguru import logger


@dataclass
class User:
    """User account."""
    user_id: str
    username: str
    email: str | None = None
    created_at: float = field(default_factory=time.time)
    last_login: float | None = None
    is_active: bool = True
    is_admin: bool = False
    voice_ids: list[str] = field(default_factory=list)
    api_key_hash: str | None = None
    quotas: dict = field(default_factory=lambda: {
        "max_voices": 10,
        "max_synthesis_per_day": 1000,
        "max_audio_duration_minutes": 60
    })
    usage: dict = field(default_factory=lambda: {
        "synthesis_count_today": 0,
        "total_synthesis_count": 0,
        "last_reset_date": None
    })
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "User":
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class UserManager:
    """
    User and voice ownership manager.
    
    Handles:
    - User account management
    - Voice ownership
    - API key generation and validation
    - Usage tracking and quotas
    
    Example:
        >>> manager = UserManager("data/users")
        >>> 
        >>> # Create user
        >>> user, api_key = manager.create_user(
        ...     username="john",
        ...     email="john@example.com"
        ... )
        >>> 
        >>> # Validate API key
        >>> user = manager.validate_api_key(api_key)
        >>> 
        >>> # Register voice for user
        >>> manager.add_voice_to_user(user.user_id, "voice_123")
        >>> 
        >>> # Check quota
        >>> if manager.check_quota(user.user_id, "synthesis"):
        ...     # Proceed with synthesis
        ...     manager.increment_usage(user.user_id, "synthesis")
    """

    def __init__(self, storage_path: str | Path):
        """
        Initialize user manager.
        
        Args:
            storage_path: Directory for user data
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # Cache
        self._users: dict[str, User] = {}
        self._api_key_to_user: dict[str, str] = {}
        
        # Load existing users
        self._load_all_users()
        
        logger.info(f"UserManager initialized with {len(self._users)} users")

    def _load_all_users(self) -> None:
        """Load all users from storage."""
        for user_file in self.storage_path.glob("*.json"):
            try:
                with open(user_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                user = User.from_dict(data)
                self._users[user.user_id] = user
            except Exception as e:
                logger.warning(f"Failed to load user {user_file}: {e}")

    def _save_user(self, user: User) -> None:
        """Save user to storage."""
        user_path = self.storage_path / f"{user.user_id}.json"
        with open(user_path, "w", encoding="utf-8") as f:
            json.dump(user.to_dict(), f, ensure_ascii=False, indent=2)

    def create_user(
        self,
        username: str,
        email: str | None = None,
        user_id: str | None = None,
        is_admin: bool = False
    ) -> tuple[User, str]:
        """
        Create a new user.
        
        Args:
            username: Username
            email: Email address
            user_id: Custom user ID (auto-generated if not provided)
            is_admin: Whether user is admin
            
        Returns:
            Tuple of (User, api_key)
        """
        # Generate user ID
        if user_id is None:
            user_id = secrets.token_hex(8)
        
        # Check if user exists
        if user_id in self._users:
            raise ValueError(f"User already exists: {user_id}")
        
        # Generate API key
        api_key = f"bvc_{secrets.token_urlsafe(32)}"  # bvc = Bangla Voice Clone
        api_key_hash = self._hash_api_key(api_key)
        
        # Create user
        user = User(
            user_id=user_id,
            username=username,
            email=email,
            is_admin=is_admin,
            api_key_hash=api_key_hash
        )
        
        # Save
        self._users[user_id] = user
        self._api_key_to_user[api_key_hash] = user_id
        self._save_user(user)
        
        logger.info(f"Created user: {user_id} ({username})")
        return user, api_key

    def get_user(self, user_id: str) -> User | None:
        """Get user by ID."""
        return self._users.get(user_id)

    def get_user_by_username(self, username: str) -> User | None:
        """Get user by username."""
        for user in self._users.values():
            if user.username == username:
                return user
        return None

    def update_user(self, user_id: str, **updates) -> User:
        """
        Update user attributes.
        
        Args:
            user_id: User ID
            **updates: Fields to update
            
        Returns:
            Updated user
        """
        user = self._users.get(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")
        
        for key, value in updates.items():
            if hasattr(user, key) and key not in ("user_id", "api_key_hash"):
                setattr(user, key, value)
        
        self._save_user(user)
        return user

    def delete_user(self, user_id: str) -> bool:
        """
        Delete a user.
        
        Args:
            user_id: User ID
            
        Returns:
            True if deleted, False if not found
        """
        if user_id not in self._users:
            return False
        
        user = self._users[user_id]
        
        # Remove API key mapping
        if user.api_key_hash:
            self._api_key_to_user.pop(user.api_key_hash, None)
        
        # Remove from cache
        del self._users[user_id]
        
        # Remove file
        user_path = self.storage_path / f"{user_id}.json"
        if user_path.exists():
            user_path.unlink()
        
        logger.info(f"Deleted user: {user_id}")
        return True

    def regenerate_api_key(self, user_id: str) -> str:
        """
        Regenerate API key for user.
        
        Args:
            user_id: User ID
            
        Returns:
            New API key
        """
        user = self._users.get(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")
        
        # Remove old mapping
        if user.api_key_hash:
            self._api_key_to_user.pop(user.api_key_hash, None)
        
        # Generate new key
        api_key = f"bvc_{secrets.token_urlsafe(32)}"
        user.api_key_hash = self._hash_api_key(api_key)
        
        # Update mappings
        self._api_key_to_user[user.api_key_hash] = user_id
        self._save_user(user)
        
        logger.info(f"Regenerated API key for user: {user_id}")
        return api_key

    def validate_api_key(self, api_key: str) -> User | None:
        """
        Validate an API key.
        
        Args:
            api_key: API key to validate
            
        Returns:
            User if valid, None otherwise
        """
        key_hash = self._hash_api_key(api_key)
        user_id = self._api_key_to_user.get(key_hash)
        
        if user_id is None:
            # Search all users (for newly loaded keys)
            for uid, user in self._users.items():
                if user.api_key_hash == key_hash:
                    self._api_key_to_user[key_hash] = uid
                    user_id = uid
                    break
        
        if user_id is None:
            return None
        
        user = self._users.get(user_id)
        if user and user.is_active:
            user.last_login = time.time()
            self._save_user(user)
            return user
        
        return None

    def add_voice_to_user(self, user_id: str, voice_id: str) -> None:
        """
        Add a voice to user's ownership.
        
        Args:
            user_id: User ID
            voice_id: Voice ID to add
        """
        user = self._users.get(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")
        
        if voice_id not in user.voice_ids:
            user.voice_ids.append(voice_id)
            self._save_user(user)

    def remove_voice_from_user(self, user_id: str, voice_id: str) -> None:
        """
        Remove a voice from user's ownership.
        
        Args:
            user_id: User ID
            voice_id: Voice ID to remove
        """
        user = self._users.get(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")
        
        if voice_id in user.voice_ids:
            user.voice_ids.remove(voice_id)
            self._save_user(user)

    def get_user_voices(self, user_id: str) -> list[str]:
        """
        Get all voices owned by user.
        
        Args:
            user_id: User ID
            
        Returns:
            List of voice IDs
        """
        user = self._users.get(user_id)
        if user is None:
            return []
        return user.voice_ids.copy()

    def user_owns_voice(self, user_id: str, voice_id: str) -> bool:
        """
        Check if user owns a voice.
        
        Args:
            user_id: User ID
            voice_id: Voice ID
            
        Returns:
            True if user owns the voice
        """
        user = self._users.get(user_id)
        if user is None:
            return False
        return voice_id in user.voice_ids or user.is_admin

    def check_quota(self, user_id: str, quota_type: str) -> bool:
        """
        Check if user is within quota.
        
        Args:
            user_id: User ID
            quota_type: Type of quota ("voices", "synthesis")
            
        Returns:
            True if within quota
        """
        user = self._users.get(user_id)
        if user is None:
            return False
        
        if user.is_admin:
            return True
        
        # Reset daily counters if needed
        self._reset_daily_usage_if_needed(user)
        
        if quota_type == "voices":
            return len(user.voice_ids) < user.quotas.get("max_voices", 10)
        elif quota_type == "synthesis":
            return user.usage.get("synthesis_count_today", 0) < user.quotas.get("max_synthesis_per_day", 1000)
        
        return True

    def increment_usage(self, user_id: str, usage_type: str, amount: int = 1) -> None:
        """
        Increment usage counter.
        
        Args:
            user_id: User ID
            usage_type: Type of usage ("synthesis")
            amount: Amount to increment
        """
        user = self._users.get(user_id)
        if user is None:
            return
        
        self._reset_daily_usage_if_needed(user)
        
        if usage_type == "synthesis":
            user.usage["synthesis_count_today"] = user.usage.get("synthesis_count_today", 0) + amount
            user.usage["total_synthesis_count"] = user.usage.get("total_synthesis_count", 0) + amount
        
        self._save_user(user)

    def _reset_daily_usage_if_needed(self, user: User) -> None:
        """Reset daily usage counters if new day."""
        today = time.strftime("%Y-%m-%d")
        last_reset = user.usage.get("last_reset_date")
        
        if last_reset != today:
            user.usage["synthesis_count_today"] = 0
            user.usage["last_reset_date"] = today

    def _hash_api_key(self, api_key: str) -> str:
        """Hash an API key."""
        return sha256(api_key.encode()).hexdigest()

    def list_users(self, active_only: bool = True) -> list[User]:
        """
        List all users.
        
        Args:
            active_only: Only return active users
            
        Returns:
            List of users
        """
        users = list(self._users.values())
        if active_only:
            users = [u for u in users if u.is_active]
        return users

    def get_stats(self) -> dict:
        """Get user statistics."""
        active_users = sum(1 for u in self._users.values() if u.is_active)
        total_voices = sum(len(u.voice_ids) for u in self._users.values())
        total_synthesis = sum(
            u.usage.get("total_synthesis_count", 0)
            for u in self._users.values()
        )
        
        return {
            "total_users": len(self._users),
            "active_users": active_users,
            "total_voices": total_voices,
            "total_synthesis_count": total_synthesis
        }
