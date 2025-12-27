"""
Tests for API endpoints.
"""

import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoints:
    """Test health check endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        from src.api import app
        return TestClient(app)

    def test_health_check(self, client):
        """Test basic health check."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data


class TestUserEndpoints:
    """Test user management endpoints."""

    @pytest.fixture
    def client(self):
        from src.api import app
        return TestClient(app)

    def test_register_user(self, client):
        """Test user registration."""
        response = client.post(
            "/users/register",
            json={
                "username": "testuser",
                "email": "test@example.com"
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "user_id" in data
        assert "api_key" in data

    def test_get_profile_unauthorized(self, client):
        """Test profile access without auth."""
        response = client.get("/users/me")
        
        assert response.status_code == 401


class TestVoiceEndpoints:
    """Test voice management endpoints."""

    @pytest.fixture
    def client(self):
        from src.api import app
        return TestClient(app)

    @pytest.fixture
    def auth_headers(self, client):
        """Create authenticated user and return headers."""
        response = client.post(
            "/users/register",
            json={"username": "voiceuser"}
        )
        api_key = response.json()["api_key"]
        return {"X-API-Key": api_key}

    def test_list_voices_empty(self, client, auth_headers):
        """Test listing voices when empty."""
        response = client.get("/voices/", headers=auth_headers)
        
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0

    def test_voice_not_found(self, client, auth_headers):
        """Test accessing non-existent voice."""
        response = client.get(
            "/voices/nonexistent",
            headers=auth_headers
        )
        
        assert response.status_code == 404


class TestSynthesisEndpoints:
    """Test synthesis endpoints."""

    @pytest.fixture
    def client(self):
        from src.api import app
        return TestClient(app)

    @pytest.fixture
    def auth_headers(self, client):
        response = client.post(
            "/users/register",
            json={"username": "synthuser"}
        )
        api_key = response.json()["api_key"]
        return {"X-API-Key": api_key}

    def test_synthesis_voice_not_found(self, client, auth_headers):
        """Test synthesis with non-existent voice."""
        response = client.post(
            "/synthesis/speak",
            headers=auth_headers,
            json={
                "text": "টেস্ট",
                "voice_id": "nonexistent"
            }
        )
        
        assert response.status_code == 404

    def test_synthesis_unauthorized(self, client):
        """Test synthesis without auth."""
        response = client.post(
            "/synthesis/speak",
            json={
                "text": "টেস্ট",
                "voice_id": "test"
            }
        )
        
        assert response.status_code == 401


class TestRateLimiting:
    """Test rate limiting."""

    @pytest.fixture
    def client(self):
        from src.api import app
        return TestClient(app)

    def test_rate_limit_headers(self, client):
        """Test rate limit headers are present."""
        response = client.get("/health")
        
        # Should have timing header
        assert "X-Process-Time" in response.headers
