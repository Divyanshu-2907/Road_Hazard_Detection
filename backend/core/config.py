from functools import lru_cache
from typing import List, Optional

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application metadata
    PROJECT_NAME: str = "Road Hazard Detection"
    API_VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="development", alias="ENV")
    DEBUG: bool = Field(default=True)
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    BASE_URL: AnyHttpUrl | None = None
    STATIC_FILES_DIR: Optional[str] = None

    # Security / Auth
    JWT_SECRET_KEY: str = Field(default="super-secret-key", min_length=16)
    JWT_REFRESH_SECRET_KEY: str = Field(default="super-secret-refresh-key", min_length=16)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES: int = 30

    # Rate limiting / throttling
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 100
    RATE_LIMIT_AUTH_REQUESTS_PER_MINUTE: int = 20

    # Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@postgres:5432/road_hazard"
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # Redis / caching
    REDIS_URL: str = Field(default="redis://redis:6379/0")
    CACHE_TTL_SECONDS: int = 60

    # File storage
    S3_BUCKET_NAME: str = "road-hazard-images"
    S3_REGION: str = "us-east-1"
    S3_ENDPOINT_URL: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None

    # Notification providers
    FCM_CREDENTIALS_PATH: Optional[str] = None
    TWILIO_ACCOUNT_SID: Optional[str] = None
    TWILIO_AUTH_TOKEN: Optional[str] = None
    TWILIO_FROM_NUMBER: Optional[str] = None

    # AI / model serving
    AI_MODEL_PATH: str = "ai-models/models/hazard_detector.pt"
    AI_CONFIDENCE_THRESHOLD: float = 0.5

    # CORS / networking
    ALLOWED_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost",
            "http://localhost:3000",
            "http://localhost:8081",
        ]
    )
    ALLOWED_HOSTS: List[str] = Field(default_factory=lambda: ["*"])

    # Monitoring / logging
    SENTRY_DSN: Optional[str] = None
    PROMETHEUS_ENABLED: bool = True

    # Privacy / compliance
    PRIVACY_FILTER_ENABLED: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


__all__ = ["Settings", "get_settings"]

