#!/usr/bin/env python3
"""
FastAPI Main Application for Road Hazard Detection Backend

This is the main entry point for the FastAPI backend server that handles:
- Hazard detection API endpoints
- User authentication and management
- Real-time WebSocket connections
- Geospatial queries and alerts
- Background task processing

Features:
- RESTful API with automatic OpenAPI documentation
- JWT authentication and authorization
- Rate limiting and security middleware
- Prometheus metrics and health checks
- CORS configuration for frontend integration
"""

import os
import sys
import logging
from contextlib import asynccontextmanager
from pathlib import Path

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from starlette.middleware.base import BaseHTTPMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import structlog
import time

# Import core modules
from core.config import get_settings
from core.exceptions import setup_exception_handlers
from core.security import get_current_user
from database.db import init_database, close_database

# Import API routes
from api.routes import auth, hazards, alerts, analytics

# Import services
from services.ai_processor import init_ai_service
from services.notification import init_notification_service

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Initialize settings
settings = get_settings()

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Lifespan event handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    logger.info("Starting Road Hazard Detection API", version=settings.API_VERSION)
    
    # Startup
    try:
        # Initialize database
        await init_database()
        logger.info("Database initialized")
        
        # Initialize AI service
        await init_ai_service()
        logger.info("AI service initialized")
        
        # Initialize notification service  
        await init_notification_service()
        logger.info("Notification service initialized")
        
        logger.info("Application startup completed")
        
    except Exception as e:
        logger.error("Application startup failed", error=str(e))
        raise
    
    yield
    
    # Shutdown
    try:
        await close_database()
        logger.info("Database connections closed")
        
        logger.info("Application shutdown completed")
        
    except Exception as e:
        logger.error("Application shutdown failed", error=str(e))

# Create FastAPI application
app = FastAPI(
    title="Road Hazard Detection API",
    description="""
    A comprehensive API for road hazard detection and alerting system.
    
    ## Features
    
    * **Hazard Detection**: AI-powered road hazard identification
    * **Geospatial Queries**: Location-based hazard searches
    * **Real-time Alerts**: WebSocket notifications for nearby hazards
    * **User Management**: Authentication and user profiles
    * **Analytics**: Hazard statistics and trends
    * **Community Features**: Crowdsourced verification and feedback
    
    ## Authentication
    
    This API uses JWT (JSON Web Tokens) for authentication. Include the token
    in the Authorization header: `Bearer <your_token>`
    
    ## Rate Limits
    
    API endpoints are rate limited to prevent abuse:
    - Public endpoints: 100 requests per minute
    - Authenticated endpoints: 1000 requests per minute
    - File uploads: 10 requests per minute
    
    ## Geospatial Data
    
    All location data uses WGS84 coordinate system (EPSG:4326).
    Coordinates are provided as [longitude, latitude] pairs.
    """,
    version=settings.API_VERSION,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
    lifespan=lifespan
)

# Custom middleware for request logging and metrics
class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for logging requests and collecting metrics"""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Log request
        logger.info(
            "Request started",
            method=request.method,
            url=str(request.url),
            client_ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent", "")
        )
        
        try:
            response = await call_next(request)
            
            # Calculate processing time
            process_time = time.time() - start_time
            
            # Log response
            logger.info(
                "Request completed",
                method=request.method,
                url=str(request.url),
                status_code=response.status_code,
                process_time=process_time
            )
            
            # Add processing time header
            response.headers["X-Process-Time"] = str(process_time)
            
            return response
            
        except Exception as e:
            process_time = time.time() - start_time
            
            logger.error(
                "Request failed",
                method=request.method,
                url=str(request.url),
                error=str(e),
                process_time=process_time
            )
            
            raise

# Middleware configuration
app.add_middleware(RequestLoggingMiddleware)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time", "X-Total-Count"]
)

# Trusted host middleware (security)
if not settings.DEBUG:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.ALLOWED_HOSTS
    )

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Setup exception handlers
setup_exception_handlers(app)

# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint for load balancers and monitoring.
    
    Returns basic application status and database connectivity.
    """
    try:
        from database.db import get_database_status
        db_status = await get_database_status()
        
        return {
            "status": "healthy",
            "timestamp": time.time(),
            "version": settings.API_VERSION,
            "environment": settings.ENVIRONMENT,
            "database": db_status,
            "services": {
                "api": "online",
                "ai_processor": "online",
                "notifications": "online"
            }
        }
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        raise HTTPException(status_code=503, detail="Service temporarily unavailable")

# Metrics endpoint for Prometheus
@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """
    Prometheus metrics endpoint.
    
    Provides application metrics in Prometheus format for monitoring
    and alerting systems.
    """
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# Root endpoint
@app.get("/", tags=["Root"])
@limiter.limit("100/minute")
async def root(request: Request):
    """
    API root endpoint with basic information.
    """
    return {
        "message": "Road Hazard Detection API",
        "version": settings.API_VERSION,
        "environment": settings.ENVIRONMENT,
        "documentation": f"{settings.BASE_URL}/docs" if settings.DEBUG else None,
        "endpoints": {
            "auth": f"{settings.BASE_URL}/api/v1/auth",
            "hazards": f"{settings.BASE_URL}/api/v1/hazards",
            "alerts": f"{settings.BASE_URL}/api/v1/alerts",
            "analytics": f"{settings.BASE_URL}/api/v1/analytics"
        },
        "features": [
            "AI-powered hazard detection",
            "Real-time geospatial alerts",
            "Community verification",
            "Privacy protection",
            "RESTful API",
            "WebSocket support"
        ]
    }

# API version information
@app.get("/api/v1", tags=["API Info"])
@limiter.limit("100/minute")
async def api_v1_info(request: Request):
    """
    API v1 information and capabilities.
    """
    return {
        "version": "1.0.0",
        "release_date": "2024-11-13",
        "features": {
            "authentication": "JWT-based authentication",
            "hazard_detection": "5 hazard types supported",
            "geospatial": "PostGIS-powered location queries",
            "real_time": "WebSocket notifications",
            "analytics": "Statistical analysis and trends",
            "privacy": "Automatic PII filtering"
        },
        "supported_hazards": [
            "pothole",
            "speed_breaker", 
            "stalled_vehicle",
            "debris",
            "road_damage"
        ],
        "rate_limits": {
            "public": "100 requests/minute",
            "authenticated": "1000 requests/minute",
            "uploads": "10 requests/minute"
        }
    }

# Include API routers
app.include_router(
    auth.router,
    prefix="/api/v1/auth",
    tags=["Authentication"]
)

app.include_router(
    hazards.router,
    prefix="/api/v1/hazards",
    tags=["Hazards"]
)

app.include_router(
    alerts.router,
    prefix="/api/v1/alerts",
    tags=["Alerts"]
)

app.include_router(
    analytics.router,
    prefix="/api/v1/analytics",
    tags=["Analytics"]
)

# Static files (if needed)
if settings.STATIC_FILES_DIR and Path(settings.STATIC_FILES_DIR).exists():
    app.mount("/static", StaticFiles(directory=settings.STATIC_FILES_DIR), name="static")

# Custom error handlers
@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler with structured logging"""
    logger.warning(
        "HTTP exception",
        status_code=exc.status_code,
        detail=exc.detail,
        method=request.method,
        url=str(request.url)
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "type": "http_exception",
                "status_code": exc.status_code,
                "message": exc.detail,
                "timestamp": time.time()
            }
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unexpected errors"""
    logger.error(
        "Unhandled exception",
        error=str(exc),
        error_type=type(exc).__name__,
        method=request.method,
        url=str(request.url),
        exc_info=True
    )
    
    # Don't expose internal errors in production
    if settings.DEBUG:
        detail = str(exc)
    else:
        detail = "Internal server error"
    
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "type": "internal_error",
                "status_code": 500,
                "message": detail,
                "timestamp": time.time()
            }
        }
    )

# Startup message
@app.on_event("startup")
async def startup_message():
    """Log startup message"""
    logger.info(
        "Road Hazard Detection API started",
        version=settings.API_VERSION,
        environment=settings.ENVIRONMENT,
        debug=settings.DEBUG,
        docs_url="/docs" if settings.DEBUG else "disabled"
    )

if __name__ == "__main__":
    import uvicorn
    
    # Development server configuration
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info" if settings.DEBUG else "warning",
        access_log=settings.DEBUG
    )