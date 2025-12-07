#!/usr/bin/env python3
"""
Simple Test Server for Road Hazard Detection Backend
This is a minimal server to test the basic functionality without database dependencies.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Create FastAPI app
app = FastAPI(
    title="Road Hazard Detection API",
    description="Simple test server for Road Hazard Detection System",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Road Hazard Detection API",
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": "2024-11-24T18:30:00Z",
        "service": "road-hazard-backend"
    }

@app.get("/api/v1/hazards")
async def get_hazards():
    """Get sample hazards"""
    return {
        "hazards": [
            {
                "id": 1,
                "hazard_type": "pothole",
                "severity": "medium",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "status": "active",
                "created_at": "2024-11-24T18:00:00Z"
            },
            {
                "id": 2,
                "hazard_type": "debris",
                "severity": "high",
                "latitude": 40.7130,
                "longitude": -74.0062,
                "status": "active",
                "created_at": "2024-11-24T18:15:00Z"
            }
        ],
        "total": 2
    }

@app.get("/api/v1/hazards/nearby")
async def get_nearby_hazards(latitude: float = 40.7128, longitude: float = -74.0060, radius: int = 2000):
    """Get nearby hazards"""
    return {
        "hazards": [
            {
                "id": 1,
                "hazard_type": "pothole",
                "severity": "medium",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "distance_meters": 50,
                "status": "active"
            }
        ],
        "total": 1,
        "search_params": {
            "latitude": latitude,
            "longitude": longitude,
            "radius": radius
        }
    }

if __name__ == "__main__":
    print("🚀 Starting Road Hazard Detection API Server...")
    print("📍 Server will be available at: http://localhost:8000")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("❤️  Health Check: http://localhost:8000/health")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
