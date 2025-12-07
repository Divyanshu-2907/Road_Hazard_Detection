from datetime import datetime
from decimal import Decimal
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from api.models import (
    FeedbackType,
    HazardSeverity,
    HazardStatus,
    HazardType,
)


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenRefreshRequest(BaseModel):
    refresh_token: str


class UserBase(BaseModel):
    email: EmailStr
    full_name: Optional[str] = None


class UserCreate(UserBase):
    password: str = Field(min_length=8)


class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    password: Optional[str] = Field(default=None, min_length=8)


class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class HazardBase(BaseModel):
    hazard_type: HazardType
    severity: HazardSeverity = HazardSeverity.MEDIUM
    latitude: Decimal
    longitude: Decimal
    confidence_score: Optional[Decimal] = Field(default=None, ge=0, le=1)
    image_url: Optional[str] = None


class HazardCreate(HazardBase):
    image_data: Optional[str] = Field(default=None, description="Base64-encoded image")


class HazardUpdate(BaseModel):
    severity: Optional[HazardSeverity] = None
    status: Optional[HazardStatus] = None


class HazardResponse(HazardBase):
    id: int
    verification_count: int
    status: HazardStatus
    detected_by: Optional[int] = None
    created_at: datetime
    distance_meters: Optional[int] = None

    model_config = ConfigDict(from_attributes=True)


class HazardDetailResponse(HazardResponse):
    reporter: Optional[UserResponse] = None


class FeedbackRequest(BaseModel):
    feedback_type: FeedbackType
    comment: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    id: int
    hazard_id: int
    user_id: int
    feedback_type: FeedbackType
    comment: Optional[str]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AlertResponse(BaseModel):
    id: int
    hazard_id: int
    user_id: int
    distance_meters: int
    sent_at: datetime
    hazard: HazardResponse

    model_config = ConfigDict(from_attributes=True)


class NearbyHazardsResponse(BaseModel):
    hazards: List[HazardResponse]
    total: int


class AnalyticsSummary(BaseModel):
    total_hazards: int
    active_hazards: int
    resolved_hazards: int
    false_positive_hazards: int
    hazard_distribution: dict[str, int]
    average_confidence: Optional[float]

