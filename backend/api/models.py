from datetime import datetime
from enum import Enum

from geoalchemy2 import Geography
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import relationship

from database.db import Base


class HazardType(str, Enum):
    POTHOLE = "pothole"
    SPEED_BREAKER = "speed_breaker"
    STALLED_VEHICLE = "stalled_vehicle"
    DEBRIS = "debris"
    ROAD_DAMAGE = "road_damage"


class HazardSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class HazardStatus(str, Enum):
    ACTIVE = "active"
    RESOLVED = "resolved"
    FALSE_POSITIVE = "false_positive"


class FeedbackType(str, Enum):
    CONFIRM = "confirm"
    RESOLVED = "resolved"
    FALSE_POSITIVE = "false_positive"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    hazards = relationship("Hazard", back_populates="reporter")
    alerts = relationship("Alert", back_populates="user")
    feedback = relationship("HazardFeedback", back_populates="user")


class Hazard(Base):
    __tablename__ = "hazards"
    __table_args__ = (
        UniqueConstraint(
            "hazard_type",
            "latitude",
            "longitude",
            name="uq_hazard_type_location",
        ),
    )

    id = Column(Integer, primary_key=True)
    hazard_type = Column(SAEnum(HazardType), nullable=False)
    severity = Column(SAEnum(HazardSeverity), nullable=False, default=HazardSeverity.MEDIUM)
    location = Column(Geography(geometry_type="POINT", srid=4326), nullable=False)
    latitude = Column(Numeric(10, 8), nullable=False)
    longitude = Column(Numeric(11, 8), nullable=False)
    image_url = Column(String(500), nullable=True)
    confidence_score = Column(Numeric(4, 2), nullable=True)
    verification_count = Column(Integer, default=1, nullable=False)
    status = Column(SAEnum(HazardStatus), default=HazardStatus.ACTIVE, nullable=False)
    detected_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    reporter = relationship("User", back_populates="hazards")
    alerts = relationship("Alert", back_populates="hazard")
    feedback = relationship("HazardFeedback", back_populates="hazard")


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True)
    hazard_id = Column(Integer, ForeignKey("hazards.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    distance_meters = Column(Integer, nullable=False)
    sent_at = Column(DateTime(timezone=True), default=func.now(), nullable=False)

    hazard = relationship("Hazard", back_populates="alerts")
    user = relationship("User", back_populates="alerts")


class HazardFeedback(Base):
    __tablename__ = "hazard_feedback"

    id = Column(Integer, primary_key=True)
    hazard_id = Column(Integer, ForeignKey("hazards.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    feedback_type = Column(SAEnum(FeedbackType), nullable=False)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=func.now(), nullable=False)

    hazard = relationship("Hazard", back_populates="feedback")
    user = relationship("User", back_populates="feedback")


