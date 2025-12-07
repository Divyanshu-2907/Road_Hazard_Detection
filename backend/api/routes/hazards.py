from datetime import datetime, timedelta
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from geoalchemy2.shape import from_shape
from shapely.geometry import Point
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.models import Hazard, HazardFeedback, HazardStatus, User
from api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HazardCreate,
    HazardDetailResponse,
    HazardResponse,
    NearbyHazardsResponse,
)
from core.security import TokenPayload, get_current_user
from database.db import get_session

router = APIRouter()

DUPLICATE_RADIUS_METERS = 50
DUPLICATE_MINUTES = 5


def _point_from_coords(latitude: float, longitude: float):
    return from_shape(Point(float(longitude), float(latitude)), srid=4326)


async def _get_current_user(session: AsyncSession, payload: TokenPayload) -> User:
    user = await session.get(User, int(payload.sub))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.post("", response_model=HazardResponse, status_code=status.HTTP_201_CREATED)
async def create_hazard(
    hazard_in: HazardCreate,
    token_payload: TokenPayload = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    reporter = await _get_current_user(session, token_payload)

    location_geom = _point_from_coords(hazard_in.latitude, hazard_in.longitude)
    duplicate_stmt = (
        select(Hazard)
        .where(
            Hazard.hazard_type == hazard_in.hazard_type,
            func.ST_DWithin(Hazard.location, location_geom, DUPLICATE_RADIUS_METERS),
            Hazard.created_at >= datetime.utcnow() - timedelta(minutes=DUPLICATE_MINUTES),
        )
        .limit(1)
    )
    duplicate_result = await session.execute(duplicate_stmt)
    existing = duplicate_result.scalar_one_or_none()

    if existing:
        existing.verification_count += 1
        await session.commit()
        await session.refresh(existing)
        return existing

    hazard = Hazard(
        hazard_type=hazard_in.hazard_type,
        severity=hazard_in.severity,
        latitude=hazard_in.latitude,
        longitude=hazard_in.longitude,
        confidence_score=hazard_in.confidence_score,
        image_url=None,
        status=HazardStatus.ACTIVE,
        detected_by=reporter.id,
        location=location_geom,
    )
    session.add(hazard)
    await session.commit()
    await session.refresh(hazard)
    return hazard


@router.get("/nearby", response_model=List[HazardResponse])
async def get_nearby_hazards(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    radius: int = Query(2000, gt=0, le=10000),
    session: AsyncSession = Depends(get_session),
):
    reference = func.ST_GeogFromText(f"SRID=4326;POINT({longitude} {latitude})")
    distance = func.ST_Distance(Hazard.location, reference).label("distance_meters")

    stmt = (
        select(Hazard, distance)
        .where(func.ST_DWithin(Hazard.location, reference, radius))
        .order_by(distance)
    )
    result = await session.execute(stmt)

    hazards: List[Hazard] = []
    for hazard, dist in result.all():
        hazard.distance_meters = int(dist) if dist is not None else None
        hazards.append(hazard)

    return hazards


@router.get("/{hazard_id}", response_model=HazardDetailResponse)
async def get_hazard(
    hazard_id: int,
    session: AsyncSession = Depends(get_session),
):
    hazard = await session.get(Hazard, hazard_id)
    if not hazard:
        raise HTTPException(status_code=404, detail="Hazard not found")
    return hazard


@router.post("/{hazard_id}/feedback", response_model=FeedbackResponse, status_code=201)
async def submit_feedback(
    hazard_id: int,
    feedback: FeedbackRequest,
    token_payload: TokenPayload = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    user = await _get_current_user(session, token_payload)
    hazard = await session.get(Hazard, hazard_id)
    if not hazard:
        raise HTTPException(status_code=404, detail="Hazard not found")

    feedback_entry = HazardFeedback(
        hazard_id=hazard.id,
        user_id=user.id,
        feedback_type=feedback.feedback_type,
        comment=feedback.comment,
    )

    session.add(feedback_entry)

    await session.execute(
        update(Hazard)
        .where(Hazard.id == hazard.id)
        .values(verification_count=Hazard.verification_count + 1)
    )

    await session.commit()
    await session.refresh(feedback_entry)
    return feedback_entry

