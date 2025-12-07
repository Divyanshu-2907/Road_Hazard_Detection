from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api.models import Hazard, HazardStatus
from api.schemas import AnalyticsSummary
from database.db import get_session

router = APIRouter()


@router.get("/summary", response_model=AnalyticsSummary)
async def analytics_summary(session: AsyncSession = Depends(get_session)):
    total_stmt = select(func.count()).select_from(Hazard)
    active_stmt = select(func.count()).where(Hazard.status == HazardStatus.ACTIVE)
    resolved_stmt = select(func.count()).where(Hazard.status == HazardStatus.RESOLVED)
    false_stmt = select(func.count()).where(Hazard.status == HazardStatus.FALSE_POSITIVE)

    total = (await session.execute(total_stmt)).scalar() or 0
    active = (await session.execute(active_stmt)).scalar() or 0
    resolved = (await session.execute(resolved_stmt)).scalar() or 0
    false_positive = (await session.execute(false_stmt)).scalar() or 0

    distribution_result = await session.execute(
        select(Hazard.hazard_type, func.count()).group_by(Hazard.hazard_type)
    )
    distribution = defaultdict(int)
    for hazard_type, count in distribution_result.all():
        distribution[hazard_type.value] = count

    average_confidence_stmt = select(func.avg(Hazard.confidence_score))
    avg_confidence = (await session.execute(average_confidence_stmt)).scalar()

    return AnalyticsSummary(
        total_hazards=total,
        active_hazards=active,
        resolved_hazards=resolved,
        false_positive_hazards=false_positive,
        hazard_distribution=dict(distribution),
        average_confidence=float(avg_confidence) if avg_confidence is not None else None,
    )

