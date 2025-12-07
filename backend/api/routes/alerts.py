from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.models import Alert, User
from api.schemas import AlertResponse
from core.security import TokenPayload, get_current_user
from database.db import get_session

router = APIRouter()


async def _get_current_user(session: AsyncSession, payload: TokenPayload) -> User:
    user = await session.get(User, int(payload.sub))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.get("/history", response_model=List[AlertResponse])
async def get_alert_history(
    token_payload: TokenPayload = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    user = await _get_current_user(session, token_payload)

    stmt = (
        select(Alert)
        .options(selectinload(Alert.hazard))
        .where(Alert.user_id == user.id)
        .order_by(Alert.sent_at.desc())
    )
    result = await session.execute(stmt)
    alerts = result.scalars().all()
    return alerts

