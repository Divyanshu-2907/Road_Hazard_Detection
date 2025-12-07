from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.models import User
from api.schemas import Token, UserCreate, UserResponse, UserUpdate
from core.security import (
    create_access_token,
    create_refresh_token,
    get_current_user,
    get_password_hash,
    verify_password,
    TokenPayload,
)
from database.db import get_session

router = APIRouter()


async def _get_user_by_email(session: AsyncSession, email: str) -> User | None:
    result = await session.execute(select(User).where(User.email == email))
    return result.scalar_one_or_none()


async def _get_user_by_id(session: AsyncSession, user_id: int) -> User | None:
    return await session.get(User, user_id)


@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: UserCreate,
    session: AsyncSession = Depends(get_session),
):
    existing_user = await _get_user_by_email(session, payload.email)
    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")

    user = User(
        email=payload.email.lower(),
        full_name=payload.full_name,
        password_hash=get_password_hash(payload.password),
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)

    access_token = create_access_token(subject=str(user.id))
    refresh_token = create_refresh_token(subject=str(user.id))

    return Token(access_token=access_token, refresh_token=refresh_token)


class LoginRequest(UserCreate):
    pass


@router.post("/login", response_model=Token)
async def login_user(
    payload: LoginRequest,
    session: AsyncSession = Depends(get_session),
):
    user = await _get_user_by_email(session, payload.email)
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    access_token = create_access_token(subject=str(user.id))
    refresh_token = create_refresh_token(subject=str(user.id))
    return Token(access_token=access_token, refresh_token=refresh_token)


@router.put("/users/profile", response_model=UserResponse)
async def update_profile(
    updates: UserUpdate,
    token_payload: TokenPayload = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
):
    user = await _get_user_by_id(session, int(token_payload.sub))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if updates.full_name is not None:
        user.full_name = updates.full_name
    if updates.password:
        user.password_hash = get_password_hash(updates.password)

    await session.commit()
    await session.refresh(user)
    return user

