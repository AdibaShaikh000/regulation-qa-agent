"""SQLAlchemy async models for Q&A history and CFR version caching."""

import json
from datetime import datetime, timezone
from typing import AsyncIterator

from sqlalchemy import DateTime, String, Text, UniqueConstraint, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_engine = None
_async_session_maker: async_sessionmaker | None = None


def _get_engine():
    """Return the shared async engine, creating it on first call."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(settings.database_url, echo=False)
    return _engine


def _get_session_maker() -> async_sessionmaker:
    """Return the shared async session factory."""
    global _async_session_maker
    if _async_session_maker is None:
        _async_session_maker = async_sessionmaker(
            _get_engine(), expire_on_commit=False, class_=AsyncSession
        )
    return _async_session_maker


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


class QuestionSession(Base):
    """Tracks a user conversation session across multiple Q&A exchanges."""

    __tablename__ = "question_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class QuestionAnswer(Base):
    """Stores a single question/answer pair with citations and agent trace metadata."""

    __tablename__ = "question_answers"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[str] = mapped_column(Text, default="[]")        # JSON array
    parts_fetched: Mapped[str] = mapped_column(Text, default="[]")    # JSON array
    agent_trace: Mapped[str] = mapped_column(Text, default="[]")      # JSON array
    confidence: Mapped[str] = mapped_column(String(16), default="low")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class CfrVersionCache(Base):
    """Tracks the last-seen version hash for each CFR title/part to detect amendments."""

    __tablename__ = "cfr_version_cache"

    __table_args__ = (UniqueConstraint("title", "part", name="uq_title_part"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(16), nullable=False)
    part: Mapped[str] = mapped_column(String(32), nullable=False)
    version_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    last_checked: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    amendment_date: Mapped[str] = mapped_column(String(32), default="")


async def init_db() -> None:
    """Create all database tables if they do not exist."""
    engine = _get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialised")


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency — yields an async DB session and ensures cleanup."""
    async with _get_session_maker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------


async def create_session(session_id: str) -> QuestionSession:
    """Create and persist a new QuestionSession, returning it."""
    async with _get_session_maker()() as db:
        qs = QuestionSession(session_id=session_id)
        db.add(qs)
        await db.commit()
        await db.refresh(qs)
        return qs


async def get_or_create_session(session_id: str) -> QuestionSession:
    """Return an existing session or create one if absent."""
    async with _get_session_maker()() as db:
        result = await db.execute(
            select(QuestionSession).where(QuestionSession.session_id == session_id)
        )
        qs = result.scalar_one_or_none()
        if qs is None:
            qs = QuestionSession(session_id=session_id)
            db.add(qs)
            await db.commit()
            await db.refresh(qs)
        return qs


async def save_answer(
    session_id: str,
    question: str,
    answer: str,
    citations: list,
    parts_fetched: list,
    agent_trace: list,
    confidence: str = "low",
) -> QuestionAnswer:
    """Persist a Q&A record to the database and return it."""
    await get_or_create_session(session_id)
    async with _get_session_maker()() as db:
        qa = QuestionAnswer(
            session_id=session_id,
            question=question,
            answer=answer,
            citations=json.dumps(citations),
            parts_fetched=json.dumps(parts_fetched),
            agent_trace=json.dumps(agent_trace),
            confidence=confidence,
        )
        db.add(qa)
        await db.commit()
        await db.refresh(qa)
        return qa


async def get_session_history(session_id: str) -> list[dict]:
    """Return all Q&A records for a session, oldest first."""
    async with _get_session_maker()() as db:
        result = await db.execute(
            select(QuestionAnswer)
            .where(QuestionAnswer.session_id == session_id)
            .order_by(QuestionAnswer.created_at)
        )
        rows = result.scalars().all()
        out = []
        for row in rows:
            out.append(
                {
                    "id": row.id,
                    "session_id": row.session_id,
                    "question": row.question,
                    "answer": row.answer,
                    "citations": json.loads(row.citations or "[]"),
                    "parts_fetched": json.loads(row.parts_fetched or "[]"),
                    "agent_trace": json.loads(row.agent_trace or "[]"),
                    "confidence": row.confidence,
                    "created_at": row.created_at.isoformat(),
                }
            )
        return out


async def get_recent_sessions(limit: int = 20) -> list[dict]:
    """Return recent sessions with question count and last activity timestamp."""
    async with _get_session_maker()() as db:
        result = await db.execute(
            select(QuestionSession).order_by(QuestionSession.updated_at.desc()).limit(limit)
        )
        sessions = result.scalars().all()
        out = []
        for s in sessions:
            count_result = await db.execute(
                select(func.count(QuestionAnswer.id)).where(
                    QuestionAnswer.session_id == s.session_id
                )
            )
            count = count_result.scalar() or 0
            out.append(
                {
                    "session_id": s.session_id,
                    "question_count": count,
                    "created_at": s.created_at.isoformat(),
                    "last_activity": s.updated_at.isoformat(),
                }
            )
        return out


async def delete_session(session_id: str) -> int:
    """Delete all Q&A records for a session. Returns number of deleted rows."""
    async with _get_session_maker()() as db:
        result = await db.execute(
            select(QuestionAnswer).where(QuestionAnswer.session_id == session_id)
        )
        rows = result.scalars().all()
        count = len(rows)
        for row in rows:
            await db.delete(row)

        sess_result = await db.execute(
            select(QuestionSession).where(QuestionSession.session_id == session_id)
        )
        sess = sess_result.scalar_one_or_none()
        if sess:
            await db.delete(sess)

        await db.commit()
        return count
