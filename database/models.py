import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

Json = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(512))
    title: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    summary_status: Mapped[str] = mapped_column(String(16), default="pending")   # pending | ready | failed
    summary_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_path: Mapped[str | None] = mapped_column(Text, nullable=True)            # raw PDF stays on disk


class Section(Base):
    __tablename__ = "sections"

    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(Text)
    page: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class Chunk(Base):
    __tablename__ = "chunks"

    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    chunk_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    section_kind: Mapped[str] = mapped_column(String(32))
    section_title: Mapped[str] = mapped_column(Text)
    page: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class Summary(Base):
    __tablename__ = "summaries"

    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    sections: Mapped[dict] = mapped_column(Json)
    text: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class KeywordQuery(Base):
    __tablename__ = "keyword_queries"

    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    terms: Mapped[list] = mapped_column(Json)
    quality: Mapped[float] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(Json, default=dict)      # the four FIS inputs
    arxiv_query: Mapped[str] = mapped_column(Text)
    youtube_query: Mapped[str] = mapped_column(Text)


class LookupResult(Base):
    __tablename__ = "lookup_results"

    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), primary_key=True)      # arxiv | youtube
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    item: Mapped[dict] = mapped_column(Json)       # includes hits, score, matched_queries
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QAHistory(Base):
    __tablename__ = "qa_history"
    __table_args__ = (Index("ix_qa_paper_time", "paper_id", "asked_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), ForeignKey("papers.id", ondelete="CASCADE"))
    asked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    sources: Mapped[list] = mapped_column(Json)
    sections_searched: Mapped[list | str] = mapped_column(Json)
    latency_ms: Mapped[int] = mapped_column(Integer)
    # answers are produced by background jobs: pending -> done | failed
    status: Mapped[str] = mapped_column(String(16), default="done", server_default="done")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
