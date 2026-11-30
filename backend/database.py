import os
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(ROOT_DIR, "resume_matcher.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class MatchRecord(Base):
    __tablename__ = "match_records"

    id = Column(Integer, primary_key=True, index=True)
    candidate_name = Column(String(120), default="Candidate")
    job_title = Column(String(150), default="Target Role")
    engine_used = Column(String(64), default="hybrid")
    overall_score = Column(Float, nullable=False)
    semantic_score = Column(Float, nullable=False)
    tfidf_score = Column(Float, nullable=False)
    skill_coverage = Column(Float, nullable=False)
    experience_years = Column(Float, default=0.0)
    matched_skills = Column(Text, default="")
    missing_skills = Column(Text, default="")
    resume_excerpt = Column(Text, default="")
    jd_excerpt = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
