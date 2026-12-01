"""
FasalDrishti – Database connection and SQLAlchemy models.

Uses PostgreSQL + PostGIS via SQLAlchemy and GeoAlchemy2.
"""

import os
from datetime import date, datetime

from geoalchemy2 import Geometry
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    func,
)
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://fasaldrishti:fasaldrishti@localhost:5432/fasaldrishti",
)

database_url = make_url(DATABASE_URL)
if database_url.drivername == "postgresql":
    database_url = database_url.set(drivername="postgresql+psycopg2")
engine = create_engine(database_url, pool_pre_ping=True, pool_size=10, max_overflow=20)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ── Base ─────────────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    """Declarative base shared by all models."""

    pass


# ── Models ───────────────────────────────────────────────────────────────────
class Village(Base):
    """Administrative village with its boundary polygon."""

    __tablename__ = "villages"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, index=True)
    block = Column(String(255), nullable=False, index=True)
    district = Column(String(255), nullable=False, index=True)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    area_ha = Column(Float, nullable=False)

    yield_predictions = relationship(
        "YieldPrediction", back_populates="village", cascade="all, delete-orphan"
    )
    crop_loss_events = relationship(
        "CropLossEvent", back_populates="village", cascade="all, delete-orphan"
    )
    weather_records = relationship(
        "WeatherRecord", back_populates="village", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Village(id={self.id}, name='{self.name}', block='{self.block}')>"


class YieldPrediction(Base):
    """Model-generated yield prediction for a village in a given season/year."""

    __tablename__ = "yield_predictions"

    id = Column(Integer, primary_key=True, index=True)
    village_id = Column(
        Integer, ForeignKey("villages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    season = Column(String(50), nullable=False, index=True)   # kharif / rabi
    year = Column(Integer, nullable=False, index=True)
    predicted_yield = Column(Float, nullable=False)            # kg/ha
    model_version = Column(String(50), nullable=False)
    cloud_cover_fraction = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    village = relationship("Village", back_populates="yield_predictions")

    def __repr__(self) -> str:
        return (
            f"<YieldPrediction(village_id={self.village_id}, "
            f"season='{self.season}', year={self.year}, "
            f"predicted_yield={self.predicted_yield})>"
        )


class CropLossEvent(Base):
    """Detected crop-loss / anomaly event for a village."""

    __tablename__ = "crop_loss_events"

    id = Column(Integer, primary_key=True, index=True)
    village_id = Column(
        Integer, ForeignKey("villages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    season = Column(String(50), nullable=False, index=True)
    year = Column(Integer, nullable=False, index=True)
    loss_type = Column(String(100), nullable=False)           # drought, flood, pest, etc.
    severity = Column(String(50), nullable=False)             # low, medium, high, severe
    detection_date = Column(Date, nullable=False)
    official_date = Column(Date, nullable=True)               # CCE official confirmation date

    village = relationship("Village", back_populates="crop_loss_events")

    def __repr__(self) -> str:
        return (
            f"<CropLossEvent(village_id={self.village_id}, "
            f"loss_type='{self.loss_type}', severity='{self.severity}')>"
        )


class WeatherRecord(Base):
    """Daily weather observation for a village."""

    __tablename__ = "weather_records"

    id = Column(Integer, primary_key=True, index=True)
    village_id = Column(
        Integer, ForeignKey("villages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    date = Column(Date, nullable=False, index=True)
    rainfall = Column(Float, nullable=True)                   # mm
    temp_max = Column(Float, nullable=True)                   # °C
    temp_min = Column(Float, nullable=True)                   # °C
    solar_radiation = Column(Float, nullable=True)            # MJ/m²

    village = relationship("Village", back_populates="weather_records")

    def __repr__(self) -> str:
        return f"<WeatherRecord(village_id={self.village_id}, date={self.date})>"


# ── Helpers ──────────────────────────────────────────────────────────────────
def get_db():
    """FastAPI dependency – yields a DB session and ensures it is closed."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables (safe to call repeatedly – uses CREATE IF NOT EXISTS)."""
    Base.metadata.create_all(bind=engine)
