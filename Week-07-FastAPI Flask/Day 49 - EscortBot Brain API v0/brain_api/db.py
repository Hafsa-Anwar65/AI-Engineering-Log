"""Tables + database connection (SQLite by default, Postgres by changing one URL)."""
import os
from datetime import datetime, timezone

from sqlmodel import Field, Session, SQLModel, create_engine


def now():
    return datetime.now(timezone.utc)


class Visit(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    robot_id: str = Field(index=True)
    text: str                                    # what the visitor said
    intent: str
    action: str
    destination: str | None = None
    people_count: int = 0
    status: str = "open"                         # open -> done
    created_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None


class Sighting(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    robot_id: str = Field(index=True)
    people_count: int
    location: str | None = None
    created_at: datetime = Field(default_factory=now)


DB_URL = os.environ.get("BRAIN_DB_URL", "sqlite:///data/brain.db")
engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})


def init_db(eng=None):
    eng = eng or engine
    if str(eng.url).startswith("sqlite:///") and "/" in str(eng.url)[10:]:
        os.makedirs(os.path.dirname(str(eng.url)[10:]), exist_ok=True)
    SQLModel.metadata.create_all(eng)


def get_session():
    with Session(engine) as session:
        yield session
