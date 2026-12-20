"""
Day 47 · Databases: SQL basics, SQLite, SQLAlchemy/SQLModel, CRUD endpoints

1. Raw SQL with Python's built-in sqlite3: tables, INSERT, SELECT, WHERE, JOIN, GROUP BY
2. Why "?" placeholders matter: SQL injection, shown safely
3. The same tables as Python classes with SQLModel (SQLAlchemy + Pydantic)
4. FastAPI CRUD endpoints on a real database file, one session per request

    python "Day 47 - Databases SQL and SQLModel.py"
"""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.testclient import TestClient
from sqlmodel import Field, Relationship, Session, SQLModel, col, create_engine, func, select

HERE = Path(__file__).parent
DATA = HERE / "data"                     # git-ignored
DATA.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Raw SQL
# ------------------------------------------------------------
print("=== 1. SQL with sqlite3 ===")
db = sqlite3.connect(":memory:")         # a database that lives in RAM, gone at the end
db.executescript("""
CREATE TABLE places (
    id    INTEGER PRIMARY KEY,
    name  TEXT UNIQUE NOT NULL,
    x     REAL, y REAL
);
CREATE TABLE visits (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor   TEXT NOT NULL,
    place_id  INTEGER NOT NULL REFERENCES places(id),   -- foreign key: links to places
    status    TEXT DEFAULT 'waiting'
);
""")
db.executemany("INSERT INTO places (name, x, y) VALUES (?, ?, ?)",
               [("counter", 4, 2), ("atm", 8, -1), ("exit", 0, -5)])
db.executemany("INSERT INTO visits (visitor, place_id, status) VALUES (?, ?, ?)",
               [("Ayesha", 2, "done"), ("Bilal", 1, "waiting"), ("Sana", 2, "escorting"),
                ("Omar", 2, "waiting"), ("Hina", 3, "done")])

queries = {
    "Everyone still waiting (WHERE)":
        "SELECT visitor FROM visits WHERE status = 'waiting'",
    "Visits with the place name (JOIN)":
        "SELECT v.visitor, p.name FROM visits v JOIN places p ON p.id = v.place_id ORDER BY v.id",
    "Busiest place (GROUP BY + COUNT)":
        "SELECT p.name, COUNT(*) AS n FROM visits v JOIN places p ON p.id = v.place_id "
        "GROUP BY p.name ORDER BY n DESC",
}
for title, sql in queries.items():
    print(f"{title}:\n  {sql}\n  -> {db.execute(sql).fetchall()}")

db.execute("UPDATE visits SET status = 'done' WHERE visitor = ?", ("Sana",))
db.execute("DELETE FROM visits WHERE status = 'done'")
db.commit()                                                # save the changes
print("After UPDATE + DELETE:", db.execute("SELECT visitor, status FROM visits").fetchall())

# ------------------------------------------------------------
# 2. SQL injection
# ------------------------------------------------------------
print("\n=== 2. SQL injection ===")
evil = "x' OR '1'='1"
unsafe = f"SELECT visitor FROM visits WHERE visitor = '{evil}'"     # string-built: NEVER do this
print("String-built query:", unsafe)
print("  returns", db.execute(unsafe).fetchall(), " <- every row, the WHERE was hijacked")
print("With a ? placeholder returns", db.execute("SELECT visitor FROM visits WHERE visitor = ?",
                                                 (evil,)).fetchall(), " <- treated as plain text")
db.close()


# ------------------------------------------------------------
# 3. SQLModel: tables as classes
# ------------------------------------------------------------
class Place(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(index=True, unique=True)
    x: float
    y: float
    visits: list["Visit"] = Relationship(back_populates="place")


class VisitBase(SQLModel):
    visitor: str = Field(min_length=1, max_length=50)
    place_id: int = Field(foreign_key="place.id")


class Visit(VisitBase, table=True):
    id: int | None = Field(default=None, primary_key=True)
    status: str = "waiting"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    place: Place | None = Relationship(back_populates="visits")


class VisitCreate(VisitBase):             # what the client sends (no id, no status)
    pass


class VisitRead(VisitBase):               # what the API returns
    id: int
    status: str
    created_at: datetime


class VisitUpdate(SQLModel):              # PATCH: every field optional
    status: str | None = None
    place_id: int | None = None


DB_FILE = DATA / "day47_escort.db"
DB_FILE.unlink(missing_ok=True)
engine = create_engine(f"sqlite:///{DB_FILE}")             # Postgres: "postgresql://user:pw@host/db"
SQLModel.metadata.create_all(engine)                        # CREATE TABLE for every table=True class

with Session(engine) as s:
    s.add_all([Place(name="counter", x=4, y=2), Place(name="atm", x=8, y=-1), Place(name="exit", x=0, y=-5)])
    s.commit()


# ------------------------------------------------------------
# 4. CRUD endpoints
# ------------------------------------------------------------
def get_session():
    with Session(engine) as session:     # opened per request, closed after (even on errors)
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
app = FastAPI(title="Visits with a database")


@app.post("/visits", response_model=VisitRead, status_code=201)
def create_visit(data: VisitCreate, session: SessionDep):
    if session.get(Place, data.place_id) is None:
        raise HTTPException(404, f"place {data.place_id} not found")
    visit = Visit.model_validate(data)
    session.add(visit)
    session.commit()
    session.refresh(visit)                # get the id the database gave it
    return visit


@app.get("/visits", response_model=list[VisitRead])
def list_visits(session: SessionDep, status: str | None = None,
                limit: Annotated[int, Query(le=100)] = 20):
    q = select(Visit).order_by(col(Visit.id)).limit(limit)
    if status:
        q = q.where(Visit.status == status)
    return session.exec(q).all()


@app.get("/visits/{vid}", response_model=VisitRead)
def get_visit(vid: int, session: SessionDep):
    visit = session.get(Visit, vid)
    if not visit:
        raise HTTPException(404, f"visit {vid} not found")
    return visit


@app.patch("/visits/{vid}", response_model=VisitRead)
def update_visit(vid: int, data: VisitUpdate, session: SessionDep):
    visit = get_visit(vid, session)
    for key, value in data.model_dump(exclude_unset=True).items():   # only fields that were sent
        setattr(visit, key, value)
    session.add(visit)
    session.commit()
    session.refresh(visit)
    return visit


@app.delete("/visits/{vid}", status_code=204)
def delete_visit(vid: int, session: SessionDep):
    session.delete(get_visit(vid, session))
    session.commit()


@app.get("/stats/places")
def busiest_places(session: SessionDep):
    q = (select(Place.name, func.count(col(Visit.id)))
         .join(Visit, isouter=True).group_by(Place.name).order_by(func.count(col(Visit.id)).desc()))
    return [{"place": name, "visits": n} for name, n in session.exec(q).all()]


print("\n=== 4. FastAPI + SQLModel CRUD (file:", DB_FILE.name + ") ===")
client = TestClient(app)


def show(method, path, **kw):
    r = client.request(method, path, **kw)
    text = r.text if len(r.text) < 120 else r.text[:117] + "..."
    print(f"{method:6s} {path:20s} -> {r.status_code}  {text}")


for name, pid in [("Ayesha", 2), ("Bilal", 1), ("Sana", 2)]:
    show("POST", "/visits", json={"visitor": name, "place_id": pid})
show("POST", "/visits", json={"visitor": "Omar", "place_id": 9})
show("PATCH", "/visits/2", json={"status": "done"})
show("GET", "/visits?status=waiting")
show("DELETE", "/visits/3")
show("GET", "/stats/places")

# the data really is on disk: open the file with plain sqlite3
with sqlite3.connect(DB_FILE) as raw:
    print("\nStraight from the .db file:", raw.execute("SELECT id, visitor, status FROM visit").fetchall())
    print("Tables SQLModel created:", [r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")])
