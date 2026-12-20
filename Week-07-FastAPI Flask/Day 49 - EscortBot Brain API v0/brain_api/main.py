"""EscortBot Brain API v0 (Day 49).

The robot sends what a visitor said + how many people it sees; the API logs the
visit in SQLite and answers with an action. Staff can list visits and stats.

    uvicorn brain_api.main:app --reload            # docs at http://127.0.0.1:8000/docs
"""
import hmac
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlmodel import Session, col, func, select

from brain_api.db import Sighting, Visit, get_session, init_db, now
from brain_api.decide import decide

API_KEY = os.environ.get("BRAIN_API_KEY", "dev-robot-key")       # real key lives in .env


@asynccontextmanager
async def lifespan(_app):
    init_db()                                                    # create tables on start-up
    yield


app = FastAPI(title="EscortBot Brain API", version="0.1.0", lifespan=lifespan,
              description="v0: rule-based decisions, SQLite visit log. LLM brain comes in Phase 2.")
SessionDep = Annotated[Session, Depends(get_session)]


def robot_auth(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if x_api_key is None or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "missing or wrong X-API-Key")


Robot = Depends(robot_auth)


# ---------- schemas ----------
class InteractIn(BaseModel):
    robot_id: str = Field(default="escortbot-01", max_length=40)
    text: str = Field(min_length=1, max_length=500)
    people_count: int = Field(default=0, ge=0, le=100)


class InteractOut(BaseModel):
    visit_id: int
    action: str
    destination: str | None
    say: str


class SightingIn(BaseModel):
    robot_id: str = "escortbot-01"
    people_count: int = Field(ge=0, le=100)
    location: str | None = None


# ---------- routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


@app.post("/v0/interact", response_model=InteractOut, dependencies=[Robot], tags=["robot"])
def interact(body: InteractIn, session: SessionDep):
    d = decide(body.text, body.people_count)
    visit = Visit(robot_id=body.robot_id, text=body.text, intent=d.intent, action=d.action,
                  destination=d.destination, people_count=body.people_count,
                  status="open" if d.action in ("escort", "wait") else "done",
                  finished_at=None if d.action in ("escort", "wait") else now())
    session.add(visit)
    session.commit()
    session.refresh(visit)
    return InteractOut(visit_id=visit.id, action=d.action, destination=d.destination, say=d.say)


@app.post("/v0/visits/{vid}/complete", dependencies=[Robot], tags=["robot"])
def complete_visit(vid: int, session: SessionDep, success: bool = True):
    visit = session.get(Visit, vid)
    if visit is None:
        raise HTTPException(404, f"visit {vid} not found")
    visit.status = "done" if success else "failed"
    visit.finished_at = now()
    session.add(visit)
    session.commit()
    return {"visit_id": vid, "status": visit.status}


@app.post("/v0/sightings", status_code=201, dependencies=[Robot], tags=["robot"])
def add_sighting(body: SightingIn, session: SessionDep):
    s = Sighting(**body.model_dump())
    session.add(s)
    session.commit()
    return {"id": s.id}


@app.get("/v0/visits", response_model=list[Visit], tags=["staff"])
def list_visits(session: SessionDep, status: str | None = None,
                limit: Annotated[int, Query(ge=1, le=200)] = 50):
    q = select(Visit).order_by(col(Visit.id).desc()).limit(limit)
    if status:
        q = q.where(Visit.status == status)
    return session.exec(q).all()


@app.get("/v0/stats", tags=["staff"])
def stats(session: SessionDep):
    by_dest = session.exec(select(Visit.destination, func.count()).where(col(Visit.destination).is_not(None))
                           .group_by(Visit.destination)).all()
    by_action = session.exec(select(Visit.action, func.count()).group_by(Visit.action)).all()
    return {"visits": session.exec(select(func.count()).select_from(Visit)).one(),
            "by_destination": dict(by_dest), "by_action": dict(by_action)}
