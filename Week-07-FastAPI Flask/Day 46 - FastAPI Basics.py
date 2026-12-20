"""
Day 46 · FastAPI basics: path/query params, Pydantic models, auto docs, dependency injection

Same visits API again, now in FastAPI. The big difference from Flask: I
describe the data with type hints, and FastAPI validates it, converts it and
writes the docs for me.

    python "Day 46 - FastAPI Basics.py"          # demo with TestClient
    python "Day 46 - FastAPI Basics.py" serve    # http://127.0.0.1:8000/docs  <- interactive docs
"""
import json
import sys
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, status
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

Destination = Literal["counter", "atm", "exit", "manager"]
Status = Literal["waiting", "escorting", "done"]


# ------------------------------------------------------------
# Pydantic models = the shape of the data, checked automatically
# ------------------------------------------------------------
class VisitIn(BaseModel):
    """What the robot sends."""
    visitor: str = Field(min_length=1, max_length=50, examples=["Ayesha"])
    destination: Destination
    party_size: int = Field(default=1, ge=1, le=10)


class VisitOut(VisitIn):
    """What the API sends back: the input + fields the server adds."""
    id: int
    status: Status = "waiting"
    created_at: datetime


class StatusUpdate(BaseModel):
    status: Status


# ------------------------------------------------------------
# Dependencies: things a route needs, given to it by FastAPI
# ------------------------------------------------------------
class Store:
    """In-memory database for today (a real one tomorrow)."""

    def __init__(self):
        self.visits: dict[int, VisitOut] = {}
        self.next_id = 1

    def add(self, v: VisitIn) -> VisitOut:
        out = VisitOut(id=self.next_id, created_at=datetime.now(timezone.utc), **v.model_dump())
        self.visits[out.id] = out
        self.next_id += 1
        return out


STORE = Store()


def get_store() -> Store:
    return STORE


def pagination(skip: Annotated[int, Query(ge=0)] = 0,
               limit: Annotated[int, Query(ge=1, le=100)] = 10) -> dict:
    """Reusable: any list route can ask for this and get checked skip/limit."""
    return {"skip": skip, "limit": limit}


StoreDep = Annotated[Store, Depends(get_store)]

app = FastAPI(title="EscortBot Brain API", version="0.1",
              description="Day 46: learning FastAPI with the visits resource")


@app.post("/visits", response_model=VisitOut, status_code=status.HTTP_201_CREATED, tags=["visits"])
def create_visit(visit: VisitIn, store: StoreDep):
    """The body is parsed and validated into a VisitIn before this line runs."""
    return store.add(visit)


@app.get("/visits", response_model=list[VisitOut], tags=["visits"])
def list_visits(store: StoreDep,
                page: Annotated[dict, Depends(pagination)],
                status_filter: Annotated[Status | None, Query(alias="status")] = None):
    items = [v for v in store.visits.values() if status_filter in (None, v.status)]
    return items[page["skip"]: page["skip"] + page["limit"]]


@app.get("/visits/{vid}", response_model=VisitOut, tags=["visits"])
def get_visit(vid: Annotated[int, Path(ge=1)], store: StoreDep):
    if vid not in store.visits:
        raise HTTPException(status_code=404, detail=f"visit {vid} not found")
    return store.visits[vid]


@app.patch("/visits/{vid}", response_model=VisitOut, tags=["visits"])
def update_status(vid: int, update: StatusUpdate, store: StoreDep):
    visit = get_visit(vid, store)
    visit.status = update.status
    return visit


@app.delete("/visits/{vid}", status_code=status.HTTP_204_NO_CONTENT, tags=["visits"])
def delete_visit(vid: int, store: StoreDep):
    if store.visits.pop(vid, None) is None:
        raise HTTPException(status_code=404, detail=f"visit {vid} not found")


def demo():
    client = TestClient(app)

    def show(method, path, **kw):
        r = client.request(method, path, **kw)
        body = r.text if len(r.text) < 140 else r.text[:137] + "..."
        print(f"{method:6s} {path:28s} -> {r.status_code}  {body}")
        return r

    print("=== Typed routes ===")
    show("POST", "/visits", json={"visitor": "Ayesha", "destination": "atm"})
    show("POST", "/visits", json={"visitor": "Bilal", "destination": "counter", "party_size": 3})
    show("POST", "/visits", json={"visitor": "Sana", "destination": "exit"})
    show("PATCH", "/visits/1", json={"status": "escorting"})
    show("GET", "/visits?status=waiting&limit=1")
    show("DELETE", "/visits/3")

    print("\n=== Validation I didn't write ===")
    r = show("POST", "/visits", json={"visitor": "", "destination": "vault", "party_size": 50})
    for e in r.json()["detail"]:
        print(f"   {'.'.join(map(str, e['loc'])):22s} {e['msg']}")
    show("GET", "/visits/abc")
    show("GET", "/visits/0")
    show("GET", "/visits?limit=500")
    show("GET", "/visits/99")

    print("\n=== Auto docs: the OpenAPI schema FastAPI wrote from my code ===")
    spec = client.get("/openapi.json").json()
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            print(f"  {method.upper():6s} {path:14s} {op['summary']}")
    print("  Models:", ", ".join(spec["components"]["schemas"]))
    print("  VisitIn.destination allowed values:",
          json.dumps(spec["components"]["schemas"]["VisitIn"]["properties"]["destination"]["enum"]))
    print("  Swagger UI at /docs, ReDoc at /redoc ->", client.get("/docs").status_code)

    print("\n=== Dependency override: swap the store in a test ===")
    app.dependency_overrides[get_store] = lambda: Store()          # a fresh, empty store
    print("  GET /visits with a test store ->", client.get("/visits").json())
    app.dependency_overrides.clear()
    print("  GET /visits with the real store ->", len(client.get("/visits").json()), "visits")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        demo()
