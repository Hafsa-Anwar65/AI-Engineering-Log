"""
Day 48 · Auth (API keys, JWT basics), background tasks, async endpoints, WebSockets, tests

1. API key in a header: for machines (the robot)
2. JWT: for people (staff log in once, get a signed token)
3. Background tasks: answer fast, do slow work after
4. async endpoints: wait for several slow things at the same time
5. WebSockets: a live two-way connection (staff dashboard)
6. Tests with TestClient (pytest functions at the bottom)

    python "Day 48 - Auth Background Tasks Async WebSockets.py"            # demo
    python -m pytest -v "Day 48 - Auth Background Tasks Async WebSockets.py" # 8 tests
"""
import asyncio
import hashlib
import hmac
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt                                       # pip install pyjwt
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.testclient import TestClient
from pydantic import BaseModel

# Secrets come from the environment in real life (.env, never in git).
# These fallbacks are for the demo only.
ROBOT_API_KEY = os.environ.get("ESCORT_API_KEY", "demo-robot-key")
JWT_SECRET = os.environ.get("ESCORT_JWT_SECRET", "demo-only-secret-set-ESCORT_JWT_SECRET-in-env")   # HS256 wants >= 32 bytes
JWT_MINUTES = 30


# ------------------------------------------------------------
# Passwords: store a salted hash, never the password
# ------------------------------------------------------------
def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)   # slow on purpose
    return salt.hex() + ":" + digest.hex()


def check_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split(":")
    again = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
    return hmac.compare_digest(again, digest_hex)                               # constant-time compare


STAFF = {"hamza": {"password": hash_password("teller-123"), "role": "manager"},
         "sara": {"password": hash_password("counter-456"), "role": "teller"}}


# ------------------------------------------------------------
# 1. API key dependency (robot -> API)
# ------------------------------------------------------------
def require_robot(x_api_key: Annotated[str | None, Header()] = None) -> str:
    if x_api_key is None or not hmac.compare_digest(x_api_key, ROBOT_API_KEY):
        raise HTTPException(401, "missing or wrong X-API-Key")
    return "escortbot-01"


# ------------------------------------------------------------
# 2. JWT (staff -> API)
# ------------------------------------------------------------
def make_token(username: str, role: str) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": username, "role": role, "iat": now, "exp": now + timedelta(minutes=JWT_MINUTES)}
    return jwt.encode(claims, JWT_SECRET, algorithm="HS256")


bearer = HTTPBearer(auto_error=False)


def current_staff(creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> dict:
    if creds is None:
        raise HTTPException(401, "missing Bearer token")
    try:
        return jwt.decode(creds.credentials, JWT_SECRET, algorithms=["HS256"])   # checks signature + exp
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "invalid token")


def require_manager(staff: Annotated[dict, Depends(current_staff)]) -> dict:
    if staff["role"] != "manager":
        raise HTTPException(403, "managers only")       # 401 = who are you? 403 = I know you, but no
    return staff


# ------------------------------------------------------------
# The app
# ------------------------------------------------------------
app = FastAPI(title="EscortBot Brain API · Day 48")
EVENTS: list[dict] = []                 # what background tasks wrote
AUDIT: list[str] = []


class Login(BaseModel):
    username: str
    password: str


class Sighting(BaseModel):
    people: int
    location: str


def write_audit(robot: str, sighting: Sighting):
    """Slow work (pretend: save to disk, send to analytics). Runs AFTER the response is sent."""
    time.sleep(0.2)
    AUDIT.append(f"{robot} saw {sighting.people} people at {sighting.location}")


@app.post("/auth/login")
def login(body: Login):
    user = STAFF.get(body.username)
    if not user or not check_password(body.password, user["password"]):
        raise HTTPException(401, "wrong username or password")     # same message for both: don't leak which
    return {"access_token": make_token(body.username, user["role"]), "token_type": "bearer"}


@app.post("/robot/sightings", status_code=202)
def report_sighting(s: Sighting, tasks: BackgroundTasks, robot: Annotated[str, Depends(require_robot)]):
    EVENTS.append({"robot": robot, **s.model_dump()})
    tasks.add_task(write_audit, robot, s)                # 202 Accepted: got it, finishing in the background
    return {"accepted": True, "crowded": s.people >= 4}


@app.get("/staff/events")
def list_events(staff: Annotated[dict, Depends(current_staff)]):
    return {"viewer": staff["sub"], "events": EVENTS}


@app.delete("/staff/events", status_code=204)
def clear_events(_: Annotated[dict, Depends(require_manager)]):
    EVENTS.clear()


async def fake_service(name: str, seconds: float) -> str:
    await asyncio.sleep(seconds)                         # like waiting for a database or an LLM
    return name


@app.get("/status")
async def status():
    """Three 0.3 s checks. Awaited together they take ~0.3 s, not 0.9 s."""
    t0 = time.perf_counter()
    names = await asyncio.gather(fake_service("database", 0.3), fake_service("nav2", 0.3),
                                 fake_service("detector", 0.3))
    return {"ok": names, "seconds": round(time.perf_counter() - t0, 2)}


@app.websocket("/ws/dashboard")
async def dashboard(ws: WebSocket):
    """Staff screen: send a command, get a live reply on the same open connection."""
    await ws.accept()
    await ws.send_json({"type": "hello", "events": len(EVENTS)})
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
            elif msg.get("type") == "latest":
                await ws.send_json({"type": "latest", "event": EVENTS[-1] if EVENTS else None})
            else:
                await ws.send_json({"type": "error", "detail": "unknown message"})
    except WebSocketDisconnect:
        pass


# ------------------------------------------------------------
# Demo
# ------------------------------------------------------------
def demo():
    c = TestClient(app)
    robot = {"X-API-Key": ROBOT_API_KEY}

    print("=== 1. API key (robot) ===")
    print("no key        ->", c.post("/robot/sightings", json={"people": 2, "location": "atm"}).status_code)
    print("wrong key     ->", c.post("/robot/sightings", json={"people": 2, "location": "atm"},
                                     headers={"X-API-Key": "guess"}).status_code)
    r = c.post("/robot/sightings", json={"people": 5, "location": "counter"}, headers=robot)
    print("right key     ->", r.status_code, r.json())
    print("audit log (written by the background task after the reply):", AUDIT)

    print("\n=== 2. JWT (staff) ===")
    print("wrong password ->", c.post("/auth/login", json={"username": "sara", "password": "x"}).status_code)
    sara = c.post("/auth/login", json={"username": "sara", "password": "counter-456"}).json()["access_token"]
    hamza = c.post("/auth/login", json={"username": "hamza", "password": "teller-123"}).json()["access_token"]
    print("token =", sara[:40] + "...  (3 parts: header.payload.signature)")
    print("payload inside (anyone can READ it, only the server can SIGN it):",
          jwt.decode(sara, options={"verify_signature": False}))
    print("GET /staff/events without token ->", c.get("/staff/events").status_code)
    print("GET /staff/events as sara       ->", c.get("/staff/events", headers={"Authorization": f"Bearer {sara}"}).json())
    tampered = sara[:-4] + ("AAAA" if not sara.endswith("AAAA") else "BBBB")
    print("tampered token                  ->", c.get("/staff/events", headers={"Authorization": f"Bearer {tampered}"}).json())
    print("DELETE as sara (teller)         ->", c.delete("/staff/events", headers={"Authorization": f"Bearer {sara}"}).status_code)
    print("DELETE as hamza (manager)       ->", c.delete("/staff/events", headers={"Authorization": f"Bearer {hamza}"}).status_code)

    print("\n=== 4. async: 3 waits of 0.3 s at the same time ===")
    print(c.get("/status").json())

    print("\n=== 5. WebSocket ===")
    c.post("/robot/sightings", json={"people": 1, "location": "exit"}, headers=robot)
    with c.websocket_connect("/ws/dashboard") as ws:
        print("server:", ws.receive_json())
        for msg in ({"type": "ping"}, {"type": "latest"}, {"type": "dance"}):
            ws.send_json(msg)
            print(f"sent {msg} -> {ws.receive_json()}")


# ------------------------------------------------------------
# 6. Tests (pytest finds the test_ functions)
# ------------------------------------------------------------
client = TestClient(app)


def token_for(user, pw):
    return client.post("/auth/login", json={"username": user, "password": pw}).json()["access_token"]


def test_password_hash_is_salted_and_checkable():
    a, b = hash_password("same"), hash_password("same")
    assert a != b and check_password("same", a) and not check_password("other", a)


def test_robot_needs_api_key():
    assert client.post("/robot/sightings", json={"people": 1, "location": "atm"}).status_code == 401
    r = client.post("/robot/sightings", json={"people": 4, "location": "atm"}, headers={"X-API-Key": ROBOT_API_KEY})
    assert r.status_code == 202 and r.json()["crowded"] is True


def test_login_rejects_wrong_password():
    assert client.post("/auth/login", json={"username": "sara", "password": "nope"}).status_code == 401


def test_token_gives_access_and_tampering_fails():
    tok = token_for("sara", "counter-456")
    assert client.get("/staff/events", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
    assert client.get("/staff/events", headers={"Authorization": f"Bearer {tok}x"}).status_code == 401


def test_expired_token_is_rejected():
    old = jwt.encode({"sub": "sara", "role": "teller", "exp": datetime.now(timezone.utc) - timedelta(seconds=1)},
                     JWT_SECRET, algorithm="HS256")
    r = client.get("/staff/events", headers={"Authorization": f"Bearer {old}"})
    assert r.status_code == 401 and r.json()["detail"] == "token expired"


def test_only_manager_can_clear():
    assert client.delete("/staff/events", headers={"Authorization": f"Bearer {token_for('sara', 'counter-456')}"}).status_code == 403
    assert client.delete("/staff/events", headers={"Authorization": f"Bearer {token_for('hamza', 'teller-123')}"}).status_code == 204


def test_async_checks_run_together():
    assert client.get("/status").json()["seconds"] < 0.6


def test_websocket_ping():
    with client.websocket_connect("/ws/dashboard") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


if __name__ == "__main__":
    demo()
