"""
Day 50 · Week 7 review + Flask vs FastAPI, side by side

1. The SAME endpoint in Flask and in FastAPI
2. Send both the same good and bad requests and compare the answers
3. Speed of each through its test client (just for a feel, not a real benchmark)
4. Week 7 from memory: quick checks

    python "Day 50 - Week 7 Review Flask vs FastAPI.py"
"""
import inspect
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.testclient import TestClient
from flask import Flask, jsonify, request
from pydantic import BaseModel, Field

PLACES = {"counter", "atm", "exit", "manager"}


# ------------------------------------------------------------
# 1a. Flask: I check everything myself
# ------------------------------------------------------------
flask_app = Flask(__name__)


@flask_app.post("/interact")
def flask_interact():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="body must be JSON"), 400
    errors = []
    text = body.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= 500:
        errors.append("text: 1-500 characters")
    people = body.get("people_count", 0)
    if not isinstance(people, int) or isinstance(people, bool) or not 0 <= people <= 100:
        errors.append("people_count: whole number 0-100")
    dest = body.get("destination")
    if dest is not None and dest not in PLACES:
        errors.append(f"destination: one of {sorted(PLACES)}")
    if errors:
        return jsonify(errors=errors), 422
    return jsonify(ok=True, people_count=people, destination=dest)


# ------------------------------------------------------------
# 1b. FastAPI: I describe the data, it checks it
# ------------------------------------------------------------
fastapi_app = FastAPI()


class InteractIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    people_count: int = Field(default=0, ge=0, le=100)
    destination: Literal["counter", "atm", "exit", "manager"] | None = None


@fastapi_app.post("/interact")
def fastapi_interact(body: InteractIn):
    return {"ok": True, "people_count": body.people_count, "destination": body.destination}


def lines(fn):
    return len([l for l in inspect.getsource(fn).splitlines() if l.strip() and not l.strip().startswith("#")])


def main():
    print("=== 1. Code size for the same endpoint ===")
    print(f"Flask:   {lines(flask_interact):2d} lines (route + hand-written checks)")
    print(f"FastAPI: {lines(fastapi_interact) + lines(InteractIn):2d} lines (model + route)")

    fl, fa = flask_app.test_client(), TestClient(fastapi_app)
    cases = [
        ("good", {"text": "I need cash", "people_count": 2, "destination": "atm"}),
        ("empty text", {"text": ""}),
        ("people as text '3'", {"text": "hi", "people_count": "3"}),
        ("bad destination", {"text": "hi", "destination": "vault"}),
        ("not JSON", None),
    ]
    print("\n=== 2. Same requests to both ===")
    print(f"{'request':20s} | {'Flask':>5s} | {'FastAPI':>7s} | FastAPI says")
    for name, body in cases:
        if body is None:
            rf = fl.post("/interact", data="{oops", content_type="application/json")
            ra = fa.post("/interact", content="{oops", headers={"Content-Type": "application/json"})
        else:
            rf, ra = fl.post("/interact", json=body), fa.post("/interact", json=body)
        note = ra.json()
        if ra.status_code == 422:
            note = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in note["detail"])
        elif ra.status_code == 200:
            note = f"people_count={note['people_count']!r}"
        print(f"{name:20s} | {rf.status_code:>5d} | {ra.status_code:>7d} | {str(note)[:70]}")

    print("\n=== 3. 300 good requests through each test client ===")
    good = cases[0][1]
    for name, client in (("Flask", fl), ("FastAPI", fa)):
        client.post("/interact", json=good)
        t0 = time.perf_counter()
        for _ in range(300):
            client.post("/interact", json=good)
        ms = (time.perf_counter() - t0) / 300 * 1000
        print(f"{name:8s} {ms:.2f} ms per request")
    print("(test clients skip the network, so this is framework overhead only; a real")
    print(" server under load is a different test, and the LLM call will dominate anyway)")

    print("\n=== 4. Week 7 from memory ===")
    checks = {
        "201 means": "Created",
        "401 vs 403": "who are you? vs I know you, but no",
        "PUT vs PATCH": "replace all vs change some fields",
        "never build SQL with": "f-strings: use ? placeholders",
        "JWT payload is": "readable by anyone, only the signature needs the secret",
        "async helps when code is": "waiting (network, DB, LLM), not calculating",
        "background task runs": "after the response is sent",
    }
    for q, a in checks.items():
        print(f"  {q:26s} -> {a}")


if __name__ == "__main__":
    main()
