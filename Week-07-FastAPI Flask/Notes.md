# 📝 Week 7 · FastAPI & Flask from the Basics

> My notes, in my own words. One section per day.

**Days this week:**
[Day 44](#-day-44--how-the-web-works-http-rest-json) ·
[Day 45](#-day-45--flask-basics) ·
[Day 46](#-day-46--fastapi-basics) ·
[Day 47](#-day-47--databases-sql-sqlite-sqlmodel) ·
[Day 48](#-day-48--auth-background-tasks-async-websockets) ·
[Day 49](#-day-49--build-escortbot-brain-api-v0) ·
[Day 50](#-day-50--week-7-review--flask-vs-fastapi)

**Goal of the week:** build a CRUD API with validation, a database and tests from scratch, then **EscortBot Brain API v0**.

---

## 📅 Day 44 · How the Web Works: HTTP, REST, JSON

**Date:** Dec 14, 2026
**Code:** [`Day 44 - How the Web Works HTTP and REST.py`](./Day%2044%20-%20How%20the%20Web%20Works%20HTTP%20and%20REST.py)

No Flask or FastAPI today: only Python's standard library, so I can see what the frameworks will do for me later.

### 1. HTTP Is Just Text

A client sends a **request**, the server sends back a **response**. Both are plain text:

```text
GET /visits HTTP/1.1            <- method, path, version
Host: localhost                 <- headers
Accept: application/json
                                <- blank line, then the body (none for GET)

HTTP/1.0 200 OK                 <- status line
Content-Type: application/json  <- headers
Content-Length: 2

[]                              <- body
```

I sent this by hand over a raw socket and got exactly that back ✅

### 2. Methods

| Method | Means | Has a body? | Safe to repeat? |
|---|---|:-:|:-:|
| **GET** | Read | No | ✅ |
| **POST** | Create | Yes | ❌ (creates another one) |
| **PUT** | Replace | Yes | ✅ (same result every time) |
| **PATCH** | Change part of it | Yes | Depends |
| **DELETE** | Remove | No | ✅ |

### 3. Status Codes

| Code | Name | When my API sends it |
|:-:|---|---|
| **200** | OK | Read or updated |
| **201** | Created | New visit, with a `Location: /visits/1` header |
| **204** | No Content | Deleted, nothing to send back |
| **400** | Bad Request | Body is not valid JSON |
| **404** | Not Found | No visit with that id |
| **405** | Method Not Allowed | `POST /visits/1` |
| **422** | Unprocessable | Valid JSON but a field is missing |
| **500** | Server Error | My bug, never the client's fault |

Rule: **2xx** = worked, **4xx** = client's mistake, **5xx** = server's mistake.

### 4. Headers

| Header | Job |
|---|---|
| `Content-Type: application/json` | What the body is |
| `Content-Length` | How many bytes the body has |
| `Location` | Where the new thing lives (after 201) |
| `Accept` | What the client wants back |
| `Authorization` | Who is asking (API key or token, Day 48) |

### 5. REST Design

**Nouns in the URL, verbs in the method:**

| ✅ REST | ❌ Not REST |
|---|---|
| `POST /visits` | `GET /createVisit?name=Ayesha` |
| `GET /visits/1` | `POST /getVisit` |
| `DELETE /visits/1` | `GET /deleteVisit/1` |

### 6. My API Running

```text
POST   /visits      -> 201  Location: /visits/1  {"id": 1, "visitor": "Ayesha", "destination": "atm", "status": "waiting"}
POST   /visits      -> 201  Location: /visits/2  {"id": 2, "visitor": "Bilal", ...}
PUT    /visits/1    -> 200  {"id": 1, ..., "status": "escorted"}
DELETE /visits/2    -> 204  (no body)

GET    /visits/99   -> 404  {"error": "visit 99 not found"}
POST   /visits      -> 422  {"error": "missing field 'destination'"}
POST   /visits      -> 400  {"error": "body is not valid JSON"}
POST   /visits/1    -> 405  {"error": "POST only on /visits"}
```

> 💡 With only the standard library I had to write the path parsing, JSON reading, validation and every header by hand: ~100 lines for one resource. That's exactly what Flask (Day 45) and FastAPI (Day 46) do for me.

### 7. curl

```bash
curl http://127.0.0.1:8044/visits                                  # GET
curl -i http://127.0.0.1:8044/visits/1                             # -i shows status + headers
curl -X POST http://127.0.0.1:8044/visits \
     -H "Content-Type: application/json" \
     -d '{"visitor": "Ayesha", "destination": "atm"}'              # POST with a JSON body
curl -X DELETE http://127.0.0.1:8044/visits/1
```

Postman does the same with buttons, and saves requests in collections.

---

## 📅 Day 45 · Flask Basics

**Date:** Dec 15, 2026
**Code:** [`Day 45 - Flask Basics.py`](./Day%2045%20-%20Flask%20Basics.py)

### 1. Same API, a Lot Less Code

| By hand (Day 44) | Flask |
|---|---|
| Split `self.path` myself | `@visits_bp.get("/<int:vid>")` gives me `vid` as an int |
| `json.loads(rfile.read(...))` | `request.get_json()` |
| Write status line + every header | `return data, 201, {"Location": ...}` |
| `?status=` parsing | `request.args.get("status")` |

```python
@visits_bp.post("")
def create_visit():
    body = request.get_json(silent=True)
    ...
    return VISITS[vid], 201, {"Location": url_for("visits.get_visit", vid=vid)}
```

### 2. Pieces

| Piece | What |
|---|---|
| **Route** | URL + method → my function |
| **Blueprint** | A group of routes (`/api/visits/...`) I plug into the app |
| **App factory** `create_app()` | Builds a fresh app: one per test |
| **`abort(404, "...")`** + `@errorhandler` | Errors as JSON instead of an HTML page |
| **Template** (Jinja2) | HTML with `{{ name }}` and `{% for %}` |
| **`app.test_client()`** | Calls routes with no server running |

### 3. Results

```text
POST   /api/visits                -> 201  Location: /api/visits/1
GET    /api/visits?status=waiting -> 200  [{... "visitor":"Bilal" ...}]
DELETE /api/visits/2              -> 204
PUT    /api/visits/1              -> 405  (no PUT route)
GET    /                          -> <h1>Demo Branch · 1 visit</h1> <li>Ayesha → atm (escorting)</li>
```

> 💡 Flask still lets **me** check the data: I wrote the "missing field" check myself. FastAPI does that part for me (tomorrow).

---

## 📅 Day 46 · FastAPI Basics

**Date:** Dec 16, 2026
**Code:** [`Day 46 - FastAPI Basics.py`](./Day%2046%20-%20FastAPI%20Basics.py)

### 1. Describe the Data, FastAPI Checks It

```python
class VisitIn(BaseModel):
    visitor: str = Field(min_length=1, max_length=50)
    destination: Literal["counter", "atm", "exit", "manager"]
    party_size: int = Field(default=1, ge=1, le=10)

@app.post("/visits", response_model=VisitOut, status_code=201)
def create_visit(visit: VisitIn, store: StoreDep):     # body already parsed + validated here
    return store.add(visit)
```

One bad request, **three** clear errors, and I wrote no checking code:

```text
POST /visits {"visitor": "", "destination": "vault", "party_size": 50} -> 422
   body.visitor        String should have at least 1 character
   body.destination    Input should be 'counter', 'atm', 'exit' or 'manager'
   body.party_size     Input should be less than or equal to 10
```

### 2. Params

| Kind | Example | Declared as |
|---|---|---|
| Path | `/visits/5` | `vid: Annotated[int, Path(ge=1)]` |
| Query | `?status=waiting&limit=1` | `limit: Annotated[int, Query(le=100)] = 10` |
| Body | JSON | a Pydantic model |

`/visits/abc` and `/visits/0` both get 422 automatically.

### 3. Dependency Injection

A route asks for what it needs; FastAPI gives it:

```python
def pagination(skip: int = 0, limit: Annotated[int, Query(le=100)] = 10): ...
def list_visits(store: StoreDep, page: Annotated[dict, Depends(pagination)]): ...
```

Best part: in a test I swap the real store for an empty one with **`app.dependency_overrides`**, no code change.

### 4. Auto Docs

FastAPI writes an **OpenAPI** schema from my code: 5 routes, 5 models, even the allowed destinations. `/docs` = Swagger UI where I can try every route in the browser.

| | Flask | FastAPI |
|---|---|---|
| Validation | I write it | From type hints |
| Docs | Extra package | Built in (`/docs`) |
| async | Possible | Built for it |
| Best for | Small apps, HTML pages | JSON APIs (like my robot's brain) |

---

## 📅 Day 47 · Databases: SQL, SQLite, SQLModel

**Date:** Dec 17, 2026
**Code:** [`Day 47 - Databases SQL and SQLModel.py`](./Day%2047%20-%20Databases%20SQL%20and%20SQLModel.py)

### 1. SQL Basics

```sql
CREATE TABLE visits (id INTEGER PRIMARY KEY, visitor TEXT NOT NULL,
                     place_id INTEGER REFERENCES places(id), status TEXT DEFAULT 'waiting');
SELECT visitor FROM visits WHERE status = 'waiting';                  -- [Bilal, Omar]
SELECT v.visitor, p.name FROM visits v JOIN places p ON p.id = v.place_id;
SELECT p.name, COUNT(*) FROM visits v JOIN places p ON ... GROUP BY p.name;   -- atm 3, exit 1, counter 1
UPDATE visits SET status = 'done' WHERE visitor = ?;
DELETE FROM visits WHERE status = 'done';
```

| Word | Meaning |
|---|---|
| **Primary key** | Unique id of a row |
| **Foreign key** | A column pointing at another table's row |
| **JOIN** | Combine rows from two tables |
| **GROUP BY** | One row per group, with COUNT / SUM / AVG |
| **commit** | Save the changes for real |

### 2. SQL Injection

```text
visitor = "x' OR '1'='1"
f"... WHERE visitor = '{visitor}'"   -> returned EVERY row (the WHERE was hijacked) ❌
"... WHERE visitor = ?", (visitor,)  -> returned nothing (treated as text) ✅
```

**Never build SQL with f-strings.** Always `?` placeholders (or an ORM).

### 3. SQLModel = Tables as Python Classes

```python
class Visit(VisitBase, table=True):
    id: int | None = Field(default=None, primary_key=True)
    place_id: int = Field(foreign_key="place.id")
    place: Place | None = Relationship(back_populates="visits")

engine = create_engine("sqlite:///data/day47_escort.db")   # Postgres: just a different URL
SQLModel.metadata.create_all(engine)                        # CREATE TABLE for me
```

Separate models for **create / read / update**: the client never sends `id` or `status`, and PATCH only changes fields that were sent (`exclude_unset=True`).

### 4. CRUD on a Real File

One **session per request** through a dependency (opened, then always closed):

```text
POST   /visits  {"place_id": 9}  -> 404  place 9 not found
PATCH  /visits/2                 -> 200  status done
GET    /stats/places             -> [{"place":"atm","visits":1},{"place":"counter","visits":1},{"place":"exit","visits":0}]
Straight from the .db file: [(1, 'Ayesha', 'waiting'), (2, 'Bilal', 'done')]
```

| SQLite | Postgres |
|---|---|
| One file, no server | A real server |
| Perfect for the robot, tests, demos | Many users writing at once, production |

---

## 📅 Day 48 · Auth, Background Tasks, Async, WebSockets

**Date:** Dec 18, 2026
**Code:** [`Day 48 - Auth Background Tasks Async WebSockets.py`](./Day%2048%20-%20Auth%20Background%20Tasks%20Async%20WebSockets.py)

### 1. Two Kinds of Auth

| | API key | JWT |
|---|---|---|
| For | Machines (the robot) | People (staff) |
| How | `X-API-Key: ...` header on every call | Log in once → signed token → `Authorization: Bearer ...` |
| Expires | When I change it | Built in (`exp`, 30 min) |

```text
no key / wrong key           -> 401
right key                    -> 202 {"accepted": true, "crowded": true}
tampered token               -> 401 invalid token
expired token                -> 401 token expired
DELETE as sara (teller)      -> 403   <- 401 = who are you?  403 = I know you, but no
DELETE as hamza (manager)    -> 204
```

- A JWT's payload is **readable by anyone** (`{"sub": "sara", "role": "teller", "exp": ...}`), only **signing** needs the secret. Never put secrets inside it
- Passwords: stored as a **salted, slow hash** (PBKDF2, 200,000 rounds), compared with `hmac.compare_digest`
- Same error for wrong user and wrong password: don't tell attackers which one exists
- Secrets come from environment variables, never from git

### 2. Background Tasks

```python
tasks.add_task(write_audit, robot, sighting)    # runs AFTER the response is sent
return {"accepted": True}                        # 202: got it, finishing in the background
```

The robot gets its answer immediately; the slow save happens after.

### 3. async

```python
names = await asyncio.gather(check("database"), check("nav2"), check("detector"))   # 0.3 s each
```

→ **0.3 s total**, not 0.9 s. `async` helps when the code **waits** (network, database, LLM), not when it calculates.

### 4. WebSocket

An open, two-way connection (a phone call instead of letters):

```text
server: {"type": "hello", "events": 1}
sent {"type": "ping"}   -> {"type": "pong"}
sent {"type": "latest"} -> {"type": "latest", "event": {"robot": "escortbot-01", "people": 1, "location": "exit"}}
```

For a live staff dashboard that shows the robot without refreshing.

### 5. Tests

`python -m pytest -v "Day 48 - ...py"` → **8 passed**: password hashing, API key, wrong password, tampered and expired tokens, manager-only route, async timing, WebSocket.

---

## 📅 Day 49 · 🛠️ Build: EscortBot Brain API v0

**Date:** Dec 19, 2026
**Code:** [`Day 49 - EscortBot Brain API v0/`](./Day%2049%20-%20EscortBot%20Brain%20API%20v0/) · bridge node: [`escort_brain_bridge`](../Week-06-ROS2%20Basics/ros2_ws/src/escort_brain_bridge/)

### 1. What It Does

```text
visitor: "I need to withdraw cash"
  [brain_bridge] (ROS 2) -- POST /v0/interact {text, people_count} --> [Brain API] --> SQLite
         <-- {"action": "escort", "destination": "atm", "say": "The ATM is this way, please follow me."}
  -> /brain/say, then Day 38's /escort action, then POST /v0/visits/2/complete
```

### 2. Live Run

```text
[brain_bridge]: 'Assalam o alaikum' (2 people) -> answer
[brain_bridge]: 'I need to withdraw cash' (2 people) -> escort atm
[brain_bridge]: Visit 2 done ✅
[brain_bridge]: 'deposit a cheque' (5 people) -> wait counter
GET /v0/stats -> {"visits":3,"by_destination":{"atm":1,"counter":1},"by_action":{"answer":1,"escort":1,"wait":1}}
```

### 3. Design Choices

| Choice | Why |
|---|---|
| Rules first (`decide.py`), LLM later | A baseline to beat, and tests that the LLM version must also pass |
| Whole-word matching | `cashier` must not mean `cash` |
| 4+ people → **wait** | Uses the detector's `/people_count` (Week 5–6) |
| API key from the **environment**, not a ROS parameter | Parameters are readable by anyone on the robot's network |
| HTTP call in a **thread** in the bridge | The ROS node keeps working while the API answers |
| API down → robot apologises | It never crashes or freezes in front of a customer |
| Each test gets an **in-memory** database | Tests never touch real data or each other |

### 4. Tests

| Where | Tests |
|---|---|
| `tests/test_decide.py` | 7: every intent, greeting, unknown, crowd, whole words |
| `tests/test_api.py` | 7: health, auth, logging, complete, validation, stats, sightings |
| `escort_brain_bridge/test` | 1 end-to-end: real API in a thread + escort desk + bridge (escort → done, crowd → wait, wrong key → apology) |

**15 passed.**

---

## 📅 Day 50 · Week 7 Review + Flask vs FastAPI

**Date:** Dec 20, 2026
**Code:** [`Day 50 - Week 7 Review Flask vs FastAPI.py`](./Day%2050%20-%20Week%207%20Review%20Flask%20vs%20FastAPI.py)

### 1. Same Endpoint, Both Frameworks

| | Flask | FastAPI |
|---|:-:|:-:|
| Lines for `POST /interact` with checks | 18 | **7** (model + route) |

| Request | Flask | FastAPI |
|---|:-:|:-:|
| Good | 200 | 200 |
| Empty text | 422 | 422 |
| Bad destination `vault` | 422 | 422 |
| Not JSON | **400** | 422 |
| `people_count: "3"` (text, not a number) | **422** | **200**, turned into `3` |

> 💡 Surprise: FastAPI (Pydantic) **converts** `"3"` to `3` by default. Friendly, but if I want it strict: `Field(strict=True)` or `model_config = ConfigDict(strict=True)`. In Flask nothing happens unless I write it, so I decide every rule, and I can also forget one.

Speed through the test clients: Flask 0.19 ms, FastAPI 1.93 ms per request. That's **not** a fair benchmark (FastAPI's test client runs through an extra async layer), and next to a 1–2 s LLM call either number is nothing.

### 2. Write-up: When to Use Each

| Pick **Flask** when... | Pick **FastAPI** when... |
|---|---|
| The app is mostly **HTML pages** (templates, forms) | The app is a **JSON API** other programs call |
| It's tiny, a prototype, or an existing Flask codebase | Input must be **validated** (robots, clients, LLM tools) |
| You want to choose every piece yourself | You want **docs for free** (`/docs`) for teammates |
| You need a plugin from Flask's big ecosystem (Flask-Login, Flask-Admin) | You call slow things (DB, LLM, other APIs) and want **async** |

**For EscortBot: FastAPI.** The robot, the staff dashboard and later the LLM agent all talk to it in JSON, every input must be checked, and the brain will spend its time waiting for the LLM. Flask stays my pick for a quick page or a demo with forms.

### 3. Week 7 in One Table

| Day | Topic | Key lesson |
|:-:|---|---|
| 44 | HTTP + REST from scratch | HTTP is just text; nouns in URLs, verbs in methods |
| 45 | Flask | Routes, blueprints, templates, JSON errors |
| 46 | FastAPI | Type hints = validation + docs; dependency overrides for tests |
| 47 | Databases | JOIN / GROUP BY; never f-string SQL; one session per request |
| 48 | Auth, async, WebSockets | API key for machines, JWT for people; 401 vs 403 |
| 49 | 🛠️ Brain API v0 + ROS 2 bridge | Text → action → escort → visit closed; 15 tests |

### 4. Next Week

Week 8: **Transformers, embeddings, vector search**: the decision rules in `decide.py` start getting replaced by understanding what the visitor *means*, not just which word they used.

---

