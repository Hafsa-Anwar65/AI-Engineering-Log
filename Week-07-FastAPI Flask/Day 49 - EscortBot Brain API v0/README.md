# 🧠 EscortBot Brain API v0 · Week 7 Project

The first "brain" for my EscortBot: the robot sends what a visitor said and how many people it can see, the API logs the visit in **SQLite** and answers with an **action**. A **ROS 2 bridge node** connects it to the robot. Part of my [AI Engineering Log](../../README.md).

```text
 visitor: "I need to withdraw cash"
        │
 [brain_bridge] (ROS 2) ── POST /v0/interact {text, people_count} ──> [Brain API] ──> SQLite
        │  <── {"action": "escort", "destination": "atm", "say": "The ATM is this way..."}
        ├─> /brain/say
        └─> /escort action (Day 38) ── done ──> POST /v0/visits/2/complete
```

## 🎬 Live run (API + ROS 2 bridge + escort desk)

```text
[brain_bridge]: 'Assalam o alaikum' (2 people) -> answer
[brain_bridge]: 'I need to withdraw cash' (2 people) -> escort atm
[brain_bridge]: Visit 2 done ✅
[brain_bridge]: 'deposit a cheque' (5 people) -> wait counter

GET /v0/stats -> {"visits":3,"by_destination":{"atm":1,"counter":1},"by_action":{"answer":1,"escort":1,"wait":1}}
```

## 🧩 Endpoints

| Method | Path | Who | What |
|---|---|---|---|
| GET | `/health` | anyone | Is it up? |
| POST | `/v0/interact` | robot (X-API-Key) | Text + people count → action, logs a visit |
| POST | `/v0/visits/{id}/complete` | robot | Escort finished (or failed) |
| POST | `/v0/sightings` | robot | Log a crowd count |
| GET | `/v0/visits?status=open` | staff | Visit log |
| GET | `/v0/stats` | staff | Visits by destination and action |

Interactive docs: `http://127.0.0.1:8000/docs`

## 🤖 The decision (v0 = rules)

| Visitor says... | Action |
|---|---|
| cash, ATM, withdraw | escort → **atm** |
| deposit, cheque, account, bill | escort → **counter** |
| manager, complaint | escort → **manager** |
| exit, leave, bye | escort → **exit** |
| hello, salam | answer (greeting) |
| anything else | call_staff |
| any of the above with **4+ people** in view | **wait** |

Whole words only (`cashier` is not `cash`). In Weeks 9–11 an LLM replaces these rules, with these same tests as a baseline.

## ▶️ Run it

```bash
pip install -r requirements.txt
cp .env.example .env                       # set your own BRAIN_API_KEY
uvicorn brain_api.main:app --reload
python -m pytest -v tests                  # 14 tests

# with ROS 2 (bridge lives in ../../Week-06-ROS2 Basics/ros2_ws/src/escort_brain_bridge)
ros2 run escort_basics escort_desk
ros2 run escort_brain_bridge brain_bridge
ros2 topic pub --once /visitor_text std_msgs/msg/String "{data: 'I need the ATM'}"
```

## 📁 Files

| File | What it is |
|---|---|
| `brain_api/main.py` | FastAPI app: routes, API-key auth, schemas |
| `brain_api/decide.py` | The rule-based decision |
| `brain_api/db.py` | SQLModel tables (Visit, Sighting) + engine |
| `tests/` | 14 tests, each with its own in-memory database |
| `escort_brain_bridge` (Week 6 workspace) | ROS 2 node + 1 end-to-end test (real API + escort action) |

`data/` (the SQLite file) and `.env` are git-ignored.
