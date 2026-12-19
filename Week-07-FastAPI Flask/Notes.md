# 📝 Week 7 · FastAPI & Flask from the Basics

> My notes, in my own words. One section per day.

**Days this week:**
[Day 44](#-day-44--how-the-web-works-http-rest-json) ·
Day 45 · Day 46 · Day 47 · Day 48 · Day 49 · Day 50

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
