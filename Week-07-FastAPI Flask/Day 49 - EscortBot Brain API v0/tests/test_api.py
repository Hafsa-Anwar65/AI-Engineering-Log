def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_robot_routes_need_key(client):
    r = client.post("/v0/interact", json={"text": "atm"}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_interact_logs_visit_and_returns_action(client):
    r = client.post("/v0/interact", json={"text": "I need cash", "people_count": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "escort" and body["destination"] == "atm" and body["visit_id"] == 1
    visits = client.get("/v0/visits").json()
    assert len(visits) == 1 and visits[0]["status"] == "open" and visits[0]["text"] == "I need cash"


def test_complete_visit(client):
    vid = client.post("/v0/interact", json={"text": "deposit"}).json()["visit_id"]
    assert client.post(f"/v0/visits/{vid}/complete").json()["status"] == "done"
    assert client.get("/v0/visits?status=open").json() == []
    assert client.post("/v0/visits/999/complete").status_code == 404


def test_validation(client):
    assert client.post("/v0/interact", json={"text": ""}).status_code == 422
    assert client.post("/v0/interact", json={"text": "atm", "people_count": -1}).status_code == 422


def test_stats(client):
    for t in ["atm", "cash please", "deposit", "hello", "???"]:
        client.post("/v0/interact", json={"text": t})
    s = client.get("/v0/stats").json()
    assert s["visits"] == 5
    assert s["by_destination"] == {"atm": 2, "counter": 1}
    assert s["by_action"] == {"escort": 3, "answer": 1, "call_staff": 1}


def test_sightings(client):
    assert client.post("/v0/sightings", json={"people_count": 3, "location": "atm"}).status_code == 201
