"""
Day 44 · How the web works: HTTP methods, status codes, headers, JSON, REST design

No Flask or FastAPI yet: only Python's standard library, so I can see what
those frameworks do for me later this week.

1. An HTTP request is just text: send one by hand over a socket
2. A tiny REST API for EscortBot visits (http.server)
3. A client that calls it with GET / POST / PUT / DELETE
4. Status codes and headers, and what each answer means

    python "Day 44 - How the Web Works HTTP and REST.py"
"""
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST, PORT = "127.0.0.1", 8044
BASE = f"http://{HOST}:{PORT}"

# ------------------------------------------------------------
# 2. A tiny REST API (in-memory "database")
# ------------------------------------------------------------
# Resource = visits. REST = nouns in the URL, verbs in the method:
#   GET    /visits        list all          200
#   POST   /visits        create one        201 + Location header
#   GET    /visits/1      read one          200 or 404
#   PUT    /visits/1      replace one       200 or 404
#   DELETE /visits/1      delete one        204 or 404
VISITS = {}
NEXT_ID = [1]
REQUIRED = {"visitor": str, "destination": str}


def validate(body):
    """Return an error message, or None if the body is a valid visit."""
    if not isinstance(body, dict):
        return "body must be a JSON object"
    for field, kind in REQUIRED.items():
        if field not in body:
            return f"missing field '{field}'"
        if not isinstance(body[field], kind) or not body[field].strip():
            return f"'{field}' must be a non-empty string"
    return None


class VisitAPI(BaseHTTPRequestHandler):
    server_version = "EscortBrain/0.1"

    # ---- helpers ----
    def send_json(self, status, data=None, headers=None):
        payload = b"" if data is None else json.dumps(data).encode()
        self.send_response(status)
        if data is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if self.headers.get("Content-Type") != "application/json":
            return None, "Content-Type must be application/json"
        try:
            return json.loads(self.rfile.read(length) or b"null"), None
        except json.JSONDecodeError:
            return None, "body is not valid JSON"

    def visit_id(self):
        """'/visits/3' -> 3, '/visits' -> None, anything else -> 'bad'."""
        parts = self.path.strip("/").split("/")
        if parts[0] != "visits" or len(parts) > 2:
            return "bad"
        if len(parts) == 1:
            return None
        return int(parts[1]) if parts[1].isdigit() else "bad"

    def log_message(self, fmt, *args):          # keep the demo output quiet
        pass

    # ---- methods ----
    def do_GET(self):
        vid = self.visit_id()
        if vid == "bad":
            return self.send_json(404, {"error": "not found"})
        if vid is None:
            return self.send_json(200, list(VISITS.values()))
        if vid not in VISITS:
            return self.send_json(404, {"error": f"visit {vid} not found"})
        self.send_json(200, VISITS[vid])

    def do_POST(self):
        if self.visit_id() is not None:
            return self.send_json(405, {"error": "POST only on /visits"}, {"Allow": "GET, PUT, DELETE"})
        body, err = self.read_json()
        err = err or validate(body)
        if err:
            return self.send_json(400 if "JSON" in err else 422, {"error": err})
        vid = NEXT_ID[0]
        NEXT_ID[0] += 1
        VISITS[vid] = {"id": vid, "visitor": body["visitor"], "destination": body["destination"],
                       "status": "waiting"}
        self.send_json(201, VISITS[vid], {"Location": f"/visits/{vid}"})

    def do_PUT(self):
        vid = self.visit_id()
        if vid in (None, "bad") or vid not in VISITS:
            return self.send_json(404, {"error": "not found"})
        body, err = self.read_json()
        err = err or validate(body)
        if err:
            return self.send_json(422, {"error": err})
        VISITS[vid] = {"id": vid, **{k: body[k] for k in REQUIRED}, "status": body.get("status", "waiting")}
        self.send_json(200, VISITS[vid])

    def do_DELETE(self):
        vid = self.visit_id()
        if vid in (None, "bad") or vid not in VISITS:
            return self.send_json(404, {"error": "not found"})
        del VISITS[vid]
        self.send_json(204)                     # 204 = done, nothing to send back


# ------------------------------------------------------------
# 3. A client
# ------------------------------------------------------------
def call(method, path, data=None, content_type="application/json"):
    body = None if data is None else (data if isinstance(data, bytes) else json.dumps(data).encode())
    req = urllib.request.Request(BASE + path, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req) as resp:
            status, headers, raw = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:         # 4xx / 5xx come back as exceptions in urllib
        status, headers, raw = e.code, e.headers, e.read()
    out = json.loads(raw) if raw else None
    extra = f"  Location: {headers['Location']}" if headers.get("Location") else ""
    print(f"{method:6s} {path:12s} -> {status}{extra}  {json.dumps(out) if out is not None else '(no body)'}")
    return status, out


def main():
    server = ThreadingHTTPServer((HOST, PORT), VisitAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # 1. An HTTP request is plain text
    print("=== 1. A raw HTTP request over a socket ===")
    with socket.create_connection((HOST, PORT)) as s:
        s.sendall(b"GET /visits HTTP/1.1\r\nHost: localhost\r\nAccept: application/json\r\nConnection: close\r\n\r\n")
        reply = s.recv(4096).decode()
    status_line, *header_lines = reply.split("\r\n\r\n")[0].split("\r\n")
    print("Sent:     GET /visits HTTP/1.1  (+ Host, Accept headers, then a blank line)")
    print("Got back:", status_line)
    for h in header_lines:
        print("         ", h)
    print("Body:     ", reply.split("\r\n\r\n", 1)[1])

    # 3. CRUD with the client
    print("\n=== 3. CRUD on /visits ===")
    call("POST", "/visits", {"visitor": "Ayesha", "destination": "atm"})
    call("POST", "/visits", {"visitor": "Bilal", "destination": "counter"})
    call("GET", "/visits")
    call("GET", "/visits/1")
    call("PUT", "/visits/1", {"visitor": "Ayesha", "destination": "atm", "status": "escorted"})
    call("DELETE", "/visits/2")
    call("GET", "/visits")

    # 4. Errors: the status code tells the client WHAT went wrong
    print("\n=== 4. When things go wrong ===")
    call("GET", "/visits/99")                                         # 404 not found
    call("POST", "/visits", {"visitor": "Sana"})                      # 422 missing field
    call("POST", "/visits", b"{oops", "application/json")             # 400 not JSON
    call("POST", "/visits/1", {"visitor": "x", "destination": "y"})   # 405 wrong method here
    call("DELETE", "/visits/2")                                       # 404 already gone

    server.shutdown()


if __name__ == "__main__":
    main()
