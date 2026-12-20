"""
Day 45 · Flask basics: routes, request/response, templates, blueprints, a tiny API

Yesterday's visits API took ~100 lines of hand-written HTTP. Here is the same
thing in Flask, plus an HTML page.

    python "Day 45 - Flask Basics.py"          # runs the demo with Flask's test client
    python "Day 45 - Flask Basics.py" serve    # real server on http://127.0.0.1:5000
"""
import sys

from flask import Blueprint, Flask, abort, jsonify, render_template_string, request, url_for

# ------------------------------------------------------------
# A blueprint = a group of routes I can plug into any app
# ------------------------------------------------------------
visits_bp = Blueprint("visits", __name__, url_prefix="/api/visits")
VISITS = {}
NEXT_ID = [1]


@visits_bp.get("")                                   # GET /api/visits?status=waiting
def list_visits():
    status = request.args.get("status")              # query string: ?status=...
    items = [v for v in VISITS.values() if status is None or v["status"] == status]
    return jsonify(items)                            # dict/list -> JSON response, status 200


@visits_bp.post("")
def create_visit():
    body = request.get_json(silent=True)             # None if the body isn't JSON
    if not isinstance(body, dict):
        abort(400, "body must be a JSON object")
    missing = [f for f in ("visitor", "destination") if not body.get(f)]
    if missing:
        abort(422, f"missing: {', '.join(missing)}")
    vid = NEXT_ID[0]
    NEXT_ID[0] += 1
    VISITS[vid] = {"id": vid, "visitor": body["visitor"], "destination": body["destination"],
                   "status": "waiting"}
    # (body, status, headers): url_for builds the URL from the function name
    return VISITS[vid], 201, {"Location": url_for("visits.get_visit", vid=vid)}


@visits_bp.get("/<int:vid>")                         # <int:vid> = path parameter, converted to int
def get_visit(vid):
    if vid not in VISITS:
        abort(404, f"visit {vid} not found")
    return VISITS[vid]                               # returning a dict also gives JSON


@visits_bp.patch("/<int:vid>")
def update_status(vid):
    if vid not in VISITS:
        abort(404, f"visit {vid} not found")
    status = (request.get_json(silent=True) or {}).get("status")
    if status not in {"waiting", "escorting", "done"}:
        abort(422, "status must be waiting, escorting or done")
    VISITS[vid]["status"] = status
    return VISITS[vid]


@visits_bp.delete("/<int:vid>")
def delete_visit(vid):
    if VISITS.pop(vid, None) is None:
        abort(404, f"visit {vid} not found")
    return "", 204


# ------------------------------------------------------------
# A template: HTML with {{ variables }} and {% loops %} (Jinja2)
# ------------------------------------------------------------
PAGE = """<!doctype html>
<title>EscortBot visits</title>
<h1>{{ branch }} · {{ visits|length }} visit{{ '' if visits|length == 1 else 's' }}</h1>
<ul>
{% for v in visits %}  <li>{{ v.visitor }} → {{ v.destination }} ({{ v.status }})</li>
{% else %}  <li>No visitors yet</li>
{% endfor %}</ul>"""


def create_app():
    """App factory: build a fresh app (handy for tests)."""
    app = Flask(__name__)
    app.register_blueprint(visits_bp)

    @app.get("/")
    def home():
        return render_template_string(PAGE, branch="Demo Branch", visits=list(VISITS.values()))

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(405)
    @app.errorhandler(422)
    def json_error(err):                              # errors as JSON, not Flask's HTML page
        return {"error": err.description}, err.code

    return app


def demo():
    app = create_app()
    client = app.test_client()                        # fake browser: no server, no network

    def show(method, path, **kw):
        r = getattr(client, method)(path, **kw)
        loc = f"  Location: {r.headers['Location']}" if "Location" in r.headers else ""
        body = r.get_data(as_text=True).strip().replace("\n", " ")
        print(f"{method.upper():6s} {path:22s} -> {r.status_code}{loc}  {body[:110]}")

    print("=== Routes, JSON in and out ===")
    show("post", "/api/visits", json={"visitor": "Ayesha", "destination": "atm"})
    show("post", "/api/visits", json={"visitor": "Bilal", "destination": "counter"})
    show("patch", "/api/visits/1", json={"status": "escorting"})
    show("get", "/api/visits")
    show("get", "/api/visits?status=waiting")
    show("delete", "/api/visits/2")

    print("\n=== Errors come back as JSON ===")
    show("get", "/api/visits/99")
    show("post", "/api/visits", json={"visitor": "Sana"})
    show("post", "/api/visits", data="not json")
    show("patch", "/api/visits/1", json={"status": "flying"})
    show("put", "/api/visits/1", json={})

    print("\n=== A template ===")
    print(client.get("/").get_data(as_text=True))

    print("\n=== Every route Flask knows ===")
    for rule in sorted(app.url_map.iter_rules(), key=lambda r: r.rule):
        methods = ",".join(sorted(rule.methods - {"HEAD", "OPTIONS"}))
        print(f"  {rule.rule:24s} {methods:12s} -> {rule.endpoint}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        create_app().run(debug=True)
    else:
        demo()
