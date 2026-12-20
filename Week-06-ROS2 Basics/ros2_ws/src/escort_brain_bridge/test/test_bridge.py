"""End-to-end: real Brain API (uvicorn in a thread) + escort_desk (Day 38) + bridge node.

Needs the Brain API code: set BRAIN_API_DIR to the "Day 49 - EscortBot Brain API v0" folder
(the test finds it automatically inside my AI-Engineering-Log repo).
"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Int32, String

HERE = Path(__file__).resolve()
API_DIR = Path(os.environ.get("BRAIN_API_DIR", HERE.parents[5] / "Week-07-FastAPI Flask" / "Day 49 - EscortBot Brain API v0"))
uvicorn = pytest.importorskip("uvicorn")
if not (API_DIR / "brain_api").exists():
    pytest.skip(f"Brain API not found at {API_DIR}", allow_module_level=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def api_url():
    db = Path(tempfile.mkdtemp()) / "brain.db"
    os.environ["BRAIN_DB_URL"] = f"sqlite:///{db}"
    os.environ["BRAIN_API_KEY"] = "bridge-test-key"
    sys.path.insert(0, str(API_DIR))
    from brain_api import main
    main.API_KEY = "bridge-test-key"
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


def test_text_becomes_escort_and_visit_is_completed(api_url):
    from escort_basics.escort_desk import EscortDesk
    from escort_brain_bridge.api_client import BrainClient
    from escort_brain_bridge.brain_bridge import BrainBridge

    rclpy.init(args=["--ros-args", "-p", f"api_url:={api_url}"])
    try:
        desk, bridge = EscortDesk(), BrainBridge()
        desk.set_parameters([Parameter("time_scale", value=50.0)])
        probe = rclpy.create_node("probe")
        said, actions = [], []
        probe.create_subscription(String, "brain/say", lambda m: said.append(m.data), 10)
        probe.create_subscription(String, "brain/action", lambda m: actions.append(json.loads(m.data)), 10)
        text_pub = probe.create_publisher(String, "visitor_text", 10)
        people_pub = probe.create_publisher(Int32, "people_count", 10)
        ex = MultiThreadedExecutor()
        for n in (desk, bridge, probe):
            ex.add_node(n)

        def spin_until(cond, timeout=20):
            end = time.time() + timeout
            while not cond() and time.time() < end:
                ex.spin_once(timeout_sec=0.05)
            return cond()

        assert spin_until(lambda: text_pub.get_subscription_count() > 0)
        people_pub.publish(Int32(data=1))
        spin_until(lambda: bridge.people == 1, 5)
        text_pub.publish(String(data="I need to withdraw cash"))
        assert spin_until(lambda: actions and not bridge.busy)
        assert actions[0]["action"] == "escort" and actions[0]["destination"] == "atm"
        assert said[0] == "The ATM is this way, please follow me."

        # the API's database now says the visit is done
        import urllib.request
        with urllib.request.urlopen(api_url + "/v0/visits") as r:
            visits = json.loads(r.read())
        assert visits[0]["status"] == "done" and visits[0]["people_count"] == 1

        # crowded -> wait, no escort
        people_pub.publish(Int32(data=7))
        spin_until(lambda: bridge.people == 7, 5)
        text_pub.publish(String(data="deposit please"))
        assert spin_until(lambda: len(actions) == 2 and not bridge.busy)
        assert actions[1]["action"] == "wait"

        # wrong key -> the robot apologises instead of crashing
        bridge.api = BrainClient(api_url, "wrong-key")
        text_pub.publish(String(data="atm"))
        assert spin_until(lambda: said[-1].startswith("Sorry, I can't reach"))
    finally:
        rclpy.shutdown()
