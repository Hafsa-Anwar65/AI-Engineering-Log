"""Integration test: start the real nodes in one process and talk to them."""
import time

import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, Int32

from escort_basics.crowd_monitor import CrowdMonitor
from escort_basics.escort_desk import EscortDesk
from escort_interfaces.action import Escort
from escort_interfaces.srv import FindDestination


@pytest.fixture
def ros():
    rclpy.init()
    executor = MultiThreadedExecutor()
    yield executor
    executor.shutdown()
    rclpy.shutdown()


def spin_until(executor, done, timeout=10.0):
    end = time.time() + timeout
    while not done() and time.time() < end:
        executor.spin_once(timeout_sec=0.05)
    return done()


def test_topic_chain_raises_crowd_alert(ros):
    monitor = CrowdMonitor()
    helper = rclpy.create_node("test_helper")
    alerts = []
    helper.create_subscription(Bool, "crowd_alert", lambda m: alerts.append(m.data), 10)
    pub = helper.create_publisher(Int32, "people_count", 10)
    for n in (monitor, helper):
        ros.add_node(n)
    assert spin_until(ros, lambda: pub.get_subscription_count() > 0)

    for count in [1, 2, 9, 10, 11, 12, 12]:                   # the branch fills up
        pub.publish(Int32(data=count))
        spin_until(ros, lambda: False, timeout=0.1)
    assert spin_until(ros, lambda: len(alerts) >= 7)
    assert alerts[0] is False and alerts[-1] is True


def test_service_action_and_parameter_guard(ros):
    desk = EscortDesk()
    desk.set_parameters([Parameter("time_scale", value=50.0)])
    client = rclpy.create_node("test_client")
    for n in (desk, client):
        ros.add_node(n)

    # service
    cli = client.create_client(FindDestination, "find_destination")
    assert cli.wait_for_service(timeout_sec=5.0)
    fut = cli.call_async(FindDestination.Request(name="ATM"))
    assert spin_until(ros, fut.done)
    assert fut.result().found and (fut.result().x, fut.result().y) == (8.0, -1.0)
    fut = cli.call_async(FindDestination.Request(name="rooftop"))
    assert spin_until(ros, fut.done) and not fut.result().found

    # parameter guard: unsafe speed is refused
    assert not desk.set_parameters([Parameter("max_speed", value=5.0)])[0].successful
    assert desk.get_parameter("max_speed").value == 0.8

    # action with feedback
    ac = ActionClient(client, Escort, "escort")
    assert ac.wait_for_server(timeout_sec=5.0)
    feedback = []
    send = ac.send_goal_async(Escort.Goal(destination="counter"),
                              feedback_callback=lambda m: feedback.append(m.feedback.progress))
    assert spin_until(ros, send.done) and send.result().accepted
    res = send.result().get_result_async()
    assert spin_until(ros, res.done)
    result = res.result().result
    assert result.success and abs(result.total_seconds - (20 ** 0.5) / 0.8) < 1e-6
    assert feedback and feedback[-1] == pytest.approx(1.0)

    # unknown destination is rejected
    send = ac.send_goal_async(Escort.Goal(destination="vault"))
    assert spin_until(ros, send.done) and not send.result().accepted
