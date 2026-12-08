"""Day 38 · Service server + action server + parameters.

  /find_destination  (service)  "where is the ATM?" -> x, y        quick question, quick answer
  /escort            (action)   "walk me to the ATM" -> feedback... -> result   long task, can be cancelled

Parameters (set in config/escort_params.yaml, changeable at runtime):
  branch_name, max_speed, destination_names / destination_x / destination_y
"""
import time

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from escort_basics.logic import build_destinations, distance, walk_time
from escort_interfaces.action import Escort
from escort_interfaces.srv import FindDestination

SAFE_MAX_SPEED = 1.2        # m/s, about a slow walking pace next to a customer


class EscortDesk(Node):
    def __init__(self):
        super().__init__("escort_desk")
        self.declare_parameter("branch_name", "Demo Branch")
        self.declare_parameter("max_speed", 0.8)
        self.declare_parameter("time_scale", 1.0)          # >1 = simulate the walk faster
        self.declare_parameter("destination_names", ["counter", "atm", "exit"])
        self.declare_parameter("destination_x", [4.0, 8.0, 0.0])
        self.declare_parameter("destination_y", [2.0, -1.0, -5.0])
        self.add_on_set_parameters_callback(self.check_params)

        self.position = (0.0, 0.0)
        group = ReentrantCallbackGroup()                   # lets the service answer while an action runs
        self.srv = self.create_service(FindDestination, "find_destination", self.find, callback_group=group)
        self.action = ActionServer(self, Escort, "escort", execute_callback=self.execute,
                                   goal_callback=self.on_goal, cancel_callback=self.on_cancel,
                                   callback_group=group)
        self.get_logger().info(f"Escort desk ready at {self.get_parameter('branch_name').value}")

    # ---------- parameters ----------
    def destinations(self) -> dict:
        p = lambda n: self.get_parameter(n).value
        return build_destinations(p("destination_names"), p("destination_x"), p("destination_y"))

    def check_params(self, params):
        """Reject unsafe values instead of letting someone set max_speed to 5 m/s."""
        for prm in params:
            if prm.name == "max_speed" and not 0 < prm.value <= SAFE_MAX_SPEED:
                return SetParametersResult(successful=False,
                                           reason=f"max_speed must be in (0, {SAFE_MAX_SPEED}]")
        return SetParametersResult(successful=True)

    # ---------- service ----------
    def find(self, request, response):
        place = self.destinations().get(request.name.lower().strip())
        response.found = place is not None
        if place:
            response.x, response.y = place
            response.message = f"{request.name} is at ({place[0]:.1f}, {place[1]:.1f})"
        else:
            response.message = f"Unknown place '{request.name}'. Try: {', '.join(self.destinations())}"
        self.get_logger().info(f"find_destination('{request.name}') -> {response.message}")
        return response

    # ---------- action ----------
    def on_goal(self, goal):
        if goal.destination.lower() not in self.destinations():
            self.get_logger().warn(f"Rejected goal: unknown destination '{goal.destination}'")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_cancel(self, _goal_handle):
        self.get_logger().info("Customer cancelled the escort")
        return CancelResponse.ACCEPT

    def execute(self, goal_handle):
        dest = goal_handle.request.destination.lower()
        tx, ty = self.destinations()[dest]
        total = distance(*self.position, tx, ty)
        speed = self.get_parameter("max_speed").value
        scale = self.get_parameter("time_scale").value
        step = 0.5                                          # seconds of simulated walking per update
        walked, t0 = 0.0, time.time()
        self.get_logger().info(f"Escorting to {dest}: {total:.1f} m at {speed} m/s "
                               f"(~{walk_time(total, speed):.0f}s)")
        result = Escort.Result()
        while walked < total:
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                frac = walked / total
                self.position = (self.position[0] + (tx - self.position[0]) * frac,
                                 self.position[1] + (ty - self.position[1]) * frac)
                result.success, result.message = False, f"Cancelled after {walked:.1f} m"
                return result
            walked = min(total, walked + speed * step)
            fb = Escort.Feedback()
            fb.distance_remaining = total - walked
            fb.progress = walked / total if total else 1.0
            goal_handle.publish_feedback(fb)
            time.sleep(step / scale)
        self.position = (tx, ty)
        goal_handle.succeed()
        result.success = True
        result.total_seconds = walk_time(total, speed) if total else 0.0
        result.message = f"Arrived at {dest} ({time.time() - t0:.1f}s real time)"
        self.get_logger().info(result.message)
        return result


def main(args=None):
    rclpy.init(args=args)
    node = EscortDesk()
    executor = MultiThreadedExecutor()                       # several callbacks at once
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
