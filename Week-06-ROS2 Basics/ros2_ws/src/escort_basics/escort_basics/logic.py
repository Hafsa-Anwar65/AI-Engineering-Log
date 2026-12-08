"""Plain-Python logic used by the nodes. No ROS imports, so it is easy to unit test."""
import math
import random
from collections import deque


class MovingAverage:
    """Average of the last `window` values (smooths a jumpy detector count)."""

    def __init__(self, window: int = 5):
        self.values = deque(maxlen=window)

    def add(self, value: float) -> float:
        self.values.append(value)
        return sum(self.values) / len(self.values)


def simulate_people(rng: random.Random, current: int, max_people: int = 12) -> int:
    """Fake detector output: the crowd drifts up and down by at most 1-2 people."""
    step = rng.choice([-2, -1, 0, 0, 1, 1, 2])
    return max(0, min(max_people, current + step))


def walk_time(distance_m: float, speed_mps: float) -> float:
    if speed_mps <= 0:
        raise ValueError("speed must be positive")
    return distance_m / speed_mps


def distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def build_destinations(names, xs, ys) -> dict:
    """ROS parameters can't be dicts, so the YAML has 3 parallel lists -> one dict."""
    if not (len(names) == len(xs) == len(ys)):
        raise ValueError("destination_names, destination_x and destination_y must be the same length")
    return {n.lower(): (float(x), float(y)) for n, x, y in zip(names, xs, ys)}
