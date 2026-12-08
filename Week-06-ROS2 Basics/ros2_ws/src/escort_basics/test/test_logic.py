import random

import pytest

from escort_basics.logic import MovingAverage, build_destinations, distance, simulate_people, walk_time


def test_moving_average_uses_last_values_only():
    avg = MovingAverage(window=3)
    assert [avg.add(v) for v in (3, 6, 9, 12)] == [3, 4.5, 6, 9]


def test_simulated_people_stays_in_range_and_moves_slowly():
    rng, count = random.Random(0), 3
    for _ in range(500):
        new = simulate_people(rng, count, max_people=12)
        assert 0 <= new <= 12 and abs(new - count) <= 2
        count = new


def test_walk_time_and_distance():
    assert distance(0, 0, 3, 4) == 5
    assert walk_time(4.0, 0.8) == 5.0
    with pytest.raises(ValueError):
        walk_time(4.0, 0)


def test_destinations_from_parallel_lists():
    d = build_destinations(["ATM", "Exit"], [8, 0], [-1, -5])
    assert d == {"atm": (8.0, -1.0), "exit": (0.0, -5.0)}
    with pytest.raises(ValueError):
        build_destinations(["atm"], [1, 2], [3])
