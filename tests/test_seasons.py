"""Day and night (the owner, 2026-11-28): the planet turns once every 10,000 steps; the half facing the sun grows three
quarters of the food, the other half one quarter, the same amount in all. They replace the year's seasons."""
import math
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from src.settings import START
from src.terrain import Terrain, Tree
from tests.helpers import make_world

ENDLESS = dict(max_food=10 ** 7, grass_per_patch=10 ** 7, max_fruit=10 ** 7)  # no cap: only the light decides


def angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


class TestDayAndNight(unittest.TestCase):
    def test_the_sun_turns(self):
        w = make_world()
        self.assertEqual((w.rules["day_steps"], w.rules["day_share"]), (10000.0, 0.75))
        start = w.sun()
        w.step_count = 2500
        self.assertAlmostEqual(angle(start, w.sun()), 90.0, places=6)  # a quarter of a turn
        w.step_count = 10000
        self.assertAlmostEqual(angle(start, w.sun()), 0.0, places=4)  # a whole turn

    def test_the_lit_half_grows_three_quarters(self):
        w = make_world(replace(START, food_per_step=20.0, fruit_rate=0.0, **ENDLESS))
        sun = w.sun()
        with mock.patch.object(type(w), "_fits", return_value=True):
            for _ in range(100):
                w.spawn_food()
        lit = np.mean([float(np.dot(f.p, sun)) > 0.0 for f in w.foods])
        self.assertEqual(len(w.foods), 2000)  # the same amount of food as without the light
        self.assertAlmostEqual(float(lit), 0.75, delta=0.03)

    def test_a_tree_in_the_dark_grows_a_third(self):
        w = make_world(replace(START, food_per_step=0.0, fruit_rate=0.2, **ENDLESS))
        sun = w.sun()
        w.terrain = Terrain([], [Tree(tuple(sun), 1.5), Tree(tuple(-sun), 1.5)], w.radius)
        with mock.patch.object(type(w), "_fits", return_value=True):
            for _ in range(2000):
                w.spawn_food()
        fruit = [f for f in w.foods if f.fruit]  # the trees' crowns bear treetop fruit too (2026-12-05): fruit alone here
        lit = sum(float(np.dot(f.p, sun)) > 0.0 for f in fruit)
        dark = len(fruit) - lit
        self.assertAlmostEqual(lit / 2000, 0.2 * 1.5, delta=0.04)  # × 2 × 0.75 in the light
        self.assertAlmostEqual(dark / 2000, 0.2 * 0.5, delta=0.03)  # × 2 × 0.25 in the dark: a third of the lit tree

    def test_an_exam_has_no_day_and_night(self):
        w = make_world(replace(START, food_per_step=20.0, fruit_rate=0.0, **ENDLESS), evolving=False)
        sun = w.sun()
        with mock.patch.object(type(w), "_fits", return_value=True):
            for _ in range(100):
                w.spawn_food()
        self.assertAlmostEqual(float(np.mean([float(np.dot(f.p, sun)) > 0.0 for f in w.foods])), 0.5, delta=0.04)

    def test_the_page_gets_the_sun(self):
        from src.evolve import world_now, world_view
        w = make_world()
        w.step_count = 2500
        self.assertAlmostEqual(world_now(w)["sun"], 90.0)  # where it stands, in degrees round the planet
        np.testing.assert_allclose(world_view(w)["sun"], w.sun(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
