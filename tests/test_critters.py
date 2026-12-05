"""Small animals (the owner, 2026-11-28): critters on land and plankton in water, moving food with no brain: they keep
together, flee creatures at a constant speed, come back at random up to their cap like grass, and a caught one lies as
meat."""
import random
import unittest
from dataclasses import replace

import numpy as np

from src import critters
from src.food import Food
from src.sphere import arc
from src.terrain import Terrain
from tests.helpers import NO_FOOD, add, at, make_world
from tests.test_water import SEA, SEA_R, sea_world


def few(world):
    return [f for f in world.foods if f.critter]


class TestCritters(unittest.TestCase):
    def test_they_stay_on_their_ground(self):
        w = sea_world(replace(NO_FOOD, max_critters=20.0, max_plankton=20.0))
        for _ in range(30):
            critters.replenish(w)
        for _ in range(200):
            critters.step(w)
        land = [f for f in few(w) if f.critter == "land"]
        water = [f for f in few(w) if f.critter == "water"]
        self.assertTrue(land and water)
        self.assertTrue(all(not w.terrain.in_pond(f.p) for f in land))
        self.assertTrue(all(w.terrain.in_pond(f.p) for f in water))

    def test_a_pack_keeps_together(self):
        w = make_world(replace(NO_FOOD, max_critters=0.0, max_plankton=0.0))
        rng = random.Random(1)
        for _ in range(12):
            w.foods.append(critters.critter(at(10 + rng.uniform(-1.5, 1.5), 10 + rng.uniform(-1.5, 1.5)), "land", w, rng))
        for _ in range(100):
            critters.step(w)
        pts = np.array([f.p for f in few(w)])
        middle = pts.mean(axis=0)
        middle /= np.linalg.norm(middle)
        self.assertLess(np.mean([float(arc(middle, p, w.radius)) for p in pts]), 3.0)

    def test_it_flees_a_creature(self):
        w = make_world(replace(NO_FOOD, max_critters=0.0, max_plankton=0.0))
        one = critters.critter(at(12.0, 10.0), "land", w, random.Random(2))
        w.foods.append(one)
        hunter = add(w, 10.0, 10.0)
        before = float(arc(hunter.p, one.p, w.radius))
        for _ in range(5):
            critters.step(w)
        self.assertGreater(float(arc(hunter.p, one.p, w.radius)), before + 0.5)  # the world's critter speed, away

    def test_their_speeds(self):  # the owner, 2026-12-05: "Reduce from 0.25 to 0.2 and from 0.15 to 0.1"
        from src.rules import starting_rules
        rules = starting_rules()
        self.assertEqual((rules["critter_speed"], rules["plankton_speed"]), (0.2, 0.1))  # slower than a size-1 cruise
        self.assertEqual(rules["critter_flee"], 3.0)  # the owner, 2026-12-05: they start running at "3"

    def test_it_runs_from_a_creature_within_the_rule(self):
        def after(gap, flee=None):
            """Where a critter 12 east goes in one step with a creature `gap` west of it (none: no creature)."""
            w = make_world(replace(NO_FOOD, max_critters=0.0, max_plankton=0.0), seed=5)
            if flee is not None:
                w.rules["critter_flee"] = flee
            one = critters.critter(at(12.0, 10.0), "land", w, random.Random(2))
            w.foods.append(one)
            if gap is not None:
                add(w, 12.0 - gap, 10.0)
            critters.step(w)
            return one.p.copy()

        alone = after(None)

        def apart(p):  # how far from where it went alone, along the ground
            return float(arc(p, alone, make_world().radius))

        self.assertLess(apart(after(3.5)), 1e-6)  # beyond 3: it goes on as if alone
        self.assertGreater(apart(after(2.5)), 0.01)  # within 3: it runs
        self.assertGreater(apart(after(5.0, flee=6.0)), 0.01)  # the world's rule is read

    def test_each_has_its_own_key(self):  # the page glides each by it
        w = make_world(replace(NO_FOOD, max_critters=5.0, max_plankton=0.0))
        for _ in range(5):
            critters.replenish(w)
        keys = [f.key for f in w.foods if f.critter]
        self.assertEqual(len(set(keys)), 5)
        self.assertTrue(all(k is not None for k in keys))

    def test_a_caught_one_lies_as_meat(self):
        w = make_world(replace(NO_FOOD, max_critters=0.0, max_plankton=0.0))
        one = critters.critter(at(10.3, 10.0), "land", w, random.Random(3))
        w.foods.append(one)
        hunter = add(w, 10.0, 10.0, energy=40.0)
        hunter.meat_gut = 1.0
        hunter.apply_action(("EAT", one), w)
        self.assertEqual(hunter.last_action, "EAT")
        self.assertIsNone(one.critter)  # caught: it no longer moves
        self.assertTrue(one.meat)
        self.assertEqual(one.full, w.rules["critter_energy"])
        p = one.p.copy()
        critters.step(w)
        np.testing.assert_allclose(one.p, p)

    def test_they_come_back_up_to_their_cap(self):
        w = sea_world(replace(NO_FOOD, max_critters=6.0, max_plankton=4.0))
        for _ in range(40):
            critters.replenish(w)
        self.assertEqual(sum(f.critter == "land" for f in few(w)), 6)
        self.assertEqual(sum(f.critter == "water" for f in few(w)), 4)
        self.assertEqual(len(w.creatures), 0)  # not creatures

    def test_three_quarters_come_on_the_lit_half(self):
        w = make_world(replace(NO_FOOD, max_critters=10 ** 6, max_plankton=0.0))
        w.rules["critters_per_step"] = 20.0
        for _ in range(60):
            critters.replenish(w)
        sun = w.sun()
        lit = np.mean([float(np.dot(f.p, sun)) > 0 for f in few(w)])
        self.assertAlmostEqual(float(lit), 0.75, delta=0.05)

    def test_many_at_once_agree_with_one_at_a_time(self):  # they are checked all at once, for speed
        from src.rules import starting_rules
        from src.sphere import random_point
        from src.terrain import make_terrain
        rules = {**starting_rules(), "planet_radius": 18.5}
        ground = make_terrain(rules, random.Random(4), 18.5)
        rng = random.Random(5)
        points = np.stack([random_point(rng) for _ in range(400)])
        for swims in (False, True):
            self.assertEqual(ground.blocked_all(points, critters.RADIUS, swims).tolist(),
                             [ground.blocked(p, critters.RADIUS, swims) for p in points])
        self.assertEqual(ground.in_pond_all(points).tolist(), [ground.in_pond(p) for p in points])

    def test_the_knobs(self):
        from src.dial import knob_named
        for name in ("max_critters", "max_plankton"):
            knob = knob_named(name)
            self.assertEqual((knob.easiest, knob.hardest), (300.0, 1.0))  # hard: a hundredth of the start (2026-11-29)

    def test_a_save_keeps_them(self):
        import tempfile
        from pathlib import Path
        from src.dial import Dial
        from src.saves import load_world, save_world
        w = make_world(replace(NO_FOOD, max_critters=5.0, max_plankton=0.0))
        for _ in range(5):
            critters.replenish(w)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, w, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(sorted(f.critter or "" for f in loaded.foods), sorted(f.critter or "" for f in w.foods))
        np.testing.assert_allclose([f.heading for f in loaded.foods if f.critter], [f.heading for f in w.foods if f.critter])
        self.assertEqual([f.key for f in loaded.foods], [f.key for f in w.foods])


if __name__ == "__main__":
    unittest.main()
