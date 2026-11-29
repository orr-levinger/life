"""Newcomers (the owner, 2026-11-29): a chance by species and creatures ("It should be based on 2 numbers"), each a new
body with a random living creature's mind ("if they start with random brain 99% they would just die")."""
import unittest

import numpy as np

from src.learner import Learner
from src.rules import ROOM_SLOTS, STUDY_GENES, starting_rules
from src.world import newcomer_chance
from tests.helpers import add, make_world, populate

BODY = ("size", "speed", "stamina", "reserve", "strike", "healing", "stealth", "armour", "gills", "lungs", "grass_gut",
        "meat_gut", "vision_width", "vision_reach", "hearing")


class TestTheChance(unittest.TestCase):
    def test_the_specs_table(self):
        r = starting_rules()  # 1 in 50, 10 species, room 600
        per_1000 = {(s, n): 1000 * newcomer_chance(s, n, r) for s, n in ((2, 100), (2, 300), (2, 550), (5, 300), (9, 300))}
        expected = {(2, 100): 13.333, (2, 300): 8.0, (2, 550): 1.333, (5, 300): 5.0, (9, 300): 1.0}
        for key, value in expected.items():
            self.assertAlmostEqual(per_1000[key], value, places=2, msg=key)
        self.assertEqual(newcomer_chance(10, 300, r), 0.0)
        self.assertEqual(newcomer_chance(12, 300, r), 0.0)
        self.assertEqual(newcomer_chance(2, 600, r), 0.0)

    def test_the_soup_of_few_species_arrives_by_it(self):
        w = make_world()
        w.rules.update({"soup_species": 10.0, "soup_species_every": 50.0, "room": 600.0})
        for k in range(300):
            add(w, k % 30, k // 30)
        w.species_book.alive = 2
        due = sum(w._species_newcomer_due() for _ in range(20000))
        self.assertAlmostEqual(due / 20000, 0.008, delta=0.002)  # 2 species, 300 of 600


class TestABorrowedMind(unittest.TestCase):
    def learner_world(self):
        learner = Learner(ROOM_SLOTS, 0)
        w = make_world(learner=learner, species="learner", seed=3)
        populate(w, 4)  # a new world's first creatures, at step 0: random brains
        return w, learner

    def test_the_first_creatures_get_random_brains(self):
        w, learner = self.learner_world()
        firsts = [learner.current(c.slot).w1 for c in w.creatures]
        self.assertFalse(any(np.array_equal(firsts[0], other) for other in firsts[1:]))

    def test_a_later_newcomer_borrows_a_living_ones_mind(self):
        w, learner = self.learner_world()
        w.step_count = 10
        living = list(w.creatures)
        c = w.add_newcomer()
        mine = learner.current(c.slot)
        model = next(m for m in living if np.array_equal(learner.current(m.slot).w1, mine.w1))
        for name in ("w1", "w2", "wc", "wv"):
            np.testing.assert_array_equal(getattr(mine, name), getattr(learner.current(model.slot), name))
        self.assertEqual(learner.brain_size(c.slot), learner.brain_size(model.slot))
        for gene in ("learning_speed", *STUDY_GENES):
            self.assertEqual(learner.gene(c.slot, gene), learner.gene(model.slot, gene), gene)
        r = w.rules
        for gene in BODY:
            name = {"vision_width": "vision_width"}.get(gene, gene)
            self.assertTrue(r[f"gene.{name}.new_low"] <= getattr(c, gene) <= r[f"gene.{name}.new_high"], gene)

    def test_an_instinct_newcomer_borrows_too(self):
        w = make_world(species="brain", seed=4)
        populate(w, 4)
        w.step_count = 10
        living = [c.brain for c in w.creatures]
        c = w.add_newcomer()
        self.assertTrue(any(np.array_equal(c.brain.w1, b.w1) for b in living))


if __name__ == "__main__":
    unittest.main()
