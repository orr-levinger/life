"""Bigger mutations while species are few (the owner, 2026-11-29: "we should allow huge mutations when diversity is low";
"Yes the table u shows")."""
import unittest

from src.rules import starting_rules
from tests.helpers import make_world, populate


def stealth_changes(species, n=60):
    """How far each of `n` babies' stealth moved from its parent's (every gene changes, mutation size 0.05)."""
    w = make_world(seed=7)
    w.rules.update(soup_species=10.0, mutation_boost=4.0)
    populate(w, 1)
    parent = w.creatures[0]
    parent.mutations, parent.mutation_size, parent.stealth = 99, 0.05, 0.5
    w.species_book.alive = species
    moved = []
    for _ in range(n):
        parent.energy = parent.max_energy
        w._birth(parent)
        moved.append(abs(w.creatures[-1].stealth - parent.stealth))
    return moved


class TestTheBoost(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(starting_rules()["mutation_boost"], 4.0)

    def test_the_multiplier(self):
        w = make_world()
        w.rules.update(soup_species=10.0, mutation_boost=4.0)
        found = []
        for species in (1, 2, 5, 10, 12):
            w.species_book.alive = species
            found.append(round(w.mutation_boost_now(), 6))
        self.assertEqual(found, [4.6, 4.2, 3.0, 1.0, 1.0])

    def test_few_species_mutate_more(self):
        moved = stealth_changes(1)
        self.assertGreater(max(moved), 0.05)  # beyond today's most
        self.assertLessEqual(max(moved), 0.23 + 1e-9)  # within 4.6 × 0.05 of its range (stealth's is 1)

    def test_ten_species_mutate_as_today(self):
        self.assertLessEqual(max(stealth_changes(10)), 0.05 + 1e-9)


if __name__ == "__main__":
    unittest.main()
