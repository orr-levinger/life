"""Auto's help by type acts on the world (the owner, 2026-12-05: "if there are no more C creatures, we should help C
creatures"): a food kind's help × how many there can be and × a new one's energy; a cost's help divides it."""
import random
import unittest
from dataclasses import replace

from src import critters
from tests.helpers import NO_FOOD, add, make_world


def counted(world, kind):
    return sum(f.kind == kind for f in world.foods)


class TestHelpsAct(unittest.TestCase):
    def test_a_critters_energy_and_cap_grow_with_its_help(self):
        w = make_world(replace(NO_FOOD, max_critters=3.0, max_plankton=0.0))
        w.helps["critters"] = 2.0
        made = critters.critter(add(w, 10, 10).p, "land", w, random.Random(1))
        self.assertEqual(made.energy, 2.0 * w.rules["critter_energy"])
        for _ in range(40):
            critters.replenish(w)
        self.assertEqual(counted(w, "crickets"), 6)  # twice the cap of 3

    def test_plankton_go_by_their_own_help(self):
        w = make_world()
        w.helps["plankton"] = 3.0
        self.assertEqual(critters.critter(add(w, 10, 10).p, "water", w, random.Random(1)).energy,
                         3.0 * w.rules["critter_energy"])
        self.assertEqual(critters.critter(add(w, 12, 10).p, "land", w, random.Random(1)).energy,
                         w.rules["critter_energy"])

    def test_the_cost_helps(self):
        w = make_world()
        c = add(w, 10, 10)
        c.armour = 1.0
        before = c.living_parts(w)["armour"]
        w.helps["armour"] = 2.0
        self.assertAlmostEqual(c.living_parts(w)["armour"], before / 2.0, places=6)
        for lever, name in (("stealth", "stealth_cost"), ("sprint", "sprint_power")):
            plain = w.cost(name)
            w.helps[lever] = 4.0
            self.assertAlmostEqual(w.cost(name), plain / 4.0)

    def test_plants_grow_more_and_richer_with_their_help(self):
        w = make_world()
        self.assertEqual(w.grass_cap(), w.settings.grass_per_patch)
        w.helps["grass"] = 2.0
        self.assertEqual(w.grass_cap(), 2.0 * w.settings.grass_per_patch)
        for lever in ("fruit", "algae", "grass"):
            self.assertEqual(w.food_energy(lever, 10.0), 10.0 * w.helps[lever])
        w.helps["fruit"] = 2.0
        self.assertEqual(w.cap_of("fruit"), int(2.0 * w.settings.max_fruit))
        self.assertEqual(w.cap_of("algae"), int(w.settings.max_fruit))  # algae by its own help

    def test_no_help_changes_nothing(self):
        w = make_world()
        self.assertEqual(w.cost("armour_cost"), w.rules["armour_cost"])
        self.assertEqual(w.food_energy("fruit", 7.5), 7.5)


if __name__ == "__main__":
    unittest.main()
