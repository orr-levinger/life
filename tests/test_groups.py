"""The types of creatures, one rule (the owner, 2026-12-05: a predator is "Meat gut 70, herbivore [gut] 30", by the genes;
the Species page and Auto use the same)."""
import unittest

from src.groups import TYPES, groups, shares
from tests.helpers import add, make_world

RANGE = (1.0, 8.0)


class TestGroups(unittest.TestCase):
    def test_diet_by_the_genes(self):
        diet = lambda meat, grass: groups({"meat_gut": meat, "grass_gut": grass}, RANGE)["diet"]
        self.assertEqual(diet(0.7, 0.3), "carnivore")
        self.assertEqual(diet(0.69, 0.3), "omnivore")
        self.assertEqual(diet(0.7, 0.31), "omnivore")
        self.assertEqual(diet(1.0, 0.4), "omnivore")  # a carnivore by the old shares (71 % meat), not by the genes
        self.assertEqual(diet(0.3, 0.7), "herbivore")
        self.assertEqual(diet(0.0, 0.0), "omnivore")

    def test_home_by_the_genes(self):
        home = lambda gills, lungs: groups({"gills": gills, "lungs": lungs}, RANGE)["home"]
        self.assertEqual(home(0.7, 0.3), "sea animal")
        self.assertEqual(home(0.3, 0.7), "land animal")
        self.assertEqual(home(0.69, 0.3), "amphibious")
        self.assertEqual(home(0.7, 0.31), "amphibious")

    def test_size_by_thirds_of_the_worlds_range(self):
        self.assertEqual([groups({"size": s}, RANGE)["size"] for s in (1.0, 3.4, 5.7)], ["small", "medium", "large"])

    def test_defences_and_parenting(self):
        got = groups({"armour": 0.6, "stealth": 0.59, "speed": 0.8, "love": 20}, RANGE)
        self.assertEqual(got["defences"], ["armoured", "fast runner"])
        self.assertEqual(got["parenting"], "cares for young")
        got = groups({"armour": 0.59, "love": 19}, RANGE)
        self.assertEqual((got["defences"], got["parenting"]), (["no defence"], "leaves young"))

    def test_shares_of_the_living(self):
        world = make_world()
        for k in range(4):
            c = add(world, 10.0 + k, 10.0)
            c.grass_gut, c.meat_gut = (0.0, 1.0) if k == 0 else (1.0, 0.0)
        got = shares(world.creatures, RANGE)
        self.assertEqual((got["carnivore"], got["herbivore"], got["omnivore"]), (0.25, 0.75, 0.0))
        self.assertEqual(set(got), set(TYPES))  # every type Auto counts, even at 0
        self.assertEqual(shares([], RANGE)["carnivore"], 0.0)


if __name__ == "__main__":
    unittest.main()
