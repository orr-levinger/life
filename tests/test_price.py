"""Make's table of what a creature costs and can do (the owner, 2026-11-29: "add a table that shows me how much a step
in the world will cost for each action"): its numbers are exactly what the world charges."""
import unittest

from src.price import price
from tests.helpers import NO_FOOD, NO_FOOD_ATTACKS, add, make_world
from tests.test_water import sea_world

GENES = {"size": 1.6, "vision_width": 120.0, "vision_reach": 8.0, "hearing": 3.0, "fear_of_death": 5.0,
         "love_of_babies": 5.0, "learns_from_others": 0.3, "mutations": 2, "mutation_size": 0.05, "grass_gut": 0.7,
         "meat_gut": 0.6, "calls": 2, "kin": 0.4, "gills": 0.5, "lungs": 0.7, "stealth": 0.4, "armour": 0.3,
         "speed": 0.4, "stamina": 0.6, "reserve": 0.3, "strike": 0.5, "eye_pixels": 12, "layers": 2, "neurons": [24, 24]}


def made(world, x, y):
    """A creature of GENES in `world` at (x, y), full."""
    c = add(world, x, y, size=GENES["size"])
    for gene, value in GENES.items():
        setattr(c, gene, sum(value) if gene == "neurons" else value)
    c.refresh_body()
    c.energy = c.max_energy * 0.9
    return c


class TestPrice(unittest.TestCase):
    def test_living_is_what_the_world_charges_on_land(self):
        w = make_world(NO_FOOD)
        c = made(w, 10, 10)
        table = price(GENES, w.rules)
        before = c.energy
        c.apply_action(("EAT", None), w)  # eats at nothing: the miss and a step of living
        self.assertAlmostEqual(before - c.energy, table["land"]["living"]["total"] + table["eat_miss"])
        parts = {k: v for k, v in table["land"]["living"].items() if k != "total"}
        self.assertAlmostEqual(sum(parts.values()), table["land"]["living"]["total"])  # the parts make the whole

    def test_living_is_what_the_world_charges_in_water(self):
        w = sea_world()
        c = made(w, -10, 0)  # west of the shore: the sea
        self.assertTrue(w.terrain.in_pond(c.p))
        table = price(GENES, w.rules)
        before = c.energy
        c.apply_action(("EAT", None), w)
        self.assertAlmostEqual(before - c.energy, table["water"]["living"]["total"] + table["eat_miss"])

    def test_moving_is_what_the_world_charges(self):
        for speed in ("cruise", "top"):
            w = make_world(NO_FOOD)
            c = made(w, 10, 10)
            table = price(GENES, w.rules)
            before = c.energy
            c.apply_action(("MOVE", (table["land"][f"{speed}_speed"], 0.0)), w)
            self.assertAlmostEqual(before - c.energy, table["land"]["living"]["total"] + table["land"][f"move_{speed}"], msg=speed)

    def test_an_attack_is_what_the_world_charges(self):
        w = make_world(NO_FOOD_ATTACKS)
        hunter, prey = made(w, 10, 10), add(w, 10.8, 10, energy=90.0)
        prey.armour, prey.health = 0.0, 1000.0
        table = price(GENES, w.rules)
        hunter.apply_action(("ATTACK", prey), w)  # its first: a strike
        self.assertAlmostEqual(1000.0 - prey.health, table["strike_hit"])
        self.assertAlmostEqual(table["attack_cost"], hunter.attack_cost(w))
        self.assertGreater(table["strike_hit"], table["hit"])  # a strike takes more than a plain hit

    def test_what_it_can_do(self):
        w = make_world(NO_FOOD)
        c = made(w, 10, 10)
        table = price(GENES, w.rules)
        self.assertAlmostEqual(table["tank"], c.max_energy)
        self.assertEqual(table["sprint_steps"], c.sprint_steps())
        self.assertAlmostEqual(table["land"]["standing_steps"], c.max_energy / table["land"]["living"]["total"])


if __name__ == "__main__":
    unittest.main()
