"""Health and honest corpses (the owner, 2026-11-29): a hit takes health, never energy, and gives the hitter nothing; a
creature dies at no health or no energy; its corpse holds the energy it had; wounds heal slowly after a rest, paid in
energy, by the Healing gene; meat is eaten twice as fast, never worth more than it held."""
import random
import unittest

import numpy as np

from src import body
from src.food import Food
from tests.helpers import NO_FOOD, NO_FOOD_ATTACKS, SMALL_WORLD, add, make_world
from tests.test_guts import quiet


def hunt(world, hunter, prey):
    """Hits until the prey dies (at most 100): how many it took."""
    for hits in range(1, 101):
        hunter.apply_action(("ATTACK", prey), world)
        if prey not in world.creatures:
            return hits
    return None


class TestHits(unittest.TestCase):
    def test_a_hit_takes_health_only(self):
        w = quiet(make_world(NO_FOOD_ATTACKS))
        hunter, prey = add(w, 10, 10, energy=40.0), add(w, 11, 10, energy=50.0)
        hunter.meat_gut = 0.5
        self.assertAlmostEqual(prey.health, w.rules["health"] * body.weight(1.0))  # 50 × weight
        hunter.apply_action(("ATTACK", prey), w)
        self.assertAlmostEqual(prey.energy, 50.0)  # its energy untouched
        self.assertAlmostEqual(prey.health, 50.0 - w.rules["attack_damage"] * 1.0 * (1 + 0.5 * w.rules["diet_bite"]))
        self.assertAlmostEqual(hunter.energy, 40.0)  # the hitter gets nothing

    def test_no_health_kills_and_its_corpse_holds_what_it_had(self):
        w = quiet(make_world(NO_FOOD_ATTACKS))
        hunter, prey = add(w, 10, 10, energy=40.0), add(w, 11, 10, size=1.5, energy=60.0)
        prey.health = 1.0
        where = prey.p.copy()
        hunter.apply_action(("ATTACK", prey), w)
        self.assertNotIn(prey, w.creatures)
        self.assertEqual(w.deaths["attack"], 1)
        corpse = next(f for f in w.foods if f.meat)
        self.assertAlmostEqual(corpse.energy, 60.0)  # all the energy it had, no more
        self.assertAlmostEqual(corpse.radius, prey.radius)  # drawn and reached at its body's size
        np.testing.assert_allclose(corpse.p, where)

    def test_hunger_leaves_no_corpse(self):
        w = make_world(NO_FOOD)
        c = add(w, 10, 10, energy=0.0001)
        w.step()
        self.assertNotIn(c, w.creatures)
        self.assertFalse(any(f.meat for f in w.foods))  # nothing was left in it

    def test_the_fight_table(self):  # the spec's numbers (health 50 × weight)
        for size, hits in ((1.0, 3), (4.0, 9)):
            w = quiet(make_world(NO_FOOD_ATTACKS))
            hunter = add(w, 10, 10, size=size, energy=50.0)
            prey = add(w, 10 + 2 * size * w.rules["body_radius"], 10, size=size, energy=50.0)
            hunter.meat_gut, prey.meat_gut, prey.armour = 1.0, 0.0, 0.0
            self.assertEqual(hunt(w, hunter, prey), hits, size)


class TestHealing(unittest.TestCase):
    def test_wounds_heal_after_a_rest_paid_in_energy(self):
        w = make_world(NO_FOOD)
        c = add(w, 10, 10, energy=90.0)
        c.healing, c.health, c.since_hit = 1.0, 20.0, 0
        for _ in range(round(w.rules["heal_wait"]) - 1):  # resting, not yet healing
            c.apply_action(("EAT", None), w)
        self.assertAlmostEqual(c.health, 20.0)
        before, living = c.energy, c.living_parts(w)["total"] + w.cost("eat_miss")
        share = before / c.max_energy
        c.apply_action(("EAT", None), w)
        healed = w.rules["heal_rate"] * 1.0 * share * body.weight(1.0) ** -0.25 * c.max_health
        self.assertAlmostEqual(c.health, 20.0 + healed)
        self.assertAlmostEqual(before - c.energy, living + healed * w.rules["heal_cost"])

    def test_no_healing_gene_no_healing(self):
        w = make_world(NO_FOOD)
        c = add(w, 10, 10, energy=90.0)
        c.healing, c.health, c.since_hit = 0.0, 20.0, 100
        c.apply_action(("EAT", None), w)
        self.assertAlmostEqual(c.health, 20.0)

    def test_healing_costs_living(self):
        w = make_world(NO_FOOD)
        c = add(w, 10, 10)
        for gene in ("stamina", "strike", "stealth", "armour", "grass_gut", "meat_gut", "gills", "lungs", "healing"):
            setattr(c, gene, 0.0)
        plain = c.living_parts(w)["body"]
        c.healing = 1.0
        self.assertAlmostEqual(c.living_parts(w)["healing"], 0.3 * plain)


class TestMeat(unittest.TestCase):
    def test_a_meat_bite_is_twice_a_plant_bite_and_never_worth_more(self):
        w = make_world(NO_FOOD)
        eater = add(w, 10, 10, energy=30.0)
        eater.meat_gut, eater.grass_gut = 0.5, 0.0
        corpse = Food(eater.p.copy(), remaining_duration=100, energy=100.0, meat=True)
        w.foods.append(corpse)
        w.rules["step_cost"] = 0.0
        quiet(w)
        eater.apply_action(("EAT", corpse), w)
        taken = w.rules["meat_value"] * body.bite(1.0, w.rules)
        self.assertAlmostEqual(corpse.energy, 100.0 - taken)  # twice a plant bite
        self.assertAlmostEqual(eater.energy, 30.0 + 0.5 * taken)  # its meat gut × what it took


class TestNoEnergyFromNothing(unittest.TestCase):
    def test_hunting_and_corpses_never_make_energy(self):
        w = make_world(NO_FOOD_ATTACKS, seed=4)
        w.rules.update(soup=0.0, soup_species=0.0, soup_species_every=10.0 ** 9)  # no newcomers: nothing comes in
        rng = random.Random(4)
        for _ in range(40):
            add(w, rng.uniform(0, 12), rng.uniform(0, 12), size=rng.uniform(1.0, 2.0), energy=60.0).meat_gut = rng.random()
        total = lambda: sum(c.energy for c in w.creatures) + sum(f.energy for f in w.foods)  # noqa: E731
        before = total()
        for _ in range(200):
            w.step()
            now = total()
            self.assertLessEqual(now, before + 1e-6)
            before = now


if __name__ == "__main__":
    unittest.main()
