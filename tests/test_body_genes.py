"""Four body genes (the owner, 2026-11-28): Speed (fast, but light: little armour), Stamina (long sprints, dear to keep),
Reserve (a bigger tank, dearer to move), Strike (a lunge and a hard bite, then a rest, dear to keep)."""
import unittest

from src import body
from src.food import Food
from tests.helpers import NO_FOOD, NO_FOOD_ATTACKS, TODAY_COSTS, add, at, make_world

LEVELS = (0.0, 0.5, 1.0)


def quiet(world):
    """Only the body's own living cost is left: no senses, organs or neurons to pay for."""
    world.rules.update(vision_cost=0.0, hearing_cost=0.0, neuron_cost=0.0, pixel_cost=0.0, gut_cost=0.0,
                       breath_cost=0.0, stealth_cost=0.0, armour_cost=0.0, eat_miss=0.0, attack_cost=0.0)
    return world


class TestSpeed(unittest.TestCase):
    def test_speed_doubles_the_top_speed(self):
        w = make_world()
        for level in LEVELS:
            c = add(w, 10, 10)
            c.speed = level
            self.assertAlmostEqual(c.top_speed, body.top_speed(1.0, w.rules) * (1 + level))

    def test_a_fast_body_is_light(self):  # "rabbits are fast, but ... they can't have strong armor"
        w = make_world(NO_FOOD)
        c = add(w, 10, 10, energy=90.0)
        c.speed, c.armour = 0.7, 0.9
        c.refresh_body()
        self.assertAlmostEqual(c.armour, 0.3)  # at most 1 − Speed


class TestStamina(unittest.TestCase):
    def test_sprint_steps_then_rest(self):
        for level, steps in ((0.0, 3), (0.5, 16), (1.0, 30)):
            w = make_world(NO_FOOD)
            c = add(w, 10, 10, energy=100.0)
            c.stamina = level
            self.assertEqual(c.sprint_steps(), steps)
            done = 0
            while done < 40:
                c.apply_action(("MOVE", (c.top_speed, 0.0)), w)
                if c.tired:
                    break
                done += 1
            self.assertEqual(done + 1, steps, level)  # its sprints, the last one tiring it
            before = c.p.copy()
            c.apply_action(("MOVE", (c.top_speed, 0.0)), w)  # tired: it can only cruise
            from src.sphere import arc
            self.assertLessEqual(float(arc(before, c.p, w.radius)), c.velocity + 1e-9)

    def test_stamina_costs_living(self):
        for level in LEVELS:
            w = quiet(make_world(NO_FOOD))
            c = add(w, 10, 10, energy=50.0)
            c.stamina = level
            c.apply_action(("EAT", None), w)
            self.assertAlmostEqual(50.0 - c.energy, TODAY_COSTS["step_cost"] * (1 + level))


class TestReserve(unittest.TestCase):
    def test_reserve_grows_the_tank(self):
        w = make_world()
        for level in LEVELS:
            c = add(w, 10, 10)
            c.reserve = level
            c.refresh_body()
            self.assertAlmostEqual(c.max_energy, 100.0 * (1 + level))

    def test_reserve_makes_moving_dearer(self):
        for level in LEVELS:
            w = quiet(make_world(NO_FOOD))
            w.rules["step_cost"] = 0.0
            c = add(w, 10, 10, energy=50.0)
            c.reserve = level
            c.apply_action(("MOVE", (0.1, 0.0)), w)  # a cruise: no sprint
            self.assertAlmostEqual(50.0 - c.energy, 0.1 * TODAY_COSTS["move_cost"] * (1 + 0.5 * level))


class TestStrike(unittest.TestCase):
    def test_a_strike_lunges_and_bites_hard_then_rests(self):
        for level in LEVELS:
            w = quiet(make_world(NO_FOOD_ATTACKS))
            hunter, prey = add(w, 10, 10, energy=50.0), add(w, 10.0 + 1.25 + 1.0 * level, 10, energy=100.0)  # beyond a bite (1.2)
            hunter.strike = level
            normal = hunter.attack_damage(w)
            hunter.apply_action(("ATTACK", prey), w)
            if level == 0.0:  # no lunge: out of reach
                self.assertEqual(hunter.last_action, "ATTACK_MISS")
                continue
            self.assertEqual(hunter.last_action, "ATTACK")  # it lunged within reach and bit
            self.assertAlmostEqual(prey.max_health - prey.health, normal * (1 + 2 * level))  # health (2026-11-29)
            self.assertEqual(hunter.strike_rest, w.rules["strike_rest"])
            prey.health = prey.max_health
            hunter.apply_action(("ATTACK", prey), w)  # resting: a plain bite
            self.assertAlmostEqual(prey.max_health - prey.health, normal)

    def test_strike_costs_living(self):
        for level in LEVELS:
            w = quiet(make_world(NO_FOOD))
            c = add(w, 10, 10, energy=50.0)
            c.strike = level
            c.apply_action(("EAT", None), w)
            self.assertAlmostEqual(50.0 - c.energy, TODAY_COSTS["step_cost"] * (1 + 0.3 * level))


class TestTheGenes(unittest.TestCase):
    def test_newcomers_and_babies_carry_them(self):
        from src.world import BODY_GENES, GENES
        for gene in ("speed", "stamina", "reserve", "strike"):
            self.assertIn(gene, BODY_GENES)
            self.assertIn(gene, GENES)
        w = make_world()
        c = w.add_newcomer()
        self.assertTrue(all(0.0 <= getattr(c, g) <= 1.0 for g in ("speed", "stamina", "reserve", "strike")))
        self.assertLessEqual(c.armour, 1.0 - c.speed + 1e-9)

    def test_others_do_not_see_them(self):
        from src.creature import SEEN_GENES
        self.assertFalse({"speed", "stamina", "reserve", "strike"} & set(SEEN_GENES))


if __name__ == "__main__":
    unittest.main()
