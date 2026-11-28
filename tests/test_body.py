"""The body by nature's formulas (the owner, 2026-11-28: "as much close as what literature about nature says").
Size is length; weight = size³; a size-1 creature weighs 10 kg."""
import unittest

from src import body
from src.rules import starting_rules
from tests.helpers import add, make_world

RULES = starting_rules()


class TestBody(unittest.TestCase):
    def test_weight_is_the_cube(self):
        self.assertEqual([body.weight(s) for s in (1, 2, 3)], [1, 8, 27])

    def test_the_tank_grows_with_weight(self):  # fat grows with weight (Lindstedt & Boyce 1985)
        self.assertEqual([round(body.tank(s, RULES)) for s in (1, 2, 3)], [100, 800, 2700])

    def test_living_grows_as_weight_to_three_quarters(self):  # Kleiber's law
        self.assertEqual([round(body.living_scale(s), 2) for s in (1, 2, 3)], [1.0, 4.76, 11.84])

    def test_moving_grows_as_weight_to_0_68(self):  # Taylor et al. 1982
        self.assertEqual([round(body.moving_scale(s), 2) for s in (1, 2, 3)], [1.0, 4.11, 9.4])  # 27^0.68 = 9.405

    def test_top_speed_rises_then_falls(self):  # Hirt et al. 2017, running
        self.assertEqual([round(body.top_speed(s, RULES), 2) for s in (1, 2, 3, 5)], [0.8, 1.1, 1.01, 0.74])
        self.assertGreater(body.top_speed(2, RULES), body.top_speed(1.5, RULES))
        self.assertGreater(body.top_speed(2, RULES), body.top_speed(2.5, RULES))

    def test_cruising_grows_as_top_speed(self):
        self.assertAlmostEqual(body.cruise_speed(1, RULES), RULES["cruise_speed"])
        self.assertAlmostEqual(body.cruise_speed(2, RULES) / body.cruise_speed(1, RULES), 1.1 / 0.8, places=2)

    def test_the_bite_grows_as_weight_to_0_7(self):
        self.assertEqual([round(body.bite(s, RULES), 2) for s in (1, 2, 3)], [1.0, 4.29, 10.05])

    def test_a_creature_takes_its_body_from_them(self):
        w = make_world()
        c = add(w, 10, 10, size=2.0)
        self.assertAlmostEqual(c.max_energy, 800.0)
        self.assertAlmostEqual(c.top_speed, body.top_speed(2.0, w.rules))
        self.assertAlmostEqual(c.velocity, body.cruise_speed(2.0, w.rules))

    def test_sizes_go_from_one_to_eight(self):
        self.assertEqual((RULES["gene.size.low"], RULES["gene.size.high"]), (1.0, 8.0))
        self.assertEqual((RULES["gene.size.new_low"], RULES["gene.size.new_high"]), (1.0, 2.0))
        self.assertEqual(RULES["size_kg"], 10.0)


if __name__ == "__main__":
    unittest.main()
