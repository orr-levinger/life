"""The species card as a game card (the owner, 2026-11-29: "make it cooler with gages, meet and fruites are not even
here"; to the mockup: "NICE!! do this"): each species' diet counted, and the card."""
import unittest

from src.food import Food
from src.scoreboard import Scoreboard
from tests.helpers import add, at, make_world

KINDS = ("grass", "fruit", "algae", "crickets", "plankton", "meat")


def piece(w, x, **kind):
    f = Food(at(x, 10, w.radius), remaining_duration=-1, energy=50.0, **kind)
    w.foods.append(f)
    return f


class TestTheDietCounted(unittest.TestCase):
    def world(self):
        w = make_world()
        a, b = add(w, 10, 10), add(w, 10, 12)
        a.species, b.species = 1, 2
        a.meat_gut = b.meat_gut = 1.0
        return w, a, b

    def test_each_kind_by_species(self):
        w, a, b = self.world()
        foods = {"grass": {}, "fruit": {"fruit": True}, "algae": {"algae": True}, "crickets": {"meat": True, "critter": "land"},
                 "plankton": {"meat": True, "critter": "water"}, "meat": {"meat": True}}
        for kind, flags in foods.items():
            f = piece(w, 10, **flags)
            f.p = a.p.copy()  # right under it
            a.apply_action(("EAT", f), w)
        g = piece(w, 10)
        g.p = b.p.copy()
        b.apply_action(("EAT", g), w)
        b.apply_action(("EAT", g), w)
        self.assertEqual({k: w.bites_by[(1, k)] for k in KINDS}, {k: 1 for k in KINDS})
        self.assertEqual(w.bites_by[(2, "grass")], 2)

    def test_a_caught_cricket_is_then_meat(self):
        w, a, _ = self.world()
        f = piece(w, 10, meat=True, critter="land")
        f.p = a.p.copy()
        a.apply_action(("EAT", f), w)  # caught: its first bite a cricket
        a.apply_action(("EAT", f), w)  # then it lies still: meat
        self.assertEqual((w.bites_by[(1, "crickets")], w.bites_by[(1, "meat")]), (1, 1))

    def test_a_species_row_holds_its_diet_since_the_last_row(self):
        w, a, _ = self.world()
        board = Scoreboard()
        g = piece(w, 10)
        g.p = a.p.copy()
        a.apply_action(("EAT", g), w)
        board.row(w, None, False)
        a.apply_action(("EAT", g), w)
        a.apply_action(("EAT", g), w)
        w.step_count = 50
        board.row(w, None, False)
        self.assertEqual(board.species_now[1]["diet"], {**{k: 0 for k in KINDS}, "grass": 2})


if __name__ == "__main__":
    unittest.main()
