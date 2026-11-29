"""The species card as a game card (the owner, 2026-11-29: "make it cooler with gages, meet and fruites are not even
here"; to the mockup: "NICE!! do this"): each species' diet counted, and the card."""
import unittest
from pathlib import Path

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


class TestTheCard(unittest.TestCase):
    PAGE = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")

    def function(self, name):
        return f"function {name}(" + self.PAGE.split(f"function {name}(", 1)[1].split("\n}\n", 1)[0] + "\n}\n"

    def test_the_card_has_every_part(self):
        card = self.function("speciesCard")
        for part in ("sp-badges", "sp-record", "sp-perf", "sp-diet", "sp-habitat", "sp-stats", "sp-abilities", "sp-history"):
            self.assertIn(part, card, part)
        self.assertIn("GENE_CATEGORIES", self.function("speciesStats"))  # a bar per gene, in the four categories
        history = self.function("drawSpeciesHistory")
        self.assertIn("perfGauge(", history)
        self.assertIn("dietRing(", history)
        ring = self.function("dietRing")
        for kind in KINDS:
            self.assertIn(f'"{kind}"', ring, kind)

    def test_abilities_from_genes(self):
        import json
        import subprocess
        script = self.function("abilities") + """
          console.log(JSON.stringify(abilities({ armour: 0.7, healing: 0.71, stamina: 0.86, strike: 0.56, speed: 0.3,
            stealth: 0.25, gills: 0.19, lungs: 0.63, vision_width: 116, vision_reach: 8.8 }).map(([, name]) => name)));"""
        names = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(names, ["Armoured", "Healer", "Long runner", "Walker", "Wide eyes"])


if __name__ == "__main__":
    unittest.main()
