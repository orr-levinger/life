"""Species told apart by their largest gene difference (the owner, 2026-11-29: "one is aquatic completely, one is totally
land creature, and they would count the same species"; "make it as similar to how it's in nature as possible")."""
import unittest

from src.rules import MEANS
from tests.helpers import add, make_world


def group(w, n, x0, **genes):
    """`n` creatures of species 1 with these genes, side by side."""
    made = []
    for k in range(n):
        c = add(w, x0 + k, 10)
        for gene, value in genes.items():
            setattr(c, gene, value)
        c.species = 1
        made.append(c)
    return made


def species_after_a_look(w):
    w.species_book.look(w, 250)
    return sorted({c.species for c in w.creatures})


class TestTheLargestGap(unittest.TestCase):
    def test_water_and_land_are_two_species(self):
        w = make_world()
        group(w, 6, 0, gills=0.0)
        group(w, 6, 20, gills=1.0)
        self.assertEqual(len(species_after_a_look(w)), 2)

    def test_tiny_and_huge_are_two_species(self):
        w = make_world()
        group(w, 6, 0, size=1.0)
        group(w, 6, 20, size=8.0)
        self.assertEqual(len(species_after_a_look(w)), 2)

    def test_a_little_apart_in_every_gene_is_one_species(self):
        w = make_world()
        group(w, 6, 0, stealth=0.40, armour=0.40, speed=0.40, stamina=0.40, kin=0.40, gills=0.40, lungs=0.40)
        group(w, 6, 20, stealth=0.45, armour=0.45, speed=0.45, stamina=0.45, kin=0.45, gills=0.45, lungs=0.45)
        self.assertEqual(len(species_after_a_look(w)), 1)

    def test_a_gradual_chain_stays_one_species(self):
        w = make_world()
        for k in range(13):  # gills 0, 0.08, ... 0.96: no step above 10 %
            group(w, 6, 10 * k, gills=round(0.08 * k, 2))
        self.assertEqual(len(species_after_a_look(w)), 1)

    def test_a_species_row_keeps_small_numbers(self):  # 2026-11-29: a learning speed "dropped to 0" (rounded away)
        from src.scoreboard import Scoreboard
        w = make_world()
        for c in group(w, 3, 0):
            c.healing = 0.000153
        board = Scoreboard()
        board.row(w, None, False)
        self.assertEqual(board.species_now[1]["genes"]["healing"], 0.000153)  # 4 significant digits, not 4 decimals

    def test_the_page_shows_small_numbers_and_big_species_charts(self):
        import json
        import re
        import subprocess
        from pathlib import Path
        page = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")
        fmt = re.search(r"^const fmt = .*$", page, re.M).group(0)
        shown = json.loads(subprocess.run(["node", "-e", fmt + "\nconsole.log(JSON.stringify([fmt(0.00015), fmt(0.5), fmt(42.3), fmt(0)]))"],
                                          capture_output=True, text=True, check=True).stdout)
        self.assertEqual(shown, ["0.00015", "0.50", "42", "0"])
        self.assertIn(".sp-history { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));", page)
        self.assertNotIn(".sp-history svg { height", page)  # as tall as History's
        self.assertGreaterEqual(int(re.search(r"M = \{ l: (\d+)", page).group(1)), 56)  # room for "0.00020"

    def test_the_rules_page_says_so(self):
        self.assertIn("largest difference of any one gene", MEANS["species_apart"])


if __name__ == "__main__":
    unittest.main()
