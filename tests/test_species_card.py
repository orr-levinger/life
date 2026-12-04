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
        script = TestFindSpecies.const(self, "ABILITY_AT") + self.function("abilities") + """
          console.log(JSON.stringify(abilities({ armour: 0.7, healing: 0.71, stamina: 0.86, strike: 0.56, speed: 0.3,
            stealth: 0.25, gills: 0.19, lungs: 0.63, vision_width: 116, vision_reach: 8.8 }).map(([, name]) => name)));"""
        names = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(names, ["Armoured", "Healer", "Long runner", "Walker", "Wide eyes"])


class TestFindSpecies(unittest.TestCase):
    """The owner, 2026-12-03: "search for creatures based on trates", "pick from the main biology categories", "like
    in nature", "pie charts, basically a whole dashboard of my world"; the 70/30 diet and home split."""
    PAGE = TestTheCard.PAGE
    RANGES = {"size": [1, 8]}

    def const(self, name):  # a constant of the page, to its first ";" that ends a line (a comment may follow it)
        import re
        return re.search(rf"\nconst {name} =.*?;(?:[ \t]*//[^\n]*)?\n", self.PAGE, re.S).group(0)

    def node(self, functions, tail):
        import json
        import subprocess
        code = "".join(self.const(c) for c in ("ABILITY_AT", "BIOLOGY", "TILE_GENES", "RULE_GENE"))
        code += "".join(TestTheCard.function(self, f) for f in functions) + tail
        out = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    SPECIES = [
        {"id": 1, "ended": None, "facts": {"alive": 30}, "now": {"meat_gut": 0.9, "grass_gut": 0.1, "gills": 0.9,
                                                                   "lungs": 0.1, "size": 6, "armour": 0.7, "love": 25}},
        {"id": 2, "ended": None, "facts": {"alive": 50}, "now": {"meat_gut": 0.1, "grass_gut": 0.9, "gills": 0.1,
                                                                   "lungs": 0.9, "size": 2, "speed": 0.8, "love": 5}},
        {"id": 3, "ended": 900, "facts": {"alive": 0}, "now": {"meat_gut": 0.0, "grass_gut": 1.0, "gills": 1.0,
                                                                 "lungs": 0.0, "size": 3, "love": 30}},
        {"id": 4, "ended": None, "facts": {"alive": 2}},
    ]

    def test_biology_groups(self):
        cases = [
            {"meat_gut": 0.8, "grass_gut": 0.2}, {"meat_gut": 0.2, "grass_gut": 0.8}, {"meat_gut": 0.5, "grass_gut": 0.5},
            {"meat_gut": 0, "grass_gut": 0}, {"meat_gut": 0.5, "grass_gut": 0.25},  # the old rule called it a hunter
            {"gills": 0.9, "lungs": 0.1, "size": 2}, {"gills": 0.1, "lungs": 0.9, "size": 4}, {"gills": 0.5, "lungs": 0.5, "size": 7},
            {"armour": 0.7, "stealth": 0.6, "love": 20}, {"love": 19},
        ]
        got = self.node(["biology"], f"console.log(JSON.stringify({json_of(cases)}.map((g) => biology(g, {json_of(self.RANGES)}))));")
        self.assertEqual([g["diet"] for g in got[:5]], ["carnivore", "herbivore", "omnivore", "omnivore", "omnivore"])
        self.assertEqual([g["home"] for g in got[5:8]], ["sea animal", "land animal", "amphibious"])
        self.assertEqual([g["size"] for g in got[5:8]], ["small", "medium", "large"])
        self.assertEqual(got[8]["defences"], ["armoured", "camouflaged"])
        self.assertEqual(got[9]["defences"], ["no defence"])
        self.assertEqual([got[8]["parenting"], got[9]["parenting"]], ["cares for young", "leaves young"])

    def test_species_matches_by_groups(self):
        empty = "{ diet: new Set(), home: new Set(), size: new Set(), defence: new Set(), parenting: new Set(), status: new Set(), genes: [] }"
        filters = {
            "carnivore sea": "f.diet.add('carnivore'); f.home.add('sea animal');",
            "sea": "f.home.add('sea animal');",
            "sea alive": "f.home.add('sea animal'); f.status.add('alive');",
            "large": "f.size.add('large');",
            "size from 5": "f.genes.push({ tile: 'size', from: 5, to: null });",
            "none": "",
        }
        tail = (f"const all = {json_of(self.SPECIES)}, out = {{}};\n" + "".join(
            f"{{ const f = {empty}; {body} out[{json_of(name)}] = all.filter((s) => speciesMatches(s, f, {json_of(self.RANGES)})).map((s) => s.id); }}\n"
            for name, body in filters.items()) + "console.log(JSON.stringify(out));")
        got = self.node(["biology", "geneValue", "speciesMatches"], tail)
        self.assertEqual(got, {"carnivore sea": [1], "sea": [1, 3], "sea alive": [1], "large": [1], "size from 5": [1],
                               "none": [1, 2, 3, 4]})

    def test_group_counts(self):
        tail = (f"const all = {json_of(self.SPECIES)};\nconsole.log(JSON.stringify([groupCounts(all, 'alive', {json_of(self.RANGES)}),"
                f" groupCounts(all, 'species', {json_of(self.RANGES)})]));")
        alive, species = self.node(["biology", "groupCounts"], tail)
        self.assertEqual(alive["diet"], {"carnivore": 30, "herbivore": 50, "omnivore": 0})  # the extinct one left out
        self.assertEqual(species["diet"], {"carnivore": 1, "herbivore": 1, "omnivore": 0})
        self.assertEqual(alive["home"], {"sea animal": 30, "land animal": 50, "amphibious": 0})
        self.assertEqual(alive["defence"], {"armoured": 30, "camouflaged": 0, "fast runner": 50, "no defence": 0})
        self.assertEqual(alive["parenting"], {"cares for young": 30, "leaves young": 50})
        self.assertEqual(alive["pairs"]["carnivore|sea animal"], 30)
        self.assertEqual(alive["pairs"]["herbivore|land animal"], 50)

    def test_the_search_reaches_list_tree_and_charts(self):
        self.assertIn("speciesMatches(", TestTheCard.function(self, "drawSpeciesList"))
        fade = TestTheCard.function(self, "fadeSpecies")
        self.assertIn("speciesMatches(", fade)
        self.assertIn("opacity", fade)
        self.assertIn("geneValue(", TestTheCard.function(self, "speciesStats"))
        self.assertIn("ABILITY_AT", TestTheCard.function(self, "abilities"))
        self.assertIn("groupCounts(", TestTheCard.function(self, "drawSpeciesDash"))
        for part in ('id="species-find"', 'id="species-dash"'):
            self.assertIn(part, self.PAGE)
        for gone in ("function eats(", "function lives("):
            self.assertNotIn(gone, self.PAGE)


def json_of(value):
    import json
    return json.dumps(value)


if __name__ == "__main__":
    unittest.main()
