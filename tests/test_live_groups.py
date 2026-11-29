"""The Live numbers in three groups (the owner, 2026-11-29: "1. genes, all the min max avereage 2. worls params ...
3. inteligence, average life span min max, general statistics about the creatures"): the world sends every count the
groups show, and the page draws World, Intelligence and creatures, then Genes in their headings."""
import re
import unittest
from pathlib import Path

from src.evolve import GENE_TILES, world_now
from src.food import Food
from tests.helpers import add, at, make_world

PAGE = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")


def food(w, x, **kind):
    piece = Food(at(x, 50, w.radius), remaining_duration=-1, energy=5.0, **kind)
    w.foods.append(piece)
    return piece


class TestTheWorldSendsTheCounts(unittest.TestCase):
    def world(self):
        w = make_world()
        for x, kind in ((10, {}), (11, {}), (12, {"algae": True}), (13, {"fruit": True}), (14, {"fruit": True}),
                        (15, {"fruit": True}), (16, {"meat": True}), (17, {"meat": True, "critter": "land"}),
                        (18, {"meat": True, "critter": "land"}), (19, {"meat": True, "critter": "water"})):  # small animals
            # are meat (src/critters.py), counted as theirs, never as corpses
            food(w, x, **kind)
        return w

    def test_food_by_kind_and_small_animals_are_not_grass(self):
        now = world_now(self.world())
        self.assertEqual([now[k] for k in ("grass", "algae", "fruit", "meat", "crickets", "plankton")], [2, 1, 3, 1, 2, 1])

    def test_species_deaths_and_health(self):
        w = self.world()
        a, b, c = add(w, 10, 10), add(w, 20, 10), add(w, 30, 10)
        a.species, b.species, c.species = 1, 4, 4
        b.health = b.max_health / 2
        doomed = [add(w, 40 + k, 10) for k in range(3)]
        for creature, cause in zip(doomed, ("hunger", "attack", "attack")):
            w.kill(creature, cause)
        now = world_now(w)
        self.assertEqual(now["species"], 2)
        self.assertEqual(now["deaths_by"], {"hunger": 1, "attack": 2, "age": 0})
        self.assertAlmostEqual(now["health"][0], (1 + 0.5 + 1) / 3)
        self.assertEqual(now["health"][1], 1)  # one wounded

    def test_ages_of_the_living_and_at_death_of_the_last_thousand_steps(self):
        w = self.world()
        for age in (10, 20, 60):
            add(w, 10 + age, 10).age = age
        old = add(w, 5, 5)
        old.age = 999
        w.kill(old, "age")  # at step 0
        w.step_count = 1001
        for age in (100, 300):
            dead = add(w, 5, 5 + age / 100)
            dead.age = age
            w.kill(dead, "hunger")
        now = world_now(w)
        self.assertEqual(now["age"], [10, 30.0, 60])
        self.assertEqual(now["death_age"], [100, 200.0, 300])  # the one 1,001 steps ago left out

    def test_no_deaths_yet(self):
        self.assertIsNone(world_now(self.world())["death_age"])


class TestThePageDrawsThreeGroups(unittest.TestCase):
    def groups(self):
        return PAGE.split("const LIVE_GROUPS = [", 1)[1].split("\n];", 1)[0]

    def test_the_groups_in_order(self):
        table = self.groups()
        heads = [table.index(f'"{name}"') for name in ("World", "Intelligence and creatures", "Genes", "Body", "Brain",
                                                       "Behavior", "Mutations")]  # the four categories (2026-11-29)
        self.assertEqual(heads, sorted(heads))

    def test_every_gene_is_under_genes(self):
        table = self.groups()
        genes_part = table[table.index('"Genes"'):]
        tile_of = dict(re.findall(r'geneTile\("([a-z_]+)", "([a-z_]+)"', PAGE))  # tile -> gene
        by_gene = {gene: tile for tile, gene in tile_of.items()}
        self.assertEqual([g for g in GENE_TILES if f'"{by_gene.get(g, "?")}"' not in genes_part], [])

    def test_a_tile_for_each_new_count(self):
        table = self.groups()
        world_part, smart_part = table[:table.index('"Intelligence and creatures"')], table[table.index('"Intelligence and creatures"'):table.index('"Genes"')]
        filled = PAGE.split("function updateTiles(", 1)[1].split("\n}\n", 1)[0]
        for key in ("species", "grass", "algae", "fruit", "meat", "crickets", "plankton"):
            self.assertIn(f'["{key}",', world_part, key)
            self.assertTrue(f'set("{key}"' in filled or f'count("{key}"' in filled, key)  # its tile is filled
        for key in ("health", "age", "death_age"):
            self.assertIn(f'["{key}",', smart_part, key)
            self.assertIn(f'set("{key}"', filled, key)
        self.assertNotIn("const TILES = [", PAGE)  # one list, in its groups

    def test_no_energy_line_on_live(self):  # the owner, 2026-11-29: "too streached and out of place.. lets just drop it"
        tiles = PAGE.split("function makeTiles(", 1)[1].split("\n}\n", 1)[0]
        self.assertNotIn("<svg", tiles)
        self.assertNotIn("line-note", PAGE)


if __name__ == "__main__":
    unittest.main()
