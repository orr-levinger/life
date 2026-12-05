"""Performance = Hardness × Spread × Survival (the owner, 2026-11-29: "some mathmatical formula that depend on harness and
creture survival and spreadness"; "Ok let's do it"), for the world and for each species, at every chart point."""
import csv
import json
import tempfile
import unittest
from src import worlddb
from src.worlddb import WorldDb
from dataclasses import replace
from pathlib import Path

from src import counts
from src.food import Food
from src.scoreboard import BEFORE_HELPS, OLDER_LAYOUTS, Scoreboard, migrate_scoreboard
from src.settings import START
from tests.helpers import add, at, make_world
from tests.test_saves import quiet_run

FOUR = ("hardness", "spread", "survival", "performance")


def dead(w, x, age, lifespan, species=1):
    """A creature that dies of hunger at `age` of its `lifespan` (no energy left: no corpse)."""
    c = add(w, x, 30, energy=0.0)
    c.age, c.lifespan, c.species = age, lifespan, species
    w.kill(c, "hunger")


class TestTheWorldCountsTheFoodItGrows(unittest.TestCase):
    def test_grown_food_counts_a_corpse_does_not(self):
        w = make_world(replace(START, max_food=40, food_per_step=5, max_critters=0, max_plankton=0))
        for _ in range(5):
            w.spawn_food()
        self.assertGreater(w.food_grown, 0)
        self.assertAlmostEqual(w.food_grown, sum(f.energy for f in w.foods))
        before = w.food_grown
        w.kill(add(w, 10, 10, energy=30.0), "attack")  # a corpse of 30: not grown
        self.assertEqual(w.food_grown, before)

    def test_small_animals_count(self):
        from src import critters
        w = make_world(replace(START, max_food=0, food_per_step=0, max_critters=5, max_plankton=0))
        critters.replenish(w)
        made = [f for f in w.foods if f.critter]
        self.assertTrue(made)
        self.assertAlmostEqual(w.food_grown, sum(f.energy for f in made))


class TestTheFormula(unittest.TestCase):
    def test_the_specs_examples(self):
        self.assertAlmostEqual(counts.performance(0.2, 1.5, 0.6), 0.18)
        self.assertAlmostEqual(counts.performance(0.6, 1.0, 0.5), 0.30)
        self.assertAlmostEqual(counts.performance(0.6, 0.5, 0.1), 0.03)
        self.assertIsNone(counts.performance(None, 1.0, 0.5))

    def test_a_row_measures_its_parts(self):
        w = make_world()
        a, b = add(w, 10, 10), add(w, 20, 10)
        board = Scoreboard()
        board.row(w, None, False)  # step 0
        w.step_count = 100
        w.food_grown += 50.0  # half an energy a step
        w.births += 3
        dead(w, 30, 300, 1000)
        dead(w, 40, 500, 1000)
        row = board.row(w, None, False)
        upkeep = sum(c.living_parts(w)["total"] for c in (a, b))
        self.assertAlmostEqual(row["hardness"], upkeep / 0.5)
        self.assertAlmostEqual(row["spread"], 1.5)  # 3 births ÷ 2 deaths
        self.assertAlmostEqual(row["survival"], 0.4)  # 0.3 and 0.5 of their lives
        self.assertAlmostEqual(row["performance"], row["hardness"] * 1.5 * 0.4)

    def test_spread_is_at_most_two_and_two_without_deaths(self):
        w = make_world()
        add(w, 10, 10)
        board = Scoreboard()
        board.row(w, None, False)
        w.step_count, w.food_grown, w.births = 100, 10.0, 9
        dead(w, 30, 100, 1000)
        self.assertEqual(board.row(w, None, False)["spread"], 2.0)
        w.step_count, w.food_grown, w.births = 1300, 20.0, 12  # the last 1,000 steps: 3 births, no deaths
        row = board.row(w, None, False)
        self.assertEqual((row["spread"], row["survival"], row["performance"]), (2.0, None, None))

    def test_a_scoreboard_of_before_reads(self):
        before = BEFORE_HELPS[:-len(FOUR)]  # the helps' columns after them (2026-12-05)
        self.assertEqual(BEFORE_HELPS[-len(FOUR):], FOUR)
        self.assertIn(before, OLDER_LAYOUTS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=before)
                writer.writeheader()
                writer.writerow({k: "1" for k in before})
            self.assertTrue(migrate_scoreboard(path))
            row = next(csv.DictReader(open(path, newline="")))
        self.assertEqual([row[k] for k in FOUR], [""] * 4)


class TestEachSpecies(unittest.TestCase):
    def test_a_row_has_each_living_species(self):
        w = make_world()
        a, b, c = add(w, 10, 10), add(w, 20, 10), add(w, 30, 10)
        a.species, b.species, c.species = 1, 2, 2
        board = Scoreboard()
        board.row(w, None, False)
        w.step_count, w.food_grown = 100, 30.0
        dead(w, 40, 250, 1000, species=2)
        board.row(w, None, False)
        mine = board.species_now
        self.assertEqual(sorted(mine), [1, 2])
        two = mine[2]
        self.assertEqual(two["alive"], 2)
        self.assertEqual(two["deaths"], {"hunger": 1, "attack": 0, "age": 0})
        self.assertAlmostEqual(two["survival"], 0.25)
        upkeep = sum(x.living_parts(w)["total"] for x in (b, c))
        self.assertAlmostEqual(two["hardness"], upkeep / (0.3 * 2 / 3))  # its share of the food grown: 2 of 3 alive
        self.assertIn("size", two["genes"])
        for key in ("energy", "health", "death_age", "to_food", "spread", "performance", "births"):
            self.assertIn(key, two)


class TestTheSpeciesLines(unittest.TestCase):
    def lines(self, folder):
        """Each species' numbers at every chart point (the world's database)."""
        book = worlddb.species_book(Path(folder))
        return {s["id"]: worlddb.species_history(Path(folder), s["id"], 10 ** 9) for s in book["species"]}

    def test_one_line_per_chart_point_kept_on_a_resume(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            quiet_run(["--seed", "4", "--steps", "800", "--species", "instinct", "--out", old])
            whole = self.lines(old)
            rows = worlddb.rows(Path(old))
            quiet_run(["--resume", str(Path(old) / "saves" / "step-0000400.npz"), "--steps", "800", "--out", new])
            resumed = self.lines(new)
        steps = {int(r["step"]) for r in rows}
        self.assertTrue(all(point["step"] in steps for points in whole.values() for point in points))
        self.assertTrue(any(points and points[-1]["step"] == max(steps) for points in whole.values()))
        self.assertEqual({k: v for k, v in resumed.items() if v}, {k: v for k, v in whole.items() if v})

    def test_the_page_server_sends_one_species(self):
        from tests.test_viewer import Server, TestControlRoom
        with tempfile.TemporaryDirectory() as tmp:
            room = TestControlRoom()
            room.root, room.server = Path(tmp), Server(Path(tmp))
            try:
                name = room.running_world()
                with WorldDb(Path(tmp) / name) as db:
                    for k in range(1, 41):
                        db.chart_point(250 * k, {"step": 250 * k}, {},
                                       {"1": {"alive": k}, **({"7": {"alive": 1}} if k > 30 else {})}, None)
                ones = room.server.get(f"/species_history?run={name}&id=1&points=5")
                sevens = room.server.get(f"/species_history?run={name}&id=7&points=50")
                self.assertLessEqual(len(ones), 5)
                self.assertEqual(ones[-1], {"step": 10000, "alive": 40})
                self.assertEqual([p["step"] for p in sevens], [250 * k for k in range(31, 41)])
                self.assertEqual(room.server.status(f"/species_history?run=..%2Fx&id=1&points=5"), 404)
            finally:
                room.server.close()

    def test_they_travel_in_the_world_database(self):  # sent to S3 as a copy of it (tests/test_upload.py)
        with tempfile.TemporaryDirectory() as tmp:
            with WorldDb(Path(tmp) / "w") as db:
                db.chart_point(250, {"step": 250}, {}, {"1": {"alive": 3}}, None)
            worlddb.snapshot(Path(tmp) / "w", Path(tmp) / worlddb.DB_NAME)
            self.assertEqual(worlddb.species_history(Path(tmp), 1, 5), [{"step": 250, "alive": 3}])


if __name__ == "__main__":
    unittest.main()
