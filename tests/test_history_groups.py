"""History's charts in groups, with a heatmap for each gene (the owner, 2026-11-29: "per gene a grap of distributions
... or heatmaps?"; the mockup: "ok"): the world writes its counts at each chart point, and each gene's distribution."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evolve import GENE_TILES, gene_counts
from src.food import Food
from src.learner import LEARNING_RATE, Learner, NetWeights
from src.rules import ROOM_SLOTS
from src.scoreboard import OLDER_LAYOUTS, ROW_KEYS, Scoreboard, migrate_scoreboard
from tests.helpers import add, at, make_world, populate
from tests.test_saves import quiet_run

NEW_COLUMNS = ("species_alive", "grass", "algae", "fruit", "meat", "crickets", "plankton", "health", "wounded",
               "death_age", "death_age_low", "death_age_high")


class TestTheRowCarriesTheCounts(unittest.TestCase):
    def test_the_new_columns_end_the_row(self):  # then Performance's four (2026-11-29)
        self.assertEqual(ROW_KEYS[-len(NEW_COLUMNS) - 4:-4], NEW_COLUMNS)

    def test_a_row_counts_the_world(self):
        w = make_world()
        for x, kind in ((10, {}), (11, {"algae": True}), (12, {"fruit": True}), (13, {"meat": True}),
                        (14, {"meat": True, "critter": "land"}), (15, {"meat": True, "critter": "water"})):
            w.foods.append(Food(at(x, 50, w.radius), remaining_duration=-1, energy=5.0, **kind))
        a, b = add(w, 10, 10), add(w, 20, 10)
        a.species, b.species = 1, 3
        b.health = b.max_health / 4
        board = Scoreboard()
        early = add(w, 30, 10, energy=0.0)  # no energy left: no corpse to count as meat
        early.age = 50
        w.kill(early, "hunger")  # before the window: in the first row only
        board.row(w, None, False)
        w.step_count = 250
        for age in (100, 300):
            dead = add(w, 40 + age / 100, 10, energy=0.0)
            dead.age = age
            w.kill(dead, "attack")
        row = board.row(w, None, False)
        self.assertEqual([row[k] for k in ("species_alive", "grass", "algae", "fruit", "meat", "crickets", "plankton")],
                         [2, 1, 1, 1, 1, 1, 1])
        self.assertAlmostEqual(row["health"], (1 + 0.25) / 2)
        self.assertAlmostEqual(row["wounded"], 0.5)  # a share of the living
        self.assertEqual([row["death_age"], row["death_age_low"], row["death_age_high"]], [200.0, 100, 300])

    def test_a_window_without_deaths_is_empty(self):
        w = make_world()
        add(w, 10, 10)
        row = Scoreboard().row(w, None, False)
        self.assertEqual([row["death_age"], row["death_age_low"], row["death_age_high"]], [None, None, None])

    def test_a_scoreboard_of_before_reads_and_is_brought_up_to_date(self):
        before = ROW_KEYS[:-len(NEW_COLUMNS) - 4]
        self.assertIn(before, OLDER_LAYOUTS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=before)
                writer.writeheader()
                writer.writerow({k: "1" for k in before})
            self.assertTrue(migrate_scoreboard(path))
            with open(path, newline="") as f:
                row = next(csv.DictReader(f))
        self.assertEqual([row[k] for k in NEW_COLUMNS], [""] * len(NEW_COLUMNS))


class TestGeneCounts(unittest.TestCase):
    def test_each_gene_in_twenty_steps(self):
        w = make_world()
        for k in range(5):
            add(w, 10 + 2 * k, 10, size=1.0 + k * 0.5)
        w.creatures[0].armour = w.rules["gene.armour.high"]  # at its highest: in the last step
        counts = gene_counts(w)
        self.assertEqual(set(counts), set(GENE_TILES))
        size = counts["size"]
        self.assertEqual((size["low"], size["high"]), (w.rules["gene.size.low"], w.rules["gene.size.high"]))
        self.assertEqual(len(size["counts"]), 20)
        self.assertEqual(sum(size["counts"]), 5)
        self.assertEqual(counts["armour"]["counts"][-1], 1)
        self.assertEqual(sum(counts["patience"]["counts"]), 0)  # not learners: no learning genes

    def test_a_learning_gene_counts_the_learners(self):
        learner = Learner(ROOM_SLOTS, 0)
        w = make_world(learner=learner, species="learner")
        populate(w, 6)
        counts = gene_counts(w)
        self.assertEqual(sum(counts["passes"]["counts"]), 6)
        self.assertEqual(sum(counts["learning_speed"]["counts"]), 6)


class TestTheGeneLines(unittest.TestCase):
    def lines(self, folder):
        return [json.loads(line) for line in (Path(folder) / "genes.jsonl").read_text().splitlines()]

    def test_one_line_per_chart_point(self):
        with tempfile.TemporaryDirectory() as out:
            quiet_run(["--seed", "4", "--steps", "500", "--species", "instinct", "--out", out])
            lines = self.lines(out)
            rows = list(csv.DictReader(open(Path(out) / "scoreboard.csv", newline="")))
        self.assertEqual([line["step"] for line in lines], [int(r["step"]) for r in rows])
        self.assertEqual(set(lines[-1]["genes"]), set(GENE_TILES))

    def test_a_resumed_world_keeps_its_lines_up_to_the_save(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            quiet_run(["--seed", "4", "--steps", "800", "--species", "instinct", "--out", old])
            whole = self.lines(old)
            quiet_run(["--resume", str(Path(old) / "saves" / "step-0000400.npz"), "--steps", "800", "--out", new])
            resumed = self.lines(new)
        self.assertEqual(resumed, whole)  # the lines up to the save copied, the rest lived again the same way


class TestThePageServerSendsThem(unittest.TestCase):
    def test_at_most_points_lines_from_a_step(self):
        from tests.test_viewer import Server, TestControlRoom
        with tempfile.TemporaryDirectory() as tmp:
            room = TestControlRoom()
            room.root, room.server = Path(tmp), Server(Path(tmp))
            try:
                name = room.running_world()
                (Path(tmp) / name / "genes.jsonl").write_text(
                    "".join(json.dumps({"step": 250 * k, "genes": {}}) + "\n" for k in range(1, 41)))
                lines = room.server.get(f"/genes?run={name}&from=2500&points=5")
                self.assertLessEqual(len(lines), 5)
                self.assertTrue(all(line["step"] >= 2500 for line in lines))
                self.assertEqual(lines[-1]["step"], 10000)  # always the newest
                self.assertEqual(room.server.status("/genes?run=..%2F..%2Felsewhere&from=0&points=5"), 404)
            finally:
                room.server.close()


class TestTheReportCarriesThem(unittest.TestCase):
    def test_the_uploader_sends_the_gene_lines(self):
        from src.upload import WHOLE_FILES
        self.assertIn("genes.jsonl", WHOLE_FILES)


if __name__ == "__main__":
    unittest.main()
