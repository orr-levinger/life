"""History's charts in groups, with a heatmap for each gene (the owner, 2026-11-29: "per gene a grap of distributions
... or heatmaps?"; the mockup: "ok"): the world writes its counts at each chart point, and each gene's distribution."""
import csv
import json
import tempfile
import unittest
from src import worlddb
from src.worlddb import WorldDb
from pathlib import Path

from src.evolve import GENE_TILES, gene_counts
from src.food import Food
from src.learner import LEARNING_RATE, Learner, NetWeights
from src.rules import ROOM_SLOTS
from src.scoreboard import BEFORE_HELPS, OLDER_LAYOUTS, Scoreboard, migrate_scoreboard
from tests.helpers import add, at, make_world, populate
from tests.test_saves import quiet_run

NEW_COLUMNS = ("species_alive", "grass", "algae", "fruit", "meat", "crickets", "plankton", "health", "wounded",
               "death_age", "death_age_low", "death_age_high")


class TestTheRowCarriesTheCounts(unittest.TestCase):
    def test_the_new_columns_end_the_row(self):  # then Performance's four (2026-11-29)
        self.assertEqual(BEFORE_HELPS[-len(NEW_COLUMNS) - 4:-4], NEW_COLUMNS)  # the helps' columns after them (2026-12-05)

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
        before = BEFORE_HELPS[:-len(NEW_COLUMNS) - 4]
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
        return worlddb.genes(Path(folder), since=0, points=10 ** 9)  # every chart point's histograms

    def test_one_line_per_chart_point(self):
        with tempfile.TemporaryDirectory() as out:
            quiet_run(["--seed", "4", "--steps", "500", "--species", "instinct", "--out", out])
            lines = self.lines(out)
            rows = worlddb.rows(Path(out))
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
                with WorldDb(Path(tmp) / name) as db:
                    for k in range(1, 41):
                        db.chart_point(250 * k, {"step": 250 * k}, {}, {}, None)
                lines = room.server.get(f"/genes?run={name}&from=2500&points=5")
                self.assertLessEqual(len(lines), 5)
                self.assertTrue(all(line["step"] >= 2500 for line in lines))
                self.assertEqual(lines[-1]["step"], 10000)  # always the newest
                self.assertEqual(room.server.status("/genes?run=..%2F..%2Felsewhere&from=0&points=5"), 404)
            finally:
                room.server.close()


class TestTheReportCarriesThem(unittest.TestCase):
    def test_the_gene_lines_travel_in_the_world_database(self):  # sent to S3 as a copy of it (tests/test_upload.py)
        with tempfile.TemporaryDirectory() as tmp:
            with WorldDb(Path(tmp) / "w") as db:
                db.chart_point(250, {"step": 250}, {"size": {"counts": [1] * 20}}, {}, None)
            worlddb.snapshot(Path(tmp) / "w", Path(tmp) / worlddb.DB_NAME)
            self.assertEqual(worlddb.genes(Path(tmp), 0, 5), [{"step": 250, "genes": {"size": {"counts": [1] * 20}}}])


PAGE = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")


def node(script: str):
    import subprocess
    return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)


def const(name: str) -> str:
    """A `const NAME = [...]` / `{...}` of the page, as JavaScript."""
    head = f"const {name} = "
    body = PAGE.split(head, 1)[1]
    line = body.split("\n", 1)[0]
    if line.split("//", 1)[0].rstrip().endswith(";"):  # all on one line
        return head + line + "\n"
    end = "\n];" if body.startswith("[") else "\n};"
    return head + body.split(end, 1)[0] + end + "\n"


def function(name: str) -> str:
    return f"function {name}(" + PAGE.split(f"function {name}(", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


class TestTheHover(unittest.TestCase):  # the owner, 2026-11-30: "the hovering over the line show irrelevant information
    # and wrong information! this is on all charts!"
    def test_it_shows_the_charts_own_numbers_only(self):
        draw = function("drawPanel")
        self.assertNotIn("m.text", draw)  # no knob changes of Auto or the owner
        self.assertNotIn('class="change"', draw)
        self.assertNotIn("text:", function("changes"))  # nothing left that writes them

    def test_it_sits_whole_inside_its_chart(self):
        cases = [(10, 100, 500), (480, 100, 500), (250, 300, 500), (100, 520, 500)]  # near the left, near the right,
        # no room either side, wider than the chart
        got = node(function("tipLeft") + f"console.log(JSON.stringify({json.dumps(cases)}.map(([x, w, c]) => tipLeft(x, w, c))));")
        self.assertEqual(got, [34, 356, 200, 0])
        for draw in (function("drawPanel"), function("drawHeat")):
            self.assertIn("tipLeft(", draw)


class TestTheChartsInThreeGroups(unittest.TestCase):
    def panels(self):
        return PAGE.split("const PANELS = [", 1)[1].split("\n];", 1)[0]

    def test_each_panel_in_a_group_in_order(self):
        panels = self.panels()
        import re
        groups = re.findall(r'group: "([^"]+)"', panels)
        self.assertEqual(len(groups), panels.count("\n  { key:"))  # one each (a `beside` is part of its panel)
        self.assertEqual(list(dict.fromkeys(groups)), ["World", "Intelligence and creatures"])

    def test_the_new_panels(self):
        panels = self.panels()
        for key in ("species_alive", "births_rate", "deaths", "performance", "health_percent", "death_age"):
            self.assertIn(f'key: "{key}"', panels, key)
        for words in ("stacked: [", '["grass", "Grass"]', '["crickets", "Crickets"]', 'band: ["death_age_low", "death_age_high"]',
                      'parts: [["hardness"'):
            self.assertIn(words, panels, words)
        self.assertLess(panels.index('key: "performance"'), panels.index('key: "intelligence"'))  # first in its group
        self.assertIn("2 % nudges", panels)

    def test_a_stacked_cause_is_labelled_by_its_own_number(self):  # the check world showed "attacks 7" for 0
        draw = function("drawPanel")
        self.assertIn("end.line.own ? end.line.own[end.line.own.length - 1][1] : end.y", draw)

    def test_no_gene_average_panel_is_left(self):
        panels = self.panels()
        for key in ("vision_width", "vision_reach", "hearing", "fear_of_death", "love_of_babies", "neurons", "layers",
                    "learns_from_others"):
            self.assertNotIn(f'key: "{key}"', panels, key)

    def test_a_heatmap_for_every_gene_under_lives_headings(self):
        script = const("LIVE_GROUPS") + const("NOT_GENES") + const("GENE_GROUPS") + const("TILE_GENES") + """
          const genes = GENE_GROUPS;  // the Genes group without the tiles that are not genes (memory)
          console.log(JSON.stringify(genes.flatMap(([, tiles]) => tiles.map(([key]) => TILE_GENES[key] || key))));"""
        self.assertEqual(sorted(node(script)), sorted(GENE_TILES))
        heat = function("drawGeneCharts")
        for words in ("/genes?run=", "GENE_GROUPS", "drawHeat("):
            self.assertIn(words, heat)
        hover = function("drawHeat")
        for words in ('addEventListener("mousemove"', "tip.innerHTML", "geneAverage("):
            self.assertIn(words, hover)  # its hover: that moment's distribution and average

    def test_a_columns_cells_and_average(self):
        script = function("geneAverage") + function("heatAlpha") + """
          const line = { low: 0, high: 1, counts: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
          const logLine = { low: 1e-5, high: 1e-2, scale: "log", counts: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
          console.log(JSON.stringify([geneAverage(line), geneAverage(logLine), heatAlpha(0, 4), heatAlpha(1, 4), heatAlpha(4, 4)]));"""
        mean, log_mean, none, few, most = node(script)
        self.assertAlmostEqual(mean, 10.5 / 20)
        self.assertAlmostEqual(log_mean, 10 ** (-5 + 3 * 10.5 / 20), places=9)
        self.assertEqual(none, 0)
        self.assertLess(few, most)
        self.assertEqual(most, 1)


if __name__ == "__main__":
    unittest.main()
