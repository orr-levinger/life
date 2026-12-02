"""A world's records in its own database (the owner, 2026-12-02: "we need to store there everything"; SQLite, a file:
docs/superpowers/specs/2026-12-02-world-database-design.md): src/worlddb.py, written and read back."""
import os
import sqlite3
import time
import tempfile
import unittest
from pathlib import Path

from src import worlddb
from src.worlddb import ControlDb, WorldDb

RECORD = {"seed": 1, "kind": "learning", "steps": None, "started": "2026-12-02T10:00:00"}


def book(step):
    return {"next_id": 3, "alive": {"1": 5}, "species": [
        {"id": 1, "parent": None, "began": 0, "ended": None, "counts": [[step, 5]], "now": {"size": 2.0}},
        {"id": 2, "parent": 1, "began": 250, "ended": step, "counts": [[step, 0]], "now": {"size": 3.0}}]}


def point(db, step):
    db.chart_point(step, {"step": step, "population": step // 10, "energy": 0.5},
                   {"size": {"low": 0.5, "high": 20, "counts": [step] * 20}},
                   {"1": {"alive": step // 50, "energy": 0.4}, "2": {"alive": 1, "energy": 0.1}}, book(step))


class TestRoundTrips(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.db = WorldDb(self.folder)

    def tearDown(self):
        self.db.close()

    def test_the_run_record(self):
        self.db.set_run(RECORD)
        self.db.add_update(500, "2026-12-02T11:00:00")
        self.assertEqual(worlddb.run_record(self.folder), {**RECORD, "updates": [{"step": 500, "at": "2026-12-02T11:00:00"}]})
        self.assertIsNone(worlddb.seconds(self.folder))
        self.db.set_seconds(12.5)
        self.assertEqual(worlddb.seconds(self.folder), 12.5)
        self.db.set_seconds(None)
        self.assertIsNone(worlddb.seconds(self.folder))

    def test_a_run_from_a_save_keeps_where_it_came_from(self):
        record = {**RECORD, "from": {"run": "20261201-000000-1-learning", "step": 2000}}
        self.db.set_run(record)
        self.assertEqual(worlddb.run_record(self.folder), record)

    def test_chart_points(self):
        for step in (250, 500):
            point(self.db, step)
        self.assertEqual(worlddb.rows(self.folder), [{"step": 250, "population": 25, "energy": 0.5},
                                                     {"step": 500, "population": 50, "energy": 0.5}])
        self.assertEqual(worlddb.genes(self.folder, since=500, points=200),
                         [{"step": 500, "genes": {"size": {"low": 0.5, "high": 20, "counts": [500] * 20}}}])
        self.assertEqual(worlddb.species_history(self.folder, 1, 200), [{"step": 250, "alive": 5, "energy": 0.4},
                                                                        {"step": 500, "alive": 10, "energy": 0.4}])
        self.assertEqual(worlddb.species_book(self.folder), book(500))

    def test_a_point_without_a_tree_leaves_the_tree(self):
        point(self.db, 250)
        self.db.chart_point(500, {"step": 500}, {}, {}, None)
        self.assertEqual(worlddb.species_book(self.folder), book(250))
        self.assertEqual([r["step"] for r in worlddb.rows(self.folder)], [250, 500])

    def test_the_report(self):
        self.db.event({"kind": "start", "step": 0, "time": "t0"})
        self.db.event({"kind": "stop", "step": 9, "time": "t1"})
        self.db.state({"step": 500, "time": "t", "alive": 7})
        self.db.error({"step": 3, "traceback": "boom", "time": "t"})
        self.assertEqual([e["kind"] for e in worlddb.events(self.folder)], ["start", "stop"])
        self.assertEqual(worlddb.states(self.folder), [{"step": 500, "time": "t", "alive": 7}])
        self.assertEqual(worlddb.errors(self.folder), [{"step": 3, "traceback": "boom", "time": "t"}])

    def test_histories_are_thinned_keeping_the_newest(self):
        for step in range(250, 250 * 41, 250):
            point(self.db, step)
        got = worlddb.species_history(self.folder, 1, 10)
        self.assertEqual(len(got), 10)
        self.assertEqual(got[-1]["step"], 250 * 40)
        got = worlddb.genes(self.folder, since=0, points=7)
        self.assertEqual(len(got), 7)
        self.assertEqual(got[-1]["step"], 250 * 40)

    def test_a_reader_sees_only_what_is_written_whole(self):
        point(self.db, 250)
        self.db._db.execute("BEGIN")
        self.db._db.execute("INSERT INTO scoreboard (step, row) VALUES (500, '{\"step\": 500}')")
        self.assertEqual([r["step"] for r in worlddb.rows(self.folder)], [250])  # read while the write is open
        self.db._db.execute("COMMIT")
        self.assertEqual([r["step"] for r in worlddb.rows(self.folder)], [250, 500])

    def test_copy_from_takes_the_rows_up_to_the_step(self):
        old = Path(tempfile.mkdtemp())
        with WorldDb(old) as parent:
            for step in (250, 500, 750):
                point(parent, step)
            parent.event({"kind": "start", "step": 0, "time": "t"})
            parent.event({"kind": "auto", "step": 600, "time": "t"})
            parent.state({"step": 500, "time": "t"})
            parent.state({"step": 1000, "time": "t"})
            parent.error({"step": 100, "traceback": "x", "time": "t"})
        self.db.copy_from(old, 500)
        self.assertEqual([r["step"] for r in worlddb.rows(self.folder)], [250, 500])
        self.assertEqual([g["step"] for g in worlddb.genes(self.folder, 0, 200)], [250, 500])
        self.assertEqual([h["step"] for h in worlddb.species_history(self.folder, 1, 200)], [250, 500])
        self.assertEqual([e["kind"] for e in worlddb.events(self.folder)], ["start"])
        self.assertEqual([s["step"] for s in worlddb.states(self.folder)], [500])
        self.assertEqual(len(worlddb.errors(self.folder)), 1)

    def test_a_snapshot_opens_with_the_same_rows(self):
        self.db.set_run(RECORD)
        point(self.db, 250)
        copy = Path(tempfile.mkdtemp()) / worlddb.DB_NAME
        worlddb.snapshot(self.folder, copy)
        self.assertEqual(worlddb.rows(copy.parent), worlddb.rows(self.folder))
        self.assertEqual(worlddb.run_record(copy.parent), RECORD)

    def test_reading_never_looks_like_writing(self):  # a world silent for an hour is "stopped", even while it is read
        point(self.db, 250)
        self.db.close()
        long_ago = time.time() - 3600
        for part in self.folder.glob(worlddb.DB_NAME + "*"):
            os.utime(part, (long_ago, long_ago))
        worlddb.rows(self.folder)
        worlddb.snapshot(self.folder, Path(tempfile.mkdtemp()) / worlddb.DB_NAME)
        self.assertLess(worlddb.written(self.folder), time.time() - 3000)
        self.db = WorldDb(self.folder)

    def test_written_follows_the_writes(self):
        before = worlddb.written(self.folder)
        point(self.db, 250)
        self.assertGreaterEqual(worlddb.written(self.folder), before)
        self.assertGreater(worlddb.written(self.folder), 0)


class TestNoDatabase(unittest.TestCase):
    def test_a_folder_without_one_has_no_records(self):
        folder = Path(tempfile.mkdtemp())
        self.assertIsNone(worlddb.run_record(folder))
        self.assertIsNone(worlddb.seconds(folder))
        self.assertIsNone(worlddb.species_book(folder))
        self.assertEqual(worlddb.rows(folder), [])
        self.assertEqual(worlddb.species_history(folder, 1, 200), [])
        self.assertEqual(worlddb.genes(folder, 0, 200), [])
        self.assertEqual(worlddb.events(folder), [])
        self.assertEqual(worlddb.written(folder), 0.0)
        self.assertFalse((folder / worlddb.DB_NAME).exists())  # reading never makes one


class TestControlDb(unittest.TestCase):
    def test_the_next_worlds_rules(self):
        runs = Path(tempfile.mkdtemp())
        self.assertEqual(ControlDb(runs).next_rules(), {})
        ControlDb(runs).set_next_rules({"planet_radius": 18.5, "first_creatures": 100.0})
        self.assertEqual(ControlDb(runs).next_rules(), {"planet_radius": 18.5, "first_creatures": 100.0})
        ControlDb(runs).set_next_rules({"planet_radius": 20.0})
        self.assertEqual(ControlDb(runs).next_rules(), {"planet_radius": 20.0})
        self.assertTrue(sqlite3.connect(runs / "control.db").execute("SELECT COUNT(*) FROM next_rules").fetchone()[0] == 1)


if __name__ == "__main__":
    unittest.main()
