"""Existing worlds converted to their database (the owner, 2026-12-02: everything in the database;
docs/superpowers/specs/2026-12-02-world-database-design.md): src/convert_to_db.py, on the disk and in S3."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from src import worlddb
from src.convert_to_db import convert_s3, convert_world, main
from src.scoreboard import BEFORE_PERFORMANCE, ROW_KEYS
from src.upload import S3
from tests.fake_aws import FakeAws

RECORD = {"seed": 1, "kind": "memory", "steps": None, "started": "2026-11-30T12:04:25",
          "updates": [{"step": 140265, "at": "2026-12-01T00:04:34"}]}
BOOK = {"next_id": 3, "alive": {"1": 4}, "species": [
    {"id": 1, "parent": None, "began": 0, "ended": None, "counts": [[500, 4]]},
    {"id": 2, "parent": 1, "began": 250, "ended": 500, "counts": [[500, 0]]}]}
OLD_FILES = ("run.json", "time.txt", "scoreboard.csv", "species.json", "species_history.jsonl", "genes.jsonl")


def old_world(folder: Path, layout=BEFORE_PERFORMANCE, ended=True) -> Path:
    """A world as the code before the database wrote it: its record, its seconds, a scoreboard of an older layout, its
    tree, its histories and its report."""
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(RECORD))
    if ended:
        (folder / "time.txt").write_text("812.5\n")
    with open(folder / "scoreboard.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(layout))
        writer.writeheader()
        for step in (250, 500):
            writer.writerow({**{k: "" for k in layout}, "step": str(step), "population": "30", "energy": "0.5"})
    (folder / "species.json").write_text(json.dumps(BOOK))
    (folder / "species_history.jsonl").write_text("".join(json.dumps(
        {"step": step, "species": {"1": {"alive": step // 100}, "2": {"alive": 1}}}) + "\n" for step in (250, 500)))
    (folder / "genes.jsonl").write_text("".join(json.dumps(
        {"step": step, "genes": {"size": {"counts": [step] * 20}}}) + "\n" for step in (250, 500)))
    (folder / "report").mkdir()
    (folder / "report" / "events.jsonl").write_text(json.dumps({"kind": "start", "step": 0, "time": "t"}) + "\n")
    (folder / "report" / "state.jsonl").write_text(json.dumps({"step": 500, "time": "t", "alive": 4}) + "\n")
    (folder / "report" / "errors.jsonl").write_text(json.dumps({"step": 3, "traceback": "x", "time": "t"}) + "\n")
    return folder


class TestOnTheDisk(unittest.TestCase):
    def setUp(self):
        self.folder = old_world(Path(tempfile.mkdtemp()) / "20261130-120425-1-memory")

    def test_every_record_is_in_the_database(self):
        self.assertTrue(convert_world(self.folder))
        self.assertEqual(worlddb.run_record(self.folder), RECORD)
        self.assertEqual(worlddb.seconds(self.folder), 812.5)
        rows = worlddb.rows(self.folder)
        self.assertEqual([(r["step"], r["population"], r["energy"]) for r in rows], [(250, 30, 0.5), (500, 30, 0.5)])
        self.assertEqual(tuple(rows[0]), ROW_KEYS)  # an older layout brought up to date: its missing numbers empty
        self.assertIsNone(rows[0]["performance"])
        self.assertEqual(worlddb.species_book(self.folder), BOOK)
        self.assertEqual(worlddb.species_history(self.folder, 1, 200), [{"step": 250, "alive": 2}, {"step": 500, "alive": 5}])
        self.assertEqual(worlddb.genes(self.folder, 500, 200), [{"step": 500, "genes": {"size": {"counts": [500] * 20}}}])
        self.assertEqual([e["kind"] for e in worlddb.events(self.folder)], ["start"])
        self.assertEqual(worlddb.states(self.folder), [{"step": 500, "time": "t", "alive": 4}])
        self.assertEqual(len(worlddb.errors(self.folder)), 1)

    def test_the_old_files_go_from_the_disk(self):
        convert_world(self.folder)
        for name in OLD_FILES + ("report",):
            self.assertFalse((self.folder / name).exists(), name)
        self.assertTrue((self.folder / worlddb.DB_NAME).exists())

    def test_a_running_world_stays_running(self):  # no seconds: not finished
        folder = old_world(Path(tempfile.mkdtemp()) / "w", ended=False)
        convert_world(folder)
        self.assertIsNone(worlddb.seconds(folder))

    def test_a_converted_world_is_left_alone(self):
        convert_world(self.folder)
        self.assertFalse(convert_world(self.folder))
        self.assertEqual(len(worlddb.rows(self.folder)), 2)

    def test_a_folder_that_is_no_world_is_left_alone(self):
        folder = Path(tempfile.mkdtemp()) / "charts"
        folder.mkdir()
        self.assertFalse(convert_world(folder))
        self.assertFalse((folder / worlddb.DB_NAME).exists())

    def test_the_command_converts_every_world_and_the_next_worlds_rules(self):
        runs = self.folder.parent
        old_world(runs / "20261129-080925-1-learning")
        (runs / "next_world.json").write_text(json.dumps({"rules": {"planet_radius": 18.5}}))
        main(["--runs", str(runs)])
        for name in ("20261130-120425-1-memory", "20261129-080925-1-learning"):
            self.assertEqual(worlddb.run_record(runs / name), RECORD)
        self.assertEqual(worlddb.ControlDb(runs).next_rules(), {"planet_radius": 18.5})
        self.assertFalse((runs / "next_world.json").exists())


    def test_the_command_repairs_a_mixed_control_file(self):  # ./start runs it: the Mac's History came back (2026-12-04)
        import contextlib
        import io
        from src.control import Control, read_control
        from tests.test_control import mixed_control
        mixed_control(self.folder)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            main(["--runs", str(self.folder.parent)])
        self.assertIn(f"{self.folder.name}: control file repaired", said.getvalue())
        self.assertEqual(read_control(self.folder), Control("auto", None, False))

class TestInS3(unittest.TestCase):
    def test_an_archived_world_gets_its_database_and_keeps_its_old_files(self):
        aws = FakeAws()
        source = old_world(Path(tempfile.mkdtemp()) / "20261128-234805-1-learning")
        key = "s3://b/mac/20261128-234805-1-learning"
        for path in source.rglob("*"):
            if path.is_file():
                aws.put(f"{key}/{path.relative_to(source).as_posix()}", path.read_bytes())
        aws.put(f"{key}/saves/step-0002000.npz", b"a save")
        runs = Path(tempfile.mkdtemp())
        self.assertEqual(convert_s3(S3("s3://b/mac", "orr-personal", run=aws), runs), ["20261128-234805-1-learning"])
        self.assertIn(f"{key}/{worlddb.DB_NAME}", aws.bucket)
        for name in OLD_FILES + ("report/events.jsonl",):
            self.assertIn(f"{key}/{name}", aws.bucket)  # nothing in S3 is deleted: the old files stay as a backup
        place = Path(tempfile.mkdtemp())
        (place / worlddb.DB_NAME).write_bytes(aws.bucket[f"{key}/{worlddb.DB_NAME}"])
        self.assertEqual(worlddb.run_record(place), RECORD)
        self.assertEqual(len(worlddb.rows(place)), 2)
        self.assertEqual(len(worlddb.events(place)), 1)
        self.assertFalse((runs / "20261128-234805-1-learning").exists())  # nothing left on the disk
        self.assertEqual(convert_s3(S3("s3://b/mac", "orr-personal", run=aws), runs), [])  # once only


if __name__ == "__main__":
    unittest.main()
