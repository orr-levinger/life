"""The owner's Mac sends its worlds' reports to their S3 bucket (the owner, 2026-11-27: "a shared S3 bucket on my
personal AWS account")."""
import os
import tempfile
import time
import unittest
from pathlib import Path

from src.upload import S3, ServerLog, Uploader
from src.worlddb import WorldDb
from tests.fake_aws import FakeAws


def a_run(runs: Path, name="20261127-094329-1-learning") -> Path:
    folder = runs / name
    with WorldDb(folder) as db:  # the world's record and its whole history, a row every 250 steps
        db.set_run({"seed": 1, "kind": "learning", "steps": None, "started": "2026-11-27T09:43:29"})
        db.chart_point(250, {"step": 250}, {}, {}, {"species": []})
    return folder


class TestUpload(unittest.TestCase):
    def test_the_upload_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            a_run(runs)
            (runs / "server.log").write_text("started\n")
            aws = FakeAws()
            uploader = Uploader(runs, S3("s3://my-bucket/mac", "orr-personal", run=aws))
            uploader.once()
            uploader.once()  # nothing changed since: nothing sent again
        name = "20261127-094329-1-learning"
        self.assertIn(["aws", "s3", "cp", str(runs / "server.log"), "s3://my-bucket/mac/server.log",
                       "--profile", "orr-personal", "--only-show-errors"], aws.commands)
        sent = [c for c in aws.commands if c[2] == "cp" and c[4] == f"s3://my-bucket/mac/{name}/world.db"]
        self.assertEqual(len(sent), 1)  # the world's database, once (the owner: "just make the code why do i need to
        self.assertNotEqual(sent[0][3], str(runs / name / "world.db"))  # copy anything?"): a consistent copy of it,
        self.assertFalse(Path(sent[0][3]).exists())  # gone once sent
        self.assertEqual(len(aws.commands), 2)  # its database and the server's log (its report is in its database)
        self.assertEqual(Uploader.EVERY, 120.0)  # every 2 minutes

    def test_a_failed_upload_is_logged_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            a_run(runs)
            log = ServerLog(runs / "server.log")
            Uploader(runs, S3("s3://my-bucket/mac", "orr-personal", run=FakeAws(broken=FileNotFoundError("aws")), log=log)).once()
            said = (runs / "server.log").read_text()
        self.assertIn("upload failed", said)

    def test_the_server_keeps_its_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = ServerLog(Path(tmp) / "server.log", keep=5)
            for k in range(8):
                log.write(f"line {k}\n")
            kept = (Path(tmp) / "server.log").read_text().splitlines()
        self.assertEqual([line.split(" ", 1)[1] for line in kept], [f"line {k}" for k in range(3, 8)])  # time, then words
        from src.viewer import parse_args
        args = parse_args(["--report-to", "s3://b/mac", "--report-profile", "another"])
        self.assertEqual((args.report_to, args.report_profile), ("s3://b/mac", "another"))
        self.assertEqual(parse_args([]).report_profile, "orr-personal")  # the owner's own profile, on the Mac and here


TARGET, WORLD = "s3://my-bucket/mac", "20261127-094329-1-learning"
LATER = lambda: time.time() + 2 * 3600  # a clock two hours on: every save on the disk is over an hour old


def saves(folder: Path, *steps: int) -> None:
    (folder / "saves").mkdir(exist_ok=True)
    for step in steps:
        (folder / "saves" / f"step-{step:07d}.npz").write_bytes(b"save %d" % step)


def on_disk(folder: Path):
    return sorted(p.name for p in (folder / "saves").iterdir())


class TestSavesGoToS3(unittest.TestCase):  # the owner, 2026-12-01: "saving a world ... should create a copy in S3"
    def test_saves_and_best_are_synced(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000)
            (folder / "best").mkdir()
            (folder / "best" / "best_00.npz").write_bytes(b"brain")
            aws = FakeAws()
            Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
        sync = lambda part: ["aws", "s3", "sync", str(folder / part), f"{TARGET}/{WORLD}/{part}", "--exclude", "*.tmp",
                             "--profile", "orr-personal", "--only-show-errors"]
        self.assertIn(sync("saves"), aws.commands)
        self.assertIn(sync("best"), aws.commands)
        self.assertIn(f"{TARGET}/{WORLD}/saves/step-0002000.npz", aws.bucket)
        self.assertIn(f"{TARGET}/{WORLD}/best/best_00.npz", aws.bucket)

    def test_a_half_written_save_is_not_sent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000)
            (folder / "saves" / "step-0004000.npz.tmp").write_bytes(b"half")
            aws = FakeAws()
            Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
            self.assertNotIn(f"{TARGET}/{WORLD}/saves/step-0004000.npz.tmp", aws.bucket)
            self.assertIn("step-0004000.npz.tmp", on_disk(folder))  # the world is still writing it

    def test_the_disk_keeps_only_the_newest(self):  # "not even ever be stored on my local machine ... just for caching"
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000, 6000)
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=FakeAws()), clock=LATER)
            uploader.once()
            self.assertEqual(on_disk(folder), ["step-0006000.npz"])
            self.assertEqual(uploader.in_s3(WORLD), {2000, 4000, 6000})

    def test_a_save_s3_does_not_list_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000, 6000)
            aws = FakeAws(fail={"sync"})  # nothing went; S3 has only 2000, from before
            aws.put(f"{TARGET}/{WORLD}/saves/step-0002000.npz")
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER)
            uploader.once()
            self.assertEqual(len(on_disk(folder)), 3)  # a failed sync trims nothing
            aws.fail = set()
            aws.bucket.clear()
            aws.put(f"{TARGET}/{WORLD}/saves/step-0002000.npz")
            uploader.s3.sync = lambda local, key: True  # the sync says it went, but S3 lists only 2000
            uploader.once()
            self.assertEqual(on_disk(folder), ["step-0004000.npz", "step-0006000.npz"])

    def test_a_failed_list_deletes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000)
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=FakeAws(fail={"ls"})), clock=LATER)
            uploader.once()
            self.assertEqual(len(on_disk(folder)), 2)
            self.assertEqual(uploader.in_s3(WORLD), set())

    def test_a_fetched_old_save_is_trimmed_again(self):  # Go back brought 2000 from S3; it is in S3 already
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000)
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=FakeAws()), clock=LATER)
            uploader.once()
            saves(folder, 2000)
            import os
            os.utime(folder / "saves" / "step-0002000.npz", (1, 1))  # fetched files keep S3's (older) time
            uploader.once()
            self.assertEqual(on_disk(folder), ["step-0004000.npz"])

    def test_a_save_less_than_an_hour_on_the_disk_is_kept(self):  # the owner, 2026-12-01: "very simple if the file is
        # less then 1 hour old dont delte it" (a save fetched for Go back is read by the new world first)
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000)
            now = [time.time() + 30 * 60]  # half an hour after the saves came
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=FakeAws()), clock=lambda: now[0])
            uploader.once()
            self.assertEqual(len(on_disk(folder)), 2)
            self.assertEqual(uploader.in_s3(WORLD), {2000, 4000})
            now[0] = time.time() + 61 * 60  # past the hour: the next look deletes it, though nothing changed
            uploader.once()
            self.assertEqual(on_disk(folder), ["step-0004000.npz"])

    def test_send_all_says_whether_everything_went(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000)
            aws = FakeAws()
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER)
            self.assertTrue(uploader.send_all(folder))
            self.assertIn(f"{TARGET}/{WORLD}/world.db", aws.bucket)
            self.assertIn(f"{TARGET}/{WORLD}/saves/step-0002000.npz", aws.bucket)
            aws.fail = {"cp"}
            self.assertFalse(uploader.send_all(folder))


def aged(folder: Path, seconds: float) -> None:
    """Every file of the world written `seconds` ago."""
    when = time.time() - seconds
    for path in folder.rglob("*"):
        if path.is_file():
            os.utime(path, (when, when))


def first_for(commands, world: str) -> int:
    """The place of the first command that sends something of `world`."""
    return next(k for k, c in enumerate(commands) if any(f"/{world}/" in word for word in c))


class TestTheRunningWorldGoesFirst(unittest.TestCase):  # the owner, 2026-12-19: "it should have saved all my sessions"
    def test_the_log_goes_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            saves(a_run(runs), 2000)
            (runs / "server.log").write_text("started\n")
            aws = FakeAws()
            Uploader(runs, S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
        self.assertEqual(aws.commands[0][3], str(runs / "server.log"))

    def test_the_world_written_last_goes_first(self):  # 2026-12-13: an old big world held up the running one
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            old, running = a_run(runs, "20261127-094329-1-learning"), a_run(runs, "20261204-174321-1-learning")
            saves(old, 2000, 4000, 6000)
            saves(running, 2000)
            aged(old, 3600)
            aws = FakeAws()
            Uploader(runs, S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
        self.assertLess(first_for(aws.commands, running.name), first_for(aws.commands, old.name))

    def test_the_newest_save_and_database_go_before_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 2000, 4000, 6000)
            aws = FakeAws()
            Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
        sent = [c[2] + " " + c[4].rsplit("/", 1)[1] for c in aws.commands if c[2] in ("cp", "sync")]
        self.assertEqual(sent[:3], ["cp step-0006000.npz", "cp world.db", "sync saves"])
        self.assertIn(f"{TARGET}/{WORLD}/saves/step-0002000.npz", aws.bucket)  # the rest still goes


class TestS3KeepsFewerOldSaves(unittest.TestCase):  # the owner, 2026-12-01: fewer old saves in S3 ("Yes")
    def test_the_last_20000_steps_and_one_in_each_10000_before(self):
        from src.upload import kept
        self.assertEqual(kept(set(range(2000, 60001, 2000))),
                         {2000, 10000, 20000, 30000, 40000, *range(42000, 60001, 2000)})

    def test_the_first_save_of_each_10000_is_kept_whatever_the_spacing(self):
        from src.upload import kept
        self.assertEqual(kept(set(range(250, 50001, 250))),
                         {250, 10000, 20000, *range(30000, 50001, 250)})

    def test_a_young_world_loses_none(self):
        from src.upload import kept
        self.assertEqual(kept({2000, 4000, 18000, 22000}), {2000, 4000, 18000, 22000})
        self.assertEqual(kept(set()), set())

    def bucket_of(self, aws):
        return {int(key[-11:-4]) for key in aws.bucket if "/saves/" in key}

    def test_the_uploader_removes_the_rest_from_s3(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 60000)
            aws = FakeAws()
            for step in range(2000, 60001, 2000):
                aws.put(f"{TARGET}/{WORLD}/saves/step-{step:07d}.npz")
            uploader = Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER)
            uploader.once()
        thinned = {2000, 10000, 20000, 30000, 40000, *range(42000, 60001, 2000)}
        self.assertEqual(self.bucket_of(aws), thinned)
        self.assertEqual(uploader.in_s3(WORLD), thinned)
        self.assertIn(["aws", "s3", "rm", f"{TARGET}/{WORLD}/saves/step-0004000.npz", "--profile", "orr-personal",
                       "--only-show-errors"], aws.commands)

    def test_a_failed_list_removes_nothing_from_s3(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = a_run(Path(tmp))
            saves(folder, 60000)
            aws = FakeAws(fail={"ls"})
            for step in range(2000, 60001, 2000):
                aws.put(f"{TARGET}/{WORLD}/saves/step-{step:07d}.npz")
            Uploader(Path(tmp), S3(TARGET, "orr-personal", run=aws), clock=LATER).once()
        self.assertEqual(self.bucket_of(aws), set(range(2000, 60001, 2000)))
        self.assertFalse([c for c in aws.commands if c[2] == "rm"])


if __name__ == "__main__":
    unittest.main()
