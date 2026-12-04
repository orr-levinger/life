"""The owner's simple scripts for the Mac (2026-11-27: "Give me simple scripts to run ... I will run scripts with maybe
basic variable names"): each one is run with bash, with stand-in `python`, `aws`, `git` and `open` that write down how
they were called; nothing real is installed, sent or pulled."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ("setup", "connect-s3", "start", "update")
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")  # on Windows, Git's bash (not another bash on the PATH)
BASH = str(GIT_BASH) if sys.platform == "win32" else shutil.which("bash")


def stand_in(folder: Path, name: str) -> None:
    """A command that writes its name and words to calls.txt and succeeds."""
    path = folder / name
    path.write_text(f'#!/bin/bash\necho "{name} $*" >> "$CALLS"\n', newline="\n")
    path.chmod(0o755)


class TestScripts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.life, fake = Path(self.tmp.name) / "life", Path(self.tmp.name) / "fake"
        self.life.mkdir()
        fake.mkdir()
        for name in SCRIPTS:
            shutil.copy(ROOT / name, self.life / name)
        for name in ("python", "python3.12", "aws", "git", "open"):
            stand_in(fake, name)
        self.fake = fake
        (self.life / "requirements.txt").write_text("numpy==2.1.3\n", newline="\n")
        self.calls = Path(self.tmp.name) / "calls.txt"
        self.env = {**os.environ, "CALLS": str(self.calls), "FAKE": str(fake)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, *words):
        first = 'export PATH="$(cd "$FAKE" && pwd):$PATH"; exec bash "$0" "$@"'  # the stand-ins before every other
        done = subprocess.run([BASH, "-c", first, str(self.life / words[0]), *words[1:]], env=self.env,
                              capture_output=True, text=True, timeout=30)
        said = self.calls.read_text().splitlines() if self.calls.exists() else []
        return done, said

    def a_venv(self):
        (self.life / ".venv" / "bin").mkdir(parents=True)
        (self.life / ".venv" / "bin" / "activate").write_text("", newline="\n")  # a .venv that changes nothing

    def test_connect_saves_and_checks_the_bucket(self):
        done, said = self.run_script("connect-s3", "my-bucket")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(said, ["aws s3 ls s3://my-bucket --profile orr-personal"])
        self.assertEqual((self.life / ".life-bucket").read_text().strip(), "my-bucket")
        self.assertIn("connected", done.stdout)

    def test_start_reports_to_the_saved_bucket(self):
        self.a_venv()
        (self.life / ".life-bucket").write_text("my-bucket\n")
        done, said = self.run_script("start")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("python -m src.viewer --report-to s3://my-bucket/mac", said)

    def test_start_without_a_bucket(self):
        self.a_venv()
        done, said = self.run_script("start")
        self.assertIn("python -m src.viewer", said)
        self.assertFalse(any("--report-to" in line for line in said))

    def test_start_brings_the_computer_up_to_date(self):
        """The owner, 2026-12-04: "Start should always migrate the local env to work with latest master!" """
        self.a_venv()
        done, said = self.run_script("start")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        python = [line for line in said if line.startswith("python ")]
        self.assertEqual(python, ["python -m pip install -r requirements.txt", "python -m src.convert_to_db --runs runs",
                                  "python -m src.viewer"])
        self.assertEqual((self.life / ".venv" / "requirements.txt").read_text(), "numpy==2.1.3\n")
        done, said = self.run_script("start")  # again, nothing new to install
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        again = [line for line in said[len(python):] if line.startswith("python ")]
        self.assertEqual(again, ["python -m src.convert_to_db --runs runs", "python -m src.viewer"])

    def test_start_without_a_venv_sets_it_up(self):
        (self.fake / "python3.12").write_text(  # python3.12 -m venv makes the .venv, with its own pip
            '#!/bin/bash\necho "python3.12 $*" >> "$CALLS"\nmkdir -p .venv/bin && : > .venv/bin/activate\n'
            "printf '#!/bin/bash\\necho \"pip $*\" >> \"$CALLS\"\\n' > .venv/bin/pip && chmod +x .venv/bin/pip\n",
            newline="\n")
        done, said = self.run_script("start")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(said[0], "python3.12 -m venv .venv")
        self.assertEqual([line for line in said if line.startswith("python ")][-1], "python -m src.viewer")

    def test_start_stops_when_the_converter_fails(self):
        self.a_venv()
        (self.fake / "python").write_text(
            '#!/bin/bash\necho "python $*" >> "$CALLS"\ncase "$*" in *src.convert_to_db*) exit 1;; esac\n', newline="\n")
        done, said = self.run_script("start")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("start stopped", done.stdout)
        self.assertFalse(any("src.viewer" in line for line in said))

    def test_update_pulls(self):
        done, said = self.run_script("update")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(said, ["git pull origin evolve-from-scratch"])
        self.assertIn("Update code", done.stdout)

    def test_setup_makes_the_venv(self):
        (self.life / ".venv" / "bin").mkdir(parents=True)
        stand_in(self.life / ".venv" / "bin", "pip")  # the .venv's own pip, as python3.12 -m venv makes it
        done, said = self.run_script("setup")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(said, ["python3.12 -m venv .venv", "pip install -r requirements.txt"])
        self.assertEqual((self.life / ".venv" / "requirements.txt").read_text(), "numpy==2.1.3\n")  # what it installed


if __name__ == "__main__":
    unittest.main()
