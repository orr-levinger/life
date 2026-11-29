"""Pick a save from any chart (the owner, 2026-11-29: "clicking at a chart should find the enwarest saved moment and allow
me to jum to it"), a running world's or an ended one's."""
import json
import subprocess
import unittest
from pathlib import Path

PAGE = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")


def function(name: str) -> str:
    return f"function {name}(" + PAGE.split(f"function {name}(", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


class TestTheNearestSave(unittest.TestCase):
    def test_nearest_either_side(self):
        script = function("nearestSave") + """
          const s = [2000, 4000, 6000];
          console.log(JSON.stringify([nearestSave(s, 4900), nearestSave(s, 5100), nearestSave(s, 5000), nearestSave(s, 9000),
                                      nearestSave(s, 100), nearestSave([], 3000)]));"""
        out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(out, [4000, 6000, 4000, 6000, 2000, None])

    def test_any_world_takes_clicks(self):
        draw = function("drawPanel")
        self.assertIn("pickStep(", draw)
        self.assertNotIn('if (world.status === "running") {\n    svg.addEventListener("click"', draw)
        self.assertIn("bar.append(goBackBox());", function("chartBar"))
        self.assertNotIn("if (live) bar.append(goBackBox());", PAGE)

    def test_go_on_from_it(self):
        box = function("goBackBox")
        self.assertIn("nearestSave(", box)
        self.assertIn("back_to", box)  # a running world: it saves, stops, and goes on from there
        self.assertIn('send("/start", { from:', box)  # an ended world: a new world from that save


if __name__ == "__main__":
    unittest.main()
