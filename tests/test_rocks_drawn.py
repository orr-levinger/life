"""Rocks drawn where they block (the owner, 2026-12-02: "the creature cant pass this narrow corodor.. he should be able
to"; "Fix the drawing"): `makeTerrain` in src/static/planet.js, run in node, draws each rock's foot on its circle and no
part of it past its circle."""
import json
import math
import subprocess
import unittest

from tests.test_look import HOOKS

R = 100.0
ANGLE = 1.2 / R  # the second cap, 1.2 away along the ground from the first
CAPS = [[0.0, 1.0, 0.0, 1.0], [math.sin(ANGLE), math.cos(ANGLE), 0.0, 0.8]]


def rock_points(caps):
    """The drawn rock's points (its mesh's vertices), for a terrain of one rock of `caps` on a ball of radius R."""
    terrain = {"obstacles": [{"kind": "rock", "caps": caps}], "trees": []}
    script = f"""
      import {{ register }} from "node:module";
      register("data:text/javascript," + encodeURIComponent({json.dumps(HOOKS)}));
      const {{ makeTerrain }} = await import("/static/planet.js");
      const group = makeTerrain({json.dumps(terrain)}, {R});
      const mesh = group.children[0];
      mesh.updateMatrixWorld(true);
      const pos = mesh.geometry.attributes.position, out = [];
      for (let i = 0; i < pos.count; i++) out.push([pos.getX(i), pos.getY(i), pos.getZ(i)]);
      process.stdout.write(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return json.loads(done.stdout)


def arc_to(point, cap):
    """The distance along the ground from below `point` to the centre of `cap`."""
    n = math.sqrt(sum(c * c for c in point))
    dot = sum(a * b for a, b in zip(point, cap[:3])) / n
    return R * math.acos(max(-1.0, min(1.0, dot)))


class TestRocksDrawnWhereTheyBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = rock_points(CAPS)

    def test_no_part_is_past_its_circle(self):
        worst = max(min(arc_to(p, c) / c[3] for c in CAPS) for p in self.points)
        self.assertLessEqual(worst, 1.01)

    def test_the_foot_is_on_the_circle(self):
        foot = [p for p in self.points if math.sqrt(sum(c * c for c in p)) - R <= 0]
        self.assertGreaterEqual(len(foot), 12)
        off = [min(abs(arc_to(p, c) - c[3]) / c[3] for c in CAPS) for p in foot]
        self.assertLessEqual(max(off), 0.01)

    def test_rocks_stay_bumpy(self):
        self.assertNotEqual(rock_points(CAPS[::-1]), self.points)


if __name__ == "__main__":
    unittest.main()
