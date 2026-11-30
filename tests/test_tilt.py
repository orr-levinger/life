"""Tilt the camera in Live (the owner, 2026-11-30: "if I take it all the way up, it's fully 90 degrees from Earth, and
full down, it's like I can be walking on the Earth"): `tiltedEye` in src/static/planet.js, run in node."""
import json
import subprocess
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
PLANET = (SRC / "static" / "planet.js").read_text(encoding="utf-8")
PAGE = (SRC / "viewer.html").read_text(encoding="utf-8")
THREE = (SRC / "static" / "three.module.min.js").as_uri()


def eye(tilt, height=10.0, eye_height=0.4):
    """The eye and the point it looks at, for a ground point at (0, 20, 0) (up: +y), the screen's bottom toward +z."""
    body = PLANET.split("export function tiltedEye(", 1)[1].split("\n}\n", 1)[0]
    script = f"""
      const THREE = await import({json.dumps(THREE)});
      function tiltedEye({body}
      }}
      const r = tiltedEye(new THREE.Vector3(0, 20, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), {height}, {tilt}, {eye_height});
      console.log(JSON.stringify({{ eye: r.eye.toArray(), look: r.look.toArray() }}));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-1500:])
    return json.loads(done.stdout)


class TestTheEye(unittest.TestCase):
    def test_straight_down_at_90(self):  # today's view
        got = eye(90)
        for a, b in zip(got["eye"], [0, 30, 0]):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(got["look"], [0, 20, 0]):
            self.assertAlmostEqual(a, b, places=5)

    def test_on_the_ground_at_0(self):  # walking among them, looking along the ground
        got = eye(0)
        self.assertAlmostEqual(got["eye"][1], 20.4, places=5)  # at eye height above the ground
        self.assertAlmostEqual(got["look"][1], got["eye"][1], places=5)  # looking level

    def test_the_angle_is_the_tilt(self):
        import math
        got = eye(45)
        dy, dz = got["eye"][1] - got["look"][1], got["eye"][2] - got["look"][2]
        self.assertAlmostEqual(math.degrees(math.atan2(dy, dz)), 45, places=4)


class TestThePage(unittest.TestCase):
    def test_a_tilt_slider_beside_the_zoom(self):
        self.assertIn('<input id="tilt" type="range" min="0" max="90" step="1" value="90"', PAGE)
        self.assertIn("Planet.tilt(", PAGE)
        self.assertIn("export function tilt(", PLANET)

    def test_rays_come_from_the_drawing_camera(self):  # a click picks what is seen
        self.assertIn("ray.setFromCamera(mouse, state.camera)", PLANET)
        self.assertIn("new OrbitControls(rig,", PLANET)  # the controls turn a hidden rig; the drawing camera follows it


if __name__ == "__main__":
    unittest.main()
