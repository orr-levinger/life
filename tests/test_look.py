"""The creatures' look (the owner, 2026-11-30: "more craziness more alien like, think the distance between octopus, fish
and dog they look totally different; use more genes to control more variety of look"): node builds bodies with
src/static/beasts.js and the three.js copy in src/static."""
import json
import subprocess
import unittest
from pathlib import Path

STATIC = (Path(__file__).resolve().parent.parent / "src" / "static").as_uri()
HOOKS = f"""
export async function resolve(specifier, context, next) {{
  if (specifier === "three") return {{ url: "{STATIC}/three.module.min.js", shortCircuit: true }};
  if (specifier.startsWith("/static/")) return {{ url: "{STATIC}" + specifier.slice(7), shortCircuit: true }};
  return next(specifier, context);
}}"""
# a dog-like land animal; every other body differs from it in a few genes
DOG = {"size": 2, "speed": 0.6, "stamina": 0.2, "reserve": 0.4, "armour": 0, "strike": 0.3, "stealth": 0.1, "gills": 0,
       "lungs": 1, "meat_gut": 0.7, "grass_gut": 0.3, "vision_width": 50, "vision_reach": 15, "eye_pixels": 5, "hearing": 3.2,
       "neurons": 70, "layers": 2, "fear_of_death": 9, "love_of_babies": 9, "kin": 0.2, "learns_from_others": 0.2, "calls": 4,
       "learning_speed": 3e-4}
WATER = {"gills": 1, "lungs": 0}
SWIMMERS = {
    "octopus": {**WATER, "neurons": 182, "layers": 3, "speed": 0.9},
    "jellyfish": {**WATER, "neurons": 120, "layers": 3, "speed": 0.1},
    "pufferfish": {**WATER, "reserve": 0.9, "neurons": 30},
    "eel": {**WATER, "stamina": 0.9, "neurons": 30},
    "ray": {**WATER, "stealth": 0.8, "neurons": 30},
    "fish": {**WATER, "neurons": 30},
}
SHOWN = {  # each gene the body shows: a low and a high value (the world's own ranges)
    "speed": (0, 1), "stamina": (0, 1), "reserve": (0, 1), "armour": (0, 1), "strike": (0, 1), "stealth": (0, 1),
    "gills": (0, 1), "lungs": (0, 1), "meat_gut": (0, 1), "grass_gut": (0, 1), "vision_width": (30, 120),
    "vision_reach": (1, 30), "eye_pixels": (1, 16), "hearing": (0, 4), "neurons": (8, 64), "layers": (1, 3),
    "fear_of_death": (0.1, 30), "love_of_babies": (0.1, 30), "kin": (0, 1), "learns_from_others": (0.01, 1),
    "calls": (0, 10), "learning_speed": (1e-5, 1e-2),
}


def bodies(creatures):
    """Each creature's body (beasts.js `bodyOf`), summed up: its plan, meshes, triangles, whether colours ride on its
    corners, and a fingerprint of its shape and colours."""
    script = f"""
      import {{ register }} from "node:module";
      register("data:text/javascript," + encodeURIComponent({json.dumps(HOOKS)}));
      const {{ bodyOf }} = await import("/static/beasts.js");
      const THREE = await import("three");
      const out = {json.dumps(creatures)}.map((c) => {{
        const body = bodyOf(c), meshes = [];
        body.traverse((o) => {{ if (o.isMesh) meshes.push(o); }});
        let triangles = 0, print = 0, colours = true;
        for (const m of meshes) {{
          const pos = m.geometry.attributes.position, col = m.geometry.attributes.color;
          triangles += (m.geometry.index ? m.geometry.index.count : pos.count) / 3;
          colours = colours && !!col && m.material.vertexColors;
          for (let i = 0; i < pos.count; i++) print += Math.abs(pos.getX(i)) + 2 * Math.abs(pos.getY(i)) + 3 * Math.abs(pos.getZ(i))
            + (col ? col.getX(i) + 2 * col.getY(i) + 3 * col.getZ(i) : 0);
        }}
        const size = new THREE.Box3().setFromObject(body).getSize(new THREE.Vector3());
        return {{ plan: body.userData.plan, meshes: meshes.length, tall: size.y / size.x, wide: size.z / size.x, opaque: meshes.filter((m) => !m.material.transparent).length,
                  triangles, colours, print: Math.round(print * 1000) }};
      }});
      console.log(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return json.loads(done.stdout)


class TestTotallyDifferentAnimals(unittest.TestCase):
    def test_the_water_animals_are_six_kinds(self):
        got = bodies([{**DOG, **genes} for genes in SWIMMERS.values()])
        self.assertEqual([b["plan"] for b in got], list(SWIMMERS))

    def test_land_animals_differ_in_their_build(self):
        got = bodies([DOG, {**DOG, "stamina": 1, "speed": 0}, {**DOG, "armour": 1, "strike": 1},
                      {**DOG, "learns_from_others": 1}])
        self.assertEqual({b["plan"] for b in got}, {"land"})
        self.assertEqual(len({b["print"] for b in got}), 4)
        for shape in ("tall", "wide"):  # their outlines differ: not one body nudged
            self.assertGreater(max(b[shape] for b in got) / min(b[shape] for b in got), 1.3, shape)

    def test_every_shown_gene_changes_the_body(self):
        cases = [(gene, {**DOG, gene: low}, {**DOG, gene: high}) for gene, (low, high) in SHOWN.items()]
        got = bodies([c for _, low, high in cases for c in (low, high)])
        for k, (gene, _, _) in enumerate(cases):
            self.assertNotEqual(got[2 * k]["print"], got[2 * k + 1]["print"], gene)

    def test_fear_and_love_show_across_their_usual_range(self):  # 0.1-30, not a hundredth each
        got = bodies([{**DOG, "fear_of_death": 2}, {**DOG, "fear_of_death": 15}, {**DOG, "love_of_babies": 2},
                      {**DOG, "love_of_babies": 15}])
        self.assertNotEqual(got[0]["print"], got[1]["print"])
        self.assertNotEqual(got[2]["print"], got[3]["print"])


class TestOneBodyIsCheap(unittest.TestCase):
    def test_a_body_is_one_coloured_geometry_and_at_most_one_see_through(self):
        got = bodies([DOG, {**DOG, "stealth": 0.9}, *({**DOG, **genes} for genes in SWIMMERS.values())])
        for body in got:
            self.assertTrue(body["colours"], body)  # its colours on its corners: one material for all
            self.assertEqual(body["opaque"], 1, body)
            self.assertLessEqual(body["meshes"], 2, body)
            self.assertLess(body["triangles"], 6000, body)


if __name__ == "__main__":
    unittest.main()
