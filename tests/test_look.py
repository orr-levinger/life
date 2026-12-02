"""The creatures' look: dinosaurs from the genes (the owner, 2026-11-30: "mostly actually dinosaurs has the best kind of
general shape ... sea dinosaurs, land dinosaurs, predator herbivores, and dinosaurs with armor"; "make each gene control
what would make this specific dinosaur"). Node builds bodies with src/static/beasts.js and the three.js in src/static."""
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
# a plain creature: every gene low in its range; each body below differs from it in one or a few genes
PLAIN = {"size": 2, "speed": 0.3, "stamina": 0.2, "reserve": 0.3, "armour": 0, "strike": 0, "stealth": 0, "gills": 0,
         "lungs": 0.3, "meat_gut": 0.2, "grass_gut": 0.3, "vision_width": 50, "vision_reach": 8, "eye_pixels": 2, "hearing": 0.3,
         "neurons": 20, "layers": 1, "fear_of_death": 2, "love_of_babies": 2, "kin": 0.05, "learns_from_others": 0.05, "calls": 0,
         "learning_speed": 1e-4, "mutations": 1, "mutation_size": 0.02, "healing": 0}
TYPES = ["T. rex", "Raptor", "Spinosaurus", "Sauropod", "Ankylosaurus", "Stegosaurus", "Triceratops", "Parasaurolophus",
         "Pachycephalosaurus", "Mosasaur", "Plesiosaur", "Shark", "Grazing fish", "Sea turtle", "Alligator", "Hippo", "Wolf",
         "Big cat", "Elephant", "Rhino", "Deer", "Bear"]  # src/static/animal_types.js
SHOWN = {  # each gene the body shows: a low and a high value (the world's own ranges)
    "size": (0.5, 20),
    "speed": (0, 1), "stamina": (0, 1), "reserve": (0, 1), "armour": (0, 1), "strike": (0, 1), "stealth": (0, 1),
    "gills": (0, 1), "lungs": (0, 1), "meat_gut": (0, 1), "grass_gut": (0, 1), "vision_width": (30, 120),
    "vision_reach": (1, 30), "eye_pixels": (1, 16), "hearing": (0, 4), "neurons": (8, 64), "layers": (1, 3),
    "fear_of_death": (0.1, 30), "love_of_babies": (0.1, 30), "kin": (0, 1), "learns_from_others": (0.01, 1),
    "calls": (0, 10), "learning_speed": (1e-5, 1e-2), "mutations": (1, 13), "mutation_size": (0.01, 0.2), "healing": (0, 1),
}


def bodies(creatures, types=False):
    """Each creature's body (beasts.js `bodyOf`), or with `types` each named animal type's body on its own genes
    (src/static/animal_types.js: `genesOf(PLAIN)` with the type's point and named genes on top), summed up: its type, meshes, triangles, whether colours ride on its
    corners, and a fingerprint of its shape and colours."""
    script = f"""
      import {{ register }} from "node:module";
      register("data:text/javascript," + encodeURIComponent({json.dumps(HOOKS)}));
      const {{ bodyOf, beastModel, genesOf }} = await import("/static/beasts.js");
      const {{ TYPES }} = await import("/static/animal_types.js");
      const THREE = await import("three");
      const plain = genesOf({json.dumps(PLAIN)}), types = {json.dumps(types)};
      const make = (c) => (types ? beastModel({{ ...plain, big: 0, ...TYPES.find((t) => t.name === c).point, ...TYPES.find((t) => t.name === c).named }}) : bodyOf(c));
      const out = {json.dumps(creatures)}.map((c) => {{
        const started = performance.now(), body = make(c), ms = performance.now() - started, meshes = [];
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
        return {{ type: body.userData.type, meshes: meshes.length, tall: size.y / size.x, wide: size.z / size.x, opaque: meshes.filter((m) => !m.material.transparent).length,
                  triangles, colours, ms, print: Math.round(print * 1000) }};
      }});
      console.log(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return json.loads(done.stdout)


class TestDinosaurs(unittest.TestCase):
    def test_each_type_draws_as_itself(self):
        got = bodies(TYPES, types=True)
        self.assertEqual([b["type"] for b in got], TYPES)
        self.assertEqual(len({b["print"] for b in got}), len(TYPES))

    def test_every_gene_changes_the_body(self):
        cases = [(gene, {**PLAIN, gene: low}, {**PLAIN, gene: high}) for gene, (low, high) in SHOWN.items()]
        got = bodies([c for _, low, high in cases for c in (low, high)])
        for k, (gene, _, _) in enumerate(cases):
            self.assertNotEqual(got[2 * k]["print"], got[2 * k + 1]["print"], gene)


def checks(count, seed=1):
    """`count` random genomes (every gene drawn across its world range, `SHOWN`) and then each type's genes, each built at
    a coarse skin: the body's `checks` (src/static/beasts.js), with the genes that made it."""
    script = f"""
      import {{ register }} from "node:module";
      register("data:text/javascript," + encodeURIComponent({json.dumps(HOOKS)}));
      const {{ beastModel, genesOf }} = await import("/static/beasts.js");
      const {{ TYPES }} = await import("/static/animal_types.js");
      let s = {seed};
      const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
      const shown = {json.dumps(SHOWN)}, plain = {json.dumps(PLAIN)}, out = [];
      for (let i = 0; i < {count}; i++) {{
        const c = {{ ...plain }};
        for (const [k, [lo, hi]] of Object.entries(shown)) c[k] = lo + (hi - lo) * rnd();
        out.push({{ genes: c, checks: beastModel(genesOf(c), 8000).userData.checks }});
      }}
      for (const t of TYPES) {{
        const g = {{ ...genesOf(plain), big: 0, ...t.point, ...t.named }};
        out.push({{ genes: t.name, checks: beastModel(g, 8000).userData.checks }});
      }}
      console.log(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return json.loads(done.stdout)


class TestSoundBodies(unittest.TestCase):  # the owner, 2026-12-02: "We should always like make sure that the shape is biologically sound"
    def test_any_genes_make_a_sound_body(self):
        broken = []
        for body in checks(200):
            c = body.get("checks") or {}
            problems = [name for name, bad in (("an eye sunk", not c.get("eyes", 9) <= 0.5), ("below the ground", not c.get("lowest", -9) >= -0.02),
                                               ("a foot in the air", not c.get("feet", 9) <= 0.1), ("the head on the ground", not c.get("head", -9) >= 0)) if bad]
            if problems:
                broken.append((problems, c, body["genes"]))
        self.assertEqual(broken[:5], [], f"{len(broken)} of {200 + 22} bodies are not sound")


class TestOneBodyIsCheap(unittest.TestCase):
    def test_one_coloured_geometry_built_fast(self):
        got = bodies(TYPES, types=True)
        for body in got:
            self.assertTrue(body["colours"], body)  # its colours on its corners: one material for all
            self.assertEqual(body["opaque"], 1, body)
            self.assertLessEqual(body["meshes"], 2, body)  # and one see-through part at most (wings of skin)
            self.assertLess(body["ms"], 1500, body)


if __name__ == "__main__":
    unittest.main()
