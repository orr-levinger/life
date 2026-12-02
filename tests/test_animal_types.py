"""Animal types from the genes (the owner, 2026-12-02: "whoever have the genes of T-Rex should look like a T-Rex";
"Every gene should have an effect on the look"; docs/superpowers/specs/2026-12-02-animal-types-design.md):
src/static/animal_types.js, run in node; a type's test creature is `genesOf(PLAIN)` (src/static/beasts.js) with the
type's point and named genes on top."""
import json
import subprocess
import unittest
from pathlib import Path

from tests.test_look import PLAIN

STATIC = Path(__file__).resolve().parent.parent / "src" / "static"
BEASTS = (STATIC / "beasts.js").read_text(encoding="utf-8")
GENES_OF = "function genesOf(" + BEASTS.split("function genesOf(", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
HELPERS = BEASTS.split("const clamp01", 1)[1].split("\n", 2)
HELPERS = "const clamp01" + HELPERS[0] + "\n" + HELPERS[1] + "\n"  # clamp01 and share, which genesOf uses


def run(body):
    """`body` run in node with `TYPES`, `BODY_GENES`, `weights`, `shapeOf` and `genesOf`, its `out` printed."""
    script = f"""
      const {{ TYPES, BODY_GENES, weights, shapeOf }} = await import({json.dumps((STATIC / "animal_types.js").as_uri())});
      {HELPERS}
      {GENES_OF}
      const PLAIN = genesOf({json.dumps(PLAIN)});
      const typeGenes = (t) => ({{ ...PLAIN, big: 0, ...t.point, ...t.named }});
      let out;
      {body}
      process.stdout.write(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return json.loads(done.stdout)


class TestTypes(unittest.TestCase):
    def test_each_type_is_heaviest_on_its_own_genes(self):
        got = run("out = TYPES.map((t) => [t.name, weights(typeGenes(t)).reduce((a, b) => (b.w > a.w ? b : a)).name]);")
        self.assertEqual(len(got), 22)
        for name, heaviest in got:
            self.assertEqual(heaviest, name)

    def test_weights_add_to_one(self):
        got = run("""const all = (v) => Object.fromEntries(Object.keys(PLAIN).concat(BODY_GENES).map((k) => [k, v]));
          out = [...TYPES.map(typeGenes), all(0), all(1)].map((g) => weights(g).reduce((a, b) => a + b.w, 0));""")
        for total in got:
            self.assertAlmostEqual(total, 1.0, delta=1e-9)

    def test_every_gene_moves_the_shape(self):
        got = run("""const genes = [...new Set([...Object.keys(PLAIN), ...BODY_GENES])].filter((k) => k !== "size");
          out = genes.map((k) => [k, JSON.stringify(shapeOf({ ...PLAIN, big: 0.5, [k]: 0 })) !== JSON.stringify(shapeOf({ ...PLAIN, big: 0.5, [k]: 1 }))]);""")
        self.assertGreaterEqual(len(got), 26)
        for gene, moved in got:
            self.assertTrue(moved, gene)

    def test_the_blend_is_smooth(self):
        got = run("""out = 0;
          for (const t of TYPES) for (const k of BODY_GENES) {
            const g = typeGenes(t), a = shapeOf(g), b = shapeOf({ ...g, [k]: Math.min(1, g[k] + 0.01) });
            for (const n of Object.keys(a)) out = Math.max(out, Math.abs(a[n] - b[n]));
          }""")
        self.assertLessEqual(got, 0.1)


if __name__ == "__main__":
    unittest.main()
