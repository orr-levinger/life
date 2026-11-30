"""Genes in four categories on every page (the owner, 2026-11-29: "we should start spliting genes into categories brain
body mutations behavior"; "in all the places we show genes"; to the split: "yes")."""
import json
import subprocess
import unittest
from pathlib import Path

from src.evolve import GENE_TILES

PAGE = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")
SPLIT = {
    "Body": {"size", "speed", "stamina", "reserve", "armour", "strike", "healing", "stealth", "gills", "lungs",
             "grass_gut", "meat_gut", "vision_width", "vision_reach", "eye_pixels", "hearing"},
    "Brain": {"neurons", "layers", "learning_speed", "patience", "credit", "caution", "curiosity", "passes"},
    "Behavior": {"fear_of_death", "love_of_babies", "kin", "learns_from_others", "calls"},
    "Mutations": {"mutations", "mutation_size"},
}


def const(name: str) -> str:
    head = f"const {name} = "
    body = PAGE.split(head, 1)[1]
    line = body.split("\n", 1)[0]
    if line.split("//", 1)[0].rstrip().endswith(";"):
        return head + line + "\n"
    end = "\n];" if body.startswith("[") else "\n};"
    return head + body.split(end, 1)[0] + end + "\n"


def function(name: str) -> str:
    return f"function {name}(" + PAGE.split(f"function {name}(", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def node(script: str):
    return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)


class TestTheFourCategories(unittest.TestCase):
    def test_lives_genes_in_the_four(self):
        script = const("LIVE_GROUPS") + const("NOT_GENES") + const("GENE_GROUPS") + const("TILE_GENES") + """
          const genes = GENE_GROUPS;  // the Genes group without the tiles that are not genes (memory)
          console.log(JSON.stringify(genes.map(([part, tiles]) => [part, tiles.map(([key]) => TILE_GENES[key] || key)])));"""
        groups = node(script)
        self.assertEqual([part for part, _ in groups], ["Body", "Brain", "Behavior", "Mutations"])
        self.assertEqual({part: set(genes) for part, genes in groups}, SPLIT)
        self.assertEqual(sorted(g for _, genes in groups for g in genes), sorted(GENE_TILES))  # each once

    def test_each_gene_knows_its_category(self):
        script = const("LIVE_GROUPS") + const("NOT_GENES") + const("GENE_GROUPS") + const("TILE_GENES") + const("RULE_GENE") + function("geneCategory") + """
          console.log(JSON.stringify(["fear", "fear_of_death", "learns", "eye_pixels", "mutation_size", "passes", "neurons",
                                      "calls"].map(geneCategory)));"""
        self.assertEqual(node(script), ["Behavior", "Behavior", "Behavior", "Body", "Mutations", "Brain", "Brain",
                                        "Behavior"])

    def test_every_place_groups_by_them(self):
        for name in ("geneRows", "drawMakeSliders", "drawGenes"):
            self.assertIn("geneCategory(", function(name), name)
        for name in ("speciesCard", "creatureDrawer"):
            lines = function(name)
            for line in ('["body",', '["brain",', '["behavior",', '["mutations",'):
                self.assertIn(line, lines, (name, line))
            for old in ('["feelings",', '["mind",', '["learning",'):
                self.assertNotIn(old, lines, (name, old))


if __name__ == "__main__":
    unittest.main()
