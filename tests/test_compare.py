import tempfile
import unittest
from pathlib import Path

from src.compare import compare, format_table
from src.worlddb import WorldDb
from tests.test_check_proof import ROWS, brain_rows, write


def run_folder(root: Path, name: str, rows, seconds=None) -> Path:
    """A world with `rows` and, once ended, the `seconds` it took (its database: src/worlddb.py)."""
    folder = write(root, name, rows)
    with WorldDb(folder) as db:
        db.set_run({"seed": 1, "kind": "learning", "steps": None, "started": "2026-12-02T10:00:00"})
        db.set_seconds(seconds)
    return folder


class TestCompare(unittest.TestCase):
    def test_one_row_per_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = compare({
                "learning": [run_folder(root, "1-learning", brain_rows())],
                "instinct": [run_folder(root, "1-instinct", brain_rows())],
            })
        self.assertEqual([row["name"] for row in table], ["learning", "instinct"])

    def test_means_over_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = compare({"learning": [
                run_folder(root, "1", brain_rows(intelligence=2.0, wanderers=0.5, toward=0.8, flee=0.9, level_end=30,
                                                 generation_end=40), seconds=120),
                run_folder(root, "2", brain_rows(intelligence=1.0, wanderers=0.7, toward=0.6, flee=0.7,
                                                 hunters_at=ROWS, level_end=10, generation_end=20), seconds=240),
            ]})
        row = table[0]
        self.assertEqual(row["seeds"], 2)
        self.assertAlmostEqual(row["intelligence"], 1.5)
        self.assertAlmostEqual(row["wanderers"], 0.6)
        self.assertAlmostEqual(row["toward_food"], 0.7)
        self.assertAlmostEqual(row["flee"], 0.9)  # only the seed that lived with hunters has a flee score
        self.assertAlmostEqual(row["level"], 20.0)
        self.assertAlmostEqual(row["generation"], 30.0)
        self.assertAlmostEqual(row["minutes"], 3.0)

    def test_missing_values_show_dash(self):
        rows = brain_rows(hunters_at=ROWS)
        for r in rows:
            r["intelligence"] = r["wanderers"] = None
        with tempfile.TemporaryDirectory() as tmp:
            table = compare({"learning": [run_folder(Path(tmp), "1-learning", rows)]})
        row = table[0]
        self.assertIsNone(row["intelligence"])
        self.assertIsNone(row["wanderers"])
        self.assertIsNone(row["flee"])
        self.assertIsNone(row["minutes"])
        cells = [cell.strip() for cell in format_table(table).splitlines()[-1].split("|")]
        self.assertEqual(cells[0], "learning")
        self.assertEqual(cells.count("-"), 4)


if __name__ == "__main__":
    unittest.main()
