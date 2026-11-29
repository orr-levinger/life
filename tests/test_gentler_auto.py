"""A gentler Auto (the owner, 2026-11-29: "the nudges are too strong"; "Fix it yes"): a smaller alpha, one nudge per 50
creatures away, at most 2 a look, the trend over 3,000 steps."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dial import Dial, step_for
from src.rules import starting_rules
from src.saves import load_world, save_world
from tests.helpers import make_world, populate

OLD = {"auto_per_creatures": 8.0, "auto_max_nudges": 4.0, "auto_measure": 1000.0}


class TestTheSmallerAlpha(unittest.TestCase):
    def test_the_starting_values(self):
        rules = starting_rules()
        self.assertEqual([rules[k] for k in OLD], [50.0, 2.0, 3000.0])

    def test_a_little_when_close_a_lot_when_far(self):
        rules = starting_rules()  # target 480
        self.assertEqual([step_for(alive, 0.0, 0.0, 0, rules) for alive in (590, 530, 500, 370)], [2, 1, 0, -2])


class TestASaveOfBefore(unittest.TestCase):
    def saved_with(self, rules):
        w = make_world(seed=5)
        populate(w, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, w, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            about = json.loads(str(arrays["about"]))
            about["rules"].update(rules)
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            loaded, _, _ = load_world(path, learner_seed=0)
        return loaded.rules

    def test_the_old_starting_values_move(self):
        rules = self.saved_with(OLD)
        self.assertEqual([rules[k] for k in OLD], [50.0, 2.0, 3000.0])

    def test_a_value_the_owner_set_is_kept(self):
        rules = self.saved_with({**OLD, "auto_per_creatures": 12.0})
        self.assertEqual([rules[k] for k in OLD], [12.0, 4.0, 1000.0])  # the owner tuned Auto: all three kept


if __name__ == "__main__":
    unittest.main()
