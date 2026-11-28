"""The same world, step by step, as recorded from the code of 2026-11-28 (tests/same_world.py): a change meant only to
make a step faster changes nothing a creature senses, perceives, is taught or does."""
import unittest

import numpy as np

from tests.same_world import RECORDING, run


class TestSameWorld(unittest.TestCase):
    def test_it_is_the_same_world(self):
        recorded = np.load(RECORDING)
        now = run()
        self.assertEqual(sorted(now), sorted(recorded.files))
        for name in recorded.files:
            self.assertEqual(now[name].shape, recorded[name].shape, name)
            np.testing.assert_allclose(now[name], recorded[name], rtol=0, atol=1e-9, err_msg=name)


if __name__ == "__main__":
    unittest.main()
