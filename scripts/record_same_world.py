"""Writes the recording of the fixed small world (tests/same_world.py) from today's code: run it once, before a change
that must change nothing, and commit the recording."""
from pathlib import Path

import numpy as np

from tests.same_world import RECORDING, run


def main() -> None:
    path = Path(RECORDING)
    path.parent.mkdir(parents=True, exist_ok=True)
    recording = run()
    np.savez_compressed(path, **recording)
    print(f"recorded {len(recording)} arrays to {path}")


if __name__ == "__main__":
    main()
