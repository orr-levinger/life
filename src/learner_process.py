"""Training in its own process (the owner, 2026-11-30: "do the learning and training ... in another process so we can
parallelize it, and then the weight may be updated out of sync or later, but at least it will improve performance").

`LearnerApart` is what the world holds when its rule `learn_apart` is 1: a `Learner` in the world's process chooses and
keeps each creature's steps, as always; a worker process holds a second `Learner` that only trains. Births, deaths and
the owner's edits go to the worker in order with every full stretch; trained weights come back with the generation of
the creature they were trained for, and the world takes in whatever has arrived at each update without waiting. A save
waits for the worker, so it is whole.
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import queue
from typing import Dict, List, Mapping, Optional

import numpy as np

from .learner import Learner, NetWeights
from .rules import STUDY_GENES

STOP_WAIT = 30.0  # seconds the worker gets to end before it is ended
LOG = logging.getLogger(__name__)


def core_split(cores: int) -> tuple:
    """The box's cores, half for the world and half for its training (the owner, 2026-11-30: "Split the cores"): the
    world gets the odd one; each at least one."""
    world = max(1, (cores + 1) // 2)
    return world, max(1, cores - world)


def _use_threads(threads: int) -> None:
    """This process's TensorFlow uses `threads` for its math (set before TensorFlow starts); a process where it has
    already started (a second learner, a test) keeps its own, and says so."""
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError as started:
        LOG.info("TensorFlow had already started here: it keeps its threads (%s)", started)


def _work(slots: int, seed: int, memory: int, inbox, outbox) -> None:
    """The worker: trains what the world sends, in the order it was sent, on its share of the cores."""
    _use_threads(core_split(os.cpu_count() or 1)[1])
    learner = Learner(slots, seed, memory)
    while True:
        kind, *rest = inbox.get()
        if kind == "stop":
            return
        if kind == "allocate":
            weights, lr, study, slot = rest
            got = learner.allocate(weights, lr, study)
            if got != slot:
                raise RuntimeError(f"the worker's slots went out of step: {got} for {slot}")
        elif kind == "release":
            learner.release(*rest)
        elif kind == "reshape":
            learner.reshape(*rest)
        elif kind == "set_lr":
            learner.set_lr(*rest)
        elif kind == "set_gene":
            learner.set_gene(*rest)
        elif kind == "train":
            batch, rules = rest
            learner.rules = dict(rules)
            trained = learner.train(batch)
            if trained:
                at = [batch["slots"].index(slot) for slot in trained]
                outbox.put(("weights", trained, batch["generations"][at], learner.weights_of(trained)))
        elif kind == "state":
            outbox.put(("state", learner.state()))
        elif kind == "load":
            learner.load_state(*rest)
        else:
            raise ValueError(f"the worker does not know {kind!r}")


class LearnerApart:
    """The world's learner with its training in a worker process (the same calls the world makes on a `Learner`). The
    notebooks are kept here, where the brains act; each stretch carries the one it started from."""

    def __init__(self, slots: int, seed: int, memory: int = 0) -> None:
        self.slots = slots
        self.memory = memory
        _use_threads(core_split(os.cpu_count() or 1)[0])  # the world's share of the cores (its worker takes the rest)
        self._local = Learner(slots, seed, memory)  # choosing and the creatures' steps, here
        context = multiprocessing.get_context("spawn")
        self._inbox, self._outbox = context.Queue(), context.Queue()
        self._worker = context.Process(target=_work, args=(slots, seed, memory, self._inbox, self._outbox), daemon=True)
        self._worker.start()

    # the world's rules: its numbers (each batch carries them to the worker)
    @property
    def rules(self) -> Dict[str, float]:
        return self._local.rules

    @rules.setter
    def rules(self, rules: Dict[str, float]) -> None:
        self._local.rules = rules

    # choosing and the creatures' steps: here
    def act(self, *args, **kwargs):
        return self._local.act(*args, **kwargs)

    def record(self, *args, **kwargs):
        return self._local.record(*args, **kwargs)

    def watch(self, *args, **kwargs):
        return self._local.watch(*args, **kwargs)

    def has_room(self) -> bool:
        return self._local.has_room()

    def gene(self, slot: int, gene: str) -> float:
        return self._local.gene(slot, gene)

    def lr(self, slot: int) -> float:
        return self._local.lr(slot)

    def generation(self, slot: int) -> int:
        return self._local.generation(slot)

    def layers(self, slot: int) -> int:
        return self._local.layers(slot)

    def brain_size(self, slot: int) -> List[int]:
        return self._local.brain_size(slot)

    def active_neurons(self, slot: int) -> int:
        return self._local.active_neurons(slot)

    def current(self, slot: int) -> NetWeights:
        return self._local.current(slot)

    def inborn(self, slot: int) -> NetWeights:
        return self._local.inborn(slot)

    def notebook(self, slot: int) -> np.ndarray:
        return self._local.notebook(slot)

    # births, deaths and edits: here, then to the worker in order
    def _sent(self, slot: int) -> int:
        study = {gene: self._local.gene(slot, gene) for gene in STUDY_GENES}
        self._inbox.put(("allocate", self._local.inborn(slot), self._local.lr(slot), study, slot))
        return slot

    def allocate(self, weights: NetWeights, lr: float, study: Optional[Mapping[str, float]] = None) -> int:
        return self._sent(self._local.allocate(weights, lr, study))

    def newcomer(self, *args, **kwargs) -> int:
        return self._sent(self._local.newcomer(*args, **kwargs))

    def baby(self, *args, **kwargs) -> int:  # the parent's brain as the world has it now (its newest weights in flight)
        return self._sent(self._local.baby(*args, **kwargs))

    def release(self, slot: int) -> None:
        self._local.release(slot)
        self._inbox.put(("release", slot))

    def reshape(self, slot: int, layers: int, neurons: List[int]) -> None:
        self._local.reshape(slot, layers, neurons)
        self._inbox.put(("reshape", slot, layers, neurons))

    def set_lr(self, slot: int, lr: float) -> None:
        self._local.set_lr(slot, lr)
        self._inbox.put(("set_lr", slot, lr))

    def set_gene(self, slot: int, gene: str, value: float) -> None:
        self._local.set_gene(slot, gene, value)
        self._inbox.put(("set_gene", slot, gene, value))

    # training: the full stretches to the worker, its weights taken in as they arrive
    def _take_back(self, until_state: bool = False) -> Optional[Dict[str, np.ndarray]]:
        """Every message the worker has sent (trained weights written in by generation); with `until_state`, waits
        for the state it was asked for and returns it."""
        while True:
            try:
                message = self._outbox.get(block=until_state)
            except queue.Empty:
                return None
            if message[0] == "weights":
                self._local.take_weights(*message[1:])
            elif message[0] == "state":
                return message[1]

    def update(self) -> int:
        """The weights trained since the last look written in; every full stretch sent to be trained. Returns the
        stretches sent (it never waits for their training)."""
        self._take_back()
        batch = self._local.take_batch()
        if batch is None:
            return 0
        self._inbox.put(("train", batch, dict(self._local.rules)))
        return len(batch["slots"])

    def state(self) -> Dict[str, np.ndarray]:
        """What a save keeps: the worker's state, after every training sent before it has come back (a save is
        whole: the world's copy then holds every trained weight), with the notebooks as the brains here wrote them."""
        self._inbox.put(("state",))
        state = self._take_back(until_state=True)
        if self.memory:
            state["memory"] = self._local.notebooks()
        return state

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        self._local.load_state(state)
        self._inbox.put(("load", state))

    def worker_alive(self) -> bool:
        return self._worker.is_alive()

    def close(self) -> None:
        """Ends the worker (with the world)."""
        if self._worker.is_alive():
            self._inbox.put(("stop",))
            self._worker.join(STOP_WAIT)
            if self._worker.is_alive():
                self._worker.terminate()
                self._worker.join()


def make_learner(slots: int, seed: int, apart: bool, memory: int):
    """The world's learner: training in its own process (`learn_apart` 1) or in the world's (0, every step in order);
    its brains with a notebook of `memory` numbers (the rule `memory_cells`)."""
    return LearnerApart(slots, seed, memory) if apart else Learner(slots, seed, memory)
