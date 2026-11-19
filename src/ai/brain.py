"""A population's brains: every car's sensor inputs in, every car's chosen action out.

:class:`PopulationBrain` owns the whole decision: input scaling, running the networks,
and picking the action (argmax of the 4 outputs, optionally breaking ties at random).
Running the networks is the backend seam, with two adapters that give identical outputs
(``tests/test_brain.py``):

* ``"torch"``: :class:`~src.gpu.gpu_inference.GPUBatchInference`, every network in a
  few batched tensor ops (CUDA if available). Needs PyTorch.
* ``"neat"``: neat-python's ``FeedForwardNetwork``, one network at a time. Always available.

``backend=None`` picks ``"torch"`` when PyTorch is installed, else ``"neat"``.
"""

import importlib.util
from typing import List, Optional

import neat
import numpy as np


class NeatBackend:
    """neat-python's own feed-forward networks (CPU, one network per call)."""
    name = "neat-python (CPU)"

    def __init__(self, genomes, config: neat.Config):
        self.nets = [neat.nn.FeedForwardNetwork.create(g, config) for _, g in genomes]

    def activate(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.array([self.nets[i].activate(inputs[i].tolist()) for i in rows], dtype=np.float32)


class TorchBackend:
    """All networks as one batched tensor computation (exactly neat-python's values)."""

    def __init__(self, genomes, config: neat.Config):
        from src.gpu.gpu_inference import DEVICE, GPUBatchInference
        self.name = f"PyTorch on {DEVICE}"
        self.net = GPUBatchInference(genomes, config)

    def activate(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self.net.activate_all(inputs, rows=rows)


BACKENDS = {"torch": TorchBackend, "neat": NeatBackend}


def load_brain(path: str, index: int = 0):
    """``(genome, fitness)`` from a brain file: one pickled genome (``best_car_brain.pkl``,
    ``tools/edit_brain.py`` output) or a Hall of Fame list of ``(fitness, genome)``, best first
    (``index`` picks the entry)."""
    import pickle
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, list):
        if not 0 <= index < len(obj):
            raise ValueError(f"'{path}' has {len(obj)} entries; the index must be 0-{len(obj) - 1}.")
        fitness, genome = obj[index]
        return genome, fitness
    return obj, obj.fitness


def available_backends() -> List[str]:
    return ["torch", "neat"] if importlib.util.find_spec("torch") else ["neat"]


class PopulationBrain:
    def __init__(self, genomes, config: neat.Config, backend: Optional[str] = None,
                 input_scale: Optional[float] = None, tie_rng: Optional[np.random.Generator] = None):
        """
        Args:
            genomes: ``[(key, genome), ...]``; row i of the inputs is genome i's car.
            backend: ``"torch"``, ``"neat"`` or None (torch if installed).
            input_scale: multiply sensor distances by this before the networks see them
                (e.g. ``1 / 1920``); None = raw pixel distances.
            tie_rng: if given, an action is picked at random among outputs tied for the
                maximum (instead of always the lowest index, i.e. "turn left").
        """
        backend = backend or available_backends()[0]
        if backend not in BACKENDS:
            raise ValueError(f"Unknown inference backend '{backend}'; choose one of {sorted(BACKENDS)}.")
        self.backend = BACKENDS[backend](genomes, config)
        self.backend_name = self.backend.name
        self.input_scale = input_scale
        self.tie_rng = tie_rng

    def choose(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Actions (0=Left, 1=Right, 2=Accelerate, 3=Brake) of the cars in ``rows``.

        Args:
            inputs: ``(n_cars, n_inputs)`` raw sensor distances for every car.
            rows: indices of the cars to decide for (e.g. the alive ones).
        """
        x = inputs if self.input_scale is None else inputs * np.float32(self.input_scale)
        return self.choose_actions(self._activate(x, rows), self.tie_rng)

    def _activate(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return self.backend.activate(inputs, rows)

    @staticmethod
    def choose_actions(outputs: np.ndarray, tie_rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """argmax of each row; with ``tie_rng``, ties for the maximum are broken at random."""
        if tie_rng is None:
            return np.argmax(outputs, axis=1)
        tied = outputs == outputs.max(axis=1, keepdims=True)
        noise = tie_rng.random(outputs.shape)
        return np.argmax(np.where(tied, noise, -1.0), axis=1)
