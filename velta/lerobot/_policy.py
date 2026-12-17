"""A NumPy-only stand-in for a LeRobot policy's select_action() loop."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np

import velta

from ._adapters import SCHEMA


class VeltaPolicy:
    """Replace ``from_pretrained()`` of an ACT, Diffusion, SmolVLA or PI0 policy.

        policy = VeltaPolicy("act.velta")
        policy.reset()  # at each episode boundary
        action = policy.select_action({"observation.images.top": frame,
                                       "observation.state": state})

    Observations are a dict keyed by the file's input names (extra keys such as
    "task" are ignored) or a sequence of arrays in input order. Arrays carry the
    batch axis, exactly as at export time, including history, noise and token
    IDs when the file takes them. Anything NumPy can convert is accepted.

    The file's metadata sets ``n_action_steps``: how many actions of each
    predicted chunk are used before the next observation refills the queue
    (default: the whole chunk). Pass ``n_action_steps`` to override it.
    ``device``, ``mode``, ``threads`` and ``backend`` follow velta.load().
    Only NumPy and Velta are needed; torch and LeRobot are never imported.
    """

    def __init__(
        self,
        source: str | os.PathLike | bytes | velta.Program,
        *,
        device: velta.Device | None = None,
        mode: velta.Mode | None = None,
        threads: int | None = None,
        backend: velta.Backend | None = None,
        n_action_steps: int | None = None,
    ):
        if isinstance(source, velta.Program):
            if (backend, device, mode, threads) != (None, None, None, None):
                raise ValueError("Pass execution options to velta.load(), not here")
            program = source
        else:
            program = velta.load(
                source, backend=backend, device=device, mode=mode, threads=threads
            )
        if len(program.output_shapes) != 1:
            raise ValueError("Expected one action output")
        shape = program.output_shapes[0]
        if len(shape) not in (2, 3) or shape[0] != 1 or min(shape) < 1:
            raise ValueError("Expected actions shaped (1, steps, dim) or (1, dim)")
        self.program = program
        self.chunk_size = shape[1] if len(shape) == 3 else 1
        meta = program.metadata
        self.metadata = meta if isinstance(meta, dict) else {}
        stored = None
        if self.metadata.get("schema") == SCHEMA:
            stored = self.metadata.get("n_action_steps")
        steps = n_action_steps if n_action_steps is not None else stored
        if steps is None:
            steps = self.chunk_size
        if type(steps) is not int or not 1 <= steps <= self.chunk_size:
            raise ValueError(
                f"Expected n_action_steps in 1..{self.chunk_size}, got {steps!r}"
            )
        self.n_action_steps = steps
        self._actions: deque[np.ndarray] = deque()

    @property
    def input_names(self) -> tuple[str | None, ...] | None:
        return self.program.input_names

    @property
    def backend(self) -> str:
        return self.program.backend

    @property
    def device(self) -> str:
        return self.program.device

    @property
    def mode(self) -> str:
        return self.program.mode

    def reset(self) -> None:
        """Drop queued actions, as at an episode boundary."""
        self._actions.clear()

    def _inputs(self, observation) -> tuple[np.ndarray, ...]:
        if isinstance(observation, Mapping):
            names = self.program.input_names
            if names is None or None in names:
                raise ValueError(
                    "This file has no input names. Pass arrays in input order"
                )
            if len(set(names)) != len(names):
                raise ValueError(
                    "This file has duplicate input names. Pass arrays in input order"
                )
            missing = [n for n in names if n not in observation]
            if missing:
                raise KeyError(f"Observation lacks {', '.join(missing)}")
            observation = [observation[n] for n in names]
        elif isinstance(observation, np.ndarray) or not isinstance(
            observation, Sequence
        ):
            observation = (observation,)
        return tuple(x if type(x) is np.ndarray else np.asarray(x) for x in observation)

    def _chunk(self, observation) -> np.ndarray:
        xs = self._inputs(observation)
        if self.program.backend == "native" or self.program._read is np.asarray:
            chunk = self.program(*xs)
        else:
            chunk = self.program.run_numpy(*xs)
        if isinstance(chunk, tuple):
            chunk = chunk[0]
        return chunk.reshape(1, self.chunk_size, -1)

    def predict_action_chunk(self, *observation) -> np.ndarray:
        """Predict (1, chunk_size, dim) without changing the queue.

        Pass one dict of named inputs, or the arrays positionally.
        """
        if len(observation) == 1 and isinstance(observation[0], Mapping):
            return self._chunk(observation[0])
        return self._chunk(observation)

    def select_action(self, observation) -> np.ndarray:
        """Return (1, dim). Only the first tick of each chunk uses the observation.

        ``observation`` is a dict of named inputs or a sequence in input order.
        """
        if not self._actions:
            chunk = self._chunk(observation)
            self._actions.extend(chunk[:, : self.n_action_steps].swapaxes(0, 1))
        return self._actions.popleft()
