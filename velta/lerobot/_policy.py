"""A NumPy-only stand-in for a LeRobot policy's select_action() loop."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np

import velta

from ._adapters import NOISE, SCHEMA

_HISTORY_ROLES = ("image", "state", "env_state")


class VeltaPolicy:
    """Replace ``from_pretrained()`` of an ACT, Diffusion, SmolVLA or PI0 policy.

        policy = VeltaPolicy("act.velta")
        policy.reset()  # at each episode boundary
        action = policy.select_action({"observation.images.top": frame,
                                       "observation.state": state})

    Observations are a dict keyed by the file's input names (extra keys such as
    "task" are ignored) or a sequence of arrays in input order. Arrays carry the
    batch axis, as at export time. Anything NumPy can convert is accepted.

    For policies exported with ``n_obs_steps > 1`` (such as Diffusion Policy),
    ``select_action()`` accepts either single-step frames ``(1, ...)`` — which
    are buffered across ticks, replicating the first frame after ``reset()`` —
    or pre-stacked history arrays ``(1, n_obs_steps, ...)``.

    If the file expects a ``"noise"`` input and the caller omits it, Gaussian
    noise is sampled automatically using ``seed`` (an int seed or a
    ``numpy.random.Generator``).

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
        seed: int | np.random.Generator | None = None,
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
        is_lerobot = self.metadata.get("schema") == SCHEMA
        stored = self.metadata.get("n_action_steps") if is_lerobot else None
        steps = n_action_steps if n_action_steps is not None else stored
        if steps is None:
            steps = self.chunk_size
        if type(steps) is not int or not 1 <= steps <= self.chunk_size:
            raise ValueError(
                f"Expected n_action_steps in 1..{self.chunk_size}, got {steps!r}"
            )
        self.n_action_steps = steps

        obs_steps = self.metadata.get("n_obs_steps") if is_lerobot else None
        if obs_steps is None:
            obs_steps = 1
        if type(obs_steps) is not int or obs_steps < 1:
            raise ValueError(f"Expected positive int n_obs_steps, got {obs_steps!r}")
        self.n_obs_steps = obs_steps

        names = program.input_names
        roles = self.metadata.get("input_roles") if is_lerobot else None
        if not isinstance(roles, dict):
            roles = {}
        self._noise_slots: set[int] = set()
        self._obs_queues: dict[int, deque[np.ndarray]] = {}
        for i, in_shape in enumerate(program.input_shapes):
            name = names[i] if names is not None else None
            role = roles.get(name) if name is not None else None
            if role == NOISE or (role is None and name == NOISE):
                self._noise_slots.add(i)
            elif (
                self.n_obs_steps > 1
                and role in _HISTORY_ROLES
                and len(in_shape) >= 3
                and in_shape[0] == 1
                and in_shape[1] == self.n_obs_steps
            ):
                self._obs_queues[i] = deque(maxlen=self.n_obs_steps)

        if isinstance(seed, np.random.Generator):
            self._rng = seed
        else:
            self._rng = np.random.default_rng(seed)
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
        """Drop queued actions and observation history, as at an episode boundary."""
        self._actions.clear()
        for queue in self._obs_queues.values():
            queue.clear()

    def _sample_noise(self, index: int) -> np.ndarray:
        return self._rng.standard_normal(
            self.program.input_shapes[index], dtype=np.float32
        )

    def _raw_inputs(
        self, observation, *, sample_noise: bool
    ) -> list[np.ndarray | None]:
        shapes = self.program.input_shapes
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
            missing = []
            values: list[np.ndarray | None] = []
            for i, name in enumerate(names):
                if name in observation:
                    x = observation[name]
                    values.append(x if type(x) is np.ndarray else np.asarray(x))
                elif i in self._noise_slots:
                    values.append(self._sample_noise(i) if sample_noise else None)
                else:
                    missing.append(name)
            if missing:
                raise KeyError(f"Observation lacks {', '.join(missing)}")
            return values
        if isinstance(observation, np.ndarray) or not isinstance(observation, Sequence):
            items = [observation]
        else:
            items = list(observation)
        values = [x if type(x) is np.ndarray else np.asarray(x) for x in items]
        if len(values) == len(shapes) - 1 and (len(shapes) - 1) in self._noise_slots:
            values.append(self._sample_noise(len(shapes) - 1) if sample_noise else None)
        return values

    def _apply_history(
        self, values: list[np.ndarray | None], *, mutate: bool
    ) -> tuple[np.ndarray, ...]:
        if not self._obs_queues:
            return tuple(values)  # type: ignore[arg-type]
        shapes = self.program.input_shapes
        out = list(values)
        for i, queue in self._obs_queues.items():
            if i >= len(out) or out[i] is None:
                continue
            x = out[i]
            expected = shapes[i]
            single = (1, *expected[2:])
            if x.shape == single:
                if mutate:
                    if not queue:
                        queue.extend([x] * self.n_obs_steps)
                    else:
                        queue.append(x)
                    frames = list(queue)
                else:
                    if queue:
                        frames = [*list(queue)[1:], x]
                    else:
                        frames = [x] * self.n_obs_steps
                out[i] = np.stack(frames, axis=1)
        return tuple(out)  # type: ignore[arg-type]

    def _run_chunk(self, xs: tuple[np.ndarray, ...]) -> np.ndarray:
        if self.program.backend == "native" or self.program._read is np.asarray:
            chunk = self.program(*xs)
        else:
            chunk = self.program.run_numpy(*xs)
        if isinstance(chunk, tuple):
            chunk = chunk[0]
        return chunk.reshape(1, self.chunk_size, -1)

    def predict_action_chunk(self, *observation) -> np.ndarray:
        """Predict (1, chunk_size, dim) without changing action or history queues.

        Pass one dict of named inputs, or the arrays positionally.
        """
        obs = (
            observation[0]
            if len(observation) == 1 and isinstance(observation[0], Mapping)
            else observation
        )
        raw = self._raw_inputs(obs, sample_noise=True)
        return self._run_chunk(self._apply_history(raw, mutate=False))

    def select_action(self, observation) -> np.ndarray:
        """Return (1, dim). Updates history every tick; infers when action queue empties.

        ``observation`` is a dict of named inputs or a sequence in input order.
        """
        if self._obs_queues:
            need_chunk = not self._actions
            raw = self._raw_inputs(observation, sample_noise=need_chunk)
            xs = self._apply_history(raw, mutate=True)
            if need_chunk:
                chunk = self._run_chunk(xs)
                self._actions.extend(chunk[:, : self.n_action_steps].swapaxes(0, 1))
        elif not self._actions:
            raw = self._raw_inputs(observation, sample_noise=True)
            chunk = self._run_chunk(tuple(raw))  # type: ignore[arg-type]
            self._actions.extend(chunk[:, : self.n_action_steps].swapaxes(0, 1))
        return self._actions.popleft()
