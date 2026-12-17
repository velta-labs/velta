"""Compare PyTorch or tinygrad with Velta on complete FetchReachDense-v4 episodes.

python -m examples.fetch_reach_rollout
"""

from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np

import velta
from examples.fetch_reach import (
    actor_input,
    load_actor,
    load_tinygrad_actor,
    observation,
)


@dataclass(frozen=True)
class Check:
    on_target: bool
    distance_mm: float


def rollout(env, policy, seed: int, *, tinygrad=False, measure=None) -> list[Check]:
    """Drive one arm. Only the native run measures predictions on its inputs."""
    obs, _ = env.reset(seed=seed)
    checks: list[Check] = []
    while True:
        step = len(checks) + 1
        x = actor_input(**obs, tinygrad=tinygrad)
        output = x.sequential(policy) if isinstance(policy, list) else policy(x)
        action = output.detach().numpy()
        if action.shape != (1, 4) or not np.isfinite(action).all():
            raise AssertionError(
                f"Expected a finite (1, 4) action at seed {seed}, step {step}"
            )
        if measure is not None:
            measure(x, action, step)
        obs, reward, terminated, truncated, info = env.step(action[0])
        # FetchReachDense returns minus the distance to the goal in metres.
        checks.append(Check(bool(info["is_success"]), -1000 * float(reward)))
        if terminated or truncated:
            return checks


@dataclass
class Comparison:
    framework: str = "PyTorch"
    steps: int = 0
    mismatches: int = 0
    goals: int = 0
    max_error: float = 0.0
    first_failure: str | None = None

    def record(self, seed: int, expected: list[Check], actual: list[Check]) -> None:
        if not expected or len(expected) != len(actual):
            step = min(len(expected), len(actual)) + 1
            raise AssertionError(f"Missing target check at seed {seed}, step {step}")

        self.steps += len(expected)
        for step, (ref, got) in enumerate(zip(expected, actual, strict=True), start=1):
            if ref.on_target == got.on_target:
                continue
            self.mismatches += 1
            if self.first_failure is None:
                self.first_failure = (
                    f"Target mismatch at seed {seed}, step {step} "
                    f"({self.framework} {ref.distance_mm:.3f} mm, "
                    f"Velta {got.distance_mm:.3f} mm)"
                )
        if expected[-1].on_target and actual[-1].on_target:
            self.goals += 1
        elif self.first_failure is None:
            self.first_failure = (
                f"Both runs finished off target at seed {seed}, step {len(actual)}"
            )


def compare(eager_env, velta_env, actor, program, seeds) -> Comparison:
    """Measure action error on eager inputs and check independent rollouts."""
    tinygrad = isinstance(actor, list)
    result = Comparison(framework="tinygrad" if tinygrad else "PyTorch")

    def measure(x, action, step):
        prediction = program(x).detach().numpy()
        if prediction.shape != action.shape:
            raise AssertionError(
                f"Action shape mismatch at seed {seed}, step {step} "
                f"({result.framework} {action.shape}, Velta {prediction.shape})"
            )
        error = np.abs(prediction - action).max().item()
        if not np.isfinite(error):
            raise AssertionError(f"Nonfinite action error at seed {seed}, step {step}")
        result.max_error = max(result.max_error, error)

    for seed in seeds:
        expected = rollout(eager_env, actor, seed, tinygrad=tinygrad, measure=measure)
        actual = rollout(velta_env, program, seed, tinygrad=tinygrad)
        result.record(seed, expected, actual)
    return result


def make_env():
    import gymnasium as gym

    return gym.make("gymnasium_robotics:FetchReachDense-v4")


def main() -> None:
    parser = ArgumentParser(
        description=__doc__.rsplit("\n\n", 1)[0], epilog="By default, run seeds 0 to 9."
    )
    parser.add_argument("--tinygrad", action="store_true", help="Use tinygrad on CPU")
    parser.add_argument(
        "--seed", type=int, help="Run this seed alone unless --episodes is set"
    )
    parser.add_argument(
        "--episodes", type=int, help="Run consecutive seeds starting at --seed or 0"
    )
    args = parser.parse_args()
    seed = args.seed or 0
    if seed < 0:
        parser.error("seed must be nonnegative")
    episodes = args.episodes
    if episodes is None:
        episodes = 10 if args.seed is None else 1
    if episodes < 1:
        parser.error("episodes must be positive")
    try:
        run(range(seed, seed + episodes), tinygrad=args.tinygrad)
    except ModuleNotFoundError as error:
        install = (
            "uv pip install -e '.[tinygrad,robotics]'"
            if args.tinygrad
            else "uv pip install --torch-backend=cpu -e '.[fetchreach]'"
        )
        raise SystemExit(f"{error}\nRun {install}") from error


def run(seeds: range, *, tinygrad: bool) -> None:
    episodes = len(seeds)
    failed = False
    # Import tinygrad before the simulator for a clean shutdown on tinygrad 0.12.
    inputs = (observation(0.0, tinygrad=tinygrad),)
    with make_env() as eager_env, make_env() as velta_env:
        actor = load_tinygrad_actor() if tinygrad else load_actor()
        for program in (
            velta.compile(actor, inputs),
            velta.compile(actor, inputs, arithmetic="bf16-int8"),
        ):
            try:
                result = compare(eager_env, velta_env, actor, program, seeds)
            except AssertionError as error:
                raise SystemExit(f"{program.arithmetic} failed. {error}") from None
            if result.steps != 50 * episodes:
                raise SystemExit(
                    f"Expected 50 steps per episode, got {result.steps} in total"
                )
            matches = result.steps - result.mismatches
            print(
                f"{program.arithmetic} {matches}/{result.steps} matching steps, "
                f"{result.goals}/{episodes} goals reached by both, "
                f"max absolute action error {result.max_error:.6g}, "
                f"{program.parameter_bytes:,} parameter bytes",
                flush=True,
            )
            if result.first_failure:
                print(
                    f"{program.arithmetic} failed. {result.first_failure}", flush=True
                )
                failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
