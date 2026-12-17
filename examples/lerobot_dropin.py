"""Replace from_pretrained() for an exported ACT, Diffusion, SmolVLA or PI0 policy.

    from velta.lerobot import VeltaPolicy

    policy = VeltaPolicy("act.velta")
    policy.reset()  # at each episode boundary
    for frame, state in observations:
        action = policy.select_action(
            {"observation.images.top": frame, "observation.state": state}
        )

Observations are a dict keyed by the file's input names, or batched NumPy
arrays in export order (including history, noise and token IDs when required).
Exported files store n_action_steps, so the queue refills like LeRobot's.
Only NumPy and Velta are needed. Try python -m examples.lerobot_dropin act.velta.
"""

import argparse
from time import perf_counter_ns

import numpy as np

from velta.lerobot import VeltaPolicy

__all__ = ["VeltaPolicy", "main"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time a policy on synthetic inputs.")
    parser.add_argument("path")
    parser.add_argument("--device", choices=("cpu", "cuda", "metal"))
    parser.add_argument("--mode", choices=("exact", "fast"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")

    policy = VeltaPolicy(
        args.path, device=args.device, mode=args.mode, threads=args.threads
    )
    program = policy.program
    observation = tuple(
        np.zeros(shape, dtype)
        for shape, dtype in zip(program.input_shapes, program.input_dtypes)
    )
    ticks = []
    for _ in range(args.steps):
        start = perf_counter_ns()
        policy.select_action(observation)
        ticks.append((perf_counter_ns() - start) / 1e6)

    median, p95 = np.percentile(ticks, [50, 95])
    refills = ticks[:: policy.n_action_steps]
    print(f"backend {program.backend} | device {program.device} | mode {program.mode}")
    print(f"ticks {len(ticks)} | median {median:.6f} ms | p95 {p95:.6f} ms")
    print(
        f"chunks {len(refills)} | ticks per chunk {policy.n_action_steps} | "
        f"median refill {np.median(refills):.3f} ms"
    )


if __name__ == "__main__":
    main()
