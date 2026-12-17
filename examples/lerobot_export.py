"""Export a LeRobot checkpoint from Python. Same as `velta export lerobot`.

python -m examples.lerobot_export CHECKPOINT -o policy.velta [options]

The pipeline lives in velta.lerobot.export():

    from velta.lerobot import export

    program = export("./act", "act.velta", arithmetic="bf16-int8")
    print(program.input_names, program.metadata["n_action_steps"])
"""

import sys

from velta.__main__ import main as velta_main
from velta.lerobot import export

__all__ = ["export", "main"]


def main(argv=None):
    velta_main(["export", "lerobot", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
