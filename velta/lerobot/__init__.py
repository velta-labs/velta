"""LeRobot policies as single Velta files.

    from velta.lerobot import export, VeltaPolicy

    export("lerobot/act_aloha_sim_transfer_cube_human", "act.velta")
    policy = VeltaPolicy("act.velta")
    action = policy.select_action({"observation.images.top": frame,
                                   "observation.state": state})

For export(), run pip install -e '.[lerobot]' from the Velta checkout.
VeltaPolicy runs with NumPy and Velta alone. Importing this package or
VeltaPolicy never imports torch or LeRobot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._export import export as export
    from ._policy import VeltaPolicy as VeltaPolicy

__all__ = ["VeltaPolicy", "export"]


def __getattr__(name: str):
    if name == "VeltaPolicy":
        from ._policy import VeltaPolicy

        return VeltaPolicy
    if name == "export":
        from ._export import export

        return export
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
