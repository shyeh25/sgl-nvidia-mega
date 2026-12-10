# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Whether a slot's hook serves this call: the one check every slot hook makes.

The hooks register at plugin load, before SGLang publishes the server's arguments, so they cannot know there whether
the server runs ``--enable-nvidia-megakernel``. They register on every GB300 and pass through until a decision exists:

* with the flag, the Muse Spark build (``runtime.build``) calls ``activate`` with the slots it runs on this setup.
  From then on the spec decides alone: a slot runs if the build took it (and, for a slot inside the target-verify
  step, if that step's plan, ``STEP_PLAN``, holds it); the slot's old ``MUSE_VR_*`` switch is ignored.
* without the flag no build runs, and each hook keeps its old opt-in switch (``legacy``): the dev recipes that set
  ``MUSE_VR_*`` run as before. These switches go when every recipe runs with the flag.

Host-only and the same on every rank, so a captured graph keeps the decision made at capture.
"""

from __future__ import annotations

import contextvars
from typing import Callable, Optional

# The width's slots (plan.Slots) while BuiltMuseSpark.forward runs a covered target-verify step; None otherwise
STEP_PLAN: contextvars.ContextVar = contextvars.ContextVar(
    "muse_spark_step_plan", default=None
)

# The slots the flag's build runs on this setup; None: no build in this process (the flag is off)
_active: Optional[frozenset] = None


def activate(slots) -> None:
    """Called once per process by the Muse Spark build, with the slots it runs."""
    global _active
    _active = frozenset(slots)


def flag_build() -> bool:
    """Whether the flag's Muse Spark build ran in this process."""
    return _active is not None


def on(slot: str, legacy: Callable[[], bool]) -> bool:
    """A setup-wide slot (a draft or round hook): the build's decision with the flag, else ``legacy()``."""
    if _active is None:
        return legacy()
    return slot in _active


def in_step(slot: str) -> bool:
    """A slot inside the target-verify step: the build runs it and the running step's plan holds it."""
    plan = STEP_PLAN.get()
    return _active is not None and plan is not None and slot in plan


def reset() -> None:
    """Tests only."""
    global _active
    _active = None
