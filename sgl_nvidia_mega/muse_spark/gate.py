# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Whether a slot's hook serves this call: the one check every slot hook makes.

The hooks register at plugin load, before SGLang publishes the server's arguments, so they cannot know there whether
the server runs ``--enable-nvidia-megakernel``. They register on every GB300 and pass through until a decision exists:

* with the flag, the spec decides alone and the slot's old switches (``MUSE_VR_*``, ``MUSE_VR_MSFP``, ``AGX``, ...)
  are ignored. The Muse Spark build (``runtime.build``) calls ``activate`` with the slots it runs on this setup. Hooks
  that decide before the build (a communicator's setup, the draft model's construction) get the same decision from
  the published server arguments (``runtime.early_slots``); the build refuses to start if its own decision differs.
  A slot inside the target-verify step also needs that step's plan (``STEP_PLAN``) to hold it.
* without the flag no build runs, and each hook keeps its old opt-in switch (``legacy``): the dev recipes that set
  ``MUSE_VR_*`` run as before. These switches go when every recipe runs with the flag.

Host-only and the same on every rank, so a captured graph keeps the decision made at capture.
"""

from __future__ import annotations

import contextvars
from typing import Callable, Optional

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_context", "is_config_namespace_published"),
}

# The width's slots (plan.Slots) while BuiltMuseSpark.forward runs a covered target-verify step; None otherwise
STEP_PLAN: contextvars.ContextVar = contextvars.ContextVar(
    "muse_spark_step_plan", default=None
)

# The slots the flag's build runs on this setup; None: no build in this process (yet, or the flag is off)
_active: Optional[frozenset] = None
# Before the build: the flag's decision read from the published server arguments. _UNSET: not read yet (or the
# arguments were not published when asked); None: this server does not run the flag on Muse Spark.
_UNSET = object()
_early = _UNSET


def activate(slots) -> None:
    """Called once per process by the Muse Spark build, with the slots it runs."""
    global _active
    _active = frozenset(slots)


def early() -> Optional[frozenset]:
    """The decision some hook read before the build, if one did (None otherwise)."""
    return None if _early is _UNSET else _early


def decided() -> Optional[frozenset]:
    """The slots the flag runs on this server, or None: the flag is off (or not known yet: plugin load, a process
    that publishes no server arguments), so the old switches decide."""
    global _early
    if _active is not None:
        return _active
    if _early is _UNSET:
        from sglang.srt.runtime_context import get_context

        if not get_context().is_config_namespace_published("exec"):
            return None
        from sgl_nvidia_mega.muse_spark.runtime import early_slots

        _early = early_slots()
    return _early


def flag_build() -> bool:
    """Whether the flag decides the slots in this process (the build ran, or the arguments say it will)."""
    return decided() is not None


def on(slot: str, legacy: Callable[[], bool]) -> bool:
    """A setup-wide slot (a draft, round or setup hook): the flag's decision with the flag, else ``legacy()``."""
    slots = decided()
    if slots is None:
        return legacy()
    return slot in slots


def in_step(slot: str) -> bool:
    """A slot inside the target-verify step: the build runs it and the running step's plan holds it."""
    plan = STEP_PLAN.get()
    return _active is not None and plan is not None and slot in plan


def reset() -> None:
    """Tests only."""
    global _active, _early
    _active = None
    _early = _UNSET
