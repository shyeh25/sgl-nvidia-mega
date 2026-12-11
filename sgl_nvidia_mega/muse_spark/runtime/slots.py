# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shipped slots' rules: what each is built for, read from the setup's facts (never a list of tested setups).

No slot ships yet: each lands here with its rule (``RULES``), what it needs (``NEEDS`` / ``NEEDS_ANY``), what turns it
off (``YIELDS``) and where its hook lives (``MODULES``).

Where a slot runs is decided from what its kernels serve (the TP group, the cache layout, the row counts of its
tables) and, where a slot serves a setup but does not pay off there, from a cost rule.

Each component still checks every call against what it reads at run time (row counts, the custom all-reduce, the
layers' shapes) and hands that call back to SGLang's code when it does not fit.
"""

from __future__ import annotations

from sgl_nvidia_mega.muse_spark.plan import SlotRule

# slot -> its rule
RULES: dict[str, SlotRule] = {}

# (slot, the slot it needs)
NEEDS: tuple[tuple[str, str], ...] = ()
# (slot, any of these slots)
NEEDS_ANY: tuple[tuple[str, tuple[str, ...]], ...] = ()
# (slot, the slot that turns it off where both serve a server)
YIELDS: tuple[tuple[str, str], ...] = ()

# Where each slot's hook lives (its HOOK_REFUSAL says whether it registered at plugin load)
MODULES: dict[str, str] = {}
