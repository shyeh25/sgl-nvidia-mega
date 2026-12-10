# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The built Muse Spark megakernel: the slots it ships, which of them serve this
server and each covered width, and the step it runs.

A slot is one kernel (or one fused group) in place of the stock code at one
place of the step. ``SLOT_RULES`` states what each slot is built for (the setup
and the widths); the spec refuses a setup that no requested slot serves, and
the build logs once, on TP rank 0, each requested slot that is off and why.

``BuiltMuseSpark.forward`` runs a covered target-verify step as SGLang's own
forward with that width's ``plan.Slots`` set in ``STEP_PLAN``: hooks inside the
forward read it (a captured graph keeps the decision made at capture), and with
no plan set (an eager step, a prefill) they run the stock code.
"""

from __future__ import annotations

import contextvars
import logging
import os
from typing import Any, Callable, Optional

from sglang.kernels.plugin_kernels.nvidia.spec import Step

from sgl_nvidia_mega.muse_spark.plan import SetupFacts, SlotRule, Slots, plan

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": (
        "Step",
        "widths",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_server_args", '"tp_rank"'),
    "srt/arg_groups/model_override_base.py": ("resolved_view",),
    "srt/environ.py": ("envs", "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION"),
}

# The slots this package ships; with the megakernel on, each runs where its rule
# takes the setup and the width. None yet: each lands with its rule, its tests and an
# A/B against the stock step.
SHIPPED_SLOTS: tuple[str, ...] = ()
# The shipped slots that are not bitwise with the stock code they replace
NUMERICS_CHANGE_SLOTS: frozenset[str] = frozenset()
# slot -> what it is built for (plan.SlotRule); one entry for each shipped slot
SLOT_RULES: dict[str, SlotRule] = {}
# (slot, the slot it needs): a slot listed without the one it needs is refused
SLOT_NEEDS: tuple[tuple[str, str], ...] = ()

# Replaces SHIPPED_SLOTS, for tests and bisecting: comma-separated slot names; an
# empty value runs every step's stock code (the stock-parity diagnostic).
SLOTS_ENV = "SGLANG_NVIDIA_MEGAKERNEL_SLOTS"

# The width's slots while BuiltMuseSpark.forward runs a covered step; None otherwise
STEP_PLAN: contextvars.ContextVar[Optional[Slots]] = contextvars.ContextVar(
    "muse_spark_step_plan", default=None
)


def default_start() -> bool:
    """No ``SLOTS_ENV``: the shipped slots."""
    return os.environ.get(SLOTS_ENV) is None


def requested_slots() -> frozenset:
    """``SLOTS_ENV`` (comma-separated; "" runs every step's stock code), else
    every shipped slot."""
    raw = os.environ.get(SLOTS_ENV)
    if raw is None:
        return frozenset(SHIPPED_SLOTS)
    return frozenset(name.strip() for name in raw.split(",")) - {""}


def slot_reasons() -> list[str]:
    """Why the requested slots cannot be served whatever the setup ([] when they
    can): unknown names, and a slot listed without one it needs."""
    slots = requested_slots()
    reasons = [
        f"{SLOTS_ENV}: unknown slot {name!r} (shipped: {list(SHIPPED_SLOTS)})"
        for name in sorted(slots - set(SHIPPED_SLOTS))
    ]
    reasons += [
        f"{SLOTS_ENV}: slot {slot!r} needs slot {needs!r}"
        for slot, needs in SLOT_NEEDS
        if slot in slots and needs not in slots
    ]
    return reasons


def off_reasons(facts: SetupFacts, slots: frozenset) -> dict[str, str]:
    """Each slot of ``slots`` that cannot serve this setup -> why."""
    out = {}
    for slot in sorted(slots & SLOT_RULES.keys()):
        why = SLOT_RULES[slot].setup(facts)
        if why:
            out[slot] = why
    return out


def takes(slot: str, facts: SetupFacts, rows: int) -> bool:
    """Whether ``slot`` serves a covered step of ``rows`` rows on this setup."""
    rule = SLOT_RULES.get(slot)
    return rule is not None and not rule.setup(facts) and rule.rows(facts, rows)


def coverage_reasons(facts: SetupFacts) -> list[str]:
    """Why the requested slots leave this setup unserved ([] when they do not).

    A default start needs one shipped slot that serves the setup: the flag is never
    a silent no-op. Slots listed in SLOTS_ENV must each serve it; an empty list is
    the stock-parity diagnostic and is admitted."""
    slots = requested_slots() & set(SHIPPED_SLOTS)
    off = off_reasons(facts, slots)
    if not default_start():
        return [
            f"{SLOTS_ENV}: slot {s!r} does not serve this setup: {why}"
            for s, why in off.items()
        ]
    if not SHIPPED_SLOTS:
        return [
            "no Muse Spark slot is shipped yet, so the flag would change nothing; "
            f"{SLOTS_ENV}= (empty) runs every step's stock code for a stock-parity check"
        ]
    if len(off) == len(slots):
        return ["no Muse Spark slot serves this setup:"] + [
            f"slot {s!r}: {why}" for s, why in off.items()
        ]
    return []


def server_facts() -> SetupFacts:
    """SetupFacts of this model process's server (the same on every rank)."""
    from sglang.srt.arg_groups.model_override_base import resolved_view
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_server_args

    from sgl_nvidia_mega.muse_spark.plan import setup_facts

    return setup_facts(
        resolved_view(get_server_args()),
        envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get(),
    )


def model_disable_reasons(model: Any) -> list[str]:
    """Why this loaded model cannot be served; empty when it can."""
    return []


def build_widths(widths: tuple[int, ...], facts: SetupFacts) -> tuple[int, ...]:
    """The widths the build serves. A server that runs target verify: those a decode
    CUDA graph captures (every width when that is not known). A PD prefill server
    runs no target verify: it reports the requested widths, which SGLang needs to
    install the forward, and never plans one."""
    if not facts.runs_target_verify or facts.max_verify_rows is None:
        return tuple(widths)
    return tuple(w for w in widths if w <= facts.max_verify_rows)


def decision_lines(facts: SetupFacts, slots: frozenset) -> list[str]:
    """What the build logs once on TP rank 0: the slots that run and each that is off."""
    if not default_start() and not slots:
        return [
            f"Muse Spark: {SLOTS_ENV} is empty: every step runs SGLang's stock code "
            "(stock-parity diagnostic)"
        ]
    off = off_reasons(facts, slots)
    lines = [f"Muse Spark: slots on {sorted(slots - off.keys()) or 'none'}"]
    lines += [f"Muse Spark: slot {s} off: {why}" for s, why in off.items()]
    if not facts.runs_target_verify:
        lines.append(
            "Muse Spark: PD prefill server: no target-verify step is planned; the "
            "widths are reported only so SGLang installs the forward"
        )
    return lines


class BuiltMuseSpark:
    """What SGLang calls for a covered step."""

    speculative_runtime_hooks = None
    draft_sampler: Optional[Callable] = None
    draft_loop: Optional[Callable] = None
    draft_extend: Optional[Callable] = None
    begin_draft_round: Optional[Callable] = None
    graph_variants = None

    def __init__(self, *, widths: tuple[int, ...], facts: SetupFacts, slots: frozenset):
        self.widths = tuple(sorted(widths))
        self.facts = facts
        self.slots = frozenset(slots)
        # a prefill server plans no target-verify step: no width is planned
        self.plan_by_width = (
            plan(self.widths, facts, self.slots, SLOT_RULES)
            if facts.runs_target_verify
            else {}
        )

    def summary(self) -> str:
        """What was built, for SGLang's startup line."""
        if not self.facts.runs_target_verify:
            return "PD prefill: no target-verify step planned"
        on = sorted(set().union(*(s.on for s in self.plan_by_width.values())))
        return f"slots {on}" if on else "no slot (every step runs SGLang's stock code)"

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Optional[Step]:
        """The step if this forward is covered, else None (SGLang's forward runs).

        Target verify only, and only as SGLang captures it (or eagerly under the
        spec's test switch)."""
        from sgl_nvidia_mega.muse_spark.spec import serves_this_step

        if (
            not self.plan_by_width
            or input_ids is None
            or pp_proxy_tensors is not None
            or not forward_batch.forward_mode.is_target_verify()
            or not serves_this_step()
        ):
            return None
        rows = int(input_ids.shape[0])
        return (
            Step(mode="target_verify", rows=rows)
            if rows in self.plan_by_width
            else None
        )

    def forward(self, step: Step, original: Callable, *args: Any, **kwargs: Any) -> Any:
        """The covered step: SGLang's forward, with this width's slots set for the
        hooks inside it."""
        token = STEP_PLAN.set(self.plan_by_width[step.rows])
        try:
            return original(*args, **kwargs)
        finally:
            STEP_PLAN.reset(token)


def build(model: Any, ctx: Any) -> BuiltMuseSpark:
    """The slots that serve this server, per covered width; logged once on TP rank 0."""
    from sglang.srt.runtime_context import get_parallel

    facts = server_facts()
    slots = requested_slots() & set(SHIPPED_SLOTS)
    slots -= off_reasons(facts, slots).keys()
    if get_parallel().tp_rank == 0:
        for line in decision_lines(facts, requested_slots() & set(SHIPPED_SLOTS)):
            logger.info(line)
    return BuiltMuseSpark(
        widths=build_widths(ctx.widths, facts), facts=facts, slots=slots
    )
