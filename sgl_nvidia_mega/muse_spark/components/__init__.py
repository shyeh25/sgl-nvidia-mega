# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark kernels, registered as hooks on SGLang's own forward.

Each component replaces one call inside SGLang's forward -- a norm, an attention call, a boundary reduction --
through ``sglang.srt.plugins.hook_registry``. Each is a slot of ``--enable-nvidia-megakernel`` (``SLOT_COMPONENTS``;
their rules: ``runtime/slots.py``): its hooks register at plugin load on an architecture it is built for and pass
through until the flag's build runs the slot (``gate``). Without the flag every hook passes through.

ORDER IS LOAD-BEARING. Several components hook the same call and must wrap each other in a fixed order; the comments
on COMPONENTS say which and why. Do not sort this list.

A component that cannot engage -- a pinned SGLang source that has moved, a model that does not match -- reports why
and leaves SGLang stock. It never half-engages.

``muse_spark/sm103`` holds the components built for GB300 only (``SM103``): the loader reads the device's
architecture once, through NVML, and registers that set only on an architecture ``spec.COMPONENT_ISAS`` lists for it.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
from pathlib import Path

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/compile/paths.py": ("DEFAULT_INCLUDE",),
}


logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_OVERRIDE_INCLUDE = _HERE / "include"
# sha256 of python/sglang/kernels/jit/include/sgl_kernel/warp.cuh at the pinned SGLang revision
_UPSTREAM_WARP_SHA256 = (
    "a4dbbd6a40780cd5f7b815f001ead3b4dccb8cfdb3532937951ccf71a4a747a6",
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db",
)
# sha256 of the same header once upstream carries the fix itself (SGLang PR #44137, on main): byte-identical to this
# plugin's copy without its attribution lines, so there is nothing to override
_UPSTREAM_WARP_FIXED_SHA256 = (
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db"
)
_state: dict = {"engaged": None, "warp_fixed_upstream": False}

# Order matters; see the module docstring.
COMPONENTS = (
    "ctx_kv_counter",  # a HookRegistry hook on FlashInfer's context function
    "ctx_proj_overlap",
    "ctx_proj_prefill",  # after ctx_proj_overlap: its projection hook takes only the tensor its SP exit handed out
    "draft_candidates",
    "draft_boundary",
    "draft_attn",
    "draft_kv_append",
    "input_norm",
    "verify_mk",  # wraps layer instances at build, outside every class-level hook
    "verify_attn",
    "prefill_qkn",
    "draft_topk",  # not a slot: MUSE_VR_DRAFT_TOPK only, until the #156 decision (no shipped recipe sets it)
    "selector_proj_overlap",
)

# The slots of --enable-nvidia-megakernel (runtime.SHIPPED_SLOTS): their hooks register on an architecture they are
# built for and pass through until the flag's build runs them (gate).
SLOT_COMPONENTS = frozenset(
    {
        "verify_mk",
        "draft_candidates",
        "draft_boundary",
        "selector_proj_overlap",
        "ctx_kv_counter",
        "input_norm",
        "prefill_qkn",
        "ctx_proj_prefill",
        "ctx_proj_overlap",
        "verify_attn",  # the full_attn_wide and swa_t slots
        "draft_attn",
        "draft_kv_append",
    }
)


# The GB300-only set: components whose code lives in muse_spark/sm103, built for the architectures spec.COMPONENT_ISAS
# lists for it. verify_mk runs TensorRT-LLM's decode megakernel built for sm_103a there.
SM103 = frozenset(
    {
        "verify_mk",
        "ctx_kv_counter",
        "draft_attn",
        "draft_topk",
        "selector_proj_overlap",
    }
)
SM103_PACKAGE = "sgl_nvidia_mega.muse_spark.sm103"

# spec.COMPONENT_ISAS key -> (members, package, name in the loader's reports)
ARCH_SETS = {
    "sm103": (SM103, SM103_PACKAGE, "sm103"),
}

_registered: dict[str, bool] | None = None


def _capability() -> tuple[int, int] | None:
    """This node's GPU compute capability, or None. Read through NVML, so loading the components never initializes
    CUDA in the process."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return int(major), int(minor)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no NVML: the architecture is unknown
        return None


def _set_refusal(key: str) -> str | None:
    """Why architecture set ``key`` (``ARCH_SETS``) must not register on this node (None: it may). Read once per
    process, and only when some component setting is present."""
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    cc = _capability()
    isa = f"sm_{cc[0]}{cc[1]}" if cc else None
    if isa in COMPONENT_ISAS[key]:
        return None
    return (
        f"the {ARCH_SETS[key][2]} set is built for {sorted(COMPONENT_ISAS[key])}; "
        f"this device is {isa or 'unknown (no NVML)'}"
    )


def _engage_warp_redux_volatile() -> bool:
    import sglang.kernels.jit.utils.compile.paths as paths

    upstream = Path(paths.DEFAULT_INCLUDE[-1]) / "sgl_kernel" / "warp.cuh"
    try:
        digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    except OSError as e:
        logger.error(
            "muse_spark: cannot read %s (%s); warp_redux_volatile NOT engaged",
            upstream,
            e,
        )
        return False
    if digest == _UPSTREAM_WARP_FIXED_SHA256:
        _state["warp_fixed_upstream"] = (
            True  # the installed header already has the fix: no override needed
        )
        return False
    if digest != _UPSTREAM_WARP_SHA256:
        logger.error(
            "muse_spark: %s sha256 %s does not match the pinned %s; warp_redux_volatile NOT engaged",
            upstream,
            digest[:16],
            _UPSTREAM_WARP_SHA256[:16],
        )
        return False
    inc = str(_OVERRIDE_INCLUDE)
    if inc not in paths.DEFAULT_INCLUDE:
        paths.DEFAULT_INCLUDE.insert(
            0, inc
        )  # in place: modules that imported the list see the change
    return True


def register_all() -> dict[str, bool]:
    """Register every component once; returns name -> engaged.

    A component that raises is recorded as not engaged and SGLang stays stock
    for it: a failed opt-in must never take the server down.
    """
    global _registered
    if _registered is not None:
        return _registered
    # The msfp plugins register first: as separate SGLang plugins their hooks were registered before this package's
    # (their entry points sat ahead of it on PYTHONPATH), so hooks on a shared target wrap in the same order.
    from sgl_nvidia_mega.muse_spark import msfp

    msfp.register_all()
    if _state["engaged"] is None:
        from . import bed, sgl_compat

        # Engine modules that moved between SGLang layouts stay importable under the names components use, and the
        # method boundaries components hook exist (sgl_shims: exact splits of SGLang's own code). In every process:
        # the slots' hooks register at plugin load (they pass through until the flag runs them), and HookRegistry
        # resolves their targets right after.
        try:
            aliases = sgl_compat.install_aliases()
            bed.report(
                "sgl_compat",
                True,
                layout=sgl_compat.layout(),
                aliases=sorted(aliases),
            )
            from . import sgl_shims

            sgl_shims.install()  # main layout at a checked revision only; records its own decision
        except Exception as e:  # noqa: BLE001 - components that need a missing alias step aside on their own
            bed.report(
                "sgl_compat",
                False,
                layout=sgl_compat.layout(),
                reason=f"{type(e).__name__}: {e}",
            )
        _state["engaged"] = _engage_warp_redux_volatile()
        if _state["warp_fixed_upstream"]:
            bed.report(
                "warp_redux_volatile",
                False,
                reason="the installed warp.cuh already carries the fix",
            )
        else:
            bed.report("warp_redux_volatile", _state["engaged"])
    from sgl_nvidia_mega.muse_spark.components import bed

    # An architecture set registers only on an architecture it is built for.
    off = {}
    for key in ARCH_SETS:
        try:
            off[key] = _set_refusal(key)
        except Exception as e:  # noqa: BLE001 - this set stays off; the GB300 set registers as before
            off[key] = f"architecture check failed: {type(e).__name__}: {e}"
        if off[key] is not None:
            bed.report(key, False, reason=off[key])
    _registered = {}
    for name in COMPONENTS:
        keys = [k for k, (members, _, _) in ARCH_SETS.items() if name in members]
        key = next((k for k in keys if off[k] is None), keys[0] if keys else None)
        if key is not None and off[key] is not None:
            _registered[name] = False
            continue
        module = (
            f"{ARCH_SETS[key][1]}.{name}" if key is not None else f"{__name__}.{name}"
        )
        try:
            mod = importlib.import_module(module)
            ok = bool(mod.register())
        except Exception as e:  # noqa: BLE001 - a component that fails to register leaves SGLang stock
            bed.report(
                name, False, reason=f"registration failed: {type(e).__name__}: {e}"
            )
            ok = False
        _registered[name] = ok
    # The msfp per-instance overrides wrap every hook on their methods (as the instance attributes they replace did):
    # registered last, on the architecture the msfp plugins registered on
    if msfp.arch_ok():
        try:
            from sgl_nvidia_mega.muse_spark.msfp import instance_hooks

            instance_hooks.register()
        except Exception as e:  # noqa: BLE001 - a plugin that overrides an instance then refuses at its push
            logger.warning(
                "muse_spark: the msfp instance hooks did not register: %s: %s",
                type(e).__name__,
                e,
            )
    on = sorted(k for k, v in _registered.items() if v)
    logger.info(
        "muse_spark: %d of %d components engaged: %s", len(on), len(COMPONENTS), on
    )
    return _registered
