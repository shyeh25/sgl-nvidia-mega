# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp: Muse Spark serving plugins for GB300, registered as SGLang hooks.

Each subpackage hooks Muse Spark's forward or its DFlash draft through SGLang's ``HookRegistry``. They register from
this package, behind one switch:

``MUSE_VR_MSFP=<name>,<name>,...``: the plugins to register, by name (``ENTRIES``), in that order, before every
``components`` hook (hooks on a shared target therefore wrap in a fixed order). Each plugin keeps its own settings
(read at import or when it registers).

Some plugins are slots of ``--enable-nvidia-megakernel`` (``SLOT_PLUGINS``; their rules: ``runtime/slots.py``): they
register on GB300 whether or not the switch lists them, in their ``ORDER`` place among the listed ones, and pass
through until ``gate.on`` says the slot runs. Without the flag that means listed in the switch (``listed``), as before.

The plugins are built for GB300 (``sm_103``, ``spec.COMPONENT_ISAS["sm103"]``): on any other device none of them
registers and SGLang stays stock. The switch alone does not turn on ``sgl_compat`` / ``sgl_shims``
(``components._settings_present``): a server that runs these plugins without any megakernel component (a prefill
role) still runs without them. A plugin that cannot register reports why and leaves SGLang stock.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import sys

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/__init__.py": ("_current_plugin_source",),
    "srt/plugins/hook_registry.py": ("HookSource",),
}


logger = logging.getLogger(__name__)

SWITCH = "MUSE_VR_MSFP"

# plugin name -> (module under this package, its entry function)
ENTRIES: dict[str, tuple[str, str]] = {
    # the forward: attention, MoE, GEMMs and the collectives inside them
    "agx": ("agx.agx_plugin", "register"),
    "car16": ("car16.car16_plugin", "register"),
    "car16x": ("car16x.car16x_plugin", "register"),
    "db16": ("db16.db16_plugin", "register"),
    "dcl8q": ("dcl8q.dcl8q_plugin", "register"),
    "dmoe6": ("dmoe6.dmoe6_plugin", "register"),
    "dmoe8": ("dmoe8.dmoe8_plugin", "register"),
    "dswa": ("m11.dswa_plugin", "register"),
    "fmha4": ("fmha6.fmha4_plugin", "register"),
    "fxt1": ("fxt1.fxt1_plugin", "register"),
    "hop2aro": ("hop2aro.hop2aro_plugin", "register"),
    "hop3s1": ("hop3s1.hop3s1_plugin", "register"),
    "hop6finrt": ("hop6finrt.hop6finrt_plugin", "register"),
    "lmh1fn": ("lmh1fn.lmh1fn_plugin", "register"),
    "m9": ("m9.m9_plugin", "register"),
    "m11": ("m11.m11_plugin", "register"),
    "memcap_symm": ("memcap_symm.memcap_symm", "register"),
    "minlat": ("minlat.minlat_plugin", "register"),
    "mka": ("mka.mka_plugin", "register"),
    "mkb": ("mkb.mkb_plugin", "register"),
    "pfk2": ("pfk2.pfk2_plugin", "register"),
    "pt19": ("pt19.pt19_plugin", "register"),
    "skew2": ("skew2.skew2_plugin", "register"),
    # the DFlash draft and the speculative step
    "pfk": ("pfk.pfk_plugin", "register"),
    "draft2": ("draft2.draft2_plugin", "register"),
    "draft3": ("draft3.draft3_plugin", "register"),
    "draft5": ("draft5.draft5_plugin", "register"),
    "draft6": ("draft6.draft6_plugin", "register"),
    "draft12": ("draft12.draft12_plugin", "register"),
    "dtail1": ("dtail1.dtail1_plugin", "register"),
    "dtail2": ("dtail2.dtail2_plugin", "register"),
    "host2": ("host2w.host2_plugin", "register"),
    "host3": ("host3.host3_plugin", "register"),
    "mintail": ("mintail.mintail_plugin", "register"),
    "mintail3": ("vtails.mintail3_plugin", "register"),
    "mintail4": ("mintail4.mintail4_plugin", "register"),
}

# The slots of --enable-nvidia-megakernel among the plugins (runtime.SHIPPED_SLOTS)
SLOT_PLUGINS = frozenset(
    {
        "agx",
        "car16",
        "car16x",
        "draft2",
        "host2",
        "host3",
        "mintail",
        "mintail3",
        # the PD decode group
        "db16",
        "dmoe6",
        "dmoe8",
        "draft3",
        "draft6",
        "dtail1",
        "dtail2",
        "dswa",
        "fxt1",
        "hop2aro",
        "hop3s1",
        "hop6finrt",
        "m11",
        "m9",
        "mka",
        "mkb",
        "pt19",
        "skew2",
        # the PD prefill group
        "memcap_symm",
        # the last group
        "minlat",
        "mintail4",
        "draft5",
    }
)

# The order plugins on a shared target wrap in: every dev recipe lists its plugins in this order, and a slot plugin
# the switch does not list registers at its place here among the listed ones.
ORDER = (
    "agx",
    "car16",
    "car16x",
    "db16",
    "dcl8q",
    "dmoe6",
    "dmoe8",
    "draft12",
    "draft2",
    "draft3",
    "draft5",
    "draft6",
    "dtail1",
    "dtail2",
    "fmha4",
    "fxt1",
    "hop2aro",
    "hop3s1",
    "hop6finrt",
    "host2",
    "host3",
    "lmh1fn",
    "dswa",
    "m11",
    "m9",
    "memcap_symm",
    "minlat",
    "mintail",
    "mintail4",
    "mintail3",
    "mka",
    "mkb",
    "pfk",
    "pfk2",
    "pt19",
    "skew2",
)

# Plugins another plugin finds through sys.modules under a top-level name (skew2 reads m9_plugin): registered under
# that name too once imported.
ALIASES = {
    "m9": "m9_plugin",
}

_registered: dict[str, bool] | None = None
# Whether the plugins registered on this device (register_all's architecture check passed); None: not checked yet
_arch_ok: bool | None = None


def enabled() -> list[str]:
    return [x.strip() for x in os.environ.get(SWITCH, "").split(",") if x.strip()]


@functools.lru_cache(maxsize=None)
def listed(name: str) -> bool:
    """Whether the switch lists ``name`` (read once per process): a slot plugin's opt-in without the flag."""
    return name in enabled()


def slot_on(name: str, legacy=None) -> bool:
    """Whether slot plugin ``name`` runs: the flag's decision with the flag; without it, listed in the switch (and
    ``legacy()``, the plugin's own old switch, when given)."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(name, lambda: listed(name) and (legacy is None or legacy()))


def flag_decides() -> bool:
    """Whether the flag decides the slots in this process (its constants replace the old variables)."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.flag_build()


@functools.lru_cache(maxsize=None)
def facts():
    """The server's setup facts (``runtime.server_facts``), for the per-setup constants a slot plugin takes under the
    flag in place of its old variables (call it only once ``flag_decides()``: the arguments are published)."""
    from sgl_nvidia_mega.muse_spark.runtime import server_facts

    return server_facts()


def arch_ok() -> bool:
    """Whether the plugins registered on this device (GB300); False before register_all."""
    return bool(_arch_ok)


def registered(name: str) -> bool:
    """Whether plugin ``name`` registered in this process because the switch lists it."""
    return bool(_registered and _registered.get(name))


def _with_slots(names: list[str]) -> list[str]:
    """The listed plugins in their order, with each slot plugin they do not list at its ``ORDER`` place."""
    rank = {n: i for i, n in enumerate(ORDER)}
    out = list(names)
    for slot in sorted(SLOT_PLUGINS - set(out), key=rank.__getitem__):
        at = next(
            (i for i, n in enumerate(out) if rank.get(n, len(ORDER)) > rank[slot]),
            len(out),
        )
        out.insert(at, slot)
    return out


def _arch_refusal() -> str | None:
    """Why the plugins must not register on this device (None: they may); the GB300 set's architecture check."""
    from sgl_nvidia_mega.muse_spark import components

    try:
        return components._set_refusal("sm103")
    except Exception as e:  # noqa: BLE001 - unknown architecture: stay stock
        return f"architecture check failed: {type(e).__name__}: {e}"


def _plugin_source(name: str):
    """Make HookRegistry name the plugin as each hook's source (the engage logs keep their ``plugin=`` names)."""
    from sglang.srt.plugins import _current_plugin_source
    from sglang.srt.plugins.hook_registry import HookSource

    var = _current_plugin_source
    return var, var.set(HookSource(plugin_name=name, dist_name="sgl-nvidia-mega"))


def register_all() -> dict[str, bool]:
    """Register the plugins named by MUSE_VR_MSFP, once, in that order; returns name -> registered."""
    global _registered
    if _registered is not None:
        return _registered
    from sgl_nvidia_mega.muse_spark.components import bed

    _registered = {}
    names = enabled()
    # a slot plugin registers on GB300 whether or not the switch lists it (the flag may run it)
    refusal = _arch_refusal()
    global _arch_ok
    _arch_ok = refusal is None
    if refusal is not None:
        for name in names:
            bed.report(f"msfp:{name}", False, reason=refusal)
            _registered[name] = False
        names = []
    order = _with_slots(names) if refusal is None else []
    if refusal is None:
        # The fawx overlay (full_attn_wide's fawxm variant) on every GB300: it passes through unless it runs
        source = None
        try:
            source = _plugin_source("msfp_overlays")
            from sgl_nvidia_mega.muse_spark.msfp import overlays

            overlays.register_fawx()
        except Exception as e:  # noqa: BLE001 - the slot's fawxm variant stays stock
            logger.warning(
                "msfp: the fawx overlay did not register: %s: %s", type(e).__name__, e
            )
        finally:
            if source is not None:
                source[0].reset(source[1])
    if names:
        # The source overlays first: their code runs inside the stock functions, under every plugin's hooks.
        var, token = _plugin_source("msfp_overlays")
        try:
            from sgl_nvidia_mega.muse_spark.msfp import overlays

            done = overlays.register()
            bed.report("msfp:overlays", True, reason=",".join(done))
            _registered["overlays"] = True
        except Exception as e:  # noqa: BLE001
            bed.report(
                "msfp:overlays",
                False,
                reason=f"registration failed: {type(e).__name__}: {e}",
            )
            _registered["overlays"] = False
        finally:
            var.reset(token)
    for name in order:
        if name not in names:
            # a slot plugin the switch does not list: its hooks pass through until the flag runs the slot
            _register_slot(name)
            continue
        if name not in ENTRIES:
            bed.report(f"msfp:{name}", False, reason="not a ported plugin")
            _registered[name] = False
            continue
        module, entry = ENTRIES[name]
        var, token = _plugin_source(name)
        try:
            mod = importlib.import_module(f"{__name__}.{module}")
            if name in ALIASES:
                sys.modules.setdefault(ALIASES[name], mod)
            getattr(mod, entry)()
            ok = True
            bed.report(f"msfp:{name}", True)
        except Exception as e:  # noqa: BLE001 - a failed opt-in leaves SGLang stock
            bed.report(
                f"msfp:{name}",
                False,
                reason=f"registration failed: {type(e).__name__}: {e}",
            )
            ok = False
        finally:
            var.reset(token)
        _registered[name] = ok
    if _registered:
        logger.info(
            "msfp: %d of %d plugins registered: %s",
            sum(_registered.values()),
            len(_registered),
            [k for k, v in _registered.items() if v],
        )
    return _registered


def _register_slot(name: str) -> None:
    """Register an unlisted slot plugin's hooks (its HOOK_REFUSAL tells the flag's build whether they did)."""
    module, entry = ENTRIES[name]
    source = None
    try:
        source = _plugin_source(name)
        mod = importlib.import_module(f"{__name__}.{module}")
        getattr(mod, entry)()
    except Exception as e:  # noqa: BLE001 - the slot stays off (the build reads HOOK_REFUSAL)
        logger.warning(
            "msfp: slot plugin %s did not register: %s: %s", name, type(e).__name__, e
        )
    finally:
        if source is not None:
            source[0].reset(source[1])
