# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark slots that are not in the target-verify step, on CPU: each rule on the seven served points, the
slots one needs, the decision hooks get before the build (and the build's check that it matches), and the msfp
plugins that are slots: they register without MUSE_VR_MSFP, keep the order the dev recipes list them in, pass through
until the slot runs, and keep their old switches without the flag."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.server_args import ServerArgs

from sgl_nvidia_mega.muse_spark import gate, msfp, plan, runtime
from sgl_nvidia_mega.muse_spark.runtime import slots as rules

TP16_GROUP = {
    "agx",
    "car16",
    "car16x",
    "draft2",
    "host2",
    "host3",
    "mintail",
    "mintail3",
    "selector_proj_overlap",
}


def _graphs(max_bs, disabled=False):
    cfg = with_phase(default_cuda_graph_config(), Phase.DECODE, max_bs=max_bs)
    if disabled:
        cfg = with_phase(cfg, Phase.DECODE, backend=Backend.DISABLED)
    return cfg


COMMON = dict(
    model_path="dummy",
    enable_nvidia_megakernel=True,
    quantization="modelopt_fp4",
    moe_runner_backend="flashinfer_trtllm",
    kv_cache_dtype="fp8_e4m3",
    speculative_algorithm="DFLASH",
    speculative_num_draft_tokens=8,
    page_size=128,
)
POINTS = {
    "tp4_c64": dict(tp_size=4, ep_size=4, cuda_graph_config=_graphs(34)),
    "tp8_c4": dict(tp_size=8, ep_size=8, nnodes=2, cuda_graph_config=_graphs(1)),
    "tp16_c4": dict(tp_size=16, ep_size=16, nnodes=4, cuda_graph_config=_graphs(1)),
    "pd_prefill": dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        cuda_graph_config=_graphs(64, disabled=True),
    ),
    "pd_decode": dict(
        disaggregation_mode="decode",
        tp_size=8,
        ep_size=8,
        nnodes=2,
        cuda_graph_config=_graphs(64),
    ),
}


def _facts(point, **args):
    return plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **POINTS[point], **args})), False
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    # a register() below marks its module's hooks registered: restore that for the other tests
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    msfp.listed.cache_clear()
    msfp.facts.cache_clear()
    gate.reset()
    yield
    gate.reset()
    msfp.listed.cache_clear()
    msfp.facts.cache_clear()


# ---- the rules ----


@pytest.mark.parametrize(
    "point, on",
    [
        ("tp16_c4", TP16_GROUP),
        # the 16-rank kernels (car16, car16x, draft2) serve TP16 only
        ("tp8_c4", TP16_GROUP - {"car16", "car16x", "draft2"}),
        ("pd_decode", TP16_GROUP - {"car16", "car16x", "draft2"}),
        ("tp4_c64", TP16_GROUP - {"car16", "car16x", "draft2"}),
        # a PD prefill server runs no decode round
        ("pd_prefill", set()),
    ],
)
def test_each_point_runs_the_tp16_group_slots_built_for_it(point, on):
    facts = _facts(point)
    assert TP16_GROUP - runtime.off_reasons(facts, frozenset(TP16_GROUP)).keys() == on


def test_every_slot_has_a_rule_a_hook_module_and_a_place():
    assert set(runtime.SHIPPED_SLOTS) == set(runtime.SLOT_RULES)
    assert TP16_GROUP <= set(runtime.SHIPPED_SLOTS)
    for slot, rule in runtime.SLOT_RULES.items():
        if rule.where != plan.IN_STEP:
            assert slot in rules.MODULES, slot
    assert msfp.SLOT_PLUGINS <= set(runtime.SHIPPED_SLOTS)
    assert msfp.SLOT_PLUGINS <= set(msfp.ENTRIES) and set(msfp.ENTRIES) == set(
        msfp.ORDER
    )


@pytest.mark.parametrize(
    "tp, agx, mintail3",
    [(2, False, True), (4, True, True), (8, True, True), (16, True, True)],
)
def test_the_tp_rules(tp, agx, mintail3):
    f = _facts("tp16_c4", tp_size=tp, ep_size=tp)
    assert (rules.RULES["agx"].setup(f) == "") is agx
    assert (rules.RULES["mintail3"].setup(f) == "") is mintail3
    for slot in ("car16", "car16x", "draft2"):
        assert (rules.RULES[slot].setup(f) == "") is (tp == 16)
    assert "TP8 (the kernel serves tensor-parallel groups of [16])" in rules.RULES[
        "car16x"
    ].setup(_facts("tp8_c4"))


def test_draft2_needs_car16x(monkeypatch):
    monkeypatch.setenv(runtime.SLOTS_ENV, "draft2")
    assert runtime.slot_reasons() == [
        f"{runtime.SLOTS_ENV}: slot 'draft2' needs slot 'car16x'"
    ]
    monkeypatch.setenv(runtime.SLOTS_ENV, "draft2,car16x")
    assert runtime.slot_reasons() == []


# ---- the decision before the build ----


def _published(monkeypatch, early):
    import sglang.srt.runtime_context as rc

    calls = []
    monkeypatch.setattr(
        rc,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda name: True),
    )
    monkeypatch.setattr(runtime, "early_slots", lambda: calls.append(1) or early)
    return calls


def test_before_publish_the_old_switches_decide(monkeypatch):
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        rc,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda name: False),
    )
    assert gate.on("agx", lambda: True) and not gate.on("agx", lambda: False)
    assert not gate.flag_build() and gate.early() is None


def test_hooks_before_the_build_read_the_flags_decision_once(monkeypatch):
    calls = _published(monkeypatch, frozenset({"agx"}))
    assert gate.on("agx", lambda: False) and not gate.on("car16x", lambda: True)
    assert gate.flag_build() and gate.early() == {"agx"}
    assert calls == [1]  # read once
    gate.activate({"agx", "verify_mk"})
    assert gate.on("verify_mk", lambda: False)


def test_without_the_flag_the_old_switches_decide_after_publish(monkeypatch):
    calls = _published(monkeypatch, None)
    assert gate.on("agx", lambda: True) and not gate.on("agx", lambda: False)
    assert not gate.flag_build() and calls == [1]


def test_the_build_must_reach_the_decision_hooks_took(monkeypatch):
    for slot, module in rules.MODULES.items():
        monkeypatch.setattr(
            importlib.import_module(module),
            "HOOK_REFUSAL",
            "" if slot in TP16_GROUP else "not in this test",
        )
    from sgl_nvidia_mega.muse_spark.components import draft_candidates
    from sgl_nvidia_mega.muse_spark.sm103 import verify_mk

    monkeypatch.setattr(draft_candidates, "HOOK_REFUSAL", "")
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp16_c4"))
    monkeypatch.setattr(verify_mk, "install_slot", lambda model: None)
    widths = SimpleNamespace(widths=tuple(range(8, plan.MAX_ROWS + 1, 8)))
    _published(monkeypatch, frozenset(TP16_GROUP - {"agx"}))
    assert not gate.on("agx", lambda: True)
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ),
        pytest.raises(RuntimeError, match="hooks before it decided"),
    ):
        runtime.build("model", widths)
    gate.reset()
    _published(monkeypatch, frozenset(TP16_GROUP | {"draft_candidates"}))
    assert gate.on("agx", lambda: False)
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_rank=0),
    ):
        built = runtime.build("model", widths)
    assert built.slots == TP16_GROUP | {"verify_mk", "draft_candidates"}


# ---- the msfp slot plugins ----

TP16_RECIPE = "agx,car16,car16x,draft2,host2,host3,minlat,mintail,mintail4,mintail3"


def test_the_registration_order_keeps_every_recipes_order():
    tp16 = TP16_RECIPE.split(",")
    assert [n for n in msfp._with_slots(tp16) if n in tp16] == tp16
    # the TP16 recipe with the flag lists only its other plugins: the slots take their places
    assert [n for n in msfp._with_slots(["minlat", "mintail4"]) if n in tp16] == tp16
    pd = "agx,dmoe6,dmoe8,draft3,draft5,draft6,dtail1,dtail2,host2,lmh1fn,dswa,m11,m9,mintail,mka,mkb".split(
        ","
    )
    got = msfp._with_slots(pd)
    assert [n for n in got if n in pd] == pd
    rank = {n: i for i, n in enumerate(msfp.ORDER)}
    for recipe in (pd, TP16_RECIPE.split(",")):
        assert recipe == sorted(recipe, key=rank.__getitem__)
    assert msfp._with_slots([])[:3] == ["agx", "car16", "car16x"]


@pytest.fixture
def hooks(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **kw: seen.setdefault(target, []).append(hook),
    )
    return seen


@pytest.mark.parametrize("name", sorted(msfp.SLOT_PLUGINS))
def test_a_slot_plugin_registers_without_the_switch(name, hooks, monkeypatch):
    monkeypatch.delenv(msfp.SWITCH, raising=False)
    module, entry = msfp.ENTRIES[name]
    mod = importlib.import_module(f"{msfp.__name__}.{module}")
    monkeypatch.setattr(mod, "HOOK_REFUSAL", "the hook did not register at plugin load")
    getattr(mod, entry)()
    assert mod.HOOK_REFUSAL == "" and hooks
    assert not msfp.slot_on(name)  # no flag, not listed
    gate.activate({name})
    assert msfp.slot_on(name)
    gate.activate(set())
    assert not msfp.slot_on(name)


def test_unlisted_slot_plugins_register_on_gb300_only(monkeypatch, hooks):
    from sgl_nvidia_mega.muse_spark import components
    from sgl_nvidia_mega.muse_spark.components import bed

    monkeypatch.setattr(msfp, "_registered", None)
    monkeypatch.setattr(bed, "report", lambda *a, **k: None)
    monkeypatch.setenv(msfp.SWITCH, "minlat")
    monkeypatch.setattr(components, "_capability", lambda: (10, 3))
    done = []
    monkeypatch.setattr(msfp, "_register_slot", done.append)
    monkeypatch.setattr(
        msfp, "ENTRIES", {**msfp.ENTRIES, "minlat": ("agx.agx_plugin", "register")}
    )
    msfp.register_all()
    assert done == [n for n in msfp.ORDER if n in msfp.SLOT_PLUGINS]
    monkeypatch.setattr(msfp, "_registered", None)
    monkeypatch.setattr(components, "_capability", lambda: (9, 0))
    done.clear()
    assert msfp.register_all() == {"minlat": False} and done == []


def test_without_the_flag_a_slot_plugin_keeps_its_switches(monkeypatch):
    agx = importlib.import_module(f"{msfp.__name__}.agx.agx_plugin")
    host3 = importlib.import_module(f"{msfp.__name__}.host3.host3_plugin")
    host2 = importlib.import_module(f"{msfp.__name__}.host2w.host2_plugin")
    monkeypatch.setenv(msfp.SWITCH, "agx,host2,host3")
    monkeypatch.setattr(agx, "_ON", False)
    monkeypatch.setattr(agx, "_WORLDS", {8})
    monkeypatch.setattr(host2, "_GLUE", False)
    assert not agx._on() and agx._worlds() == {8}
    assert host3._on(True) and not host3._on(False)
    assert host2._on() and not host2._glue_on()
    # with the flag: the slot decides, every lever and size it is built for
    gate.activate({"agx", "host2", "host3"})
    assert agx._on() and agx._worlds() == {4, 8, 16}
    assert host3._on(False) and host2._glue_on()
    gate.activate(set())
    assert not (agx._on() or host3._on(True) or host2._on())


def test_host2_and_host3_log_what_runs_not_the_old_switch(monkeypatch, caplog):
    host3 = importlib.import_module(f"{msfp.__name__}.host3.host3_plugin")
    host2 = importlib.import_module(f"{msfp.__name__}.host2w.host2_plugin")
    monkeypatch.setattr(host3, "_STATE", {})
    monkeypatch.setattr(host2, "_GLUE_STATE", {})
    monkeypatch.setattr(host2, "_GLUE", False)
    gate.activate({"host2", "host3"})
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert host3._on(False, "cacc") and host2._glue_on()
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "host3 cacc runs=True (via the flag's slot)",
        "host2 draft_glue runs=True (via the flag's slot)",
    ]


@pytest.mark.parametrize("name", ["agx.agx_plugin", "car16x.car16x_plugin"])
def test_the_jit_build_directory_follows_the_extension_cache(monkeypatch, name):
    mod = importlib.import_module(f"{msfp.__name__}.{name}")
    own = "AGX_BUILD" if name.startswith("agx") else "CAR16X_BUILD"
    monkeypatch.delenv(own, raising=False)
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    assert mod._build_dir().startswith("/tmp/")
    # the recipe's JIT cache: load_inline builds under it (build_directory=None)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", "/cache/torch_ext")
    assert mod._build_dir() is None
    # the plugin's own variable still wins during the transition
    monkeypatch.setenv(own, "/cache/own")
    assert mod._build_dir() == "/cache/own"


def test_car16_changes_the_16_rank_table_only_when_it_runs(monkeypatch):
    from collections import namedtuple

    import torch

    car16 = importlib.import_module(f"{msfp.__name__}.car16.car16_plugin")
    H = namedtuple("H", "one_shot_push_threshold two_shot_push_threshold")
    C = namedtuple("C", "graph eager")
    stock = C(H(256 << 10, 0), H(256 << 10, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(torch.version, "hip", None)
    assert car16._cfg_around(lambda w: stock, 16) is stock  # no flag, not listed
    gate.activate({"car16"})
    fixed = car16._cfg_around(lambda w: stock, 16)
    assert fixed.graph.two_shot_push_threshold == car16.TWO_SHOT_PUSH_BYTES
    assert car16._cfg_around(lambda w: stock, 8) is stock


def test_draft2_defers_only_its_layers_projections():
    d2 = importlib.import_module(f"{msfp.__name__}.draft2.draft2_plugin")
    mine, other = object(), object()
    seen = []

    def original(lin, x, skip_all_reduce=False, *a, **kw):
        seen.append((lin, skip_all_reduce))

    d2._defer_forward(mine)
    d2._row_forward_around(original, mine, "x")
    d2._DEFER[0] = True
    try:
        d2._row_forward_around(original, mine, "x")
        d2._row_forward_around(original, other, "x")
    finally:
        d2._DEFER[0] = False
        d2._st["deferred"].discard(id(mine))
    assert seen == [(mine, False), (mine, True), (other, False)]


def test_mintail3_yields_to_dtail1(monkeypatch):
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    gate.activate({"mintail3"})
    assert m3._on()
    gate.activate({"mintail3", "dtail1"})
    assert not m3._on()
    gate.reset()
    monkeypatch.setenv(msfp.SWITCH, "mintail3,dtail1")
    msfp.listed.cache_clear()
    assert not m3._on()  # without the flag: dtail1 listed


def test_mintail3_hooks_the_accept_through_the_registry(hooks):
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    m3.register()
    target = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._selector_sampling_accept"
    assert hooks[target] == [m3._ssa_around]
    assert "types" not in vars(m3)  # no instance override left
    called = []
    m3._ssa_around(lambda w, **kw: called.append(kw), "worker", next_token_logits="t")
    assert called == [{"next_token_logits": "t"}]


def test_selector_proj_overlap_registers_and_follows_the_slot(hooks, monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103 import selector_proj_overlap as spo

    monkeypatch.setattr(spo, "pins_match", lambda: (True, ""))
    monkeypatch.delenv("MUSE_VR_SELECTOR_PROJ_OVERLAP", raising=False)
    spo.bed.flag.cache_clear()
    assert spo.register() is False and spo.HOOK_REFUSAL == ""
    assert not spo._on()
    gate.activate({"selector_proj_overlap"})
    assert spo._on()
    spo.bed.flag.cache_clear()


def test_the_module_is_importable_without_cuda():
    assert "sgl_nvidia_mega.muse_spark.runtime.slots" in sys.modules
