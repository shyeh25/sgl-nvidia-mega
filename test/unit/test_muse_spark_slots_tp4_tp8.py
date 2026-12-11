# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The TP4 / TP8 group of Muse Spark slots, on CPU: each rule on the served points, full_attn_wide running beside
verify_mk and as the fawx overlay at 2 KV heads per rank, the settings each slot runs with under the flag (and the old switches without it), and hooks that register
without their switches and pass through until the slot runs."""

from __future__ import annotations

import importlib

import pytest
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.server_args import ServerArgs

from sgl_nvidia_mega.muse_spark import gate, plan, runtime
from sgl_nvidia_mega.muse_spark.runtime import slots as rules

GROUP = {
    "ctx_kv_counter",
    "input_norm",
    "prefill_qkn",
    "ctx_proj_prefill_shard",
    "ctx_proj_overlap",
    "full_attn_wide",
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
    "tp4_c64": dict(
        tp_size=4, ep_size=4, enable_layernorm_sp=True, cuda_graph_config=_graphs(34)
    ),
    "tp8_c4": dict(
        tp_size=8,
        ep_size=8,
        nnodes=2,
        enable_layernorm_sp=True,
        cuda_graph_config=_graphs(1),
    ),
    "tp16_c4": dict(tp_size=16, ep_size=16, nnodes=4, cuda_graph_config=_graphs(1)),
    "pd_prefill": dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        enable_layernorm_sp=True,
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
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    gate.reset()
    yield
    gate.reset()


# ---- the rules ----


@pytest.mark.parametrize(
    "point, on",
    [
        ("tp4_c64", GROUP),
        # one-request verify steps never reach full_attn_wide's break-even
        ("tp8_c4", GROUP - {"full_attn_wide"}),
        # no --enable-layernorm-sp: no sequence-parallel exit to shard
        ("tp16_c4", GROUP - {"full_attn_wide", "ctx_proj_prefill_shard"}),
        # a PD prefill server runs no decode or verify forward
        ("pd_prefill", {"ctx_kv_counter", "prefill_qkn", "ctx_proj_prefill_shard"}),
        # a PD decode server runs no prefill pass (full_attn_wide runs as the fawxm overlay from 2 requests)
        (
            "pd_decode",
            {"ctx_kv_counter", "input_norm", "ctx_proj_overlap", "full_attn_wide"},
        ),
    ],
)
def test_each_point_runs_the_group_slots_built_for_it(point, on):
    facts = _facts(point)
    assert GROUP - runtime.off_reasons(facts, frozenset(GROUP)).keys() == on


def test_the_group_is_shipped_with_its_hook_modules():
    assert GROUP <= set(runtime.SHIPPED_SLOTS)
    assert GROUP <= set(rules.MODULES)
    assert "full_attn_wide" in runtime.NUMERICS_CHANGE_SLOTS
    assert not (GROUP - {"full_attn_wide"}) & runtime.NUMERICS_CHANGE_SLOTS


def test_the_facts_carry_layernorm_sp():
    assert _facts("tp4_c64").layernorm_sp and not _facts("tp16_c4").layernorm_sp
    assert _facts("pd_prefill").runs_prefill and not _facts("pd_decode").runs_prefill


def test_full_attn_wide_starts_at_the_kernels_break_even():
    from sgl_nvidia_mega.muse_spark.components.ops import full_attn_wide as op

    assert rules.FULL_ATTN_WIDE_MIN_REQS == min(op.BREAK_EVEN_REQUESTS.values())
    rule = rules.RULES["full_attn_wide"].setup
    assert rule(_facts("tp4_c64", cuda_graph_config=_graphs(9))) == ""
    assert "pays off from 9 requests" in rule(
        _facts("tp4_c64", cuda_graph_config=_graphs(8))
    )
    assert "attention backend" in rule(_facts("tp4_c64", attention_backend="triton"))


def test_full_attn_wide_runs_beside_verify_mk(monkeypatch):
    """verify_mk serves the one-request steps, full_attn_wide (fawxm at 2 KV heads per rank) from 2 requests: both
    run on a PD decode server; skew2's windows yield to verify_mk's."""
    for module in rules.MODULES.values():
        monkeypatch.setattr(importlib.import_module(module), "HOOK_REFUSAL", "")
    slots, off = runtime._decide(_facts("pd_decode"))
    assert {"verify_mk", "full_attn_wide", "rwp"} <= slots
    assert off["skew2"].startswith("verify_mk runs on this server")
    slots, off = runtime._decide(_facts("tp4_c64"))
    assert "full_attn_wide" in slots and "verify_mk" not in slots


def test_full_attn_wide_starts_at_2_requests_where_fawxm_serves():
    rule = rules.RULES["full_attn_wide"].setup
    assert rules.fawx_serves(_facts("pd_decode")) and not rules.fawx_serves(
        _facts("tp4_c64")
    )
    assert rule(_facts("pd_decode", cuda_graph_config=_graphs(2))) == ""
    assert "pays off from 2 requests" in rule(
        _facts("pd_decode", cuda_graph_config=_graphs(1))
    )
    # TP16: 1 KV head per rank, the component kernel's break-even
    assert "pays off from 9 requests" in rule(_facts("tp16_c4"))


def test_ctx_proj_prefill_needs_sequence_parallel_prefill():
    rule = rules.RULES["ctx_proj_prefill_shard"].setup
    assert "--enable-layernorm-sp" in rule(_facts("tp16_c4"))
    assert "runs no prefill pass" in rule(_facts("pd_decode", enable_layernorm_sp=True))


# ---- the settings under the flag ----


def test_ctx_proj_overlap_runs_its_sub_modes_on_the_one_request_block(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_overlap as cpo

    for var in ("SHARD", "SHARD_PIN", "SIDE_GATHER", "SIDE_KV"):
        monkeypatch.delenv(f"MUSE_VR_CTX_PROJ_OVERLAP_{var}", raising=False)
    monkeypatch.setenv(cpo.ENV_PIN_ROWS, "16-32")
    monkeypatch.setenv(cpo.ENV_SHARD_MAX_ROWS, "64")
    cpo.bed.flag.cache_clear()
    cpo.bed.env_int.cache_clear()
    # without the flag: the switches (all off here) and their ranges
    assert not cpo._sub("shard") and not cpo._pin_mode()
    assert cpo._shard_max_rows() == 64
    assert cpo._pin_rows(64) == [16, 24, 32]
    gate.activate({"ctx_proj_overlap"})
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp8_c4"))
    cpo._one_request_rows.cache_clear()
    try:
        assert all(
            cpo._sub(m) for m in ("shard", "shard_pin", "side_gather", "side_kv")
        )
        assert cpo._shard_max_rows() == cpo.DEFAULT_SHARD_MAX_ROWS_PIN
        assert cpo._pin_rows(cpo._shard_max_rows()) == [8]
    finally:
        cpo._one_request_rows.cache_clear()
        cpo.bed.flag.cache_clear()
        cpo.bed.env_int.cache_clear()


def test_ctx_proj_prefill_runs_the_base_form_under_the_flag(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as cpp

    monkeypatch.setenv(cpp.ENV_MIN_ROWS, "512")
    monkeypatch.setenv(cpp.ENV_PICK, "1")
    monkeypatch.setenv(cpp.ENV_CHUNKS, "3")
    cpp.bed.env_int.cache_clear()
    try:
        assert cpp._ext_settings() == (True, 3)
        assert cpp._env_int(cpp.ENV_MIN_ROWS, 1) == 512
        gate.activate({"ctx_proj_prefill_shard"})
        assert cpp._ext_settings() == (False, 1)
        assert cpp._env_int(cpp.ENV_MIN_ROWS, 1) == 1
    finally:
        cpp.bed.env_int.cache_clear()


def test_full_attn_wide_runs_its_defaults_under_the_flag(monkeypatch):
    from sgl_nvidia_mega.muse_spark import msfp
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va

    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))

    monkeypatch.setitem(va._state, "pins", True)
    monkeypatch.setitem(va._state, "fullw", False)
    monkeypatch.setitem(va._state, "fullw_min", 3)
    monkeypatch.setitem(va._state, "fullw_pdl", False)
    monkeypatch.setitem(va._state, "fullw_ng", True)
    assert not va._fullw_on() and va._fw("fullw_min") == 3
    gate.activate({"full_attn_wide"})
    assert va._fullw_on()
    assert {k: va._fw(k) for k in va.FLAG_FULLW} == va.FLAG_FULLW
    gate.activate(set())
    assert not va._fullw_on()


def test_prefill_qkn_keeps_its_store_and_q8_modes_off_under_the_flag(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn as pq

    monkeypatch.setitem(pq._store_state, "engaged", True)
    monkeypatch.setitem(pq._q8_state, "engaged", True)
    assert pq._legacy_mode(pq._store_state) and pq._legacy_mode(pq._q8_state)
    gate.activate({"prefill_qkn"})
    assert not pq._legacy_mode(pq._store_state) and not pq._legacy_mode(pq._q8_state)


# ---- hooks that register without their switch ----


def _registry(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind: seen.setdefault(target, []).append(hook),
    )
    return seen


def _no_switch(monkeypatch, *names):
    for name in names:
        monkeypatch.delenv("MUSE_VR_" + name.upper(), raising=False)
    monkeypatch.delenv("MUSE_VR_PLUGIN_DISABLE", raising=False)
    from sgl_nvidia_mega.muse_spark.components import bed

    bed.flag.cache_clear()


def _passes_through_until_the_slot_runs(hook, slot, args):
    calls = []
    hook(lambda *a, **k: calls.append("stock"), *args)  # no flag build, no switch
    gate.activate({slot})
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build runs it
    gate.activate(set())
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build left it off
    return calls


def test_input_norm_hook_registers_without_its_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import input_norm

    _no_switch(monkeypatch, "input_norm")
    seen = _registry(monkeypatch)
    monkeypatch.setattr(input_norm, "pins_match", lambda: (True, ""))
    assert input_norm.register() is False and input_norm.HOOK_REFUSAL == ""
    (hook,) = seen[input_norm.TARGET]
    ran = []
    monkeypatch.setattr(
        input_norm, "model_forward", lambda original, *a: ran.append(1) or "fused"
    )
    args = ("model", "ids", "pos", "batch")
    calls = _passes_through_until_the_slot_runs(hook, "input_norm", args)
    assert calls == ["stock", "stock"] and ran == [1]


def test_ctx_proj_prefill_hooks_register_without_the_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as cpp

    _no_switch(monkeypatch, cpp.NAME)
    seen = _registry(monkeypatch)
    monkeypatch.setattr(cpp, "pins_match", lambda: (True, ""))
    assert cpp.register() is False and cpp.HOOK_REFUSAL == ""
    assert set(seen) == {
        cpp.TARGET_INIT,
        cpp.TARGET_FWD,
        cpp.TARGET_GATHER,
        cpp.TARGET_PROJ,
    }
    (fwd,) = seen[cpp.TARGET_FWD]
    calls = []
    fwd(lambda *a, **k: calls.append("stock"), "worker", "batch")
    assert calls == ["stock"]


def test_ctx_proj_overlap_hooks_register_without_the_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_overlap as cpo

    _no_switch(monkeypatch, cpo.NAME)
    seen = _registry(monkeypatch)
    monkeypatch.setattr(cpo, "pins_match", lambda: (True, ""))
    monkeypatch.setattr(cpo.bed, "pinned", lambda rel, sha: True)
    monkeypatch.setitem(cpo._state_kv, "hooked", False)
    monkeypatch.setitem(cpo._state_kv, "on", False)
    assert cpo.register() is False and cpo.HOOK_REFUSAL == ""
    assert cpo.TARGET_KV in seen and cpo._state_kv["hooked"]
    assert not cpo._side_kv_on()
    gate.activate({"ctx_proj_overlap"})
    assert cpo._side_kv_on()
    gate.activate(set())
    (fwd,) = seen[cpo.TARGET_FWD]
    launched = []
    monkeypatch.setattr(cpo, "launch", lambda *a, **k: launched.append(1))
    assert fwd(lambda *a, **k: "out", "worker", is_verify=True) == "out"
    assert launched == []


def test_ctx_kv_counter_hooks_flashinfers_function(monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103 import ctx_kv_counter as ckc

    calls = []

    def fn(*args, **kwargs):
        calls.append(kwargs.get(ckc.KW))
        return "out"

    assert ckc._around(fn, query=None, batch_size=1) == "out"  # no switch, no flag
    gate.activate({"ctx_kv_counter"})
    monkeypatch.setattr(ckc, "_buffer", lambda q, batch: "buffer")
    assert ckc._around(fn, query="q", batch_size=1) == "out"
    assert ckc._around(fn, query="q", batch_size=1, **{ckc.KW: "own"}) == "out"
    assert calls == [None, "buffer", "own"]
    assert ckc.TARGET == "flashinfer.prefill.trtllm_batch_context_with_kv_cache"


def test_verify_attn_hook_registers_without_a_switch_and_passes_through(monkeypatch):
    from sgl_nvidia_mega.muse_spark import msfp
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va

    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))

    for name in (va.SWA, va.FULL, va.FULLV, va.FULLW, va.SWAT, va.SWAT6):
        monkeypatch.delenv("MUSE_VR_" + name.upper(), raising=False)
    monkeypatch.setattr(va.bed, "pinned", lambda rel, sha: True)
    seen = _registry(monkeypatch)
    for key in ("legacy", "fullw", "pins"):
        monkeypatch.setitem(va._state, key, va._state[key])
    assert va.register() is False and va.HOOK_REFUSAL == ""
    (hook,) = seen[va.TARGET]
    ran = []
    monkeypatch.setattr(
        va, "_around_gated_attention", lambda original, *a: ran.append(1) or "own"
    )
    calls = []
    args = ("attn", "pos", "qkv", "batch")
    assert hook(lambda *a: calls.append("stock") or "stock", *args) == "stock"
    gate.activate({"full_attn_wide"})
    assert hook(lambda *a: calls.append("stock") or "stock", *args) == "own"
    assert calls == ["stock"] and ran == [1]


def test_prefill_qkn_hook_registers_without_its_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn as pq
    from sgl_nvidia_mega.muse_spark.components.ops import swa_verify_attn

    monkeypatch.delenv("MUSE_VR_PREFILL_QKN", raising=False)
    monkeypatch.setattr(pq.bed, "pinned", lambda rel, sha: True)
    monkeypatch.setattr(swa_verify_attn, "qk_arith", lambda: "validated")
    seen = _registry(monkeypatch)
    assert pq.register() is False and pq.HOOK_REFUSAL == ""
    (hook,) = seen[pq.TARGET]
    ran = []
    monkeypatch.setattr(pq, "_reason", lambda *a: ran.append(1) or ("off", None))
    monkeypatch.setattr(pq, "_stock", lambda original, args, kwargs, why: "stock")
    calls = []
    args = ("attn", "pos", "qkv", "batch")
    assert hook(lambda *a: calls.append("stock") or "stock", *args) == "stock"
    assert calls == ["stock"] and ran == []  # no switch, no flag: straight through
    gate.activate({"prefill_qkn"})
    assert hook(lambda *a: "stock", *args) == "stock" and ran == [1]


def test_the_flag_installs_the_component_aliases(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import sgl_compat

    calls = []
    monkeypatch.setattr(sgl_compat, "install_aliases", lambda: calls.append(1) or {})
    runtime._component_aliases()
    assert calls == [1]


def test_input_norm_and_ctx_kv_counter_say_why_a_point_is_off():
    assert "PD prefill" in rules.RULES["input_norm"].setup(_facts("pd_prefill"))
    assert "attention backend triton" in rules.RULES["ctx_kv_counter"].setup(
        _facts("tp8_c4", attention_backend="triton")
    )


def test_full_attn_wide_runs_as_the_fawx_overlay_at_2_kv_heads(monkeypatch):
    from sgl_nvidia_mega.muse_spark import msfp
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.msfp import overlays

    monkeypatch.setitem(va._state, "pins", True)
    gate.activate({"full_attn_wide"})
    monkeypatch.setattr(msfp, "facts", lambda: _facts("pd_decode"))
    assert not va._fullw_on()  # the overlay serves 2 KV heads per rank
    assert overlays._fawx_serves(2) and not overlays._fawx_serves(4)
    assert overlays._fawx_min_reqs(2) == 2
    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))
    assert va._fullw_on()
    gate.activate(set())
    assert not overlays._fawx_serves(2) and not overlays._fawx_any()


def test_the_fawx_overlay_keeps_its_switch_without_the_flag(monkeypatch):
    from sgl_nvidia_mega.muse_spark.msfp import overlays

    monkeypatch.setitem(overlays._ATTN1, "legacy", True)
    monkeypatch.setenv("ATTN1_FAWX_MIN_REQS", "3")
    assert overlays._fawx_serves(4) and overlays._fawx_min_reqs(2) == 3
    monkeypatch.delenv("ATTN1_FAWX_MIN_REQS")
    assert overlays._fawx_min_reqs(2) == 4  # the per-KV-head table
    monkeypatch.setitem(overlays._ATTN1, "legacy", False)
    assert not overlays._fawx_serves(2)
