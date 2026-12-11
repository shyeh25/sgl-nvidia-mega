# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's GB300 serving plugins (muse_spark/msfp): every entry has its package, MUSE_VR_MSFP accepts only the
plugins that are not slots yet, and the plugins register only on the GB300 set's architecture; anywhere else each
named plugin is refused with the reason and nothing is imported or hooked. The slot plugins read no switch of their
own: only the variables of SGLang, PyTorch and FlashInfer listed below."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components, msfp
from sgl_nvidia_mega.muse_spark.components import bed

MSFP = Path(msfp.__file__).resolve().parent


def test_every_entry_has_its_package():
    for name, (module, entry) in msfp.ENTRIES.items():
        path = MSFP.joinpath(*module.split("."))
        assert (path / "__init__.py").is_file() or path.with_suffix(".py").is_file(), (
            name
        )
        assert entry == "register", name
    assert set(msfp.PENDING) <= set(msfp.ENTRIES)
    assert not set(msfp.PENDING) & msfp.SLOT_PLUGINS


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(msfp, "_registered", None)
    reports = []
    monkeypatch.setattr(
        bed,
        "report",
        lambda name, engaged, reason="": reports.append((name, engaged, reason)),
    )
    return reports


def test_unset_registers_nothing(fresh, monkeypatch):
    monkeypatch.delenv(msfp.SWITCH, raising=False)
    assert msfp.register_all() == {}
    assert fresh == []


def test_the_switch_lists_no_slot_plugin(monkeypatch):
    monkeypatch.setenv(msfp.SWITCH, "pfk,agx")
    with pytest.raises(ValueError, match="agx"):
        msfp.pending()


@pytest.mark.parametrize("capability", [(10, 0), (9, 0), None])
def test_other_architectures_stay_stock(fresh, monkeypatch, capability):
    monkeypatch.setenv(msfp.SWITCH, "pfk2, fmha4,pfk")
    monkeypatch.setattr(components, "_capability", lambda: capability)
    before = set(sys.modules)
    assert msfp.register_all() == {"fmha4": False, "pfk": False, "pfk2": False}
    assert [r[:2] for r in fresh] == [
        ("msfp:fmha4", False),
        ("msfp:pfk", False),
        ("msfp:pfk2", False),
    ]
    assert all("sm_103" in r[2] for r in fresh)
    assert not {
        m for m in set(sys.modules) - before if m.startswith(msfp.__name__ + ".")
    }
    assert msfp.register_all() is msfp.register_all()  # once per process


# The variables a slot plugin may read: SGLang's, PyTorch's and FlashInfer's (each plugin checks or logs them; none is
# a switch of this package), and the two JIT build directories agx and car16x still take.
_ALLOWED_ENV = {
    "FLASHINFER_TOPK_ALGO",
    "SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG",
    "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
    "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
    "SGLANG_SANITIZE_NAN_LOGITS",
    "TORCH_EXTENSIONS_DIR",
    "AGX_BUILD",
    "CAR16X_BUILD",
}
# The prefill group (msfp.PENDING) and the MegaMoE tiles overlay keep their settings until their keep-or-remove
# decision
_PENDING_DIRS = ("fmha6", "pfk", "pfk2")
_PENDING_ENV = {"PFK_NVFP4_MEGAMOE_TILES", "PFK_NVFP4_MEGAMOE_TILES_MIN_N"}
_ENV_READ = re.compile(
    r"""(?:environ\.get|environ\.setdefault|getenv|environ\[|_env_on)\(?\s*["']([A-Za-z0-9_]+)["']"""
)


def test_the_slot_plugins_read_no_switch_of_their_own():
    read = {}
    for path in sorted(MSFP.rglob("*")):
        rel = path.relative_to(MSFP)
        if (
            path.suffix not in (".py", ".cuh")
            or rel.parts[0] in _PENDING_DIRS
            or rel.as_posix() == "__init__.py"
        ):
            continue
        allowed = _ALLOWED_ENV | (_PENDING_ENV if rel.name == "overlays.py" else set())
        for name in _ENV_READ.findall(path.read_text()):
            if name not in allowed:
                read.setdefault(name, []).append(rel.as_posix())
    assert read == {}
