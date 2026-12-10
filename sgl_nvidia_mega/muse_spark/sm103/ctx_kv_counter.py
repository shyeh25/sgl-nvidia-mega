# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``ctx_kv_counter`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``); without the flag, the
opt-in component of the dev recipes (env ``MUSE_VR_CTX_KV_COUNTER=1``, default off): one persistent multi-CTA KV counter
buffer per device for FlashInfer's trtllm-gen context attention calls that pass none. The hook registers at plugin
load and passes through unless ``gate.on`` says the slot runs. This is general (any model): it should go to SGLang as an
ordinary PR.

``flashinfer.prefill.trtllm_batch_context_with_kv_cache`` takes an optional ``multi_ctas_kv_counter_buffer``. When the caller
passes none (SGLang's context call does not), FlashInfer allocates and zero-fills a fresh buffer on every call: one allocation
and one memset per attention layer of every prefill pass. FlashInfer documents that a caller-held buffer is zero-filled once,
at allocation, and needs no re-zeroing between calls. This component wraps the function (a HookRegistry AROUND hook on
it) and passes such a buffer: allocated outside CUDA-graph capture, zero-filled at allocation, grown (a new zero-filled
buffer) when a call needs more bytes than it holds. A call that already carries a counter buffer, passes positional
arguments, or arrives during capture with no large-enough buffer yet runs unchanged.

A component that captures FlashInfer's function at its own registration (``nvfp4_kv``, ``small_extend_attn``) holds the
function as it was before the hooks are applied; its calls then reach this hook only through the module attribute.

Numerics: the attention output does not depend on where the counters live. Decisions are counted under ``ctx_kv_counter``
in ``bed`` ("persistent", "caller_buffer", "stock:capturing").
"""

from __future__ import annotations

import inspect
import logging
import threading

from sgl_nvidia_mega.muse_spark.components import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}

logger = logging.getLogger("muse_vr_plugin")

NAME = "ctx_kv_counter"
TARGET = "flashinfer.prefill.trtllm_batch_context_with_kv_cache"
FLASHINFER_VERSIONS = ("0.7.2", "0.7.5.post1", "0.7.6.post1")
KW = "multi_ctas_kv_counter_buffer"

_state: dict = {"engaged": None, "bufs": {}, "keep": [], "sig": None, "need": {}}
_lock = threading.Lock()

# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME, lambda: bed.flag(NAME))


def _buffer(q, batch):
    """The device's buffer when it can serve this call (allocating or growing it outside capture), else None. Every buffer
    ever handed out stays referenced: a captured graph may hold its address."""
    import torch
    from flashinfer import utils as fu

    key = (q.device, int(batch), int(q.size(1)))
    need = _state["need"].get(key)
    if need is None:
        need = int(
            fu.get_trtllm_gen_multi_ctas_kv_counter_bytes(
                key[1], key[2], fu.get_device_sm_count(q.device)
            )
        )
        _state["need"][key] = need
    buf = _state["bufs"].get(q.device)
    if buf is not None and buf.numel() >= need:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return None
    buf = torch.zeros(
        max(need, 2 * (buf.numel() if buf is not None else 0), 4096),
        dtype=torch.uint8,
        device=q.device,
    )
    _state["bufs"][q.device] = buf
    _state["keep"].append(buf)
    return buf


def _around(fn, *args, **kwargs):
    if not _on():
        return fn(*args, **kwargs)
    if (
        args
    ):  # keyword calls only (SGLang's call is one); a positional call runs unchanged
        bed.count(NAME, "stock:positional")
        return fn(*args, **kwargs)
    if kwargs.get(KW) is not None:
        bed.count(NAME, "caller_buffer")
        return fn(**kwargs)
    q, batch = kwargs.get("query"), kwargs.get("batch_size")
    buf = _buffer(q, batch) if q is not None and batch is not None else None
    if buf is None:
        bed.count(
            NAME,
            "stock:capturing" if q is not None and batch is not None else "stock:args",
        )
        return fn(**kwargs)
    bed.count(NAME, "persistent")
    return fn(**dict(kwargs, **{KW: buf}))


def register() -> bool:
    """The hook registers wherever FlashInfer's function takes the buffer; returns whether the opt-in switch is on."""
    global HOOK_REFUSAL
    with _lock:
        if _state["engaged"] is not None:
            return _state["engaged"]
        _state["engaged"] = False
        want = bed.enabled(NAME)
        try:
            import flashinfer
            import flashinfer.prefill as fp
            from flashinfer import utils as fu

            ver = getattr(flashinfer, "__version__", "")
            if ver not in FLASHINFER_VERSIONS:
                HOOK_REFUSAL = f"flashinfer {ver} not in {FLASHINFER_VERSIONS}"
                if want:
                    bed.report(NAME, False, reason=HOOK_REFUSAL)
                return False
            sig = inspect.signature(fp.trtllm_batch_context_with_kv_cache)
            missing = [
                p for p in ("query", "batch_size", KW) if p not in sig.parameters
            ]
            if (
                missing
                or not hasattr(fu, "get_trtllm_gen_multi_ctas_kv_counter_bytes")
                or not hasattr(fu, "get_device_sm_count")
            ):
                HOOK_REFUSAL = f"signature / helpers missing: {missing}"
                if want:
                    bed.report(NAME, False, reason=HOOK_REFUSAL)
                return False
            _state["sig"] = sig
            from sglang.srt.plugins.hook_registry import HookRegistry, HookType

            HookRegistry.register(TARGET, _around, HookType.AROUND)
        except Exception as e:  # noqa: BLE001 - FlashInfer's function stays as it was
            HOOK_REFUSAL = f"install failed: {type(e).__name__}: {e}"
            if want:
                bed.report(NAME, False, reason=HOOK_REFUSAL)
            return False
        HOOK_REFUSAL = ""
        if not want:
            return False
        _state["engaged"] = True
        bed.report(NAME, True, flashinfer=ver)
        return True
