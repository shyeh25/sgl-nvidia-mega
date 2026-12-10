# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shipped slots' rules: what each is built for, read from the setup's facts (never a list of tested setups).

* ``verify_mk`` (in the target-verify step): TensorRT-LLM's decode megakernel on layers 1-60 of the one-request
  verify step (``sm103/verify_mk``). The build lays it out for the TP group (TEP8 or TEP16).
* ``draft_candidates`` (in the draft): the candidate gather, global top-k and transform of the DFlash2 draft in one
  kernel (``components/draft_candidates``).
* ``draft_boundary`` (in the draft): each draft sublayer's all-reduce, block convolution and residual RMSNorm in one
  kernel, with the GEMV projections and the fused query/key call (``components/draft_boundary``).

Each component still checks every call against what it reads at run time (row counts, the custom all-reduce, the
layers' shapes) and hands that call back to SGLang's code when it does not fit.
"""

from __future__ import annotations

from typing import Optional

from sgl_nvidia_mega.muse_spark.plan import IN_ROUND, IN_STEP, SetupFacts, SlotRule

# ---- verify_mk ----

# The TEP groups the kernel is built for (sm103/trtllm_ab93b78/megakernel/geometry.RANKS_BUILT)
VERIFY_MK_RANKS = (8, 16)
# What it reads: SGLang's FP8 KV pages of 128 tokens (verify_mk/kv.py) and the verify step of 8 rows
VERIFY_MK_KV = ("fp8_e4m3", 128)
VERIFY_MK_ROWS = 8

# verify_mk replicates the expert windows of its ring on every rank (about 101 GiB a rank on TEP8) and serves only
# one-request verify steps; a server that batches more requests pays that memory out of its KV cache for the steps of
# one request alone. The largest decode CUDA graph batch size for which the replicas are taken; None: no bound.
# This is the one place the cost rule lives (design §7 risk 1); for now every batch size takes it, as the recipes do.
VERIFY_MK_MAX_DECODE_BS: Optional[int] = None


def _verify_mk_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    if f.tp not in VERIFY_MK_RANKS:
        return (
            f"TP{f.tp} (the kernel is built for TEP groups of {list(VERIFY_MK_RANKS)})"
        )
    if f.ep != f.tp or f.pp != 1 or f.attn_dp != 1:
        return (
            f"TP{f.tp} EP{f.ep} PP{f.pp} attention DP{f.attn_dp} (the kernel runs TP = EP, "
            "no PP, no attention DP)"
        )
    if (f.kv_cache_dtype, f.page_size) != VERIFY_MK_KV:
        return (
            f"KV cache {f.kv_cache_dtype} with pages of {f.page_size} (the kernel reads "
            f"{VERIFY_MK_KV[0]} pages of {VERIFY_MK_KV[1]})"
        )
    if f.draft_tokens != VERIFY_MK_ROWS:
        return (
            f"{f.draft_tokens} draft tokens (the kernel verifies {VERIFY_MK_ROWS} rows)"
        )
    if f.attention_backend not in (None, "trtllm_mha"):
        return f"attention backend {f.attention_backend} (the kernel reads trtllm_mha's verify metadata)"
    if f.unified_memory:
        return "unified memory (its pool interleaves the layers in each token row)"
    if f.hnd_kv_cache:
        return "HND KV pages (SGLANG_USE_HND_KVCACHE)"
    if (
        VERIFY_MK_MAX_DECODE_BS is not None
        and f.decode_graph_max_bs is not None
        and f.decode_graph_max_bs > VERIFY_MK_MAX_DECODE_BS
    ):
        return (
            f"decode graphs of up to {f.decode_graph_max_bs} requests: the expert replicas serve only one-request "
            f"steps and are taken up to {VERIFY_MK_MAX_DECODE_BS}"
        )
    return ""


def _verify_mk_rows(f: SetupFacts, rows: int) -> bool:
    return rows == VERIFY_MK_ROWS


# ---- the draft slots ----

# The candidate kernel's TP sizes (the sm103 kernel also serves 16: components/draft_candidates._TP_SIZES)
DRAFT_CANDIDATES_TP = (2, 4, 8, 16)
# The boundary kernel's push all-reduce groups (components/draft_boundary._model_eligible)
DRAFT_BOUNDARY_TP = (2, 4, 8)


def _draft_setup(tp_sizes):
    def setup(f: SetupFacts) -> str:
        if not f.runs_target_verify:
            return "a PD prefill server proposes no draft block"
        if f.tp not in tp_sizes:
            return f"TP{f.tp} (the kernel serves tensor-parallel groups of {list(tp_sizes)})"
        return ""

    return setup


RULES = {
    "verify_mk": SlotRule(setup=_verify_mk_setup, rows=_verify_mk_rows, where=IN_STEP),
    "draft_candidates": SlotRule(
        setup=_draft_setup(DRAFT_CANDIDATES_TP), where=IN_ROUND
    ),
    "draft_boundary": SlotRule(setup=_draft_setup(DRAFT_BOUNDARY_TP), where=IN_ROUND),
}
