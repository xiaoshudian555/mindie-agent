# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Matrix, attention, sparse-indexer, cache-transfer, and linkage LeafKernelSpec builders.

[Role] Construct MatrixKernelSpec, AttentionKernelSpec, SparseIndexerKernelSpec, CacheCommitKernelSpec,
       SpeculativeStepContract, and RoutingRealizationContract from typed OpSpec declarations.
[Invariants] Prefer typed IR contracts over legacy shape/recipe fallbacks while preserving exact kernel specs.
[Timeouts & Locks] Pure synchronous builders with no I/O or locks.
[Side-Effect Policy] Constructs immutable leaf kernel specification records.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import accumulate
from math import ceil, prod
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    SpeculativeStepContract,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    ContextParallelParams,
    GroupedMatrixParams,
    MatrixKernelSpec,
    MlaParams,
    MxQuantEpilogueParams,
    PagedAttentionParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, ParallelTopology
from mindie_agent.sim.ir.op_extended_contracts import MatrixTilingDeclaration
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    LinearSemantics,
    SparseIndexerSemantics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec, operator_choice

from .geometry import (
    _matrix_transposes,
    _offload_payload_bytes,
    _optional_scale_dtype,
    _scale_kind,
    _typed_attention_geometry_tuple,
    _typed_input_port_shape,
    _typed_matrix_mnk,
    _typed_output_port_shape,
    _typed_output_storage_shape,
)
from .types import (
    _ATTN_3D_RANK,
    _EMPTY_INDEX,
    _EMPTY_VIEW,
    _FLOPS_PER_MAC,
    _INDEX_CACHE_DEFAULT_PAGE_SIZE,
    _MX_SCALE_DEFAULT_GROUP,
    _POOL_KEY_INDEXER_SYMBOL,
    _SCALE_OUTPUTS,
    _attention_geometry,
    _kernels,
    _matrix_execution,
    _operands,
    _request_shapes,
    _storage_format,
    _text,
    _Values,
)

_MLA_DEFAULT_NOPE_DIM: Final[int] = 128
_MLA_DEFAULT_ROPE_DIM: Final[int] = 64
_DEFAULT_SPARSE_INDEXER_TOPK: Final[int] = 2048
_MLA_VALUE_SHAPE_INDEX: Final[int] = 4


def _matrix_spec(op: OpSpec, dtype: str, routing: Slot[RoutingRealizationContract], family: str) -> MatrixKernelSpec:
    m, n, k = _typed_matrix_mnk(op, family)
    if swiglu_boundary(op).text_or() == "shared_dequant":
        n *= 2
    matrix = _matrix_execution(op)
    precision = op.precision_abi.value if op.precision_abi.present else None
    quant = op.quant
    act = canonical_format((precision.input_dtype if precision else quant.input_format.text_or("")) or dtype)
    weight = canonical_format((precision.weight_dtype if precision else _text(quant.weight_dtype)) or quant.weight_format.text_or(dtype))
    compute = (precision.compute_dtype if precision else _text(quant.compute_dtype)) or dtype
    act_scale = (precision.act_scale_dtype if precision else quant.activation_scale_format.text_or("")) or ""
    weight_scale = precision.weight_scale_dtype if precision else quant.weight_scale_format.text_or("")
    epilogue = matrix.mx_quant
    if not epilogue.present:
        act_mx = act.startswith("mxfp") or act_scale in {"e8m0", "ue8m0", "fp8_e8m0"}
        weight_mx = weight.startswith("mxfp") or weight_scale in {"e8m0", "ue8m0", "fp8_e8m0"}
        if act_mx or weight_mx:
            weight_scale_code = _optional_scale_dtype(weight_scale)
            epilogue = Slot.of(MxQuantEpilogueParams(
                act_mx_scaled=act_mx, weight_mx_scaled=weight_mx,
                weight_scale_dtype=weight_scale_code if weight_scale_code else (
                    DTypeCode.FP8_E8M0 if weight_mx else ""
                ),
                weight_scale_group_size=(
                    precision.weight_block[-1] if precision and precision.weight_block else _MX_SCALE_DEFAULT_GROUP
                ) if weight_mx else 0,
                activation_scale_group_size=quant.activation_group_size.value_or(_MX_SCALE_DEFAULT_GROUP if act_mx else 0),
            ))
    declared_storage = _typed_output_storage_shape(op)
    storage_m = (
        declared_storage[0]
        if declared_storage and declared_storage != _typed_output_port_shape(op)
        else (op.padded_shape[0] if op.padded_shape else m)
    )
    padded_m = (
        matrix.matrix_capacity_rows.value
        if matrix.matrix_capacity_rows.present and matrix.matrix_capacity_rows.value > m
        else storage_m
    )
    routing_rows = routing.value.per_expert_token_counts if routing.present else ()
    group_rows = (
        op.execution.lowering.matrix_group_rows or op.sharding.group_rows
        or matrix.expert_rows.value_or(()) or matrix.rows_by_expert.value_or(()) or routing_rows
    )
    group = matrix.grouped.value if matrix.grouped.present else None
    if group is not None:
        group_rows = group.group_rows or group_rows
    if routing.present and group_rows != routing_rows:
        routing = EMPTY_SLOT
    if group is not None:
        group = replace(group, routing=routing, group_rows=group_rows)
    elif group_rows or family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"} or matrix.group_list_values.present:
        algebra = op.semantics.value if op.semantics.present else None
        encoding = algebra.group_list_encoding if isinstance(algebra, LinearSemantics) else "cumsum"
        if encoding == "count":
            default_list = group_rows
        elif encoding == "key_value":
            default_list = tuple(value for expert, count in enumerate(group_rows) if count for value in (expert, count))
        else:
            default_list = tuple(accumulate(group_rows)) if encoding == "cumsum" else ()
        group_list = matrix.group_list_values.value_or(default_list)
        if not group_rows and group_list:
            if encoding == "key_value":
                counts = dict(zip(group_list[::2], group_list[1::2], strict=True))
                banks = op.execution.lowering.matrix_weight_bank_groups.value_or(max(counts) + 1)
                group_rows = tuple(counts.get(bank, 0) for bank in range(banks))
            elif encoding == "count":
                group_rows = group_list
            else:
                group_rows = tuple(end - start for start, end in zip((0, *group_list[:-1]), group_list, strict=True))
        group = GroupedMatrixParams(
            routing=routing, group_rows=group_rows, allocated_rows=matrix.matrix_capacity_rows.value_or(padded_m),
            routing_valid_tokens=op.execution.moe.routing_valid_tokens.value_or(
                routing.value.valid_tokens if routing.present else 0,
            ),
            group_list_type=encoding if group_list else "none", group_list=group_list,
        )
    if group_rows:
        m = sum(group_rows)
    variant = matrix.variant
    if not variant.present:
        if family == "dequant_swiglu_quant":
            variant = Slot.of("dequant_swiglu_quant")
        elif group is not None:
            variant = Slot.of(
                "dual_batch_moe" if group.dual_batch_overlap
                else "grouped_swiglu_quant" if epilogue.present and epilogue.value.epilogue_activation == "swiglu"
                else "grouped_gemm"
            )
        else:
            variant = Slot.of("mxfp4_gemm" if weight == "mxfp4" else "mxfp8_gemm" if weight == "mxfp8" else "dense_gemm")
    tiling = matrix.tiling.value_or(MatrixTilingDeclaration())
    tile_m, tile_n, tile_k = tiling.tile_shape.value_or((0, 0, 0))
    transpose_a, transpose_b = _matrix_transposes(op)
    return MatrixKernelSpec(
        variant=variant.value, m=m, n=n, k=k, padded_m=padded_m,
        dtype_a=parse_dtype_code(act), dtype_b=parse_dtype_code(weight),
        compute_dtype=parse_dtype_code(compute),
        output_dtype=parse_dtype_code((precision.output_dtype if precision else quant.output_format.text_or("")) or dtype),
        layout_a=_storage_format(_operands(op).semantic_layout.value_or("ND")),
        layout_b=_storage_format(
            (precision.weight_layout if precision else op.ports.layout_b.text_or(""))
            or quant.weight_layout.value_or("NZ")
        ),
        transpose_a=transpose_a, transpose_b=transpose_b,
        has_bias=op.execution.pointwise.bias.value_or(False), is_hf32=compute == "hf32",
        l2_weight_cache_disable=tiling.l2_weight_cache_disable.value_or(False),
        split_k=tiling.split_k.value_or(1), tile_m=tiling.tile_m.value_or(tile_m),
        tile_n=tiling.tile_n.value_or(tile_n), tile_k=tiling.tile_k.value_or(tile_k),
        grouped=Slot.of(group) if group is not None else EMPTY_SLOT, mx_quant=epilogue,
        activation_scale_format=_optional_scale_dtype(act_scale),
        activation_scale_pack=matrix.activation_scale_pack.text_or(precision.act_scale_pack if precision else ""),
        weight_scale_format=_optional_scale_dtype(quant.weight_scale_format.text_or(weight_scale)),
        weight_scale_pack=matrix.weight_scale_pack.text_or(""),
    )


def _attention_sequences(op: OpSpec, parallel: ParallelTopology) -> tuple[tuple[int, int], ...]:
    attention = op.execution.attention
    if attention.indexed_attention_geometry.present:
        q_lens = _kernels(op).q_lens.value_or(())
        if q_lens and attention.kv_lens:
            return tuple(zip(q_lens, attention.kv_lens, strict=True))
        if parallel.pcp > 1:
            return ()
        indexed = attention.indexed_attention_geometry.value
        if attention.context_rows.present and len(attention.sequences) == 1:
            return ((attention.sequences[0].query, attention.context_rows.value),)
        shapes = _request_shapes(op)
        if not shapes and attention.sequences:
            if attention.latent_attention_schedule.present or attention.sequences_include_query.value_or(False):
                shapes = tuple((item.query, item.context - item.query) for item in attention.sequences)
            elif attention.sequences_include_query == Slot.of(False):
                shapes = tuple((item.query, item.context) for item in attention.sequences)
        if not shapes and indexed.context_rows.present:
            shapes = ((indexed.query_rows.value_or(0), indexed.context_rows.value),)
        dcp = indexed.context_partitions.value_or(parallel.dcp)
        if dcp == 1:
            return tuple((query, query + history) for query, history in shapes)
        return tuple(
            (query, query + (history + dcp - 1) // dcp if query > 0 else 0)
            for query, history in shapes
        )
    sequences = attention.sequences
    if not sequences and attention.attention_traffic_plan.present:
        sequences = attention.attention_traffic_plan.value.sequences
    if not sequences and attention.latent_attention_schedule.present:
        sequences = attention.latent_attention_schedule.value.sequences
    if sequences:
        return tuple((item.query, item.context) for item in sequences)
    q_lens = _kernels(op).q_lens.value_or(())
    if q_lens and attention.kv_lens:
        return tuple(zip(q_lens, attention.kv_lens, strict=True))
    if parallel.pcp > 1 and op.phase == "prefill":
        return ()
    return tuple(
        (query, query + (history + parallel.dcp - 1) // parallel.dcp if query else 0)
        for query, history in _request_shapes(op)
    )


def _attention_spec(
    op: OpSpec, cache: CacheDtypeBinding, parallel: ParallelTopology,
    speculative: Slot[SpeculativeStepContract], family: str, layer: Slot[LayerPlan], implementation: str,
) -> AttentionKernelSpec:
    contract = _attention_geometry(op)
    if contract.present:
        return replace(contract.value, speculative=speculative)
    attention = op.execution.attention
    rows, kv, heads, width, typed_v_width = _typed_attention_geometry_tuple(op)
    phase = "draft" if op.phase.startswith("draft") else op.phase
    if phase not in ("prefill", "decode", "mixed", "draft", "verify"):
        phase = "decode"
    declared_layer = layer.value if layer.present else None
    indexed = attention.indexed_attention_geometry.value_or(_EMPTY_INDEX)
    semantics = op.semantics.value if op.semantics.present else None
    algebra = semantics if isinstance(semantics, AttentionSemantics) else None
    current_chunk = attention.current_chunk_non_mla.value_or(False)
    latent = attention.kv_lora_rank.value_or(declared_layer.kv_lora_rank if declared_layer is not None else 0)
    is_mla = not current_chunk and (
        family in {"mla", "mla_prolog", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv"} or bool(latent)
    )
    variant = {
        "mla_prolog": "mla_prolog", "paged_mla": "paged_mla", "flash_mla": "flash_mla",
        "mqsmla": "mqsmla_v41", "dsa_sparse_mla": "dsa_sparse_mla", "sharedkv": "sharedkv",
    }.get(family)
    if implementation in {"mla_prefill", "mla_decode"}:
        variant = implementation
    elif implementation in {"cann_mixed_quant_sparse_flash_mla", cann_symbols.KvQuantSparseFlashAttention}:
        variant = "paged_mla"
    if variant is None:
        variant = "paged_mla" if attention.indexed_attention_geometry.present else (
            f"mla_{'prefill' if phase == 'prefill' else 'decode'}" if is_mla else
            {"prefill": "gqa_prefill", "mixed": "gqa_mixed_dual_fia"}.get(phase, "gqa_decode")
        )
    sequences = _attention_sequences(op, parallel)
    heads = attention.heads.value_or(indexed.logical_heads.value_or(heads))
    width = attention.head_dim.value_or(indexed.head_dim.value_or(width))
    kv_heads = attention.kv_heads.value_or(
        op.ports.kv_ports[0].heads if op.ports.kv_ports else (1 if is_mla else heads)
    )
    value_width = attention.v_head_dim.value_or(attention.value_head_dim.value_or(
        op.local_shape[_MLA_VALUE_SHAPE_INDEX] if (is_mla or current_chunk) and len(op.local_shape) > _MLA_VALUE_SHAPE_INDEX
        else typed_v_width if (len(op.local_shape) == _ATTN_3D_RANK and (op.ports.tensor_inputs or op.ports.tensor_outputs) and typed_v_width)
        else width
    ))
    window = algebra.sliding_window.value_or(0) if algebra is not None else (declared_layer.window if declared_layer else 0)
    if (
        is_mla and phase == "decode" and window and attention.compress_ratio.value_or(1) > 1
        and len(sequences) == 1 and sequences[0][0] == 1 and attention.context_rows.present
    ):
        sequences = ((1, attention.context_rows.value),)
        window = 0
    return_lse = current_chunk or bool(_kernels(op).lse_write_bytes.value_or(0.0))
    cp: Slot[ContextParallelParams] = EMPTY_SLOT
    if not current_chunk and (parallel.pcp > 1 or parallel.dcp > 1):
        cp = Slot.of(ContextParallelParams(
            parallel.pcp, parallel.dcp,
            cp_mode="hybrid_pcp_dcp" if parallel.pcp > 1 and parallel.dcp > 1 else
            "pcp_ring" if parallel.pcp > 1 else "dcp_gather",
            pcp_rank_q_lens=tuple(q for q, _ in sequences) if parallel.pcp > 1 else (),
            pcp_rank_kv_lens=tuple(length for _, length in sequences) if parallel.pcp > 1 else (),
            dcp_local_kv_heads=kv_heads if parallel.dcp > 1 else 0,
        ))
    view = attention.attention_tensor_view.value_or(_EMPTY_VIEW)
    cache_layout = "TND" if current_chunk else attention.kv_layout.value_or(view.kv_layout.value_or(cache.kv_layout))
    fia_paged = view.kind.text_or("") == "paged_gqa" and cache.fa_quant_mode != "mxfp8_qfa"
    paged: Slot[PagedAttentionParams] = EMPTY_SLOT
    if (
        variant in {"paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla"}
        or view.block_table.present or fia_paged
        or (view.kind.text_or("") == "indexed_latent" and cache.fa_quant_mode != "mxfp8_qfa")
    ):
        page_size = attention.page_size.value_or(attention.kv_block_size.value_or(cache.kv_block_size_tokens))
        page_counts = tuple(ceil(length / page_size) for _, length in sequences) if fia_paged else ()
        cmp_bank = (
            max((length for _, length in sequences), default=kv)
            if implementation == "cann_mixed_quant_sparse_flash_mla" and window > 0 else 0
        )
        paged = Slot.of(PagedAttentionParams(
            page_size=page_size, page_counts=page_counts,
            block_table_cols=attention.block_table_columns.value_or(max(page_counts, default=0)),
            selected_tokens=indexed.top_k if indexed.top_k.present else Slot.of(kv) if not sequences else EMPTY_SLOT,
            is_mqsmla_packed=variant == "mqsmla_v41", ori_bank_tokens=window,
            cmp_bank_tokens=cmp_bank, cmp_ratio=attention.compress_ratio.value_or(1),
        ))
    mla: Slot[MlaParams] = EMPTY_SLOT
    if is_mla:
        unabsorbed = attention.unabsorbed_mla_prefill.value_or(False)
        mla = Slot.of(MlaParams(
            latent or value_width, q_lora_rank=declared_layer.q_lora_rank if declared_layer else 0,
            qk_nope_head_dim=declared_layer.qk_nope_head_dim if declared_layer else _MLA_DEFAULT_NOPE_DIM,
            qk_rope_head_dim=attention.rotary_dim.value_or(declared_layer.qk_rope_head_dim if declared_layer else _MLA_DEFAULT_ROPE_DIM),
            v_head_dim=value_width, absorbed=not unabsorbed, chunked_history_load=unabsorbed, lse_merge_enabled=return_lse,
        ))
    return AttentionKernelSpec(
        variant=operator_choice(variant, (
            "gqa_prefill", "gqa_decode", "gqa_mixed_dual_fia", "gqa_c8_nz_gather", "gqa_mxfp8_qfa",
            "mla_prefill", "mla_decode", "paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla",
            "sharedkv", "mla_prolog",
        )),
        phase=operator_choice(phase, ("prefill", "decode", "mixed", "draft", "verify")),
        batch_size=len(sequences) or attention.attention_batch.value_or(len(op.requests) or 1),
        query_tokens=sum(q for q, _ in sequences) if sequences else attention.query_rows.value_or(rows),
        num_q_heads=heads, num_kv_heads=kv_heads, head_dim=width, v_head_dim=value_width, sequences=sequences,
        causal=algebra.mask_kind != "none" if algebra is not None else not attention.noncausal.value_or(False),
        window_size=window, return_lse=return_lse, kv_layout=_storage_format(cache_layout),
        kv_dtype=parse_dtype_code(op.dtype if current_chunk else _text(op.quant.kv_cache_dtype, cache.main_kv_dtype.value)),
        query_dtype=parse_dtype_code(_text(op.quant.query_dtype, op.dtype)),
        output_dtype=parse_dtype_code(op.quant.output_format.text_or(_text(op.quant.output_dtype, op.dtype))),
        fa_quant_mode="none" if current_chunk else cache.fa_quant_mode, speculative=speculative, cp=cp, mla=mla, paged=paged,
    )


def _speculative_link(
    op: OpSpec, graph: LogicalModelGraph, family: str, feature_plan: Slot[ResolvedFeaturePlan],
) -> Slot[SpeculativeStepContract]:
    spec = graph.speculative
    if not spec.num_speculative_tokens:
        return EMPTY_SLOT
    recurrent_call = _kernels(op).recurrent
    is_recover_commit = (
        recurrent_call.present and recurrent_call.value.variant == "recover_ssm_commit"
    )
    if op.speculative_role.present:
        role = op.speculative_role.value
    elif family in {"token_commit", "recover_ssm", "conv_state_copy"} or is_recover_commit:
        role = "cache_commit"
    elif family in {"sampling", "acceptance"}:
        role = "rejection_sample"
    elif op.phase.startswith("draft"):
        role = "draft_step"
    elif op.phase in {"decode", "verify"}:
        role = "target_verify"
    else:
        return EMPTY_SLOT
    return Slot.of(SpeculativeStepContract(
        spec.method, role, spec.num_speculative_tokens, spec.verify_width,
        spec.accepted_tokens_expected, spec.verify_width,
        spec.verify_width - spec.accepted_tokens_expected,
        mrv2_aligned_ssm_copy=spec.mrv2_aligned_ssm_copy,
        recover_ssm_enabled=(
            family == "recover_ssm" or op.execution.recurrent.recover_ssm.value_or(False) or (
                feature_plan.present and (
                    feature_plan.value.speculative.recover_ssm_enabled
                    or "fused_recover_ssm" in feature_plan.value.enabled_feature_ids
                )
            )
        ),
    ))


def _routing_link(
    op: OpSpec, parallel: ParallelTopology, speculative: Slot[SpeculativeStepContract], *,
    grouped_matrix: bool = False,
) -> Slot[RoutingRealizationContract]:
    routing = op.execution.moe.routing_realization
    if routing.present:
        if speculative.present:
            return Slot.of(replace(routing.value, speculative=speculative, verify_width=speculative.value.verify_width))
        return routing
    ledger_slot = op.execution.moe.assignment_ledger
    if not grouped_matrix or not ledger_slot.present:
        return EMPTY_SLOT
    ledger = ledger_slot.value
    global_rows = ledger.global_expert_rows
    ep = parallel.ep
    if not global_rows or len(global_rows) % ep:
        return EMPTY_SLOT
    if ledger.rank_expert_rows:
        banks = ledger.rank_expert_rows
    elif ledger.expert_placement == "contiguous_ep":
        per_rank = len(global_rows) // ep
        banks = tuple(global_rows[rank * per_rank : (rank + 1) * per_rank] for rank in range(ep))
    else:
        banks = tuple(global_rows[rank::ep] for rank in range(ep))
    owner = op.execution.moe.peer_rank.value_or(0)
    local_rows = ledger.local_expert_rows or tuple(banks[owner])
    rank_rows = tuple(sum(bank) for bank in banks)
    max_tokens = max(rank_rows)
    global_tokens = sum(rank_rows)
    mean = global_tokens / ep
    tokens = ledger.global_tokens
    top_k = op.execution.moe.top_k.value_or(global_tokens // tokens if tokens else 1)
    is_draft = op.phase.startswith("draft")
    policy: Literal["balanced", "source_force_eplb", "skewed"] = "balanced"
    if ledger.basis == "source_force_eplb_masked_integer_counts":
        policy = "source_force_eplb"
    elif ledger.basis != "forced_balanced_integer_counts" and max_tokens - min(rank_rows) > 1:
        policy = "skewed"
    return Slot.of(RoutingRealizationContract(
        contract_id=f"{op.stage}:{op.layer}:{op.phase}:{ledger.basis}:{owner}",
        routing_policy=policy,
        ep_world_size=ep, num_logical_experts=len(global_rows), num_physical_experts=len(global_rows),
        redundant_slots=0, top_k=top_k, global_routed_tokens=global_tokens,
        local_input_tokens=tokens, local_received_tokens=sum(local_rows),
        per_expert_token_counts=local_rows,
        active_experts_per_rank=sum(count > 0 for count in local_rows),
        mean_rank_received_tokens=mean, max_rank_received_tokens=max_tokens,
        straggler_skew_ratio=max_tokens / mean if mean else 1.0,
        straggler_rank_token_counts=tuple(banks[rank_rows.index(max_tokens)]),
        dispatch_capacity_rows=0, drop_pad_mode="dropless",
        routing_sp_enabled=False, token_shards=1, is_draft_layer=is_draft,
        verify_width=speculative.value.verify_width if speculative.present else 1,
        speculative=speculative, valid_tokens=tokens,
    ))


def _cache_transfer(
    op: OpSpec, spec: CacheCommitKernelSpec, topology: Topology, replica: int,
    comm_group: Slot[HcclCommGroup],
) -> CacheCommitKernelSpec:
    src_stage = op.sharding.source_stage
    dst_stage = op.sharding.destination_stage
    if not src_stage.present or not dst_stage.present or not comm_group.present:
        return spec
    size = round(op.link_bytes)
    cache_dtype = parse_dtype_code(spec.cache_dtype)
    return replace(spec, transfer=Slot.of(CacheTransferContract(
        op.op_id, spec.state_plane, "peer_rdma", cache_dtype, cache_dtype,
        spec.cache_layout, spec.cache_layout,
        tuple(topology.ranks(replica, src_stage.value)), tuple(topology.ranks(replica, dst_stage.value)),
        ((0, size),), size, 0, size, comm_group.value.transport, is_blocking_ttft=False,
    )))


def _host_cache_transfer(
    op: OpSpec, spec: CacheCommitKernelSpec, group: HcclCommGroup, direction: Literal["d2h", "h2d"],
) -> CacheCommitKernelSpec:
    declaration = op.execution.memory.memfabric_call
    if declaration.present and declaration.value.direction.value_or(direction) != direction:
        raise ModelingError(f"cache_offload_direction_mismatch:{op.op_id}")
    size = _offload_payload_bytes(op)
    cache_dtype = parse_dtype_code(spec.cache_dtype)
    return replace(spec, transfer=Slot.of(CacheTransferContract(
        op.op_id, spec.state_plane, "hbm_to_host" if direction == "d2h" else "host_to_hbm",
        cache_dtype, cache_dtype, spec.cache_layout, spec.cache_layout,
        group.ranks if direction == "d2h" else (), group.ranks if direction == "h2d" else (),
        ((0, size),), size, 0, size, group.transport,
    )))


def _sparse_indexer_spec(op: OpSpec, dtype: str, width: int, rows: int, cache: CacheDtypeBinding) -> SparseIndexerKernelSpec:
    kernels = _kernels(op)
    if kernels.sparse_indexer.present:
        return kernels.sparse_indexer.value
    attention = op.execution.attention
    indexed = attention.scorer_geometry.value_or(_EMPTY_INDEX)
    spans = tuple((query, query + history) for query, history in _request_shapes(op))
    if not spans:
        spans = tuple((sequence.query, sequence.query + sequence.context) for sequence in attention.sequences)
    is_pool_key_indexer = _text(op.execution.lowering.native_kind) == _POOL_KEY_INDEXER_SYMBOL
    if is_pool_key_indexer:
        physical_rows = attention.physical_query_rows.value
        padding = physical_rows - sum(query for query, _ in spans)
        if padding:
            spans = (*spans, (padding, 0))
    query = indexed.query_rows.value_or(sum(q for q, _ in spans) if spans else rows)
    sem_idx = op.semantics.value if op.semantics.present and isinstance(op.semantics.value, SparseIndexerSemantics) else None
    q_port = _typed_input_port_shape(op, frozenset({"q", "query"}))
    heads = indexed.logical_heads.value_or(attention.heads.value_or(
        sem_idx.index_heads if sem_idx is not None
        else q_port[-2] if len(q_port) >= _ATTN_3D_RANK
        else op.local_shape[-2] if len(op.local_shape) == _ATTN_3D_RANK else 1,
    ))
    dim = indexed.index_width.value_or(indexed.head_dim.value_or(
        sem_idx.index_dim if sem_idx is not None else (q_port[-1] if q_port else width),
    ))
    compression = attention.compress_ratio.value_or(1)
    scanned = max((length // compression for _, length in spans), default=indexed.context_rows.value_or(0))
    partitions = attention.index_context_partitions.value_or(indexed.context_partitions.value_or(1))
    page = attention.page_size.value_or(indexed.key_block_size.value_or(cache.kv_block_size_tokens))
    if partitions > 1:
        typed_flops = sum(term.flops for term in op.matrix_flops_typed)
        if query == 1 and typed_flops and heads and dim:
            scanned = round(typed_flops / (_FLOPS_PER_MAC * heads * dim))
        elif query == 1 and attention.local_pairs.present:
            scanned = attention.local_pairs.value
        elif query == 1 and attention.attention_score_pairs.present:
            scanned = attention.attention_score_pairs.value
        elif op.phase == "decode" and compression == 1:
            chunks, tail = divmod(scanned, partitions * page)
            scanned = chunks * page + min(page, tail)
    fused = (
        is_pool_key_indexer
        or attention.lightning_indexer_work.present or attention.quant_indexer_work.present
        or "index_topk" in op.execution.fusion.fused_members
    )
    return SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk" if fused else "lightning_indexer_score",
        batch_size=len(spans) or len(op.requests) or 1, query_tokens=query, scanned_rows=scanned,
        index_heads=heads, index_dim=dim, page_size=page, manager_block_size=attention.manager_block_size.value_or(page),
        topk_items=attention.sel_topk.value_or(indexed.top_k.value_or(_DEFAULT_SPARSE_INDEXER_TOPK)),
        fused_topk=fused, causal=not attention.noncausal.value_or(False), compress_ratio=compression, request_spans=spans,
        query_dtype=parse_dtype_code(_text(op.quant.query_dtype, dtype)),
        cache_dtype=parse_dtype_code(_text(op.quant.kv_cache_dtype, "int8")),
        head_weight_dtype=parse_dtype_code(_text(op.quant.weight_dtype, dtype)),
        output_dtype=parse_dtype_code(_text(op.quant.selection_output_dtype, "int32")),
        layout_query=_storage_format(op.ports.layout_query.value_or("TND")),
        layout_key=_storage_format(op.ports.layout_key.value_or("PA_BSND")),
        sparse_mode=attention.sparse_mode, invalid_sentinel=attention.invalid_sentinel.value_or(-1),
        sort_dtype=(
            Slot.of(parse_dtype_code(dtype))
            if op.quant.query_dtype.present and dtype != _text(op.quant.query_dtype)
            else EMPTY_SLOT
        ),
    )


def _index_quant_cache_spec(
    op: OpSpec, binding: ResolvedAbiCapability, inputs: _Values, outputs: _Values,
    speculative: Slot[SpeculativeStepContract],
) -> CacheCommitKernelSpec:
    payload = next(
        (value for value in inputs
         if (value["consumer_field"] if "consumer_field" in value else value["output"])
         in {"key", "updates", "x", "index_key", "input"}),
        None,
    )
    if payload is None and inputs:
        payload = inputs[0]
    slots = next(
        (value for value in inputs
         if (value["consumer_field"] if "consumer_field" in value else value["output"])
         in {"slot_mapping", "slot_indices", "indices"}),
        None,
    )
    attention = op.execution.attention
    shape = tuple(payload["logical_shape"]) if payload is not None else op.local_shape
    rows = attention.valid_store_rows.value_or(_kernels(op).write_rows.value_or(shape[0] if shape else 0))
    cache_dtype = op.quant.payload_dtype.text_or(op.quant.output_format.text_or(op.dtype))
    source_dtype = payload["dtype"] if payload is not None else op.quant.input_format.text_or(op.dtype)
    scale = next((value for value in outputs if value["output"] in _SCALE_OUTPUTS), None)
    width = prod(shape[1:])
    group = op.quant.group_size.value_or(op.quant.activation_group_size.value_or(0))
    scale_dtype = op.quant.scale_dtype.text_or(op.quant.scale_format.text_or(""))
    scale_plane = _scale_kind(cache_dtype, "", Slot.of(scale)) if scale else "none"
    scale_bytes = ceil(prod(scale["logical_shape"]) * dtype_bytes(scale["dtype"]) / rows) if scale and rows else 0
    if not scale and scale_dtype not in {"", "none"}:
        count = op.quant.scale_count.value_or(ceil(width / group) if group > 0 else 1)
        scale_bytes = ceil(count * dtype_bytes(scale_dtype))
        if scale_dtype in {"e8m0", "fp8_e8m0"}:
            scale_plane = "e8m0_block1x32"
        else:
            scale_plane = "per_group_fp16" if scale_dtype == "fp16" else "per_token_fp32"
    index_kind: Literal["scatter", "quantize", "mxfp4_quantize", "region_summary"] = "scatter"
    if binding.aclnn_symbol == cann_symbols.IndexerQuantCache:
        index_kind = "quantize"
    elif binding.aclnn_symbol in {"_update_decode", "_update_prefill", "_update_verify"}:
        index_kind = "region_summary"
    elif binding.aclnn_symbol == "_write_mxfp4_indexer_cache_kernel":
        index_kind = "mxfp4_quantize"
    return CacheCommitKernelSpec(
        variant="index_cache_writer", state_plane="index_k", tokens=rows,
        slot_count=slots["logical_shape"][0] if slots is not None and slots["logical_shape"] else rows,
        row_bytes=ceil(width * dtype_bytes(cache_dtype)) if rows else 0,
        page_size=attention.kv_block_size.value_or(_INDEX_CACHE_DEFAULT_PAGE_SIZE),
        source_dtype=parse_dtype_code(source_dtype), cache_dtype=parse_dtype_code(cache_dtype),
        scale_plane=scale_plane, scale_bytes_per_token=scale_bytes, speculative=speculative,
        index_write_kind=index_kind, index_tail_rows=attention.tail_rows.value_or(0),
        index_input_rows=op.execution.token_work.token_aligned_rows.value_or(shape[0] if shape else 0),
        index_payload_width=width,
    )
