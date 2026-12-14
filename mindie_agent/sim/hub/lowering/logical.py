# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Logical IR node lowering and replica template deduplication for hub lowering.

[Role] Project OpSpec streams onto LogicalOpNode and LogicalOpAttributes records with replica deduplication.
[Invariants] Reads only typed OpSpec contracts; preserves deterministic logical graph ordering.
[Timeouts & Locks] Pure synchronous generator projections with no I/O or locks.
[Side-Effect Policy] Returns immutable LogicalOpNode and LogicalOpAttributes records.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.abi_resolver import SourceLogicalAbi
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode
from mindie_agent.sim.ir.conservation import NodeId, PortName, VerifiedLogicalProgram
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.hub_contracts import canonical_sha256
from mindie_agent.sim.ir.leaf_specs import KdaCallerAbi
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes, TensorGeometry
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.op_semantics import (
    LinearSemantics,
    NormPointwiseSemantics,
    SpeculationSamplingSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary
from mindie_agent.sim.prediction.operators.mc2.leaf import native_mc2_quant_mode
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec, operator_choice
from mindie_agent.sim.schema.step import RankOps

from .geometry import _collective_reduction, _typed_attention_geometry_tuple
from .semantics import _algebraic_semantics, _semantic_kind
from .types import (
    _EMPTY_FUSED_EXPERT_GEOMETRY,
    _attention_geometry,
    _axis,
    _is_draft_context_query_ready,
    _kernels,
    _matrix_execution,
    _native_view_kind,
    _same_rank_operator,
    _same_rank_value,
    _text,
    _transport,
)
from .values import _caller_output_port, _inputs, _ordered_edges, _produced, _tensors

_GQA_DUAL_KV_PLANES: Final[int] = 2
_KEYPOOL_WRITE_SYMBOL: Final[SymbolName] = SymbolName("_write_keypool_caches_kernel")
_QSA_STORE_SYMBOL: Final[SymbolName] = SymbolName("_store_qsa_rows_kernel")
_POOL_KERNEL_SYMBOL: Final[SymbolName] = SymbolName("_pool_kernel")
_PLE_CONV_SYMBOLS: Final[frozenset[SymbolName]] = frozenset({
    SymbolName("_ple_conv_decode_kernel"),
    SymbolName("_ple_conv_spec_kernel"),
})
_GQA_COMBINED_CACHE_SUFFIXES: Final[tuple[str, ...]] = (".cache", ".kv_store", ".context_kv_store")
_KEYPOOL_CACHE_SUFFIXES: Final[tuple[str, ...]] = (".cann_keypool_cache_write", ".keypool_state_carry")


def _derive_cache_store_kind(
    op: OpSpec, plane_count: Slot[int], native_kind: Slot[SymbolName],
) -> Slot[op_enums.CacheStoreKind]:
    """Derive closed CacheStoreKind strictly from typed operator contracts."""
    attention = op.execution.attention
    if (
        op.family == "view"
        and attention.cache_kind == Slot.of("index_store")
        and attention.valid_store_rows == Slot.of(0)
    ):
        return Slot.of("dsa_index_carry")
    if op.family == "cache_store":
        if native_kind == Slot.of(_KEYPOOL_WRITE_SYMBOL) or op.op_id.endswith(_KEYPOOL_CACHE_SUFFIXES):
            return Slot.of("keypool_dual")
        if attention.cache_kind == Slot.of("gqa"):
            port_names = frozenset(port.port.value for port in op.ports.kv_ports)
            if {"key", "value"} <= port_names or plane_count == Slot.of(_GQA_DUAL_KV_PLANES):
                return Slot.of("gqa_kv")
            if port_names == {"key"} or op.op_id.endswith(".cache_key"):
                return Slot.of("gqa_key")
            if port_names == {"value"} or op.op_id.endswith(".cache_value"):
                return Slot.of("gqa_value")
            if op.op_id.endswith(_GQA_COMBINED_CACHE_SUFFIXES):
                return Slot.of("gqa_kv")
    if op.family == "kv_cache_write" and native_kind == Slot.of(_QSA_STORE_SYMBOL):
        return Slot.of("qsa_index_dual")
    if op.family == "indexer_quant_cache" and not native_kind.present and attention.valid_store_rows.present:
        return Slot.of("region_summary_dual")
    return EMPTY_SLOT


def _derive_barrier_role(op: OpSpec) -> Slot[op_enums.BarrierRole]:
    """Derive closed BarrierRole strictly from typed barrier declarations."""
    if op.family != "barrier":
        return EMPTY_SLOT
    if op.op_id.endswith(".kv_cache_ready"):
        return Slot.of("kv_cache_ready")
    if _is_draft_context_query_ready(op):
        return Slot.of("draft_ready")
    if op.layer == -1 and op.deps == ("iteration_input",):
        return Slot.of("input_ready")
    return EMPTY_SLOT


def _derive_state_obligation_planes(
    op: OpSpec, native_kind: Slot[SymbolName],
) -> tuple[op_enums.StateObligationPlane, ...]:
    """Derive explicit state obligation planes when not implied by semantic_kind/cache_store_kind."""
    kernels = _kernels(op)
    recurrent_kernel = kernels.recurrent.value if kernels.recurrent.present else None
    if (
        kernels.compression_pool.present
        or op.execution.lowering.kernel == Slot.of(_POOL_KERNEL_SYMBOL)
        or (native_kind.present and native_kind.value in _PLE_CONV_SYMBOLS)
        or (
            op.family == "elementwise"
            and (
                op.execution.fusion.fusion_role == Slot.of("short_convolution")
                or (recurrent_kernel is not None and recurrent_kernel.causal_conv.present)
            )
        )
    ):
        return ("conv",)
    return ()


def _logical_attributes(op: OpSpec, cache: CacheDtypeBinding) -> LogicalOpAttributes:
    """[Cohesive-Pipeline] Project a declared operator onto the logical ABI and execution domains."""
    attention = op.execution.attention
    lowering = op.execution.lowering
    moe = op.execution.moe
    pointwise = op.execution.pointwise
    quant = op.quant
    sharding = op.sharding
    kernels = _kernels(op)
    recurrent = op.execution.recurrent
    capture = op.capture.value if op.capture.present else None
    geometry = _attention_geometry(op)
    megamoe = moe.megamoe_geometry.value_or(_EMPTY_FUSED_EXPERT_GEOMETRY)
    semantics = op.semantics.value if op.semantics.present else None
    num_tokens = op.execution.token_work.tokens
    local_heads = sharding.local_heads
    head_dim = attention.head_dim
    if op.family == "attention" and len(op.local_shape) == 4:
        rows, _, heads, width = op.local_shape
        num_tokens, local_heads, head_dim = Slot.of(rows), Slot.of(heads), Slot.of(width)
    elif op.family == "attention":
        if not num_tokens.present and op.ports.tensor_inputs:
            rows_typed, _, heads_typed, width_typed, _ = _typed_attention_geometry_tuple(op)
            if rows_typed > 0:
                num_tokens = Slot.of(rows_typed)
            if not head_dim.present and width_typed > 0:
                head_dim = Slot.of(width_typed)
            if not local_heads.present and heads_typed > 0:
                local_heads = Slot.of(heads_typed)
        if not local_heads.present:
            if attention.heads.present:
                local_heads = attention.heads
            elif geometry.present and geometry.value.num_q_heads > 0:
                local_heads = Slot.of(geometry.value.num_q_heads)
    group_axis = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    norm_offset = pointwise.norm_weight_offset
    if (
        not norm_offset.present and op.family == "rmsnorm"
        and pointwise.hc_mult.value_or(0) and pointwise.hidden_size.value_or(0)
    ):
        norm_offset = Slot.of(1.0)
    plane_count = attention.kv_plane_count
    if attention.cache_kind.text_or("") in {"index_store", "index_scale_store"} and not plane_count.present:
        plane_count = Slot.of(1)
    if (
        op.family in {"cache_store", "kv_store", "kv_compress_epilog"}
        and not op.ports.kv_ports
        and not attention.direct_cache_write.value_or(False)
        and op.dtype == "bf16"
    ):
        plane_count = Slot.of(1)
    lengths = kernels.sequence_lengths
    sequence_count = Slot.of(len(lengths.value)) if kernels.packed_gdn_decode_inputs.value_or(False) and lengths.present else EMPTY_SLOT
    native_kind = lowering.native_kind
    if not native_kind.present and op.family == "elementwise":
        if recurrent.batch_chunk_norm.present:
            native_kind = Slot.of(SymbolName("l2norm_fwd"))
        elif moe.ffn_role == Slot.of("route_normalize"):
            native_kind = Slot.of(SymbolName("RealDiv"))
    view_kind = _native_view_kind(op)
    variant = geometry.value.variant if geometry.present else ""
    native_rows = capture.graph_physical_query_rows if capture is not None else EMPTY_SLOT
    prolog = geometry.value.prolog if geometry.present else EMPTY_SLOT
    recurrent_kernel = kernels.recurrent.value if kernels.recurrent.present else None
    transport = _transport(op)
    dispatch = transport.moe_dispatch.value if transport.moe_dispatch.present else None
    stage = transport.mc2_phase.value.kind if transport.mc2_phase.present else EMPTY_SLOT
    selection = attention.indexed_attention_geometry.value if attention.indexed_attention_geometry.present else None
    speculation = op.execution.speculation
    native_call = lowering.native_call.value if lowering.native_call.present else None
    launch_block = lowering.kernel_block_size if lowering.kernel_block_size.present else (
        native_call.block_size if native_call is not None else EMPTY_SLOT
    )
    mode_value = quant.comm_quant_mode.value_or("")
    comm_quant_mode = Slot.of(int(mode_value)) if mode_value.isdecimal() else native_mc2_quant_mode(transport.mc2_phase)
    dispatch_mode = quant.dispatch_quant_mode.value_or("")
    dispatch_quant_mode = Slot.of(int(dispatch_mode)) if dispatch_mode.isdecimal() else EMPTY_SLOT
    normalize: NormPointwiseSemantics | None = None
    sampling: SpeculationSamplingSemantics | None = None
    transpose_a: Slot[bool] = EMPTY_SLOT
    transpose_b: Slot[bool] = EMPTY_SLOT
    match semantics:
        case NormPointwiseSemantics() as normalize:
            pass
        case SpeculationSamplingSemantics() as sampling:
            pass
        case LinearSemantics(transpose_a=left, transpose_b=right):
            transpose_a, transpose_b = Slot.of(left), Slot.of(right)
    linear = op.precision_abi.value if op.precision_abi.present else None
    causal_conv = (
        recurrent_kernel.causal_conv.value
        if recurrent_kernel is not None and recurrent_kernel.causal_conv.present
        else None
    )
    conv_state_rows = (
        recurrent.state_rows if recurrent.state_rows.present
        else Slot.of(causal_conv.state_rows) if causal_conv is not None and causal_conv.state_rows > 0
        else EMPTY_SLOT
    )
    conv_history_slots = (
        recurrent.state_history_slots if recurrent.state_history_slots.present
        else Slot.of(causal_conv.state_history_slots) if causal_conv is not None and causal_conv.state_history_slots > 0
        else EMPTY_SLOT
    )
    conv_kernel_width = (
        recurrent.kernel_width if recurrent.kernel_width.present
        else Slot.of(causal_conv.kernel_width) if causal_conv is not None and causal_conv.kernel_width > 0
        else EMPTY_SLOT
    )
    abi = SourceLogicalAbi(
        rope_dim=attention.rotary_dim, rotary_dim=attention.rotary_dim,
        key_dim=recurrent.dk, value_dim=recurrent.dv,
        local_k_heads=kernels.key_heads, local_v_heads=attention.heads,
        state_rows=conv_state_rows, state_history_slots=conv_history_slots,
        kernel_width=conv_kernel_width,
        noncausal=attention.noncausal, norm_has_weight=pointwise.norm_has_weight,
        packed_elements=quant.packed_elements, pcp_peer_rows=sharding.pcp_peer_rows,
        correction_bias_elements=moe.correction_bias_elements,
        recurrent_attention_kind=recurrent.recurrent_attention_kind, moe_transport_kind=moe.moe_transport_kind,
        valid_store_rows=attention.valid_store_rows, region_csa=attention.region_csa,
        norm_parameter_dtype=Slot.of(quant.norm_parameter_dtype.value.value) if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        graph_active_query_rows=(
            capture.graph_active_query_rows if capture is not None and capture.graph_active_query_rows.present
            else attention.query_rows
        ),
        graph_captured=capture.graph_captured if capture is not None else EMPTY_SLOT,
        native_tensor_view_kind=Slot.of(op_enums.parse_attention_view_kind(view_kind)) if view_kind else EMPTY_SLOT,
        is_mla=(
            Slot.of(
                geometry.value.mla.present
                or variant in {"mla_prefill", "mla_decode", "paged_mla", "flash_mla", "dsa_sparse_mla", "mqsmla_v41"}
            )
            if variant else Slot.of(True) if op.family == "attention" and attention.kv_lora_rank.present
            else EMPTY_SLOT
        ),
        mrv2=Slot.of(True) if variant == "flash_mla" else EMPTY_SLOT,
        native_norm_kind=Slot.of(SymbolName(native_kind.value.value)) if normalize is not None and native_kind.present else EMPTY_SLOT,
        catlass_grouped_gemm=Slot.of(True) if _matrix_execution(op).catlass_problem.present else EMPTY_SLOT,
        fuse_swiglu_quant=Slot.of("swiglu" in op.execution.fusion.fused_members and "quantize" in op.execution.fusion.fused_members)
        if op.execution.fusion.fused_members else EMPTY_SLOT,
        windowed=Slot.of(geometry.value.window_size > 0) if geometry.present else EMPTY_SLOT,
        max_query_tokens=Slot.of(max((q for q, _ in geometry.value.sequences), default=geometry.value.query_tokens)) if geometry.present else EMPTY_SLOT,
        local_gqa_ratio=Slot.of(geometry.value.num_q_heads // geometry.value.num_kv_heads)
        if geometry.present and geometry.value.num_kv_heads else EMPTY_SLOT,
        kv_heads=Slot.of(geometry.value.num_kv_heads) if geometry.present else EMPTY_SLOT,
        kv_lora_rank=attention.kv_lora_rank if attention.kv_lora_rank.present
        else Slot.of(prolog.value.kv_lora_rank) if prolog.present else EMPTY_SLOT,
        page_size=attention.page_size if attention.page_size.present else
        Slot.of(geometry.value.paged.value.page_size) if geometry.present and geometry.value.paged.present else EMPTY_SLOT,
        pcp=sharding.pcp, dcp=sharding.dcp_degree,
        sp=sharding.sp if sharding.sp.present else (
            Slot.of(True)
            if op.family == "pad" and sharding.sequence_parallel.present and sharding.sequence_parallel.value.enabled
            else EMPTY_SLOT
        ),
        vision_bias_width=kernels.vision_bias_width, paired_float_sfa=kernels.paired_float_sfa,
        native_quantize_and_scatter=attention.direct_cache_write,
        pcp_restore_idx=sharding.pcp_restore,
        candidate_scores_dtype=kernels.score_dtype,
        dcp_int8_indexer_ports=Slot.of(True) if native_kind == Slot.of(SymbolName("VllmAscendQuantLightningIndexerV2"))
        or (native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2)) and any(
            binding.port.value == "index_scales"
            for binding in op.ports.input_bindings.value_or(())
        )) else EMPTY_SLOT,
        norm_has_bias=pointwise.norm_has_bias, reduction_width=pointwise.reduction_width,
        active_requests=kernels.native_requests, token_aligned_rows=op.execution.token_work.token_aligned_rows,
        metadata_batch=lowering.metadata_batch, semantic_family=lowering.semantic_family, swiglu_boundary=swiglu_boundary(op),
        kernel=(
            Slot.of(lowering.kernel.value.value) if lowering.kernel.present
            else Slot.of(native_call.native_kinds[0]) if native_call is not None and len(native_call.native_kinds) == 1
            else EMPTY_SLOT
        ),
        output_format=quant.output_format, activation_group_size=quant.activation_group_size,
        linear_method=Slot.of(linear.linear_method) if linear is not None else quant.linear_method,
        graph_physical_query_rows=native_rows,
        value_head_dim=attention.value_head_dim, scale_count=quant.scale_count,
        moe_comm_method=moe.moe_comm_mode,
        state_dtype=Slot.of(_text(quant.state_dtype)) if quant.state_dtype.present else
        Slot.of(recurrent_kernel.state_dtype) if recurrent_kernel is not None else EMPTY_SLOT,
        comm_stage=Slot.of(op_enums.parse_comm_stage(dispatch.stage)) if dispatch is not None else stage,
        kda_caller=(
            Slot.of(KdaCallerAbi.PREPROCESSED_FP32)
            if (
                (recurrent_kernel is not None and recurrent_kernel.kda.present
                 and recurrent_kernel.kda.value.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value)
                or lowering.implementation.value_or("").endswith("arch35")
            )
            else EMPTY_SLOT
        ),
        dispatch_with_quant=Slot.of(dispatch.comm_quant_mode > 0) if dispatch is not None else EMPTY_SLOT,
        lora=Slot.of(dispatch.has_lora) if dispatch is not None else EMPTY_SLOT,
        mc2_comm_alg=Slot.of(dispatch.mc2_comm_alg) if dispatch is not None else EMPTY_SLOT,
    )
    channels = geometry.value.channel_quantization if geometry.present else EMPTY_SLOT
    cache_store_kind = _derive_cache_store_kind(op, plane_count, native_kind)
    barrier_role = _derive_barrier_role(op)
    state_obligation_planes = _derive_state_obligation_planes(op, native_kind)
    return LogicalOpAttributes(
        abi=Slot.of(abi), activation_kind=pointwise.activation,
        barrier_role=barrier_role,
        block_size=launch_block, cache_kind=attention.cache_kind,
        cache_store_kind=cache_store_kind,
        causal=Slot.of(geometry.value.causal) if geometry.present else EMPTY_SLOT,
        comm_dtype=quant.comm_dtype, comm_quant_mode=comm_quant_mode,
        destination_stage=sharding.destination_stage, dispatch_quant_mode=dispatch_quant_mode,
        enable_fused_mc2=moe.fused_mc2_level if moe.fused_mc2_level.present else megamoe.base.effective_enable_fused_mc2,
        ep=sharding.ep if sharding.ep.present else megamoe.base.world_size,
        fa_quant_mode=Slot.of(op_enums.parse_fa_quant_mode(cache.fa_quant_mode)),
        group_axis=group_axis, has_bias=pointwise.bias, head_dim=head_dim, hidden_size=pointwise.hidden_size,
        hc_mult=pointwise.hc_mult, has_active_mask=megamoe.base.use_active_mask,
        kv_dtype=quant.kv_cache_dtype if quant.kv_cache_dtype.present else Slot.of(cache.main_kv_dtype),
        kv_plane_count=plane_count, kv_pointwise_kind=op.kv_pointwise_kind,
        linear_role=lowering.linear_role, local_q_heads=local_heads, materialization_reason=op.ports.materialization_reason,
        projection_role=lowering.linear_role if group_axis == Slot.of(AxisName("local_tp")) else EMPTY_SLOT,
        megamoe_geometry_eligible=Slot.of(True) if moe.megamoe_geometry.present else EMPTY_SLOT,
        native_kind=Slot.of(SymbolName(native_kind.value.value)) if native_kind.present else EMPTY_SLOT,
        norm_caller_weight_offset=Slot.of(normalize.gamma_offset) if normalize is not None else EMPTY_SLOT,
        norm_weight_dtype=quant.norm_weight_dtype,
        norm_gamma_runtime_format=Slot.of(op_enums.parse_numeric_format(_text(quant.norm_parameter_dtype)))
        if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        norm_weight_offset=norm_offset, num_experts=moe.num_experts, num_tokens=num_tokens,
        prefill_kv_handoff_dtype=cache.prefill_kv_handoff_dtype
        if op.family == "cache_store" and cache.prefill_kv_handoff_dtype.present else EMPTY_SLOT,
        program_kind=lowering.program_kind, qk_rope_head_dim=attention.rotary_dim,
        sequence_count=sequence_count,
        state_obligation_planes=state_obligation_planes,
        vocab_size=op.execution.token_work.vocab_size,
        sample_probabilistic=Slot.of(sampling.consumes_rng) if sampling is not None else EMPTY_SLOT,
        k=speculation.draft_proposal_tokens if speculation.draft_proposal_tokens.present else
        Slot.of(sampling.num_speculative_tokens) if sampling is not None else EMPTY_SLOT,
        max_n=speculation.prompt_lookup_max,
        history_tokens=attention.context_rows,
        selection_index_read_bytes=attention.selection_index_read_bytes,
        sfa_dcp_active=selection.sharded_indexer if selection is not None else EMPTY_SLOT,
        has_kpool_indexer=Slot.of(True) if (
            attention.pool_key_indexer.present
            or (attention.packed_cache.present
                and attention.packed_cache.value.region in {"index_pool", "index_pool_scale"})
        ) else EMPTY_SLOT,
        source_views=op.ports.source_views,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        reduction_kind=Slot.of(_collective_reduction(op, _semantic_kind(op)))
        if _semantic_kind(op) in {"allreduce", "reduce_scatter"} else op.sharding.reduce_op,
        draft_quant_mode=Slot.of(op_enums.parse_linear_quant_method(linear.linear_method))
        if op.phase.startswith("draft") and linear is not None else EMPTY_SLOT,
        is_act_and_mul=Slot.of(True) if _matrix_execution(op).mx_quant.present
        and _matrix_execution(op).mx_quant.value.epilogue_activation in {"swiglu", "geglu", "situ"} else EMPTY_SLOT,
        speculative_role=op.speculative_role, top_k=moe.top_k, weight_dtype=quant.weight_dtype,
        channel_quantization_sha256=Slot.of(canonical_sha256(tuple(plane.to_dict() for plane in channels.value)))
        if channels.present else EMPTY_SLOT,
    )


def logical_program_nodes(
    entries: Iterable[tuple[int, tuple[LogicalOpNode, ...]]],
) -> tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]:
    """Accept native Stage-2 SSA LogicalOpNode streams directly without OpSpec round-trip."""
    return tuple((int(replica), tuple(nodes)) for replica, nodes in entries)


def bridge_logical_node_to_opspec(
    node: LogicalOpNode, *, default_phase: StepPhase,
) -> OpSpec:
    """# TEMP_B1_TO_B4_BRIDGE: adapt a native LogicalOpNode to legacy Stage-3 OpSpec helpers."""
    attrs = node.logical_attrs
    matrix = node.execution.matrix.value if node.execution.matrix.present else None
    if matrix is not None and matrix.matrix_shape.present:
        shape: tuple[int, ...] = matrix.matrix_shape.value
    elif attrs.matrix_geometry.present:
        geo = attrs.matrix_geometry.value
        shape = (geo.m, geo.n, geo.k)
    elif node.logical_outputs:
        shape = node.logical_outputs[0].shape
    elif node.logical_inputs:
        shape = node.logical_inputs[0].shape
    else:
        shape = ()
    dtype = (
        node.logical_outputs[0].dtype.value if node.logical_outputs
        else node.logical_inputs[0].dtype.value if node.logical_inputs
        else "bf16"
    )
    phase = "draft" if node.role == "draft" else node.role or default_phase
    deps = tuple(dict.fromkeys((*node.data_deps, *node.control_deps)))
    returns = tuple(spec.name for spec in node.logical_outputs[1:]) if len(node.logical_outputs) > 1 else ()
    producers_by_index = {index: (producer, port) for index, producer, port in node.input_producers}
    tensor_inputs = tuple(
        TensorGeometry(
            PortName(spec.name), Slot.of(spec.dtype), Slot.of(spec.shape),
            storage_bytes=Slot.of(spec.logical_bytes),
            producer=Slot.of(NodeId(producers_by_index[idx][0])) if idx in producers_by_index else EMPTY_SLOT,
            producer_port=Slot.of(PortName(producers_by_index[idx][1])) if idx in producers_by_index else EMPTY_SLOT,
        )
        for idx, spec in enumerate(node.logical_inputs)
    )
    tensor_outputs = tuple(
        TensorGeometry(
            PortName(spec.name), Slot.of(spec.dtype), Slot.of(spec.shape),
            storage_bytes=Slot.of(spec.logical_bytes),
        )
        for spec in node.logical_outputs
    )
    input_bindings = tuple(
        PortBindingRecord(NodeId(producer), PortName(port))
        for _, producer, port in node.input_producers
    )
    control_edges = tuple(ControlEdgeRecord(NodeId(dep), "control_deps") for dep in node.control_deps)
    base_ports = node.ports
    ports = replace(
        base_ports,
        tensor_inputs=base_ports.tensor_inputs or tensor_inputs,
        tensor_outputs=base_ports.tensor_outputs or tensor_outputs,
        input_bindings=base_ports.input_bindings if base_ports.input_bindings.present else (
            Slot.of(input_bindings) if input_bindings else EMPTY_SLOT
        ),
        control_edges=base_ports.control_edges if base_ports.control_edges.present else (
            Slot.of(control_edges) if control_edges else EMPTY_SLOT
        ),
        component_exit=base_ports.component_exit if base_ports.component_exit.present else (
            Slot.of(True) if node.is_component_exit else EMPTY_SLOT
        ),
        published_call_output=base_ports.published_call_output if base_ports.published_call_output.present else (
            Slot.of(PortName(node.published_call_output_port.value))
            if node.published_call_output_port.present else EMPTY_SLOT
        ),
        materialization_reason=(
            base_ports.materialization_reason if base_ports.materialization_reason.present
            else attrs.materialization_reason
        ),
        source_views=base_ports.source_views or attrs.source_views,
    )
    members = tuple(
        bridge_logical_node_to_opspec(member, default_phase=default_phase)
        for member in node.contraction_members
    )
    return OpSpec(
        op_id=node.op_id, family=node.semantic_kind, phase=phase, stage=node.stage, layer=node.layer_idx,
        requests=node.requests, semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        deps=deps, dtype=dtype, returns=returns, stream=node.stream, source_boundary=node.source_boundary,
        semantics=node.semantics, capture=node.capture, ports=ports, quant=node.quant,
        sharding=node.sharding, execution=node.execution, provenance=node.provenance, precision_abi=EMPTY_SLOT,
        kv_pointwise_kind=node.kv_pointwise_kind if node.kv_pointwise_kind.present else attrs.kv_pointwise_kind,
        speculative_role=node.speculative_role if node.speculative_role.present else attrs.speculative_role,
        contraction_members=members,
    )


def bridge_logical_program_rank_ops(program: VerifiedLogicalProgram) -> tuple[RankOps, ...]:
    """# TEMP_B1_TO_B4_BRIDGE: adapt VerifiedLogicalProgram ranks for legacy Stage-3 OpSpec helpers."""
    phase = program.graph.phase
    return tuple(
        RankOps(
            replica,
            tuple(bridge_logical_node_to_opspec(node, default_phase=phase) for node in nodes),
        )
        for replica, nodes in program.graph.nodes_by_rank
    )


def logical_nodes(
    ops: Iterable[OpSpec], phase: StepPhase, cache: CacheDtypeBinding, *,
    model: ModelSpec | None = None, speculative_tokens: int = 0, bind_iteration_joins: bool = False,
) -> Iterator[LogicalOpNode]:
    """# TEMP_B1_TO_B4_BRIDGE: project unmigrated OpSpec frontend streams onto LogicalOpNode."""
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op, by_id) for op in ops}
    layers = {layer.index: layer for layer in model.layer_plans} if model is not None else {}
    attention_rows: dict[str, int] = {}
    for op in ops:
        op_phase = op.phase
        role: LogicalRole = phase
        if op_phase in ("draft", "draft_prefill"):
            role = "draft"
        elif op_phase in ("prefill", "decode", "mixed", "verify"):
            role = operator_choice(op_phase, ("prefill", "decode", "mixed", "verify"))
        data, controls = _ordered_edges(op, by_id)
        kind = _semantic_kind(op)
        layer = layers.get(op.layer)
        layer_attention = layer.attention if layer is not None else None
        if (
            _axis(op) == "dcp" or (kind == "mla" and op.sharding.dcp_degree.value_or(1) > 1)
            or kind in {"dcp_attention", "dcp_logsumexp_attention_update"}
        ):
            kind = "dcp"
        elif kind == "attention":
            kind = layer_attention if layer_attention in {"gqa", "mla"} else "gqa"
        elif kind in {"recurrent_vector", "recurrent_scan", "linear_attention"} and layer_attention in {"kda", "gdn"}:
            kind = layer_attention
        inputs = _inputs(op, data, values, by_id)
        outputs = _tensors(values[op.op_id])
        published_port = _caller_output_port(op)
        if _is_draft_context_query_ready(op) and published_port == "draft_ready":
            # Context-only draft prefill publishes completion of the cache
            # stores. The barrier has no physical output buffer.
            outputs = (TensorSpec("draft_ready", (0,), DTypeCode.BOOL, 0),)
        join_rows: Slot[int] = EMPTY_SLOT
        if bind_iteration_joins:
            op_rows = outputs[0].shape[0] if (outputs and outputs[0].shape) else (op.local_shape[0] if op.local_shape else 0)
            if op.family == "attention":
                attention_rows[op.op_id] = op.execution.attention.query_rows.value_or(op_rows)
            if op.family == "output_projection" and len(op.deps) > 1 and all(dep in attention_rows for dep in op.deps):
                rows = sum(attention_rows[dep] for dep in op.deps)
                if rows == op_rows:
                    join_rows = Slot.of(rows)
        attributes = _logical_attributes(op, cache)
        members = (
            tuple(logical_nodes(
                op.contraction_members, phase, cache, model=model, speculative_tokens=speculative_tokens,
            ))
            if op.contraction_members else ()
        )
        yield LogicalOpNode(
            op.op_id, parse_kernel_family(kind), op.layer, role, _tensors(inputs), outputs,
            data, controls,
            op.execution.lowering.structure_role.value
            if op.execution.lowering.structure_role.present
            else parse_kernel_family(op.family),
            semantics=_algebraic_semantics(
                op, cache, layer if not op.phase.startswith("draft") else None,
                model.vocab_size if model else 0, speculative_tokens,
            ),
            input_producers=tuple(
                (index, value["producer"], value["value_id"])
                for index, value in enumerate(inputs) if value["producer"] in by_id
            ),
            is_component_exit=op.ports.component_exit.value_or(False),
            published_call_output_port=Slot.of(published_port) if published_port else EMPTY_SLOT,
            logical_attrs=replace(attributes, iteration_attention_join_rows=join_rows),
            ports=op.ports,
            quant=op.quant,
            sharding=op.sharding,
            execution=op.execution,
            capture=op.capture,
            provenance=op.provenance,
            stage=op.stage,
            requests=op.requests,
            stream=op.stream,
            source_boundary=op.source_boundary,
            contraction_members=members,
            speculative_role=op.speculative_role,
            kv_pointwise_kind=op.kv_pointwise_kind,
        )


def logical_rank_nodes(
    entries: Iterable[tuple[int, tuple[OpSpec, ...]]], phase: StepPhase, cache: CacheDtypeBinding, *,
    model: ModelSpec, speculative_tokens: int, bind_iteration_joins: bool = False,
) -> Iterator[tuple[int, tuple[LogicalOpNode, ...]]]:
    """# TEMP_B1_TO_B4_BRIDGE: share logical tensors and edges across unmigrated OpSpec replicas."""
    templates: dict[int, tuple[tuple[OpSpec, ...], tuple[LogicalOpNode, ...]]] = {}
    for replica, ops in entries:
        template = templates.get(len(ops))
        if template is not None:
            source, nodes = template
            if all(
                _same_rank_operator(old, new) and _same_rank_value(old.owner_schedule, new.owner_schedule)
                for old, new in zip(source, ops, strict=True)
            ):
                yield replica, nodes
                continue
        nodes = tuple(logical_nodes(
            ops, phase, cache, model=model, speculative_tokens=speculative_tokens,
            bind_iteration_joins=bind_iteration_joins,
        ))
        templates.setdefault(len(ops), (ops, nodes))
        yield replica, nodes
