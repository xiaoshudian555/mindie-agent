# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Semantic kind classification, algebraic semantics projection, and SSA vector synthesis.

[Role] Classify OpSpec semantic kind and project producer declarations onto OpAlgebraicSemantics and VectorSemantics.
[Invariants] Algebraic projections read typed IR contracts without altering executable ABI selection.
[Timeouts & Locks] Pure synchronous projections with no I/O or locks.
[Side-Effect Policy] Returns immutable semantics records.
"""
from __future__ import annotations

from dataclasses import replace
from math import prod, sqrt
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode
from mindie_agent.sim.ir.leaf_specs import (
    POINTWISE_VECTOR_VARIANTS,
    VECTOR_NORM_VARIANTS,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    AttentionSemantics,
    AuxiliaryModelSemantics,
    CastConversionSpec,
    CollectiveSemantics,
    ContextParallelSemantics,
    EmbeddingSemantics,
    ExpertLogitWeightLaw,
    GroupedTopkScoreSelector,
    HashTableIdSelector,
    LinearSemantics,
    LogicalRegionTransfer,
    MemoryPoolTier,
    MoeRoutingSemantics,
    MoeSelector,
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    PackedSubregionSpec,
    QuantPlaneSpec,
    RecurrentSemantics,
    RecurrentStatePlaneSpec,
    ReductionOrderKind,
    RotaryPositionalSemantics,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    SpeculationSamplingSemantics,
    TopkScoreSelector,
    TransferOffloadSemantics,
    TransferPlaneKind,
    VectorSemantics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec, operator_choice

from .geometry import (
    _matrix_transposes,
    _offload_payload_bytes,
    _rotary_params,
    _typed_attention_geometry_tuple,
    _typed_input_port_shape,
)
from .semantics_vector import _reduction, _semantic_dtype
from .specs_matrix_attn import _sparse_indexer_spec
from .types import (
    _COLLECTIVE_FAMILY_ALIASES,
    _COLLECTIVES,
    _CONVOLUTIONS,
    _INDEXER_FAMILIES,
    _MATRIX_SHAPE_RANK,
    _MLA_FAMILIES,
    _MLA_PROLOG_NATIVE_KINDS,
    _OTHER_COLLECTIVES,
    _RECURRENT_FAMILIES,
    _ROUTING_FAMILIES,
    _attention_geometry,
    _axis,
    _collective,
    _is_ep_combine_op,
    _is_matrix,
    _is_mesh_axis,
    _is_route_pack_op,
    _is_route_unpack_op,
    _is_router_topk_stage,
    _is_vision_attention,
    _kernels,
    _matrix_execution,
    _text,
    _transport,
)

_KDA_PACKED_PROJECTION_CATEGORY: Final[str] = "kda.qkv"


def _semantic_kind(op: OpSpec) -> str:
    family = op.execution.fusion.fusion_role.text_or(op.family)
    if (
        op.semantics.present and isinstance(vector := op.semantics.value, VectorSemantics)
        and len(vector.terms) == 1 and (vector.situ.present or vector.terms[0].operation == "slice")
    ):
        planned = op.execution.lowering.semantic_family
        if planned.present:
            return planned.value.value
    if (
        op.execution.recurrent.state_contract.text_or() == "state_publish"
        and op.execution.recurrent.recurrent_attention_kind.text_or() == "gdn"
    ):
        return "ssm_state_commit"
    if op.execution.moe.megamoe_geometry.present:
        return "megamoe"
    recurrent_call = _kernels(op).recurrent
    if recurrent_call.present and recurrent_call.value.variant == "recover_ssm_commit":
        return "recover_ssm"
    attention = _attention_geometry(op)
    native = _text(op.execution.lowering.native_kind)
    if (
        (attention.present and attention.value.prolog.present)
        or family == "mla_prolog_composite"
        or native in _MLA_PROLOG_NATIVE_KINDS
    ):
        return "mla_prolog"
    if (
        family == "topk" and not _is_router_topk_stage(op)
        and (
            _kernels(op).routing.present
            or op.execution.moe.score_function.present
            or "moegating" in native.lower()
        )
    ):
        if native == cann_symbols.MoeGatingTopKHash:
            return "moe_gating_topk_hash"
        return "moe_gating_topk"
    if native == "InplacePartialRotaryMul":
        return "inplace_partial_rotary_mul"
    if op.execution.moe.ffn_role == Slot.of("shared_join") or (
        family == "elementwise" and op.execution.moe.correction_bias_elements.present
    ):
        return "add"
    if op.execution.moe.ffn_role == Slot.of("shared_gate") or (
        family == "elementwise"
        and (
            op.execution.moe.routed_scaling_factor.present
            or op.execution.pointwise.normalization == Slot.of("inverse_sqrt_width")
        )
    ):
        return "mul"
    if family == "elementwise" and op.execution.speculation.draft_vocab_size.present:
        return "state_scatter"
    if (
        family == "elementwise"
        and op.execution.pointwise.norm_type == Slot.of("rmsnorm")
        and op.execution.pointwise.gate_present.value_or(False)
    ):
        return "gated_rmsnorm"
    if (
        family == "kv_compress_epilog"
        and not op.execution.attention.direct_cache_write.value_or(False)
        and not op.execution.attention.cache_epilog.present
        and not native
    ):
        return "cache_store"
    if family == "recurrent_scan" and native == "RecurrentKda":
        return "kda"
    if family == "copy" and _kernels(op).state_shape.present:
        return "tensor_select"
    if family == "elementwise" and not native and (
        (recurrent_call.present and recurrent_call.value.causal_conv.present)
        or op.execution.recurrent.kernel_width.present
    ):
        return "short_convolution"
    if family == "attention" and attention.present and attention.value.variant in {"paged_mla", "flash_mla"}:
        return "paged_mla"
    if family == "attention" and (
        op.execution.lowering.program_kind.text_or("") in {
            "indexed_attention", "latent_attention", "dense_latent_attention_generic",
        }
        or _kernels(op).mla_attention_mode.present
        or (attention.present and attention.value.mla.present)
    ):
        return "mla"
    return "mul" if family == "multiply" else family


def _quant_plane(
    dtype: DTypeCode, scale: str = "", *, group_size: int = 0, layout: str = "",
    granularity: str = "", zero_point: str = "",
) -> QuantPlaneSpec:
    scale_dtype = Slot.of(_semantic_dtype(scale, DTypeCode.FP32)) if scale and scale != "none" else EMPTY_SLOT
    scheme: Literal["unquantized", "per_tensor", "per_channel", "per_token", "per_group", "mx_block"]
    if dtype in {DTypeCode.MXFP4, DTypeCode.MXFP8}:
        scheme = "mx_block"
    elif group_size:
        scheme = "per_group"
    elif granularity in {"per_token", "per_row"}:
        scheme = "per_token"
    elif granularity == "per_channel":
        scheme = "per_channel"
    else:
        scheme = "per_tensor" if scale_dtype.present else "unquantized"
    storage_format: Literal["nd", "nz", "fractal_z", "nc1hwc0", "packed_int4x2"] = "nd"
    if dtype == DTypeCode.INT4:
        storage_format = "packed_int4x2"
    elif layout in {"NZ", "FRACTAL_NZ"}:
        storage_format = "nz"
    elif layout in {"FRACTAL_Z", "FRACTAL_ZN"}:
        storage_format = "fractal_z"
    elif layout == "NC1HWC0":
        storage_format = "nc1hwc0"
    return QuantPlaneSpec(
        scheme, dtype, scale_dtype, Slot.of(_semantic_dtype(zero_point)) if zero_point else EMPTY_SLOT,
        Slot.of(-1) if group_size else EMPTY_SLOT, group_size=Slot.of(group_size) if group_size else EMPTY_SLOT,
        storage_format=storage_format,
    )


def _packed_subregions(op: OpSpec) -> tuple[PackedSubregionSpec, ...]:
    roles: tuple[Literal["q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a"], ...] = (
        "q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a",
    )
    stride = max((part.columns.stop for part in op.ports.packed_projection_slices), default=0)
    if (
        len(op.local_shape) == _MATRIX_SHAPE_RANK
        and any(part.port.value in {"f_a", "g_a"} for part in op.ports.packed_projection_slices)
    ):
        stride = op.local_shape[1]
    return tuple(
        PackedSubregionSpec(
            operator_choice(role, roles), -1, 1, stride, part.columns.start, part.columns.stop - part.columns.start,
        )
        for part in op.ports.packed_projection_slices
        if (role := part.port.value) in roles and 0 <= part.columns.start < part.columns.stop
    )


def _linear_algebra(op: OpSpec, family: str) -> LinearSemantics:
    quant = op.quant
    abi = op.precision_abi.value if op.precision_abi.present else None
    dtype = _semantic_dtype(op.dtype)
    accum = _semantic_dtype(abi.accum_dtype, DTypeCode.FP32) if abi else quant.accum_dtype.value_or(DTypeCode.FP32)
    act = _semantic_dtype(abi.input_dtype if abi else quant.input_format.text_or(""), quant.input_dtype.value_or(dtype))
    weight = _semantic_dtype(
        abi.weight_dtype if abi else quant.weight_format.text_or(""), quant.weight_dtype.value_or(dtype),
    )
    output = _semantic_dtype(
        abi.output_dtype if abi else quant.output_format.text_or(""), quant.output_dtype.value_or(dtype),
    )
    matrix = _matrix_execution(op)
    grouped = (
        matrix.grouped.present or matrix.group_list_values.present
        or bool(op.sharding.group_rows or op.execution.lowering.matrix_group_rows)
        or family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"}
    )
    trans_a, trans_b = _matrix_transposes(op)
    bias = op.execution.pointwise.bias.value_or(False)
    act_plane = _quant_plane(
        act, abi.act_scale_dtype if abi else quant.activation_scale_format.text_or(""),
        group_size=(abi.act_group_size if abi else 0) or quant.activation_group_size.value_or(0),
        granularity="per_token" if (abi.activation_quant_mode if abi else quant.activation_quant_mode.value_or("none"))
        == "dynamic_per_token" else "",
    )
    weight_plane = _quant_plane(
        weight, abi.weight_scale_dtype if abi else quant.weight_scale_format.text_or(""),
        group_size=(abi.weight_block[-1] if abi and abi.weight_block else quant.group_size.value_or(0)),
        layout=abi.weight_layout if abi else op.ports.layout_b.value_or(quant.weight_layout.value_or("ND")),
        granularity=quant.scale_granularity.text_or(""), zero_point=abi.weight_offset_dtype if abi else "",
    )
    return LinearSemantics(
        transpose_a=trans_a, transpose_b=trans_b, has_bias=bias, accum_dtype=accum, reduction=_reduction(accum),
        epilogue_order=(
            *(("bias",) if bias else ()),
            *(("scale",) if act_plane.scale_dtype.present or weight_plane.scale_dtype.present else ()),
            *(("activation",) if family == "dequant_swiglu_quant"
              or (matrix.mx_quant.present and matrix.mx_quant.value.epilogue_activation == "swiglu") else ()),
            *(("cast",) if abi and abi.explicit_cast_on_exit else ()),
        ),
        group_mode="grouped" if grouped else "batched" if family == "batch_matmul" else "none",
        group_list_encoding=matrix.grouped.value.group_list_type if matrix.grouped.present else "cumsum" if grouped else "none",
        act_quant=act_plane, weight_quant=weight_plane,
        bias_quant=Slot.of(_quant_plane(accum)) if bias else EMPTY_SLOT, output_quant=_quant_plane(output),
        packed_subregions=_packed_subregions(op),
    )


def _attention_algebra(
    op: OpSpec, family: str, cache: CacheDtypeBinding, layer: LayerPlan | None,
) -> AttentionSemantics:
    attention = op.execution.attention
    declared = _attention_geometry(op)
    geometry = declared.value if declared.present else None
    mla = geometry.mla.value if geometry and geometry.mla.present else None
    latent = mla.kv_lora_rank if mla else attention.kv_lora_rank.value_or(layer.kv_lora_rank if layer else 0)
    is_mla = bool(mla or latent or family in _MLA_FAMILIES)
    _, _, heads, width, _ = _typed_attention_geometry_tuple(op)
    heads = geometry.num_q_heads if geometry else attention.heads.value_or(op.sharding.local_heads.value_or(heads))
    width = geometry.head_dim if geometry else attention.head_dim.value_or(width)
    kv_heads = geometry.num_kv_heads if geometry else attention.kv_heads.value_or(
        op.ports.kv_ports[0].heads if op.ports.kv_ports else (1 if is_mla else heads),
    )
    rope = mla.qk_rope_head_dim if mla else attention.rotary_dim.value_or(layer.qk_rope_head_dim if layer else 0)
    nope = mla.qk_nope_head_dim if mla else ((layer.qk_nope_head_dim or max(0, width - rope)) if layer else max(0, width - rope))
    if not is_mla:
        nope = max(0, width - rope)
    q_rank = mla.q_lora_rank if mla else (layer.q_lora_rank if layer else 0)
    window = geometry.window_size if geometry else (layer.window if layer else 0)
    causal = geometry.causal if geometry else not attention.noncausal.value_or(
        _is_vision_attention(op) or (layer.noncausal_attention if layer else False),
    )
    paged = geometry.paged.value if geometry and geometry.paged.present else None
    view = attention.attention_tensor_view
    layout = geometry.kv_layout if geometry else attention.kv_layout.value_or(
        view.value.kv_layout.value_or(cache.kv_layout) if view.present else cache.kv_layout,
    )
    cache_dtype = _semantic_dtype(geometry.kv_dtype if geometry else cache.main_kv_dtype)
    cache_dtype = op.quant.kv_cache_dtype.value_or(cache_dtype)
    representation = attention.cache_format
    k_plane = _quant_plane(
        representation.value.dtype if representation.present else cache_dtype,
        representation.value.scale_dtype.text_or("") if representation.present else "",
        group_size=representation.value.group_size.value_or(0) if representation.present else 0,
        layout=layout,
    )
    v_plane = k_plane
    for port in op.ports.kv_ports:
        if port.port.value in {"key", "k"}:
            k_plane = replace(k_plane, storage_dtype=port.dtype)
        elif port.port.value in {"value", "v"}:
            v_plane = replace(v_plane, storage_dtype=port.dtype)
    parallel = geometry.cp.value if geometry and geometry.cp.present else None
    pcp = parallel.pcp_degree if parallel else op.sharding.pcp.value_or(1)
    dcp = parallel.dcp_degree if parallel else op.sharding.dcp_degree.value_or(1)
    zigzag = parallel.dual_chunk_load_balanced if parallel else False
    cp = Slot.of(ContextParallelSemantics(
        pcp, dcp, "ring_zigzag" if zigzag else "kv_head_striped" if dcp > 1 else "contiguous_prefix",
        _reduction(order=ReductionOrderKind.CROSS_RANK_RING if pcp > 1 else ReductionOrderKind.CROSS_RANK_TREE),
        "diagonal_two_chunk" if zigzag else "varlen_prefix" if causal else "none",
    )) if max(pcp, dcp) > 1 else EMPTY_SLOT
    sparse = attention.indexed_attention_geometry.present or (
        geometry is not None and geometry.variant in {"dsa_sparse_mla", "mqsmla_v41", "sharedkv"}
    )
    absorbed = mla.absorbed if mla else not attention.unabsorbed_mla_prefill.value_or(op.phase.endswith("prefill"))
    owner = layer.kv_owner_layer_id if layer and layer.kv_owner_layer_id >= 0 else op.layer
    return AttentionSemantics(
        "mha_gqa" if not is_mla else "sparse_dsa_mla" if sparse else "mla_absorbed_decode"
        if absorbed and not op.phase.endswith("prefill") else "mla_lora_q" if q_rank else "mla_direct_q",
        heads, kv_heads, nope, rope,
        geometry.v_head_dim if geometry else attention.v_head_dim.value_or(
            attention.value_head_dim.value_or(layer.v_head_dim or width if layer else width),
        ),
        Slot.of(latent) if latent else EMPTY_SLOT, attention.softmax_scale.value_or(1 / sqrt(max(1, nope + rope))),
        _reduction(), "none" if not causal else "sliding_window" if window else "causal",
        Slot.of(window) if window else EMPTY_SLOT, paged.has_sinks if paged else False,
        "paged_slot_index" if paged or layout.startswith("PA_") or (view.present and view.value.block_table.present)
        else "contiguous_offset",
        k_plane, v_plane, owner, cp,
    )


def _recurrent_algebra(op: OpSpec, family: str, cache: CacheDtypeBinding, layer: LayerPlan | None) -> RecurrentSemantics:
    recurrent = op.execution.recurrent
    declared = _kernels(op).recurrent
    geometry = declared.value if declared.present else None
    gdn = geometry.gdn.value if geometry and geometry.gdn.present else None
    kda = geometry.kda.value if geometry and geometry.kda.present else None
    conv = geometry.causal_conv.value if geometry and geometry.causal_conv.present else None
    convolution = conv is not None or family in _CONVOLUTIONS
    mechanism = recurrent.recurrent_attention_kind.text_or(layer.attention if layer else family)
    prefill = op.phase.endswith("prefill")
    heads = op.execution.attention.heads.value_or(op.sharding.local_heads.value_or(layer.linear_heads if layer else 0))
    key_heads = _kernels(op).key_heads.value_or(heads)
    q, k, v = (gdn.hq, gdn.hk, gdn.hv) if gdn else (kda.heads, kda.key_heads, kda.heads) if kda else (key_heads, key_heads, heads)
    dk = gdn.dk if gdn else kda.dk if kda else recurrent.dk.value_or(layer.linear_key_head_dim if layer else 0)
    dv = gdn.dv if gdn else kda.dv if kda else recurrent.dv.value_or(layer.linear_head_dim if layer else 0)
    is_kda = bool(kda) or mechanism == "kda"
    is_mamba = mechanism in {"mamba", "ssm"}
    state_dtype = op.quant.state_dtype.value_or(_semantic_dtype(
        geometry.state_dtype if geometry else cache.mamba_ssm_state_dtype, DTypeCode.FP32,
    ))
    state = Slot.of(RecurrentStatePlaneSpec(
        "kda_recurrent_ssm" if is_kda else "mamba_ssm" if is_mamba else "gdn_recurrent_ssm",
        (v, dv, dk) if recurrent.state_layout.value_or("V,K") == "V,K" else (v, dk, dv),
        state_dtype, op.layer,
    )) if not convolution and v and dk and dv else EMPTY_SLOT
    kernel_width = conv.kernel_width if conv else recurrent.kernel_width.value_or(layer.conv_kernel if layer else 0)
    history = recurrent.history_shape.value_or(())
    conv_width = conv.channels if conv else op.local_shape[-1] if op.local_shape else 0
    history_shape = history[-2:] if len(history) >= 2 else (max(0, kernel_width - 1), conv_width)
    conv_state = Slot.of(RecurrentStatePlaneSpec(
        "short_conv_window", history_shape, _semantic_dtype(layer.conv_state_dtype if layer else cache.mamba_conv_state_dtype),
        op.layer,
    )) if convolution and kernel_width else EMPTY_SLOT
    return RecurrentSemantics(
        "short_conv_only" if convolution else "kda_chunk" if is_kda else "mamba2_ssd" if is_mamba
        else "gdn_chunk_delta" if prefill else "gdn_recurrent_step",
        q, k, v, dk, dv, Slot.of(kernel_width) if kernel_width else EMPTY_SLOT,
        recurrent.wy_cube_speculative_verify.value_or(False) or (prefill and gdn is not None),
        state, conv_state,
    )


def _moe_algebra(op: OpSpec, family: str, layer: LayerPlan | None) -> MoeRoutingSemantics:
    moe = op.execution.moe
    realization = moe.routing_realization.value if moe.routing_realization.present else None
    spec = _kernels(op).routing
    route = spec.value if spec.present else None
    experts = moe.num_experts.value_or(realization.num_logical_experts if realization else (
        route.num_experts if route else layer.num_experts if layer else 0
    ))
    top_k = moe.top_k.value_or(realization.top_k if realization else route.top_k if route else layer.top_k if layer else 1)
    score = moe.score_function.text_or(layer.router_mode if layer else "softmax")
    score_fn: Literal["softmax", "sigmoid", "identity"] = (
        "sigmoid" if score == "sigmoid" else "identity" if score in {"linear", "identity"} else "softmax"
    )
    groups = moe.groups.value_or(route.group_count if route else 1)
    correction = moe.correction_bias_elements.value_or(0) > 0 or (route is not None and route.has_correction_bias)
    selector: MoeSelector
    if (
        moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"}
        or (family == "moe_gating_topk_hash" and moe.score_function.text_or("") != "sqrtsoftplus")
    ):
        selector = HashTableIdSelector(hash_modulus=experts, top_k=top_k)
    elif groups > 1 and score_fn != "identity":
        selector = GroupedTopkScoreSelector(
            score_fn=score_fn, num_expert_groups=groups, topk_group=moe.group_topk.value_or(route.group_topk if route else 1),
            use_correction_bias=correction, top_k=top_k,
        )
    else:
        selector = TopkScoreSelector(score_fn=score_fn, use_correction_bias=correction, top_k=top_k)
    renorm = moe.renorm.value_or(route.renormalize if route else bool(layer and layer.router_norm_topk))
    phase: Literal["gate_select", "permute_pack", "dispatch_comm", "combine_comm", "unpermute_unpack"] = "gate_select"
    if family in {"moe_unpermute_finalize"} or _is_route_unpack_op(op):
        phase = "unpermute_unpack"
    elif family in {"moe_init_routing", "moe_group_list"} or _is_route_pack_op(op):
        phase = "permute_pack"
    elif family in {"mc2", "mc2_protocol", "moe_transport", "alltoall", "alltoallv", "allgather", "reduce_scatter"}:
        phase = "combine_comm" if _is_ep_combine_op(op) else "dispatch_comm"
    return MoeRoutingSemantics(
        phase, experts, realization.num_physical_experts if realization else experts,
        _transport(op).representative_expert_ids.value_or(()), selector,
        ExpertLogitWeightLaw(
            score_fn="sqrtsoftplus" if score in {"hash", "sqrtsoftplus"} else score_fn,
            renormalize_selected=renorm, denom_mode="plain_sum" if renorm else "none",
            routed_scaling_factor=moe.routed_scaling_factor.value_or(route.routed_scaling_factor if route else 1.0),
        ),
        zero_expert_count=moe.zero_experts.value_or(0),
    )


def _collective_algebra(op: OpSpec, family: str, group: Slot[HcclCommGroup]) -> CollectiveSemantics:
    declaration = _collective(op)
    protocol = declaration.protocol.value if declaration.protocol.present else None
    kind = op.sharding.collective.text_or(declaration.collective_op.text_or(
        protocol.collective if protocol else _COLLECTIVE_FAMILY_ALIASES.get(family) or family,
    ))
    peer = op.sharding.peer_traffic
    matrix = protocol.payload_matrix_bytes if protocol else ()
    if not matrix and peer.present and kind == "alltoallv":
        matrix = tuple(row.payload_bytes for row in peer.value.rows)
        if peer.value.direction == "transpose" and matrix:
            matrix = tuple(tuple(row[column] for row in matrix) for column in range(len(matrix[0])))
    axis = _axis(op) or ("pp" if family == "pp_p2p" else "world")
    return CollectiveSemantics(
        operator_choice(kind if kind in _COLLECTIVES else "direct_peer", (
            "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer",
        )),
        axis if _is_mesh_axis(axis) else "custom_subgroup",
        group.value.ranks if group.present else op.sharding.group_ranks or declaration.explicit_group_ranks.value_or(
            tuple(range(op.sharding.comm_group_size.value_or(op.sharding.steps.value + 1 if op.sharding.steps.present else 0))),
        ),
        Slot.of(_reduction(
            op.quant.accum_dtype.value_or(op.quant.comm_dtype.value_or(_semantic_dtype(op.dtype))),
            order=ReductionOrderKind.CROSS_RANK_RING if not protocol or protocol.algorithm in {"auto", "ring"}
            else ReductionOrderKind.CROSS_RANK_TREE,
        )) if kind in {"allreduce", "reduce_scatter"} else EMPTY_SLOT,
        tuple(tuple(round(size) for size in row) for row in matrix),
    )


def _pointwise_algebra(op: OpSpec, family: str) -> NormPointwiseSemantics:
    pointwise = op.execution.pointwise
    kind: Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm", "pointwise", "cast"]
    if family in {"add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant"}:
        kind = "add_rmsnorm_bias" if pointwise.norm_has_bias.value_or(False) else "add_rmsnorm"
    elif family in {"cast", "rmsnorm", "layernorm"}:
        kind = operator_choice(family, ("cast", "rmsnorm", "layernorm"))
    else:
        kind = "gated_rmsnorm" if family in {"gated_rmsnorm", "norm_gate"} else "pointwise"
    norm = kind not in {"pointwise", "cast"}
    activation = pointwise.activation.text_or(family)
    if activation == "swish":
        activation = "silu"
    act_kinds: tuple[Literal["none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus"], ...] = (
        "none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus",
    )
    dtype = _semantic_dtype(op.dtype)
    return NormPointwiseSemantics(
        kind, pointwise.norm_eps, pointwise.norm_weight_offset.value_or(0.0),
        pointwise.norm_has_weight.value_or(norm), pointwise.norm_has_bias.value_or(False),
        "pre_add_emit_both" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "none",
        "norm_before_gate" if kind == "gated_rmsnorm" else "none",
        Slot.of(_reduction(op.quant.accum_dtype.value_or(DTypeCode.FP32))) if norm else EMPTY_SLOT,
        ActivationScalarSpec(operator_choice(activation, act_kinds) if activation in act_kinds else "none"),
        Slot.of(CastConversionSpec(
            op.quant.input_dtype.value_or(_semantic_dtype(op.quant.input_format.text_or(""), dtype)),
            op.quant.output_dtype.value_or(_semantic_dtype(op.quant.output_format.text_or(""), dtype)),
            RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
        )) if kind == "cast" else EMPTY_SLOT,
    )


def _algebraic_semantics(
    op: OpSpec, cache: CacheDtypeBinding, layer: LayerPlan | None, vocab_size: int, speculative_tokens: int, *,
    comm_group: Slot[HcclCommGroup] = EMPTY_SLOT,
) -> Slot[OpAlgebraicSemantics]:
    """Project typed producer declarations without changing executable lowering."""
    if op.semantics.present:
        return op.semantics
    family = _semantic_kind(op)
    token_work = op.execution.token_work
    attention = op.execution.attention
    if family in _MLA_FAMILIES or family in {"attention", "gqa", "compressed_attention"} or _is_vision_attention(op):
        return Slot.of(_attention_algebra(op, family, cache, layer))
    if family in _INDEXER_FAMILIES:
        idx_q = _typed_input_port_shape(op, frozenset({"q", "query"}))
        idx_dim = (
            op.local_shape[-1] if len(op.local_shape) == _MATRIX_SHAPE_RANK
            else attention.head_dim.value_or(idx_q[-1] if idx_q else (op.local_shape[-1] if op.local_shape else 0))
        )
        idx_rows = (
            prod(op.local_shape[:-1]) if len(op.local_shape) == _MATRIX_SHAPE_RANK
            else attention.query_rows.value_or(idx_q[0] if idx_q else (prod(op.local_shape[:-1]) if op.local_shape else 0))
        )
        geometry = _sparse_indexer_spec(op, op.dtype, idx_dim, idx_rows, cache)
        owner = layer.index_k_owner_layer_id if layer and layer.index_k_owner_layer_id >= 0 else op.layer
        return Slot.of(SparseIndexerSemantics(
            "quant_lightning_int8" if attention.quant_indexer_work.present or (
                _semantic_dtype(geometry.query_dtype) == DTypeCode.INT8
            ) else "lightning_fp16", geometry.index_heads, geometry.index_dim, geometry.topk_items,
            geometry.manager_block_size, owner, _reduction(),
        ))
    if family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}:
        width = op.local_shape[-1] if op.local_shape else 0
        rotary = _rotary_params(op, family, 1, layer.qk_rope_head_dim or width if layer else width)
        return Slot.of(RotaryPositionalSemantics(
            "interleaved_1d" if rotary.interleaved else "neox_1d", rotary.rotary_dim, (rotary.rotary_dim,),
            "cached_cos_sin_index",
        ))
    if family in _RECURRENT_FAMILIES:
        return Slot.of(_recurrent_algebra(op, family, cache, layer))
    if family in _ROUTING_FAMILIES or (
        _axis(op) == "ep" and family in _COLLECTIVES
        and (op.execution.moe.routing_realization.present or op.execution.moe.moe_transport_kind.present)
    ):
        return Slot.of(_moe_algebra(op, family, layer))
    if family in _COLLECTIVES | _OTHER_COLLECTIVES:
        return Slot.of(_collective_algebra(op, family, comm_group))
    if family in {"cache_transfer", "kv_offload_d2h", "kv_offload_h2d", "kv_offload_exchange"}:
        payload = round(op.link_bytes) if family == "cache_transfer" else _offload_payload_bytes(op)
        if payload > 0:
            host, device = MemoryPoolTier.HOST_DRAM, MemoryPoolTier.HBM
            src, dst = (device, device) if family == "cache_transfer" else (host, device) if family == "kv_offload_h2d" else (device, host)
            return Slot.of(TransferOffloadSemantics(logical_transfer=LogicalRegionTransfer(
                TransferPlaneKind.KV_CACHE, src, dst, payload, 0, 0,
            )))
        return EMPTY_SLOT
    if family in {"sampling", "acceptance"}:
        speculation = op.execution.speculation
        proposals = speculation.draft_proposal_tokens.value_or(speculative_tokens)
        draft = op.speculative_role.value_or("none") == "draft_step" or op.phase.startswith("draft")
        if draft or proposals:
            rng = speculation.consumes_rng.value_or(False)
            return Slot.of(SpeculationSamplingSemantics(
                "draft_propose" if draft else "rejection_resample" if family == "acceptance" else "target_verify",
                rng, "none" if draft else "target_sample" if rng else "target_greedy", proposals,
            ))
    if family in {"embedding", "logits"}:
        vocab = token_work.vocab_size.value_or(op.execution.speculation.draft_vocab_size.value_or(vocab_size))
        padded = token_work.vocab_padded_size.value_or(vocab)
        return Slot.of(EmbeddingSemantics(0, vocab, max(0, padded - vocab), is_output_head=family == "logits"))
    if family == "engram_gather" and token_work.table_id.present:
        return Slot.of(AuxiliaryModelSemantics("engram_lookup"))
    if family == "vision_patch_embed" and token_work.patch_embed_kind.present:
        return Slot.of(AuxiliaryModelSemantics("vit_patch_conv"))
    if family == "vision_projector":
        return Slot.of(AuxiliaryModelSemantics("vit_merger"))
    if family in {"gemm", "router", "batch_matmul", "dequant_swiglu_quant"} or _is_matrix(family, op):
        return Slot.of(_linear_algebra(op, family))
    if family in VECTOR_NORM_VARIANTS or family in POINTWISE_VECTOR_VARIANTS or family in {
        "activation", "elementwise", "vector", "gated_rmsnorm", "norm_gate", "sigmoid", "softmax",
    }:
        return Slot.of(_pointwise_algebra(op, family))
    return EMPTY_SLOT
