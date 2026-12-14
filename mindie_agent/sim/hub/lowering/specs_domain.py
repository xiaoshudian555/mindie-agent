# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent, MoE routing/dispatch, collective, hyper-connection, and diffusion LeafKernelSpec builders.

[Role] Construct RecurrentKernelSpec, MoeRoutingKernelSpec, MoeDispatchKernelSpec, CollectiveKernelSpec,
       HyperConnKernelSpec, and DiffusionKernelSpec from typed OpSpec declarations.
[Invariants] Route semantics through typed contracts, isolating upstream-blocked HC recipe sites for Step 4b.
[Timeouts & Locks] Pure synchronous builders with no I/O or locks.
[Side-Effect Policy] Constructs immutable leaf kernel specification records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import prod
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    RuntimeEnvSemantics,
    parse_dtype_code,
)
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingRealizationContract,
    SpeculativeStepContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    CausalConvParams,
    CollectiveKernelSpec,
    DiffusionBlockParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    DiffusionSparseAttnParams,
    EngramGateParams,
    GdnParams,
    HyperConnKernelSpec,
    KdaParams,
    MhcParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    RecoverSsmParams,
    RecurrentKernelSpec,
    TextGatedResidualParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, ParallelTopology
from mindie_agent.sim.ir.op_contracts import PeerTraffic
from mindie_agent.sim.ir.op_extended_contracts import Mc2MatrixDeclaration, Mc2RoutingDeclaration
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mc2.leaf import Mc2ProtocolDeclaration, native_peer_bytes
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec, operator_choice
from mindie_agent.sim.schema.workload import RequestView

from .geometry import _collective_reduction, _typed_attention_geometry_tuple
from .types import (
    _COLLECTIVES,
    _CONVOLUTIONS,
    _EMPTY_FUSED_EXPERT_GEOMETRY,
    _EMPTY_MOE_GEOMETRY,
    _axis,
    _collective,
    _is_ep_combine_op,
    _is_route_unpack_op,
    _kernels,
    _operands,
    _storage_format,
    _text,
    _transport,
    _Values,
    _ValuesById,
)

_MAX_EXPLICIT_UNIFORM_ROUTES: Final[int] = 256
_GDN_SHORT_CHUNK_SIZE: Final[int] = 32
_GDN_DEFAULT_CHUNK_SIZE: Final[int] = 64
_CONV_HISTORY_3D_RANK: Final[int] = 3
_HC_BRANCH_3D_RANK: Final[int] = 3
_DIFFUSION_4D_RANK: Final[int] = 4

_HYPER_FAMILY_VARIANTS: Final[Mapping[str, str]] = MappingProxyType({
    "attn_res_prefix": "attn_res_prefix",
    "engram_gate": "engram_gate",
    "text_gated_residual": "text_gated_residual",
    "mhc_pre_mix": "mhc_pre_mix",
    "mhc_post_mix": "mhc_post_mix",
    "mhc_sinkhorn": "mhc_sinkhorn",
})
_HC_ROLE_VARIANTS: Final[Mapping[str, str]] = MappingProxyType({
    "pre_fused": "mhc_fused_native",
    "pre_mix": "mhc_pre_mix",
    "gate_mix": "mhc_pre_mix",
    "post_mix": "mhc_post_mix",
    "post_fused": "mhc_post_mix",
    "post_collapse": "mhc_post_mix",
    "combine": "mhc_post_mix",
    "combine_norm": "mhc_post_mix",
    "final_collapse_mix": "mhc_post_mix",
    "sinkhorn": "mhc_sinkhorn",
    "text_gated_residual": "text_gated_residual",
})
_DIFFUSION_SPARSE: Final[frozenset[str]] = frozenset({
    "block_sparse", "eagle_bsa", "rainfusion_attention", "ada_bsa", "eagle_qbsa",
})
_DIFFUSION_FAMILIES: Final[frozenset[str]] = _DIFFUSION_SPARSE | {
    "diffusion", "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",
}


def _recurrent_spec(
    op: OpSpec, graph: LogicalModelGraph, runtime: Slot[Software],
    requests: tuple[RequestView, ...], family: str, rows: int, width: int, dtype: str,
    speculative: Slot[SpeculativeStepContract], binding: ResolvedAbiCapability,
) -> RecurrentKernelSpec:
    kernels = _kernels(op)
    if kernels.recurrent.present:
        return replace(kernels.recurrent.value, speculative=speculative)
    recurrent = op.execution.recurrent
    cache = graph.checkpoint_quant.cache_state_abi
    convolution = family in _CONVOLUTIONS
    operation = recurrent.operation.text_or(_text(op.execution.lowering.native_kind, family))
    prefill = op.phase in {"prefill", "draft_prefill"} or "prefill" in operation.lower()
    views = tuple(view for view in requests if not op.requests or view.request_id in op.requests)
    lengths = (
        kernels.lengths.value_or(()) or kernels.sequence_lengths.value_or(())
        or op.execution.attention.sequence_tokens or tuple(view.q_len for view in views) or (rows,)
    )
    cache_indices = tuple(Slot.of(index) if index >= 0 else EMPTY_SLOT for index in recurrent.state_slots)
    if not cache_indices and len(views) == len(lengths):
        cache_indices = tuple(view.state_slot for view in views)
    initial = (
        (recurrent.has_initial_state.value,) * len(lengths) if recurrent.has_initial_state.present
        else tuple(bool(view.context or view.state_version) for view in views) if len(views) == len(lengths)
        else ()
    )
    dtype_state_raw = cache.mamba_conv_state_dtype if convolution else cache.mamba_ssm_state_dtype
    dtype_state = (
        op.quant.state_dtype.value if op.quant.state_dtype.present
        else dtype_state_raw if isinstance(dtype_state_raw, DTypeCode)
        else parse_dtype_code(dtype) if convolution else DTypeCode.FP32
    )
    base = RecurrentKernelSpec(
        lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=dtype_state,
        speculative=speculative, cache_indices=cache_indices, has_initial_state=initial,
    )
    if convolution:
        kernel_width = recurrent.kernel_width.value_or(1)
        history = recurrent.history_shape.value_or(())
        return replace(
            base, variant="causal_conv_prefill" if prefill else "causal_conv_update",
            causal_conv=Slot.of(CausalConvParams(
                width, kernel_width, "varlen" if prefill else "incremental",
                has_bias=op.execution.pointwise.bias.value_or(False),
                activation=operator_choice(op.execution.pointwise.activation.value_or("none"), ("none", "silu", "swish")),
                state_history_slots=recurrent.state_history_slots.value_or(history[-2] if history else max(0, kernel_width - 1)),
                state_rows=recurrent.state_rows.value_or(history[0] if len(history) == _CONV_HISTORY_3D_RANK else 0),
                pad_slot_id=op.execution.attention.pad_slot_id.value_or(-1), seq_lengths=lengths,
            )),
        )
    heads = op.execution.attention.heads.value_or(1)
    keys = kernels.key_heads.value_or(heads)
    dk, dv = recurrent.dk.value_or(width), recurrent.dv.value_or(width)
    chunk = recurrent.chunk.value_or(_GDN_SHORT_CHUNK_SIZE if "chunk32" in operation else _GDN_DEFAULT_CHUNK_SIZE)
    kda = family == "kda" or recurrent.recurrent_attention_kind.text_or("") == "kda" or "kda" in binding.aclnn_symbol.lower()
    gdn = GdnParams(
        keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk,
        checkpoint_workspace_enabled=cache.gdn_prefill_checkpoint_enabled,
    )
    kda_params = KdaParams(heads, keys, dk, dv, chunk, wy_cube_verify=recurrent.wy_cube_speculative_verify.value_or(False))
    if family == "recover_ssm" or recurrent.recover_ssm.value_or(False):
        verify = op.phase == "verify" or "verify" in operation.lower()
        return replace(
            base, variant="recover_ssm_verify" if verify else "recover_ssm_commit",
            gdn=EMPTY_SLOT if kda else Slot.of(gdn), kda=Slot.of(kda_params) if kda else EMPTY_SLOT,
            recover_ssm=Slot.of(RecoverSsmParams(
                runtime.value.max_num_seqs if runtime.present else len(lengths), 0,
                round(recurrent.state_write_bytes.value_or(0.0) / max(sum(lengths), 1)),
                parse_dtype_code(dtype), DTypeCode.FP32,
                False, recurrent.async_recover_ssm_commit.value_or(False),
                "mrv2_aligned" if graph.speculative.mrv2_aligned_ssm_copy else "none",
            )),
        )
    if kda:
        variant = (
            "kda_prepare" if "prepare" in operation
            else "kda_state_gather_scatter" if "gather" in operation or "scatter" in operation
            else "kda_chunk_prefill" if prefill else "kda_recurrent_decode"
        )
        return replace(
            base,
            variant=operator_choice(variant, ("kda_prepare", "kda_state_gather_scatter", "kda_chunk_prefill", "kda_recurrent_decode")),
            kda=Slot.of(kda_params),
        )
    return replace(
        base,
        variant=("gdn_prefill_chunk32" if chunk == _GDN_SHORT_CHUNK_SIZE else "gdn_prefill_chunk64") if prefill else "gdn_decode",
        gdn=Slot.of(gdn),
    )


def _moe_routing_spec(
    op: OpSpec, family: str, routing: Slot[RoutingRealizationContract],
    dtype: str, output_dtype: str, rows: int, width: int,
) -> MoeRoutingKernelSpec:
    declared = _kernels(op).routing
    if declared.present:
        return replace(declared.value, routing=routing)
    moe = op.execution.moe
    geometry = moe.moe_init_routing.value_or(_EMPTY_MOE_GEOMETRY)
    symbol = _text(op.execution.lowering.native_kind).lower()
    variant = {
        "moe_group_list": "moe_group_list",
        "moe_unpermute_finalize": "moe_unpermute_finalize",
        "moe_gating_topk_hash": "moe_gating_topk_hash",
    }.get(family, "moe_gating_topk")
    if "initrouting" in symbol or family == "moe_init_routing" or moe.moe_init_routing.present:
        variant = "moe_init_routing_v3" if "v3" in symbol else "moe_init_routing_v2"
    elif "unpermute" in symbol or _is_route_unpack_op(op):
        variant = "moe_unpermute_finalize"
    elif "softmax" in symbol:
        variant = "moe_gating_softmax_qwen"
    norm = moe.score_function.text_or("softmax")
    if moe.noaux_tc.value_or(False):
        norm = "noaux_tc"
    elif norm == "hash":
        norm = "sqrtsoftplus"
    experts = moe.num_experts.value_or(routing.value.num_logical_experts if routing.present else 0)
    groups = op.sharding.group_count.value_or(moe.groups.value_or(1)) or 1
    if groups < 1 or (experts and (groups > experts or experts % groups)):
        groups = 1
    return MoeRoutingKernelSpec(
        variant=operator_choice(variant, (
            "moe_gating_topk", "moe_gating_topk_hash", "moe_gating_softmax_qwen",
            "moe_init_routing_v2", "moe_init_routing_v3", "moe_group_list", "moe_unpermute_finalize",
        )),
        routing=routing, tokens=geometry.logical_rows.value_or(op.execution.token_work.tokens.value_or(rows)),
        hidden_size=geometry.width.value_or(op.execution.pointwise.hidden_size.value_or(
            (experts or width) if family.startswith("moe_gating") else width
        )),
        num_experts=experts, top_k=geometry.top_k.value_or(moe.top_k.value_or(routing.value.top_k if routing.present else 1)),
        group_count=groups, group_topk=max(1, min(groups, moe.group_topk.value_or(1))),
        norm_type=operator_choice(norm, ("softmax", "sigmoid", "noaux_tc", "sqrtsoftplus")),
        has_correction_bias=moe.correction_bias_elements.value_or(0) > 0,
        dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        renormalize=moe.renorm.value_or(False),
        routed_scaling_factor=moe.routed_scaling_factor.value_or(1.0),
        selection_mode="hash" if moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"} else "score",
    )


def _uniform_moe_routing(
    op: OpSpec, dtype: str, rows: int, width: int, layer: Slot[LayerPlan],
    parallel: ParallelTopology, speculative: Slot[SpeculativeStepContract],
) -> Slot[RoutingRealizationContract]:
    traffic = op.sharding.peer_traffic
    peers = parallel.ep
    if (
        not layer.present or peers <= 1 or not traffic.present
        or traffic.value.model.value_or("directed") != "uniform_peers"
        or op.family != "alltoall"
    ):
        return EMPTY_SLOT
    source_bytes = traffic.value.source_bytes
    top_k = layer.value.top_k
    if (
        len(source_bytes) != peers or not top_k or not width
        or layer.value.num_experts < peers or layer.value.num_experts % peers
    ):
        return EMPTY_SLOT
    if len(set(source_bytes)) == 1:
        source_rows = (rows,) * peers
    else:
        remote_bytes_per_token = width * dtype_bytes(dtype) * top_k * (peers - 1) / peers
        source_rows = tuple(round(size / remote_bytes_per_token) * top_k for size in source_bytes)

    # Uniform exchange declares assignment volumes. Rotate destinations to
    # distribute integer remainders while retaining stable send/receive slots.
    receive_slots = [0] * peers
    routes: list[TokenRouteWitness] = []
    total = sum(source_rows)
    for source, assignments in enumerate(source_rows):
        base, remainder = divmod(assignments, peers)
        for offset in range(peers):
            receive_slots[(source + offset) % peers] += base + (offset < remainder)
    if total <= _MAX_EXPLICIT_UNIFORM_ROUTES:
        slots = [0] * peers
        for source, assignments in enumerate(source_rows):
            for slot in range(assignments):
                destination = (source + slot) % peers
                token, choice = divmod(slot, top_k)
                routes.append(TokenRouteWitness(source, token, choice, destination, slots[destination], len(routes)))
                slots[destination] += 1
    experts = layer.value.num_experts
    experts_per_rank = experts // peers

    def bank(count: int) -> tuple[int, ...]:
        per_expert, remainder = divmod(count, experts_per_rank)
        return tuple(per_expert + (expert < remainder) for expert in range(experts_per_rank))

    local_tokens = receive_slots[0]
    max_tokens = max(receive_slots)
    mean = total / peers
    return Slot.of(RoutingRealizationContract(
        contract_id=f"{op.stage}:{op.layer}:{op.phase}:uniform_peer_payload:0",
        routing_policy="skewed" if max_tokens - min(receive_slots) > 1 else "balanced",
        ep_world_size=peers, num_logical_experts=experts, num_physical_experts=experts, redundant_slots=0,
        top_k=top_k, global_routed_tokens=total, local_input_tokens=source_rows[0] // top_k,
        local_received_tokens=local_tokens, per_expert_token_counts=bank(local_tokens),
        active_experts_per_rank=min(local_tokens, experts_per_rank),
        mean_rank_received_tokens=mean, max_rank_received_tokens=max_tokens,
        straggler_skew_ratio=max_tokens / mean if mean else 1.0, straggler_rank_token_counts=bank(max_tokens),
        is_draft_layer=op.phase.startswith("draft"),
        verify_width=speculative.value.verify_width if speculative.present else 1, speculative=speculative,
        ordered_routes=tuple(routes), valid_tokens=total // top_k, uniform_source_assignments=source_rows,
    ))


def _peer_payload_matrix(traffic: PeerTraffic) -> tuple[tuple[float, ...], ...]:
    matrix = tuple(row.payload_bytes for row in traffic.rows)
    if traffic.model.value_or("directed") == "uniform_peers":
        size = len(traffic.source_bytes)
        if size > 1:
            matrix = tuple(
                tuple(0.0 if i == j else total / (size - 1) for j in range(size))
                for i, total in enumerate(traffic.source_bytes)
            )
    if traffic.direction == "transpose" and matrix:
        return tuple(tuple(row[column] for row in matrix) for column in range(len(matrix[0])))
    return matrix


def _moe_dispatch_spec(
    op: OpSpec, binding: ResolvedAbiCapability, family: str,
    routing: Slot[RoutingRealizationContract], dtype: str, output_dtype: str, rows: int, width: int,
    layer: Slot[LayerPlan],
) -> MoeDispatchKernelSpec:
    transport = _transport(op)
    if transport.moe_dispatch.present:
        return replace(transport.moe_dispatch.value, routing=routing, comm_quant_mode=binding.comm_quant_mode.value_or(0))
    moe = op.execution.moe
    geometry = moe.megamoe_geometry.value_or(_EMPTY_FUSED_EXPERT_GEOMETRY)
    native = _text(op.execution.lowering.native_kind).lower()
    kind = moe.moe_transport_kind.text_or("")
    phase = transport.mc2_phase.value_or(Mc2RoutingDeclaration())
    is_combine = _is_ep_combine_op(op) or "combine" in native or ".combine" in op.op_id
    stage: str = phase.kind.value_or("combine" if is_combine else "dispatch")
    variant = {
        "alltoall": "moe_alltoall", "alltoallv": "moe_alltoallv",
        "allgather": "moe_allgather_dispatch", "reduce_scatter": "moe_reducescatter_combine",
    }.get(family)
    if "ep_alltoall" in kind or "ep_alltoall" in native:
        variant = (
            "moe_ep_alltoall_normal" if "normal" in kind or transport.high_throughput.value_or(False)
            else "moe_ep_alltoall_low_latency"
        )
    if family == "megamoe":
        variant = "dispatch_ffn_combine" if binding.fused_mc2_mode == 1 else "megamoe_fused"
        stage = "fused_dispatch_ffn_combine"
    if variant is None:
        variant = "mc2_combine" if stage == "combine" else "mc2_dispatch"
    peer_bytes: tuple[tuple[float, ...], ...] = ()
    combine_peer_bytes: tuple[tuple[float, ...], ...] = ()
    fused = moe.megamoe_geometry
    if phase.kind.present and kind.startswith("arch35_fullmesh"):
        raw_dispatch_quant = phase.dispatch_quant.value_or("none")
        dispatch_quant = "per_token" if raw_dispatch_quant in {"per_token_int8", "per_token_fp8"} else raw_dispatch_quant
        peer_bytes = native_peer_bytes(Mc2ProtocolDeclaration(
            kind=phase.kind.value, width=phase.width.value_or(0), dtype=phase.dtype.text_or(dtype),
            source_assignments=phase.source_assignments.value_or(0.0),
            received_assignments=phase.received_assignments.value_or(0.0),
            experts=phase.experts.value_or(0), ep=phase.ep.value_or(0), source_tokens=phase.source_tokens,
            top_k=phase.top_k, global_bs=phase.global_bs.value_or(0),
            enable_group_send=phase.enable_group_send.value_or(False),
            payload_dtype=phase.payload_dtype, dispatch_quant=dispatch_quant,
            is_scaling_down=phase.is_scaling_down.value_or(False),
            shared_expert_ranks=phase.shared_expert_ranks.value_or(0),
            has_smooth_scale=phase.has_smooth_scale.value_or(False),
            uniform_payload_bytes=phase.uniform_payload_bytes,
            route_matrix=phase.route_matrix, route_matrix_bytes=phase.route_matrix_bytes,
            route_reverse=phase.route_reverse.value_or(False),
        ))
    elif phase.kind.present and phase.route_matrix_bytes:
        peer_bytes = phase.route_matrix_bytes
    elif fused.present and not moe.routing_realization.present:
        dispatch_traffic = fused.value.dispatch_traffic
        combine_traffic = fused.value.combine_traffic
        if dispatch_traffic.present:
            peer_bytes = _peer_payload_matrix(dispatch_traffic.value)
        if combine_traffic.present:
            combine_peer_bytes = _peer_payload_matrix(combine_traffic.value)
    config = transport.mc2_contract.value_or(Mc2MatrixDeclaration())
    compute = _text(op.quant.compute_dtype, op.quant.compute_format.text_or("")) if family == "megamoe" else ""
    compute = {"fp8_e4m3": "mxfp8", "fp4_e2m1": "mxfp4"}.get(compute, compute)
    scale_shape = op.quant.activation_scale_shape.value_or(())
    scale_format = op.quant.activation_scale_format
    return MoeDispatchKernelSpec(
        variant=operator_choice(variant, (
            "mc2_dispatch", "mc2_combine", "megamoe_fused", "dispatch_ffn_combine", "moe_alltoallv", "moe_alltoall",
            "moe_ep_alltoall_low_latency", "moe_ep_alltoall_normal", "moe_allgather_dispatch", "moe_reducescatter_combine",
        )),
        stage=operator_choice(stage, ("dispatch", "combine", "fused_dispatch_ffn_combine")),
        routing=routing, tokens=phase.source_tokens.value_or(geometry.base.logical_rows.value_or(
            op.execution.token_work.tokens.value_or(rows)
        )),
        hidden_size=phase.width.value_or(geometry.base.width.value_or(op.execution.pointwise.hidden_size.value_or(width))),
        intermediate_size=fused.value.intermediate if fused.present else layer.value.moe_intermediate_size if layer.present else 0,
        dtype=parse_dtype_code(dtype),
        dispatch_dtype=parse_dtype_code(
            _text(op.quant.dispatch_dtype) or phase.payload_dtype.text_or("")
            or (op.quant.input_format.text_or("") if family == "megamoe" and binding.fused_mc2_mode == 1 else compute)
            or (dtype if stage == "combine" else output_dtype)
        ),
        combine_dtype=parse_dtype_code(
            _text(op.quant.combine_dtype) or _text(op.quant.comm_dtype) or (output_dtype if stage == "combine" else dtype)
        ),
        comm_quant_mode=binding.comm_quant_mode.value_or(0),
        fused_mc2_mode=moe.fused_mc2_level.value_or(geometry.base.effective_enable_fused_mc2.value_or(binding.fused_mc2_mode)),
        mc2_comm_alg=operator_choice(binding.mc2_comm_alg, ("default", "fullmesh_v2", "hierarchy")),
        internal_chunks=config.internal_chunks.value_or(1),
        independent_buffers=config.independent_buffers.value_or(False),
        enable_group_send=phase.enable_group_send.value_or(False),
        activation_scale_bytes=round(op.quant.activation_scale_bytes.value_or(0.0)),
        activation_scale_bytes_per_row=Slot.of(round(prod(scale_shape[1:]) * dtype_bytes(scale_format.value)))
        if scale_shape and scale_format.present else EMPTY_SLOT,
        weight_scale_bytes=round(op.quant.weight_scale_bytes.value_or(0.0)),
        has_shared_expert_overlap=moe.multistream_overlap_shared_expert.value_or(False),
        is_sp_enabled=op.sharding.sp.value_or(False), is_draft_model=op.phase.startswith("draft"),
        top_k=phase.top_k.value_or(geometry.base.top_k.value_or(moe.top_k.value_or(layer.value.top_k if layer.present else 1))),
        native_peer_bytes=peer_bytes,
        native_combine_peer_bytes=combine_peer_bytes,
        dispatch_link_bytes=fused.value.dispatch_link_bytes if fused.present else 0.0,
        combine_link_bytes=fused.value.combine_link_bytes if fused.present else 0.0,
    )


def _collective_spec(
    op: OpSpec, family: str, axis: str, dtype: str,
    group: Slot[HcclCommGroup], runtime_env: Slot[RuntimeEnvSemantics], *,
    inputs: _Values = (), outputs: _Values = (),
    values: _ValuesById = MappingProxyType({}),
) -> CollectiveKernelSpec:
    declaration = _collective(op)
    sharding = op.sharding
    protocol = declaration.protocol
    collective = (
        sharding.collective.value if sharding.collective.present
        else declaration.collective_op.value if declaration.collective_op.present
        else protocol.value.collective if protocol.present
        else family if family in _COLLECTIVES else "direct_peer"
    )
    algorithm: str = protocol.value.algorithm if protocol.present else "auto"
    if runtime_env.present:
        algorithm = next(
            (name for key, name in reversed(runtime_env.value.hccl_algo_overrides) if key == collective),
            algorithm,
        )
    algorithm = {"direct_mesh": "direct", "full_mesh": "fullmesh", "recursive_halving_doubling": "hd"}.get(algorithm, algorithm)
    base = protocol.value if protocol.present else CollectiveKernelSpec()
    matrix = base.payload_matrix_bytes
    traffic = sharding.peer_traffic
    if not matrix and collective == "alltoallv" and traffic.present:
        matrix = _peer_payload_matrix(traffic.value)
    payload = base.payload_bytes if protocol.present else op.link_bytes
    if group.present and len(outputs) == 1 and not protocol.present:
        if collective in {"allreduce", "broadcast"}:
            payload = outputs[0]["bytes"]
        elif collective == "reduce_scatter":
            payload = outputs[0]["bytes"] * len(group.value.ranks)
    if not protocol.present:
        if collective == "alltoall":
            count = len(group.value.ranks) if group.present else 1
            full_buffer = (outputs or inputs)[0]["bytes"] if outputs or inputs else payload
            if count > 1:
                # Peer traffic includes packed sidebands that the logical tensors can omit.
                full_buffer = max(
                    full_buffer, inputs[0]["bytes"] if inputs else 0,
                    round(payload * count / (count - 1)),
                )
            payload = op.execution.memory.api_bytes_per_rank.value_or(full_buffer)
        elif collective in {"allgather", "reduce_scatter"}:
            payload = op.execution.memory.api_bytes_per_rank.value_or(payload)
    alias = base.in_place_alias_witness
    if len(inputs) == len(outputs) == 1:
        source, target = inputs[0], outputs[0]
        producer = source["producer"]
        candidates = values.get(producer, ())
        named_alias = target.get("alias_of", "")
        matches = tuple(
            value for value in candidates
            if named_alias == value["value_id"] or (len(candidates) == 1 and named_alias == producer)
        )
        source_layout = source.get("layout")
        alias = alias or bool(
            len(matches) == 1 and matches[0]["output"] == source["output"]
            and source["dtype"] == target["dtype"] and source["storage_bytes"] == target["storage_bytes"]
            and source_layout is not None and source_layout == target.get("layout")
        )
    reduction = _collective_reduction(op, collective)
    if base.ready_time_skew_ns and (not group.present or len(group.value.ranks) < 2):
        raise ModelingError("collective_ready_skew_requires_multiple_group_ranks")
    return replace(
        base,
        collective=operator_choice(collective, (
            "allreduce", "allgather", "reduce_scatter", "alltoall",
            "alltoallv", "broadcast", "send", "recv", "direct_peer",
        )),
        comm_axis=operator_choice(
            axis or _axis(op) or (base.comm_axis if protocol.present else "pp" if family == "pp_p2p" else "tp"),
            ("tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp",
             "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd"),
        ),
        algorithm=operator_choice(algorithm, ("auto", "ring", "hd", "fullmesh", "hierarchy", "nbtree", "direct")),
        payload_bytes=round(payload),
        dtype=parse_dtype_code(_text(op.quant.comm_dtype, base.dtype if protocol.present else dtype)),
        remote_signal_enabled=base.remote_signal_enabled or family == "hccl_signal",
        payload_matrix_bytes=matrix,
        send_counts=declaration.send_split_sizes.value_or(base.send_counts),
        recv_counts=declaration.recv_split_sizes.value_or(base.recv_counts),
        in_place_alias_witness=alias, reduction_op_kind=reduction,
        ready_time_skew_ns=base.ready_time_skew_ns,
    )


def _hyper_conn_spec(op: OpSpec, family: str, dtype: str, rows: int, width: int) -> HyperConnKernelSpec:
    kernels = _kernels(op)
    if kernels.hyper_connection.present:
        return kernels.hyper_connection.value
    pointwise = op.execution.pointwise
    hc_role = pointwise.hc_role.text_or("")
    if hc_role in _HC_ROLE_VARIANTS:
        variant = _HC_ROLE_VARIANTS[hc_role]
    elif family in _HYPER_FAMILY_VARIANTS:
        variant = _HYPER_FAMILY_VARIANTS[family]
    else:
        variant = "mhc_fused_native"
    tokens = op.execution.token_work.tokens.value_or(op.local_shape[0] if op.local_shape else rows)
    width = pointwise.hidden_size.value_or(width)
    branches = pointwise.hc_mult.value_or(op.local_shape[-2] if len(op.local_shape) == _HC_BRANCH_3D_RANK else 1)
    base = HyperConnKernelSpec(
        variant=operator_choice(variant, (
            "mhc_pre_mix", "mhc_post_mix", "mhc_sinkhorn", "mhc_fused_native",
            "text_gated_residual", "attn_res_prefix", "engram_gate",
        )),
        tokens=tokens, hidden_size=width, dtype=parse_dtype_code(dtype),
    )
    if variant == "attn_res_prefix":
        return replace(base, attn_res=Slot.of(AttnResParams(0, 0, tokens)))
    if variant == "engram_gate":
        active = sum(kernels.active_mask.value) if kernels.active_mask.present else tokens
        return replace(base, engram_gate=Slot.of(EngramGateParams(active, width, branches)))
    if variant == "text_gated_residual":
        return replace(base, text_gated=Slot.of(TextGatedResidualParams(branches, width * branches, 0)))
    collapse_mode: Literal["none", "post_collapse", "final_mix", "final_sigmoid"]
    match hc_role:
        case "post_collapse":
            collapse_mode = "post_collapse"
        case "final_collapse_mix":
            collapse_mode = "final_mix"
        case "final_collapse_sigmoid":
            collapse_mode = "final_sigmoid"
        case _:
            collapse_mode = "none"
    return replace(base, mhc=Slot.of(MhcParams(
        branches, has_collapse=hc_role == "post_collapse", collapse_mode=collapse_mode,
    )))


def _diffusion_spec(
    op: OpSpec, family: str, dtype: str, output_dtype: str, rows: int, width: int,
    features: Slot[DiffusionFeatureConfig],
) -> DiffusionKernelSpec:
    kernels = _kernels(op)
    if kernels.diffusion.present:
        return replace(kernels.diffusion.value, features=features)
    variant = op.execution.lowering.semantic_family.text_or(family) if family == "diffusion" else family
    feature = features.value if features.present else None
    block_q, block_k = kernels.block_shape.value_or((0, 0))
    sparse_step = op.phase == "denoise_step" and kernels.sparse_keep_blocks.present and bool(block_q)
    if sparse_step:
        method = feature.sparse_attention_op if feature else "block_sparse"
        variant = "rainfusion_attention" if method == "rainfusion" else method
    if variant not in _DIFFUSION_FAMILIES or variant == "diffusion":
        variant = "eagle_bsa"
    base = DiffusionKernelSpec(
        variant=operator_choice(variant, (
            "block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa",
            "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",
        )),
        dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype), features=features,
        cfg_branches=feature.cfg_branches if feature else 1,
        ulysses_degree=feature.ulysses_degree if feature else 1,
        ring_degree=feature.ring_degree if feature else 1,
    )
    if variant in _DIFFUSION_SPARSE:
        layout = _storage_format(_operands(op).semantic_layout.value_or("BNSD"))
        shape = kernels.q_shape.value_or(op.local_shape)
        if sparse_step:
            if len(op.local_shape) == _DIFFUSION_4D_RANK:
                seq, kv_seq, heads, width = op.local_shape
            else:
                seq, kv_seq, heads, width, _ = _typed_attention_geometry_tuple(op)
                if op.execution.attention.sequences:
                    seq, kv_seq = op.execution.attention.sequences[0].query, op.execution.attention.sequences[0].context
            batch = op.execution.attention.attention_batch.value_or(1)
        elif len(shape) == _DIFFUSION_4D_RANK:
            batch, heads, seq, width = shape if layout == "BNSD" else (shape[0], shape[2], shape[1], shape[3])
            kv_shape = kernels.kv_shape.value_or(())
            kv_seq = kv_shape[2 if layout == "BNSD" else 1] if len(kv_shape) == _DIFFUSION_4D_RANK else (kv_shape[0] if kv_shape else seq)
        else:
            seq, heads = (*shape, 1, 1)[:2]
            batch, kv_seq = 1, seq
        keep = kernels.sparse_keep_blocks.value_or(0)
        return replace(base, sparse_attn=Slot.of(DiffusionSparseAttnParams(
            batch, heads, width, seq, kv_seq, block_q, block_k,
            1 - keep * block_k / kv_seq if sparse_step and kv_seq else 0.0,
            (seq // block_q) * keep if sparse_step else 0,
            (seq // block_q) * (kv_seq // block_k) if sparse_step and block_k else 0,
            layout, parse_dtype_code(_text(op.quant.query_dtype, dtype)),
            parse_dtype_code(_text(op.quant.kv_cache_dtype, dtype)),
            any("lse" in name for name in op.returns), False,
        )))
    if variant == "norm_rope_concat":
        shape = kernels.q_shape.value_or(op.local_shape)
        batch, seq, heads, dim = shape if len(shape) == _DIFFUSION_4D_RANK else (1, rows, 1, width)
        encoder = kernels.encoder_q_shape.value_or(())
        return replace(base, norm_rope=Slot.of(DiffusionNormRopeParams(
            batch, heads, dim, seq, encoder[1] if len(encoder) > 1 else 0,
        )))
    return replace(base, block=Slot.of(DiffusionBlockParams(
        op.execution.token_work.tokens.value_or(rows), op.execution.pointwise.hidden_size.value_or(width), 0,
        activation=operator_choice(op.execution.pointwise.activation.value_or("gelu"), ("none", "gelu", "silu", "swiglu")),
        quant_block_size=op.quant.group_size.value_or(0),
        packed_weight_bytes=op.quant.packed_weight_bytes.value_or(0),
    )))
