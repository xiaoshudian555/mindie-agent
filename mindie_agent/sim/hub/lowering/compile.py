# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Top-level rank compilation and PhysicalKernelPlan assembly for hub lowering.

[Role] Compile rewritten RankOps into ABI-verified PhysicalKernelOp sequences and seal PhysicalKernelPlan.
[Invariants] Verifies executable ABIs and work conservation prior to sealing the execution envelope.
[Timeouts & Locks] Synchronous in-memory compilation pipeline with no locks.
[Side-Effect Policy] Returns immutable PhysicalKernelPlan records without mutating inputs.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import replace
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE_BF16
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.draft_spec import optional_draft_spec
from mindie_agent.sim.catalog.obligation_deriver import (
    bind_implicit_weight_scale_declaration,
    derive_subgraph_demand_ledger,
)
from mindie_agent.sim.catalog.subgraph_obligations import (
    project_frozen_subgraph_demand,
    source_output_address_runs,
)
from mindie_agent.sim.hub.abi_resolver import _binding_for, grouped_swiglu_abi, resolve_abi_registry
from mindie_agent.sim.hub.graph_rewrite import (
    affine_leaf_spec,
    affine_transfer_demands,
    bind_affine_transfer,
    bind_mc2_call,
    contraction_features,
    has_affine_ports,
    materialize_affine_op,
    native_hc_iterations,
    rewrite_hyper_connections,
    seal_affine_inputs,
    text_gated_admitted,
    validate_affine_contraction,
)
from mindie_agent.sim.hub.graph_rewrite import bound_operand as _bound_operand
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    HcclOpExpansionMode,
    ResolvedHardwareEnv,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.conservation import PortName, VerifiedLogicalProgram
from mindie_agent.sim.ir.domain_types import KernelId
from mindie_agent.sim.ir.feature_plan import AbiPinBinding, ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot, StackBindingPolicy, canonical_sha256
from mindie_agent.sim.ir.leaf_specs import LeafKernelSpec
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    TensorSpec,
    logical_boundary_sha256,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    FloatingTransposePrecision,
    OutputAddressRunBinding,
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SemanticRegion,
    StructuralAliasWitness,
)
from mindie_agent.sim.ir.subgraph_conservation import SubgraphDemandEntry, SubgraphDemandLedger
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.execution.capture_barriers import capture_eligibility
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.feedforward import bind_moe_transport
from mindie_agent.sim.prediction.frontend import gdn_call_builders
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_SITU_IMPLEMENTATION
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import _layer_rotary_dim
from mindie_agent.sim.prediction.operators.rotary.common import (
    ROTARY_MUL_ABI,
    combined_rotary_shape,
)
from mindie_agent.sim.prediction.operators.triton import ALL_TRITON_IMPLEMENTATION_IDS
from mindie_agent.sim.prediction.rewrite import RewrittenStep
from mindie_agent.sim.prediction.spine import _extract_prepared_semantic_regions
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.workload import RequestView

from .abi_ports_native import (
    _VECTOR_NATIVE_PORTS,
    _bind_dispatch_ffn_bf16,
    _bind_vector_native_abi,
    _megamoe_query,
)
from .abi_query import _abi_query
from .affine import _communication_group, _rank_inputs, _RankInputs, _structural_aliases
from .companions import (
    _CompiledRank,
    _kernel_companions,
    _rebase_stream,
    _receipt_owned_buffers,
    _reuse_rank,
    _symmetric_receive_buffers,
    _uses_1d_text_rope,
)
from .contractions import (
    _bind_floating_mla_transpose_bmm,
    _bind_grouped_swiglu,
    _bind_situ_mx,
    _freeze_sources,
)
from .geometry import _matrix_transposes, _sparse_mla_prefill
from .kernel_spec import _bind_triton_profile, _kernel_spec
from .logical import (
    _logical_attributes,
    bridge_logical_program_rank_ops,
    logical_nodes,
)
from .physical_inputs import _local_producer, _persistent_port_role, _physical_inputs
from .scale_ports import (
    _bind_matrix_scale_ports,
    _fused_expert_scale_ports,
    _occurrence_quant,
    _prolog_scale_ports,
)
from .seal import seal_execution
from .semantics import _algebraic_semantics, _semantic_kind
from .semantics_vector import _affine_vector_semantics, _bound_vector
from .specs_matrix_attn import _cache_transfer, _host_cache_transfer
from .types import (
    _GROUPED_SITU_MX,
    _MATRIX_AUXILIARY_ROLES,
    _MATRIX_SHAPE_RANK,
    _OFFLOAD_DIRECTIONS,
    _PAIRED_MLA_BUFFER_PREFIX,
    _RECURRENT_ABIS_FAMILIES,
    _SITU_MX,
    PlanAbiResolver,
    _collective,
    _is_draft_context_rope,
    _is_hc_native_op,
    _is_matrix,
    _is_paired_mla_pool_anchor,
    _is_route_unpack_op,
    _is_short_convolution,
    _is_vision_attention,
    _is_vision_op,
    _kernels,
    _text,
)
from .values import _abi_ports, _ideal_input_ports, _inputs, _layouts, _ports

_RECURRENT_4D_RANK: Final[int] = 4


def _compile_rank(
    entry: RankOps, logical: tuple[LogicalOpNode, ...], hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver,
    graph: LogicalModelGraph, topology: Topology, feature_plan: Slot[ResolvedFeaturePlan],
    case: Case, requests: tuple[RequestView, ...], *,
    prepared: _RankInputs, prepared_replica: int,
    reused: Mapping[str, PhysicalKernelOp] = MappingProxyType({}),
    native_logical: bool = False,
) -> Iterator[PhysicalKernelOp]:
    """[Cohesive-Pipeline] Resolve ABIs and assemble the executable rank plan."""
    quant = graph.checkpoint_quant
    ideal = policy.stack_id == StackReleasePin.IDEAL_TARGET.value
    nodes = {node.op_id: node for node in logical}
    ops = prepared.affine.ops
    by_id = {op.op_id: op for op in ops}
    draft = None
    if any(op.phase.startswith("draft") for op in ops):
        method = next(
            (op.execution.speculation.draft_mode.value for op in ops
             if op.phase.startswith("draft") and op.execution.speculation.draft_mode.present),
            graph.speculative.method,
        )
        draft = optional_draft_spec(case.model, "mtp" if method == "none" else method)
    layer_bindings = {binding.layer_idx: binding for binding in quant.layer_bindings}
    values, edges = prepared.values, prepared.edges
    stream_ids, executable_edges, replay_scope = prepared.stream_ids, prepared.executable_edges, prepared.replay_scope
    for op in ops:
        if op.op_id not in executable_edges:
            continue
        if (kernel := reused.get(op.op_id)) is not None:
            yield kernel
            continue
        glue = prepared.affine_glue.get(op.op_id)
        if glue is not None:
            op = materialize_affine_op(op, glue, values[op.op_id])
        transfer = prepared.affine.transfers.get(op.op_id)
        layers = draft.layer_plans if draft is not None and op.phase.startswith("draft") else case.model.layer_plans
        layer = layers[op.layer] if not _is_vision_op(op) and 0 <= op.layer < len(layers) else None
        attention = op.execution.attention
        recurrent = op.execution.recurrent
        if layer is not None and layer.attention in {"kda", "gdn"} and op.family in _RECURRENT_ABIS_FAMILIES:
            source = by_id.get(op.deps[0], op) if op.family == "triangular_solve" and op.deps else op
            recurrent = replace(recurrent, recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(layer.attention)))
            if len(source.local_shape) == _RECURRENT_4D_RANK:
                _, heads, dk, dv = source.local_shape
                recurrent = replace(recurrent, dk=Slot.of(dk), dv=Slot.of(dv))
                attention = replace(attention, heads=Slot.of(heads))
        if draft is not None and _is_draft_context_rope(op) and not attention.rotary_dim.present:
            dim = (
                draft.qk_rope_head_dim if draft.attention_kind == "mla" and draft.qk_rope_head_dim
                else _layer_rotary_dim(draft, op.layer, draft.head_dim)
            )
            attention = replace(attention, rotary_dim=Slot.of(dim))
        if (
            ((op.family == "rotary" and not _is_draft_context_rope(op))
             or (op.family == "elementwise" and attention.rotary_dim.present
                 and not op.execution.lowering.native_kind.present))
            and len(op.local_shape) == 1 and 0 <= op.layer < len(case.model.layer_plans)
        ):
            dim = attention.rotary_dim.value_or(case.model.layer_plans[op.layer].qk_rope_head_dim)
            attention = replace(attention, rotary_dim=Slot.of(dim))
            if (
                op.phase == "prefill" and layer is not None and layer.attention == "mla"
                and op.family == "elementwise" and dim and op.capture.present
                and (tokens := op.capture.value.graph_physical_query_rows.value_or(0))
                and len(op.deps) == 2 and all(by_id[dep].local_shape[:1] == (tokens,) for dep in op.deps)
            ):
                shape = combined_rotary_shape(op.local_shape[0], tokens, dim)
                if shape is not None:
                    attention = replace(attention, prefill_rotary_shape=Slot.of(shape))
        if _is_short_convolution(op) and layer is not None and not recurrent.kernel_width.present:
            recurrent = replace(recurrent, kernel_width=Slot.of(layer.conv_kernel))
        if attention is not op.execution.attention or recurrent is not op.execution.recurrent:
            op = op.with_execution(replace(op.execution, attention=attention, recurrent=recurrent))
        data, controls = executable_edges[op.op_id]
        sources = op.contraction_source_ids
        node = next((nodes[source] for source in sources if source in nodes), None)
        if node is None:
            node = next(logical_nodes((op,), policy.phase, quant.cache_state_abi))
        if native_logical and op.op_id in nodes and glue is None:
            if data != node.data_deps or controls != node.control_deps:
                node = replace(node, data_deps=data, control_deps=controls)
        else:
            node = replace(
                node, op_id=op.op_id, data_deps=data, control_deps=controls,
                semantic_kind=_semantic_kind(op),
                logical_attrs=replace(
                    _logical_attributes(op, quant.cache_state_abi),
                    iteration_attention_join_rows=node.logical_attrs.iteration_attention_join_rows,
                ),
            )
        inputs, outputs = prepared.affine.inputs.get(op.op_id), values[op.op_id]
        if inputs is None:
            inputs = _inputs(op, edges[op.op_id][0], values, by_id)
        rank = topology.ranks(entry.replica, op.stage)[0]
        draft_op = draft if draft is not None and op.phase.startswith("draft") else None
        vocab_size = (draft_op.vocab_size if draft_op is not None else 0) or case.model.vocab_size
        hidden_size = draft_op.hidden_size if draft_op is not None else case.model.hidden_size
        if draft_op is not None and op.family == "embedding" and op.sharding.replicated.value_or(False):
            hidden_size = draft_op.markov_rank
        inputs = _physical_inputs(
            op, inputs, graph, rank, vocab_size, hidden_size, requests, by_id, prepared,
            embedding_tp=op.sharding.local_tp_width.value_or(graph.parallel.tp), ideal=ideal,
        )
        if transfer is not None and len(inputs) == 1:
            pool_source = by_id.get(inputs[0]["producer"])
            if pool_source is not None and _is_paired_mla_pool_anchor(pool_source):
                inputs = ({**inputs[0], "producer": f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}{transfer.source.alloc_id}"},)
        inputs = tuple(
            {**value, "dtype": canonical_format(value["dtype"])}
            if value["producer"].startswith(f"r{rank}:")
            and _persistent_port_role(str(value.get("consumer_field") or value["output"]), value["producer"], rank) == "kv_cache"
            else value for value in inputs
        )
        input_ports, output_ports = tuple(_ports(inputs, inputs=True)), tuple(_ports(outputs))
        comm_group = _communication_group(topology, entry.replica, op, hw, owner_rank=rank)
        matrix = _is_matrix(node.semantic_kind, op)
        launch_rows = op.local_shape[0] if _is_route_unpack_op(op) else 0
        input_launch_rows = launch_rows or (
            output_ports[0].logical_shape[0]
            if node.semantic_kind == "mul" and len(output_ports) == 1 and len(output_ports[0].logical_shape) == 2
            else 0
        )
        abi_inputs = tuple(_abi_ports(inputs, input_ports, matrix_inputs=matrix, launch_rows=input_launch_rows))
        if matrix and op.capture.present and len(op.local_shape) == _MATRIX_SHAPE_RANK and op.family not in {"grouped_gemm", "grouped_moe"}:
            rows, _, width = op.local_shape
            transposed, _ = _matrix_transposes(op)
            activation_shape = (width, rows) if transposed else (rows, width)
            if any(port.role not in _MATRIX_AUXILIARY_ROLES | {"weight"} and port.shape == activation_shape for port in abi_inputs):
                launch_rows = rows
        launch_cols = (
            op.local_shape[1]
            if matrix and len(op.local_shape) == _MATRIX_SHAPE_RANK and op.family not in {"grouped_gemm", "grouped_moe"}
            else 0
        )
        abi_outputs = tuple(_abi_ports(outputs, output_ports, launch_rows=launch_rows, launch_cols=launch_cols))
        query = query_slot.value if (query_slot := _abi_query(
            node, hw, snapshot, graph, comm_group,
            abi_inputs, abi_outputs, op, by_id, ideal=ideal,
        )).present else None
        layout = quant.cache_state_abi.kv_layout if op.family == "attention" else op.layout
        abi_node = node
        sparse_mla_prefill = _sparse_mla_prefill(op)
        recurrent_call = _kernels(op).recurrent
        if query is not None and (
            sparse_mla_prefill or query.abi_id in {cann_symbols.MoeTokenUnpermute, "_swiglustep_kernel"}
            or (not ideal and _is_hc_native_op(op))
            or (recurrent_call.present and recurrent_call.value.variant == "recover_ssm_verify" and recurrent_call.value.gdn.present)
        ):
            abi_node = replace(node, semantic_kind=query.abi_id)
            if query.abi_id == "_swiglustep_kernel":
                query = replace(query, activation_kind="none")
        if swiglu_boundary(op).text_or() == "grouped_epilogue" and op.precision_abi.present:
            layout = op.precision_abi.value.weight_layout
            abi_node = replace(
                node, semantic_kind=query.abi_id if query is not None else node.semantic_kind,
                logical_attrs=replace(node.logical_attrs, program_kind=EMPTY_SLOT),
            )
        quant_binding = _occurrence_quant(op, layer_bindings, case, draft=draft_op, layer=layer)
        if node.semantic_kind == "mc2_protocol":
            native_query, side_inputs, side_outputs = bind_mc2_call(query, op, by_id, case.model, case.runtime.parallel)
            if native_query is not None and native_query is not query:
                query = native_query
                inputs, outputs = (*inputs, *side_inputs), (*outputs, *side_outputs)
                input_ports, output_ports = (
                    (*input_ports, *_ports(side_inputs, inputs=True)), (*output_ports, *_ports(side_outputs)),
                )
                abi_node = replace(abi_node, logical_attrs=replace(
                    abi_node.logical_attrs, comm_quant_mode=Slot.of(max(0, query.dispatch_quant_mode)),
                ))
        native_call = op.execution.lowering.native_call
        native_vector = op.execution.lowering.native_implementation
        local_policy = policy
        algebra = op.semantics.value if op.semantics.present else None
        vector_declaration = algebra if isinstance(algebra, VectorSemantics) else None
        if (
            not ideal and vector_declaration is not None and native_vector.present
            and _binding_for(policy.caller_pins, abi_node).value_or("") == ""
        ):
            pin = query.abi_id if query is not None else native_vector.value.abi_id.value_or("")
            if pin:
                local_policy = replace(policy, caller_pins=(*policy.caller_pins, AbiPinBinding(op.op_id, KernelId(pin))))
        if transfer is not None:
            abi = bind_affine_transfer(transfer, snapshot, hw.soc_arch, ideal=ideal)
        elif (
            not ideal and vector_declaration is not None and query is not None
            and (query.abi_id in {_SITU_MX, GROUPED_SITU_IMPLEMENTATION, cann_symbols.RmsNormDynamicMxQuant}
                 or (native_vector.present and query.abi_id in _VECTOR_NATIVE_PORTS))
        ):
            abi = _bind_vector_native_abi(query, snapshot, hw)
        elif (
            not ideal and native_call.present and native_call.value.abi_id.value_or("") == DISPATCH_FFN_COMBINE_BF16
            and _binding_for(policy.caller_pins, abi_node).value_or(DISPATCH_FFN_COMBINE_BF16) == DISPATCH_FFN_COMBINE_BF16
        ):
            abi = _bind_dispatch_ffn_bf16(op, query, quant_binding)
        else:
            if query is not None and (geometry := op.execution.moe.megamoe_geometry).present and layer is not None:
                query = _megamoe_query(query, geometry.value.base, quant_binding, layer)
            if ideal:
                abi_inputs = _ideal_input_ports(inputs, input_ports)
                abi_node = replace(
                    abi_node,
                    logical_inputs=tuple(
                        TensorSpec(p.role, p.shape, parse_dtype_code(p.dtype), port.payload_bytes)
                        for p, port in zip(abi_inputs, input_ports, strict=True)
                    ),
                    logical_outputs=tuple(
                        TensorSpec(p.role, p.shape, parse_dtype_code(p.dtype), port.payload_bytes)
                        for p, port in zip(abi_outputs, output_ports, strict=True)
                    ),
                )
                if query is not None:
                    query = replace(query, operands=abi_inputs, outputs=abi_outputs)
            evidence_query = (
                gdn_call_builders.gdn_state_abi_evidence(query, recurrent_call)
                if query is not None and not ideal else query
            )
            abi = resolver.resolve_abi(
                logical_op=abi_node, hw=hw, cann_abi_snapshot=snapshot,
                stack_policy=local_policy, quant_binding=quant_binding,
                requested_layout=layout, abi_query=Slot.of(evidence_query) if evidence_query is not None else Slot(),
                feature_plan=feature_plan,
            )
            if evidence_query is not query:
                abi = replace(abi, abi_verification_basis="range_inferred_shipping")
        caller_kernels = op.execution.lowering.native_kinds
        if not ideal and vector_declaration is not None and vector_declaration.situ.present and native_vector.present:
            abi = replace(abi, device_kernel_expansion=native_vector.value.native_kinds)
            if abi.aclnn_symbol == _GROUPED_SITU_MX:
                abi = replace(abi, implementation_id=GROUPED_SITU_IMPLEMENTATION)
        if (
            caller_kernels and _text(op.execution.lowering.aclnn_symbol) == abi.aclnn_symbol
            and abi.device_kernel_expansion == (abi.aclnn_symbol,)
            and abi.aclnn_symbol in {cann_symbols.Sigmoid, cann_symbols.Mul}
        ):
            abi = replace(abi, device_kernel_expansion=tuple(name.value for name in caller_kernels))
        if op.family == "embedding" and abi.device_kernel_expansion == ("GatherV2",):
            axis = _bound_operand("axis", "int64", (1,))
            inputs = (*inputs, axis)
            input_ports = (*input_ports, *_ports((axis,), inputs=True))
        if op.execution.pointwise.vocab_mask.value_or(False) and abi.device_kernel_expansion == ("MaskedFill",):
            fill_value = _bound_operand("fill_value", op.dtype, ())
            inputs = (*inputs, fill_value)
            input_ports = (*input_ports, *_ports((fill_value,), inputs=True))
        validate_affine_contraction(
            op, abi,
            (*(prepared.absorbed_conversions.get(op.op_id) or ()), *(prepared.affine.absorbed.get(op.op_id) or ())),
            inputs,
        )
        if sparse_mla_prefill and abi.implementation_id != PCP_SPARSE_PREFILL:
            abi = replace(abi, implementation_id=PCP_SPARSE_PREFILL)
        if comm_group.present:
            expansion: str = _collective(op).hccl_expansion_mode.value_or("HOST") if _collective(op).hccl_expansion_mode.present else ""
            expansion = "AI_CPU" if expansion == "AICPU" else expansion
            if expansion in {"AIV", "AI_CPU", "CCU_SCHED"}:
                mode: HcclOpExpansionMode = operator_choice(expansion, ("AIV", "AI_CPU", "CCU_SCHED"))
                abi = replace(abi, hccl_expansion_mode=Slot.of(mode))
            elif hw.runtime_env.present:
                abi = replace(abi, hccl_expansion_mode=Slot.of(hw.runtime_env.value.hccl_op_expansion_mode))
            comm_group = Slot.of(replace(
                comm_group.value,
                comm_quant_mode=abi.comm_quant_mode.value if abi.comm_quant_mode.present else "default",
            ))
        capture: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "eager"
        replay = op.capture_replay
        if op.family != "barrier" and (glue is not None or not is_zero_kernel_view(op)) and replay.graph_captured.value_or(replay_scope == "full"):
            capture = "aclgraph_full" if replay_scope == "full" else "aclgraph_piecewise"
        if replay.segment.present:
            capture = replay.mode.value_or(capture)
        rotary_coefficient_dtype = "fp32"
        if abi.implementation_id == ROTARY_MUL_ABI and query is not None:
            coefficients = next((port for port in query.operands if port.role == "r1"), None)
            if coefficients is not None:
                rotary_coefficient_dtype = coefficients.dtype
                if len(op.local_shape) == 1 and len(query.operands[0].shape) == 2 and not op.execution.attention.prefill_rotary_shape.present:
                    tokens, width = query.operands[0].shape
                    op = op.with_execution(replace(
                        op.execution,
                        attention=replace(op.execution.attention, prefill_rotary_shape=Slot.of((tokens, 1, width))),
                    ))
        vector = (
            Slot.of(_affine_vector_semantics(transfer, input_ports, output_ports)) if transfer is not None
            else _bound_vector(op, abi, input_ports, output_ports, outputs, case.model.norm_eps)
        )
        spec: LeafKernelSpec = (
            replace(affine_leaf_spec(transfer), vector_terms=vector) if transfer is not None
            else _kernel_spec(
                op, graph, abi, outputs, Slot.of(case), requests,
                feature_plan=feature_plan, comm_group=comm_group,
                runtime_env=hw.runtime_env, layer=Slot.of(layer) if layer is not None else EMPTY_SLOT, inputs=inputs,
                rotary_coefficient_dtype=rotary_coefficient_dtype, values=values, vector=vector, by_id=by_id,
            )
        )
        if spec.kind == "vector_norm" and spec.variant == "ssa" and spec.vector_terms.present and transfer is None:
            abi = replace(abi, implementation_id="ssa_vector")
        input_ports = _bind_matrix_scale_ports(op, spec, input_ports, inputs)
        native_scales = (*_fused_expert_scale_ports(op, spec, quant_binding, layer), *_prolog_scale_ports(op, spec, query))
        if (
            not comm_group.present and spec.kind == "attention" and spec.variant == "mla_decode"
            and spec.cp.present and spec.cp.value.dcp_degree > 1
            and "universal_dcp_query_gather" in abi.active_feature_flags
        ):
            comm_group = _communication_group(topology, entry.replica, op, hw, owner_rank=rank, axis="dcp")
        if spec.kind == "moe_dispatch":
            transport = bind_moe_transport(op, case.runtime, abi)
            spec = replace(spec, comm_quant_mode=transport.comm_quant_mode if transport.comm_quant_mode != "default" else 0)
        if spec.kind == "cache_commit":
            if op.family == "cache_transfer":
                spec = _cache_transfer(op, spec, topology, entry.replica, comm_group)
            elif (direction := _OFFLOAD_DIRECTIONS.get(op.family)) is not None:
                spec = _host_cache_transfer(op, spec, comm_group.value, direction)
        lineage = contraction_features(op.family, sources)
        overlap = prepared.overlaps[op.op_id]
        if prepared_replica != entry.replica:
            overlap = _rebase_stream(overlap, prepared_replica, entry.replica)
        if overlap.stream_domain == "compute_shared_expert":
            lineage = (*lineage, "shared_expert_multistream_overlap")
        physical_family = node.semantic_kind if _is_vision_attention(op) else parse_kernel_family(op.family)
        attrs = node.logical_attrs
        if spec.kind == "attention":
            attention = op.execution.attention
            traffic = attention.attention_traffic_plan
            pairs = attention.local_pairs if attention.local_pairs.present else (
                traffic.value.local_pairs if traffic.present and traffic.value.local_pairs.present
                else attention.attention_score_pairs
            )
            attrs = replace(attrs, attention_local_pairs=pairs)
        if spec.kind == "moe_dispatch" and spec.stage == "mc2_gemm":
            m, n, k = op.local_shape
            attrs = replace(attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)))
        kernel = PhysicalKernelOp(
            (entry.replica, op.stage, rank, op.op_id), sources, physical_family, abi,
            (*tuple(
                replace(tensor_layout, scale_bytes=port.scale_bytes)
                for tensor_layout, port in zip(_layouts(inputs), input_ports, strict=True)
            ), *(PhysicalTensorLayout(
                port.port_name, port.logical_shape, port.physical_shape, port.storage_format,
                parse_dtype_code(port.dtype),
                port.payload_bytes, port.physical_bytes, port.scale_bytes,
            ) for port in native_scales)),
            _layouts(outputs), spec, ceil(_kernels(op).workspace_bytes.value_or(0.0) or 0),
            comm_group, stream_ids[op.stream or "main"],
            capture, data, controls,
            (*(_local_producer(port, op, rank, by_id, prepared) for port in input_ports), *native_scales), output_ports,
            Slot.of(overlap), feature_lineage_ids=lineage,
            capture_eligibility=Slot.of(capture_eligibility(
                op, "full" if capture == "aclgraph_full" else "piecewise",
            )) if spec.kind == "recurrent" and spec.kda.present and capture != "eager" else EMPTY_SLOT,
            semantics=Slot.of(vector.value) if vector.present else _algebraic_semantics(
                op, quant.cache_state_abi, layer, case.model.vocab_size, graph.speculative.num_speculative_tokens,
                comm_group=comm_group,
            ),
            logical_attrs=attrs,
            fused_expert_geometry=op.execution.moe.megamoe_geometry,
            fused_expert_compute_dtypes=(
                parse_optional_dtype_code(op.quant.compute_dtype.text_or(op.quant.compute_format.text_or(op.dtype))),
                parse_optional_dtype_code(quant_binding.ffn_shared_weight),
            ) if op.execution.moe.megamoe_geometry.present else ("", ""),
            matrix_epilogue_ops_per_element=(
                op.quant.matrix_epilogue.value.operations_per_output if op.quant.matrix_epilogue.present else 0
            ),
            output_address_runs=tuple(
                OutputAddressRunBinding(PortName(port.port_name), source_output_address_runs(
                    op, port.port_name, port.logical_shape, port.dtype, port.payload_bytes,
                )) for port in output_ports
            ),
        )
        kernel.validate_executable_abi(allow_ideal=ideal)
        if abi.implementation_id in ALL_TRITON_IMPLEMENTATION_IDS:
            kernel = _bind_triton_profile(kernel, op)
        yield seal_affine_inputs(kernel, prepared.affine)


def _compile_plan_entries(
    program: VerifiedLogicalProgram, executable: tuple[RankOps, ...],
    request_views: Mapping[int, tuple[RequestView, ...]],
    case: Case, hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver, *,
    resource_fusion: bool, rewrite_names: tuple[str, ...], plan_digest: str,
    scope: Literal["model", "body", "subgraph"],
    rewritten: Slot[RewrittenStep] = EMPTY_SLOT,
    source_snapshot: tuple[RankOps, ...] = (),
    demand_snapshot: Slot[SubgraphDemandLedger] = EMPTY_SLOT,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    reuse_ranks: bool = True, rank_invariant_ep_owner: bool = False,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    persistent_buffers: tuple[PersistentBufferSpec, ...] = (),
    native_logical: bool = False,
) -> PhysicalKernelPlan:
    """Bind one ABI and one layout per admitted executable occurrence."""
    graph = program.graph
    topology = Topology(case.machine, case.runtime.parallel)
    witnesses: dict[tuple[int, str], FloatingTransposePrecision] = {}
    sources = tuple(_bind_floating_mla_transpose_bmm(source, hw, witnesses) for source in executable)
    if not demand_snapshot.present:
        original = tuple(_bind_floating_mla_transpose_bmm(entry, hw) for entry in source_snapshot) if source_snapshot else sources
        demand_snapshot = Slot.of(_freeze_sources(graph, original, topology, sources))
    logical = dict(graph.nodes_by_rank)
    kernels: dict[int, list[PhysicalKernelOp]] = defaultdict(list)
    demand_sources: list[RankOps] = []
    affine_demands: list[SubgraphDemandEntry] = []
    structural_aliases: list[StructuralAliasWitness] = []
    templates: dict[tuple[int, tuple[tuple[int, int], ...]], _CompiledRank] = {}
    uses_1d_text_rope = hw.soc_arch == "A5" and _uses_1d_text_rope(case.model)
    native_fusion = (
        resource_fusion and hw.soc_arch == snapshot.soc_arch
        and policy.stack_id not in {"raw-eager", StackReleasePin.IDEAL_TARGET.value} and not policy.caller_pins
        and (not feature_plan.present or feature_plan.value.feature_track != "eager")
    )
    sinkhorn_iters = native_hc_iterations(case.model, snapshot, resolve_abi_registry()) if native_fusion else {}
    text_gated = native_fusion and text_gated_admitted(snapshot)
    grouped_swiglu_symbols = frozenset(
        abi.symbol for abi in (
            grouped_swiglu_abi(hw.soc_arch),
            grouped_swiglu_abi(hw.soc_arch, weight_dtype="int4"),
        )
        if abi is not None and abi.symbol in snapshot.available_symbols
    )
    bind_grouped_swiglu = (
        native_fusion and feature_plan.present and feature_plan.value.fusions.gmm_swiglu_quant
        and case.runtime.environment_declaration.package_state("cann_ops_transformer") is not False
        and bool(grouped_swiglu_symbols)
    )
    for entry in sources:
        nodes = logical[entry.replica]
        if native_fusion and hw.soc_arch == "A5":
            entry = _bind_situ_mx(entry, snapshot, case.model)
        if bind_grouped_swiglu:
            entry = _bind_grouped_swiglu(entry, nodes, hw, snapshot, graph, grouped_swiglu_symbols)
        entry = replace(entry, ops=rewrite_hyper_connections(
            entry.ops, sinkhorn_iters, text_gated=text_gated,
            combine_norm=native_fusion and "_hc_combine_norm_kernel" in snapshot.available_symbols,
        ))
        requests: tuple[RequestView, ...] = ()
        if entry.replica in request_views:
            requests = request_views[entry.replica]
        key = len(entry.ops), tuple((view.q_len, view.context) for view in requests)
        typed_affine = has_affine_ports(entry)
        template = templates.get(key) if not typed_affine else None
        reused = _reuse_rank(
            template, entry, nodes, requests, topology, hw,
            rank_invariant_ep_owner=rank_invariant_ep_owner,
        ) if template is not None else EMPTY_SLOT
        if template is not None and reused.present:
            prepared, prepared_replica = template.prepared, template.entry.replica
        else:
            prepared, prepared_replica = _rank_inputs(entry), entry.replica
        structural_aliases.extend(_structural_aliases(entry, prepared, topology))
        if reused.present and len(reused.value) == len(prepared.executable_edges):
            compiled = tuple(reused.value.values())
        else:
            compiled = tuple(_compile_rank(
                entry, nodes, hw, policy, snapshot, resolver, graph, topology, feature_plan,
                case, requests, prepared=prepared, prepared_replica=prepared_replica,
                reused=reused.value_or({}), native_logical=native_logical,
            ))
        if reuse_ranks and template is None and not typed_affine:
            templates[key] = _CompiledRank(entry, nodes, requests, prepared, compiled)
        demand_sources.append(replace(entry, ops=tuple(op for op in prepared.affine.ops if op.op_id in prepared.executable_edges)))
        affine_demands.extend(affine_transfer_demands(entry, prepared.affine, lambda replica, stage: topology.ranks(replica, stage)[0]))
        source_ops = {op.op_id: op for op in prepared.affine.ops}
        for kernel in compiled:
            op_id = kernel.occurrence_key[-1]
            kernel = bind_implicit_weight_scale_declaration(kernel, source_ops[op_id])
            if (witness := witnesses.get((entry.replica, op_id))) is not None:
                kernel = replace(kernel, floating_transpose_precision=Slot.of(witness))
            kernels[kernel.occurrence_key[2]].extend(
                _kernel_companions(kernel, hw, uses_1d_text_rope=uses_1d_text_rope),
            )
    regions = (
        _extract_prepared_semantic_regions(
            rewritten.value, effective_case=case,
            runtime_quant_plan=rewritten.value.base.runtime_quant_plan.value if rewritten.value.base.runtime_quant_plan.present else None,
            stack_id=policy.stack_id,
        )
        if rewritten.present else ()
    )
    kernels_by_rank = tuple((rank, tuple(ops)) for rank, ops in sorted(kernels.items()))
    subgraph_demand = derive_subgraph_demand_ledger(
        graph, demand_sources, (kernel for _, group in kernels_by_rank for kernel in group),
    )
    logical_roots = graph.boundary_roots
    payload_sha256 = program.graph_payload_sha256
    if affine_demands:
        frozen = demand_snapshot.value
        demand_snapshot = Slot.of(SubgraphDemandLedger.from_entries((*frozen.entries, *affine_demands), lineage=frozen.lineage))
    plan = PhysicalKernelPlan(
        logical_boundary_sha256(payload_sha256, logical_roots),
        hw, policy.stack_id,
        canonical_sha256((plan_digest, resource_fusion, rewrite_names)),
        kernels_by_rank,
        tuple(
            SemanticRegion(
                region.region_id, region.kind, region.scope, region.stage,
                region.layer, region.op_ids, region.entry_op_ids, region.exit_op_ids,
                replica=region.replica, die=region.die,
            )
            for region in regions
        ),
        (*_symmetric_receive_buffers(kernels), *_receipt_owned_buffers(kernels), *persistent_buffers),
        feature_plan=feature_plan,
        subgraph_demand=Slot.of(subgraph_demand),
        pre_contraction_demand=project_frozen_subgraph_demand(demand_snapshot, (), kernels_by_rank),
        structural_aliases=tuple(structural_aliases),
    )
    plan.verify_work_conservation()
    envelope = seal_execution(
        plan, graph, case, request_views,
        scope=scope,
        primitive_table=primitive_table,
        logical_boundary=(payload_sha256, logical_roots),
    )
    return replace(plan, execution_envelope=Slot.of(envelope))


def compile_logical_program(
    program: VerifiedLogicalProgram, case: Case, hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver, *,
    request_views: Mapping[int, tuple[RequestView, ...]] = MappingProxyType({}),
    scope: Literal["model", "body", "subgraph"] = "model",
    resource_fusion: bool = False, rewrite_names: tuple[str, ...] = (),
    demand_snapshot: Slot[SubgraphDemandLedger] = EMPTY_SLOT,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    reuse_ranks: bool = True, rank_invariant_ep_owner: bool = False,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    persistent_buffers: tuple[PersistentBufferSpec, ...] = (),
) -> PhysicalKernelPlan:
    """Native Stage-3 SSA compiler entry accepting VerifiedLogicalProgram directly."""
    return _compile_plan_entries(
        program, bridge_logical_program_rank_ops(program), request_views, case, hw, policy, snapshot, resolver,
        resource_fusion=resource_fusion, rewrite_names=rewrite_names,
        plan_digest=program.graph.lowering_binding_sha256, scope=scope,
        demand_snapshot=demand_snapshot, feature_plan=feature_plan,
        reuse_ranks=reuse_ranks, rank_invariant_ep_owner=rank_invariant_ep_owner,
        primitive_table=primitive_table, persistent_buffers=persistent_buffers, native_logical=True,
    )


def compile_plan(
    program: VerifiedLogicalProgram, rewritten: RewrittenStep, case: Case, hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver, *,
    resource_fusion: bool, rewrite_names: tuple[str, ...],
    source_snapshot: tuple[RankOps, ...] = (),
    demand_snapshot: Slot[SubgraphDemandLedger] = EMPTY_SLOT,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    reuse_ranks: bool = True, rank_invariant_ep_owner: bool = False,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    persistent_buffers: tuple[PersistentBufferSpec, ...] = (),
) -> PhysicalKernelPlan:
    """# TEMP_B1_TO_B4_BRIDGE: compile legacy RewrittenStep alongside VerifiedLogicalProgram."""
    return _compile_plan_entries(
        program, rewritten.executable, rewritten.request_views, case, hw, policy, snapshot, resolver,
        resource_fusion=resource_fusion, rewrite_names=rewrite_names,
        plan_digest=rewritten.base.stack_lowering_plan.value.plan_digest,
        scope=rewritten.base.request.step.value.scope if rewritten.base.request.step.present else "model",
        rewritten=Slot.of(rewritten), source_snapshot=source_snapshot,
        demand_snapshot=demand_snapshot, feature_plan=feature_plan,
        reuse_ranks=reuse_ranks, rank_invariant_ep_owner=rank_invariant_ep_owner,
        primitive_table=primitive_table, persistent_buffers=persistent_buffers,
    )
